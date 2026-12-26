// The tensor-core route of hyper_connection_mix for one to sixteen columns and Q8_G32_FP16 RowSplit matrices (Dense8) or bf16_p12 ones
// (BF16 packed at load: the artifacts that keep their checkpoint's BF16) at the registered geometries (4 streams of H = 2048 at rank 256,
// or 2560 at rank 320). Two kernels, as the fused route has (hyper_connection_mix_fused.cu, whose plain BF16 matrices keep it), with the
// same semantics and criteria: only x is rounded to BF16.
//
// Why. The fused route keeps Rn in FP32 shared memory (64 or 80 KB a CTA) and up to 184 registers a thread, so no CTA of the
// next kernel fits beside one of its own and fetches its weights early, each down CTA reads its eight rows' products out of
// shared memory column by column, and each up CTA reads every stream's partials. Here
//
//   - every value is formed where it is used: a lane reads its own columns' residual into registers, and a CTA holds 21 to
//     37 KB of shared memory and (up to 8 columns) at most 128 registers a thread, so two kernels' CTAs share an SM;
//   - the weights go to shared memory with cp.async before the dependency wait, 512 consecutive bytes a warp instruction;
//   - the down kernel sums over all of K inside a cluster and writes the finished m: each up CTA then reads 8 KB at 8 columns
//     and rank 256, not 33 KB of the four streams' FP32 partials.
//
// hc_down_gates: a cluster of 8 CTAs takes 16 rows of W_down, each CTA half a stream's K (H / 2) and each of its 8 warps
// H / 16 consecutive K of that. With x = R (1 + w) in FP32 as the BF16 pair high = bf16(x), low = bf16(x - high) (together x
// to 2^-16 of itself) and the stored codes as exact BF16 numbers, a group of 32 codes is two m16n8k16 products an operand from a
// zero accumulator; the two operands' sums add in FP32 and enter the row's total with the group's FP16 scale (one fmaf). The
// CTA sums its warps in order, the cluster's CTA (column % 8) receives every part of its columns and forms
//
//   inv_s = rsqrt((ss_{s,0} + ss_{s,1}) / H + eps),  z = sum_s inv_s (P_{s,0} + P_{s,1})  (s = 0..3, fmaf from zero),
//
// then m = SiLU(z / S) as such a BF16 pair, and the injection rows' 2 sigmoid(z / S) in FP32.
//
// hc_up_collapse: a CTA takes 16 features d, a warp the 16 rows s * H + d of one stream over half of the rank. The products are
// formed in the same way from m's pairs, and x[d] = bf16((1/S) sum_s sigmoid(u_s) Rn_s) as in the fused route, Rn_s = R inv_s (1 + w).
//
// bf16_p12 matrices: eight weights are eight code bytes and a word of exponent nibbles, which decode to the checkpoint's BF16 words (the
// rare escapes are read from the row's list), so a group of 32 has no scale. Their injection rows may be a matrix of their own.
//
// A column's operands, products and sums do not depend on the other columns or on which column of a product it takes, and the
// orders above are fixed, so its bits are the same in every call of 1 to 16 columns. Calls of up to 4 columns put a column's two
// operands beside each other in one product; wider ones take two products a pass of 8 columns.

#include "ops/hyper_connection/hyper_connection_mix_common.cuh"

#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/bf16_p12/bf16_p12_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace infernix::ops::detail {
namespace {

using namespace hc_mix;

constexpr int kWarps       = 8;
constexpr int kThreads     = kWarps * 32;
constexpr int kTileRows    = 16;           // rows of an m16n8k16 product
constexpr int kPassColumns = 8;            // columns of an m16n8k16 product
constexpr int kParts       = 2 * kStreams; // the K parts of W_down: a stream's two halves, a cluster's CTAs

template <int Hidden>
inline constexpr int kRankOf = Hidden / 8;
// CTAs an SM each kernel is compiled for: two, but one where two passes of columns hold their operands at once.
template <int Columns>
inline constexpr int kMinBlocks = Columns > kPassColumns ? 1 : 2;

struct Q8Rows {
    static constexpr bool kPacked = false;
    const std::uint8_t* codes;  // [rows][padded_k]
    const std::uint8_t* scales; // [rows][padded_k / 32] FP16
    int padded_k;
};
struct P12Rows {
    static constexpr bool kPacked = true;
    const std::uint8_t* codes;   // [rows][padded_k]
    const std::uint8_t* nibbles; // [rows][padded_k / 2]
    const unsigned* words;       // [rows + 1]: a row's exponent base | its first escape << 8
    const unsigned* escapes;
    int padded_k; // K
};

// A tile's rows of K codes in shared memory. Each row starts 32 bytes further from a 128-byte boundary than the one before (96
// at K = 320), so the eight rows a warp's 8-byte reads take at once fall on all 32 banks evenly.
template <int K>
inline constexpr int kCodeStride = K + 32;
// The same rows' exponent nibbles: a warp's 4-byte reads of eight rows fall on 32 banks.
template <int K>
inline constexpr int kNibbleStride = K / 2 + 16;
static_assert(kNibbleStride<1024> / 4 % 32 == 4 && kNibbleStride<1280> / 4 % 32 == 4 && kNibbleStride<256> / 4 % 32 == 4 && kNibbleStride<320> / 4 % 8 == 4);

// Eight consecutive int8 codes as four BF16 pairs, exactly: a code has at most eight significant bits.
__device__ __forceinline__ void code_pairs(uint2 codes, unsigned (&pairs)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? codes.x : codes.y) >> (16 * (i & 1));
        const float first   = static_cast<float>(static_cast<signed char>(word & 0xFFU));
        const float second  = static_cast<float>(static_cast<signed char>((word >> 8) & 0xFFU));
        pairs[i]            = (__float_as_uint(first) >> 16) | (__float_as_uint(second) & 0xFFFF0000U);
    }
}

// Eight consecutive packed weights as four BF16 pairs: elements k .. k + 7 of row `row` of `rows`, their codes and nibbles staged.
__device__ __forceinline__ void packed_pairs(const P12Rows& rows, std::int64_t row, unsigned base2, int k, const std::uint8_t* codes,
                                             const std::uint8_t* nibbles, unsigned (&pairs)[4]) {
    const unsigned nibble = load_vec<unsigned>(nibbles);
    P12Row state{base2, 0U, 0U};
    if (p12_has_escape(nibble)) { state = p12_row(rows.words, row); }
    const uint4 w = p12_decode_chunk(load_vec<uint2>(codes), nibble, state, k / 8, rows.escapes);
    pairs[0] = w.x, pairs[1] = w.y, pairs[2] = w.z, pairs[3] = w.w;
}

__device__ __forceinline__ unsigned bf16_pair(float first, float second) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(first, second);
    return load_vec<unsigned>(&pair);
}

// Two values as BF16 pairs: the nearest BF16s, and the nearest ones to what those leave.
__device__ __forceinline__ void split_pair(float first, float second, unsigned& high, unsigned& low) {
    high = bf16_pair(first, second);
    low  = bf16_pair(first - __uint_as_float(high << 16), second - __uint_as_float(high & 0xFFFF0000U));
}

// Adds a group of 32 codes to a warp's row totals. A lane (row0 = lane / 4, quad = lane % 4) holds elements 8 quad .. 8 quad + 7
// of the group: rows row0 (a0) and row0 + 8 (a1) as BF16 pairs, and the same elements of its operand column lane / 4. The two
// k16 products of a group take the elements' first and second four; which K position of a product an element takes is the same for
// both operands, so it does not matter.
//
// Columns 4: `high` is the lane's operand, a column's high part in even operand columns and its low part in odd ones, so the lane
// ends with the column lane % 4 of rows row0 and row0 + 8 (total[0], total[1]). Otherwise the parts take a product each, and the
// lane ends with columns 2 quad, 2 quad + 1 of row0 (total[0], total[1]) and of row0 + 8 (total[2], total[3]).
template <int Columns>
__device__ __forceinline__ void add_group(const unsigned (&a0)[4], const unsigned (&a1)[4], float scale0, float scale1,
                                          const unsigned (&high)[4], const unsigned (&low)[4], float (&total)[4]) {
    float h[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int step = 0; step < 4; step += 2) {
        mma_bf16(h[0], h[1], h[2], h[3], a0[step], a1[step], a0[step + 1], a1[step + 1], high[step], high[step + 1]);
    }
    if constexpr (Columns == 4) {
        total[0] = fmaf(scale0, h[0] + h[1], total[0]);
        total[1] = fmaf(scale1, h[2] + h[3], total[1]);
    } else {
        float l[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int step = 0; step < 4; step += 2) {
            mma_bf16(l[0], l[1], l[2], l[3], a0[step], a1[step], a0[step + 1], a1[step + 1], low[step], low[step + 1]);
        }
        total[0] = fmaf(scale0, h[0] + l[0], total[0]);
        total[1] = fmaf(scale0, h[1] + l[1], total[1]);
        total[2] = fmaf(scale1, h[2] + l[2], total[2]);
        total[3] = fmaf(scale1, h[3] + l[3], total[3]);
    }
}

// A lane's row totals of pass `pass` into its warp's rows of `out` [row][column].
template <int Columns>
__device__ __forceinline__ void store_totals(float (&out)[kTileRows][Columns], int lane, int pass, const float (&total)[4]) {
    const int row0 = lane >> 2, quad = lane & 3;
    if constexpr (Columns == 4) {
        out[row0][quad]     = total[0];
        out[row0 + 8][quad] = total[1];
    } else {
        const int column             = kPassColumns * pass + 2 * quad;
        out[row0][column]            = total[0];
        out[row0][column + 1]        = total[1];
        out[row0 + 8][column]        = total[2];
        out[row0 + 8][column + 1]    = total[3];
    }
}

// gates: BF16 [T][2][rank], m's high and low parts; inverses: FP32 [T][S]; inject: FP32 [T][S], or null with rows = rank.
// `injects`: packed matrices' rows from `rank` on (down's own, or another matrix's).
template <int Hidden, class Norm, int Columns, class Rows>
__global__ __launch_bounds__(kThreads, kMinBlocks<Columns>) void hc_down_gates_mma_kernel(
    const bf16* residual, const Norm* __restrict__ norm_weight, Rows down, Rows injects, int rows, int columns, float eps,
    bf16* __restrict__ gates, float* __restrict__ inverses, float* __restrict__ inject) {
    constexpr int kRank   = kRankOf<Hidden>;
    constexpr int kK      = Hidden / 2;        // the CTA's K range
    constexpr int kGroups = kK / 32 / kWarps;  // groups of 32 codes a warp takes
    constexpr int kPasses = Columns > kPassColumns ? 2 : 1;
    constexpr int kStride = kCodeStride<kK>;
    static_assert(kK % kThreads == 0 && kK % (32 * kWarps) == 0 && kRank % kTileRows == 0);
    __shared__ __align__(16) std::uint8_t codes[kTileRows * kStride];
    __shared__ __align__(16) std::uint16_t scales[Rows::kPacked ? 1 : kTileRows][kK / 32];
    __shared__ __align__(16) std::uint8_t nibbles[Rows::kPacked ? kTileRows * kNibbleStride<kK> : 1];
    __shared__ __align__(16) float factors[kK];      // 1 + w
    __shared__ float totals[kWarps][kTileRows][Columns];
    __shared__ float squares[kWarps][Columns];
    // From the cluster's CTA p, for this CTA's columns rank and rank + 8: its row totals, then its sum of squares.
    __shared__ float gathered[kParts][kTileRows + 1][2];
    // The other CTAs' shared memory is written below only once every CTA of the cluster runs: this arrival pairs with the wait
    // before those writes.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
    cg::cluster_group cluster = cg::this_cluster();
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int row0 = lane >> 2, quad = lane & 3;
    const int part      = static_cast<int>(cluster.block_rank());
    const int first_row = static_cast<int>(blockIdx.y) * kTileRows;
    const int k0        = (part >> 1) * Hidden + (part & 1) * kK;
    // The tile's matrix and its first row there.
    const bool of_injects  = Rows::kPacked && first_row >= kRank;
    const Rows source      = of_injects ? injects : down;
    const int source_row   = of_injects ? first_row - kRank : first_row;

    // 1. The weights, before anything that waits: the CTA's codes and scales (a row past the matrix: zeros) and norm weights.
    constexpr int kRowChunks = kK / 16;
#pragma unroll
    for (int n = 0; n < kK / kThreads; ++n) {
        const int chunk = tid + kThreads * n, r = chunk / kRowChunks, at = 16 * (chunk % kRowChunks);
        const bool live = first_row + r < rows;
        cp_async_zfill<16, Cache::cg>(
            codes + r * kStride + at,
            source.codes + static_cast<std::int64_t>(live ? source_row + r : 0) * source.padded_k + k0 + at, live ? 16 : 0);
    }
    [[maybe_unused]] unsigned base[2]; // the lane's rows' exponent bases, in both halves
    if constexpr (Rows::kPacked) {
        constexpr int kNibbleChunks = kK / 32;
        for (int chunk = tid; chunk < kTileRows * kNibbleChunks; chunk += kThreads) {
            const int r = chunk / kNibbleChunks, at = 16 * (chunk % kNibbleChunks);
            const bool live = first_row + r < rows;
            cp_async_zfill<16, Cache::cg>(nibbles + r * kNibbleStride<kK> + at,
                                          source.nibbles + static_cast<std::int64_t>(live ? source_row + r : 0) * (source.padded_k / 2) + k0 / 2 + at,
                                          live ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = row0 + 8 * i;
            base[i]     = (__ldg(source.words + (first_row + r < rows ? source_row + r : 0)) & 0xFFU) * 0x10001U;
        }
    } else {
        constexpr int kScaleChunks = kK / 256; // 16-byte chunks of a row's kK / 32 scales
        if (tid < kTileRows * kScaleChunks) {
            const int r = tid / kScaleChunks, at = 16 * (tid % kScaleChunks);
            const bool live = first_row + r < rows;
            cp_async_zfill<16, Cache::cg>(
                reinterpret_cast<std::uint8_t*>(scales[r]) + at,
                source.scales + static_cast<std::int64_t>(live ? source_row + r : 0) * (source.padded_k / 16) + k0 / 16 + at,
                live ? 16 : 0);
        }
    }
    cp_commit();
    const bool holds_norm = tid < kK / 8;
    const NormGroup<Norm> norm =
        holds_norm ? NormGroup<Norm>::load(norm_weight + k0 + 8 * tid) : NormGroup<Norm>::zero();
    // The up kernel may launch beside this grid at once and fetch its own weights; it reads the gates after this grid ends.
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // 2. The lane's residual values, every load issued before any is used: its operand column's (its product column's first
    // four columns take two operand columns each), at the K its warp and quad take. Plain (coherent) loads: the producer writes
    // the residual.
    const int column = Columns == 4 ? lane >> 3 : lane >> 2;
    uint4 values[kPasses][kGroups];
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int t = column + kPassColumns * p;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            values[p][g] = t < columns ? load_vec<uint4>(residual + static_cast<std::int64_t>(t) * (kStreams * Hidden) + k0 +
                                                         32 * (kGroups * warp + g) + 8 * quad)
                                       : make_uint4(0U, 0U, 0U, 0U);
        }
    }
    if (holds_norm) {
        float w[8];
        norm.floats(w);
        float4* out = reinterpret_cast<float4*>(factors + 8 * tid);
        out[0]      = make_float4(1.0F + w[0], 1.0F + w[1], 1.0F + w[2], 1.0F + w[3]);
        out[1]      = make_float4(1.0F + w[4], 1.0F + w[5], 1.0F + w[6], 1.0F + w[7]);
    }
    cp_wait<0>();
    __syncthreads();

    // 3. The warp's products over its groups, and each column's sum of squares (its lane's values in K order).
    float total[kPasses][4];
    float square[kPasses];
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        square[p] = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) { total[p][i] = 0.0F; }
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const int group = kGroups * warp + g, at = 32 * group + 8 * quad;
        unsigned a0[4], a1[4];
        float scale0 = 1.0F, scale1 = 1.0F;
        if constexpr (Rows::kPacked) {
            packed_pairs(source, source_row + row0, base[0], k0 + at, codes + row0 * kStride + at, nibbles + row0 * kNibbleStride<kK> + at / 2, a0);
            packed_pairs(source, source_row + row0 + 8, base[1], k0 + at, codes + (row0 + 8) * kStride + at, nibbles + (row0 + 8) * kNibbleStride<kK> + at / 2, a1);
        } else {
            code_pairs(load_vec<uint2>(codes + row0 * kStride + at), a0);
            code_pairs(load_vec<uint2>(codes + (row0 + 8) * kStride + at), a1);
            scale0 = half_bits_to_float(scales[row0][group]), scale1 = half_bits_to_float(scales[row0 + 8][group]);
        }
        const float4 f0 = load_vec<float4>(factors + at), f1 = load_vec<float4>(factors + at + 4);
        const float factor[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            float v[8];
            bf16x8_bits_to_floats(values[p][g], v);
            unsigned high[4], low[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                square[p] = fmaf(v[2 * i], v[2 * i], square[p]);
                square[p] = fmaf(v[2 * i + 1], v[2 * i + 1], square[p]);
                split_pair(v[2 * i] * factor[2 * i], v[2 * i + 1] * factor[2 * i + 1], high[i], low[i]);
            }
            if constexpr (Columns == 4) {
                if ((row0 & 1) != 0) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { high[i] = low[i]; }
                }
            }
            add_group<Columns>(a0, a1, scale0, scale1, high, low, total[p]);
        }
    }
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        store_totals<Columns>(totals[warp], lane, p, total[p]);
        float sum = square[p] + __shfl_xor_sync(0xFFFFFFFFU, square[p], 1);
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
        if (quad == 0 && (Columns != 4 || (row0 & 1) == 0)) { squares[warp][column + kPassColumns * p] = sum; }
    }
    __syncthreads();

    // 4. The CTA's sums, its warps in order, to the cluster's CTA that takes the column.
    asm volatile("barrier.cluster.wait.aligned;" : : : "memory"); // every CTA of the cluster has started
    const int r = tid & 15, t = tid >> 4;
    if (t < columns) {
        float sum = totals[0][r][t];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) { sum += totals[w][r][t]; }
        *cluster.map_shared_rank(&gathered[part][r][t >> 3], static_cast<unsigned>(t & 7)) = sum;
    }
    if (tid < columns) {
        float sum = squares[0][tid];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) { sum += squares[w][tid]; }
        *cluster.map_shared_rank(&gathered[part][kTileRows][tid >> 3], static_cast<unsigned>(tid & 7)) = sum;
    }
    cluster.sync(); // no access to another CTA's shared memory follows

    // 5. The gates of columns `part` and `part` + 8.
    const int half = tid >> 4, token = part + kPassColumns * half, row = first_row + r;
    if (half < 2 && token < columns && row < rows) {
        float inv[kStreams];
        float z = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float sum = gathered[2 * s][kTileRows][half] + gathered[2 * s + 1][kTileRows][half];
            inv[s]          = rsqrtf(sum / static_cast<float>(Hidden) + eps);
            z               = fmaf(inv[s], gathered[2 * s][r][half] + gathered[2 * s + 1][r][half], z);
        }
        const float v = z * (1.0F / static_cast<float>(kStreams));
        if (row < kRank) {
            const float m   = v * sigmoidf(v);
            const bf16 high = __float2bfloat16_rn(m);
            bf16* const out = gates + static_cast<std::int64_t>(token) * (2 * kRank) + row;
            out[0]          = high;
            out[kRank]      = __float2bfloat16_rn(m - __bfloat162float(high));
        } else {
            inject[static_cast<std::int64_t>(token) * kStreams + (row - kRank)] = 2.0F * sigmoidf(v);
        }
        if (first_row == 0 && r < kStreams) { inverses[static_cast<std::int64_t>(token) * kStreams + r] = inv[r]; }
    }
}

// A8: also writes x's 8-bit copy (write_a8_copy; CTAs 2c and 2c + 1 a cluster).
template <int Hidden, class Norm, int Columns, bool A8, class Rows>
__global__ __launch_bounds__(kThreads, kMinBlocks<Columns>) void hc_up_collapse_mma_kernel(
    const bf16* gates, const float* inverses, const bf16* residual, const Norm* __restrict__ norm_weight, Rows up, int columns,
    bf16* __restrict__ x, UpA8Columns a8_columns) {
    constexpr int kRank    = kRankOf<Hidden>;
    constexpr int kK       = kRank / 2;                // a warp's K range
    constexpr int kGroups  = kK / 32;                  // its groups of 32 codes
    constexpr int kPasses  = Columns > kPassColumns ? 2 : 1;
    constexpr int kStride  = kCodeStride<kRank>;
    constexpr int kScales  = (kRank + 127) / 128 * 4;  // a stored row's scales (its codes are padded to 128)
    constexpr int kRowsCta = kStreams * kTileRows;
    static_assert(kRowsCta * kRank / 16 % kThreads == 0 && Hidden % kTileRows == 0);
    __shared__ __align__(16) std::uint8_t codes[kRowsCta * kStride];
    __shared__ __align__(16) std::uint16_t scales[Rows::kPacked ? 1 : kStreams][kTileRows][kScales];
    __shared__ __align__(16) std::uint8_t nibbles[Rows::kPacked ? kRowsCta * kNibbleStride<kRank> : 1];
    __shared__ float totals[kWarps][kTileRows][Columns];
    // write_a8_copy's first wait pairs with this arrival.
    if constexpr (A8) { asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory"); }
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int row0 = lane >> 2, quad = lane & 3;
    const int d0   = static_cast<int>(blockIdx.x) * kTileRows;

    // 1. The weights, before anything that waits: rows s * H + d0 .. + 15 of every stream, and the norm weights of the thread's
    // feature (fe, column te) in the collapse.
    constexpr int kRowChunks = kRank / 16;
#pragma unroll
    for (int n = 0; n < kRowsCta * kRowChunks / kThreads; ++n) {
        const int chunk = tid + kThreads * n, r = chunk / kRowChunks, at = 16 * (chunk % kRowChunks);
        const std::int64_t row = static_cast<std::int64_t>(r / kTileRows) * Hidden + d0 + r % kTileRows;
        cp_async<16, Cache::cg>(codes + r * kStride + at, up.codes + row * up.padded_k + at);
    }
    const std::int64_t lane_row = static_cast<std::int64_t>(warp >> 1) * Hidden + d0 + row0; // the lane's rows of W_up: this and 8 further
    [[maybe_unused]] unsigned base[2];
    if constexpr (Rows::kPacked) {
        constexpr int kNibbleChunks = kRank / 32;
        for (int chunk = tid; chunk < kRowsCta * kNibbleChunks; chunk += kThreads) {
            const int r = chunk / kNibbleChunks, at = 16 * (chunk % kNibbleChunks);
            const std::int64_t row = static_cast<std::int64_t>(r / kTileRows) * Hidden + d0 + r % kTileRows;
            cp_async<16, Cache::cg>(nibbles + r * kNibbleStride<kRank> + at, up.nibbles + row * (up.padded_k / 2) + at);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) { base[i] = (__ldg(up.words + lane_row + 8 * i) & 0xFFU) * 0x10001U; }
    } else {
        constexpr int kScaleChunks = kTileRows * kScales * 2 / 16; // 16-byte chunks of a stream's 16 rows of scales
        if (tid < kStreams * kScaleChunks) {
            const int s = tid / kScaleChunks, at = 16 * (tid % kScaleChunks);
            cp_async<16, Cache::cg>(reinterpret_cast<std::uint8_t*>(scales[s]) + at,
                                    up.scales + (static_cast<std::int64_t>(s) * Hidden + d0) * (2 * kScales) + at);
        }
    }
    cp_commit();
    const int fe = tid & 15, te = tid >> 4, d = d0 + fe;
    float factor[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) { factor[s] = 1.0F + norm_value(norm_weight[static_cast<std::int64_t>(s) * Hidden + d]); }
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // 2. Everything the down kernel and its producer wrote, in one round trip: the lane's m operands, its feature's residual
    // values and its column's inverse norms. Plain (coherent) loads.
    const bool live  = te < columns;
    const int column = Columns == 4 ? lane >> 3 : lane >> 2;
    const int k      = (warp & 1) * kK + 8 * quad;
    uint4 high[kPasses][kGroups], low[kPasses][kGroups];
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int t      = column + kPassColumns * p;
        const bf16* from = gates + static_cast<std::int64_t>(t) * (2 * kRank) + k;
        // Up to 4 columns: only the lane's own part.
        if constexpr (Columns == 4) { from += (row0 & 1) * kRank; }
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            high[p][g] = t < columns ? load_vec<uint4>(from + 32 * g) : make_uint4(0U, 0U, 0U, 0U);
            if constexpr (Columns != 4) {
                low[p][g] = t < columns ? load_vec<uint4>(from + kRank + 32 * g) : make_uint4(0U, 0U, 0U, 0U);
            } else {
                low[p][g] = high[p][g];
            }
        }
    }
    float value[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        value[s] = live ? __bfloat162float(residual[static_cast<std::int64_t>(te) * (kStreams * Hidden) +
                                                    static_cast<std::int64_t>(s) * Hidden + d])
                        : 0.0F;
    }
    const float4 inv = live ? load_vec<float4>(inverses + static_cast<std::int64_t>(te) * kStreams) : make_float4(0.F, 0.F, 0.F, 0.F);
    cp_wait<0>();
    __syncthreads();

    // 3. The warp's products: stream warp / 2's 16 rows over half warp % 2 of the rank.
    const int stream = warp >> 1;
    float total[kPasses][4];
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { total[p][i] = 0.0F; }
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const int group = (warp & 1) * kGroups + g, row = stream * kTileRows + row0;
        unsigned a0[4], a1[4];
        float scale0 = 1.0F, scale1 = 1.0F;
        if constexpr (Rows::kPacked) {
            const int at = k + 32 * g;
            packed_pairs(up, lane_row, base[0], at, codes + row * kStride + at, nibbles + row * kNibbleStride<kRank> + at / 2, a0);
            packed_pairs(up, lane_row + 8, base[1], at, codes + (row + 8) * kStride + at, nibbles + (row + 8) * kNibbleStride<kRank> + at / 2, a1);
        } else {
            code_pairs(load_vec<uint2>(codes + row * kStride + k + 32 * g), a0);
            code_pairs(load_vec<uint2>(codes + (row + 8) * kStride + k + 32 * g), a1);
            scale0 = half_bits_to_float(scales[stream][row0][group]), scale1 = half_bits_to_float(scales[stream][row0 + 8][group]);
        }
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const unsigned h[4] = {high[p][g].x, high[p][g].y, high[p][g].z, high[p][g].w};
            const unsigned l[4] = {low[p][g].x, low[p][g].y, low[p][g].z, low[p][g].w};
            add_group<Columns>(a0, a1, scale0, scale1, h, l, total[p]);
        }
    }
#pragma unroll
    for (int p = 0; p < kPasses; ++p) { store_totals<Columns>(totals[warp], lane, p, total[p]); }
    __syncthreads();

    // 4. The collapse, one thread a feature and column, the fused route's expressions in its order.
    bf16 out = __float2bfloat16_rn(0.0F);
    if (live) {
        const float inverse[kStreams] = {inv.x, inv.y, inv.z, inv.w};
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float rn = value[s] * inverse[s] * factor[s];
            sum += sigmoidf(totals[2 * s][fe][te] + totals[2 * s + 1][fe][te]) * rn;
        }
        out = __float2bfloat16_rn(sum * (1.0F / static_cast<float>(kStreams)));
        x[static_cast<std::int64_t>(te) * Hidden + d] = out;
    }
    if constexpr (A8) {
        __shared__ unsigned partner_key[kHcMixFusedMaxColumns];
        __shared__ int partner_sum[kHcMixFusedMaxColumns];
        write_a8_copy<Hidden>(out, te, fe, live, a8_columns, partner_key, partner_sum);
    }
}

// One shared-memory partition for the pair: CTAs of kernels with different ones do not share an SM (Flash-Next design
// §19.3.33). Once a kernel.
template <class... KernelArgs>
bool set_partition(void (*kernel)(KernelArgs...)) {
    check_launch(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                 "shared-memory partition");
    return true;
}

// Launches a kernel of clusters of `ranks` CTAs (1: none) as pdl::launch_consumer launches.
template <class... KernelArgs, class... CallArgs>
void launch_grid(dim3 grid, unsigned ranks, cudaStream_t stream, const char* what, void (*kernel)(KernelArgs...),
                 CallArgs&&... args) {
    cudaLaunchAttribute attributes[2]{};
    unsigned count = 0;
    if (ranks > 1) {
        attributes[count].id               = cudaLaunchAttributeClusterDimension;
        attributes[count].val.clusterDim.x = ranks;
        attributes[count].val.clusterDim.y = 1;
        attributes[count].val.clusterDim.z = 1;
        ++count;
    }
    if (pdl::graph_dependent(stream, kernel)) {
        attributes[count].id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    cudaLaunchConfig_t config{};
    config.gridDim  = grid;
    config.blockDim = dim3(kThreads);
    config.stream   = stream;
    config.attrs    = attributes;
    config.numAttrs = count;
    check_launch(cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...), what);
}

template <class Rows>
struct MmaMix {
    const Tensor& residual;
    const Tensor& norm_weight;
    Rows down, injects, up;
    int down_rows; // the injection rows among them
    float eps;
    Tensor& x;
    Tensor* inject;
    void* workspace;
    cudaStream_t stream;
    UpA8Columns a8_columns;
};

template <int Hidden, class Norm, int Columns, class Rows>
void launch(const MmaMix<Rows>& mix) {
    constexpr int kRank = kRankOf<Hidden>;
    const int columns   = mix.residual.ne[1];
    // The gates' parts [T][2][rank] BF16, then the inverse norms [T][S] FP32.
    auto* const gates           = static_cast<bf16*>(mix.workspace);
    const std::size_t gate_bytes = (static_cast<std::size_t>(columns) * (2 * kRank) * sizeof(bf16) + 255) / 256 * 256;
    auto* const inverses         = reinterpret_cast<float*>(static_cast<std::byte*>(mix.workspace) + gate_bytes);
    auto* const inject           = mix.inject != nullptr ? static_cast<float*>(mix.inject->data) : nullptr;
    const int rows               = inject != nullptr ? mix.down_rows : kRank;
    const auto* const residual   = static_cast<const bf16*>(mix.residual.data);
    const auto* const norm       = static_cast<const Norm*>(mix.norm_weight.data);
    static const bool configured = [] {
        bool done = set_partition(hc_down_gates_mma_kernel<Hidden, Norm, Columns, Rows>) &&
                    set_partition(hc_up_collapse_mma_kernel<Hidden, Norm, Columns, false, Rows>);
        if constexpr (!Rows::kPacked) { done = done && set_partition(hc_up_collapse_mma_kernel<Hidden, Norm, Columns, true, Rows>); }
        return done;
    }();
    (void)configured;
    launch_grid(dim3(kParts, static_cast<unsigned>((rows + kTileRows - 1) / kTileRows)), kParts, mix.stream, "down gates",
                hc_down_gates_mma_kernel<Hidden, Norm, Columns, Rows>, residual, norm, mix.down, mix.injects, rows, columns, mix.eps, gates,
                inverses, inject);
    const dim3 grid(Hidden / kTileRows);
    if (mix.a8_columns.words == nullptr) {
        launch_grid(grid, 1, mix.stream, "up collapse", hc_up_collapse_mma_kernel<Hidden, Norm, Columns, false, Rows>,
                    static_cast<const bf16*>(gates), static_cast<const float*>(inverses), residual, norm, mix.up, columns,
                    static_cast<bf16*>(mix.x.data), mix.a8_columns);
    } else if constexpr (!Rows::kPacked) {
        launch_grid(grid, 2, mix.stream, "up collapse (8-bit copy)", hc_up_collapse_mma_kernel<Hidden, Norm, Columns, true, Rows>,
                    static_cast<const bf16*>(gates), static_cast<const float*>(inverses), residual, norm, mix.up, columns,
                    static_cast<bf16*>(mix.x.data), mix.a8_columns);
    } else {
        throw std::logic_error("hyper_connection_mix: x's 8-bit copy is not built for packed BF16 matrices");
    }
}

template <int Hidden, class Norm, class Rows>
void launch_columns(const MmaMix<Rows>& mix) {
    if (mix.residual.ne[1] <= 4) {
        launch<Hidden, Norm, 4>(mix);
    } else if (mix.residual.ne[1] <= kPassColumns) {
        launch<Hidden, Norm, kPassColumns>(mix);
    } else {
        launch<Hidden, Norm, kHcMixFusedMaxColumns>(mix);
    }
}

bool aligned16(const void* p) noexcept { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

} // namespace

// The packed matrices' route.
static bool packed_mix_supported(const Tensor& norm_weight, const Weight& down, const Weight* inject_rows, const Weight& up, std::int32_t hidden,
                          std::int32_t rank) noexcept {
    const auto rows = [](const Weight& w) { return bf16_p12(w) && aligned16(w.qdata) && aligned16(w.qhigh); };
    return rows(down) && rows(up) && (inject_rows == nullptr || (rows(*inject_rows) && inject_rows->k == down.k)) &&
           registered_hidden(hidden) && rank == hidden / 8 && down.k == kStreams * hidden && up.k == rank &&
           norm_weight.dtype == DType::BF16 && aligned16(norm_weight.data);
}

bool hc_mix_mma_supported(const Tensor& norm_weight, const Weight& down, const Weight& up, std::int32_t hidden,
                          std::int32_t rank, const Weight* inject_rows) noexcept {
    if (packed_mix_supported(norm_weight, down, inject_rows, up, hidden, rank)) { return true; }
    return inject_rows == nullptr && q8_rowsplit(down) && q8_rowsplit(up) && registered_hidden(hidden) && rank == hidden / 8 &&
           up.padded_shape[1] == (rank + 127) / 128 * 128 && aligned16(norm_weight.data) && aligned16(down.qdata) &&
           aligned16(down.scales) && aligned16(up.qdata) && aligned16(up.scales);
}

void hc_mix_mma(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up, float eps, Tensor& x,
                Tensor* inject, void* workspace, cudaStream_t stream, HcMixA8Columns a8_columns, const Weight* inject_rows) {
    const UpA8Columns copy{a8_columns.words, a8_columns.stride, a8_columns.sums ? 1 : 0};
    const auto run = [&]<int Hidden>() {
        if (bf16_p12(down)) {
            constexpr int kRank = kRankOf<Hidden>;
            const auto rows     = [](const Weight& w, int from) {
                return P12Rows{static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(from) * w.k,
                               static_cast<const std::uint8_t*>(w.qhigh) + static_cast<std::int64_t>(from) * (w.k / 2),
                               static_cast<const unsigned*>(w.scales) + from, static_cast<const unsigned*>(w.escapes), w.k};
            };
            const P12Rows injects = inject_rows != nullptr ? rows(*inject_rows, 0) : rows(down, down.n > kRank ? kRank : 0);
            launch_columns<Hidden, bf16>(MmaMix<P12Rows>{residual, norm_weight, rows(down, 0), injects, rows(up, 0), kRank + kStreams, eps, x, inject,
                                                         workspace, stream, copy});
            return;
        }
        const auto rows = [](const Weight& w) {
            return Q8Rows{static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), w.padded_shape[1]};
        };
        const MmaMix<Q8Rows> mix{residual, norm_weight, rows(down), rows(down), rows(up), down.n, eps, x, inject, workspace, stream, copy};
        if (norm_weight.dtype == DType::FP32) {
            launch_columns<Hidden, float>(mix);
        } else {
            launch_columns<Hidden, bf16>(mix);
        }
    };
    if (x.ne[0] == 2048) {
        run.template operator()<2048>();
    } else {
        run.template operator()<2560>();
    }
}

} // namespace infernix::ops::detail
