// A q8_g32_fp16 vocabulary head's FP32 logits on BF16 tensor cores, in launches of 1 to 16 columns (decode and
// verification rounds take one): out[t][n] = sum over the row's eight K slices w (in order) of sum over the slice's
// 32-element groups g (in order) of scale[n][g] * P[n][g][t], P[n][g][t] = sum over k in g of code[n][k] * x[t][k]. A
// code (int8) and an x value (BF16) are exact in BF16 and their product is exact in FP32, so P is the tensor core's
// FP32 sum of 32 exact products; each group's scale follows it, one FP32 FMA a group. Its bits differ from the SIMT
// kernels' (which scale each weight before its FMA) but depend only on the row and that column's x: a column's logits
// are the same whatever the call's width.
//
// Mapping (K = 2,048). A CTA of eight warps is persistent over 16-row tiles and stages x once ([16][K + 8] BF16, zero
// past the call's columns). Warp w owns K slice w (bytes 256 w .. 256 w + 255 of each row: eight groups) of every
// tile: it reads its 16 rows' slices with 16-byte loads, 16 lanes a row, so a warp load covers 256 contiguous bytes of
// each of two rows (the SIMT kernels' DRAM locality; reading each lane's MMA bytes directly took 32-byte pieces of eight
// rows a load and ran 2.6x slower than the SIMT head at one column). The next tile's slice is in flight in registers
// while the current one is computed. The slice goes to MMA fragments through a per-warp shared-memory transpose in two
// rounds of four groups (lane (r, j) then reads 8 bytes of rows r and r + 8: bytes 8 j .. 8 j + 7 of the group, the k
// order of the two k16 MMAs permuted to match, B read with the same permutation). Scales: lane r < 16 loads row r's
// eight group scales (16 bytes) with the codes; lanes take theirs by shuffle. The eight slices' partial sums meet in
// shared memory and are added in slice order.

#include "ops/projection_fp32/projection_fp32_q8_mma.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kK            = 2048;
constexpr int kWarps        = 8;
constexpr int kThreads      = kWarps * 32;
constexpr int kTileRows     = 16;
constexpr int kGroup        = 32;
constexpr int kSliceBytes   = kK / kWarps;           // 256: a warp's K slice of one row
constexpr int kSliceGroups  = kSliceBytes / kGroup;  // 8
constexpr int kRoundGroups  = kSliceGroups / 2;      // 4: groups a transpose round holds
constexpr int kRoundStride  = 160;                   // bytes a row in a round's buffer: 128 + 32 (word stride 40: no conflicts)
constexpr int kWarpBuffer   = kTileRows * kRoundStride;
constexpr int kMaxColumns   = 16;
constexpr int kXStride      = kK + 8;                // BF16 elements a staged x column (16-byte rows)
constexpr int kLoads        = kTileRows / 2;         // 16-byte loads a lane makes per tile: two rows a warp load
static_assert(kSliceBytes == 16 * 16 && kRoundGroups * kGroup == 16 * 8);
static_assert(kWarps * kTileRows * kMaxColumns * 4 <= kWarps * kWarpBuffer, "the slices' sums fit the transpose buffers");

// A slice of one tile in flight: lane l's 16-byte pieces (piece i: row 2 i + l / 16, bytes 16 (l % 16) of the slice)
// and, for lanes 0..15, the eight group scales of row l.
struct Slice {
    uint4 piece[kLoads];
    uint4 scales;
};

__device__ __forceinline__ uint4 ld_stream(const void* ptr, std::uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(policy));
    return v;
}

template <bool Listed>
__device__ __forceinline__ void load_slice(Slice& s, const std::int8_t* __restrict__ codes,
                                           const __half* __restrict__ scales, int padded_k, int rows,
                                           const std::int32_t* __restrict__ entries, int tile, int warp, int lane,
                                           std::uint64_t policy) {
    const int row0 = tile * kTileRows;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        int row = row0 + 2 * i + (lane >> 4);
        if constexpr (Listed) {
            row = row < rows ? __ldcg(entries + row) : 0;
        } else {
            row = row < rows ? row : 0;
        }
        s.piece[i] = ld_stream(codes + static_cast<std::size_t>(row) * padded_k + warp * kSliceBytes + 16 * (lane & 15),
                               policy);
    }
    if (lane < kTileRows) {
        int row = row0 + lane;
        if constexpr (Listed) {
            row = row < rows ? __ldcg(entries + row) : 0;
        } else {
            row = row < rows ? row : 0;
        }
        s.scales = ld_stream(scales + static_cast<std::size_t>(row) * (padded_k / kGroup) + warp * kSliceGroups, policy);
    }
}

// Two int8 codes (bytes 0 and 1 of `v`) as a BF16 pair, exactly (the Q8 sliced-K kernels' conversion: 128 + |v| from
// the bias trick, less 128 or 256 by the sign).
__device__ __forceinline__ unsigned bf16_pair_from_s8(unsigned v) {
    union Bits {
        __nv_bfloat162 pair;
        unsigned bits;
    };
    Bits biased, bias, out;
    biased.bits          = __byte_perm(v, 0x43004300U, 0x7150) & 0xFF7FFF7FU;
    const unsigned signs = (v & 0x80U) | ((v & 0x8000U) << 8);
    bias.bits            = 0x43004300U | signs;
    out.pair             = __hsub2_rn(biased.pair, bias.pair);
    return out.bits;
}

// The FP32 half `h` (0, 1) of a 32-bit word of two FP16 scales.
__device__ __forceinline__ float scale_half(unsigned word, int h) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h == 0 ? word & 0xFFFFU : word >> 16)));
}

template <int NTiles>
__device__ __forceinline__ void compute_slice(const Slice& s, int warp, int lane, unsigned char* buffer, const bf16* xs,
                                              float (&total)[NTiles][4]) {
    const int r = lane >> 2, j = lane & 3;
#pragma unroll
    for (int n = 0; n < NTiles; ++n) { total[n][0] = total[n][1] = total[n][2] = total[n][3] = 0.0F; }
#pragma unroll
    for (int round = 0; round < 2; ++round) {
        // This round's half of every row: lanes whose pieces lie in it store them (row 2 i + l / 16, 16 (l % 8)).
        if (((lane & 15) >> 3) == round) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                *reinterpret_cast<uint4*>(buffer + (2 * i + (lane >> 4)) * kRoundStride + 16 * (lane & 7)) = s.piece[i];
            }
        }
        __syncwarp();
#pragma unroll
        for (int gg = 0; gg < kRoundGroups; ++gg) {
            const int group = round * kRoundGroups + gg;       // within the slice
            const int g     = warp * kSliceGroups + group;     // within the row
            const uint2 w0  = *reinterpret_cast<const uint2*>(buffer + r * kRoundStride + kGroup * gg + 8 * j);
            const uint2 w1  = *reinterpret_cast<const uint2*>(buffer + (r + 8) * kRoundStride + kGroup * gg + 8 * j);
            const unsigned word_index = static_cast<unsigned>(group >> 1);
            const unsigned sw0 = __shfl_sync(0xFFFFFFFFU, (&s.scales.x)[word_index], r);
            const unsigned sw1 = __shfl_sync(0xFFFFFFFFU, (&s.scales.x)[word_index], r + 8);
            const float scale0 = scale_half(sw0, group & 1), scale1 = scale_half(sw1, group & 1);
            float part[NTiles][4] = {};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const unsigned c0 = sub == 0 ? w0.x : w0.y, c1 = sub == 0 ? w1.x : w1.y;
                const unsigned a0 = bf16_pair_from_s8(c0), a2 = bf16_pair_from_s8(c0 >> 16);
                const unsigned a1 = bf16_pair_from_s8(c1), a3 = bf16_pair_from_s8(c1 >> 16);
#pragma unroll
                for (int n = 0; n < NTiles; ++n) {
                    const uint2 b = *reinterpret_cast<const uint2*>(xs + static_cast<std::size_t>(n * 8 + r) * kXStride +
                                                                    g * kGroup + 8 * j + 4 * sub);
                    mma_bf16(part[n][0], part[n][1], part[n][2], part[n][3], a0, a1, a2, a3, b.x, b.y);
                }
            }
#pragma unroll
            for (int n = 0; n < NTiles; ++n) {
                total[n][0] = fmaf(scale0, part[n][0], total[n][0]);
                total[n][1] = fmaf(scale0, part[n][1], total[n][1]);
                total[n][2] = fmaf(scale1, part[n][2], total[n][2]);
                total[n][3] = fmaf(scale1, part[n][3], total[n][3]);
            }
        }
        __syncwarp(); // every lane has read this round before the next round's stores
    }
}

template <int NTiles, bool Listed>
__device__ __forceinline__ void finish_tile(const float (&total)[NTiles][4], int warp, int lane, int tile, int rows,
                                            int columns, int vocab_rows, int cap,
                                            const std::int32_t* __restrict__ entries,
                                            const std::int32_t* __restrict__ counts, float* sums,
                                            float* __restrict__ out) {
    const int r = lane >> 2, j = lane & 3;
    __syncthreads(); // every warp has read its transpose buffer: the sums take it over
#pragma unroll
    for (int n = 0; n < NTiles; ++n) {
        float* base = sums + (warp * kTileRows) * kMaxColumns + n * 8 + 2 * j;
        base[r * kMaxColumns]           = total[n][0];
        base[r * kMaxColumns + 1]       = total[n][1];
        base[(r + 8) * kMaxColumns]     = total[n][2];
        base[(r + 8) * kMaxColumns + 1] = total[n][3];
    }
    __syncthreads();
    const int t = static_cast<int>(threadIdx.x), row = t / kMaxColumns, column = t % kMaxColumns;
    const int out_row = tile * kTileRows + row;
    if (column < columns && out_row < rows) {
        float sum = sums[row * kMaxColumns + column];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) { sum += sums[(w * kTileRows + row) * kMaxColumns + column]; }
        if constexpr (Listed) {
            const int col_tile = out_row / cap;
            const int entry_i  = out_row % cap;
            if (column == col_tile && entry_i < __ldcg(counts + col_tile)) {
                out[static_cast<std::size_t>(column) * vocab_rows + __ldcg(entries + out_row)] = sum;
            }
        } else {
            out[static_cast<std::size_t>(column) * rows + out_row] = sum;
        }
    }
    __syncthreads(); // the sums are read before the next tile's transpose overwrites them
}

template <int NTiles, bool Listed>
__global__ void __launch_bounds__(kThreads, 1)
    projection_q8_mma_kernel(const bf16* __restrict__ x, int columns, int rows, int padded_k, int vocab_rows, int cap,
                             const std::int8_t* __restrict__ codes, const __half* __restrict__ scales,
                             const std::int32_t* __restrict__ entries, const std::int32_t* __restrict__ counts,
                             float* __restrict__ out) {
    if constexpr (Listed) { pdl::enter(); }
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* xs              = reinterpret_cast<bf16*>(smem);                           // [NTiles * 8][kXStride]
    unsigned char* buffer = smem + static_cast<std::size_t>(NTiles) * 8 * kXStride * sizeof(bf16); // [warps][16][160]
    float* sums           = reinterpret_cast<float*>(buffer);                       // aliases the buffers
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    const int tiles = (rows + kTileRows - 1) / kTileRows;
    int tile        = static_cast<int>(blockIdx.x);
    const int step  = static_cast<int>(gridDim.x);
    const auto active = [&](int t) {
        if constexpr (!Listed) {
            return t < tiles;
        } else {
            return t < tiles && (t * kTileRows) % cap < __ldcg(counts + (t * kTileRows) / cap);
        }
    };
    Slice a, b;
    if (active(tile)) { load_slice<Listed>(a, codes, scales, padded_k, rows, entries, tile, warp, lane, policy); }
    // x: columns past the call's are zero, so their MMA columns are zero and are not written.
    for (int i = static_cast<int>(threadIdx.x); i < NTiles * 8 * (kK / 8); i += kThreads) {
        const int t = i / (kK / 8), chunk = i % (kK / 8);
        uint4 v     = make_uint4(0U, 0U, 0U, 0U);
        if (t < columns) { v = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * kK)[chunk]; }
        *reinterpret_cast<uint4*>(xs + static_cast<std::size_t>(t) * kXStride + 8 * chunk) = v;
    }
    __syncthreads();
    unsigned char* mine = buffer + warp * kWarpBuffer;
    float total[NTiles][4];
    for (; tile < tiles; tile += 2 * step) {
        if (active(tile + step)) {
            load_slice<Listed>(b, codes, scales, padded_k, rows, entries, tile + step, warp, lane, policy);
        }
        if (active(tile)) {
            compute_slice<NTiles>(a, warp, lane, mine, xs, total);
            finish_tile<NTiles, Listed>(total, warp, lane, tile, rows, columns, vocab_rows, cap, entries, counts, sums,
                                        out);
        }
        if (tile + step >= tiles) { break; }
        if (active(tile + 2 * step)) {
            load_slice<Listed>(a, codes, scales, padded_k, rows, entries, tile + 2 * step, warp, lane, policy);
        }
        if (active(tile + step)) {
            compute_slice<NTiles>(b, warp, lane, mine, xs, total);
            finish_tile<NTiles, Listed>(total, warp, lane, tile + step, rows, columns, vocab_rows, cap, entries, counts,
                                        sums, out);
        }
    }
}

template <int NTiles, bool Listed>
void launch(const bf16* x, int columns, int rows, int padded_k, int vocab_rows, int cap, const std::int8_t* codes,
            const __half* scales, const std::int32_t* entries, const std::int32_t* counts, float* out,
            cudaStream_t stream) {
    constexpr int kShared = NTiles * 8 * kXStride * static_cast<int>(sizeof(bf16)) + kWarps * kWarpBuffer;
    static const bool configured = cudaFuncSetAttribute(projection_q8_mma_kernel<NTiles, Listed>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kShared) ==
                                   cudaSuccess;
    if (!configured) { throw std::runtime_error("projection_q8_mma: shared memory could not be configured"); }
    static const int sms = [] {
        int device = 0, count = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }();
    const int tiles = (rows + kTileRows - 1) / kTileRows;
    const int grid  = std::max(1, std::min(tiles, sms));
    if constexpr (Listed) {
        CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kThreads), kShared, stream},
                                        projection_q8_mma_kernel<NTiles, true>, x, columns, rows, padded_k, vocab_rows,
                                        cap, codes, scales, entries, counts, out));
    } else {
        projection_q8_mma_kernel<NTiles, false><<<grid, kThreads, kShared, stream>>>(
            x, columns, rows, padded_k, vocab_rows, cap, codes, scales, entries, counts, out);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

bool projection_q8_mma_supported(int rows, int k, int padded_k, int columns) noexcept {
    return rows > 0 && columns >= 1 && k == kK && padded_k == kK;
}

bool projection_q8_mma_route_supported(int rows, int k, int padded_k, int columns) noexcept {
    return rows >= kQ8MmaMinRows && projection_q8_mma_supported(rows, k, padded_k, columns);
}

void projection_q8_mma(const bf16* x, int k, int padded_k, int columns, int rows, const std::int8_t* codes,
                       const __half* scales, float* out, cudaStream_t stream) {
    if (!projection_q8_mma_supported(rows, k, padded_k, columns)) {
        throw std::invalid_argument("projection_q8_mma: unsupported geometry");
    }
    // A wider call in launches of 16 columns (a column's arithmetic does not depend on its place in the launch, so the
    // call stays column-invariant at every width); each launch reads the whole head, as the narrow kernel's 8-column
    // CTAs do.
    for (int first = 0; first < columns; first += kMaxColumns) {
        const int n = std::min(kMaxColumns, columns - first);
        const bf16* xc = x + static_cast<std::size_t>(first) * k;
        float* oc      = out + static_cast<std::size_t>(first) * rows;
        if (n <= 8) {
            launch<1, false>(xc, n, rows, padded_k, 0, 0, codes, scales, nullptr, nullptr, oc, stream);
        } else {
            launch<2, false>(xc, n, rows, padded_k, 0, 0, codes, scales, nullptr, nullptr, oc, stream);
        }
    }
}

void projection_q8_mma_listed(const bf16* x, int k, int padded_k, int columns, int vocab_rows,
                              const std::int8_t* codes, const __half* scales, const std::int32_t* entries,
                              const std::int32_t* counts, std::int32_t cap, float* out, cudaStream_t stream) {
    if (!projection_q8_mma_supported(vocab_rows, k, padded_k, columns) || columns > kMaxColumns || cap <= 0 ||
        cap % kTileRows != 0) {
        throw std::invalid_argument("projection_q8_mma_listed: unsupported geometry");
    }
    const int rows = columns * cap;
    if (columns <= 8) {
        launch<1, true>(x, columns, rows, padded_k, vocab_rows, cap, codes, scales, entries, counts, out, stream);
    } else {
        launch<2, true>(x, columns, rows, padded_k, vocab_rows, cap, codes, scales, entries, counts, out, stream);
    }
}

} // namespace infernix::ops::detail
