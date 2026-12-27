// The 5,120- and 6,656-wide screened heads (include/infernix/ops/screened_head.h, screened_head_topk and screened_head_fit):
// the top sixteen rows of a vocabulary head per column, every row scored from a 2-bit copy fitted at load and the
// rows near each column's best rescored exactly (candidates RV-41: the DFlash2 drafters' proposal heads, Qwen3.8-27B's and
// Muse Glimmer 1.5's).
//
// Cost model (RTX 5090): the screen streams 1,440 bytes per row (2.25 bits a weight) against the FP8 row head's
// 5,122 or the NVFP4 head's 2,880 (248,320 rows: 357.6 MB against 1.27 GB or 715 MB) at the DRAM roofline; the
// rescore reads at most `rescored` rows a column.
//
// Kernels, in launch order:
//   (At 5,120; struct Wide gives 6,656's ring and pass.)
//   screen    one pass per 32 columns (a call of T columns makes ceil(T / 32) passes, each streaming the whole
//             screen): persistent CTAs (one per SM), eight warps splitting K per 16-row item (warp w takes groups
//             [10w, 10w + 10)), a three-stage cp.async ring of items (23.3 KB each). Unlike the 2,560-wide screen,
//             whose columns sit in shared memory, each thread holds its K slice of the int8 columns in registers
//             (40 registers per 8-column tile; 120, 183, 245 and 255 in all at one to four tiles): 16 columns of
//             5,120 bytes would leave no room for the ring in 99 KB. At four tiles the eight warps' partial sums take
//             the item's own ring stage once every warp has read it (the ring, the column scales and a buffer of their
//             own would not fit). Per column it keeps the CTA's best kListLength rows.
//   rescore   up to eight CTAs per column of the call: each finds the rows to rescore (select_rows) and gives its share of
//             them their exact scores (FP32 sums of the decoded head row times the column, a warp per row). A row of the
//             grouped NVFP4 head lies in 416 units of 144 bytes, 66 KB of sectors: one CTA a column asked for its
//             64 rows a few words after another and took 71 us of a Muse Glimmer proposal (trace of 20 December 2026).
//   rank      one warp per column: the sixteen best by (score, lower row).
// The fit (screened_head_fit): one thread per 64-weight group of a decoded head row: the binary16 scale of least
// squared error over a sweep of the group's max-abs times [0.3, 1] in both signs (and the least-squares scale of the
// max-abs codes), its codes in {-2, -1, 0, 1}, then the scale stretched to keep the group's norm (the converter's
// grouped_mse_norm, tools/convert/quantization/groupwise.py, with a coarser candidate set).

#include "infernix/ops/screened_head.h"
#include "ops/screened_head/screened_head_launch.h"
#include "ops/screened_head/screened_head_select.cuh"

#include "core/device.h"
#include "core/layout.h"
#include "core/pdl.cuh"
#include "ops/common/bytes.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using namespace detail::screened_head;
using bf16 = __nv_bfloat16;

constexpr int kWarps        = 8;      // K split of an item
constexpr int kThreads      = kWarps * 32;
constexpr int kItemRows     = 16;     // one m16 row tile
constexpr int kSharedBudget = 101376; // a CTA's dynamic shared memory on sm_120 (99 KB)

// A width's item: its K split over the warps, its stage of the ring (16 rows of codes, then their scales), the ring's
// stages, and the 8-column tiles of a pass: what the registers (Tiles * kWarpGroups * 4 of the columns' int8 copy a
// thread) and the shared memory hold. 5,120: three stages, 32 columns. 6,656: two stages of 30.2 KB, 24 columns.
template <int K>
struct Wide {
    static constexpr int kGroups         = K / 64; // weight groups of 64 per row
    static constexpr int kWarpGroups     = kGroups / kWarps;
    static constexpr int kCodeRowBytes   = K / 4;              // four 2-bit codes per byte
    static constexpr int kCodePitch      = kCodeRowBytes + 16; // rows g and g + 8 of a quad's word on distinct banks
    static constexpr int kScaleRowBytes  = kGroups * 2;
    static constexpr int kStageCodeBytes = kItemRows * kCodePitch;
    static constexpr int kStageBytes     = kStageCodeBytes + kItemRows * kScaleRowBytes;
    static constexpr int kStages         = K == kScreenedTopkHidden ? 3 : 2;
    static constexpr int kPassTiles      = K == kScreenedTopkHidden ? 4 : 3;
    static_assert(kGroups % kWarps == 0 && kStageBytes % 16 == 0 && kStageCodeBytes % 16 == 0);
};

// The eight warps' partial sums of an item (then its scores), and whether they take the item's ring stage.
template <int Tiles>
constexpr int kPartialBytes = kWarps * kItemRows * Tiles * 8 * 4;
template <int K, int Tiles>
constexpr bool kPartialsInStage =
    Wide<K>::kStages * Wide<K>::kStageBytes + Tiles * 8 * Wide<K>::kGroups * 8 + kPartialBytes<Tiles> > kSharedBudget;

// Dynamic shared memory of the screen: the item ring, each (column, group)'s FP32 scale and twice its code sum, and
// (unless they take the item's stage) the partial sums.
template <int K, int Tiles>
constexpr int wide_screen_shared_bytes() {
    constexpr int C = Tiles * 8;
    return Wide<K>::kStages * Wide<K>::kStageBytes + C * Wide<K>::kGroups * 8 + (kPartialsInStage<K, Tiles> ? 0 : kPartialBytes<Tiles>);
}
template <int K>
constexpr bool kScreenFits = wide_screen_shared_bytes<K, Wide<K>::kPassTiles>() <= kSharedBudget &&
                             kPartialBytes<Wide<K>::kPassTiles> <= Wide<K>::kStageBytes;
static_assert(!kPartialsInStage<kScreenedTopkHidden, 2> && !kPartialsInStage<kScreenedTopkWideHidden, 3>,
              "only the four-tile screen puts its partials in a stage");
static_assert(kScreenFits<kScreenedTopkHidden> && kScreenFits<kScreenedTopkWideHidden>,
              "the screen's ring, scales and partials fit one CTA");

struct WideScreenParams {
    const bf16* x;              // [K, T]
    const std::uint8_t* codes;  // [R, K / 4]
    const std::uint8_t* scales; // [R, K / 64] binary16
    std::int32_t rows;          // R, a multiple of 16
    std::int32_t valid_rows;
    std::int32_t columns;       // T
    float2* lists;              // [T][grid][kListLength]: (score, row bits)
};

// Thread (warp w, quad g, lane t) holds, for its tile nt's column c = 8 nt + g and each of its groups
// j (group 10 w + j), chunk t of the group's int8 copy in the MMA's K order: byte 4f + b holds the value 4b + f of
// the chunk (the 2,560-wide screen's quantize_columns layout). The quad's four chunks are the whole group, so its
// max-abs and code sum reduce over the quad; lane t = 0 publishes the group's (scale, twice the code sum).
template <int K, int Tiles>
__device__ __forceinline__ void quantize_registers(const WideScreenParams& p, int warp, int g, int t,
                                                   uint4 (&xr)[Wide<K>::kWarpGroups][Tiles], float2* xs) {
#pragma unroll
    for (int nt = 0; nt < Tiles; ++nt) {
        const int column = nt * 8 + g;
#pragma unroll
        for (int j = 0; j < Wide<K>::kWarpGroups; ++j) {
            const int group = warp * Wide<K>::kWarpGroups + j;
            float v[16];
            if (column < p.columns) {
                const auto* source = reinterpret_cast<const uint4*>(p.x + static_cast<std::size_t>(column) * K +
                                                                    group * 64 + t * 16);
                const uint4 a = __ldcg(source), b = __ldcg(source + 1);
                const bf16* lo = reinterpret_cast<const bf16*>(&a);
                const bf16* hi = reinterpret_cast<const bf16*>(&b);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i]     = __bfloat162float(lo[i]);
                    v[8 + i] = __bfloat162float(hi[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) { v[i] = 0.0f; }
            }
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
            int q[16];
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                q[i] = max(-127, min(127, __float2int_rn(v[i] * inverse)));
                sum += q[i];
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const auto word = [&](int f) {
                return (static_cast<std::uint32_t>(q[f]) & 0xFFu) | ((static_cast<std::uint32_t>(q[4 + f]) & 0xFFu) << 8) |
                       ((static_cast<std::uint32_t>(q[8 + f]) & 0xFFu) << 16) |
                       ((static_cast<std::uint32_t>(q[12 + f]) & 0xFFu) << 24);
            };
            xr[j][nt] = make_uint4(word(0), word(1), word(2), word(3));
            if (t == 0) { xs[column * Wide<K>::kGroups + group] = make_float2(amax / 127.0f, static_cast<float>(2 * sum)); }
        }
    }
}

// One persistent CTA per SM over 16-row items i = blockIdx.x + k * gridDim.x. A column's lists depend on that column
// alone (its own int8 copy, a fixed grid).
template <int K, int Tiles>
__global__ void __launch_bounds__(kThreads, 1) wide_screen_kernel(WideScreenParams p) {
    extern __shared__ __align__(16) std::uint8_t shared[];
    constexpr int C      = Tiles * 8;
    std::uint8_t* stages  = shared;
    float2* xs            = reinterpret_cast<float2*>(shared + Wide<K>::kStages * Wide<K>::kStageBytes);
    float* partial_buffer = reinterpret_cast<float*>(xs + C * Wide<K>::kGroups);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int items = p.rows / kItemRows;
    const int first = static_cast<int>(blockIdx.x), stride = static_cast<int>(gridDim.x);
    const int mine  = first < items ? (items - first + stride - 1) / stride : 0;

    // Item k of this CTA into stage k % Wide<K>::kStages: 16 contiguous code rows (into padded rows) and their scales.
    const auto issue = [&](int k) {
        const std::size_t item = static_cast<std::size_t>(first) + static_cast<std::size_t>(k) * stride;
        std::uint8_t* stage    = stages + (k % Wide<K>::kStages) * Wide<K>::kStageBytes;
        const std::uint8_t* code_source  = p.codes + item * (kItemRows * Wide<K>::kCodeRowBytes);
        const std::uint8_t* scale_source = p.scales + item * (kItemRows * Wide<K>::kScaleRowBytes);
        for (int c = tid; c < kItemRows * Wide<K>::kCodeRowBytes / 16; c += kThreads) {
            const int row = c / (Wide<K>::kCodeRowBytes / 16), part = c % (Wide<K>::kCodeRowBytes / 16);
            cp_async<16, Cache::cg>(stage + row * Wide<K>::kCodePitch + part * 16, code_source + c * 16);
        }
        for (int c = tid; c < kItemRows * Wide<K>::kScaleRowBytes / 16; c += kThreads) {
            cp_async<16, Cache::cg>(stage + Wide<K>::kStageCodeBytes + c * 16, scale_source + c * 16);
        }
    };

    // The codes and scales are immutable: the first items stream in before the wait.
#pragma unroll
    for (int k = 0; k < Wide<K>::kStages - 1; ++k) {
        if (k < mine) { issue(k); }
        cp_commit();
    }
    pdl::enter_streaming();
    uint4 xr[Wide<K>::kWarpGroups][Tiles];
    quantize_registers<K, Tiles>(p, warp, g, t, xr, xs);

    // Thread c < T keeps column c's best rows (descending).
    float best[kListLength];
    int best_row[kListLength];
#pragma unroll
    for (int j = 0; j < kListLength; ++j) {
        best[j]     = negative_infinity();
        best_row[j] = INT_MAX;
    }

    for (int k = 0; k < mine; ++k) {
        cp_wait<Wide<K>::kStages - 2>();
        __syncthreads(); // item k landed (and, at k = 0, every column scale); item k - 1's stage and scores are done
        if (k + Wide<K>::kStages - 1 < mine) { issue(k + Wide<K>::kStages - 1); }
        cp_commit();
        const std::uint8_t* stage = stages + (k % Wide<K>::kStages) * Wide<K>::kStageBytes;
        const auto* scales        = reinterpret_cast<const __half*>(stage + Wide<K>::kStageCodeBytes);
        float acc[Tiles][4];
#pragma unroll
        for (int nt = 0; nt < Tiles; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
#pragma unroll
        for (int j = 0; j < Wide<K>::kWarpGroups; ++j) {
            const int group = warp * Wide<K>::kWarpGroups + j;
            // Word t of the group in rows g and g + 8, each 2-bit code moved to its level c + 2 in [0, 3].
            const std::uint32_t w0 =
                *reinterpret_cast<const std::uint32_t*>(stage + g * Wide<K>::kCodePitch + group * 16 + t * 4) ^ 0xAAAAAAAAu;
            const std::uint32_t w1 =
                *reinterpret_cast<const std::uint32_t*>(stage + (g + 8) * Wide<K>::kCodePitch + group * 16 + t * 4) ^
                0xAAAAAAAAu;
            const float s0 = __half2float(scales[g * Wide<K>::kGroups + group]);
            const float s1 = __half2float(scales[(g + 8) * Wide<K>::kGroups + group]);
            constexpr std::uint32_t kLevels = 0x03030303u;
#pragma unroll
            for (int nt = 0; nt < Tiles; ++nt) {
                const uint4 b = xr[j][nt];
                int c0, c1, c2, c3;
                mma_s8s8_k32_zero(c0, c1, c2, c3, w0 & kLevels, w1 & kLevels, (w0 >> 2) & kLevels, (w1 >> 2) & kLevels,
                                  b.x, b.y);
                mma_s8(c0, c1, c2, c3, (w0 >> 4) & kLevels, (w1 >> 4) & kLevels, (w0 >> 6) & kLevels,
                       (w1 >> 6) & kLevels, b.z, b.w);
                // sum c x = sum (c + 2) x - 2 sum x, all exact in int32 and float.
                const float2 x0 = xs[(nt * 8 + 2 * t) * Wide<K>::kGroups + group];
                const float2 x1 = xs[(nt * 8 + 2 * t + 1) * Wide<K>::kGroups + group];
                acc[nt][0] = fmaf(s0 * x0.x, static_cast<float>(c0) - x0.y, acc[nt][0]);
                acc[nt][1] = fmaf(s0 * x1.x, static_cast<float>(c1) - x1.y, acc[nt][1]);
                acc[nt][2] = fmaf(s1 * x0.x, static_cast<float>(c2) - x0.y, acc[nt][2]);
                acc[nt][3] = fmaf(s1 * x1.x, static_cast<float>(c3) - x1.y, acc[nt][3]);
            }
        }
        // At four tiles the partials overwrite item k's stage once every warp has read its codes and scales; the next
        // item into that stage (k + Wide<K>::kStages) is issued after the next iteration's first barrier.
        float* partial = partial_buffer;
        if constexpr (kPartialsInStage<K, Tiles>) {
            __syncthreads();
            partial = reinterpret_cast<float*>(stages + (k % Wide<K>::kStages) * Wide<K>::kStageBytes);
        }
        float* own = partial + warp * kItemRows * C;
#pragma unroll
        for (int nt = 0; nt < Tiles; ++nt) {
            own[g * C + nt * 8 + 2 * t]           = acc[nt][0];
            own[g * C + nt * 8 + 2 * t + 1]       = acc[nt][1];
            own[(g + 8) * C + nt * 8 + 2 * t]     = acc[nt][2];
            own[(g + 8) * C + nt * 8 + 2 * t + 1] = acc[nt][3];
        }
        __syncthreads();
        const int row0 = (first + k * stride) * kItemRows;
        for (int e = tid; e < kItemRows * C; e += kThreads) {
            float v = partial[e];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) { v += partial[w * kItemRows * C + e]; }
            partial[e] = v;
        }
        __syncthreads();
        if (tid < p.columns) {
#pragma unroll 4
            for (int r = 0; r < kItemRows; ++r) {
                const int row = row0 + r;
                if (row < p.valid_rows) { list_insert(best, best_row, partial[r * C + tid], row); }
            }
        }
    }
    pdl::trigger_dependents();
    if (tid < p.columns) {
        float2* list = p.lists + (static_cast<std::size_t>(tid) * gridDim.x + blockIdx.x) * kListLength;
#pragma unroll
        for (int j = 0; j < kListLength; ++j) { list[j] = make_float2(best[j], __int_as_float(best_row[j])); }
    }
}

// ---- The head's rows, decoded

enum class HeadRows : std::int32_t { Fp8Bf16, Fp8F32, Q8, Q8G128, Nvfp4, Rg16, Bf16 }; // Bf16: the fit's alone

struct HeadView {
    const std::uint8_t* codes;
    const void* scales;
    HeadRows kind;
    std::int32_t pitch; // a row's code bytes (q8: its padded K; NVFP4: K / 2); RG16: unused
    float alpha;        // NVFP4: the matrix coefficient (nvfp4_a16_alpha); RG16: the matrix's multiplier
    std::int32_t k;     // the head's width (NVFP4: its block scales' row stride; RG16: its units')
};

__device__ __forceinline__ float fp8_value(std::uint8_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3)));
}

__device__ __forceinline__ float row_scale(const HeadView& h, std::int64_t row) {
    return h.kind == HeadRows::Fp8Bf16 ? __bfloat162float(static_cast<const bf16*>(h.scales)[row])
                                       : static_cast<const float*>(h.scales)[row];
}

// Eight consecutive weights of a row as they are stored: their codes, and the bits of the scale they share.
struct Stored8 {
    uint2 codes;
    std::uint32_t scale;
};

// Those of `row` from element k (a multiple of 8): FP8 codes and the row scale, q8 codes and their group scale, or NVFP4 E2M1
// codes (low nibble first) and their 16-weight block's E4M3 scale byte. An RG16 head's block b of row r is in the 144-byte unit
// (r / 16, b): element j's code the low (r % 16 < 8) or high nibble of byte 32 (j / 4) + 4 (r % 8) + j % 4, its scale byte
// 128 + r % 16.
template <HeadRows Kind>
__device__ __forceinline__ Stored8 fetch8(const HeadView& h, std::int64_t row, int k) {
    if constexpr (Kind == HeadRows::Nvfp4) {
        return {make_uint2(__ldg(reinterpret_cast<const std::uint32_t*>(h.codes + row * h.pitch + k / 2)), 0U),
                __ldg(static_cast<const std::uint8_t*>(h.scales) + detail::nvfp4_scale_byte_offset(static_cast<int>(row), k / 16, h.k))};
    } else if constexpr (Kind == HeadRows::Rg16) {
        const std::uint8_t* unit = h.codes + (row / 16 * (h.k / 16) + k / 16) * 144;
        const int in_group       = static_cast<int>(row % 16);
        const auto* words        = reinterpret_cast<const std::uint32_t*>(unit + 32 * (k % 16 / 8 * 2) + 4 * (in_group % 8));
        return {make_uint2(__ldg(words), __ldg(words + 8)), __ldg(unit + 128 + in_group)};
    } else if constexpr (Kind == HeadRows::Q8 || Kind == HeadRows::Q8G128) {
        constexpr int kGroup = Kind == HeadRows::Q8 ? 32 : 128; // values a scale covers
        return {__ldg(reinterpret_cast<const uint2*>(h.codes + row * h.pitch + k)),
                __ldg(static_cast<const std::uint16_t*>(h.scales) + row * (h.pitch / kGroup) + k / kGroup)};
    } else {
        return {__ldg(reinterpret_cast<const uint2*>(h.codes + row * h.pitch + k)),
                static_cast<std::uint32_t>(__float_as_int(row_scale(h, row)))};
    }
}

// Their values: the codes times their scale (exact in FP32 for NVFP4, then times the matrix coefficient, one rounded product).
template <HeadRows Kind>
__device__ __forceinline__ void values8(const HeadView& h, std::int64_t row, const Stored8& stored, float (&w)[8]) {
    if constexpr (Kind == HeadRows::Nvfp4) {
        const float scale = detail::decode_nvfp4_e4m3(static_cast<std::uint8_t>(stored.scale));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 pair = detail::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(stored.codes.x >> (8 * j)));
            w[2 * j]          = __fmul_rn(__fmul_rn(pair.x, scale), h.alpha);
            w[2 * j + 1]      = __fmul_rn(__fmul_rn(pair.y, scale), h.alpha);
        }
    } else if constexpr (Kind == HeadRows::Rg16) {
        const int shift   = static_cast<int>(row % 16) < 8 ? 0 : 4;
        const float scale = detail::decode_nvfp4_e4m3(static_cast<std::uint8_t>(stored.scale));
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const std::uint32_t word = ((q == 0 ? stored.codes.x : stored.codes.y) >> shift) & 0x0F0F0F0Fu;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint32_t codes = word >> (16 * j);
                const float2 pair = detail::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((codes & 0xFu) | ((codes >> 4) & 0xF0u)));
                w[4 * q + 2 * j]     = __fmul_rn(__fmul_rn(pair.x, scale), h.alpha);
                w[4 * q + 2 * j + 1] = __fmul_rn(__fmul_rn(pair.y, scale), h.alpha);
            }
        }
    } else if constexpr (Kind == HeadRows::Q8 || Kind == HeadRows::Q8G128) {
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(stored.scale)));
#pragma unroll
        for (int j = 0; j < 8; ++j) { w[j] = static_cast<float>(signed_byte_of(stored.codes, j)) * scale; }
    } else {
        const float scale = __int_as_float(static_cast<int>(stored.scale));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = fp8_value(static_cast<std::uint8_t>((j < 4 ? stored.codes.x : stored.codes.y) >> (8 * (j & 3)))) * scale;
        }
    }
}

__device__ __forceinline__ void decode8(const HeadView& h, std::int64_t row, int k, float (&w)[8]) {
    switch (h.kind) {
    case HeadRows::Nvfp4: values8<HeadRows::Nvfp4>(h, row, fetch8<HeadRows::Nvfp4>(h, row, k), w); break;
    case HeadRows::Rg16: values8<HeadRows::Rg16>(h, row, fetch8<HeadRows::Rg16>(h, row, k), w); break;
    case HeadRows::Q8: values8<HeadRows::Q8>(h, row, fetch8<HeadRows::Q8>(h, row, k), w); break;
    case HeadRows::Q8G128: values8<HeadRows::Q8G128>(h, row, fetch8<HeadRows::Q8G128>(h, row, k), w); break;
    case HeadRows::Fp8Bf16: values8<HeadRows::Fp8Bf16>(h, row, fetch8<HeadRows::Fp8Bf16>(h, row, k), w); break;
    case HeadRows::Fp8F32: values8<HeadRows::Fp8F32>(h, row, fetch8<HeadRows::Fp8F32>(h, row, k), w); break;
    }
}

// The exact score of `row` for the column in `x` (shared memory): lane l sums chunks l, l + 32, ... of eight weights
// in order with fmaf, then the xor butterfly. Half of the lane's words are asked for before the first is used: they come
// from all over the head, a round trip to memory each.
template <int K, HeadRows Kind>
__device__ __forceinline__ float exact_row_as(const HeadView& h, std::int64_t row, const bf16* x, int lane) {
    constexpr int kChunks = K / 8 / 32, kBatch = kChunks / 2;
    static_assert(kChunks % 2 == 0);
    float sum = 0.0f;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        Stored8 stored[kBatch];
#pragma unroll
        for (int i = 0; i < kBatch; ++i) { stored[i] = fetch8<Kind>(h, row, (lane + 32 * (half * kBatch + i)) * 8); }
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            float w[8];
            values8<Kind>(h, row, stored[i], w);
            const uint4 xp = *reinterpret_cast<const uint4*>(x + (lane + 32 * (half * kBatch + i)) * 8);
            const bf16* xv = reinterpret_cast<const bf16*>(&xp);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sum = fmaf(w[j], __bfloat162float(xv[j]), sum); }
        }
    }
    return warp_butterfly(sum);
}
template <int K>
__device__ __forceinline__ float exact_row(const HeadView& h, std::int64_t row, const bf16* x, int lane) {
    switch (h.kind) {
    case HeadRows::Nvfp4: return exact_row_as<K, HeadRows::Nvfp4>(h, row, x, lane);
    case HeadRows::Rg16: return exact_row_as<K, HeadRows::Rg16>(h, row, x, lane);
    case HeadRows::Q8: return exact_row_as<K, HeadRows::Q8>(h, row, x, lane);
    case HeadRows::Q8G128: return exact_row_as<K, HeadRows::Q8G128>(h, row, x, lane);
    case HeadRows::Fp8Bf16: return exact_row_as<K, HeadRows::Fp8Bf16>(h, row, x, lane);
    default: return exact_row_as<K, HeadRows::Fp8F32>(h, row, x, lane);
    }
}

// ---- Selection and rescore (up to kRescoreParts CTAs per column), then the sixteen (a warp per column)

constexpr int kRescoreParts = 8;

struct TopkParams {
    const bf16* x;
    HeadView head;
    const float2* lists;
    std::int32_t grid;
    float margin;
    std::int32_t cap;
    float2* rescored; // [cap, T]: (exact score, row bits), row INT_MAX past the column's rows
};

template <int K>
struct TopkShared {
    SelectShared select;
    __align__(16) bf16 x[K];
};

// Block (column, part): every block of a column finds the same rows, each rescores its own.
template <int K>
__global__ void __launch_bounds__(kSelectThreads) wide_rescore_kernel(TopkParams p) {
    __shared__ TopkShared<K> s;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int column = static_cast<int>(blockIdx.x), part = static_cast<int>(blockIdx.y), parts = static_cast<int>(gridDim.y);
    pdl::enter();
    for (int i = tid; i < K / 8; i += kSelectThreads) {
        reinterpret_cast<uint4*>(s.x)[i] =
            __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<std::size_t>(column) * K) + i);
    }
    const int n = select_rows<kListLength>(p.lists + static_cast<std::size_t>(column) * p.grid * kListLength, p.grid, p.margin,
                              kScreenedTopkCandidates, p.cap, s.select);
    __syncthreads();
    float2* const rescored = p.rescored + static_cast<std::size_t>(column) * p.cap;
    for (int e = part + parts * warp; e < p.cap; e += parts * kSelectWarps) { // entry e is one warp's
        const int row  = e < n ? s.select.rows[e] : INT_MAX;
        const float v  = e < n ? exact_row<K>(p.head, row, s.x, lane) : negative_infinity();
        if (lane == 0) { rescored[e] = make_float2(v, __int_as_float(row)); }
    }
}

// The sixteen among a column's rescored rows: the larger score, on ties the lower row; a column with fewer than
// sixteen rescored rows (a small valid_rows: each CTA of the screen keeps at most 8 rows a column) repeats its last with a
// score of minus infinity (screened_head.h, Supported domain).
__global__ void __launch_bounds__(32) wide_rank_kernel(const float2* rescored, int cap, std::int32_t* ids, float* scores) {
    pdl::enter();
    const int lane = static_cast<int>(threadIdx.x), column = static_cast<int>(blockIdx.x);
    constexpr int kOwn = kMaxRescored / 32;
    float v[kOwn];
    int row[kOwn]; // INT_MAX: none, or taken already
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
        const int e = lane + 32 * i;
        const float2 entry = e < cap ? __ldcg(rescored + static_cast<std::size_t>(column) * cap + e)
                                     : make_float2(negative_infinity(), __int_as_float(INT_MAX));
        v[i]   = entry.x;
        row[i] = __float_as_int(entry.y);
    }
    int last = 0;
#pragma unroll 1
    for (int j = 0; j < kScreenedTopkCandidates; ++j) {
        float best = negative_infinity();
        int best_row = INT_MAX;
#pragma unroll
        for (int i = 0; i < kOwn; ++i) {
            if (row[i] != INT_MAX && ranks_above(v[i], row[i], best, best_row)) {
                best     = v[i];
                best_row = row[i];
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, offset);
            const int orow = __shfl_xor_sync(0xffffffffu, best_row, offset);
            if (ranks_above(ov, orow, best, best_row)) {
                best     = ov;
                best_row = orow;
            }
        }
#pragma unroll
        for (int i = 0; i < kOwn; ++i) { // a column's rows are distinct
            if (row[i] == best_row) { row[i] = INT_MAX; }
        }
        if (best_row != INT_MAX) { last = best_row; }
        if (lane == 0) {
            ids[static_cast<std::size_t>(column) * kScreenedTopkCandidates + j]    = last;
            scores[static_cast<std::size_t>(column) * kScreenedTopkCandidates + j] = best;
        }
    }
}

// ---- The fit

struct FitParams {
    HeadView head;
    std::int32_t rows;
    std::int32_t groups;  // K / 64
    std::uint8_t* codes;  // [R, K / 4]
    __half* scales;       // [R, K / 64]
};

constexpr int kSweep = 29; // the group's max-abs times 0.300, 0.325, ..., 1.000

// Every step of the fit is an explicitly rounded FP32 operation (no contraction), so its bytes are reproducible: the
// op test replays it on the host.
//
// Codes clamp(rint(w * fl32(1 / s)), -2, 1), as the converter encodes them.
__device__ __forceinline__ int q2_code(float w, float reciprocal) {
    return max(-2, min(1, __float2int_rn(__fmul_rn(w, reciprocal))));
}

__device__ __forceinline__ float q2_reciprocal(float scale) { return scale != 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f; }

// sum over the group of (w - c s)^2 in index order.
__device__ __forceinline__ float q2_error(const float (&w)[64], float scale) {
    const float reciprocal = q2_reciprocal(scale);
    float sse              = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float e = __fmaf_rn(-static_cast<float>(q2_code(w[i], reciprocal)), scale, w[i]);
        sse           = __fmaf_rn(e, e, sse);
    }
    return sse;
}

__global__ void __launch_bounds__(128) wide_fit_kernel(FitParams p) {
    const std::int64_t task = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (task >= static_cast<std::int64_t>(p.rows) * p.groups) { return; }
    const std::int64_t row = task / p.groups;
    const int group        = static_cast<int>(task % p.groups);
    float w[64];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float v[8];
        if (p.head.kind == HeadRows::Bf16) {
            const uint4 stored = __ldg(reinterpret_cast<const uint4*>(p.head.codes + row * p.head.pitch) + group * 8 + c);
            const bf16* values = reinterpret_cast<const bf16*>(&stored);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = __bfloat162float(values[j]); }
        } else {
            decode8(p.head, row, group * 64 + c * 8, v);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) { w[c * 8 + j] = v[j]; }
    }
    float amax = 0.0f, energy = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        amax   = fmaxf(amax, fabsf(w[i]));
        energy = __fmaf_rn(w[i], w[i], energy);
    }
    float scale = 0.0f;
    if (amax > 0.0f) {
        // The sweep in both signs (a negative scale puts the group's positive side on -2), then the least-squares
        // scale of the max-abs codes; the first least error wins.
        float best_error    = INFINITY;
        const auto consider = [&](float candidate) {
            const float rounded = __half2float(__float2half_rn(candidate));
            if (rounded == 0.0f || !isfinite(rounded)) { return; }
            const float error = q2_error(w, rounded);
            if (error < best_error) {
                best_error = error;
                scale      = rounded;
            }
        };
        for (int sign = 1; sign >= -1; sign -= 2) {
            for (int i = 0; i < kSweep; ++i) {
                const float factor = __fadd_rn(0.300f, __fmul_rn(0.025f, static_cast<float>(i)));
                consider(__fmul_rn(static_cast<float>(sign) * amax, factor));
            }
        }
        const float canonical = __half2float(__float2half_rn(amax));
        if (canonical > 0.0f && isfinite(canonical)) {
            const float base = __fdiv_rn(1.0f, canonical);
            float overlap = 0.0f, norm = 0.0f;
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                const float c = static_cast<float>(q2_code(w[i], base));
                overlap       = __fmaf_rn(w[i], c, overlap);
                norm          = __fmaf_rn(c, c, norm);
            }
            if (norm > 0.0f) { consider(__fdiv_rn(overlap, norm)); }
        }
    }
    // The codes at the chosen scale, and the scale stretched by sqrt(|w|^2 / <w, w_hat>) (w_hat = codes * scale).
    const float reciprocal = q2_reciprocal(scale);
    std::uint8_t* out = p.codes + row * (p.groups * 16) + group * 16;
    float overlap     = 0.0f;
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        std::uint32_t byte = 0;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int c = q2_code(w[4 * b + f], reciprocal);
            overlap     = __fmaf_rn(w[4 * b + f], __fmul_rn(static_cast<float>(c), scale), overlap);
            byte |= (static_cast<std::uint32_t>(c) & 3u) << (2 * f);
        }
        out[b] = static_cast<std::uint8_t>(byte);
    }
    float stretched = scale;
    if (overlap > 0.0f) {
        const float candidate = __fmul_rn(scale, __fsqrt_rn(__fdiv_rn(energy, overlap)));
        if (isfinite(__half2float(__float2half_rn(candidate)))) { stretched = candidate; }
    }
    p.scales[row * p.groups + group] = __float2half_rn(stretched);
}

// ---- Host side

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("screened_head (fit, top sixteen): " + message); }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The head [R, k]: the top sixteen's at a screened_topk_width, the fit's at any screened_head_fit_width.
HeadView head_view(const Weight& head, std::int32_t k) {
    const std::string shape = "[R, " + std::to_string(k) + "]";
    if (head.qtype == QType::NVFP4) {
        require(head.layout == QuantLayout::BlockScaleK16M128x4 && head.k == k && k % 64 == 0,
                "an NVFP4 head must be block_scale_k16_m128x4 " + shape);
        (void)detail::validate_nvfp4_weight(head, "screened_head NVFP4 head");
        return {static_cast<const std::uint8_t*>(head.qdata), head.scales, HeadRows::Nvfp4, k / 2,
                detail::nvfp4_a16_alpha(head), k};
    }
    if (head.qtype == QType::NVFP4_MUL) {
        require(head.layout == QuantLayout::Rg16 && head.k == k && k % 64 == 0 && head.n % 16 == 0 && head.qdata != nullptr &&
                    aligned16(head.qdata) && std::isfinite(head.weight_multiplier) && head.weight_multiplier > 0.0F,
                "an nvfp4_mul head must be nvfp4_rg16_v1 " + shape);
        return {static_cast<const std::uint8_t*>(head.qdata), nullptr, HeadRows::Rg16, 0, head.weight_multiplier, k};
    }
    if ((head.qtype == QType::FP8_E4M3FN_ROW_BF16 || head.qtype == QType::FP8_E4M3FN_ROW_F32) &&
        head.layout == QuantLayout::RowScale && head.k == k && head.padded_shape[1] == k && head.qdata != nullptr &&
        head.scales != nullptr && aligned16(head.qdata)) {
        return {static_cast<const std::uint8_t*>(head.qdata), head.scales,
                head.qtype == QType::FP8_E4M3FN_ROW_BF16 ? HeadRows::Fp8Bf16 : HeadRows::Fp8F32, k, 1.0f, k};
    }
    const bool wide = head.qtype == QType::Q8_G128_FP16;
    require((wide || head.qtype == QType::Q8_G32_FP16) && head.layout == QuantLayout::RowSplit && head.k == k &&
                head.padded_shape[1] % (wide ? 128 : 32) == 0 && head.padded_shape[1] >= k && head.qhigh == nullptr &&
                head.qdata != nullptr && head.scales != nullptr && aligned16(head.qdata),
            "the head must be an FP8 row-scaled, row-split q8_g32_fp16 or q8_g128_fp16, NVFP4 or nvfp4_rg16_v1 " + shape);
    return {static_cast<const std::uint8_t*>(head.qdata), head.scales, wide ? HeadRows::Q8G128 : HeadRows::Q8, head.padded_shape[1], 1.0f, k};
}

void validate_screen(const Weight& screen, std::int32_t rows, std::int32_t k) {
    require(screen.qtype == QType::Q2_G64_FP16 && screen.layout == QuantLayout::RowSplit && screen.k == k &&
                screen.padded_shape[1] == k && screen.n == rows && rows > 0 && rows % kItemRows == 0 &&
                screen.qdata != nullptr && screen.scales != nullptr && aligned16(screen.qdata) &&
                aligned16(screen.scales),
            "the screen must be a row-split q2_g64_fp16 [R, " + std::to_string(k) +
                "] of the head's rows, R a multiple of 16");
}

// One CTA per SM, at most kMaxGrid: fixed per device, so a column's lists do not depend on the call.
int wide_screen_grid(int items) {
    static std::array<std::atomic<int>, 64> grids{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const int slot = device >= 0 && device < 64 ? device : 0;
    int grid       = grids[slot].load(std::memory_order_acquire);
    if (grid == 0) {
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        grid = std::clamp(sms, 1, kMaxGrid);
        grids[slot].store(grid, std::memory_order_release);
    }
    return std::min(grid, items);
}

template <int K, int Tiles>
void launch_wide_screen(const WideScreenParams& p, int grid, cudaStream_t stream) {
    constexpr auto kernel = wide_screen_kernel<K, Tiles>;
    constexpr int bytes   = wide_screen_shared_bytes<K, Tiles>();
    static const cudaError_t configured =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    CUDA_CHECK(configured);
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kThreads), static_cast<std::size_t>(bytes), stream}, kernel, p));
}

// The call's screen in passes of at most Wide<K>::kPassTiles tiles, the last of the rest at the fewest; a column's lists
// depend on that column alone, whatever pass, tile width or call holds it.
template <int K>
void launch_passes(const WideScreenParams& call, int grid, cudaStream_t stream) {
    constexpr int kTiles = Wide<K>::kPassTiles;
    for (std::int32_t first = 0; first < call.columns; first += kTiles * 8) {
        WideScreenParams p = call;
        p.columns          = std::min<std::int32_t>(kTiles * 8, call.columns - first);
        p.x += static_cast<std::size_t>(first) * K;
        p.lists += static_cast<std::size_t>(first) * grid * kListLength;
        const int tiles = (p.columns + 7) / 8;
        if (tiles == 1) {
            launch_wide_screen<K, 1>(p, grid, stream);
        } else if (tiles == 2) {
            launch_wide_screen<K, 2>(p, grid, stream);
        } else if (tiles == 3) {
            launch_wide_screen<K, 3>(p, grid, stream);
        } else if constexpr (kTiles >= 4) {
            launch_wide_screen<K, 4>(p, grid, stream);
        }
    }
}

// The screen's lists and the rescored rows of a call.
struct TopkScratch {
    Tensor lists, rescored;
};
template <class Allocator>
TopkScratch allocate_topk(Allocator& allocator, std::int32_t columns, std::int32_t cap) {
    TopkScratch s;
    s.lists    = allocator.alloc(DType::FP32, {2 * kListLength, kMaxGrid, columns}, 256);
    s.rescored = allocator.alloc(DType::FP32, {2, cap, columns}, 256);
    return s;
}

void validate_topk_policy(const ScreenedHeadPolicy& policy) {
    require(std::isfinite(policy.margin) && policy.margin >= 0.0F, "the margin must be finite and non-negative");
    require(policy.rescored >= 32 && policy.rescored <= kMaxRescored && policy.rescored % 32 == 0,
            "rescored rows must be a multiple of 32 in [32, 256]");
}

} // namespace

std::size_t screened_head_screen_bytes(std::int32_t rows, std::int32_t width) {
    if (rows <= 0 || rows % kItemRows != 0 || !screened_head_fit_width(width)) {
        throw std::invalid_argument("screened_head_screen_bytes: rows a positive multiple of 16 and a screened width "
                                    "(6,656, 5,120, 3,072, 2,560, 2,304 or 2,048)");
    }
    return align256(static_cast<std::size_t>(rows) * (width / 4)) +
           align256(static_cast<std::size_t>(rows) * (width / 64) * 2);
}

Weight screened_head_screen(void* storage, std::int32_t rows, std::int32_t width) {
    if (storage == nullptr || !aligned16(storage) || rows <= 0 || rows % kItemRows != 0 ||
        !screened_head_fit_width(width)) {
        throw std::invalid_argument("screened_head_screen: aligned storage, rows a positive multiple of 16 and a "
                                    "screened width (6,656, 5,120, 3,072, 2,560, 2,304 or 2,048)");
    }
    const std::size_t code_bytes = align256(static_cast<std::size_t>(rows) * (width / 4));
    Weight w;
    w.payload         = storage;
    w.payload_bytes   = screened_head_screen_bytes(rows, width);
    w.qtype           = QType::Q2_G64_FP16;
    w.group_size      = 64;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = width;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = width;
    w.qdata           = storage;
    w.scales          = static_cast<const std::uint8_t*>(storage) + code_bytes;
    w.n               = rows;
    w.k               = width;
    w.group           = 64;
    w.layout          = QuantLayout::RowSplit;
    w.scale_dtype     = DType::FP16;
    return w;
}

void screened_head_fit(const Weight& head, const Weight& screen, cudaStream_t stream) {
    require(screened_head_fit_width(head.k), "the head's width must be 6,656, 5,120, 3,072, 2,560, 2,304 or 2,048");
    const bool rows = head.qtype == QType::BF16;
    require(!rows || (head.layout == QuantLayout::Contiguous && head.qdata != nullptr && aligned16(head.qdata)),
            "a BF16 head must be contiguous, aligned rows");
    const HeadView view = rows ? HeadView{static_cast<const std::uint8_t*>(head.qdata), nullptr, HeadRows::Bf16, 2 * head.k, 1.0f, head.k}
                               : head_view(head, head.k);
    validate_screen(screen, head.n, head.k);
    const FitParams p{.head   = view,
                      .rows   = head.n,
                      .groups = head.k / 64,
                      .codes  = static_cast<std::uint8_t*>(const_cast<void*>(screen.qdata)),
                      .scales = static_cast<__half*>(const_cast<void*>(screen.scales))};
    const std::int64_t tasks = static_cast<std::int64_t>(head.n) * p.groups;
    wide_fit_kernel<<<static_cast<unsigned>((tasks + 127) / 128), 128, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t screened_head_topk_workspace_bytes(std::int32_t max_columns, const ScreenedHeadPolicy& policy) {
    validate_topk_policy(policy);
    if (max_columns < 1) { throw std::invalid_argument("screened_head_topk workspace: columns must be positive"); }
    WorkspaceLayoutBuilder layout;
    (void)allocate_topk(layout, max_columns, policy.rescored);
    return layout.peak_bytes();
}

void screened_head_topk(const Tensor& x, const Weight& head, const Weight& screen, std::int32_t valid_rows,
                        const ScreenedHeadPolicy& policy, Tensor& candidate_ids, Tensor& candidate_scores,
                        WorkspaceArena& workspace, cudaStream_t stream) {
    validate_topk_policy(policy);
    const std::int32_t K = head.k, R = head.n;
    require(screened_topk_width(K), "the head's width must be 6,656 or 5,120");
    const HeadView view = head_view(head, K);
    validate_screen(screen, R, K);
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] == K && x.ne[2] == 1 &&
                x.ne[3] == 1 && x.ne[1] >= 1 && aligned16(x.data),
            "x must be contiguous, aligned BF16 [K, T] with T >= 1");
    const std::int32_t T = x.ne[1];
    require(valid_rows >= kScreenedTopkCandidates && valid_rows <= R, "valid_rows must be in [16, R]");
    require(candidate_ids.data != nullptr && candidate_ids.dtype == DType::I32 && candidate_ids.is_contiguous() &&
                candidate_ids.ne[0] == kScreenedTopkCandidates && candidate_ids.numel() == 16LL * T &&
                candidate_scores.data != nullptr && candidate_scores.dtype == DType::FP32 &&
                candidate_scores.is_contiguous() && candidate_scores.ne[0] == kScreenedTopkCandidates &&
                candidate_scores.numel() == 16LL * T,
            "candidate_ids and candidate_scores must be contiguous I32 / FP32 [16, T]");
    require(kScreenedTopkCandidates <= policy.rescored, "the policy must rescore at least sixteen rows");
    auto scope        = workspace.scope();
    const auto [lists, rescored] = allocate_topk(workspace, T, policy.rescored);
    const int grid     = wide_screen_grid(R / kItemRows);
    const WideScreenParams params{.x          = static_cast<const bf16*>(x.data),
                                  .codes      = static_cast<const std::uint8_t*>(screen.qdata),
                                  .scales     = static_cast<const std::uint8_t*>(screen.scales),
                                  .rows       = R,
                                  .valid_rows = valid_rows,
                                  .columns    = T,
                                  .lists      = static_cast<float2*>(lists.data)};
    const bool narrow = K == kScreenedTopkHidden;
    if (narrow) {
        launch_passes<kScreenedTopkHidden>(params, grid, stream);
    } else {
        launch_passes<kScreenedTopkWideHidden>(params, grid, stream);
    }
    const TopkParams top{.x        = static_cast<const bf16*>(x.data),
                         .head     = view,
                         .lists    = static_cast<const float2*>(lists.data),
                         .grid     = grid,
                         .margin   = policy.margin,
                         .cap      = policy.rescored,
                         .rescored = static_cast<float2*>(rescored.data)};
    // One wave of the device's SMs where the columns leave room for it; the scores do not depend on the parts.
    const int parts    = std::clamp(grid / T, 1, kRescoreParts);
    const auto rescore = narrow ? wide_rescore_kernel<kScreenedTopkHidden> : wide_rescore_kernel<kScreenedTopkWideHidden>;
    CUDA_CHECK(pdl::launch_consumer({dim3(T, parts), dim3(kSelectThreads), 0, stream}, rescore, top));
    CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(32), 0, stream}, wide_rank_kernel, top.rescored, top.cap,
                                    static_cast<std::int32_t*>(candidate_ids.data), static_cast<float*>(candidate_scores.data)));
}

} // namespace infernix::ops
