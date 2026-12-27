// Screened heads (include/infernix/ops/screened_head.h): every row of a vocabulary head scored from its
// converter-written 2-bit copy (q2_g64_fp16), and the rows near each column's best rescored exactly
// with the exact head's own arithmetic (B-03; Basalt's two-stage head).
//
// Cost model (RTX 5090, K = 2560): the screen streams 720 bytes per row (2.25 bits a weight) against
// the exact head's 1,360 (q4_g64_fp16 proposal head, 131,072 rows: 94 MB against 178 MB) or 5,120 (a
// BF16 vocabulary head, 248,320 rows: 179 MB against 1.27 GB), at the DRAM roofline. Its arithmetic is
// int8 tensor-core products: each 2-bit code is expanded with two integer instructions per four codes
// (no runtime repacking: the row-split layout's four codes per byte line up with the MMA fragment once
// the K order inside each 16-weight word is permuted, which the activation copy absorbs). The rescore
// reads at most `rescored` rows per column.
//
// Kernels, in launch order:
//   screen     persistent CTAs (one per SM), four warps splitting K per 16-row item, a four-stage
//              cp.async ring of items (11.5 KB each), the column quantized to int8 per 64-group in
//              shared memory. Per column it keeps the CTA's best rows (kCtaRows) and (top form) the
//              online softmax partial of its rows; the logits form writes every screen score.
//   select     one CTA per column: the best screen score M, the rows within the margin of it (at most
//              `rescored`, the best first, at least the ranks), by radix selection on (score, row)
//              keys when the count is out of bounds.
//   rescore    the exact head's arithmetic for each selected row (the top form inside the selection
//              CTA; the logits form in its own launch: q8 rows by warps, BF16 rows by the tensor-core
//              tile over the listed rows).

#include "infernix/ops/embedding.h"
#include "infernix/ops/screened_head.h"
#include "ops/screened_head/screened_head_launch.h"
#include "ops/projection_fp32/projection_fp32_q8_mma.h"
#include "ops/screened_head/screened_head_select.cuh"

#include "core/device.h"
#include "core/layout.h"
#include "core/pdl.cuh"
#include "ops/common/bytes.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/bf16_p12/bf16_p12_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using namespace detail::screened_head;
using bf16 = __nv_bfloat16;

constexpr int kScreenWarps   = 4;                // K split of an item: warp w takes groups [kWarpGroups w, ...)
constexpr int kScreenThreads = kScreenWarps * 32;
constexpr int kItemRows      = 16;               // one m16 row tile
static_assert(kScreenThreads == 128);

// The geometry of a head width: 3,072 (Nano), 2,560 (Flash-Next), 2,304 (Inkling 2 Mini) or 2,048 (Qwen4-35B-A3B). Every kernel below
// takes it as a template parameter and names the constants it reads locally.
template <int Hidden>
struct ScreenWidth {
    static constexpr int kHidden         = Hidden;
    static constexpr int kGroups         = Hidden / 64;
    static constexpr int kWarpGroups     = kGroups / kScreenWarps;
    static constexpr int kCodeRowBytes   = Hidden / 4;             // four 2-bit codes per byte
    static constexpr int kCodePitch      = kCodeRowBytes + 16;     // rows g and g + 8 of a quad's word on distinct banks
    static constexpr int kScaleRowBytes  = kGroups * 2;
    static constexpr int kStageCodeBytes = kItemRows * kCodePitch;
    static constexpr int kStageBytes     = kStageCodeBytes + kItemRows * kScaleRowBytes;
    static constexpr int kColumnPitch    = Hidden + 64;            // a column's int8 copy; 16 banks apart from the next
    static_assert(kGroups % kScreenWarps == 0);
    static_assert(kStageBytes % 16 == 0 && kStageCodeBytes % 16 == 0);
};
using Width3072 = ScreenWidth<3072>;
using Width2560 = ScreenWidth<2560>;
using Width2304 = ScreenWidth<2304>;
using Width2048 = ScreenWidth<2048>;
static_assert(Width2304::kHidden == kScreenedGemvHidden);

template <int Tiles>
__host__ __device__ constexpr int screen_columns() {
    return Tiles * 8;
}

// Nano at 16 columns needs 116736 B with the four-stage schedule.
// Three stages plus independent partials still take 102656 B. Recycle
// the current item's code tile after the warps finish reading it.
template <class W, int Tiles>
inline constexpr bool reuse_stage = W::kHidden == 3072 && Tiles == 2;

template <class W, int Tiles>
inline constexpr int stage_count = reuse_stage<W, Tiles> ? 3 : 4;

// Dynamic shared memory of the screen kernel: the item ring, the int8 columns, each (column, group)'s
// FP32 scale and twice its code sum, and the four warps' partial sums.
template <class W, int Tiles>
constexpr int screen_shared_bytes() {
    constexpr int C = screen_columns<Tiles>();
    constexpr int sums = kScreenWarps * kItemRows * C * 4;
    static_assert(!reuse_stage<W, Tiles> || sums <= W::kStageCodeBytes);
    return stage_count<W, Tiles> * W::kStageBytes + C * W::kColumnPitch + C * W::kGroups * 8 +
           (reuse_stage<W, Tiles> ? 0 : sums);
}
static_assert(screen_shared_bytes<Width3072, 1>() <= 101376 && screen_shared_bytes<Width3072, 2>() == 98560);
static_assert(screen_shared_bytes<Width2560, 2>() <= 101376 && screen_shared_bytes<Width2304, 2>() <= 101376 &&
                  screen_shared_bytes<Width2048, 2>() <= 101376,
              "the screen kernel's ring and columns fit one CTA");

// What a screen kernel reads beside the scores: nothing, an adapter's addends, or which rows exist.
enum class RowTerms : std::uint8_t { None, Addend, Allowed };

struct ScreenParams {
    const bf16* x;              // [K, T]
    const std::uint8_t* codes;  // [R, K / 4]
    const std::uint8_t* scales; // [R, K / 64] binary16
    std::int32_t rows;          // R, a multiple of 16
    std::int32_t valid_rows;
    std::int32_t columns;       // T
    std::int32_t logit_rows;    // the logits' column length: R, or fewer over a screen padded to whole items
    float* logits;              // [logit_rows, T] (the logits form)
    float2* lists;              // [T][grid][kCtaRows]: (score, row bits)
    float2* partials;           // [T][grid]: (max, sum of exp(score - max)) (the top form)
    const std::int32_t* draw = nullptr; // ScreenedHeadDraw::word (the logits form)
    const float* terms = nullptr;       // [logit_rows, T]: added to every score (RowTerms::Addend)
    const std::uint32_t* allowed = nullptr;       // [allowed_words, slots]: the rows that exist (RowTerms::Allowed)
    std::int32_t allowed_words   = 0;
    const std::int32_t* allowed_slots = nullptr; // [T]: each column's slot, negative: every row; null: slot t
};

// The column's quantized int8 copy in the MMA's K order. Inside each 16-weight word of a code row,
// field f of byte b is weight 4b + f (row-split q2 packing); the A fragment takes field f of the four
// bytes as one register (k slots 4t..4t+3, t the thread's index in its quad). So the activation chunk
// of 16 values is stored transposed: byte 4f + b holds x[4b + f]. Columns past T are zero.
template <class W, int Tiles>
__device__ void quantize_columns(const ScreenParams& p, std::uint8_t* xq, float2* xs) {
    constexpr int kHidden = W::kHidden, kGroups = W::kGroups, kColumnPitch = W::kColumnPitch;
    constexpr int C = screen_columns<Tiles>();
    // Eight threads per (column, group), eight values each; 128 threads cover 16 groups per pass and
    // every pass is uniform, so the eight-lane reductions never diverge.
    for (int item = static_cast<int>(threadIdx.x); item < C * kGroups * 8; item += kScreenThreads) {
        const int column = item / (kGroups * 8), rest = item % (kGroups * 8);
        const int group = rest / 8, octet = rest % 8;
        float v[8];
        if (column < p.columns) {
            const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<std::size_t>(column) * kHidden +
                                                                    group * 64 + octet * 8));
            const bf16* values = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = __bfloat162float(values[j]); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = 0.0f; }
        }
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset)); }
        const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
        int sum = 0;
        std::uint8_t* chunk = xq + column * kColumnPitch + group * 64 + (octet / 2) * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = max(-127, min(127, __float2int_rn(v[j] * inverse)));
            sum += q;
            const int position = (octet & 1) * 8 + j; // the weight within its 16-value chunk
            chunk[4 * (position % 4) + position / 4] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        }
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, offset); }
        if (octet == 0) { xs[column * kGroups + group] = make_float2(amax / 127.0f, static_cast<float>(2 * sum)); }
    }
}

// One persistent CTA per SM over 16-row items i = blockIdx.x + k * gridDim.x. A column's screen
// scores, lists and partials depend on that column alone (its own int8 copy, a fixed grid).
template <class W, int Tiles, bool Logits, bool Softmax, RowTerms Terms>
__global__ void __launch_bounds__(kScreenThreads, 1) screen_kernel(ScreenParams p) {
    constexpr int kGroups = W::kGroups, kWarpGroups = W::kWarpGroups, kCodeRowBytes = W::kCodeRowBytes,
                  kCodePitch = W::kCodePitch, kScaleRowBytes = W::kScaleRowBytes,
                  kStageCodeBytes = W::kStageCodeBytes, kStageBytes = W::kStageBytes, kColumnPitch = W::kColumnPitch;
    extern __shared__ __align__(16) std::uint8_t shared[];
    constexpr int C        = screen_columns<Tiles>();
    constexpr int kStages  = stage_count<W, Tiles>;
    std::uint8_t* stages   = shared;
    std::uint8_t* xq       = shared + kStages * kStageBytes;
    float2* xs             = reinterpret_cast<float2*>(xq + C * kColumnPitch);
    float* partial         = reinterpret_cast<float*>(xs + C * kGroups);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int items = p.rows / kItemRows;
    const int first = static_cast<int>(blockIdx.x), stride = static_cast<int>(gridDim.x);
    const int mine  = first < items ? (items - first + stride - 1) / stride : 0;

    // Item k of this CTA into stage k % kStages: 16 contiguous code rows (into padded rows) and their
    // contiguous scales.
    const auto issue = [&](int k) {
        const std::size_t item = static_cast<std::size_t>(first) + static_cast<std::size_t>(k) * stride;
        std::uint8_t* stage    = stages + (k % kStages) * kStageBytes;
        const std::uint8_t* code_source  = p.codes + item * (kItemRows * kCodeRowBytes);
        const std::uint8_t* scale_source = p.scales + item * (kItemRows * kScaleRowBytes);
        for (int c = tid; c < kItemRows * kCodeRowBytes / 16; c += kScreenThreads) {
            const int row = c / (kCodeRowBytes / 16), part = c % (kCodeRowBytes / 16);
            cp_async<16, Cache::cg>(stage + row * kCodePitch + part * 16, code_source + c * 16);
        }
        for (int c = tid; c < kItemRows * kScaleRowBytes / 16; c += kScreenThreads) {
            cp_async<16, Cache::cg>(stage + kStageCodeBytes + c * 16, scale_source + c * 16);
        }
    };

    // The codes and scales are immutable: the first items stream in before the wait.
#pragma unroll
    for (int k = 0; k < kStages - 1; ++k) {
        if (k < mine) { issue(k); }
        cp_commit();
    }
    pdl::enter_streaming();
    // A draw's call (ScreenedHeadDraw) stores no estimate: only the rescored rows take part.
    [[maybe_unused]] const bool drawing = Logits && p.draw != nullptr && __ldcg(p.draw) != 0;
    quantize_columns<W, Tiles>(p, xq, xs);

    // Thread `tid` keeps, per tile, the best rows (descending) and the softmax partial of one (row slot, column)
    // pair: row slot r takes row r of every item. The slots of a column merge once, after the last item.
    float best[Tiles][kListLength];
    int best_row[Tiles][kListLength];
    float slot_max[Tiles], slot_sum[Tiles];
#pragma unroll
    for (int nt = 0; nt < Tiles; ++nt) {
#pragma unroll
        for (int j = 0; j < kListLength; ++j) {
            best[nt][j]     = negative_infinity();
            best_row[nt][j] = INT_MAX;
        }
        slot_max[nt] = negative_infinity();
        slot_sum[nt] = 0.0f;
    }
    [[maybe_unused]] const std::uint32_t* mask[Tiles]; // of the thread's column a tile; null: every row exists
    if constexpr (Terms == RowTerms::Allowed) {
#pragma unroll
        for (int nt = 0; nt < Tiles; ++nt) {
            const int column = (tid + nt * kScreenThreads) % C;
            const int slot   = column >= p.columns ? -1 : p.allowed_slots != nullptr ? __ldcg(p.allowed_slots + column) : column;
            mask[nt]         = slot < 0 ? nullptr : p.allowed + static_cast<std::size_t>(slot) * p.allowed_words;
        }
    }

    for (int k = 0; k < mine; ++k) {
        cp_wait<kStages - 2>();
        __syncthreads(); // item k landed; every thread is done with item k - 1's stage and scores
        if (k + kStages - 1 < mine) { issue(k + kStages - 1); }
        cp_commit();
        // The scores' terms leave before the products and return behind them.
        [[maybe_unused]] float term[Tiles];
        if constexpr (Terms != RowTerms::None) {
#pragma unroll
            for (int nt = 0; nt < Tiles; ++nt) {
                const int e = tid + nt * kScreenThreads, column = e % C, row = (first + k * stride) * kItemRows + e / C;
                if constexpr (Terms == RowTerms::Addend) {
                    term[nt] = column < p.columns && row < p.logit_rows ? __ldcg(p.terms + static_cast<std::size_t>(column) * p.logit_rows + row) : 0.0f;
                } else {
                    const bool exists = column < p.columns && row < p.valid_rows && (mask[nt] == nullptr || (__ldcg(mask[nt] + row / 32) >> (row % 32) & 1U) != 0);
                    term[nt] = exists ? 0.0f : negative_infinity();
                }
            }
        }
        const std::uint8_t* stage = stages + (k % kStages) * kStageBytes;
        const auto* scales        = reinterpret_cast<const __half*>(stage + kStageCodeBytes);
        float acc[Tiles][4];
#pragma unroll
        for (int nt = 0; nt < Tiles; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
#pragma unroll 2
        for (int j = 0; j < kWarpGroups; ++j) {
            const int group = warp * kWarpGroups + j;
            // Word t of the group in rows g and g + 8, each 2-bit code moved to its level c + 2 in [0, 3].
            const std::uint32_t w0 =
                *reinterpret_cast<const std::uint32_t*>(stage + g * kCodePitch + group * 16 + t * 4) ^ 0xAAAAAAAAu;
            const std::uint32_t w1 =
                *reinterpret_cast<const std::uint32_t*>(stage + (g + 8) * kCodePitch + group * 16 + t * 4) ^
                0xAAAAAAAAu;
            const float s0 = __half2float(scales[g * kGroups + group]);
            const float s1 = __half2float(scales[(g + 8) * kGroups + group]);
            constexpr std::uint32_t kLevels = 0x03030303u;
#pragma unroll
            for (int nt = 0; nt < Tiles; ++nt) {
                const uint4 b = *reinterpret_cast<const uint4*>(xq + (nt * 8 + g) * kColumnPitch + group * 64 + t * 16);
                int c0, c1, c2, c3;
                mma_s8s8_k32_zero(c0, c1, c2, c3, w0 & kLevels, w1 & kLevels, (w0 >> 2) & kLevels, (w1 >> 2) & kLevels,
                                  b.x, b.y);
                mma_s8(c0, c1, c2, c3, (w0 >> 4) & kLevels, (w1 >> 4) & kLevels, (w0 >> 6) & kLevels,
                       (w1 >> 6) & kLevels, b.z, b.w);
                // sum c x = sum (c + 2) x - 2 sum x, all exact in int32 and float.
                const float2 x0 = xs[(nt * 8 + 2 * t) * kGroups + group];
                const float2 x1 = xs[(nt * 8 + 2 * t + 1) * kGroups + group];
                acc[nt][0] = fmaf(s0 * x0.x, static_cast<float>(c0) - x0.y, acc[nt][0]);
                acc[nt][1] = fmaf(s0 * x1.x, static_cast<float>(c1) - x1.y, acc[nt][1]);
                acc[nt][2] = fmaf(s1 * x0.x, static_cast<float>(c2) - x0.y, acc[nt][2]);
                acc[nt][3] = fmaf(s1 * x1.x, static_cast<float>(c3) - x1.y, acc[nt][3]);
            }
        }
        if constexpr (reuse_stage<W, Tiles>) {
            // Finish every code and scale read before overwriting
            // this stage. The next iteration's first CTA barrier
            // drains all readers of the scores before its issue()
            // wraps onto this stage. Other stages can be in flight.
            __syncthreads();
            partial = reinterpret_cast<float*>(stages + (k % kStages) * kStageBytes);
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
#pragma unroll
        for (int nt = 0; nt < Tiles; ++nt) {
            const int e = tid + nt * kScreenThreads, column = e % C, row = row0 + e / C;
            float v = ((partial[e] + partial[kItemRows * C + e]) + partial[2 * kItemRows * C + e]) +
                      partial[3 * kItemRows * C + e];
            if constexpr (Terms == RowTerms::Addend) { v = __fadd_rn(v, term[nt]); }
            if (column >= p.columns) { continue; }
            if constexpr (Terms == RowTerms::Allowed) {
                if (term[nt] != 0.0f) {
                    if constexpr (Logits) {
                        if (row < p.logit_rows) { p.logits[static_cast<std::size_t>(column) * p.logit_rows + row] = negative_infinity(); }
                    }
                    continue;
                }
            }
            if constexpr (Logits) {
                if (row < p.logit_rows) { p.logits[static_cast<std::size_t>(column) * p.logit_rows + row] = drawing ? negative_infinity() : v; }
            }
            if (row >= p.valid_rows) { continue; }
            list_insert(best[nt], best_row[nt], v, row);
            if constexpr (Softmax) {
                if (v != negative_infinity()) {
                    const float top = fmaxf(slot_max[nt], v);
                    slot_sum[nt]    = slot_sum[nt] * __expf(slot_max[nt] - top) + __expf(v - top);
                    slot_max[nt]    = top;
                }
            }
        }
    }
    pdl::trigger_dependents();
    __syncthreads(); // every reader of the stages is done: they hold the slots' lists and partials now
    float2* lists = reinterpret_cast<float2*>(stages); // [C][kItemRows][kListLength]
    float2* parts = lists + C * kItemRows * kListLength; // [C][kItemRows]
    static_assert(C * kItemRows * (kListLength + 1) * 8 <= kStages * kStageBytes);
#pragma unroll
    for (int nt = 0; nt < Tiles; ++nt) {
        const int e = tid + nt * kScreenThreads, slot = e % C * kItemRows + e / C;
#pragma unroll
        for (int j = 0; j < kListLength; ++j) {
            lists[slot * kListLength + j] = make_float2(best[nt][j], __int_as_float(best_row[nt][j]));
        }
        parts[slot] = make_float2(slot_max[nt], slot_sum[nt]);
    }
    __syncthreads();
    // Two threads a column, each eight rows of one half of the items' slots: the rows of an item are slots of their own, so a run of adjacent
    // near-equal tokens stays whole (the digits are neighbours in one item; until 2026-12-27 one list of eight was kept, and a draw could
    // never give the least likely of nine digits).
    static_assert(kCtaRows == 2 * kListLength && kItemRows == 2 * kListLength && 2 * C <= kScreenThreads);
    const int column = tid % C, half = tid / C;
    if (half < 2 && column < p.columns) {
        const float2* own = lists + (column * kItemRows + half * (kItemRows / 2)) * kListLength;
#pragma unroll
        for (int j = 0; j < kListLength; ++j) {
            best[0][j]     = own[j].x;
            best_row[0][j] = __float_as_int(own[j].y);
        }
        for (int r = 1; r < kItemRows / 2; ++r) {
            for (int j = 0; j < kListLength; ++j) {
                const float2 entry = own[r * kListLength + j];
                const int row      = __float_as_int(entry.y);
                // A slot's list descends: once one entry ranks below the half's last, so do the rest.
                if (!ranks_above(entry.x, row, best[0][kListLength - 1], best_row[0][kListLength - 1])) { break; }
                list_insert(best[0], best_row[0], entry.x, row);
            }
        }
        float2* list = p.lists + (static_cast<std::size_t>(column) * gridDim.x + blockIdx.x) * kCtaRows + half * kListLength;
#pragma unroll
        for (int j = 0; j < kListLength; ++j) { list[j] = make_float2(best[0][j], __int_as_float(best_row[0][j])); }
    }
    if (tid < p.columns) {
        if constexpr (Softmax) {
            float top = negative_infinity(), sum = 0.0f;
            for (int r = 0; r < kItemRows; ++r) { top = fmaxf(top, parts[tid * kItemRows + r].x); }
            for (int r = 0; r < kItemRows; ++r) {
                const float2 part = parts[tid * kItemRows + r];
                if (part.x != negative_infinity()) { sum += part.y * __expf(part.x - top); }
            }
            p.partials[static_cast<std::size_t>(tid) * gridDim.x + blockIdx.x] = make_float2(top, sum);
        }
    }
}

// ---- Exact rows (the narrow mapping of projection_fp32: lane l sums chunks l, l + 32, ... of eight
// weights in order with fmaf, then the xor butterfly), for one (row, column).

// q4_g64_fp16: row r's nibbles at r * padded_k / 2 (low nibble first), its scales at r * padded_k / 64.
template <class W>
__device__ __forceinline__ float q4_row(const std::uint8_t* codes, const __half* scales, std::int64_t row, int padded_k,
                                        const bf16* x, int lane) {
    constexpr int kHidden = W::kHidden;
    const auto* w      = reinterpret_cast<const std::uint32_t*>(codes + row * (padded_k / 2));
    const __half* srow = scales + row * (padded_k / 64);
    float sum          = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / 8 / 32; ++i) {
        const int chunk            = lane + 32 * i;
        const std::uint32_t packed = __ldg(w + chunk);
        const float scale          = __half2float(srow[chunk / 8]);
        const uint4 xp             = *reinterpret_cast<const uint4*>(x + chunk * 8);
        const bf16* xv             = reinterpret_cast<const bf16*>(&xp);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u = static_cast<int>((packed >> (4 * j)) & 0xFU);
            wf[j]       = static_cast<float>(u >= 8 ? u - 16 : u) * scale;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum = fmaf(wf[j], __bfloat162float(xv[j]), sum); }
    }
    return warp_butterfly(sum);
}

// q8_g32_fp16: row r's codes at r * padded_k, its scales at r * padded_k / 32.
template <class W>
__device__ __forceinline__ float q8_row(const std::int8_t* codes, const __half* scales, std::int64_t row, int padded_k,
                                        const bf16* x, int lane) {
    constexpr int kHidden = W::kHidden;
    const auto* w      = reinterpret_cast<const uint2*>(codes + row * padded_k);
    const __half* srow = scales + row * (padded_k / 32);
    float sum          = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / 8 / 32; ++i) {
        const int chunk    = lane + 32 * i;
        const uint2 packed = __ldg(w + chunk);
        const float scale  = __half2float(srow[chunk / 4]);
        const uint4 xp     = __ldcg(reinterpret_cast<const uint4*>(x + chunk * 8));
        const bf16* xv     = reinterpret_cast<const bf16*>(&xp);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { wf[j] = static_cast<float>(signed_byte_of(packed, j)) * scale; }
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum = fmaf(wf[j], __bfloat162float(xv[j]), sum); }
    }
    return warp_butterfly(sum);
}

// A head of BF16 rows as ops::linear's decode GEMV sums them: the rows themselves, or packed (bf16_p12's planes).
struct GemvRows {
    const bf16* rows                  = nullptr; // [R][K], or null:
    const uint2* codes                = nullptr; // [R][K / 8]
    const std::uint32_t* nibbles      = nullptr; // [R][K / 8]
    const unsigned* words             = nullptr; // [R + 1]
    const unsigned* escapes           = nullptr;
};

// Row `row` times `x` (global or shared): every load leaves before the first sum.
template <class W>
__device__ __forceinline__ float gemv_row(const GemvRows& head, std::int64_t row, const bf16* x, int lane) {
    constexpr int kHidden = W::kHidden, kChunks = kHidden / 8 / 32;
    uint4 w[kChunks];
    if (head.rows != nullptr) {
        const auto* from = reinterpret_cast<const uint4*>(head.rows + row * kHidden) + lane;
#pragma unroll
        for (int i = 0; i < kChunks; ++i) { w[i] = __ldg(from + 32 * i); }
    } else {
        const std::int64_t base = row * (kHidden / 8) + lane;
        uint2 code[kChunks];
        std::uint32_t nibbles[kChunks];
#pragma unroll
        for (int i = 0; i < kChunks; ++i) {
            code[i]    = __ldg(head.codes + base + 32 * i);
            nibbles[i] = __ldg(head.nibbles + base + 32 * i);
        }
        const detail::P12Row own = detail::p12_row(head.words, row);
#pragma unroll
        for (int i = 0; i < kChunks; ++i) { w[i] = detail::p12_decode_chunk(code[i], nibbles[i], own, lane + 32 * i, head.escapes); }
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        const uint4 xp = *reinterpret_cast<const uint4*>(x + (lane + 32 * i) * 8);
        const bf16* wv = reinterpret_cast<const bf16*>(&w[i]);
        const bf16* xv = reinterpret_cast<const bf16*>(&xp);
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum = fmaf(__bfloat162float(wv[j]), __bfloat162float(xv[j]), sum); }
    }
    return warp_butterfly(sum);
}

// ---- The top form's selection, rescore and ranks (one CTA per column)

// What screened_top_kernel gives: log-probabilities of rounded q4 logits (screened_head_top), or the logits themselves and the mapped rows
// (screened_head_candidates) over a q4 head or BF16 rows.
enum class TopForm { Logprobs, RawQ4, RawGemv };

struct TopParams {
    const bf16* x;
    const std::uint8_t* codes; // the q4 head
    const __half* scales;
    std::int32_t padded_k;
    const float2* lists;
    const float2* partials;
    std::int32_t grid;
    std::int32_t columns;
    float margin;
    std::int32_t cap;
    std::int32_t ranks;
    std::int32_t* rows_out;  // [ranks, T]
    float* logprobs_out;     // [ranks, T]
    const std::int32_t* row_ids; // null in the raw forms: the rows are the ids
    std::int32_t* tokens;
    GemvRows gemv{};             // RawGemv's head
};

// The normalizer's tail rows, those at their screen scores, stand for their exact logits at s + v / 2:
// the converter's MSE screen leaves e = s + eps with eps about independent of s (the fit's residual is
// orthogonal to its copy), so E[exp(e) | s] = exp(s + v / 2) for a residual of variance v, and exp(s)
// alone undercounts the tail (by 0.3-0.6 nats on flat columns of the 131K-row proposal head). v is the
// mean square of e - s over the rescored rows outside the four best exact logits (the rows a column
// boosts carry residuals the screen attenuates), from at least kTailResidualRows rows, else 0.
constexpr int kTailResidualRows   = 8;
constexpr float kTailResidualMax  = 4.0f;
constexpr int kTailResidualBest   = 4; // the best logits left out of v, whatever ranks a call asks for
constexpr int kNormalizerTerms    = 5; // tail partials, rescored exact, rescored screen, residual squares, rows

template <class W>
struct TopShared {
    SelectShared select;
    __align__(16) bf16 x[W::kHidden];
    float rounded[kMaxRescored];
    float reduce[kNormalizerTerms][kSelectWarps];
    int taken[kMaxRescored];
    int picked[kScreenedHeadMaxRanks];
    float picked_value[kScreenedHeadMaxRanks];
};

// The raw forms are ranked by the logit itself, which they return beside the mapped row, without a normalizer.
template <class W, TopForm Form>
__global__ void __launch_bounds__(kSelectThreads) screened_top_kernel(TopParams p) {
    constexpr int kHidden = W::kHidden;
    constexpr bool Raw    = Form != TopForm::Logprobs;
    __shared__ TopShared<W> s;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int column = static_cast<int>(blockIdx.x);
    pdl::enter();
    for (int i = tid; i < kHidden / 8; i += kSelectThreads) {
        reinterpret_cast<uint4*>(s.x)[i] =
            __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<std::size_t>(column) * kHidden) + i);
    }
    const int n = select_rows<kCtaRows>(p.lists + static_cast<std::size_t>(column) * p.grid * kCtaRows, p.grid, p.margin,
                              p.ranks, p.cap, s.select);
    __syncthreads();
    for (int e = warp; e < n; e += kSelectWarps) {
        float v;
        if constexpr (Form == TopForm::RawGemv) {
            v = gemv_row<W>(p.gemv, s.select.rows[e], s.x, lane);
        } else {
            v = q4_row<W>(p.codes, p.scales, s.select.rows[e], p.padded_k, s.x, lane);
        }
        if (lane == 0) {
            s.rounded[e] = Raw ? v : __bfloat162float(__float2bfloat16_rn(v)); // the logit argmax and top_logprobs read
            s.taken[e]   = 0;
        }
    }
    __syncthreads();
    if (warp == 0) {
        // The ranks among the rescored rows: the larger (BF16) logit, on ties the lower row. The first four are
        // taken whatever p.ranks and marked apart from later ones, so the normalizer's residual rows (and with
        // it every log-probability) do not depend on the ranks a call asks for.
        for (int j = 0; j < max(p.ranks, kTailResidualBest); ++j) {
            float v = negative_infinity();
            int row = INT_MAX, at = -1;
            for (int e = lane; e < n; e += 32) {
                if (!s.taken[e] && ranks_above(s.rounded[e], s.select.rows[e], v, row)) {
                    v   = s.rounded[e];
                    row = s.select.rows[e];
                    at  = e;
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
                const int orow = __shfl_xor_sync(0xffffffffu, row, offset);
                const int oat  = __shfl_xor_sync(0xffffffffu, at, offset);
                if (ranks_above(ov, orow, v, row)) {
                    v   = ov;
                    row = orow;
                    at  = oat;
                }
            }
            if (lane == 0) {
                s.picked[j]       = at >= 0 ? row : 0;
                s.picked_value[j] = v;
                if (at >= 0) { s.taken[at] = j < kTailResidualBest ? 1 : 2; }
            }
            __syncwarp();
        }
    }
    __syncthreads();
    if constexpr (Raw) {
        if (tid < p.ranks) {
            const std::size_t at = static_cast<std::size_t>(column) * p.ranks + tid;
            p.rows_out[at]       = p.row_ids != nullptr ? p.row_ids[s.picked[tid]] : s.picked[tid];
            p.logprobs_out[at]   = s.picked_value[tid];
        }
        return;
    }
    // The log-normalizer: the CTAs' partials over every row at its screen score, with the rescored
    // rows' screen terms swapped for their exact BF16 logits and the rest raised by exp(v / 2).
    float top = s.picked_value[0];
    for (int c = tid; c < p.grid; c += kSelectThreads) {
        top = fmaxf(top, __ldcg(p.partials + static_cast<std::size_t>(column) * p.grid + c).x);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset)); }
    if (lane == 0) { s.reduce[0][warp] = top; }
    __syncthreads();
    top = s.reduce[0][0];
    for (int w = 1; w < kSelectWarps; ++w) { top = fmaxf(top, s.reduce[0][w]); }
    __syncthreads();
    float terms[kNormalizerTerms] = {};
    for (int c = tid; c < p.grid; c += kSelectThreads) {
        const float2 part = __ldcg(p.partials + static_cast<std::size_t>(column) * p.grid + c);
        if (part.y > 0.0f) { terms[0] += part.y * expf(part.x - top); }
    }
    for (int e = tid; e < n; e += kSelectThreads) {
        terms[1] += expf(s.rounded[e] - top);
        terms[2] += expf(s.select.screen[e] - top);
        if (s.taken[e] != 1) {
            const float residual = s.rounded[e] - s.select.screen[e];
            terms[3] += residual * residual;
            terms[4] += 1.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < kNormalizerTerms; ++i) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) { terms[i] += __shfl_xor_sync(0xffffffffu, terms[i], offset); }
        if (lane == 0) { s.reduce[i][warp] = terms[i]; }
    }
    __syncthreads();
    if (tid == 0) {
        float sums[kNormalizerTerms] = {};
        for (int i = 0; i < kNormalizerTerms; ++i) {
            for (int w = 0; w < kSelectWarps; ++w) { sums[i] += s.reduce[i][w]; }
        }
        const float residual_rows = sums[4];
        const float v = residual_rows >= static_cast<float>(kTailResidualRows)
                            ? fminf(sums[3] / residual_rows, kTailResidualMax)
                            : 0.0f;
        // The tail: every row's screen term less the rescored rows' (sums[0] - sums[2] >= 0 up to rounding).
        const float tail = fmaxf(sums[0] - sums[2], 0.0f) * expf(0.5f * v);
        float total      = sums[1] + tail;
        total                = fmaxf(total, expf(s.picked_value[0] - top)); // at least the pick's own term
        const float normalizer = top + logf(total);
        for (int j = 0; j < p.ranks; ++j) {
            p.rows_out[static_cast<std::size_t>(column) * p.ranks + j]     = s.picked[j];
            p.logprobs_out[static_cast<std::size_t>(column) * p.ranks + j] = s.picked_value[j] - normalizer;
        }
        if (p.tokens != nullptr) { p.tokens[column] = p.row_ids[s.picked[0]]; }
    }
}

// ---- The logits form's selection (one CTA per column) and q8 rescore (a warp per listed row)

struct ListParams {
    const float2* lists;
    std::int32_t grid;
    float margin;
    std::int32_t cap;
    std::int32_t* entries; // [T][cap]
    std::int32_t* counts;  // [T]
    std::int32_t ranks = 1;
    // ScreenedHeadDraw: under a nonzero word the margin, ranks and `cap` rows of a draw; else at most own_cap rows.
    const std::int32_t* draw  = nullptr;
    std::int32_t own_cap      = 0;
    float draw_margin         = 0.0F;
    std::int32_t draw_ranks   = 1;
};

__global__ void __launch_bounds__(kSelectThreads) screened_list_kernel(ListParams p) {
    __shared__ SelectShared s;
    const int tid = static_cast<int>(threadIdx.x), column = static_cast<int>(blockIdx.x);
    pdl::enter();
    const bool drawing = p.draw != nullptr && __ldcg(p.draw) != 0;
    const int limit    = p.draw == nullptr || drawing ? p.cap : p.own_cap;
    const int n        = select_rows<kCtaRows>(p.lists + static_cast<std::size_t>(column) * p.grid * kCtaRows, p.grid,
                                     drawing ? p.draw_margin : p.margin, drawing ? p.draw_ranks : p.ranks, limit, s);
    __syncthreads();
    // Every slot holds a row (the tail repeats the first), so a gathered tile reads only valid rows. A column
    // without a finite score lists none: its slots name row 0.
    for (int i = tid; i < p.cap; i += kSelectThreads) {
        p.entries[static_cast<std::size_t>(column) * p.cap + i] = n == 0 ? 0 : s.rows[i < n ? i : 0];
    }
    if (tid == 0) { p.counts[column] = n; }
}

struct Q8RescoreParams {
    const bf16* x;
    const std::int8_t* codes;
    const __half* scales;
    std::int32_t padded_k;
    std::int32_t vocab_rows;
    std::int32_t columns;
    std::int32_t cap;
    const std::int32_t* entries;
    const std::int32_t* counts;
    float* logits;
};

// The adapter's terms on the listed rows, once they hold their exact logits.
__global__ void __launch_bounds__(kSelectThreads) listed_terms_kernel(const std::int32_t* entries, const std::int32_t* counts, int cap, int rows, const float* terms,
                                                                      float* logits) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x), n = min(cap, __ldcg(counts + column));
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kSelectThreads) {
        const std::size_t at = static_cast<std::size_t>(column) * rows + __ldcg(entries + static_cast<std::size_t>(column) * cap + i);
        logits[at]           = __fadd_rn(__ldcg(logits + at), __ldcg(terms + at));
    }
}

template <class W>
__global__ void __launch_bounds__(kSelectThreads) q8_rescore_kernel(Q8RescoreParams p) {
    constexpr int kHidden = W::kHidden;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    pdl::enter();
    const int column = e / p.cap, i = e % p.cap;
    if (column >= p.columns || i >= __ldcg(p.counts + column)) { return; }
    const int row = __ldcg(p.entries + e);
    const float v = q8_row<W>(p.codes, p.scales, row, p.padded_k, p.x + static_cast<std::size_t>(column) * kHidden, lane);
    if (lane == 0) { p.logits[static_cast<std::size_t>(column) * p.vocab_rows + row] = v; }
}

// The listed rows of a head of BF16 rows in the decode GEMV's sums, a warp a row.
struct GemvRescoreParams {
    const bf16* x;
    GemvRows head;
    std::int32_t vocab_rows;
    std::int32_t columns;
    std::int32_t cap;
    const std::int32_t* entries;
    const std::int32_t* counts;
    float* logits;
};

template <class W>
__global__ void __launch_bounds__(kSelectThreads) gemv_rescore_kernel(GemvRescoreParams p) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    pdl::enter();
    const int column = e / p.cap, i = e % p.cap;
    if (column >= p.columns || i >= __ldcg(p.counts + column)) { return; }
    const int row = __ldcg(p.entries + e);
    const float v = gemv_row<W>(p.head, row, p.x + static_cast<std::size_t>(column) * W::kHidden, lane);
    if (lane == 0) { p.logits[static_cast<std::size_t>(column) * p.vocab_rows + row] = v; }
}

// BF16 rows: q8_row's mapping over 16-byte chunks of eight BF16 weights.
template <class W>
__device__ __forceinline__ float bf16_row(const bf16* head, std::int64_t row, const bf16* x, int lane) {
    constexpr int kHidden = W::kHidden;
    const auto* w = reinterpret_cast<const uint4*>(head + row * kHidden);
    float sum     = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / 8 / 32; ++i) {
        const int chunk = lane + 32 * i;
        const uint4 wp  = __ldg(w + chunk);
        const uint4 xp  = __ldcg(reinterpret_cast<const uint4*>(x + chunk * 8));
        const bf16* wv  = reinterpret_cast<const bf16*>(&wp);
        const bf16* xv  = reinterpret_cast<const bf16*>(&xp);
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum = fmaf(__bfloat162float(wv[j]), __bfloat162float(xv[j]), sum); }
    }
    return warp_butterfly(sum);
}

// screened_head_rows' rescore: a warp per (column, entry), every entry (its row is a valid one), compact [cap, T].
struct RowsRescoreParams {
    const bf16* x;
    const void* head; // q8 codes, or BF16 rows
    const __half* scales;
    std::int32_t padded_k;
    std::int32_t columns;
    std::int32_t cap;
    const std::int32_t* entries;
    float* logits;
};

template <class W, bool Q8>
__global__ void __launch_bounds__(kSelectThreads) rows_rescore_kernel(RowsRescoreParams p) {
    constexpr int kHidden = W::kHidden;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    pdl::enter();
    if (e >= p.columns * p.cap) { return; }
    const int column = e / p.cap;
    const int row    = __ldcg(p.entries + e);
    const bf16* x    = p.x + static_cast<std::size_t>(column) * kHidden;
    float v;
    if constexpr (Q8) {
        v = q8_row<W>(static_cast<const std::int8_t*>(p.head), p.scales, row, p.padded_k, x, lane);
    } else {
        v = bf16_row<W>(static_cast<const bf16*>(p.head), row, x, lane);
    }
    if (lane == 0) { p.logits[e] = v; }
}

// ---- Host side

// Every element -infinity: sixteen aligned bytes a store, those of both ends by themselves.
__global__ void nothing_kernel(float* logits, std::int64_t count) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t lead   = static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(logits) / sizeof(float) % 4);
    const float none = negative_infinity();
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; 4 * i < lead + count; i += stride) {
        const std::int64_t first = 4 * i - lead;
        if (first >= 0 && first + 4 <= count) {
            *reinterpret_cast<float4*>(logits + first) = make_float4(none, none, none, none);
        } else {
            for (std::int64_t j = max(first, std::int64_t{0}); j < min(first + 4, count); ++j) { logits[j] = none; }
        }
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("screened_head: " + message); }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

void validate_policy(const ScreenedHeadPolicy& policy) {
    require(std::isfinite(policy.margin) && policy.margin >= 0.0F, "the margin must be finite and non-negative");
    require(policy.rescored >= 32 && policy.rescored <= kMaxRescored && policy.rescored % 32 == 0,
            "rescored rows must be a multiple of 32 in [32, 256]");
}

void validate_x(const Tensor& x) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && screened_head_width(x.ne[0]) &&
                x.ne[2] == 1 && x.ne[3] == 1 && x.ne[1] >= 1 && x.ne[1] <= kScreenedHeadMaxColumns && aligned16(x.data),
            "x must be contiguous, aligned BF16 [3072, 2560, 2304 or 2048 by T] with T in [1, 16]");
}

void validate_screen(const Weight& screen, std::int32_t hidden) {
    require(screen.qtype == QType::Q2_G64_FP16 && screen.layout == QuantLayout::RowSplit && screen.k == hidden &&
                screen.padded_shape[1] == hidden && screen.n > 0 && screen.n % kItemRows == 0 &&
                screen.qdata != nullptr && screen.scales != nullptr && aligned16(screen.qdata) &&
                aligned16(screen.scales),
            "the screen must be a row-split q2_g64_fp16 [R, K] of x's width with R a multiple of 16");
}

// The call's head width as its ScreenWidth (validate_x admitted it).
template <class F>
void with_width(std::int32_t hidden, F&& body) {
    if (hidden == Width3072::kHidden) {
        body(Width3072{});
    } else if (hidden == Width2560::kHidden) {
        body(Width2560{});
    } else if (hidden == Width2304::kHidden) {
        body(Width2304{});
    } else {
        body(Width2048{});
    }
}

// A head of BF16 rows [V, hidden], contiguous or bf16_p12, under a screen of `rows` rows: V rounded up to whole items.
GemvRows gemv_rows(const Weight& head, std::int32_t rows, std::int32_t hidden) {
    const bool packed = head.qtype == QType::BF16_P12 && head.layout == QuantLayout::P12Rows;
    require((packed || (head.qtype == QType::BF16 && head.layout == QuantLayout::Contiguous)) && head.n <= rows &&
                rows < head.n + kItemRows && head.k == hidden &&
                head.qdata != nullptr && aligned16(head.qdata),
            "the head must be bf16_p12 or contiguous BF16 rows [R, K] matching the screen");
    if (!packed) { return {.rows = static_cast<const bf16*>(head.qdata)}; }
    return {.codes   = static_cast<const uint2*>(head.qdata),
            .nibbles = static_cast<const std::uint32_t*>(head.qhigh),
            .words   = static_cast<const unsigned*>(head.scales),
            .escapes = static_cast<const unsigned*>(head.escapes)};
}

// One CTA per SM, at most kMaxGrid: fixed per device, so a column's lists do not depend on the call.
int screen_grid(int items) {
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

template <class W, int Tiles, bool Logits, bool Softmax, RowTerms Terms>
void launch_screen(const ScreenParams& p, int grid, cudaStream_t stream) {
    constexpr auto kernel = screen_kernel<W, Tiles, Logits, Softmax, Terms>;
    constexpr int bytes   = screen_shared_bytes<W, Tiles>();
    static const cudaError_t configured =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    CUDA_CHECK(configured);
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kScreenThreads), static_cast<std::size_t>(bytes), stream},
                                    kernel, p));
}

template <class W, bool Logits, bool Softmax, RowTerms Terms = RowTerms::None>
void run_screen(const ScreenParams& p, int grid, cudaStream_t stream) {
    if (p.columns <= 8) {
        launch_screen<W, 1, Logits, Softmax, Terms>(p, grid, stream);
    } else {
        launch_screen<W, 2, Logits, Softmax, Terms>(p, grid, stream);
    }
}

// The workspace recipe, shared by the query and the calls.
struct Scratch {
    Tensor lists, partials, entries, counts;
};

template <class Allocator>
Scratch allocate_scratch(Allocator& allocator, std::int32_t columns, std::int32_t cap) {
    Scratch s;
    s.lists    = allocator.alloc(DType::FP32, {2 * kCtaRows, kMaxGrid, columns}, 256);
    s.partials = allocator.alloc(DType::FP32, {2, kMaxGrid, columns}, 256);
    s.entries  = allocator.alloc(DType::I32, {cap, columns}, 256);
    s.counts   = allocator.alloc(DType::I32, {columns}, 256);
    return s;
}

ScreenParams screen_params(const Tensor& x, const Weight& screen, std::int32_t valid_rows, const Scratch& scratch) {
    return {.x          = static_cast<const bf16*>(x.data),
            .codes      = static_cast<const std::uint8_t*>(screen.qdata),
            .scales     = static_cast<const std::uint8_t*>(screen.scales),
            .rows       = screen.n,
            .valid_rows = valid_rows,
            .columns    = x.ne[1],
            .logit_rows = screen.n,
            .logits     = nullptr,
            .lists      = static_cast<float2*>(scratch.lists.data),
            .partials   = static_cast<float2*>(scratch.partials.data)};
}

} // namespace

std::size_t screened_head_workspace_bytes(std::int32_t head_rows, std::int32_t max_columns,
                                          const ScreenedHeadPolicy& policy, std::int32_t packed_hidden) {
    validate_policy(policy);
    require(packed_hidden == 0 || screened_head_width(packed_hidden), "packed head width");
    if (head_rows <= 0 || max_columns < 1 || max_columns > kScreenedHeadMaxColumns) {
        throw std::invalid_argument("screened_head workspace: invalid rows or column interval");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_scratch(layout, max_columns, policy.rescored);
    if (packed_hidden) { (void)layout.alloc(DType::BF16, {packed_hidden, policy.rescored * max_columns}, 256); }
    return layout.peak_bytes();
}

void screened_head_top(const Tensor& x, const Weight& head, const Weight& screen, std::int32_t valid_rows,
                       const ScreenedHeadPolicy& policy, Tensor& rows, Tensor& logprobs, const Tensor& row_ids,
                       Tensor& tokens, WorkspaceArena& workspace, cudaStream_t stream) {
    validate_policy(policy);
    validate_x(x);
    const std::int32_t hidden = x.ne[0];
    require(hidden != kScreenedGemvHidden, "the top form serves q4 proposal heads (widths 3,072, 2,560 and 2,048)");
    validate_screen(screen, hidden);
    const std::int32_t T = x.ne[1], R = screen.n;
    require(head.qtype == QType::Q4_G64_FP16 && head.layout == QuantLayout::RowSplit && head.n == R &&
                head.k == hidden && head.padded_shape[1] % 64 == 0 && head.padded_shape[1] >= hidden &&
                head.qhigh == nullptr && head.qdata != nullptr && head.scales != nullptr && aligned16(head.qdata),
            "the head must be a row-split q4_g64_fp16 [R, K] matching the screen");
    require(valid_rows >= 1 && valid_rows <= R, "valid_rows must be in [1, R]");
    const std::int32_t ranks = rows.ne[0];
    require(ranks >= 1 && ranks <= kScreenedHeadMaxRanks && rows.data != nullptr && rows.dtype == DType::I32 &&
                rows.is_contiguous() && rows.ne[1] == T && logprobs.data != nullptr && logprobs.dtype == DType::FP32 &&
                logprobs.is_contiguous() && logprobs.ne[0] == ranks && logprobs.ne[1] == T,
            "rows and logprobs must be contiguous I32 / FP32 [ranks, T] with ranks in [1, 32]");
    require(ranks <= policy.rescored, "the policy must rescore at least the ranks");
    const bool mapped = row_ids.data != nullptr;
    require(mapped == (tokens.data != nullptr), "row_ids and tokens are both given or both empty");
    if (mapped) {
        require(row_ids.dtype == DType::I32 && row_ids.numel() == R && tokens.dtype == DType::I32 && tokens.numel() == T,
                "row_ids must be I32 [R] and tokens I32 [T]");
    }
    auto scope          = workspace.scope();
    const Scratch scratch = allocate_scratch(workspace, T, policy.rescored);
    const int grid      = screen_grid(R / kItemRows);
    with_width(hidden, [&](auto width) {
        using W = decltype(width);
        if constexpr (W::kHidden != kScreenedGemvHidden) { run_screen<W, false, true>(screen_params(x, screen, valid_rows, scratch), grid, stream); }
    });
    const TopParams top{.x            = static_cast<const bf16*>(x.data),
                        .codes        = static_cast<const std::uint8_t*>(head.qdata),
                        .scales       = static_cast<const __half*>(head.scales),
                        .padded_k     = head.padded_shape[1],
                        .lists        = static_cast<const float2*>(scratch.lists.data),
                        .partials     = static_cast<const float2*>(scratch.partials.data),
                        .grid         = grid,
                        .columns      = T,
                        .margin       = policy.margin,
                        .cap          = policy.rescored,
                        .ranks        = ranks,
                        .rows_out     = static_cast<std::int32_t*>(rows.data),
                        .logprobs_out = static_cast<float*>(logprobs.data),
                        .row_ids      = mapped ? static_cast<const std::int32_t*>(row_ids.data) : nullptr,
                        .tokens       = mapped ? static_cast<std::int32_t*>(tokens.data) : nullptr};
    with_width(hidden, [&](auto width) {
        using W = decltype(width);
        if constexpr (W::kHidden != kScreenedGemvHidden) {
            CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kSelectThreads), 0, stream}, screened_top_kernel<W, TopForm::Logprobs>, top));
        }
    });
}

void screened_head_candidates(const Tensor& x, const Weight& head, const Weight& screen, const ScreenedHeadPolicy& policy,
                              const Tensor& row_ids, Tensor& candidate_ids, Tensor& candidate_scores,
                              WorkspaceArena& workspace, cudaStream_t stream) {
    validate_policy(policy);
    validate_x(x);
    const std::int32_t hidden = x.ne[0];
    validate_screen(screen, hidden);
    const std::int32_t T = x.ne[1], R = screen.n;
    const bool gemv = hidden == kScreenedGemvHidden;
    require(gemv || (head.qtype == QType::Q4_G64_FP16 && head.layout == QuantLayout::RowSplit && head.n == R &&
                     head.k == hidden && head.padded_shape[1] % 64 == 0 && head.padded_shape[1] >= hidden &&
                     head.qhigh == nullptr && head.qdata != nullptr && head.scales != nullptr && aligned16(head.qdata)),
            "the head must be a row-split q4_g64_fp16 [R, K] matching the screen");
    constexpr std::int32_t kRanks = kScreenedTopkCandidates;
    const auto listed = [&](const Tensor& t, DType dtype) {
        return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[0] == kRanks && t.ne[1] == T &&
               t.ne[2] == 1 && t.ne[3] == 1;
    };
    require(listed(candidate_ids, DType::I32) && listed(candidate_scores, DType::FP32),
            "the candidates must be contiguous I32 / FP32 [16, T]");
    require(row_ids.data == nullptr || (row_ids.dtype == DType::I32 && row_ids.numel() == R), "row_ids must be I32 [R] or empty");
    const GemvRows gemv_head = gemv ? gemv_rows(head, R, hidden) : GemvRows{};
    auto scope            = workspace.scope();
    const Scratch scratch = allocate_scratch(workspace, T, policy.rescored);
    const int grid        = screen_grid(R / kItemRows);
    ScreenParams params   = screen_params(x, screen, gemv ? head.n : R, scratch);
    params.partials       = nullptr;
    const TopParams top{.x            = static_cast<const bf16*>(x.data),
                        .codes        = gemv ? nullptr : static_cast<const std::uint8_t*>(head.qdata),
                        .scales       = gemv ? nullptr : static_cast<const __half*>(head.scales),
                        .padded_k     = head.padded_shape[1],
                        .lists        = static_cast<const float2*>(scratch.lists.data),
                        .partials     = nullptr,
                        .grid         = grid,
                        .columns      = T,
                        .margin       = policy.margin,
                        .cap          = policy.rescored,
                        .ranks        = kRanks,
                        .rows_out     = static_cast<std::int32_t*>(candidate_ids.data),
                        .logprobs_out = static_cast<float*>(candidate_scores.data),
                        .row_ids      = static_cast<const std::int32_t*>(row_ids.data),
                        .tokens       = nullptr,
                        .gemv         = gemv_head};
    with_width(hidden, [&](auto width) {
        using W = decltype(width);
        run_screen<W, false, false>(params, grid, stream);
        constexpr TopForm form = W::kHidden == kScreenedGemvHidden ? TopForm::RawGemv : TopForm::RawQ4;
        CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kSelectThreads), 0, stream}, screened_top_kernel<W, form>, top));
    });
}

namespace {

// screened_head_logits, or with `support` (its counts) screened_head_support.
void rescored_logits(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                     std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits, const Tensor* support,
                     WorkspaceArena& workspace, cudaStream_t stream, const ScreenedHeadDraw* draw = nullptr, const Tensor* terms = nullptr,
                     std::int32_t ranks = 1, const Tensor* allowed = nullptr, const ScreenedHeadRows* rows = nullptr) {
    validate_policy(policy);
    require(ranks >= 1 && ranks <= policy.rescored, "ranks must be in [1, policy.rescored]");
    const std::int32_t cap = draw != nullptr ? draw->policy.rescored : policy.rescored;
    if (draw != nullptr) {
        validate_policy(draw->policy);
        require(support == nullptr && draw->word.data != nullptr && draw->word.dtype == DType::I32 && draw->word.numel() == 1 &&
                    cap >= policy.rescored && draw->ranks >= 1 && draw->ranks <= cap,
                "a draw needs an I32 [1] word, at least the call's rescored rows and ranks within them");
    }
    validate_x(x);
    const std::int32_t hidden = x.ne[0];
    validate_screen(screen, hidden);
    const std::int32_t T = x.ne[1], items_rows = screen.n;
    // The head's rows: the screen's, or at the GEMV's width up to fifteen fewer.
    const bool padded    = hidden == kScreenedGemvHidden && logits.ne[0] > items_rows - kItemRows && logits.ne[0] < items_rows;
    const std::int32_t R = padded ? logits.ne[0] : items_rows;
    const bool rows_bf16 = bf16_head.data != nullptr;
    const bool packed    = !rows_bf16 && head.qtype == QType::BF16_P12;
    if (rows_bf16) {
        require(head.qdata == nullptr && bf16_head.dtype == DType::BF16 && bf16_head.is_contiguous() &&
                    bf16_head.ne[0] == hidden && bf16_head.ne[1] == R && bf16_head.ne[2] == 1 && aligned16(bf16_head.data),
                "a BF16 head must be contiguous, aligned rows [R, K] (a BF16 tensor [K, R]) matching the screen");
    } else if (packed) {
        require(head.layout == QuantLayout::P12Rows && head.n == R && head.k == hidden && head.qdata != nullptr,
                "a packed BF16 head must be bf16_p12 rows [R, K] matching the screen");
    } else {
        require(head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit && head.n == R &&
                    head.k == hidden && head.padded_shape[1] % 32 == 0 && head.padded_shape[1] >= hidden &&
                    head.qhigh == nullptr && head.qdata != nullptr && head.scales != nullptr && aligned16(head.qdata),
                "the head must be BF16 rows, bf16_p12 rows or a row-split q8_g32_fp16 [R, K] matching the screen");
    }
    require(valid_rows >= 1 && valid_rows <= R, "valid_rows must be in [1, R]");
    require(logits.data != nullptr && logits.dtype == DType::FP32 && logits.is_contiguous() && logits.ne[0] == R &&
                logits.ne[1] == T && logits.ne[2] == 1 && logits.ne[3] == 1,
            "logits must be contiguous FP32 [R, T]");
    require(support == nullptr || (support->data != nullptr && support->dtype == DType::I32 && support->is_contiguous() &&
                                   support->numel() == T),
            "counts must be contiguous I32 [T]");
    require(terms == nullptr || (terms->data != nullptr && terms->dtype == DType::FP32 && terms->is_contiguous() && terms->ne[0] == R && terms->ne[1] == T &&
                                 terms->numel() == static_cast<std::int64_t>(R) * T && support == nullptr),
            "an adapter's terms must be contiguous FP32 [R, T] beside logits");
    require(allowed == nullptr || (support != nullptr && hidden == Width3072::kHidden && allowed->data != nullptr && allowed->dtype == DType::I32 &&
                                   allowed->is_contiguous() && allowed->ne[0] >= (R + 31) / 32 && allowed->ne[1] == T &&
                                   allowed->numel() == static_cast<std::int64_t>(allowed->ne[0]) * T),
            "the allowed rows must be contiguous I32 [at least R / 32, T] beside a support at 3,072");
    require(rows == nullptr || (support == nullptr && terms == nullptr && rows->masks.data != nullptr && rows->masks.dtype == DType::I32 &&
                                rows->masks.is_contiguous() && std::int64_t{32} * rows->masks.ne[0] >= valid_rows && rows->slots.data != nullptr &&
                                rows->slots.dtype == DType::I32 && rows->slots.is_contiguous() && rows->slots.numel() == T),
            "the rows that exist must be contiguous I32 masks [at least valid_rows / 32, n] and slots [T], beside logits without an adapter's terms");
    auto scope            = workspace.scope();
    const Scratch scratch = allocate_scratch(workspace, T, cap);
    const int grid        = screen_grid(items_rows / kItemRows);
    ScreenParams params   = screen_params(x, screen, valid_rows, scratch);
    params.logit_rows     = R;
    params.partials       = nullptr;
    params.draw           = draw != nullptr ? static_cast<const std::int32_t*>(draw->word.data) : nullptr;
    if (support != nullptr) {
        // Before the screen, which waits for it: the rescore's stores come after both.
        nothing_kernel<<<512, 256, 0, stream>>>(static_cast<float*>(logits.data), logits.numel());
        CUDA_CHECK(cudaGetLastError());
        if (allowed != nullptr) {
            params.allowed       = static_cast<const std::uint32_t*>(allowed->data);
            params.allowed_words = allowed->ne[0];
            run_screen<Width3072, false, false, RowTerms::Allowed>(params, grid, stream);
        } else {
            with_width(hidden, [&](auto width) { run_screen<decltype(width), false, false>(params, grid, stream); });
        }
    } else {
        params.logits = static_cast<float*>(logits.data);
        params.terms  = terms != nullptr ? static_cast<const float*>(terms->data) : nullptr;
        if (rows != nullptr) {
            params.allowed       = static_cast<const std::uint32_t*>(rows->masks.data);
            params.allowed_words = rows->masks.ne[0];
            params.allowed_slots = static_cast<const std::int32_t*>(rows->slots.data);
        }
        with_width(hidden, [&](auto width) {
            if (terms != nullptr) {
                run_screen<decltype(width), true, false, RowTerms::Addend>(params, grid, stream);
            } else if (rows != nullptr) {
                run_screen<decltype(width), true, false, RowTerms::Allowed>(params, grid, stream);
            } else {
                run_screen<decltype(width), true, false>(params, grid, stream);
            }
        });
    }
    const ListParams list{.lists   = static_cast<const float2*>(scratch.lists.data),
                          .grid    = grid,
                          .margin  = policy.margin,
                          .cap     = cap,
                          .entries = static_cast<std::int32_t*>(scratch.entries.data),
                          .counts  = static_cast<std::int32_t*>(support ? support->data : scratch.counts.data),
                          .ranks   = ranks,
                          .draw    = params.draw,
                          .own_cap = policy.rescored,
                          .draw_margin = draw != nullptr ? draw->policy.margin : 0.0F,
                          .draw_ranks  = draw != nullptr ? draw->ranks : 1};
    CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kSelectThreads), 0, stream}, screened_list_kernel, list));
    if (hidden == kScreenedGemvHidden && (rows_bf16 || packed)) {
        const GemvRescoreParams rescore{.x          = static_cast<const bf16*>(x.data),
                                        .head       = rows_bf16 ? GemvRows{.rows = static_cast<const bf16*>(bf16_head.data)}
                                                              : gemv_rows(head, items_rows, hidden),
                                        .vocab_rows = R,
                                        .columns    = T,
                                        .cap        = cap,
                                        .entries    = list.entries,
                                        .counts     = list.counts,
                                        .logits     = static_cast<float*>(logits.data)};
        const int warps = T * cap;
        CUDA_CHECK(pdl::launch_consumer({dim3((warps + kSelectWarps - 1) / kSelectWarps), dim3(kSelectThreads), 0, stream},
                                        gemv_rescore_kernel<Width2304>, rescore));
    } else if (rows_bf16) {
        detail::screened_head::bf16_rescore(x, bf16_head.data, R, T, list.entries, list.counts, cap,
                                            static_cast<float*>(logits.data), false, stream);
    } else if (packed) {
        // Every entry is a row of the head (screened_list_kernel), so the gather reports no fault.
        const std::int32_t listed = T * cap;
        const Tensor ids(scratch.entries.data, DType::I32, {listed});
        Tensor rows = workspace.alloc(DType::BF16, {hidden, listed}, 256);
        embedding(ids, head, rows, stream);
        detail::screened_head::bf16_rescore(x, rows.data, R, T, list.entries, list.counts, cap,
                                            static_cast<float*>(logits.data), true, stream);
    } else if (detail::projection_q8_mma_route_supported(R, hidden, head.padded_shape[1], T)) {
        detail::projection_q8_mma_listed(
            static_cast<const bf16*>(x.data), hidden, head.padded_shape[1], T, R,
            static_cast<const std::int8_t*>(head.qdata), static_cast<const __half*>(head.scales), list.entries,
            list.counts, cap, static_cast<float*>(logits.data), stream);
    } else {
        const Q8RescoreParams q8{.x          = static_cast<const bf16*>(x.data),
                                 .codes      = static_cast<const std::int8_t*>(head.qdata),
                                 .scales     = static_cast<const __half*>(head.scales),
                                 .padded_k   = head.padded_shape[1],
                                 .vocab_rows = R,
                                 .columns    = T,
                                 .cap        = cap,
                                 .entries    = list.entries,
                                 .counts     = list.counts,
                                 .logits     = static_cast<float*>(logits.data)};
        const int warps = T * cap;
        with_width(hidden, [&](auto width) {
            CUDA_CHECK(pdl::launch_consumer(
                {dim3((warps + kSelectWarps - 1) / kSelectWarps), dim3(kSelectThreads), 0, stream},
                q8_rescore_kernel<decltype(width)>, q8));
        });
    }
    if (terms != nullptr) {
        CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kSelectThreads), 0, stream}, listed_terms_kernel, list.entries, list.counts, cap, R,
                                        params.terms, static_cast<float*>(logits.data)));
    }
}

} // namespace

void screened_head_logits(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                          std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits,
                          WorkspaceArena& workspace, cudaStream_t stream, const ScreenedHeadDraw* draw, const Tensor* terms,
                          const ScreenedHeadRows* rows) {
    rescored_logits(x, bf16_head, head, screen, valid_rows, policy, logits, nullptr, workspace, stream, draw, terms, 1, nullptr, rows);
}

void screened_head_support(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                           std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits, Tensor& counts,
                           WorkspaceArena& workspace, cudaStream_t stream, std::int32_t ranks, const Tensor* allowed) {
    rescored_logits(x, bf16_head, head, screen, valid_rows, policy, logits, &counts, workspace, stream, nullptr, nullptr, ranks, allowed);
}

void screened_head_rows(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                        std::int32_t valid_rows, std::int32_t ranks, const ScreenedHeadPolicy& policy, Tensor& rows,
                        Tensor& logits, Tensor& counts, WorkspaceArena& workspace, cudaStream_t stream) {
    validate_policy(policy);
    validate_x(x);
    const std::int32_t hidden = x.ne[0];
    validate_screen(screen, hidden);
    const std::int32_t T = x.ne[1], R = screen.n, cap = policy.rescored;
    const bool rows_bf16 = bf16_head.data != nullptr, list_only = logits.data == nullptr;
    if (rows_bf16) {
        require(head.qdata == nullptr && bf16_head.dtype == DType::BF16 && bf16_head.is_contiguous() &&
                    bf16_head.ne[0] == hidden && bf16_head.ne[1] == R && bf16_head.ne[2] == 1 && aligned16(bf16_head.data),
                "a BF16 head must be contiguous, aligned rows [R, K] (a BF16 tensor [K, R]) matching the screen");
    } else if (!list_only) {
        require(head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit && head.n == R &&
                    head.k == hidden && head.padded_shape[1] % 32 == 0 && head.padded_shape[1] >= hidden &&
                    head.qhigh == nullptr && head.qdata != nullptr && head.scales != nullptr && aligned16(head.qdata),
                "the head must be BF16 rows or a row-split q8_g32_fp16 [R, K] matching the screen");
    }
    require(valid_rows >= 1 && valid_rows <= R, "valid_rows must be in [1, R]");
    require(ranks >= 1 && ranks <= cap, "ranks must be in [1, policy.rescored]");
    const auto shaped = [&](const Tensor& t, DType dtype, std::int64_t elements) {
        return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.numel() == elements;
    };
    require(shaped(rows, DType::I32, static_cast<std::int64_t>(cap) * T) && rows.ne[0] == cap &&
                (list_only || shaped(logits, DType::FP32, static_cast<std::int64_t>(cap) * T)) &&
                shaped(counts, DType::I32, T),
            "rows I32 and logits FP32 (or empty) [policy.rescored, T], counts I32 [T]");
    auto scope            = workspace.scope();
    const Scratch scratch = allocate_scratch(workspace, T, cap);
    const int grid        = screen_grid(R / kItemRows);
    ScreenParams params   = screen_params(x, screen, valid_rows, scratch);
    params.partials       = nullptr;
    with_width(hidden, [&](auto width) { run_screen<decltype(width), false, false>(params, grid, stream); });
    const ListParams list{.lists   = static_cast<const float2*>(scratch.lists.data),
                          .grid    = grid,
                          .margin  = policy.margin,
                          .cap     = cap,
                          .entries = static_cast<std::int32_t*>(rows.data),
                          .counts  = static_cast<std::int32_t*>(counts.data),
                          .ranks   = ranks};
    CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kSelectThreads), 0, stream}, screened_list_kernel, list));
    if (list_only) { return; }
    const RowsRescoreParams rescore{.x        = static_cast<const bf16*>(x.data),
                                    .head     = rows_bf16 ? bf16_head.data : head.qdata,
                                    .scales   = rows_bf16 ? nullptr : static_cast<const __half*>(head.scales),
                                    .padded_k = rows_bf16 ? hidden : head.padded_shape[1],
                                    .columns  = T,
                                    .cap      = cap,
                                    .entries  = list.entries,
                                    .logits   = static_cast<float*>(logits.data)};
    const int warps = T * cap;
    with_width(hidden, [&](auto width) {
        const auto kernel = rows_bf16 ? rows_rescore_kernel<decltype(width), false> : rows_rescore_kernel<decltype(width), true>;
        CUDA_CHECK(pdl::launch_consumer({dim3((warps + kSelectWarps - 1) / kSelectWarps), dim3(kSelectThreads), 0, stream},
                                        kernel, rescore));
    });
}

} // namespace infernix::ops
