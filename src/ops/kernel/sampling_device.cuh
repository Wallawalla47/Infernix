#pragma once

// Shared implementation primitives for include/infernix/ops/sampling.h and
// include/infernix/ops/speculative_round.h. The ordering key is exact for finite BF16
// logits (including numeric-zero ties); candidate storage is bounded by the
// semantic top-20 cap and all global staging is supplied by the caller.

#include "ops/common/math.h"
#include "ops/common/sampling_workspace.h"
#include "ops/common/score_id_order.cuh"
#include "infernix/ops/sampling.h"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>

#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace infernix::ops {

using SamplingGroupSort =
    cub::BlockMergeSort<unsigned long long, kSamplerGroupBlock, kSamplerGroupItemsPerThread>;
inline constexpr int kSamplingTileWarps              = kSamplerBlock / 32;
inline constexpr int kSamplingTileIndexBits          = 9;
inline constexpr unsigned int kSamplingTileIndexMask = (1u << kSamplingTileIndexBits) - 1u;
static_assert(kSamplerPartialTileItems == (1 << kSamplingTileIndexBits));

using SamplingTileWarpSort     = cub::WarpMergeSort<unsigned long long, kSamplerItemsPerThread>;
using SamplingBf16TileWarpSort = cub::WarpMergeSort<unsigned int, kSamplerItemsPerThread>;

struct SamplingTileTopKStorage {
    typename SamplingTileWarpSort::TempStorage warp[kSamplingTileWarps];
    unsigned long long candidates[kSamplingTileWarps * kSamplerCandidateCap];
};

struct SamplingBf16TileTopKStorage {
    typename SamplingBf16TileWarpSort::TempStorage warp[kSamplingTileWarps];
    unsigned int candidates[kSamplingTileWarps * kSamplerCandidateCap];
};

union SamplingPartialTopKStorage {
    SamplingTileTopKStorage fp32;
    SamplingBf16TileTopKStorage bf16;
};

struct SamplingKeyGreater {
    __device__ __forceinline__ bool operator()(unsigned long long a, unsigned long long b) const {
        return a > b;
    }
};

struct SamplingUintGreater {
    __device__ __forceinline__ bool operator()(unsigned int a, unsigned int b) const {
        return a > b;
    }
};

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0,1) from (seed, position, purpose, sub). Pure function of
// its inputs so it is safe under CUDA-graph replay (no mutable RNG state).
__device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                  int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40); // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Candidate ordering: higher value wins, ties broken by lower vocab index.
__device__ __forceinline__ bool sampling_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// True when (v,i) ranks strictly below pivot (pv,pi) in the ordering above.
__device__ __forceinline__ bool sampling_worse_than(float v, int i, float pv, int pi) {
    return pv > v || (pv == v && pi < i);
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

// Greedy NaN policy (RX-426): a NaN score never wins, as in sampling_better. sampling_sort_key orders a positive NaN
// above +inf and a negative NaN below -inf; a greedy key outside [-inf, +inf] becomes the sentinel 0, so a row with no
// non-NaN score reduces to key 0 (NaN) and is reported non-finite like the single-block route's. Finite keys are unchanged.
__device__ __forceinline__ unsigned long long sampling_greedy_key(unsigned long long key) {
    constexpr unsigned int kLowest = 0x007FFFFFu; // ordered_score_bits(-inf)
    constexpr unsigned int kHighest = 0xFF800000u; // ordered_score_bits(+inf)
    return (static_cast<unsigned int>(key >> 32) - kLowest) <= (kHighest - kLowest) ? key : 0ull;
}

__device__ __forceinline__ unsigned int sampling_bf16_tile_sort_key(__nv_bfloat16 v,
                                                                    int tile_index) {
    unsigned int bits = __bfloat16_as_ushort(v);
    if ((bits & 0x7fffu) == 0u) { bits = 0u; }
    const unsigned int ordered = (bits & 0x8000u) ? ((~bits) & 0xffffu) : (bits ^ 0x8000u);
    return (ordered << kSamplingTileIndexBits) |
           (kSamplingTileIndexMask - static_cast<unsigned int>(tile_index));
}

// sampling_greedy_key for the 32-bit BF16 tile key (16 ordered value bits above the tile index).
__device__ __forceinline__ unsigned int sampling_greedy_bf16_tile_key(unsigned int key) {
    return ((key >> kSamplingTileIndexBits) - 0x007Fu) <= (0xFF80u - 0x007Fu) ? key : 0u;
}

__device__ __forceinline__ unsigned long long sampling_expand_bf16_tile_sort_key(unsigned int key,
                                                                                 int tile_start) {
    if (key == 0u) { return 0ull; }
    const unsigned int ordered = key >> kSamplingTileIndexBits;
    const unsigned int bits    = (ordered & 0x8000u) ? (ordered ^ 0x8000u) : ((~ordered) & 0xffffu);
    const int token            = tile_start + static_cast<int>(kSamplingTileIndexMask) -
                      static_cast<int>(key & kSamplingTileIndexMask);
    return sampling_sort_key(__uint_as_float(bits << 16), token);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    // top_k is clamped to the pipeline cap: top_k <= 0 (no explicit limit) or a
    // top_k larger than the cap both select the full kSamplerCandidateCap set.
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ inline void sampling_store_tile_topk(unsigned long long (&keys)[kSamplerItemsPerThread],
                                                int cap, SamplingWorkspace workspace, int col,
                                                int partial, SamplingTileTopKStorage& storage) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    SamplingTileWarpSort(storage.warp[warp]).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = lane * kSamplerItemsPerThread + item;
        if (rank < kSamplerCandidateCap) {
            storage.candidates[warp * kSamplerCandidateCap + rank] = keys[item];
        }
    }
    __syncthreads();

    if (warp != 0) { return; }
    if (lane < kSamplingTileWarps) {
        constexpr unsigned int kMergeMask = (1u << kSamplingTileWarps) - 1u;
        int position                      = 0;
        for (int rank = 0; rank < cap; ++rank) {
            const unsigned long long key =
                storage.candidates[lane * kSamplerCandidateCap + position];
            const unsigned int high     = static_cast<unsigned int>(key >> 32);
            const unsigned int max_high = __reduce_max_sync(kMergeMask, high);
            const unsigned int low      = high == max_high ? static_cast<unsigned int>(key) : 0u;
            const unsigned int max_low  = __reduce_max_sync(kMergeMask, low);
            const unsigned int winners =
                __ballot_sync(kMergeMask, high == max_high && low == max_low);
            const int source = __ffs(static_cast<int>(winners)) - 1;
            if (lane == 0) {
                const int off = sampling_partial_offset(workspace, col, partial, rank);
                workspace.partial_keys[off] =
                    (static_cast<unsigned long long>(max_high) << 32) | max_low;
            }
            if (lane == source) { ++position; }
        }
    }
}

__device__ inline void sampling_store_bf16_tile_topk(unsigned int (&keys)[kSamplerItemsPerThread],
                                                     int cap, int tile_start,
                                                     SamplingWorkspace workspace, int col,
                                                     int partial,
                                                     SamplingBf16TileTopKStorage& storage) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    SamplingBf16TileWarpSort(storage.warp[warp]).Sort(keys, SamplingUintGreater{});
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = lane * kSamplerItemsPerThread + item;
        if (rank < kSamplerCandidateCap) {
            storage.candidates[warp * kSamplerCandidateCap + rank] = keys[item];
        }
    }
    __syncthreads();

    if (warp != 0) { return; }
    if (lane < kSamplingTileWarps) {
        constexpr unsigned int kMergeMask = (1u << kSamplingTileWarps) - 1u;
        int position                      = 0;
        for (int rank = 0; rank < cap; ++rank) {
            const unsigned int key     = storage.candidates[lane * kSamplerCandidateCap + position];
            const unsigned int best    = __reduce_max_sync(kMergeMask, key);
            const unsigned int winners = __ballot_sync(kMergeMask, key == best);
            const int source           = __ffs(static_cast<int>(winners)) - 1;
            if (lane == 0) {
                const int off = sampling_partial_offset(workspace, col, partial, rank);
                workspace.partial_keys[off] = sampling_expand_bf16_tile_sort_key(best, tile_start);
            }
            if (lane == source) { ++position; }
        }
    }
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

// Whether a row's logits take sampling_adjusted_logit's penalties or its open-reasoning exclusion (the
// grammar mask is tested separately by each caller).
__device__ __forceinline__ bool sampling_adjusts(const SamplingConfig& c) {
    return c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f || c.reasoning_close >= 0;
}

// Applies presence/frequency penalties to a raw logit. `overlay`/`overlay_len`
// carry a round-local count overlay: tokens already committed earlier in the
// current speculative round but not yet flushed to the global `token_counts`. For speculative
// verify column `col` the overlay is exactly drafts[0..col-1] (statically known,
// since column `col` is only consumed when every earlier draft was accepted), so
// the penalty at each column sees the same prefix a per-token sampler would.
// Non-speculative callers pass no overlay. The scan is bounded by k and
// only runs when penalties are active, so it is free on the no-penalty path.
// An end-of-turn token of a row in open reasoning, and its withheld token, are excluded until the overlay holds the
// close token (SamplingConfig::reasoning_close).
__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    if (c.mask.words && !(c.mask.words[overlay_len * c.mask.stride + v / 32] & (1u << (v % 32)))) {
        return -CUDART_INF_F;
    }
    if (c.reasoning_close >= 0 &&
        (v == c.reasoning_ends[0] || v == c.reasoning_ends[1] || v == c.reasoning_withheld)) {
        bool closed = false;
        for (int j = 0; j < overlay_len; ++j) { closed = closed || overlay[j] == c.reasoning_close; }
        if (!closed) { return -CUDART_INF_F; }
    }
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

__device__ __forceinline__ void sampling_insert_candidate(float* vals, int* idxs, int cap, float v,
                                                          int idx) {
    if (cap <= 0 || !sampling_better(v, idx, vals[cap - 1], idxs[cap - 1])) { return; }
    int pos = cap - 1;
    while (pos > 0 && sampling_better(v, idx, vals[pos - 1], idxs[pos - 1])) {
        vals[pos] = vals[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

__device__ inline void sampling_sort_tile_desc(float* vals, int* idxs) {
    const int tid = threadIdx.x;
    for (int size = 2; size <= kSamplerTileItems; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int other = tid ^ stride;
            __syncthreads();
            if (other > tid) {
                const float ov        = vals[other];
                const int oi          = idxs[other];
                const bool descending = ((tid & size) == 0);
                const bool swap       = descending ? sampling_better(ov, oi, vals[tid], idxs[tid])
                                                   : sampling_better(vals[tid], idxs[tid], ov, oi);
                if (swap) {
                    const float tv = vals[tid];
                    const int ti   = idxs[tid];
                    vals[tid]      = ov;
                    idxs[tid]      = oi;
                    vals[other]    = tv;
                    idxs[other]    = ti;
                }
            }
            __syncthreads();
        }
    }
}

// A row without a finite selection (sampling.h): the model's execution failed (the caller provides
// nonempty masks). It is reported through cfg.nonfinite for the caller to fail the request, and
// token 0, an id every consumer of the round can index, takes the selection's place.
__device__ __forceinline__ int sampling_report_nonfinite(const SamplingConfig& cfg) {
    if (cfg.nonfinite != nullptr) { *cfg.nonfinite = 1; }
    return 0;
}

// RX-09, RX-113: the magnitude of a scaled logit (v / T, or a whole-vocabulary key v / T + g) from which its float
// step (2^-7 and up) no longer holds the arithmetic's precision; such a row's weights or keys are centred on its best
// value (sampling_normalize_support, sampling_full_exceptional).
constexpr float kSamplerExactBound = 65536.0f;

__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        while (n > 0 && !isfinite(cand_val[n - 1])) { --n; }
        if (n == 0 || !isfinite(cand_val[0])) {
            // No finite support: a one-token support at token 0 keeps every pick in range.
            cand_idx[0] = sampling_report_nonfinite(cfg);
            prob[0]     = 1.0f;
            *n_support  = 1;
        } else {
            // The support's weights exp(v_j / T - v_0 / T), the product v_j / T contracted into the subtraction: every
            // weight carries m's rounding error d = v_0 / T - m, a common factor exp(d) that the normalisation removes
            // while |d| stays small. From |m| = 2^16 (kSamplerExactBound) d reaches 2^-8, and at a temperature so low
            // that |m| passes 2^31 or so exp(d) underflows or overflows for every entry, the leading one included
            // (RX-113, 2026-12-14: tied logits of 19 at T 1e-9 gave m's error -512, every weight 0, and the draws fell
            // to the support's last entry under the CDF and its first under Gumbel-max); where v_0 / T is not finite
            // (or 1 / T overflows) the scaled terms are infinite and their difference NaN (RX-09, 2026-12-13). Such rows
            // take their weights from the differences, exp((v_j - v_0) / T): an exact tie weighs 1 at any positive T
            // and every other entry keeps its difference (exact for a near neighbour, Sterbenz) or weighs 0 once the
            // quotient overflows. Below the bound the scaled arithmetic and its bits are unchanged (|logit| / T under
            // 2^16: every temperature of 0.001 or more with logits within +-65).
            // The quotient is (v_j - v_0) s times 1 / (T s), one reciprocal outside the loop (a division in it calls the
            // division's slow path and spills): s = 1 where 1 / T is finite, there every nonzero difference is at least
            // 2^-24 |v_0| > 2^-24 T FLT_MAX and weighs 0 either way; s = 2^24 where 1 / T overflows (T s is normal).
            const float inv_temp = 1.0f / cfg.temperature;
            const float m        = cand_val[0] * inv_temp;
            const bool centred   = !(fabsf(m) < kSamplerExactBound);
            const float scale    = isfinite(inv_temp) ? 1.0f : 0x1p24f;
            const float inv_diff = centred && !isfinite(inv_temp) ? 1.0f / (cfg.temperature * scale) : inv_temp;
            float sum            = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float e = centred ? __expf((cand_val[j] - cand_val[0]) * scale * inv_diff)
                                        : __expf(cand_val[j] * inv_temp - m);
                prob[j]       = e;
                sum += e;
            }
            const float e0           = prob[0];
            const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
            const bool top_p_active  = (cfg.top_p < 1.0f);
            const float top_p_target = cfg.top_p * sum;
            float cum                = 0.0f;
            int support              = 0;
            for (int j = 0; j < n; ++j) {
                if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
                cum += prob[j];
                support = j + 1;
                if (top_p_active && cum >= top_p_target) { break; }
            }
            if (support < 1) { support = 1; }
            // A weight that underflowed to 0 ends the support (weights do not increase along the sorted entries): the
            // normalised mass can sum to just below 1, and a draw above that sum falls through the inverse CDF to the
            // last entry, which must have mass (candidates RX-176: 12 tied logits and one far below drew the zero-weight
            // tail at u = 1 - 2^-24). Rows without such a tail keep their support and bits.
            while (support > 1 && !(prob[support - 1] > 0.0f)) { --support; }
            float ssum = 0.0f;
            for (int j = 0; j < support; ++j) { ssum += prob[j]; }
            const float inv = 1.0f / ssum;
            for (int j = 0; j < support; ++j) { prob[j] *= inv; }
            *n_support = support;
        }
    }
    __syncthreads();
}

// A logit as FP32 (exact for both storage types; FP32 logits are the lossless route's).
__device__ __forceinline__ float sampling_logit(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ float sampling_logit(float value) { return value; }

// All threads of the block must call. Small-column exact truncated support
// builder used by unit tests and any <=256-token column. It sorts one shared
// tile and then applies the same top-p/min-p renormalization as the large path.
template <class Logit>
__device__ inline void
sampling_build_truncated_small(const Logit* logits, std::int64_t base, std::int32_t vocab,
                               const SamplingConfig& cfg, float* tile_val, int* tile_idx,
                               float* cand_val, int* cand_idx, float* prob, int* n_support,
                               const std::int32_t* overlay = nullptr, int overlay_len = 0) {
    const int tid = threadIdx.x;
    const int cap = sampling_candidate_cap(cfg, vocab);
    if (tid < kSamplerTileItems) {
        if (tid < vocab) {
            const float x = sampling_adjusted_logit(sampling_logit(logits[base + tid]), tid, cfg,
                                                    overlay, overlay_len);
            tile_val[tid] = x;
            tile_idx[tid] = tid;
        } else {
            tile_val[tid] = -CUDART_INF_F;
            tile_idx[tid] = INT_MAX;
        }
    }
    __syncthreads();
    sampling_sort_tile_desc(tile_val, tile_idx);
    if (tid < cap) {
        cand_val[tid] = tile_val[tid];
        cand_idx[tid] = tile_idx[tid];
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, cap);
}

// Single-block fallback for large columns when the finite multi-block workspace
// route cannot represent the launch. It still reads each vocab entry once and
// keeps a bounded per-thread top-20, so it avoids a top_k*vocab global reread.
template <class Logit>
__device__ inline void sampling_build_truncated_block_fast(
    const Logit* logits, std::int64_t base, std::int32_t vocab, const SamplingConfig& cfg,
    float* merge_val, int* merge_idx, float* cand_val, int* cand_idx, float* prob, int* n_support,
    const std::int32_t* overlay = nullptr, int overlay_len = 0) {
    const int tid = threadIdx.x;
    const int cap = sampling_candidate_cap(cfg, vocab); // always <= kSamplerFastCandidates

    float local_val[kSamplerFastCandidates];
    int local_idx[kSamplerFastCandidates];
#pragma unroll
    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        local_val[j] = -CUDART_INF_F;
        local_idx[j] = INT_MAX;
    }

    const int fast_cap = cap;
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg, overlay,
                                                overlay_len);
        sampling_insert_candidate(local_val, local_idx, fast_cap, x, v);
    }

    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        const int off  = tid * kSamplerFastCandidates + j;
        merge_val[off] = local_val[j];
        merge_idx[off] = local_idx[j];
    }
    __syncthreads();

    if (tid == 0) {
        for (int j = 0; j < cap; ++j) {
            cand_val[j] = -CUDART_INF_F;
            cand_idx[j] = INT_MAX;
        }
        const int merge_n = blockDim.x * kSamplerFastCandidates;
        for (int p = 0; p < merge_n; ++p) {
            const int idx = merge_idx[p];
            if (idx == INT_MAX) { continue; }
            sampling_insert_candidate(cand_val, cand_idx, fast_cap, merge_val[p], idx);
        }
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, fast_cap);
}

// Gumbel-max (SamplingConfig::gumbel_max): a support entry's score log p + g, g = -log(-log u) with u
// from (seed, the produced token's position, kSamplePurposeGumbel, token) moved into (0, 1). Fixed
// intrinsics, so every kernel scores an entry the same. The top 24-bit draw plus 2^-25 rounds to 1.0f,
// whose noise would be infinite (the entry would win whatever its probability, 2^-24 an entry): u is held
// at the float below 1 (noise <= ~16.6); every other draw keeps its value (2026-11-24).
__device__ __forceinline__ float sampling_gumbel_score(float p, unsigned long long seed, int position,
                                                       int token) {
    const float u = fminf(sampling_uniform(seed, position, kSamplePurposeGumbel, static_cast<unsigned int>(token)) +
                              (1.0f / 33554432.0f),
                          0x1.fffffep-1f);
    return __fadd_rn(__logf(p), -__logf(-__logf(u)));
}

// SamplingConfig::full_vocabulary: a token's key adjusted / temperature + g, g the noise sampling_gumbel_score adds.
// g is finite, so the key is finite exactly when the adjusted value is (and its quotient by the temperature does not
// overflow): the winner's key judges the row's finiteness as greedy's does.
__device__ __forceinline__ bool sampling_full(const SamplingConfig& c) {
    return c.full_vocabulary && c.temperature > 0.0f;
}

// The noise draws on sampling_uniform's key (seed, position, kSamplePurposeGumbel, token) but takes 32 of its bits as
// w = 1 - u (half a step in from either end, at most the float below 1) and -log u as -log1p(-w), so it stays finite
// and keeps its precision near u = 1: sampling_gumbel_score's u + 2^-25 rounds to 1 at the top 24-bit draw (noise
// +inf), which over a whole vocabulary's 200K tokens is about one draw in 84. The largest noise, -log(-log1p(-2^-33)),
// is about 22.9, so a token below e^-22.9 of the top token's probability is never drawn. The candidate selector's
// full-vocabulary rows (candidate_selector_path) score their candidates with the same noise.
__device__ __forceinline__ float sampling_full_noise(unsigned long long seed, int position, int token) {
    unsigned long long key = sampling_splitmix64(
        seed ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) * 0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(key ^ (static_cast<unsigned long long>(kSamplePurposeGumbel) << 21) ^
                              (static_cast<unsigned long long>(static_cast<unsigned int>(token)) *
                               0x2545F4914F6CDD1Dull));
    const float w = fminf((static_cast<float>(static_cast<unsigned int>(key >> 32)) + 0.5f) * 0x1p-32f,
                          0x1.fffffep-1f);
    const float e = -log1pf(-w); // -log u, u = 1 - w
    return -__logf(e);
}

__device__ __forceinline__ float sampling_full_score(float adjusted, const SamplingConfig& c, int position,
                                                     int token) {
    return __fadd_rn(__fdiv_rn(adjusted, c.temperature), sampling_full_noise(c.seed, position, token));
}

// RX-09: a full-vocabulary row whose winning key adjusted / T + g has a magnitude of 2^16 or more, or is infinite, has
// lost the noise's precision: the key's float step is then at least 2^-7 (at T 1e-7 and a logit of 16 it is 16, so
// equal logits tied and the lower token won every draw; below about 1e-38 the quotient overflowed and the row was
// flagged non-finite). Such a row is drawn again with keys centred on its largest adjusted value M,
// (adjusted - M) / T + g, so a tied best token's key is its noise alone and a near one keeps its difference. A row
// whose winning key stays below the bound (|adjusted| / T < 2^16: every temperature of 0.001 or more with logits within
// +-65) keeps its keys and its bits; a NaN key keeps its non-finite report. The bound is kSamplerExactBound.
__device__ __forceinline__ bool sampling_full_exceptional(float key) {
    return !isnan(key) && !(fabsf(key) < kSamplerExactBound);
}

__device__ __forceinline__ float sampling_full_centred_score(float adjusted, float maximum, const SamplingConfig& c,
                                                             int position, int token) {
    return __fadd_rn(__fdiv_rn(__fsub_rn(adjusted, maximum), c.temperature),
                     sampling_full_noise(c.seed, position, token));
}

// Block-wide (every thread of the block calls it, blockDim.x a multiple of 32): the best (value, index) under
// sampling_better, returned to every thread.
__device__ inline void sampling_block_best(float& value, int& index) {
    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float v = __shfl_down_sync(kMask, value, offset);
        const int i   = __shfl_down_sync(kMask, index, offset);
        if (sampling_better(v, i, value, index)) {
            value = v;
            index = i;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __syncthreads(); // a previous call's readers are done with the slots
    if (lane == 0) {
        warp_value[warp] = value;
        warp_index[warp] = index;
    }
    __syncthreads();
    if (warp == 0) {
        const bool held = lane < static_cast<int>(blockDim.x >> 5);
        value           = held ? warp_value[lane] : -CUDART_INF_F;
        index           = held ? warp_index[lane] : INT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float v = __shfl_down_sync(kMask, value, offset);
            const int i   = __shfl_down_sync(kMask, index, offset);
            if (sampling_better(v, i, value, index)) {
                value = v;
                index = i;
            }
        }
        if (lane == 0) {
            warp_value[0] = value;
            warp_index[0] = index;
        }
    }
    __syncthreads();
    value = warp_value[0];
    index = warp_index[0];
}

// Block-wide: an exceptional full-vocabulary row's draw over the centred keys (sampling_full_exceptional), or -1 when
// the row's largest adjusted value or its winning key is not finite (the caller reports the row non-finite).
template <class Logit>
__device__ int sampling_full_exact_pick(const Logit* logits, std::int64_t base, int token_domain,
                                        const SamplingConfig& cfg, int produced) {
    float maximum = -CUDART_INF_F;
    int at        = INT_MAX;
    for (int v = threadIdx.x; v < token_domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg);
        if (sampling_better(x, v, maximum, at)) {
            maximum = x;
            at      = v;
        }
    }
    sampling_block_best(maximum, at);
    if (!isfinite(maximum)) { return -1; }
    float best   = -CUDART_INF_F;
    int best_idx = INT_MAX;
    for (int v = threadIdx.x; v < token_domain; v += blockDim.x) {
        const float x   = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg);
        const float key = sampling_full_centred_score(x, maximum, cfg, produced, v);
        if (sampling_better(key, v, best, best_idx)) {
            best     = key;
            best_idx = v;
        }
    }
    sampling_block_best(best, best_idx);
    return isfinite(best) ? best_idx : -1;
}

// thread-local: the Gumbel-max token over support entries 0..n-1 (idx_at(j), prob_at(j)); ties to
// the lower entry (the higher-probability one).
template <class IdxAt, class ProbAt>
__device__ inline int sampling_gumbel_pick(IdxAt idx_at, ProbAt prob_at, int n, unsigned long long seed,
                                           int position) {
    int best       = idx_at(0);
    float best_val = -CUDART_INF_F;
    for (int j = 0; j < n; ++j) {
        const int token = idx_at(j);
        const float s   = sampling_gumbel_score(prob_at(j), seed, position, token);
        if (s > best_val) {
            best_val = s;
            best     = token;
        }
    }
    return best;
}

// warp-wide: lane j < n holds support entry j; every lane returns the same token as
// sampling_gumbel_pick over those entries.
__device__ inline int sampling_gumbel_pick_warp(int token, float p, int n, unsigned long long seed, int position) {
    const int lane = threadIdx.x & 31;
    float best_val = lane < n ? sampling_gumbel_score(p, seed, position, token) : -CUDART_INF_F;
    int best_lane  = lane < n ? lane : 32;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffU, best_val, offset);
        const int l   = __shfl_xor_sync(0xffffffffU, best_lane, offset);
        if (v > best_val || (v == best_val && l < best_lane)) {
            best_val  = v;
            best_lane = l;
        }
    }
    return __shfl_sync(0xffffffffU, token, best_lane < 32 ? best_lane : 0);
}

// The produced token's position for a draw at logical_position under `purpose` (sample()'s keys:
// prefill passes the produced position, decode the input token's).
__device__ __forceinline__ int sampling_produced_position(int logical_position, int purpose) {
    return purpose == kSamplePurposePrefill ? logical_position : logical_position + 1;
}

// thread-0 helper: inverse-CDF pick over a normalized `prob[0..n-1]` support,
// optionally excluding `exclude` (a rejected draft token) and renormalizing over
// the remainder. `u` is a uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) {
        // Degenerate: support is only the excluded token. Return it (caller only
        // reaches this when accept probability was ~1, i.e. it will not happen).
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

} // namespace infernix::ops
