#pragma once

// Implements: include/infernix/ops/sampling.h
// Match: contiguous FP32 or BF16 logits, physical stride >= token domain, and at most
// sixteen columns on the multi-block route.
// Algorithm assumptions: 256-thread/2-item partial tiles feed bounded top-20
// group merges through caller-owned workspace; unsupported finite geometries
// use the semantically identical single-block fallback.

#include "ops/kernel/sampling_device.cuh"

namespace infernix::ops {

// Full: the launch declares full_vocabulary rows (sample()'s full_vocabulary_rows); otherwise such a row samples its
// 20-candidate domain.
template <class Logit, bool Full>
__launch_bounds__(kSamplerBlock) __global__
    void sample_row_kernel(const Logit* logits, std::int32_t* out,
                           const SamplingConfig* configs, const std::int32_t* logical_positions,
                           std::int32_t purpose, std::int32_t token_domain,
                           std::int32_t physical_rows) {
    const int row            = static_cast<int>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[row];

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];

    // With penalties disabled this remains the exact raw-logit argmax route. A full_vocabulary row is the argmax of
    // its Gumbel-perturbed keys (sampling_full_score).
    const bool full = Full && sampling_full(cfg);
    if (!(cfg.temperature > 0.0f) || full) {
        float bv             = -CUDART_INF_F;
        int bi               = INT_MAX;
        const bool penalties = sampling_adjusts(cfg);
        if (full) {
            const int produced = sampling_produced_position(logical_positions[row], purpose);
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_full_score(
                    sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg), cfg, produced, v);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else if (!penalties && cfg.mask.words == nullptr) {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_logit(logits[base + v]);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        }
        red_val[tid] = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s &&
                sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if constexpr (Full) {
            // RX-09: a winning key past the bound is drawn again over centred keys (every thread: red_val[0] is set).
            if (full && sampling_full_exceptional(red_val[0])) {
                const int picked = sampling_full_exact_pick(
                    logits, base, token_domain, cfg, sampling_produced_position(logical_positions[row], purpose));
                if (tid == 0) {
                    const int token = picked >= 0 ? picked : sampling_report_nonfinite(cfg);
                    out[row]        = token;
                    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[token], 1); }
                }
                return;
            }
        }
        if (tid == 0) {
            const int picked = isfinite(red_val[0]) ? red_idx[0] : sampling_report_nonfinite(cfg);
            out[row]         = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        return;
    }

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape (see sample_batch_launch).
    if (sampler_multiblock_ok(token_domain, static_cast<int>(gridDim.x), partial_blocks, group_count)) {
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ float merge_val[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int merge_idx[kSamplerBlock * kSamplerFastCandidates];

    if (token_domain <= kSamplerTileItems) {
        sampling_build_truncated_small(logits, base, token_domain, cfg, red_val, red_idx, cand_val,
                                       cand_idx, prob, &n_support);
    } else {
        sampling_build_truncated_block_fast(logits, base, token_domain, cfg, merge_val, merge_idx,
                                            cand_val, cand_idx, prob, &n_support);
    }

    if (tid != 0) { return; }
    const int support = n_support;
    int picked        = cand_idx[support - 1];
    if (cfg.gumbel_max) {
        picked = sampling_gumbel_pick([&](int j) { return cand_idx[j]; }, [&](int j) { return prob[j]; }, support,
                                      cfg.seed, sampling_produced_position(logical_positions[row], purpose));
    } else {
        const float u = sampling_uniform(cfg.seed, logical_positions[row], purpose, 0u);
        float acc     = 0.0f;
        for (int j = 0; j < support; ++j) {
            acc += prob[j]; // prob is normalized: goal == u
            if (u < acc) {
                picked = cand_idx[j];
                break;
            }
        }
    }
    out[row] = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

// The multi-block partial pass. Full = false is the pass without the full_vocabulary route, which every launch takes
// unless its caller declares full_vocabulary rows (sample()'s full_vocabulary_rows): any code for that route in this
// kernel cost the top-20 rows (2026-11-24, real vocabulary: +1.6 us at four columns inline, +0.9 us hoisted).
// Full = true takes such rows first, in their own early-exit block: greedy's single key over their Gumbel-perturbed
// keys, under a 28-register cap (main's count for the rest).
template <class Logit, bool Full>
__device__ __forceinline__ void sampling_partial_topk_body(const Logit* logits, const SamplingConfig* cfg_ptr,
                                                           const std::int32_t* logical_positions, std::int32_t purpose,
                                                           std::int32_t token_domain, std::int32_t physical_rows,
                                                           SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int partial        = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    if (partial == 0 && threadIdx.x == 0) { workspace.group_done[col] = 0; }

    __shared__ typename SamplingPartialSort::TempStorage sort_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
    unsigned long long keys[kSamplerItemsPerThread];

    const bool greedy       = !(cfg.temperature > 0.0f);
    const bool penalties    = sampling_adjusts(cfg);
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_start    = partial * kSamplerPartialTileItems;
    if constexpr (Full) {
        if (sampling_full(cfg)) {
            const int produced      = sampling_produced_position(logical_positions[col], purpose);
            unsigned long long best = 0ull;
            for (int item = 0; item < kSamplerItemsPerThread; ++item) {
                const int v = tile_start + item * blockDim.x + threadIdx.x;
                if (v < token_domain) {
                    const float raw = sampling_logit(logits[base + v]);
                    const float x   = (penalties || cfg.mask.words) ? sampling_adjusted_logit(raw, v, cfg) : raw;
                    const unsigned long long key = sampling_sort_key(sampling_full_score(x, cfg, produced, v), v);
                    if (key > best) { best = key; }
                }
            }
            best = sampling_block_max_key(best, greedy_warp_keys);
            if (threadIdx.x == 0) { workspace.partial_keys[sampling_partial_offset(workspace, col, partial, 0)] = best; }
            return;
        }
    } else {
        (void)logical_positions;
        (void)purpose;
    }
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const float raw = sampling_logit(logits[base + v]);
            const float x =
                (penalties || cfg.mask.words) ? sampling_adjusted_logit(raw, v, cfg) : raw;
            keys[item]      = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    if (greedy) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = best;
        }
        return;
    }
    SamplingPartialSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < cap) {
            const int off               = sampling_partial_offset(workspace, col, partial, rank);
            workspace.partial_keys[off] = keys[item];
        }
    }
}

template <class Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const Logit* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      SamplingWorkspace workspace) {
    sampling_partial_topk_body<Logit, false>(logits, cfg_ptr, nullptr, 0, token_domain, physical_rows, workspace);
}

template <class Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_full_kernel(const Logit* logits, const SamplingConfig* cfg_ptr,
                                           const std::int32_t* logical_positions, std::int32_t purpose,
                                           std::int32_t token_domain, std::int32_t physical_rows,
                                           SamplingWorkspace workspace) {
    sampling_partial_topk_body<Logit, true>(logits, cfg_ptr, logical_positions, purpose, token_domain,
                                            physical_rows, workspace);
}

// Full: the launch declares full_vocabulary rows; their last group block reads `logits` (row stride `physical_rows`)
// again when a row's winning key is past the exact bound (RX-09, sampling_full_exceptional). Without Full neither is
// read.
template <class Logit, bool Full>
__device__ __forceinline__ void sampling_group_finalize_body(std::int32_t* out, const SamplingConfig* cfg_ptr,
                                                             const std::int32_t* logical_positions,
                                                             std::int32_t purpose, std::int32_t token_domain,
                                                             std::int32_t partial_blocks, std::int32_t group_count,
                                                             SamplingWorkspace workspace, const Logit* logits,
                                                             std::int32_t physical_rows) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = cfg_ptr[col];
    __shared__ typename SamplingGroupSort::TempStorage sort_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const bool greedy = !(cfg.temperature > 0.0f) || (Full && sampling_full(cfg)); // full rows: perturbed keys
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes group_done[col], so caller-owned
    // workspace does not rely on prior contents or a separate memset launch.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }

    if (greedy) {
        unsigned long long best = 0ull;
        for (int p = tid; p < group_partials; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, group_begin + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int out_off = sampling_partial_offset(workspace, col, partial_blocks + group, 0);
            workspace.partial_keys[out_off] = best;
            __threadfence();
            const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
            is_last        = (done == group_count) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) { return; }

        best = 0ull;
        for (int p = tid; p < group_count; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, partial_blocks + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if constexpr (Full) {
            // RX-09: a winning key past the bound is drawn again over centred keys, by the whole block.
            __shared__ int exceptional;
            if (tid == 0) { exceptional = sampling_full(cfg) && sampling_full_exceptional(sampling_key_float(best)); }
            __syncthreads();
            if (exceptional) {
                const int picked = sampling_full_exact_pick(logits, static_cast<std::int64_t>(col) * physical_rows,
                                                            token_domain, cfg,
                                                            sampling_produced_position(logical_positions[col], purpose));
                if (tid == 0) {
                    const int token = picked >= 0 ? picked : sampling_report_nonfinite(cfg);
                    out[col]        = token;
                    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[token], 1); }
                    workspace.group_done[col] = 0;
                }
                return;
            }
        } else {
            (void)logits;
            (void)physical_rows;
        }
        if (tid == 0) {
            const int picked = isfinite(sampling_key_float(best)) ? sampling_key_index(best)
                                                                  : sampling_report_nonfinite(cfg);
            out[col]         = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            workspace.group_done[col] = 0;
        }
        return;
    }

    const int group_n = group_partials * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < group_n) {
            const int partial = group_begin + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            const int out_off =
                sampling_partial_offset(workspace, col, partial_blocks + group, rank);
            workspace.partial_keys[out_off] = keys[item];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last        = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }

    const int final_n = group_count * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < final_n) {
            const int partial = partial_blocks + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        int picked        = cand_idx[support - 1];
        if (cfg.gumbel_max) {
            picked = sampling_gumbel_pick([&](int j) { return cand_idx[j]; }, [&](int j) { return prob[j]; },
                                          support, cfg.seed,
                                          sampling_produced_position(logical_positions[col], purpose));
        } else {
            const float u = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
            float acc     = 0.0f;
            for (int j = 0; j < support; ++j) {
                acc += prob[j];
                if (u < acc) {
                    picked = cand_idx[j];
                    break;
                }
            }
        }
        out[col] = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        workspace.group_done[col] = 0;
    }
}

template <bool Full>
__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace) {
    static_assert(!Full, "a launch with full_vocabulary rows takes sampling_group_finalize_full_kernel");
    sampling_group_finalize_body<float, false>(out, cfg_ptr, logical_positions, purpose, token_domain, partial_blocks,
                                               group_count, workspace, nullptr, 0);
}

template <class Logit>
__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_full_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace, const Logit* logits, std::int32_t physical_rows) {
    sampling_group_finalize_body<Logit, true>(out, cfg_ptr, logical_positions, purpose, token_domain, partial_blocks,
                                              group_count, workspace, logits, physical_rows);
}

} // namespace infernix::ops
