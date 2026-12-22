#pragma once

#include "infernix/ops/kv_cache_append.h"
#include "ops/kv_cache/kv_window.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops::detail {

void kv_cache_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                            PagedKVLayerView cache, cudaStream_t stream);

void kv_cache_append_nvfp4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream);

// The NVFP4 and K8V4 appends also write the exact window rows of the call's sinks and last kKVWindowRingTokens columns,
// when the cache has a window. With `stage` (one sequence) every column's row goes to its stage row instead; the wide
// call then fills the rest of the stage with kv_window_stage_launch, attends, and moves its rows into their slots with
// kv_window_commit_launch.
void kv_cache_append_nvfp4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream,
                                        const KVWindowStage* stage = nullptr);

// `own_columns`: also the call's own keys, which an earlier append wrote (a cached call). valid_columns and table_rows
// may be empty.
void kv_window_stage_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                            const PagedKVBatchLayerView& cache, const KVWindowStage& stage, std::int32_t width,
                            bool own_columns, cudaStream_t stream);

void kv_window_commit_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                             const PagedKVBatchLayerView& cache, const KVWindowStage& stage, std::int32_t width,
                             cudaStream_t stream);

void kv_cache_append_k8v4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream);

// Packed BF16 rows (KvCacheStorage::Bf16Packed, ops/kv_cache/bf16p_codec.cuh): each row packed, or raw, by itself.
void kv_cache_append_bf16p_launch(const Tensor& k, const Tensor& v, const Tensor& positions, PagedKVLayerView cache,
                                  cudaStream_t stream);

void kv_cache_append_bf16p_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream,
                                        std::int32_t* column_failures = nullptr);

void kv_cache_append_k8v4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                       const Tensor& valid_columns, const Tensor& table_rows,
                                       PagedKVBatchLayerView cache, cudaStream_t stream,
                                       const KVWindowStage* stage = nullptr);

// Per-call window staging of a vector-quantized append: every column's INT8-G64 window row
// ([256, width, Hkv, batch] codes and [4, width, Hkv, batch] scales per role) and its K/V tags
// [2, width, Hkv, batch].
struct KVCacheVqStaging {
    std::int8_t* k_codes = nullptr;
    std::int8_t* v_codes = nullptr;
    __half* k_scales     = nullptr;
    __half* v_scales     = nullptr;
    std::int32_t* tags   = nullptr;
};

// The vector-quantized format (Q4KeyVq2Value). The single-sequence form and a batched call
// without staging write the window slots of the call's sinks and final kKVWindowRingTokens
// columns; with staging, every column's window row goes to staging instead and
// kv_cache_vq_window_commit_launch moves the slot-bound ones of a one-sequence call into the
// window afterwards.
void kv_cache_append_vq_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                               PagedKVLayerView cache, cudaStream_t stream);

// Tests: every following vector-quantized append takes the split encoder at `split` (1, 2, 4 or 8) pattern
// ranges, or 0 for the route by rows (the default).
void vq_append_force_split(int split);

void kv_cache_append_vq_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& valid_columns, const Tensor& table_rows,
                                     PagedKVBatchLayerView cache, const KVCacheVqStaging* staging,
                                     cudaStream_t stream);

void kv_cache_vq_window_commit_launch(const KVCacheVqStaging& staging, const Tensor& positions,
                                      const Tensor& valid_columns,
                                      const PagedKVBatchLayerView& cache, std::int32_t width,
                                      cudaStream_t stream);

void kv_cache_append_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& valid_columns, const Tensor& table_rows,
                                  PagedKVBatchLayerView cache, cudaStream_t stream);

struct KVCacheAppendPrefixPlan {
    std::int32_t tokens;
    std::int32_t min_count;
    std::int32_t max_count;
};

[[nodiscard]] KVCacheAppendPrefixPlan
kv_cache_append_prefix_resolve_plan(std::int32_t tokens,
                                    KVCacheAppendPrefixExecutionEnvelope envelope);

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, const KVCacheAppendPrefixPlan& plan,
                                   cudaStream_t stream);
void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& lanes,
                                   CyclicKVCacheLayerView cache,
                                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream);

} // namespace infernix::ops::detail
