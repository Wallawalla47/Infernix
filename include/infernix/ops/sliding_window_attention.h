#pragma once

#include "infernix/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

struct SlidingWindowAttentionExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

// Which temporary query rows a live query row sees: every live one of its batch row (a DFlash
// block), or those at or before it (a DSpine block, causal inside the block).
enum class SlidingWindowMask : std::uint8_t {
    Symmetric,
    Causal,
};

/**
 * Sliding-window grouped-query attention of a block of query rows over a cyclic context.
 *
 * The registered profiles are D=128, Hq=32 or 24, Hkv=8 (or 16 / 2, T=1..8), window/cyclic capacity 2048, 4096,
 * 8192 or 16384, scale=1/sqrt(128), T=1..16, and B=1..8. q/out are contiguous BF16 [128,32,T,B],
 * query_k/query_v are contiguous BF16 [128,8,T,B], positions is contiguous device I32 [T,B], and
 * valid_columns and lanes are contiguous device I32 [B]. Row b has V=valid_columns[b] live query
 * columns, positions[i,b]=L+i for i<V, and lanes[b] selects its cyclic-cache lane. Columns i>=V
 * are an inert physical tail and produce exact BF16 zero.
 *
 * The read-only cyclic BFloat16 context stores BF16 K and FP16 V for committed absolute positions
 * [max(0,L-window),L), with absolute position p stored at slot p mod window. Temporary query K/V is
 * a separate BF16 segment at [L,L+V). For live query position p_i, a populated context or
 * temporary key at p_j is visible
 * exactly when abs(p_j-p_i)<window. Thus distance window-1 is included and distance window is
 * excluded. Under SlidingWindowMask::Symmetric every live query also sees every live temporary
 * query row in its batch row; under SlidingWindowMask::Causal live query i sees the temporary rows
 * j<=i only. Query head h reads KV head floor(h/(Hq/Hkv)).
 *
 * The independent oracle evaluates the complete formula naively in FP64 from represented BF16
 * query/context K and BF16 query V / FP16 cached V, using a stable Softmax over exactly that
 * visible set. BF16 out is promoted for comparison; storage rounding belongs to the Op criterion.
 * q/query_k/query_v/positions/valid_columns/lanes, every cyclic-cache byte, out, and live workspace
 * allocations are pairwise non-overlapping. Inputs and context remain unchanged; out is the only
 * observable mutation and is completely overwritten.
 *
 * The caller guarantees envelope.min_context <= L <= envelope.max_context, sequential nonnegative
 * live positions, and that the selected lane contains the declared committed interval. The
 * envelope is a host launch/workspace resource promise; it never changes the admitted key set or
 * numerical result.
 */
void sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& lanes, AttentionHeadGeometry geometry,
                              std::uint32_t window, SlidingWindowMask mask, float scale,
                              const CyclicKVCacheLayerView& context,
                              SlidingWindowAttentionExecutionEnvelope envelope,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Return transient capacity for every T in the inclusive optimized interval at the exact batch
 * size, whichever mask a call names. Geometry, window, and execution envelope are fixed profile
 * inputs; invalid inputs throw.
 */
[[nodiscard]] std::size_t sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window,
    SlidingWindowAttentionExecutionEnvelope envelope, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t batch_size);

} // namespace infernix::ops
