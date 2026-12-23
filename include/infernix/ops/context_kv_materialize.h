#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops {

// The drafters' layer counts: five (Qwen3.8-27B's and Qwen3.8-Flash-Next's DFlash2) or six
// (Qwen3.5-122B-A10B's).
inline constexpr std::size_t kContextKVMaterializeMaxLayers = 6;
// The most rows of a call: a round's requests, or several rows of one request's columns.
inline constexpr std::int32_t kContextKVMaterializeMaxRows = 16;
[[nodiscard]] constexpr bool context_kv_materialize_layer_count(std::size_t layers) noexcept {
    return layers == 5 || layers == 6;
}

/** One layer's non-owning projection, norm, and destination-state views. */
struct ContextKVMaterializeLayerView {
    Weight key_weight;
    Weight value_weight;
    Tensor key_norm_weight;
    CyclicKVCacheLayerView cache;
    bool rotate = true; // false: the keys are stored normalized, angle(j) = 0 (a layer without RoPE)
};

/**
 * Host launch-resource promise for device-selected context prefixes. The device counts determine
 * the state transition; this interval only bounds them for capture-safe execution.
 */
struct ContextKVMaterializeExecutionEnvelope {
    std::uint32_t min_count = 0;
    std::uint32_t max_count = 0;
};

/**
 * Materialize one normalized context block into the drafter's five or six layer-local cyclic K/V
 * caches (one per entry of `layers`).
 *
 * context is contiguous BF16 [H,W,B] with H=5120 (Qwen3.8-27B's DFlash2), H=2560
 * (Qwen3.8-Flash-Next's), H=3072 (Qwen3.5-122B-A10B's), H=2304 (Inkling 2 Mini's) or H=2048 (Qwen4-35B-A3B's),
 * positions is contiguous device I32
 * [W,B], and counts and state_slots
 * are contiguous device I32 [B]. The registered domains are context blocks W=1..64,B=1..16 and
 * single-request prefill B=1,W=1..2048. W is the physical context width, independent of the draft
 * width and the device-selected committed prefix. Each layer view contains
 * independent RowSplit Q8_G32_FP16 key/value weights [128 * KV,H], a BF16 key norm weight [128], and
 * (H=6656, Muse Glimmer 1.5's: NVFP4 BlockScale [1024,H] rows of one parent, the value rows following the key rows)
 * a D128 cyclic cache of KV heads (KV = 8, or 2 for Qwen4-35B-A3B's drafter; every layer the same) of capacity 2048 (DFlash2's), 4096, 8192 or 16384 (a DSpine drafter's) with BF16
 * K and FP16 V. All caches share their lane capacity; each layer has its own ring capacity. rope_theta is finite
 * and above 1 (1e7 for Qwen3.8-27B's and
 * Qwen3.5-122B-A10B's drafters, 1e4 for Qwen3.8-Flash-Next's).
 *
 * For every layer l, row b, and i in [0,counts[b]), the complete operation is
 *
 *   k_raw = linear(context[:,i,b], key_weight[l])
 *   v_raw = linear(context[:,i,b], value_weight[l])     // represented BF16
 *   inv   = 1 / sqrt(sum_d k_raw[h,d]^2 / 128 + 1e-6)
 *   n[d]  = k_raw[h,d] * inv * key_norm_weight[l][d]
 *   angle(j) = positions[i,b] * rope_theta^(-2*j/128), 0<=j<64
 *   k[j]     = n[j]    * cos(angle(j)) - n[j+64] * sin(angle(j))
 *   k[j+64]  = n[j+64] * cos(angle(j)) + n[j]    * sin(angle(j))
 *
 * K is stored as BF16 and V as FP16_RNE from represented BF16 v_raw at absolute position
 * positions[i,b] modulo the capacity in lane state_slots[b]. Columns i>=counts[b] have no state
 * effect.
 * Existing cache values outside the addressed rows and all read-only inputs are unchanged. The Op
 * emits no raw K/V and owns no logical frontier, commit, rollback, request identity, or persistent
 * allocation.
 *
 * The caller guarantees min_count <= counts[b] <= max_count <= W, sequential nonnegative live
 * positions, in-range state slots for live rows, and disjoint live destinations. Each selected
 * lane's old live interval ends immediately before positions[0,b], and advancing it by counts[b]
 * makes every overwritten ring slot dead; several rows may hold one lane's columns, each continuing
 * the row before it. Inputs, weights, live workspace, and all cache planes are
 * mutually non-overlapping. Raw K has no semantic storage cast. Reduction association, projection
 * staging precision, and intermediate arithmetic are implementation details. The Op is safe for
 * CUDA Graph capture and replay over the complete envelope.
 */
void context_kv_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    std::span<const ContextKVMaterializeLayerView> layers, float rope_theta,
    ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream,
    float epsilon = 1.0e-6F); // the formula's 1e-6 (Muse Glimmer 1.5's drafter: 1e-5)

/**
 * Return transient capacity for every registered W in the inclusive interval at the exact batch
 * size, layer count, K/V head count (8 or 2) and weight format (Q8 or NVFP4), covering every valid count envelope and its selected route.
 */
[[nodiscard]] std::size_t context_kv_materialize_workspace_capacity_bytes(std::int32_t layers,
                                                                          std::int32_t kv_heads,
                                                                          std::int32_t batch_size,
                                                                          std::int32_t min_width,
                                                                          std::int32_t max_width,
                                                                          QType qtype = QType::Q8_G32_FP16);

} // namespace infernix::ops
