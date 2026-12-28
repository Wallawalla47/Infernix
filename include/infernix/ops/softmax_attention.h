#pragma once

#include "infernix/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

inline constexpr std::uint32_t kCausalAttentionMaximumVisibleKeys = 1048576;
// Default CausalAttentionExecutionEnvelope::prompt_split_workspace_bytes.
inline constexpr std::size_t kCausalPromptSplitWorkspaceDefaultBytes = std::size_t{256} << 20;

struct CausalAttentionExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    // Run prompt-route launches over an INT8-G64 or NVFP4-G16 cache on the fast prompt kernel
    // (INT8: each warp keeps its query rows, scores and output in registers with FP16 per-tile PV
    // accumulation; NVFP4: the MXFP8 tiled kernel with block-scaled FP4 QK on a two-term NVFP4 Q)
    // instead of the storage's tiled kernel. NVFP4 takes it only over more than 768 visible keys.
    // Other routes and cache formats ignore it, and it never changes the route.
    bool fast_prompt_kernel = false;
    // Run prompt-route PV on 8-bit Tensor Cores, a precision change:
    //   * INT8-G64 with fast_prompt_kernel: each probability times its key's V group scale is
    //     rounded to a u8 code against that row's largest such product in the 64-key tile, and the
    //     stored INT8 V codes are multiplied exactly with INT32 accumulation.
    //   * NVFP4-G16 with fast_prompt_kernel (over more than 768 visible keys) and K8V4's tiled
    //     kernel: probabilities are rounded to E4M3 against the tile's own row maximum, V decodes
    //     to E4M3 under a per-tile power-of-two shift, and PV accumulates in FP32 on block-scaled
    //     E4M3 Tensor Cores.
    // Other routes and cache formats ignore it.
    bool fast_prompt_pv8 = false;
    // INT8-G64 with fast_prompt_kernel: the query as 16-bit integers against each 64 values' largest, in two INT8 limbs, in place of INT8 codes (16-bit class
    // arithmetic; the scores' products stay exact). Goes with FP16 PV, not with fast_prompt_pv8. The grouped routes (up to 256 columns: decoding,
    // verification, short prompt calls) always take the query so.
    bool query16 = false;
    // BF16 KV prompt-route launches (more than 256 columns): every query tile's key blocks split
    // into the equal shares that fill whole waves of the SMs, their FP32 partials merged in split
    // order, a different softmax merge order (the bf16-prompt-split fast path). The splits take the
    // prompt split workspace below. Other routes and cache formats ignore it.
    bool bf16_prompt_split = false;
    // Workspace the FP32 split partials of one prompt-route launch of the fast INT8 or NVFP4
    // prompt kernel, FP8 or K8V4's tiled kernel, or a K4V2 prompt launch may take (the
    // last plans its splits with the fast INT8 prompt kernel). These kernels split a launch's
    // keys across CTAs when its row blocks alone would leave SMs idle; a launch whose split count
    // would need more runs fewer splits. The split count changes only rounding. It sizes the
    // workspace, so workspace planning and execution must use the same value.
    std::size_t prompt_split_workspace_bytes = kCausalPromptSplitWorkspaceDefaultBytes;
    // The decode-split64 fast path (FastPath::DecodeSplit64): INT8-G64 single-column rows with 24
    // query heads split their keys from 64 instead of 128 per split (more splits at short context,
    // a different softmax merge order). It meets the storage's criterion against the oracle, but
    // its arithmetic differs from the default schedule, which stays bit-exact without it. It sizes
    // the workspace, so workspace planning and execution must use the same value. Other routes and
    // cache formats ignore it.
    bool decode_split64 = false;
    // Size every row's key partition as if it were the launch's only row, so a row's splits and
    // softmax merge order depend on its own visible keys alone, not on how many rows share the
    // launch (the exact route's request invariance). It sizes the workspace, so workspace
    // planning and execution must use the same value.
    bool row_invariant_partition = false;
    // A multi-column verification round computes each column as a one-column call, in column
    // order, so a column's result equals that token decoded alone at the same position, whatever
    // the round's width (the exact route's request invariance under speculative decoding, whose
    // round boundaries depend on proposals). Applies to batched calls without tree masks; prefill
    // chunks leave it unset. It sizes the workspace like row_invariant_partition.
    bool column_invariant = false;
};

struct ContextAttentionExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

/**
 * Shared numerical contract.
 *
 * Every entry computes stable scaled dot-product Softmax Attention. Query head h reads KV head
 * floor(h / (Hq/Hkv)). Public BF16 inputs and persistent cache rows are interpreted after their
 * storage boundary. In the BFloat16 cache profile, K is stored as BF16 and V as
 * FP16_RNE(BF16 input); the packed BF16 profile represents the same values (kv_cache_append), and
 * its routes give the BFloat16 profile's outputs bit for bit. For a declared visible key set J, the
 * independent mathematical oracle is
 *
 *   score[j]       = scale * dot(FP64(q[:,h,i]), FP64(k[:,kvh,j]))
 *   probability[j] = exp(score[j] - max(score)) / sum_x exp(score[x] - max(score))
 *   ideal[:,h,i]   = sum_j probability[j] * FP64(v[:,kvh,j]).
 *
 * Dot products, stable Softmax, and the value reduction are evaluated naively in FP64. The BF16
 * Op output is promoted to FP64 for comparison; storage rounding belongs to the Op criterion and
 * is not reproduced by the oracle.
 *
 * Quantized cache rows use the exact persistent representation defined by kv_cache_append.
 * INT8 and FP8 K rows represent R*K; NVFP4 and K8V4 additionally store R*V, where R=H256/16
 * is the fixed orthonormal Hadamard transform. The oracle evaluates R*q from the public BF16 q
 * in FP64, uses exact decoded persistent K/V values, and applies R^T to the complete value
 * reduction when V is rotated. This is the same logical formula in the cache's stored basis.
 * It does not quantize or round q, probabilities, partial sums or decoded vectors to copy a
 * kernel's private arithmetic. Newly appended rows cross their specified persistent codec
 * boundary before attention observes them.
 *
 * Q4KeyVq2Value, Nvfp4Group16 and Fp8KeyNvfp4Value store R*K and R*V and may keep an exact
 * recent-key window. A query at position q reads key j:
 *   - when j < kKVWindowSinkTokens or j >= q - kKVWindowRecentTokens: its exact INT8-G64 row,
 *     which for a key appended by this call is the INT8-G64 codes of its rotated input row, and
 *     for an older key (or a cached-only call's own key) its window slot when the slot tag matches
 *     position j (and, Q4KeyVq2Value, the stored codes of j), and its stored codes otherwise (in
 *     an NVFP4 call of more than 192 columns or a K8V4 one of more than 80, and for a K8V4 K row at
 *     every width, the INT8-G64 row of the decoded codes);
 *   - otherwise: its stored codes times their scale.
 * The rule depends on positions only, so a context reads the same keys however it was split into
 * calls. Without a window every key reads its stored codes. The oracle decodes exactly these
 * persistent values.
 *
 * Kernels may select native BF16/FP16/INT8/FP8 operands, internal reductions, staging precision
 * and decomposition. These are qualified implementation profiles, not extra public tensor
 * boundaries. Every cache route is checked directly against the independent mathematical oracle
 * with its named numerical criterion; route-to-route parity is supplementary evidence only.
 * Those criteria apply to the registered geometries, tested extents, conformance matrix, and
 * target-representative activation range; they are not universal error bounds for arbitrary
 * adversarial BF16 tensors.
 */

/**
 * Dense, non-causal single-segment attention.
 *
 * The registered profiles are D=72 (Qwen3.5 Vision), D=64 (Inkling 2 Vision), D=96 (Muse Glimmer 1.5 Vision) and D=128
 * (Pixtral), Hq=Hkv=16,
 * scale=1/sqrt(D). q/k/v are BF16 [D,16,T] with contiguous feature and head dimensions; their token
 * stride may be padded. D128 requires 16-byte aligned bases and token strides for all four tensors.
 * out is contiguous BF16 [D,16,T]. Every query attends all T keys. q/k/v/out are mutually non-overlapping, inputs
 * are unchanged, out is completely overwritten, and the Op has no persistent state side effect.
 * The single segment needs no transient workspace.
 */
void softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                       AttentionHeadGeometry geometry, float scale, WorkspaceArena& workspace,
                       Tensor& out, cudaStream_t stream);

/**
 * Packed block-diagonal dense attention for the same D72/D64/D96/D128 H16 profiles.
 *
 * cu_seqlens is contiguous device I32 [S+1], starts at 0, ends at T, and is strictly increasing.
 * Each range [cu_seqlens[s],cu_seqlens[s+1]) is an independent non-causal segment; no score crosses
 * a segment boundary. q/k/v/out have the dtype, layout, alias, numerical, mutation, and state
 * contract of softmax_attention. Opaque tile descriptors are allocated from workspace for the
 * duration of the call; a single segment consumes no capacity.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale, const Tensor& cu_seqlens,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Equal-length form of packed_softmax_attention. T is divisible by segment_length and consecutive
 * ranges [s*segment_length,(s+1)*segment_length) are the independent segments. Segment descriptors
 * are derived directly, so this form needs no workspace or descriptor-setup launch.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream);

/**
 * Return caller-owned transient capacity for every legal (T,S) pair in the inclusive envelope.
 * A pair is legal when 1 <= S <= T. An envelope with no legal pair throws; a legal single-segment
 * envelope may return zero.
 */
[[nodiscard]] std::size_t packed_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments);

/**
 * Append K/V for B independent rows and compute causal grouped-query attention.
 *
 * The registered profiles are [D,Hq,Hkv]=[256,24,4] (group 6), [256,16,2] (group 8) and
 * [256,32,2] (group 16, the 122B-A10B), with scale=1/sqrt(256). q/out are contiguous BF16 [D,Hq,W,B], k/v are contiguous BF16
 * [D,Hkv,W,B], positions are contiguous device I32 [W,B], kv_table_rows is contiguous device I32
 * [B], and the cache is BF16, packed BF16, INT8-G64, row-scaled FP8-E4M3FN, NVFP4-G16, or K8V4.
 * valid_columns is
 * either contiguous device I32 [B] or an empty Tensor meaning every row has W live columns. This
 * dense/masked topology is chosen by the caller and never inferred by copying device metadata to
 * the host. B=1 accepts every positive W in the current prompt/decode domain; B=2..8 accepts
 * W=1..64.
 *
 * Let Vb be W for dense input or valid_columns[b] otherwise. For live column j<Vb with absolute
 * position p=positions[j,b], query head h attends cache rows [0,p] through table row
 * kv_table_rows[b]. The current k/v row is appended before it is observed, so the formula is the
 * shared oracle above over J=[0,p]. Each masked row has a live prefix [0,Vb); its live positions
 * are sequential and address populated histories. A nonempty row repeats its last live position
 * through the inert tail; an empty row uses zero positions. These tail positions are required (some
 * routes take a row's last visible key from its last column); the tail's q, k and v are safe dummies.
 * Tail columns do not mutate cache and produce exact BF16 zero.
 *
 * Attention consumes the paged cache directly. Caller-owned transient storage is bounded by the
 * capacity query below; implementations that need no partial state return zero capacity.
 *
 * The caller guarantees that the maximum p+1 over live rows lies within envelope. The envelope is
 * a host launch/workspace resource promise over that batch maximum, not a mask and not persistent
 * state. A masked physical width may exceed max_visible_keys when its live prefix is shorter.
 * With fixed tensor views, geometry and cache storage, calls with W<=16 remain CUDA Graph
 * update-compatible across valid envelopes. Within each capture, a row's KV work partition is
 * determined by its first position, W and the envelope. For W<=256 it does not depend on Vb, so the
 * result of a live column is bit-identical however many trailing columns are masked. Inputs,
 * output, every cache plane/table, and live workspace suballocations are
 * pairwise non-overlapping. The Op overwrites every addressed cache row but owns no cache
 * allocation, frontier, request identity, or commit authority. `execution` supplies the stream and
 * positive physical SM count used for launch and workspace planning; capacity queries must use the
 * same count as execution.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

/**
 * Speculative verification-tree form of the append-and-attend Op above, for every KV storage.
 *
 * tree_masks is either empty (the causal Op above) or contiguous device I32 [W,B], 2<=W<=32,
 * valid_columns non-empty. Row b's first column sits at F = positions[0,b]; its column j attends
 * cache row r in [0,positions[j,b]] only when r<F or bit r-F of tree_masks[j,b] is set: bit a
 * admits the block row appended by column a. A tree names each column's ancestors and itself
 * (infernix/ops/speculative_tree.h); the chain triangle is the causal Op. Grouped and parallel
 * verification routes apply the masks; a width on the prompt (tiled) route rejects them.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, const Tensor& tree_masks,
                              AttentionHeadGeometry geometry, float scale,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

/**
 * Read-only single-sequence causal attention over an already populated cache.
 *
 * q/out are contiguous BF16 [256,24|16|32,T], positions is contiguous sequential device I32 [T],
 * and cache geometry, visible rows, scale, numerical oracle, envelope, alias, and workspace rules
 * are the same as causal_softmax_attention. The Op accepts no new K/V and leaves every cache byte
 * unchanged; out is completely overwritten.
 */
void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution);

/**
 * Return the prompt-route width granule of one registered head geometry on the current device.
 * A single-sequence call whose width is a multiple of the granule launches whole waves of fast
 * prompt-kernel CTAs, so a caller that splits a long prompt into such calls leaves no SM idle behind
 * a partial wave. The granule is a positive multiple of 128 tokens.
 */
[[nodiscard]] std::int32_t
causal_softmax_attention_prompt_wave_tokens(AttentionHeadGeometry geometry);

/**
 * Return transient capacity for every W in the inclusive interval at one exact batch size. The
 * head geometry, cache dtype, execution envelope and device SM count are fixed
 * implementation-profile inputs.
 * Invalid profiles or intervals throw. The returned capacity may be zero.
 */
[[nodiscard]] std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, DeviceExecutionView execution);

/**
 * Non-causal grouped-query attention over persistent context plus one live query block.
 *
 * The registered profile is D=128, Hq=32, Hkv=8 (group 4), scale=1/sqrt(128), T=1..16, and
 * B=1..8. q/out are contiguous BF16 [128,32,T,B], query_k/query_v are contiguous BF16
 * [128,8,T,B], and context_lengths, valid_columns, and table_rows are contiguous device I32 [B].
 * The read-only paged BFloat16 context uses head-major BF16 K and FP16 V planes
 * [128,64,Nphysical,8].
 *
 * For row b, let L=context_lengths[b] and V=valid_columns[b]. Every live query i<V attends the
 * complete logical set consisting of context rows [0,L) followed by every temporary query K/V row
 * [0,V). There is no causal triangle. Columns i>=V are inert and produce exact BF16 zero. The
 * context and temporary query K/V remain separate physical segments; every input and cache byte is
 * unchanged, and out is the only observable mutation and is completely overwritten.
 *
 * The caller guarantees envelope.min_context <= L <= envelope.max_context and materialized block
 * table entries for every logical page intersecting [0,L). The envelope may affect finite launch
 * selection and workspace capacity, never the admitted key set or numerical result. Inputs,
 * context, output, and live workspace allocations are pairwise non-overlapping.
 */
void context_softmax_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                               const Tensor& context_lengths, const Tensor& valid_columns,
                               const Tensor& table_rows, AttentionHeadGeometry geometry,
                               float scale, const PagedKVBatchLayerView& context,
                               ContextAttentionExecutionEnvelope envelope,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Return transient capacity for every T in the inclusive optimized interval at the exact batch
 * size. The execution envelope is fixed; invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t context_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, ContextAttentionExecutionEnvelope envelope,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t batch_size);

} // namespace infernix::ops
