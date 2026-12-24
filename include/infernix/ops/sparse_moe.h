#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/moe_lora.h"

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

struct SparseMoeWeights {
    Weight router_shared_gate;
    Weight routed_gate_up;
    Weight routed_down;
    Weight shared_gate_up;
    Weight shared_down;
    // A16 at every policy. A16ColumnInvariant: a token's output does not depend on the call's
    // width or other tokens (T=1 the decode route, wider calls the small-T route in slices of at
    // most 46 tokens whose router reduces each token as decode does; never the prefill route).
    LinearPolicy policy = LinearPolicy::A16Only;
    // --lora: the router's rows and the shared score's take their terms on the FP32 scores, before the selection; an expert's gate and up rows theirs before
    // SiLU(gate) up, its down rows theirs before the routing weight, all on the FP32 sums (the grouped route rounds an expert's output to BF16 first, as it
    // does without one). A term is the adapter's product with U = A x rounded to BF16. Nothing without an adapter, whose kernels stay as they are.
    MoeLoraTerms lora{};
};

enum class SparseMoeEpilogue : std::uint8_t {
    AddResidual,
};

/**
 * Optional per-call execution hints. Every field is a pure cache hint with no numeric effect:
 * the same call with a default-constructed SparseMoeHints produces bit-identical output.
 *
 * next_weight_prefetch names a weight span the next decode-step consumer will stream; the decode
 * D4 epilogue issues fire-and-forget L2 prefetches over its first bytes. The span is caller-owned
 * and read once, inside the call: the Op keeps no state between calls, and no hidden channel
 * carries it.
 */
struct SparseMoeHints {
    const void* next_weight_prefetch       = nullptr;
    std::size_t next_weight_prefetch_bytes = 0;
};

/**
 * Returns the transient capacity required by SparseMoe for every T in the inclusive
 * [min_tokens,max_tokens] interval. The routed QTypes are the fixed implementation profile.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/// Whether `weights` have the closed Op's 35B-A3B geometry (H 2048; 256 experts of I 512; shared
/// expert 512). Other geometries (the Qwen3.5-122B-A10B drafter's) compose the model's MoE from
/// projection_fp32, moe_route, resident_moe_experts and moe_combine.
[[nodiscard]] bool sparse_moe_geometry(const SparseMoeWeights& weights) noexcept;

/// The same query for the weights' policy (SparseMoeWeights::policy).
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/// The same query for these weights, with their adapter's planes.
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(const SparseMoeWeights& weights, std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Closed sparse-MoE Op for the exact future 35B-A3B geometry.
 *
 * For contiguous BF16 x [2048,T] and destination [2048,T] with T>0, 256 routed experts, top-8
 * selection, and one always-on shared expert, this Op owns router projection and selection,
 * selected routed and shared SwiGLU projections, down projections, their merge, and the
 * AddResidual epilogue independently for every token column. At an exact top-8 boundary tie the
 * lower expert id wins. destination is the only observable mutation: its incoming value is the
 * residual and its outgoing value is the BF16 sparse-MoE result plus that residual.
 *
 * The complete mathematical oracle starts from represented BF16 inputs, exact stored-weight
 * decode, and evaluates the logical formula naively in FP32/FP64. Scores, route weights, expert
 * activations, workspace representation, reduction association, and scale placement are private
 * execution choices rather than semantic rounding boundaries.
 *
 * The five weights have the exact registered shapes: BF16 router/shared gate [257,2048], routed
 * gate/up [256*1024,2048], routed down [256*2048,512], shared gate/up [1024,2048], and shared down
 * [2048,512]. Admitted codec profiles are Q4+Q5, Q4+Q6, and Q8+Q8 for the two routed banks; both
 * shared banks are Q8. Expert e directly selects its stored row spans; no selected-weight gather
 * or repack occurs.
 *
 * Every positive T is supported.
 *
 * x, destination, all weight planes, and live workspace must be pairwise non-overlapping.
 * Execution is enqueued on execution.stream without host synchronization. The positive physical
 * SM count in execution selects the persistent prefill grid. Workspace is caller-owned,
 * graph-stable transient storage and carries no state beyond the call; its capacity does not
 * depend on the grid.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, DeviceExecutionView execution);

/**
 * The same Op with caller-supplied execution hints. Semantics, workspace requirement and output
 * are exactly those of the overload above; hints only steer cache warming.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                DeviceExecutionView execution);

} // namespace infernix::ops
