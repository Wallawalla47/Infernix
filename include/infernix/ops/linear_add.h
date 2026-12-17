#pragma once

// infernix::ops - fused residual += W @ x.

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Returns the A16-only transient capacity required by LinearAdd for every T in the inclusive
 * [min_tokens,max_tokens] interval. The QType and dimensions are the fixed implementation profile.
 * Invalid profiles or intervals throw; a legal static-zero route returns zero.
 */
[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens,
                                                              LinearRoutes routes = LinearRoutes::Exact);

/**
 * Whether the registered problem has a dedicated column-invariant route (NVFP4, FP8, Q5, BF16 and
 * Q8 [2048,4096]). Without one, LinearPolicy::A16ColumnInvariant runs the exact A16 route once
 * per column.
 */
[[nodiscard]] bool linear_add_column_invariant_route(QType qtype, std::int32_t output_rows,
                                                     std::int32_t input_rows) noexcept;

/**
 * Op: linear_add
 *
 * Math / indexing:
 *   ideal[:,t] = residual[:,t] + Linear(x,w)[:,t].
 *
 * Logical shapes:
 *   Contiguous BF16 x [K,T] and residual [N,T]. Registered weights are Q4_G64_FP16 RowSplit
 *   [5120,6144], Q5_G64_FP16 RowSplit [5120,17408] or [5120,6144], Q8_G32_FP16 RowSplit
 *   [2048,4096], [2048,6144], [5120,6144] or [5120,17408], NVFP4
 *   BlockScaleK16M128x4 [5120,6144] or [5120,17408], row-scaled
 *   FP8_E4M3FN_ROW_BF16 [5120,6144] or [5120,17408], FP8_E4M3FN_ROW_F32 [3072,8192] (static
 *   input scale: its A8 route encodes x as e4m3_rn_satfinite(fl32(x * fl32(1 / s))); a per-token
 *   parent, Weight::input_scale 0, takes each column's own s = fl32(max |x| / 448)), or BF16 Contiguous [5120,6144]. T may
 *   be any positive value.
 *
 * Numeric:
 *   The oracle reads a registered BF16 weight directly or exact-decodes a registered packed
 *   weight, then evaluates `ideal` naively in FP64 from the represented inputs. The updated BF16
 *   residual is promoted and compared directly with that result; output storage rounding belongs
 *   to LinearAdd's selected A16, A8, or A4 criterion, not the oracle. Production routes may fuse
 *   or materialize the projection and may choose their natural accumulator, activation
 *   quantization, staging, and workspace precision; those private choices are not semantic
 *   rounding boundaries.
 *
 * Compute policy:
 *   All policies permit the A16 implementations of Q4, Q5, Q8 and BF16. NVFP4 uses A16 for
 *   A16Only/AllowA8 and may use A4 under AllowA4. FP8 may use A8 under AllowA8/AllowA4.
 *   A16ColumnInvariant makes a column's result independent of the call's width and other columns
 *   (linear_add_column_invariant_route).
 *   Each registration owns its production plan. A permissive policy
 *   allows the private resolver to select either qualified
 *   arithmetic profile; it does not itself prescribe a kernel.
 *
 * Effects:
 *   Updates the full residual tensor in place; x/weight must not alias residual.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_add_workspace_capacity_bytes(), scoped to
 *   the call. A16 routes require no storage; quantized-activation routes use the reported capacity.
 *   There is no persistent state side effect.
 */
void linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& ws,
                cudaStream_t stream);

/// `routes` admits fast-path routes (LinearRoutes): under LinearRoutes::WideDownTile the NVFP4
/// [5120,17408] A16 calls of 5-16 columns take the 8 K-warp tiles; under LinearRoutes::Q5KSplit the
/// Q5 calls of 2-16 columns (every width under A16ColumnInvariant, still column-invariant) take
/// the 8 K-warp K-split tiles; under LinearRoutes::Q8DualInt8 a Q8 [2048,4096] call without a LoRA term and under a
/// policy that is not column-invariant takes q8-dual-int8's int8 tensor-core GEMM (activations encoded in the
/// workspace, linear_add_workspace_capacity_bytes with the same routes; the residual added to the FP32 sum, rounded
/// once); without a flag every profile runs its exact route.
void linear_add(const Tensor& x, const Weight& w, Tensor& residual, LinearPolicy policy,
                WorkspaceArena& ws, cudaStream_t stream, LinearRoutes routes = LinearRoutes::Exact,
                const LoraAddend* lora = nullptr);

/**
 * Whether linear_add takes a LoRA term (include/infernix/ops/lora.h) for this weight at every policy and T: each
 * projected value p becomes fl32(p + fl32(c * s)) before the residual add (the canonical addend). NVFP4, row-scaled
 * FP8 and groupwise Q5 [5120,6144] and [5120,17408] weights.
 */
[[nodiscard]] bool linear_add_lora_supported(QType qtype, std::int32_t output_rows, std::int32_t input_rows);

// Whether linear_add registers a weight of this format, layout and shape (the logical shapes above): a caller with
// a weight it does not may project and add instead. Reads no data pointer, so a plan-only model's weights answer
// as its bound ones will.
[[nodiscard]] bool linear_add_supported(QType qtype, QuantLayout layout, std::int32_t output_rows,
                                        std::int32_t input_rows) noexcept;

} // namespace infernix::ops
