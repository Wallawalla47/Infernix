#pragma once

// infernix::ops - fused gate/up projection followed by SwiGLU.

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
 * Returns the transient capacity required by LinearSwiGLU for every T in the inclusive
 * [min_tokens,max_tokens] interval. The QType and dimensions are the fixed implementation profile.
 * Invalid profiles or intervals throw; a legal static-zero route returns zero.
 */
[[nodiscard]] std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype,
                                                                 std::int32_t gate_up_rows,
                                                                 std::int32_t input_rows,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens);

/**
 * Policy-bearing capacity query. Q4/Q8 use A16 under every policy. NVFP4 uses A16 under
 * A16Only/AllowA8 and accepts every positive T under every policy. Row-scaled FP8 accepts all
 * policies, with A8 permitted by AllowA8/AllowA4.
 * A permissive policy covers whichever qualified route the private resolver selects across the
 * requested interval. `routes` must be the flags the calls pass (linear_swiglu's Routes).
 */
[[nodiscard]] std::size_t
linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                       std::int32_t input_rows, LinearPolicy policy,
                                       std::int32_t min_tokens, std::int32_t max_tokens,
                                       LinearRoutes routes = LinearRoutes::Exact);

/**
 * Whether the registered profile has a dedicated column-invariant route (Q4, NVFP4, FP8, and the Qwen4 shared experts'
 * Q8 [1280,2560] and [1024,2048]: their register-streamed route at every width, a column's bits as at 1-16 columns).
 * Without one, LinearPolicy::A16ColumnInvariant runs the exact A16 route once per column.
 */
[[nodiscard]] bool linear_swiglu_column_invariant_route(QType qtype, std::int32_t gate_up_rows,
                                                        std::int32_t input_rows) noexcept;

/**
 * Op: linear_swiglu
 *
 * Math / indexing:
 *   gate_up = Linear(x, gate_up_weight); M=gate_up_rows/2;
 *   ideal[i,t] = SiLU(gate_up[i,t]) * gate_up[M+i,t].
 *
 * Logical shapes / supported domain:
 *   T may be any positive value. The registered profiles are:
 *   - Q4_G64_FP16 weight [34816,5120], x [5120,T], out [17408,T];
 *   - Q8_G32_FP16 weight [12288,2048], x [2048,T], out [6144,T];
 *   - Q8_G32_FP16 weight [1280,2560], x [2560,T], out [640,T] (Qwen3.8-Flash-Next's shared expert;
 *     at T <= 16 a column's result does not depend on T);
 *   - Q8_G32_FP16 weight [34816,5120], x [5120,T], out [17408,T];
 *   - Q8_G32_FP16 weight [15360,2560], x [2560,T], out [7680,T] (Qwen3.8-Flash-Next's DFlash2 MLP);
 *   - Q8_G32_FP16 weight [13824,2304], x [2304,T], out [6912,T] (Inkling 2 Mini's DFlash2 MLP);
 *   - NVFP4 BlockScaleK16M128x4 weight [34816,5120], x [5120,T], out [17408,T];
 *   - FP8_E4M3FN_ROW_BF16 RowScale weight [34816,5120], x [5120,T], out [17408,T];
 *   - FP8_E4M3FN_ROW_F32 RowScale weight [2048,3072], x [3072,T], out [1024,T] (Qwen3.5-122B-A10B's
 *     per-row FP8 shared expert: 16-bit activations under every policy, with a column-invariant route).
 *   Inputs and output are contiguous BF16. Q4/Q8 scales are FP16, NVFP4 scales are E4M3FN, and
 *   row-scaled FP8 has one BF16 (FP32 for FP8_E4M3FN_ROW_F32) multiplier per gate/up parent row. Gate
 *   rows `[0,M)` precede their matching up rows `[M,2M)` (M = 17408, 7680, 6144, 1024 or 640).
 *
 * Numeric:
 *   The oracle exact-decodes the registered weight and evaluates `ideal` naively in FP64 from the
 *   represented inputs. The BF16 output is promoted and compared directly with that result; output
 *   storage rounding belongs to LinearSwiGLU's named activation-compute criterion, not the oracle.
 *   Production routes may fuse or materialize gate/up and may choose their natural accumulator,
 *   staging, and workspace precision; those private choices are not semantic rounding boundaries.
 *   AllowA8/AllowA4 permit FP8 activation quantization; route thresholds are implementation
 * choices.
 *
 * Routes:
 *   `routes` admits fast-path routes (LinearRoutes); without a flag every profile runs its exact
 *   route. Under LinearRoutes::Q4W4A8 the Q4 profile serves prefill widths (a private column
 *   threshold) on the q4-w4a8 route, whatever `policy`: each token's activation is quantized to
 *   int8 against its own absmax (scale max|x|/127), the dot product of every 64-element weight group
 *   is exact in integers, and the group's FP16 scale and the token scale are applied in FP32. It meets
 *   the int8 per-token activation criterion; narrower calls keep the exact route's bits. A token with
 *   a non-finite element yields non-finite outputs. Other profiles ignore that flag.
 *
 * Effects:
 *   Writes the full output; x/weight and output must not alias.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_swiglu_workspace_capacity_bytes(),
 *   scoped to the call. Q8, NVFP4 A16, and row-scaled FP8 A16 require zero bytes; A4/A8 routes and
 *   the q4-w4a8 route use caller-owned activation storage and may use private projection storage.
 *   There is no persistent state side effect.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream,
                   LinearRoutes routes = LinearRoutes::Exact, const LoraAddend* lora = nullptr);

/**
 * Whether linear_swiglu takes a LoRA term (include/infernix/ops/lora.h) for this parent and policy at every T: each
 * gate and up value p becomes fl32(p + fl32(c * s)) before the SwiGLU (the canonical addend), every route of the
 * format and policy. NVFP4 [34816,5120], row-scaled FP8 [34816,5120] and groupwise Q4 [34816,5120] parents, and the
 * Qwen4 shared experts' Q8 [1280,2560] and [1024,2048] under LinearPolicy::A16ColumnInvariant (their column-invariant
 * route).
 */
[[nodiscard]] bool linear_swiglu_lora_supported(QType qtype, std::int32_t gate_up_rows, std::int32_t input_rows,
                                                LinearPolicy policy);

/**
 * A16-only convenience form. Q4/Q8, NVFP4 and row-scaled FP8 retain their complete positive-T
 * domain.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream);

/**
 * Op: linear_swiglu_terms
 *
 *   out[i,t] = bf16(silu(p[i,t]) p[M+i,t]),  p = GU x'
 *
 * linear_swiglu() with 4-bit activations: x' is the column's two NVFP4 terms of LinearPolicy::AllowA4Residual under a scale of its
 * own (ops/linear/nvfp4/nvfp4_column_terms.h), p in FP32. GU is an NVFP4 BlockScaleK16M128x4 parent whose release has no activation
 * quantizer, gate rows [0, M) over up rows [M, 2M): the DFlash2 drafters' [39936,6656], [34816,5120] and [13824,2304],
 * at every T, a column's bits the same at each. Less precise than 16-bit activations, which a drafter's drafts may show and an
 * answer never does; faster where a call's products and not its weights' bytes take the time, from about 17 columns on.
 */
[[nodiscard]] bool linear_swiglu_terms_supported(std::int32_t gate_up_rows, std::int32_t input_rows) noexcept;
[[nodiscard]] std::size_t linear_swiglu_terms_workspace_bytes(std::int32_t input_rows, std::int32_t max_tokens);
void linear_swiglu_terms(const Tensor& x, const Weight& gate_up, Tensor& out, WorkspaceArena& ws, cudaStream_t stream);

/**
 * Op: rounded_mlp_fused_nvfp4
 *
 *   p = bf16(GU x);  a[i,t] = bf16(bf16(silu(p[i,t])) p[M+i,t]);  out = bf16(D a)
 *
 * with GU the calibrated NVFP4 BlockScaleK16M128x4 gate/up [39936,6656] (M = 19968), D the down projection [6656,19968], x
 * and a encoded as the A4 activations each matrix's input_scale defines (Muse Glimmer 1.5's MLP). Every rounding above is
 * semantic: out has the bits of linear(AllowA4), the model's SwiGLU and linear(AllowA4) as separate launches, at every T,
 * so a call may switch between the two.
 */
[[nodiscard]] bool rounded_mlp_fused_nvfp4_eligible(const Weight& gate_up, const Weight& down, std::int32_t tokens);
// For every T up to max_tokens.
[[nodiscard]] std::size_t rounded_mlp_fused_nvfp4_workspace_bytes(std::int32_t max_tokens);
void rounded_mlp_fused_nvfp4(const Tensor& x, const Weight& gate_up, const Weight& down, Tensor& out, WorkspaceArena& ws,
                             cudaStream_t stream);

// The column extents of dense_mlp_fused_rmsnorm_nvfp4: AllowA4Residual rounds of [kDenseMlpFusedMinTokens,
// kDenseMlpFusedMaxTokens] columns, AllowA4 prompt calls of kDenseMlpFusedPromptMinTokens or more (the gate/up
// projection's TMA tile; narrower prompt calls keep the separate Ops).
inline constexpr std::int32_t kDenseMlpFusedMinTokens       = 5;
inline constexpr std::int32_t kDenseMlpFusedMaxTokens       = 96;
inline constexpr std::int32_t kDenseMlpFusedPromptMinTokens = 129;

/**
 * Whether dense_mlp_fused_rmsnorm_nvfp4 serves these projections, policies and T (a host-side route
 * predicate; it does not validate the payloads): NVFP4 BlockScaleK16M128x4 gate/up [34816,5120] and
 * down [5120,17408], both under LinearPolicy::AllowA4Residual with T in [kDenseMlpFusedMinTokens,
 * kDenseMlpFusedMaxTokens], or both under LinearPolicy::AllowA4 with T >= kDenseMlpFusedPromptMinTokens.
 */
[[nodiscard]] bool dense_mlp_fused_rmsnorm_nvfp4_eligible(const Weight& gate_up_weight, LinearPolicy gate_up_policy,
                                                          const Weight& down_weight, LinearPolicy down_policy,
                                                          std::int32_t tokens);

// Caller-owned transient capacity of dense_mlp_fused_rmsnorm_nvfp4 for every T up to max_tokens (either policy), with
// LoRA sites of these A rows (0: none).
[[nodiscard]] std::size_t dense_mlp_fused_rmsnorm_nvfp4_workspace_bytes(std::int32_t max_tokens,
                                                                        std::int32_t lora_gate_up_rows = 0,
                                                                        std::int32_t lora_down_rows    = 0);

/**
 * Op: dense MLP with its input norm, fused (NVFP4 A4 or A4 residual activations)
 *
 * Math / indexing:
 *   For every column t of residual (contiguous BF16 [5120,T]), with the Offset RMSNorm
 *   h = rmsnorm(residual, norm_weight, eps, unit_offset = true) (norm_weight contiguous BF16 [5120]):
 *     residual[:,t] += linear(down_weight, linear_swiglu(gate_up_weight, h)[:,t]).
 *
 * Numeric:
 *   Bit for bit the composition rmsnorm() into BF16 storage, linear_swiglu() under `policy` into BF16 storage and
 *   linear_add() under `policy`, each of which meets its own Op's criterion against its FP64 oracle; the BF16 h and
 *   SwiGLU product are not materialized: the norm writes the gate/up projection's activation planes (two under
 *   AllowA4Residual, one under AllowA4) and the SwiGLU epilogue the down projection's, the bytes those Ops'
 *   quantizers write.
 *
 * Domain / effects:
 *   dense_mlp_fused_rmsnorm_nvfp4_eligible(gate_up, policy, down, policy, T). Updates residual in place; no other
 *   output. The workspace (dense_mlp_fused_rmsnorm_nvfp4_workspace_bytes) overlaps no input. Three launches,
 *   capturable in a CUDA Graph; no persistent state.
 */
// LoRA (include/infernix/ops/lora.h): with a gate/up site and/or a down site each projection takes its term over
// U = A of its BF16 input, the bits of rmsnorm(), lora_shrink(), linear_swiglu(+term), lora_shrink() and
// linear_add(+term); the norm then also stores h and the SwiGLU epilogue the product (the shrinks' inputs), in the
// workspace (dense_mlp_fused_rmsnorm_nvfp4_workspace_bytes with the sites' rows). Five or six launches.
void dense_mlp_fused_rmsnorm_nvfp4(Tensor& residual, const Tensor& norm_weight, float eps, const Weight& gate_up_weight,
                                   const Weight& down_weight, LinearPolicy policy, WorkspaceArena& ws,
                                   cudaStream_t stream, const LoraSite* gate_up_lora = nullptr,
                                   const LoraSite* down_lora = nullptr);

} // namespace infernix::ops
