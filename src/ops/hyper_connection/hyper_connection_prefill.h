#pragma once

// The prefill route of hyper_connection_mix (Qwen4-35B-A3B's geometry: 4 streams of 2,048, rank 256), past
// kHcPrefillMinColumns columns. Three launches:
// - the norm: one CTA a column applies a pending inject (R += a y, hyper_connection_inject's expression), forms each
//   stream's inverse RMS, the normalized values f = R r (1 + w) in FP32, the injection rows' dots z_j = W_j . f in FP32
//   (the injects 2 sigmoid(z_j / 4)), and the down GEMM's operand from f: BF16 Rn, or (Dense8's Q8 matrices) the
//   q8-dual-int8 codec's two int8 limbs or one int8 code per 32 values (ops/linear/q8/q8_dual_int8_encode.cuh's
//   formula, on f itself);
// - z = W_down Rn over the rank rows only, on BF16 tensor cores (W_down decoded once a call to BF16: a Q8 matrix as
//   bf16(code * scale), bf16_p12 unpacked, BF16 read in place) or int8 tensor cores (the Q8 codes and FP16 group
//   scales as stored), m = bf16(SiLU(z / 4)) from the FP32 sum;
// - u = W_up m on BF16 tensor cores (W_up decoded likewise) with the collapse in the epilogue on persistent CTAs (a tile
//   row block holds the 4 streams of 16 features, so a thread holds each (feature, token)'s 4 streams): x = bf16(mean_s
//   sigmoid(u_s) f_s) from FP32 u and f recomputed from R, the inverse RMS and w (the norm's expression, so its value).
// Every output accumulates over K in one fixed order whatever the call's width or tiles, so a column's bits do not
// depend on the call's other columns or its width. Private to the Op.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr std::int32_t kHcPrefillMinColumns = 96;

// The down GEMM's operand: BF16 Rn, or (--a8-activations, Q8 matrices) the q8-dual-int8 codec's one int8 code a value.
enum class HcActivations : std::uint8_t { Bf16, Int8 };

// Whether the prefill route serves this call: 4 streams of 2,048 features, rank 256, W_down [rank (+ 4), 8,192] (or
// [rank, 8,192] beside injection rows of their own, `inject_rows` [4, 8,192]: hyper_connection_mix_split) and W_up
// [8,192, rank], each Q8_G32_FP16 RowSplit, BF16 Contiguous or bf16_p12, more than kHcPrefillMinColumns columns and
// A16 policies that are not column-invariant.
[[nodiscard]] bool hc_prefill_supported(const Weight& down, const Weight* inject_rows, const Weight& up,
                                        std::int32_t hidden, std::int32_t streams, std::int32_t rank,
                                        std::int32_t columns, LinearPolicy policy) noexcept;

// The operand the route takes for these weights under `routes`: Int8 (LinearRoutes::Q8Int8 with Q8 W_down and W_up: m
// one int8 code per 32 values too, and u on int8 tensor cores), else Bf16.
[[nodiscard]] HcActivations hc_prefill_activations(const Weight& down, const Weight& up, LinearRoutes routes) noexcept;

// The workspace the prefill route takes for `columns` columns.
[[nodiscard]] std::size_t hc_prefill_workspace_bytes(const Weight& down, const Weight* inject_rows, const Weight& up,
                                                     std::int32_t columns, LinearRoutes routes) noexcept;

// x (BF16 [H, T]) and inject (FP32 [S, T], or null when there are no injection rows) from the residual (BF16 [S*H, T];
// with `y`, R += pending[s] y first, in place: y BF16 [H, T], pending FP32 [S, T], which may be `inject` itself; with
// `moe` (instead of `y`) y is the MoE combine's value formed in the norm kernel from its operands).
void hc_prefill(Tensor& residual, const Tensor& norm_weight, float eps, const Tensor* y, const Tensor* pending,
                const MoeCombinePending* moe, const Weight& down, const Weight* inject_rows, const Weight& up, Tensor& x,
                Tensor* inject, LinearRoutes routes, WorkspaceArena& workspace, cudaStream_t stream);

// The composed route (hyper_connection.cu): the norm, the down linear (and the injection rows' own, `inject_rows`),
// the gates, then W_up and the collapse, each step its own Op. hyper_connection_mix and hyper_connection_mix_split run
// it where neither the fused nor the prefill route serves the call.
void hc_mix_composed(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight* inject_rows,
                     const Weight& up, LinearPolicy policy, LinearPolicy inject_policy, std::int32_t streams,
                     std::int32_t rank, float eps, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                     cudaStream_t stream);

} // namespace infernix::ops::detail
