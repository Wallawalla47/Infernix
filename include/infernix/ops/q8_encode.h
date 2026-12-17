#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

// Producers of a Q8 projection's input that write it encoded for the q8-dual-int8 route (LinearRoutes::Q8DualInt8: two
// int8 limbs a value; Q8Int8: one) instead of as BF16, so the projection runs without its encoding launch and the BF16
// intermediate is never written. The planes are bit for bit those linear() encodes from the producer's BF16 result
// under the same routes, so linear_q8_encoded's output is bit for bit linear()'s.

/**
 * Whether linear() of `w` under `policy` and `routes` runs the q8-dual-int8 route (a Q8_G32_FP16 weight the route
 * admits, any width; a row_split_k128_v1 matrix), whose planes a producer below may write: K a multiple of 128 up to 8,192 (at least 512 under
 * LinearRoutes::Q8Int8, 2,048 under Q8DualInt8) and N at least 1,024. False under a column-invariant policy (linear()
 * takes its own route there).
 */
[[nodiscard]] bool linear_q8_encoded_supported(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept;

/** The bytes of the planes of `tokens` columns (`encoded` below is contiguous I32 of at least this many bytes). */
[[nodiscard]] std::size_t linear_q8_encoded_bytes(const Weight& w, std::int32_t tokens, LinearRoutes routes);

/**
 * gated_rmsnorm over rows of 128, x [128, H T] (z the same shape, weight [128]; H = w.k / 128 rows a column), whose
 * output, read as [128 H, T] (rows t H .. t H + H - 1 are column t), is encoded into `encoded` (contiguous I32 of
 * linear_q8_encoded_bytes(w, T, routes) bytes, 256-byte aligned) for the projection `w`.
 */
void gated_rmsnorm_q8_encoded(const Tensor& x, const Tensor& weight, const Tensor& z, RmsGate gate, float eps,
                              const Weight& w, LinearRoutes routes, Tensor& encoded, cudaStream_t stream);

/**
 * sigmoid_mul's x * sigmoid(gate) over x [w.k, T] (gate the same shape, both contiguous BF16, 16-byte aligned), encoded
 * into `encoded` as above for the projection `w`. x is not modified.
 */
void sigmoid_mul_q8_encoded(const Tensor& gate, const Tensor& x, const Weight& w, LinearRoutes routes, Tensor& encoded,
                            cudaStream_t stream);

/**
 * silu_mul's SiLU(gate) * up over gate and up [w.k, T] (BF16, each column contiguous, column strides and bases 16-byte
 * aligned: the halves of one [2 w.k, T] projection, say), encoded into `encoded` as above for the projection `w`; K a
 * multiple of 256.
 */
void silu_mul_q8_encoded(const Tensor& gate, const Tensor& up, const Weight& w, LinearRoutes routes, Tensor& encoded,
                         cudaStream_t stream);

/** out [N, T] = w x for the planes a producer above wrote (T = out.ne[1]). */
void linear_q8_encoded(const Tensor& encoded, const Weight& w, Tensor& out, LinearRoutes routes, cudaStream_t stream);

/**
 * Whether linear_add() of `w` under `policy` and `routes` runs the two-limb q8-dual-int8 route (LinearRoutes::Q8DualInt8, no
 * LoRA term; a Q8_G32_FP16 row_split matrix the route admits), whose planes a producer above may write for
 * linear_add_q8_encoded: linear_q8_encoded_supported, and the [2048, 4096] mixer output projection's shape.
 */
[[nodiscard]] bool linear_add_q8_encoded_supported(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept;

/**
 * residual [N, T] += w x for the planes a producer above wrote (T = residual.ne[1]): linear_add's contract (the FP32 sum with
 * the residual rounded to BF16 once, in place), and its bits under the same routes from the BF16 the planes were encoded from.
 * `residual` is contiguous 16-byte aligned BF16 [N, T] and does not overlap `encoded`.
 */
void linear_add_q8_encoded(const Tensor& encoded, const Weight& w, Tensor& residual, LinearRoutes routes, cudaStream_t stream);

} // namespace infernix::ops
