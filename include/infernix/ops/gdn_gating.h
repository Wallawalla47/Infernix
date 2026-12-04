#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace infernix::ops {

/**
 * Prepares Gated DeltaNet decay and update gates:
 *
 *   g[h,t]    = -exp(A_log[h]) * softplus(a[h,t] + dt_bias[h])
 *   beta[h,t] = sigmoid(b[h,t]).
 *
 * `a` and `b` are BF16 [heads,T] (heads 48, Qwen3.8-Flash-Next, or 32, Qwen4-35B-A3B) whose columns are
 * contiguous at any column stride of at least `heads` elements (so both may be row slices of one
 * [2 * heads,T] control projection), `A_log` and `dt_bias` are contiguous FP32 [heads], and
 * `g` and `beta` are contiguous FP32 [heads,T]. The oracle evaluates the formula naively in FP64;
 * transcendental implementation and intermediate precision are private kernel choices. Inputs and
 * the two outputs must be mutually non-overlapping. There is no workspace or persistent state side
 * effect.
 */
void gdn_gating(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                Tensor& g, Tensor& beta, cudaStream_t stream);

/**
 * gdn_gating with the decay parameter stored as A = -exp(A_log) itself (a GGUF import):
 * g[h,t] = A[h] * softplus(a[h,t] + dt_bias[h]); every other contract as gdn_gating.
 */
void gdn_gating_direct(const Tensor& a, const Tensor& b, const Tensor& A, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream);

} // namespace infernix::ops
