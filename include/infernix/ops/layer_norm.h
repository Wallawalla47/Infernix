#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Applies affine LayerNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   mean_r    = (1/D) * sum_d x[d,r]
 *   variance  = (1/D) * sum_d (x[d,r] - mean_r)^2
 *   ideal[d,r] = (x[d,r]-mean_r)/sqrt(variance+eps) * weight[d] + bias[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors; weight and bias are contiguous BF16 [D];
 * eps is positive and finite. All inputs and output must be non-overlapping. The oracle evaluates
 * `ideal` naively in FP64 from the represented inputs. The BF16 output is promoted and compared
 * directly with that result; output storage rounding belongs to the Op's numerical criterion, not
 * the oracle. Kernel reduction, staging, and accumulator precision are implementation choices.
 * There is no workspace or persistent state side effect.
 */
void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                cudaStream_t stream);

// Mistral 5 indexer. BF16 [D,T] input (D=3072 query, or D=128
// key with pitch 128 or 132), contiguous BF16 gain and bias [D],
// contiguous BF16 output [D,T]. Buffers are disjoint, inputs and
// intermediate values finite. Each arithmetic step rounds to FP32:
// m = mean(x), d = x-m, v = mean(d*d), r = rsqrt(v+1e-6),
// out = bf16(((d*r)*weight)+bias). Each mean rounds once from the
// exact sum divided by D. The multiply and add are separate.
void lossless_index_layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias,
                               Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
