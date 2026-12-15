#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * A projection's biased output added into the residual stream in one pass:
 *
 *   ideal[d,r] = x[d,r] + (y[d,r] + bias[d]),  0 <= d < D.
 *
 * Here r flattens all dimensions above ne[0]. `y` and `x` are non-overlapping, same-shaped
 * contiguous BF16 tensors with ne[0]=D, and `bias` is contiguous BF16 [D] that overlaps neither.
 * The Op updates all of x in place and leaves y and bias unchanged. The oracle evaluates `ideal` in
 * FP64 from the represented inputs. The updated BF16 x is promoted and compared directly with that
 * result; output storage rounding belongs to the Op's numerical criterion, not the oracle. The
 * Op replaces `add_bias(bias, y)` followed by `residual_add(y, x)` on a biased projection nothing
 * else reads: it writes only x and does not store the biased y. Private kernel arithmetic is
 * implementation-defined; the shipped kernels round y + bias to BF16 and then x + that value to
 * BF16, so x's bits equal the two Ops' pair. There is no workspace or other state side effect.
 */
void bias_residual_add(const Tensor& y, const Tensor& bias, Tensor& x, cudaStream_t stream);

} // namespace infernix::ops
