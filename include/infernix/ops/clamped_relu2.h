#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// In place on contiguous BF16 [4096,T] or [12288,T], 16-byte aligned.
// Mistral 5 shared and dense activations: B(relu(16*tanh(x/16))^2).
// The clamp is NOT rounded to BF16 before squaring (the routed expert
// has a different definition). No caller scratch.
void clamped_relu2(Tensor& x, cudaStream_t stream);

// Same shape, in place. Round x/16, tanh, multiplication by 16 and
// the rectified square individually to binary32, then once to BF16.
void lossless_clamped_relu2(Tensor& x, cudaStream_t stream);

} // namespace infernix::ops
