#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void bias_residual_add_launch(const Tensor& y, const Tensor& bias, Tensor& x, cudaStream_t stream);

} // namespace infernix::ops::detail
