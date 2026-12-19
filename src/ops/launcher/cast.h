#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void cast_fp32_to_bf16_launch(const Tensor& source, Tensor& destination, cudaStream_t stream);
void cast_bf16_to_fp32_launch(const Tensor& source, Tensor& destination, cudaStream_t stream);
void round_bf16_in_place_launch(Tensor& values, cudaStream_t stream);

} // namespace infernix::ops::detail
