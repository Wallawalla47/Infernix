#pragma once

// infernix::ops::detail - private launch prototype for readout_logits.

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void readout_logits_launch(const Tensor& logits, const Tensor& ids, const Tensor& counts, std::int32_t valid_rows,
                           Tensor& workspace, Tensor& records, cudaStream_t stream);

} // namespace infernix::ops::detail
