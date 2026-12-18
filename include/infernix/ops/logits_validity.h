#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Flags logits columns no distribution can be read from (the scorers' refusal rule, RX-1099): sets the device-
 * addressable I32 *invalid to 1 when some column t of `logits` (contiguous FP32 [physical_rows,T]) holds a NaN or
 * +infinity among rows [0, valid_rows), or no finite value there (every entry -infinity, a fully masked row);
 * leaves it unchanged otherwise, so the caller zeroes it once for several calls. 1 <= valid_rows <= physical_rows.
 * No workspace; reads `logits` only.
 */
void flag_invalid_logit_columns(const Tensor& logits, std::int32_t valid_rows, std::int32_t* invalid,
                                cudaStream_t stream);

} // namespace infernix::ops
