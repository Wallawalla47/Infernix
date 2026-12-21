#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Op: cast_fp32_to_bf16
 *
 * Math / indexing:
 *   destination[i] = round_to_bf16_rne(source[i]) for every logical element i.
 *
 * Logical shapes:
 *   Source and destination have identical shapes and contiguous element order.
 *
 * Supported domain:
 *   Source is FP32 and destination is BF16. Contiguous aligned element counts divisible by four
 *   or two use vector routes; all other contiguous shapes use the scalar route.
 *
 * Numeric:
 *   Each FP32 value is converted independently with round-to-nearest-even.
 *
 * Effects:
 *   Writes the full destination. Source and destination must not alias.
 *
 * Workspace:
 *   None. The Op has no state side effect beyond writing destination.
 */
void cast_fp32_to_bf16(const Tensor& source, Tensor& destination, cudaStream_t stream);

// Exact BF16 to FP32 widening. Each source bit pattern becomes
// the high 16 bits of the corresponding destination with zero low
// bits, including signed zeros and NaN payloads. Contiguous disjoint
// tensors of equal shape. Writes every destination, no workspace.
void cast_bf16_to_fp32(const Tensor& source, Tensor& destination, cudaStream_t stream);

// In-place contiguous FP32. Each element is rounded to BF16 with
// ties to even, then represented exactly in FP32. Infinities keep
// their sign and NaNs remain NaNs. No workspace or other effects.
void round_bf16_in_place(Tensor& values, cudaStream_t stream);

} // namespace infernix::ops
