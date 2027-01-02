#pragma once

// A q8_g32_fp16 vocabulary head's FP32 logits on BF16 tensor cores (projection_fp32_q8_mma.cu): each 32-element
// group's dot product of the exact codes and x in FP32, then its scale, the groups of a warp's K slice in order and the
// eight slices' sums in slice order. K = 2,048 (Qwen4-35B-A3B's head); any width, in launches of 1 to 16 columns.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kQ8MmaMinRows = 32768;

[[nodiscard]] bool projection_q8_mma_supported(int rows, int k, int padded_k, int columns) noexcept;
[[nodiscard]] bool projection_q8_mma_route_supported(int rows, int k, int padded_k, int columns) noexcept;

// x: BF16 [columns][k] contiguous; codes and scales: the row-split q8_g32_fp16 weight ([rows][padded_k] codes,
// [rows][padded_k / 32] FP16 scales); out: FP32 [columns][rows].
void projection_q8_mma(const __nv_bfloat16* x, int k, int padded_k, int columns, int rows, const std::int8_t* codes,
                       const __half* scales, float* out, cudaStream_t stream);

} // namespace infernix::ops::detail
