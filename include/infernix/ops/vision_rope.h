#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <array>

namespace infernix::ops {

// Interleaved complex pairs for 16 heads of width 128. The first 32 pairs
// rotate by the patch row at even frequency indices, the last 32 by the
// column at odd indices. Pair j uses theta^(-(2*(j%32) + j/32)/64), theta=10000.
// Prepare once on the host. The model uploads this FP32 [2,64,110] table
// (cos, sin) as immutable data, shared by all layers and images.
inline constexpr int kVisionRopeExtent = 110;
using VisionRopeTable                  = std::array<float, 2 * 64 * kVisionRopeExtent>;
[[nodiscard]] VisionRopeTable prepare_vision_rope();

// Rotate q and k in place. Both BF16 [128,16,T] with consecutive features
// and heads, 16-byte aligned bases and token strides (including packed QKV).
// positions is contiguous I32 [2,T], (row,column) in [0,110) local to each
// image, 8-byte aligned. table is contiguous FP32 as above, 16-byte aligned.
// The caller provides valid coordinates and disjoint operands. Read-only
// positions and table, no workspace. FP32 rotation, BF16 output.
void vision_rope(Tensor& q, Tensor& k, const Tensor& positions, const Tensor& table,
                 cudaStream_t stream);

} // namespace infernix::ops
