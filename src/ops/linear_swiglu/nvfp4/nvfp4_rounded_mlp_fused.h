#pragma once

// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h) over an input that the kernel before it encoded.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// The widest call that takes one: wider ones read a tiled plane.
inline constexpr std::int32_t kRoundedMlpEncodedTokens = 128;

// x: the [6656, T] input in the 4-bit activations of `gate_up`, row-major, as launch_nvfp4_a4_quantize writes them with the
// reciprocal quotient. The bits of rounded_mlp_fused_nvfp4 on the values; `ws` as it asks for T columns.
void rounded_mlp_fused_nvfp4_encoded(const Nvfp4A4Workspace& x, const Weight& gate_up, const Weight& down, Tensor& out, WorkspaceArena& ws,
                                     cudaStream_t stream);

} // namespace infernix::ops::detail
