#pragma once

#include "core/weight.h"
#include "models/muse_glimmer/vision/tower_forward.h"

#include <cstddef>
#include <cstdint>
#include <span>

#include <cuda_runtime_api.h>

namespace infernix::models::muse_glimmer::vision {

// Unregistered diagnostic CUDA projection over the official packed weights. Logical input
// and output are contiguous token-major BF16, and the optional bias is an unstrided BF16 row.
// Dynamic scale work is written once per activation group, not repeated per output row.
[[nodiscard]] std::size_t packed_linear_cuda_workspace(const Weight& matrix,
    std::uint32_t tokens, MxActivation mx);

void packed_linear_cuda(const Weight& matrix, const std::uint16_t* input, const std::uint16_t* bias,
                        std::uint16_t* output, std::uint32_t tokens, MxActivation mx,
                        std::span<std::byte> workspace, cudaStream_t stream);

// Private opt-in: on sm_120a, tries the released dynamic MXFP8 QKV/O/FC2 packed
// shapes, uses the same activation workspace as the scalar path, and leaves inputs and
// outputs untouched on a false (no launch). Explicit A16/W4A16 always return false;
// their caller keeps the existing path. A synchronous validation/launch error propagates.
[[nodiscard]] bool try_packed_vision_mxfp8_sm120a(const Weight& matrix, const std::uint16_t* input,
    const std::uint16_t* bias, std::uint16_t* output, std::uint32_t tokens, MxActivation mx,
    std::span<std::byte> workspace, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::vision
