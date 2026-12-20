#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

// RGB24 Lanczos-3, matching the pinned Torchvision CPU unsigned-byte path:
// half-pixel centers, antialiasing, dynamically scaled signed coefficients, and one saturated
// quantization between the horizontal and vertical passes. No bicubic fallback or GPU dispatch.
struct Rgb24LanczosLimits {
    std::size_t max_output_bytes = 64ULL << 20;
    std::size_t max_scratch_bytes = 128ULL << 20;
};

[[nodiscard]] std::vector<std::uint8_t> resize_lanczos_rgb24(std::span<const std::uint8_t> rgb,
    std::uint32_t source_height, std::uint32_t source_width,
    std::uint32_t target_height, std::uint32_t target_width,
    Rgb24LanczosLimits limits = {}, const std::function<void()>& checkpoint = {});

} // namespace infernix::models::muse_glimmer::vision
