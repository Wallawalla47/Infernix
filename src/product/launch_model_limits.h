#pragma once

// Model-owned launch grammar shared by the product entry points. The reader
// callback inspects an already selected artifact; validation is CPU-testable
// without opening a model or initializing a CUDA context.
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

using ArtifactArchitectureReader = std::string (*)(const std::filesystem::path&);
inline constexpr std::string_view kMuseGlimmerArchitecture = "MuseGlimmerForConditionalGeneration";

struct LaunchModelLimits {
    bool native_muse_text = false;

    [[nodiscard]] constexpr std::int32_t maximum_top_k() const noexcept {  return native_muse_text ? 64 : 20; } // runtime/contract/sampling.h's
    [[nodiscard]] constexpr bool valid_prefill_chunk(std::uint32_t chunk) const noexcept {
        return chunk == 0 || (native_muse_text ? chunk <= 2048 : chunk % 128 == 0);
    }
    [[nodiscard]] constexpr bool allows_implicit_expert_state() const noexcept { return !native_muse_text; }
};

[[nodiscard]] constexpr LaunchModelLimits launch_model_limits(std::string_view architecture) noexcept {
    return {architecture == kMuseGlimmerArchitecture};
}

inline void validate_launch_prefill(LaunchModelLimits limits, std::uint32_t chunk) {
    if (!limits.valid_prefill_chunk(chunk)) {
        throw std::invalid_argument(limits.native_muse_text ? "Muse Glimmer --prefill-chunk must be in [1,2048]"
                                                            : "--prefill-chunk must be a positive multiple of 128");
    }
}

inline void validate_launch_top_k(LaunchModelLimits limits, std::int32_t top_k) {
    if (top_k < 0 || top_k > limits.maximum_top_k()) {
        throw std::invalid_argument("--top-k must be in [0," + std::to_string(limits.maximum_top_k()) + "]");
    }
}

} // namespace infernix::product
