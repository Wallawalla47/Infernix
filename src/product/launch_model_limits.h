#pragma once

// The command-line bounds that depend on the artifact's model kind (infernix/model_kinds.h), shared by the product
// entry points. The reader callback inspects an already selected artifact; validation is CPU-testable without opening a
// model or initializing a CUDA context.
#include "infernix/model_kinds.h"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

using ArtifactArchitectureReader = std::string (*)(const std::filesystem::path&);

struct LaunchModelLimits {
    ModelKind kind; // an unknown architecture's: the bounds most models have

    [[nodiscard]] constexpr std::int32_t maximum_top_k() const noexcept { return kind.maximum_top_k; }
    [[nodiscard]] constexpr bool valid_prefill_chunk(std::uint32_t chunk) const noexcept {
        return chunk % kind.prefill_multiple == 0 &&
               (kind.maximum_prefill_chunk == 0 || chunk <= kind.maximum_prefill_chunk); // 0: automatic
    }
    [[nodiscard]] constexpr bool allows_implicit_expert_state() const noexcept { return kind.default_expert_state; }
    [[nodiscard]] constexpr bool server_reports_settled_options() const noexcept { return kind.server_reports_settled_options; }
};

[[nodiscard]] constexpr LaunchModelLimits launch_model_limits(std::string_view architecture) noexcept {
    const ModelKind* const kind = model_kind_of_architecture(architecture);
    return {kind != nullptr ? *kind : ModelKind{}};
}

inline void validate_launch_prefill(const LaunchModelLimits& limits, std::uint32_t chunk) {
    if (limits.valid_prefill_chunk(chunk)) { return; }
    const ModelKind& kind = limits.kind;
    if (kind.maximum_prefill_chunk != 0) {
        throw std::invalid_argument(std::string(kind.refusal_prefix) + "--prefill-chunk must be in [" +
                                    std::to_string(kind.prefill_multiple) + "," + std::to_string(kind.maximum_prefill_chunk) + "]");
    }
    throw std::invalid_argument("--prefill-chunk must be a positive multiple of " + std::to_string(kind.prefill_multiple));
}

inline void validate_launch_top_k(const LaunchModelLimits& limits, std::int32_t top_k) {
    if (top_k < 0 || top_k > limits.maximum_top_k()) {
        throw std::invalid_argument("--top-k must be in [0," + std::to_string(limits.maximum_top_k()) + "]");
    }
}

} // namespace infernix::product
