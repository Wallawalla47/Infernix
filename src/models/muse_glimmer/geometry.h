#pragma once

#include <cstdint>

namespace infernix::models::muse_glimmer {

// Text geometry of the pinned 1.5 30B release, not a generic Muse family limit.
inline constexpr std::uint32_t kTargetHiddenSize   = 6656;
inline constexpr std::uint32_t kTargetIntermediate = 19968;
inline constexpr std::uint32_t kTargetVocabSize    = 202048;
inline constexpr std::uint32_t kTargetLayers       = 52;
inline constexpr std::uint32_t kTargetQueryHeads   = 32;
inline constexpr std::uint32_t kTargetKvHeads      = 2;
inline constexpr std::uint32_t kTargetHeadDim      = 128;
inline constexpr std::uint32_t kTargetWindow       = 2048;
inline constexpr std::uint32_t kTargetMaxContext   = 1048576;
inline constexpr std::uint32_t kTargetGlobalLayers = kTargetLayers / 4;
inline constexpr std::uint32_t kTargetLocalLayers  = kTargetLayers - kTargetGlobalLayers;

[[nodiscard]] constexpr bool target_global_layer(std::uint32_t layer) noexcept {
    return layer % 4 == 3;
}

} // namespace infernix::models::muse_glimmer
