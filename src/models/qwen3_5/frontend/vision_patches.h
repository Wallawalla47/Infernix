#pragma once

// The Vision patch projection's prepared input (candidates RX-87), shared by the frontend that writes it and the
// tower that uploads it (Qwen3.5 and Qwen4).

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::qwen3_5 {

// A patch of the projection's input: 3 channels x 2 temporal planes x 16 x 16 BF16 words.
inline constexpr std::size_t kPreparedVisionPatchFeatures = 3ULL * 2ULL * 16ULL * 16ULL;
// A still's patch as 8-bit samples: 3 channels x 16 x 16 bytes (its two temporal planes are one image).
inline constexpr std::size_t kPreparedStillPatchSamples = 3ULL * 16ULL * 16ULL;

// One item's patches in one of two forms: row-major BF16 words (a video), or a still's 8-bit samples, patch-major
// with each patch's channels in order and their 16 x 16 rows row-major, which the device expands to the same words
// (ops::vision_expand_still_patches: the plane pair and the v / 127.5 - 1 normalization). A still keeps and uploads a
// quarter of the BF16 bytes.
struct VisionPatchData {
    std::span<const std::uint16_t> bf16;
    std::span<const std::uint8_t> still;
    // Of a video whose pairs of frames repeat (a still screen): for each pair the first with the same words, itself where there is
    // none. Empty when every pair is another. The tower encodes each distinct pair once.
    std::span<const std::int32_t> equal_groups;

    // The patches of the one form present; 0 when both or neither are, or when its size is not whole patches.
    [[nodiscard]] std::size_t patch_count() const noexcept {
        if (!bf16.empty() && still.empty() && bf16.size() % kPreparedVisionPatchFeatures == 0) {
            return bf16.size() / kPreparedVisionPatchFeatures;
        }
        if (bf16.empty() && !still.empty() && still.size() % kPreparedStillPatchSamples == 0) {
            return still.size() / kPreparedStillPatchSamples;
        }
        return 0;
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return bf16.size_bytes() + still.size_bytes(); }
};

} // namespace infernix::models::qwen3_5
