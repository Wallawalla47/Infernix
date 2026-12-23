#pragma once

#include "infernix/types/basic.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace infernix::models::muse_glimmer::vision {

inline constexpr std::uint32_t kPatchEdge = 14;
inline constexpr std::uint32_t kTemporalPatch = 2;
inline constexpr std::uint32_t kMerge = 2;
inline constexpr std::uint32_t kVideoPoolEdge = 2;
inline constexpr std::uint32_t kFrameElements = 3 * kPatchEdge * kPatchEdge; // of a patch, a frame
inline constexpr std::uint32_t kPatchElements = kTemporalPatch * kFrameElements;
inline constexpr std::uint32_t kMaxImageTokens = 4096;
inline constexpr std::uint32_t kMaxVideoTokensPerGroup = 256;
inline constexpr std::uint32_t kMaxSampledVideoFrames = 600;
inline constexpr double kTargetVideoFps = 2.0;
inline constexpr double kMissingSourceVideoFps = 24.0;

inline constexpr TokenId kImageStart = 200080;
inline constexpr TokenId kImageEnd = 200081;
inline constexpr TokenId kVideoStart = 200082;
inline constexpr TokenId kVideoEnd = 200083;
inline constexpr TokenId kVideoSeparator = 200087;
inline constexpr TokenId kVideoPatch = 200091;
inline constexpr TokenId kImagePatch = 200092;

enum class Kind : std::uint8_t { Image, Video };

struct Layout {
    Kind kind;
    std::uint32_t target_height;
    std::uint32_t target_width;
    std::uint32_t sampled_frames; // Before repeating a final unpaired frame.
    std::uint32_t grid_t, grid_h, grid_w;
    std::uint32_t tokens_per_group;
    [[nodiscard]] std::size_t patch_rows() const noexcept;
    // The bytes of a packed patch: an image's two frames are the same, and it holds one.
    [[nodiscard]] std::uint32_t patch_bytes() const noexcept { return kind == Kind::Image ? kFrameElements : kPatchElements; }
    [[nodiscard]] std::size_t packed_bytes() const noexcept { return patch_rows() * patch_bytes(); }
    [[nodiscard]] std::size_t projected_tokens() const noexcept;
};

// Official 1.5 processor sizing: aspect ratio under the merged token cap. Returns the tensor
// grid before the tower's video-only 2x2 average pool and the common 2x2 pixel shuffle.
// Extremely elongated dimensions for which the reference's fallback exceeds its own
// cap are rejected rather than silently exceeding the caller's allocation or prompt budget.
[[nodiscard]] Layout plan(Kind kind, std::uint32_t source_height, std::uint32_t source_width,
                          std::uint32_t sampled_frames = 1);

// The processor's value of a patch byte: its fused rescale and normalization in FP32.
[[nodiscard]] constexpr float patch_value(std::uint8_t byte) noexcept { return (float(byte) - 127.5F) / 127.5F; }

// Part of the owned vision preparation path: pack verified *already-resized*, RGB24 frames
// into caller-sized storage, as the bytes the device normalizes (patch_value). Pixel decode / exact antialiased Lanczos resampling are not
// done by this function. Patches are raster order (time group, row, column), with rows
// internally [time=2][RGB=3][y=14][x=14]; an image's have one time, which stands for both (the device writes it twice).
void pack_resized_rgb24(const Layout& layout, std::span<const std::span<const std::uint8_t>> frames,
                        std::span<std::uint8_t> output, const std::function<void()>& checkpoint = {});

// Pure structural expansion. A caller must only pass structurally emitted media placeholders
// from the pinned Jinja template, never search/replace on untrusted text.
[[nodiscard]] std::string image_expansion(const Layout& layout);
[[nodiscard]] std::string video_expansion(const Layout& layout,
                                          std::span<const double> sampled_timestamps_seconds);

} // namespace infernix::models::muse_glimmer::vision
