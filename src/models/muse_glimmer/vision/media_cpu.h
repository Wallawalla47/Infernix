#pragma once

#include "media/decode/decode.h"
#include "models/muse_glimmer/vision/lanczos_rgb24.h"
#include "models/muse_glimmer/vision/media_preparation.h"
#include "models/muse_glimmer/vision/video_sampling.h"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

struct CpuMediaLimits {
    Rgb24LanczosLimits resize;
    std::size_t max_patch_bytes = 1ULL << 30;
};

struct PreparedMedia {
    Layout layout;
    std::vector<std::uint8_t> patches; // pack_resized_rgb24
    std::string expansion;
};

[[nodiscard]] PreparedMedia prepare_rgb_image(const media::decode::Image& image,
    CpuMediaLimits limits = {}, const std::function<void()>& checkpoint = {});

// The shared image decoder owns input, source pixel and codec budgets. This front end only
// qualifies selected RGB source codecs; it makes no claim of FFmpeg-vs-Pillow parity for
// container-specific color transforms, EXIF, alpha, animation or unexpected pixel formats.
[[nodiscard]] PreparedMedia prepare_encoded_image(std::span<const std::uint8_t> bytes,
    media::decode::Policy decode_policy, CpuMediaLimits limits = {});

// Needs actual frames at the *Muse* sample indices; common rounded/PTS video sampling
// is not equivalent. Pointers allow a repeated frame without copying its source bytes.
// `source`: the clip's own frame size, when `frames` already have the layout's (fit_video_frame).
[[nodiscard]] PreparedMedia prepare_sampled_video(std::span<const media::decode::Image* const> frames,
    const VideoSamples& samples, CpuMediaLimits limits = {}, const std::function<void()>& checkpoint = {},
    std::optional<media::decode::ImageInfo> source = std::nullopt);
// Resizes a decoded frame to the layout's size, as prepare_sampled_video would.
void fit_video_frame(media::decode::Image& frame, const Layout& layout, Rgb24LanczosLimits limits,
                     const std::function<void()>& checkpoint = {});

} // namespace infernix::models::muse_glimmer::vision
