#include "models/muse_glimmer/vision/media_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer::vision {
namespace {

void check_patch_budget(const Layout& layout, std::size_t budget) {
    if (layout.packed_bytes() > budget) { throw std::length_error("Muse CPU patch tensor exceeds its intermediate budget"); }
}

struct FrameRef {
    std::span<const std::uint8_t> original;
    std::vector<std::uint8_t> resized;

    [[nodiscard]] std::span<const std::uint8_t> pixels() const noexcept {
        return resized.empty() ? original : std::span(resized);
    }
};

FrameRef pixels_for(const media::decode::Image& frame, const Layout& layout, Rgb24LanczosLimits limits,
                   const std::function<void()>& checkpoint) {
    if (frame.width <= 0 || frame.height <= 0 ||
            frame.rgb.size() != std::uint64_t(frame.width) * std::uint64_t(frame.height) * 3) {
        throw std::invalid_argument("Muse needs a decoded RGB24 frame with valid dimensions");
    }
    const auto h = static_cast<std::uint32_t>(frame.height), w = static_cast<std::uint32_t>(frame.width);
    if (layout.target_height == h && layout.target_width == w) { return {.original = frame.rgb}; }
    return {.resized = resize_lanczos_rgb24(frame.rgb, h, w, layout.target_height, layout.target_width,
                                           limits, checkpoint)};
}

} // namespace

PreparedMedia prepare_rgb_image(const media::decode::Image& image, CpuMediaLimits limits,
                                const std::function<void()>& checkpoint) {
    if (image.height <= 0 || image.width <= 0) { throw std::invalid_argument("Muse image dimensions are invalid"); }
    const auto layout = plan(Kind::Image, static_cast<std::uint32_t>(image.height),
                             static_cast<std::uint32_t>(image.width));
    check_patch_budget(layout, limits.max_patch_bytes);
    const auto pixels = pixels_for(image, layout, limits.resize, checkpoint);
    const std::array frame{pixels.pixels()};
    PreparedMedia out{layout, std::vector<std::uint8_t>(layout.packed_bytes()), image_expansion(layout)};
    pack_resized_rgb24(layout, frame, out.patches, checkpoint);
    return out;
}

PreparedMedia prepare_encoded_image(std::span<const std::uint8_t> bytes, media::decode::Policy decode_policy,
                                    CpuMediaLimits limits) {
    decode_policy.keep_alpha = false; // same channel contract as RGB conversion, not alpha compositing
    const auto frame = media::decode::decode_image(bytes, decode_policy);
    return prepare_rgb_image(frame, limits, decode_policy.checkpoint);
}

void fit_video_frame(media::decode::Image& frame, const Layout& layout, Rgb24LanczosLimits limits,
                     const std::function<void()>& checkpoint) {
    FrameRef pixels = pixels_for(frame, layout, limits, checkpoint);
    if (pixels.resized.empty()) { return; }
    frame.rgb    = std::move(pixels.resized);
    frame.width  = static_cast<int>(layout.target_width);
    frame.height = static_cast<int>(layout.target_height);
}

PreparedMedia prepare_sampled_video(std::span<const media::decode::Image* const> frames, const VideoSamples& samples,
                                    CpuMediaLimits limits, const std::function<void()>& checkpoint,
                                    std::optional<media::decode::ImageInfo> source) {
    if (frames.empty() || !frames.front() || frames.size() != samples.frame_indices.size() || frames.size() != samples.timestamps.size() ||
            frames.size() > kMaxSampledVideoFrames || !std::all_of(frames.begin(), frames.end(),
                [&](auto* frame) { return frame && frame->height > 0 && frame->width > 0 &&
                                         frame->height == frames.front()->height && frame->width == frames.front()->width; })) {
        throw std::invalid_argument("Muse needs one same-sized decoded RGB frame per selected video index");
    }
    const media::decode::ImageInfo size = source.value_or(media::decode::ImageInfo{frames.front()->width, frames.front()->height});
    const auto layout = plan(Kind::Video, static_cast<std::uint32_t>(size.height), static_cast<std::uint32_t>(size.width),
                             static_cast<std::uint32_t>(frames.size()));
    if (source && (frames.front()->height != static_cast<int>(layout.target_height) ||
                   frames.front()->width != static_cast<int>(layout.target_width))) {
        throw std::invalid_argument("Muse video frames do not have their layout's size");
    }
    check_patch_budget(layout, limits.max_patch_bytes);
    if (!std::isfinite(samples.nominal_source_fps) || samples.nominal_source_fps <= 0 ||
            !std::is_sorted(samples.frame_indices.begin(), samples.frame_indices.end())) {
        throw std::invalid_argument("Muse sample metadata has invalid indices or nominal frame rate");
    }
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (samples.timestamps[i] != double(samples.frame_indices[i]) / samples.nominal_source_fps) {
            throw std::invalid_argument("Muse timestamps must come from sample indices and nominal fps");
        }
    }
    auto expansion = video_expansion(layout, samples.timestamps);
    PreparedMedia out{layout, std::vector<std::uint8_t>(layout.patch_rows() * kPatchElements), std::move(expansion)};
    const std::size_t elements_per_pair = std::size_t(layout.grid_h) * layout.grid_w * kPatchElements;
    // Keep only one temporal pair's resized RGB buffers at a time; write directly into
    // the previously budgeted output, with no duplicate float patch allocations.
    auto pair_layout = layout;
    pair_layout.grid_t = 1;
    for (std::uint32_t group = 0; group < layout.grid_t; ++group) {
        const auto t = group * kTemporalPatch;
        const auto* first = frames[t];
        const auto* second = t + 1 < frames.size() ? frames[t + 1] : first;
        const auto a = pixels_for(*first, layout, limits.resize, checkpoint);
        const auto b = second == first ? FrameRef{} : pixels_for(*second, layout, limits.resize, checkpoint);
        const std::array pair{a.pixels(), second == first ? a.pixels() : b.pixels()};
        pair_layout.sampled_frames = t + 1 < frames.size() ? 2 : 1;
        pack_resized_rgb24(pair_layout, std::span(pair).first(pair_layout.sampled_frames),
            std::span(out.patches).subspan(group * elements_per_pair, elements_per_pair), checkpoint);
    }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
