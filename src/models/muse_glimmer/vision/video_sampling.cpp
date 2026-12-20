#include "models/muse_glimmer/vision/video_sampling.h"

#include "models/muse_glimmer/vision/media_preparation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {

VideoSamples sample_video(std::uint32_t total, std::optional<double> source_fps) {
    const double nominal = source_fps.value_or(kMissingSourceVideoFps);
    if (!total || !std::isfinite(nominal) || nominal <= 0) {
        throw std::invalid_argument("Muse video sampler requires a nonempty source and finite positive fps");
    }
    const double requested = double(total) * kTargetVideoFps / nominal;
    const auto desired = static_cast<std::uint32_t>(
        std::min(double(kMaxSampledVideoFrames), std::max(requested, double(kTemporalPatch))));
    const auto available = std::min(desired, total);
    const auto count = std::max(kTemporalPatch, available - available % kTemporalPatch);
    const double last = total - 1;
    const double step = last / (count - 1);
    VideoSamples out{.nominal_source_fps = nominal};
    out.frame_indices.reserve(count);
    out.timestamps.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        // Float64 linspace evaluates from the closer endpoint. Substituting rational floor
        // or nearest-integer rounding can choose a different actual frame at an integer edge.
        const auto index = static_cast<std::uint32_t>(i < count / 2 ? step * i : last - step * (count - 1 - i));
        const double seconds = double(index) / nominal;
        if (!std::isfinite(seconds)) { throw std::invalid_argument("Muse video timestamps exceed floating range"); }
        out.frame_indices.push_back(index);
        out.timestamps.push_back(seconds);
    }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
