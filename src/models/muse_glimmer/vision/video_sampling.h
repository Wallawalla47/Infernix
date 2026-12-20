#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

struct VideoSamples {
    std::vector<std::uint32_t> frame_indices;
    std::vector<double> timestamps;
    double nominal_source_fps = 0;
};

// Official 1.5 video selection. Decode each unique source index at most once; if the
// input has one frame this plan includes index 0 twice, reproducing the temporal patch.
[[nodiscard]] VideoSamples sample_video(std::uint32_t source_frame_count,
                                       std::optional<double> source_fps = std::nullopt);

} // namespace infernix::models::muse_glimmer::vision
