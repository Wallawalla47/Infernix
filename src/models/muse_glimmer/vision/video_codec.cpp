#include "models/muse_glimmer/vision/video_codec.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

PreparedMedia prepare_encoded_video(std::span<const std::uint8_t> bytes,
                                   media::decode::Policy decode_policy, CpuMediaLimits limits) {
    const auto pick = [](int total, double nominal_fps) {
        if (total <= 0) { throw std::invalid_argument("Muse video contains no frame"); }
        const auto s = sample_video(static_cast<std::uint32_t>(total), nominal_fps);
        std::vector<int> indices(s.frame_indices.begin(), s.frame_indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        return indices;
    };
    const auto max_frames = std::min(decode_policy.max_video_source_frames, static_cast<int>(kMaxSampledVideoFrames));
    auto decoded = media::decode::decode_selected_video(bytes, decode_policy, pick, max_frames);
    if (decoded.total_frames <= 0 || decoded.frames.size() != decoded.indices.size()) {
        throw std::invalid_argument("Muse video decoder returned inconsistent frame accounting");
    }
    const auto plan = sample_video(static_cast<std::uint32_t>(decoded.total_frames), decoded.fps);
    std::vector<const media::decode::Image*> ordered;
    ordered.reserve(plan.frame_indices.size());
    std::size_t seen = 0, distinct = 0;
    for (const auto i : plan.frame_indices) {
        while (seen < decoded.indices.size() && decoded.indices[seen] < static_cast<int>(i)) { ++seen; }
        if (seen == decoded.indices.size() || decoded.indices[seen] != static_cast<int>(i)) {
            throw std::invalid_argument("Muse video decoder did not return its official frame ordinals");
        }
        if (ordered.empty() || ordered.back() != &decoded.frames[seen]) { ++distinct; }
        ordered.push_back(&decoded.frames[seen]);
    }
    if (distinct != decoded.frames.size()) {
        throw std::invalid_argument("Muse video decoder returned extra unselected frames");
    }
    // Do not substitute decoded.timestamps (container PTS). Muse's prompt timestamps
    // come from the nominal FPS and sampled frame ordinals even for variable-rate inputs.
    return prepare_sampled_video(ordered, plan, limits, decode_policy.checkpoint);
}

} // namespace infernix::models::muse_glimmer::vision
