#pragma once

#include "models/muse_glimmer/vision/media_cpu.h"

namespace infernix::models::muse_glimmer::vision {

// Optional encoded-video glue for decode_selected_video, not the shared nearest/PTS
// route. Actual codec/color and variable-rate parity must be certified separately.
[[nodiscard]] PreparedMedia prepare_encoded_video(std::span<const std::uint8_t> bytes,
    media::decode::Policy decode_policy, CpuMediaLimits limits = {});

} // namespace infernix::models::muse_glimmer::vision
