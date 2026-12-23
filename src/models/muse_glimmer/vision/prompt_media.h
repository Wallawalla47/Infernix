#pragma once

#include "infernix/types/prompt.h"
#include "models/muse_glimmer/vision/media_preparation.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace infernix::models::muse_glimmer {

// One image or video of a prompt.
struct PromptMedia {
    vision::Layout layout{};
    std::shared_ptr<const std::vector<std::uint8_t>> patches; // raster patch rows (pack_resized_rgb24)
    std::vector<std::uint32_t> positions;                     // the prompt position of each projected row, ascending
    MediaGeometry source;
};

} // namespace infernix::models::muse_glimmer
