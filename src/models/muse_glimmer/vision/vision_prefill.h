#pragma once

#include "core/arena.h"
#include "models/muse_glimmer/vision/media_tokens.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

// A host-only view. Its positions are absolute and strictly increasing; the source view
// exclusively contains the corresponding consecutive rows of the flat device projector.
struct VisionPrefillChunk {
    std::uint32_t first_position;
    std::span<const std::uint32_t> positions;
    DeviceSpan projector;
};

// Request-local metadata. The caller owns and freezes the flat, contiguous device BF16
// projector storage on the supplied stream through the last consuming trial or drain.
// No host reads, uploads or copies of its BF16 values are performed by this object.
class VisionPrefill {
public:
    VisionPrefill(const AssociatedMediaPrompt&, std::span<const std::uint32_t> item_projector_rows,
                  std::uint32_t admitted_context, DeviceSpan projector, cudaStream_t);

    [[nodiscard]] VisionPrefillChunk chunk(std::span<const TokenId> ids, std::uint32_t first_position,
                                         DeviceSpan text_workspace, DeviceSpan logits, DeviceSpan trial_taps,
                                         cudaStream_t) const;

private:
    std::vector<TokenId> ids_;
    std::vector<std::uint32_t> positions_;
    DeviceSpan projector_;
    cudaStream_t stream_;
};

} // namespace infernix::models::muse_glimmer::vision
