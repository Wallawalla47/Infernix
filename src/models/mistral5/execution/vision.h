#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/mistral5/frontend/image.h"
#include "models/mistral5/load/vision.h"

namespace infernix::models::mistral5 {

[[nodiscard]] std::size_t vision_workspace_bytes(const VisionTower& tower, int max_cells);

// Two alternating layer slots in the caller's scratch, with explicit
// copy-to-compute and compute-to-reuse ordering. Each call encodes one
// image, so there is no padding between images or cross-image attention.
struct VisionEvents {
    explicit VisionEvents(DeviceContext& device) : loaded(device), even_free(device), odd_free(device) {}
    CudaCompletionEvent loaded, even_free, odd_free;
};

// Emit one contiguous BF16 [3072,cols*rows] matrix. Raw pixels stay
// live until the upload and every weight until both streams complete.
// Outputs contain only image cells, never row-break or end tokens.
void vision_forward(const VisionTower& tower, const Tensor& rope, const ProcessedImage& image, Tensor& out,
                    WorkspaceArena& work, VisionEvents& events, DeviceContext& device);

} // namespace infernix::models::mistral5
