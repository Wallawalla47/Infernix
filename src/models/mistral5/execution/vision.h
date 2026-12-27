#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/host_rows.h"
#include "models/mistral5/frontend/image.h"
#include "models/mistral5/load/vision.h"

#include <optional>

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
// Optional qualification buffer BF16 [2048,patches,43]. In order:
// patch projection, pre-norm, block 0 attention norm, QKV before
// and after rotation (three planes each, token-major), attention
// result, first residual, all 30 block outputs, merge norm and unfold.
void vision_forward(const VisionTower& tower, const Tensor& rope, const ProcessedImage& image, Tensor& out,
                    WorkspaceArena& work, VisionEvents& events, DeviceContext& device, Tensor trace = {});

// An image part way through the tower. Its patches' rows after `blocks` blocks and their positions wait in host memory, so
// the workspace is free for other work until the next step.
struct VisionProgress {
    int blocks = 0;
    std::optional<HostRows> rows;
};
// As vision_forward, but at most `blocks` more blocks from where `progress` stands. True with the last block: `out` is
// written. Host memory and `progress` belong to the call until the compute stream completes.
[[nodiscard]] bool vision_step(const VisionTower& tower, const Tensor& rope, const ProcessedImage& image, Tensor& out,
                               WorkspaceArena& work, VisionEvents& events, DeviceContext& device, VisionProgress& progress,
                               int blocks, Tensor trace = {});
// A step's blocks beside requests that write: as many as take the largest image one block, some 40 ms.
[[nodiscard]] int vision_step_blocks(std::int64_t cells) noexcept;

} // namespace infernix::models::mistral5
