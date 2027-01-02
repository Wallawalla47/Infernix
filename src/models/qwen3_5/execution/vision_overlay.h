#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/host_rows.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load/vision_overlay.h"
#include "models/qwen3_5/execution/vision_weight_stream.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::qwen3_5::execution {

struct VisionOverlayWindowStats {
    double window_seconds  = 0.0;
    double evict_seconds   = 0.0;
    double restore_seconds = 0.0;
    std::size_t evicted_bytes = 0;
    std::size_t staged_bytes  = 0;
};

// The device memory an overlay window runs in when the model has no evictable weight tail: an
// artifact with offloaded experts lends expert frames for it (docs/maintainer/qwen3_5-122b-offload-
// design.md D8).
class VisionWindowSource {
public:
    virtual ~VisionWindowSource() = default;
    // `bytes` of device memory; the window's copies are issued on `writer` as well as `compute`.
    // Throws when they cannot be lent.
    [[nodiscard]] virtual DeviceSpan lend(std::size_t bytes, cudaStream_t compute, cudaStream_t writer) = 0;
    // Once the window's work on `compute` has completed.
    virtual void give_back(cudaStream_t compute) noexcept = 0;
};

// Encode the vision items a request will consume inside a single overlay window: evict the
// staging extent from the weight pool tail (or borrow it from `window`, with offloaded experts),
// stream the vision tower through it, land each item's merged embeddings in host memory,
// and restore the evicted text weights (give the memory back) before returning. `first_item` is
// an absolute prepared-item index; the returned vector covers every prepared item (empty entries
// for prefix-reused items).
[[nodiscard]] std::vector<std::optional<HostRows>>
encode_items_overlay(DeviceContext& device, const Parameters& parameters,
                     const qwen3_5::PreparedPromptData& prompt, const detail::VisionPrefillPlan& plan,
                     std::size_t first_item, VisionOverlayWindowStats* stats,
                     VisionWindowSource* window = nullptr, runtime::CancellationFlagView cancellation = {});

} // namespace infernix::models::qwen3_5::execution
