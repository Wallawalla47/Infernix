#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load/vision_overlay.h"
#include "models/qwen3_5/execution/vision_weight_stream.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace infernix::models::qwen3_5::execution {

// One vision item's merged embeddings, parked in pinned host memory by an overlay window and
// re-uploaded into the request transient when prefill consumes the item.
struct PinnedVisionResult {
    std::unique_ptr<PinnedHostBuffer> buffer = nullptr;  // null for prefix-reused items, and where `pageable` holds the rows
    // The rows where Windows lets the process page-lock no more: the Host tier takes nearly all of that room, and a request of a few
    // large photos stopped the Engine (IC-D218). Copied through the driver's staging, a little slower.
    std::unique_ptr<std::byte[]> pageable    = nullptr;
    std::size_t bytes                        = 0;

    [[nodiscard]] void* data() const noexcept { return buffer != nullptr ? buffer->data() : pageable.get(); }
};
// Room for one item's rows, page-locked where the process may still lock it.
[[nodiscard]] PinnedVisionResult vision_result(std::size_t bytes);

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
// stream the vision tower through it, land each item's merged embeddings in pinned host memory,
// and restore the evicted text weights (give the memory back) before returning. `first_item` is
// an absolute prepared-item index; the returned vector covers every prepared item (null entries
// for prefix-reused items).
[[nodiscard]] std::vector<PinnedVisionResult>
encode_items_overlay(DeviceContext& device, const Parameters& parameters,
                     const qwen3_5::PreparedPromptData& prompt, const detail::VisionPrefillPlan& plan,
                     std::size_t first_item, VisionOverlayWindowStats* stats,
                     VisionWindowSource* window = nullptr, runtime::CancellationFlagView cancellation = {});

class VisionPrefillSession;

// Encode, in one overlay window, the prepared items a prefill consumes past its `reused` prompt
// tokens and install them on `session`. Items wholly inside the reused prefix are not encoded:
// their embeddings already live in the reused context. Item indices are absolute prepared-item
// indices, which start at the plan's prepared_item_begin for a prompt extending a prefix.
//
// `cancellation` is observed before the window is taken and between items (the finite boundaries of the batch: an item's
// stages are queued whole): once requested, the items already encoded are finished like a normal end of the batch,
// the window is given back and runtime::BindingCancelled is thrown (RX-1077).
void encode_overlay_suffix(DeviceContext& device, const Parameters& parameters,
                           const qwen3_5::PreparedPromptData& prompt,
                           const detail::VisionPrefillPlan& plan, std::uint32_t reused,
                           VisionPrefillSession& session);

} // namespace infernix::models::qwen3_5::execution
