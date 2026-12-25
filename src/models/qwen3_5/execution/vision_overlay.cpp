#include "models/qwen3_5/execution/vision_overlay.h"

#include "core/page_lock_limit.h"
#include "core/device.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::execution {
namespace {

using OverlayClock = std::chrono::steady_clock;

} // namespace

std::vector<PinnedVisionResult>
encode_items_overlay(DeviceContext& device, const Parameters& parameters,
                     const qwen3_5::PreparedPromptData& prompt, const detail::VisionPrefillPlan& plan,
                     std::size_t first_item, VisionOverlayWindowStats* stats, VisionWindowSource* window,
                     runtime::CancellationFlagView cancellation) {
    // Before anything is evicted, lent or queued: a request cancelled meanwhile costs nothing here.
    if (cancellation.requested()) { throw runtime::BindingCancelled(); }
    const Model& model = parameters.model;
    if (!model.weights().vision) {
        throw std::logic_error("overlay window requires vision weights");
    }
    if (!model.overlay_vision()) {
        throw std::logic_error("overlay window requires overlay assets");
    }
    const VisionOverlayAssets& assets = *model.overlay_vision();
    // No evictable tail (offloaded experts): the window borrows from `window`.
    EvictableWeightPool* const pool   = assets.pool;
    if ((pool == nullptr) == (window == nullptr)) {
        throw std::logic_error("overlay window needs exactly one of the evictable tail and a window source");
    }
    if (plan.control == nullptr || plan.uses.empty()) {
        throw std::invalid_argument("overlay window has no vision items");
    }
    const std::size_t prepared_begin = plan.control->prepared_item_begin;
    const std::size_t prepared_end   = prepared_begin + plan.control->items.size();
    if (first_item < prepared_begin || first_item > prepared_end ||
        prepared_end > prompt.vision_items.size()) {
        throw std::invalid_argument("overlay window start is outside the prepared items");
    }
    const std::size_t first_control = first_item - prepared_begin;

    const auto& config = model.config().vision.value();
    const auto& params = parameters.vision.value();

    // The window is self-contained: weight staging, encode workspace, and the item output all
    // live in memory borrowed from the evicted weight tail.
    std::size_t max_patches = 0;
    std::uint32_t max_merged = 0;
    for (std::size_t index = first_control; index < plan.control->items.size(); ++index) {
        const qwen3_5::VisionItemControl& control = plan.control->items[index];
        max_patches = std::max(max_patches, control.patch_count);
        max_merged  = std::max(max_merged, static_cast<std::uint32_t>(control.merged_count));
    }
    const auto window_plan =
        VisionContext::plan_overlay_window(config, params, max_patches, max_merged);

    const auto window_start  = OverlayClock::now();
    const std::size_t bytes  = vision_staging_align(assets.layout.staging_bytes) + window_plan.capacity_bytes;
    std::size_t mapped       = 0;
    std::byte* staging       = nullptr;
    if (pool != nullptr) {
        staging = pool->evict(bytes, &mapped);
    } else {
        staging = static_cast<std::byte*>(window->lend(bytes, device.stream, device.transfer_stream).data);
        mapped  = bytes;
    }
    std::byte* lease = staging + vision_staging_align(assets.layout.staging_bytes);

    // Declared before the guard, so on a failure it is destroyed after the guard's device synchronize: an item's
    // queued copy into its pinned buffer has landed before the buffer is freed.
    std::vector<PinnedVisionResult> results;

    struct RestoreGuard {
        EvictableWeightPool* pool;
        VisionWindowSource* window;
        cudaStream_t stream;
        bool done = false;
        void release() {
            if (done) { return; }
            done = true;
            if (pool != nullptr) {
                pool->restore(stream);
            } else {
                window->give_back(stream);
            }
        }
        ~RestoreGuard() {
            if (done) { return; }
            // On the failure path in-flight work may still reference the overlay range;
            // quiesce before remapping (or giving the frames back) so the release stays safe.
            (void)cudaDeviceSynchronize();
            try {
                release();
            } catch (...) {}
        }
    } restore_guard{pool, window, device.stream};

    const DeviceSpan lease_span{lease, window_plan.capacity_bytes};

    std::size_t staged_bytes = 0;
    {
        VisionWeightStream stream(device, assets, staging);
        const VisionParameters window_view = stream.window_weights(params);
        const VisionContext context(device, config, window_view);
        results.reserve(prepared_end);
        for (std::size_t skipped = 0; skipped < first_item; ++skipped) {
            results.push_back(PinnedVisionResult{});  // prefix-reused: never consumed
        }
        for (std::size_t index = first_control; index < plan.control->items.size(); ++index) {
            const qwen3_5::VisionItemControl& control = plan.control->items[index];
            const std::size_t prepared_index          = prepared_begin + index;
            const qwen3_5::VisionItem& source         = prompt.vision_items.at(prepared_index);
            const auto& payload = prompt.media_payloads.at(prepared_index);
            if (source.patch_begin != control.patch_begin || payload == nullptr ||
                payload->patch_count() != control.patch_count) {
                throw std::invalid_argument("overlay item patch payload has an invalid shape");
            }
            Tensor output = VisionContext::bind_output(lease_span, window_plan,
                                                       control.merged_count);

            if (index != first_control && cancellation.requested()) {
                // Between two items every stage of the earlier one is queued, which is the state at the batch's end:
                // end it as that does (the streamed uploads finished, the copies landed), so the window is given back
                // with nothing in flight, then leave (RX-1077).
                stream.finish(device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                throw runtime::BindingCancelled();
            }
            if (index != first_control) { stream.reset(device.stream); }
            context.encode(VisionItemView{payload->data(), &control}, output, lease_span,
                           window_plan, &stream);

            const std::size_t embedding_bytes = output.bytes();
            results.push_back(vision_result(embedding_bytes));
            CUDA_CHECK(cudaMemcpyAsync(results.back().data(), output.data, embedding_bytes,
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        stream.finish(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        staged_bytes = stream.uploaded_bytes();
    }

    restore_guard.release(); // the guard's later call becomes a no-op

    if (stats != nullptr) {
        stats->window_seconds  =
            std::chrono::duration<double>(OverlayClock::now() - window_start).count();
        stats->evict_seconds   = pool != nullptr ? pool->last_evict_seconds() : 0.0;
        stats->restore_seconds = pool != nullptr ? pool->last_restore_seconds() : 0.0;
        stats->evicted_bytes   = mapped;
        stats->staged_bytes    = staged_bytes;
    }
    return results;
}

PinnedVisionResult vision_result(std::size_t bytes) {
    PinnedVisionResult result{.bytes = bytes};
    try {
        // Asked for by itself: a buffer below kPageLockCheckedBytes is otherwise locked unchecked, and a request may hold many.
        const PageLockHold room = reserve_page_lock(std::max<std::uint64_t>(bytes, kPageLockCheckedBytes), "page-locking a picture's embeddings");
        result.buffer           = std::make_unique<PinnedHostBuffer>(bytes);
    } catch (const PageLockRefused&) {
        result.pageable = std::make_unique_for_overwrite<std::byte[]>(bytes);
    }
    return result;
}

void encode_overlay_suffix(DeviceContext& device, const Parameters& parameters,
                           const qwen3_5::PreparedPromptData& prompt,
                           const detail::VisionPrefillPlan& plan, std::uint32_t reused,
                           VisionPrefillSession& session) {
    const std::size_t item_end = plan.control->prepared_item_begin + plan.control->items.size();
    std::size_t first_needed   = item_end;
    for (const detail::VisionUseSpan& use : plan.uses) {
        if (use.end > reused && use.prepared_item_index < first_needed) {
            first_needed = use.prepared_item_index;
        }
    }
    VisionOverlayWindowStats stats;
    std::vector<PinnedVisionResult> results;
    if (first_needed < item_end) {
        results = encode_items_overlay(device, parameters, prompt, plan, first_needed, &stats);
    } else {
        results.resize(item_end);
    }
    session.set_preencoded(std::move(results), stats);
}

} // namespace infernix::models::qwen3_5::execution
