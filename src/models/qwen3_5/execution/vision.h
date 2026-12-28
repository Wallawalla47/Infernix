#pragma once

#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen3_5/frontend/vision_patches.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/execution/vision_overlay.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::qwen3_5::execution {

using detail::VisionWorkspacePlan;
using detail::VisionPrefillPlan;
using detail::VisionUseSpan;
using detail::VisionHandoffState;

class VisionWeightStream;
struct VisionOverlayWindowStats;

struct VisionItemView {
    qwen3_5::VisionPatchData patches;
    const qwen3_5::VisionItemControl* control = nullptr;
};

// An item part way through the tower. Its workspace is the rounds' own, so between two steps the patches' rows after `layers`
// layers and their positions wait in host memory.
struct VisionProgress {
    std::size_t layers = 0;
    std::optional<HostRows> rows;
};

class VisionContext {
public:
    VisionContext(DeviceContext& device, const execution::Parameters& parameters);
    // Overlay windows bind against a rebased per-window weight view.
    VisionContext(DeviceContext& device, const VisionConfig& config,
                  const VisionParameters& parameters);

    [[nodiscard]] static std::size_t workspace_bytes(const VisionConfig& config,
                                                     const VisionParameters& parameters,
                                                     std::size_t patches, std::size_t merged_tokens,
                                                     const VisionWorkspacePlan& plan);
    [[nodiscard]] static VisionWorkspacePlan plan_workspace(const VisionConfig& config,
                                                            const VisionParameters& parameters,
                                                            std::uint32_t max_merged_tokens,
                                                            std::size_t general_capacity_bytes);
    // Window plan for an overlay encode: the output handoff is placed after the encode
    // tensors (no general reservation), so the borrowed lease never aliases live
    // activations. max_patches/max_merged_tokens bound every item the window encodes.
    [[nodiscard]] static VisionWorkspacePlan plan_overlay_window(const VisionConfig& config,
                                                                 const VisionParameters& parameters,
                                                                 std::size_t max_patches,
                                                                 std::uint32_t max_merged_tokens);

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::size_t layers() const noexcept { return parameters_.layers.size(); }

    [[nodiscard]] static Tensor bind_output(DeviceSpan backing, const VisionWorkspacePlan& plan,
                                            std::size_t merged_tokens);
    // weight_stream, when set, gates each stage on the streamed uploads of an overlay window;
    // resident execution passes nullptr.
    void encode(const VisionItemView& item, Tensor& output, DeviceSpan backing,
                const VisionWorkspacePlan& plan, VisionWeightStream* weight_stream = nullptr) const;
    // The same item from where `progress` stands through at most `layers` more layers, on `encode`'s resident route. True with
    // the last layer: `output` is written. `progress` stays the call's until the stream completes.
    [[nodiscard]] bool step(const VisionItemView& item, Tensor& output, DeviceSpan backing, const VisionWorkspacePlan& plan,
                            VisionProgress& progress, std::size_t layers) const;
    // A step's layers beside requests that write: as many as take a frame of kStepPatches patches two, at least one.
    [[nodiscard]] std::size_t step_layers(const qwen3_5::VisionItemControl& control) const noexcept;
    static constexpr std::size_t kStepPatches = 16384;

private:
    bool run(const VisionItemView& item, Tensor& output, DeviceSpan backing, const VisionWorkspacePlan& plan,
             VisionWeightStream* weight_stream, VisionProgress& progress, std::size_t layers) const;
    DeviceContext& ctx_;
    const VisionConfig& config_;
    const VisionParameters& parameters_;
};

// A pass over a prompt with pictures: `embeddings` holds a row for each of `control`'s scatter indices. They are one item's, or
// those of several items one after another (VisionPrefillSession::prepare_chunk).
struct VisionChunk {
    std::int32_t length                       = 0;
    const qwen3_5::VisionItemControl* control = nullptr;
    Tensor embeddings;
};

class VisionPrefillSession {
public:
    VisionPrefillSession(DeviceContext& device, const execution::Parameters& parameters,
                         DeviceSpan workspace, const VisionWorkspacePlan& workspace_plan,
                         const qwen3_5::PreparedPromptData& prompt, const VisionPrefillPlan& plan,
                         VisionHandoffState& handoff, std::size_t& handoff_peak_bytes);
    ~VisionPrefillSession();

    VisionPrefillSession(const VisionPrefillSession&)            = delete;
    VisionPrefillSession& operator=(const VisionPrefillSession&) = delete;

    // The pass from `begin`, at most `nominal_length` tokens, with its pictures' rows in the handoff. It ends before an item the
    // handoff has no room for beside those of the pass. An overlay window's rows wait in host memory, so as many items as fit go
    // in together (candidates IC-210: with offloaded experts a pass of 4,096 tokens takes about as long as one of 16,384); an
    // item that is encoded here has the handoff to itself, since its scratch lies over it.
    [[nodiscard]] VisionChunk prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length);
    // An encode takes the stream every request's rounds run on. While others write, the item of a request's next pass is
    // therefore encoded ahead of it, a step a unit. True: a step was enqueued, the unit's whole work. False: prepare_chunk may
    // run for the same pass; it encodes what is left of the item, all of it where another request's item holds the handoff,
    // which a step would take away before that request has read it.
    [[nodiscard]] bool encode_ahead(std::uint32_t begin, std::uint32_t nominal_length);
    void retire_handoff() noexcept;
    // Behind a pass that ended at `cursor`: an item read to its end leaves the handoff to other requests' items.
    void release_read(std::uint32_t cursor) noexcept {
        if (owns_handoff() && active_end_ <= cursor) { retire_handoff(); }
    }
    [[nodiscard]] double elapsed_seconds() const;

    [[nodiscard]] std::size_t active_handoff_bytes() const noexcept {
        return owns_handoff() ? active_handoff_bytes_ : 0;
    }
    // Install embeddings produced by an overlay window: prepare_chunk then uploads them
    // instead of encoding, and the media payload becomes releasable immediately.
    void set_preencoded(std::vector<std::optional<HostRows>> results,
                        const VisionOverlayWindowStats& stats);
    [[nodiscard]] const std::optional<VisionOverlayWindowStats>& overlay_stats() const noexcept {
        return overlay_stats_;
    }

private:
    [[nodiscard]] bool owns_handoff() const noexcept {
        return handoff_.owner_ == this && handoff_.generation_ == active_generation_;
    }

    // The first use that ends behind `position`.
    [[nodiscard]] std::span<const VisionUseSpan>::iterator use_behind(std::uint32_t position) const noexcept;
    // Whether the handoff holds the rows of `count` items from this use on.
    [[nodiscard]] bool holds(const VisionUseSpan& use, std::size_t count = 1) const noexcept {
        return owns_handoff() && active_item_ == use.prepared_item_index && active_items_ == count;
    }
    // Takes the handoff for rows of this session. Another session's picture that no pass has read yet moves to host memory first.
    void displace();
    // Copies this session's item out of the handoff, unless its rows are in host memory already.
    void park();
    void upload(const HostRows& rows, void* to);
    // The next `layers` layers of a use's item, into the handoff with the last. Whether it is whole.
    bool encode(const VisionUseSpan& use, std::size_t layers);
    void take_handoff(const VisionUseSpan& first, std::size_t count, std::size_t bytes) noexcept;

    DeviceContext& device_;
    DeviceSpan workspace_;
    const VisionWorkspacePlan& workspace_plan_;
    const qwen3_5::PreparedPromptData& prompt_;
    const VisionPrefillPlan& plan_;
    VisionHandoffState& handoff_;
    std::size_t& handoff_peak_bytes_;
    VisionContext context_;
    std::optional<std::uint32_t> active_item_; // the first of active_items_ items
    std::size_t active_items_         = 0;
    std::uint64_t active_generation_  = 0;
    std::size_t active_handoff_bytes_ = 0;
    std::uint32_t active_end_         = 0; // the position behind the item's last token
    std::optional<std::uint32_t> encoding_; // the item in steps, by its prepared index
    VisionProgress progress_;
    std::vector<CudaEventTimer> timers_;
    std::vector<std::optional<HostRows>> preencoded_;
    qwen3_5::VisionItemControl joined_; // the scatter indices of a pass with several items
    // The item another session's took the handoff from, whole, until the prompt ends: its copies may still run.
    std::optional<std::uint32_t> parked_item_;
    std::optional<HostRows> parked_;
    std::optional<VisionOverlayWindowStats> overlay_stats_;
};

} // namespace infernix::models::qwen3_5::execution
