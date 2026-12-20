#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "infernix/ops/sampling.h"
#include "models/mistral5/execution/trunk.h"

#include <optional>
#include <span>
#include <vector>

namespace infernix::models::mistral5 {

// The DFlash2 drafter's own state: each lane's context rings (one a
// layer, the unrotated layer's wider) and the words of one draft.
struct BlockDraftLayout {
    std::vector<CyclicKVCacheLayout> rings;
    TensorRegion ids, positions, origin, valid, candidates, proposal_q;
    TensorRegion masks; // the embedded mask token, a column a block position
    TensorRegion context_positions, context_counts, context_slots;
    int lanes = 0, context = 0, drafts_max = 0;
    [[nodiscard]] std::size_t ring_bytes() const noexcept;
};

[[nodiscard]] BlockDraftLayout plan_block_draft(LayoutBuilder& b, const BlockDraft& draft, int lanes, int context, int drafts);

// Scratch of one context call over these columns, and of one draft.
[[nodiscard]] std::size_t block_context_bytes(const BlockDraft& draft, int columns);
[[nodiscard]] std::size_t block_draft_bytes(const BlockDraft& draft, const BlockDraftLayout& layout);

class BlockDrafter {
public:
    // The widest slice of sequential columns one context call takes.
    static constexpr int kContextColumns = 2048;

    // `ramp`: the Program's I32 0, 1, 2, .. over its context.
    BlockDrafter(const TextTrunk& trunk, const BlockDraftLayout& layout, DeviceSpan backing, const Tensor& ramp);

    [[nodiscard]] std::span<const int> taps() const noexcept { return draft_.config.taps; }
    [[nodiscard]] int features() const noexcept { return draft_.config.features(); }
    // Each ring's K and V, a lane per outermost index.
    [[nodiscard]] std::vector<Tensor> lane_planes() const;

    // Committed readouts into the rings: one lane's sequential columns,
    // or row r's first counts[r] of `width` columns, from starts[r].
    void context(const Tensor& features, int start, int slot, WorkspaceArena& work, cudaStream_t stream) const;
    void context(const Tensor& features, int width, std::span<const int> starts, std::span<const int> counts,
                 std::span<const int> slots, WorkspaceArena& work, cudaStream_t stream) const;

    // `count` drafts a row after anchors at `frontiers`, packed row by
    // row into `out`. `logits`: scratch for one head row per draft.
    // A row's config couples its drafts to the target's own draws.
    // `confidence` (FP32 [count, rows]): the selector's probability of
    // each draft.
    void draft(const Tensor& anchors, const Tensor& frontiers, const Tensor& slots, const ops::SamplingConfig* configs,
               int count, Tensor& logits, Tensor& out, WorkspaceArena& work, cudaStream_t stream,
               Tensor* confidence = nullptr) const;

private:
    void candidates(const Tensor& hidden, Tensor& logits, Tensor& ids, Tensor& scores, WorkspaceArena& work,
                    cudaStream_t stream) const;

    const TextTrunk& trunk_;
    const BlockDraft& draft_;
    const BlockDraftLayout& layout_;
    DeviceSpan backing_;
    Tensor ramp_;
    std::vector<CyclicKVCacheLayerView> rings_;
};

} // namespace infernix::models::mistral5
