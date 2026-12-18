#pragma once

#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/frontend/frontend.h"
#include "models/mistral5/program/state.h"

namespace infernix::models::mistral5 {

struct ScoreLayout {
    StateLayout state;
    LayoutRegion main, experts, staging;
    TensorRegion ids, positions, pages, missing, hidden, logits, readout, invalid;
    TensorRegion logprobs, top_ids, top_values, candidates, candidate_values;
    std::size_t bytes = 0;
    int chunk = 0, context = 0, staging_slots = 0;
};

[[nodiscard]] ScoreLayout plan_score(const TextTrunk& trunk, const EngineOptions& options);

// Offline scoring owns one private sequence. Every request resets it.
// The Engine's common CausalScoreCore serializes all uses.
class ScoreProgram {
public:
    ScoreProgram(const TextTrunk& trunk, ScoreLayout plan, DeviceContext& device);
    [[nodiscard]] MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first, const ScoreOptions& options);

private:
    const TextTrunk& model_;
    ScoreLayout plan_;
    DeviceContext& device_;
    DeviceBuffer arena_;
    DeviceSpan backing_;
    WorkspaceArena main_, expert_;
    CudaCompletionEvent ready_, done_;
    std::unique_ptr<PinnedHostBuffer> flags_;
    StateViews state_;
    std::vector<ops::MoeExpertSource> sources_;
};

} // namespace infernix::models::mistral5
