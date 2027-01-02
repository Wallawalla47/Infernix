// --dynamic-ablation on for Qwen3.8-27B (docs/ablate.md#dynamic-ablation): the Qwen-template gate
// (models/ablate/request_gate.h) on the dense Qwen3.5 Program.
//
// Every request starts on the stock model. Its prompt's user messages end at the <|im_end|> closing each
// <|im_start|>user message; a user message of <tool_response> blocks (Qwen3.8's tool results) is no turn
// (models/ablate/turns.h). Planning reads the decision table: a conversation whose known turns reached the threshold is
// cut from its admission, its prompt keyed for the cut (PreparedPromptData::ablation_cut, so its blocks and snapshots
// are never a stock request's); one whose every turn is known below it runs stock.
//
// One set of decode graphs serves cut and stock lanes: the residual cuts read one byte a lane, by KV table row
// (RoundState::ablate_lane_on, ops::DirectionCut::lane_on), and a stock column keeps the plain write's bits. A prompt
// pass runs the plain writes for a stock lane and the sidecar's cuts for a cut one (prompt_cut_call), so a stock prompt
// runs the stock model's kernels.

#include "models/qwen3_5/program/program_impl.h"

#include "models/qwen3_5/program/prefix/block_keys.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace infernix::models::qwen3_5::detail {

void ProgramImpl::init_ablation(const SequencePlanImpl& plan) {
    if (!plan.dynamic_ablation) { return; }
    if (io.ablate_lane_on.data == nullptr) { throw std::logic_error("--dynamic-ablation planned no lane bytes"); }
    // Every lane starts stock; a causal scoring Program's stay so (it scores on the stock model).
    CUDA_CHECK(cudaMemset(io.ablate_lane_on.data, 0, io.ablate_lane_on.bytes()));
    ablate_lane_host_.fill(0);
    if (causal_scoring) { return; }
    const AblateSidecarBinding* ablate = parameters.model.ablate();
    if (ablate == nullptr || !ablate->sidecar.gate || (!parameters.ablate && !parameters.model.options().dynamic_lora) ||
        !gate_probe_) {
        throw std::logic_error("--dynamic-ablation needs a gated --ablate sidecar and its probe");
    }
    const ablate::Gate& gate = *ablate->sidecar.gate;
    const auto& text         = parameters.model.config().text;
    if (gate.direction.size() != gate.layers.size() * static_cast<std::size_t>(text.hidden_size) ||
        gate.weights.size() != gate.layers.size() ||
        std::any_of(gate.layers.begin(), gate.layers.end(), [&](std::uint32_t l) { return l >= text.stored_layers(); })) {
        throw std::logic_error("--dynamic-ablation's gate does not match the model");
    }
    gate_ = &gate;
    gate_probe_host_.emplace(gate_probe_->bytes());
    gate_probe_columns_.reserve(kGateProbeColumns);
    gate_probe_rows_.assign(gate.layers.size(), 0);
    // With a loop adapter a core layer's is its last pass's output, as a drafter's taps read it (LoopStep::tap).
    gate_taps_.clear();
    for (const std::uint32_t layer : gate.layers) { gate_taps_.push_back(text.visit_of(layer)); }
}

std::vector<ablate::GateTurn> ProgramImpl::gate_turns(const PreparedPromptData& prompt) const {
    std::vector<ablate::TurnMedia> media;
    if (!prompt.vision_items.empty()) {
        for (const VisionTokenRange& r : vision_ranges(prompt)) { media.push_back({r.begin, r.key}); }
    }
    std::vector<ablate::GateTurn> out;
    for (const ablate::UserTurnEnd& turn :
         ablate::user_turn_ends(std::span<const TokenId>(prompt.token_ids), gate_tokens_, media,
                                [](std::uint64_t cumulative, std::uint64_t key) { return accumulate_vision(cumulative, key); })) {
        out.push_back({turn.position, prompt_loop_key(prompt, turn.key)}); // the probe reads the request's own depth (loop_passes)
    }
    return out;
}

std::shared_ptr<const PreparedPromptData> ProgramImpl::cut_prompt(const PreparedPromptData& prompt) {
    auto out          = std::make_shared<PreparedPromptData>(prompt);
    out->ablation_cut = true;
    prompt_block_keys(*out, out->block_hashes, out->block_extras);
    return out;
}

void ProgramImpl::ablation_plan(RequestBasePlanImpl& base, const runtime::ResolvedExecutionOptions& options) {
    base.ablation = ablate::RequestGate{};
    // Raw tokens and the Engine's next-turn history pass run stock (the gate reads templated prompts only).
    if (gate_ == nullptr || options.background || !options.templated_thinking) { return; }
    if (gate_tokens_.open < 0 || gate_tokens_.user < 0 || gate_tokens_.end < 0) {
        throw std::logic_error("--dynamic-ablation's Program has no chat template tokens (Program::set_turn_tokens)");
    }
    base.ablation = ablate::plan_request_gate(gate_turns(*base.prompt), *options.templated_thinking, *gate_, gate_table_);
    if (base.ablation.cut()) { base.prompt = cut_prompt(*base.prompt); }
}

std::shared_ptr<const RequestBasePlanImpl> ProgramImpl::keyed_base(
    std::shared_ptr<const RequestBasePlanImpl> base, const ResumeState* resume) noexcept {
    if (resume != nullptr && resume->impl_ && resume->impl_->control.base) { return resume->impl_->control.base; }
    return base;
}

const ablate::RequestGate& ProgramImpl::keyed_gate(const RequestBasePlanImpl& plan, const ResumeState* resume) noexcept {
    return resume != nullptr && resume->impl_ ? resume->impl_->control.ablation : plan.ablation;
}

std::optional<std::uint32_t> ProgramImpl::ablation_probe(const RequestControl& request, std::uint32_t begin,
                                                         std::uint32_t end) {
    gate_probe_columns_.clear();
    const ablate::RequestGate& g = request.ablation;
    if (gate_ == nullptr || !g.undecided()) { return std::nullopt; }
    if (g.turns[g.first].position < begin) {
        throw std::logic_error("Qwen3.5: a prompt pass starts past a user message's end the gate has not read");
    }
    for (std::size_t t = g.first; t < g.turns.size() && g.turns[t].position < end; ++t) {
        if (gate_probe_columns_.size() == static_cast<std::size_t>(kGateProbeColumns)) {
            // The pass ends after the kGateProbeColumns-th end: the rest are the next pass's.
            if (++gate_split_passes_ == 1) {
                diagnostic("--dynamic-ablation: a prompt pass held more than " + std::to_string(kGateProbeColumns) +
                               " user messages' ends; it ends after the " + std::to_string(kGateProbeColumns) +
                               "th (its prompt's passes, and on the default route its bits, then differ from a run "
                               "without the option)",
                           DiagnosticLevel::Warning);
            }
            return g.turns[t - 1].position + 1U;
        }
        gate_probe_columns_.push_back(static_cast<std::int32_t>(g.turns[t].position - begin));
    }
    return std::nullopt;
}

bool ProgramImpl::ablation_read(RequestControl& request, std::size_t n) {
    if (n == 0) { return false; }
    const std::size_t H = static_cast<std::size_t>(parameters.model.config().text.hidden_size);
    const std::size_t G = gate_->layers.size();
    if (std::any_of(gate_probe_rows_.begin(), gate_probe_rows_.end(), [](std::uint8_t r) { return r != 1; })) {
        throw std::logic_error("Qwen3.5: the gate probe's layers were not captured once each");
    }
    CUDA_CHECK(cudaMemcpyAsync(gate_probe_host_->data(), gate_probe_->data, 2 * H * G * n, cudaMemcpyDeviceToHost,
                               device.stream));
    device.synchronize();
    // A stalled or faulted expert call left wrong output: no decision is read from it.
    if (offload) { offload->engine().check_error(parameters.model.info().name); }
    ablate::RequestGate& g = request.ablation;
    const auto* all        = static_cast<const std::uint16_t*>(gate_probe_host_->data());
    for (std::size_t c = 0; c < n && g.undecided(); ++c) {
        const double score = ablate::gate_score(*gate_, all + c * G * H, static_cast<std::uint32_t>(H));
        if (!ablate::record_gate_score(g, score, *gate_, gate_table_)) {
            diagnostic("--dynamic-ablation read a non-finite gate score; the turn counts as below the threshold",
                       DiagnosticLevel::Warning);
        }
    }
    return g.cut();
}

void ProgramImpl::ablation_restart(std::uint32_t lane, RequestControl& request, std::uint32_t pass_end) {
    if (!request.base || !request.base->prompt || !request.prefill || !request.ablation.cut()) {
        throw std::logic_error("Qwen3.5: a gate probe cut a lane that is not a stock prompt pass");
    }
    // The aborted pass advanced the lane's state past its cursor: nothing of it is published on any path (a pause, an
    // abort before the pause, a recovery). Its resume binds a new hybrid lane state.
    if (hybrid_ && lane < max_concurrency) { hybrid_lanes_[lane].publish = false; }
    auto plan       = std::make_shared<RequestBasePlanImpl>(*request.base);
    plan->prompt    = cut_prompt(*plan->prompt);
    plan->ablation  = request.ablation;
    request.base    = std::move(plan);
    request.prefill->prompt = *request.base->prompt;
    // The positions the stock pass computed past its reused prefix, the probing pass's among them.
    request.ablation.stock_tokens = pass_end - std::min(pass_end, request.prefill->base);
    request.ablation_restart      = true;
}

void ProgramImpl::write_ablation_lane(const SequenceState& state, bool cut) {
    if (io.ablate_lane_on.data == nullptr) { return; }
    const std::int32_t row = text_kv_addresses->bound_row(state.kv->text);
    if (row < 0 || row >= io.ablate_lane_on.ne[0]) {
        throw std::logic_error("a lane's KV table row has no --dynamic-ablation byte");
    }
    // The host value outlives the copy (a member per row).
    std::uint8_t& byte = ablate_lane_host_.at(static_cast<std::size_t>(row));
    byte               = cut ? 1U : 0U;
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(io.ablate_lane_on.data) + row, &byte, 1,
                               cudaMemcpyHostToDevice, device.stream));
}

execution::AblateCutCall ProgramImpl::prompt_cut_call(std::uint32_t lane) const noexcept {
    if (io.ablate_lane_on.data == nullptr) { return execution::AblateCutCall::Lanes; }
    return requests[lane].ablation.cut() ? execution::AblateCutCall::All : execution::AblateCutCall::None;
}

std::optional<AblationGateDecision> ProgramImpl::ablation_decision(const RequestControl& request) const {
    if (gate_ == nullptr) { return std::nullopt; }
    return ablate::gate_decision(request.ablation, *gate_);
}

std::vector<std::byte> ProgramImpl::ablation_scores() const {
    return gate_ == nullptr ? std::vector<std::byte>{} : ablate::save_gate_scores(*gate_, gate_table_);
}

void ProgramImpl::take_ablation_scores(std::span<const std::byte> bytes) noexcept {
    if (gate_ != nullptr) { (void)ablate::load_gate_scores(*gate_, bytes, gate_table_); }
}

} // namespace infernix::models::qwen3_5::detail
