// --dynamic-ablation on for Qwen4-35B-A3B and Qwen3.8-Flash-Next (docs/ablate.md#dynamic-ablation; design
// qwen4_35b_a3b-design.md §15A.2): the port of Inkling 2's per-request gate onto this Program.
//
// Every request starts on the stock model. Its prompt's user messages end at the <|im_end|> closing each
// <|im_start|>user message (the segment encoder's control tokens, never data). A tool result is not one: the 35B's
// template renders it as role `tool`, Flash-Next's as a user message of <tool_response> blocks, which the scan skips
// (models/ablate/turns.h); an assistant prefill or answer opener is not one either. The stock prefill probes the turns the decision table does
// not know, in order, inside whatever prompt call holds them (ForwardBatch::hidden_columns: layer l + 1's mixer input,
// the row /v1/score's hidden_states returns, row 39 the last layer's MoE input), so the call plan, and with it every
// stock column's bits, is the one the request runs without the option. After such a call the stream is synchronized
// once and the turns' scores are read (ablate::gate_score); the first at or above the form's threshold cuts the
// request: its lane's byte goes on, its keys become the cut's (ablate::cut_extras) and its prompt is prefilled again
// from the deepest cut state the prefix cache holds (ablation_restart). Nothing is sampled before the decision.
//
// One set of decode graphs serves cut and stock lanes: the Forward's cut injects read one byte a lane
// (ops::DirectionCut::lane_on) and a stock column gets the plain inject's bits. Prompt calls run the plain kernels for a
// stock lane and the sidecar's cuts for a cut one (Forward::cut_call_for).

#include "models/qwen4/program/program_impl.h"

#include "models/qwen3_5/program/prefix/block_keys.h"
#include "models/ablate/turns.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::qwen4::detail {

namespace pc = runtime::prefix_cache;

void ProgramImpl::init_ablation(std::uint64_t& allocated) {
    if (options_.ablation_gate == nullptr) { return; }
    // A causal scoring Program under the option scores every window on the stock model: its lane bytes stay 0, so
    // every prompt call runs the plain injects (Forward::cut_call_for), and no request is gated.
    if (options_.causal_scoring) {
        allocate(gate_lanes_, plan_.gate_lanes, allocated);
        gate_lanes_.fill(0);
        gate_lanes_host_.assign(options_.max_concurrency, 0);
        return;
    }
    gate_ = options_.ablation_gate;
    if (c_.lossless || options_.gate_open_token < 0 || options_.gate_user_token < 0 || options_.gate_end_token < 0) {
        throw std::logic_error("Qwen4: --dynamic-ablation needs a generation Program off the lossless route and the "
                               "chat template's message tokens");
    }
    if (!parameters_.ablate || gate_->direction.size() != gate_->layers.size() * c_.hidden_size ||
        gate_->weights.size() != gate_->layers.size() ||
        std::any_of(gate_->layers.begin(), gate_->layers.end(), [&](std::uint32_t l) { return l >= c_.stored_layers(); })) {
        throw std::logic_error("Qwen4: --dynamic-ablation's gate does not match the model");
    }
    allocate(gate_lanes_, plan_.gate_lanes, allocated);
    gate_lanes_.fill(0);
    gate_lanes_host_.assign(options_.max_concurrency, 0);
    allocate(gate_probe_, plan_.gate_probe, allocated);
    gate_probe_host_ = PinnedHostBuffer(plan_.gate_probe);
}

std::vector<GateTurn> ProgramImpl::gate_turns(const qwen3_5::PreparedPromptData& prompt) const {
    std::vector<ablate::TurnMedia> media;
    if (!prompt.vision_items.empty()) {
        for (const qwen3_5::detail::VisionTokenRange& r : qwen3_5::detail::vision_ranges(prompt)) {
            media.push_back({r.begin, r.key});
        }
    }
    const ablate::TurnTokens tokens{.open = options_.gate_open_token,
                                    .user = options_.gate_user_token,
                                    .end  = options_.gate_end_token,
                                    .tool = options_.gate_tool_token};
    std::vector<GateTurn> out;
    for (const ablate::UserTurnEnd& turn :
         ablate::user_turn_ends(std::span<const TokenId>(prompt.token_ids), tokens, media,
                        [](std::uint64_t cumulative, std::uint64_t key) { return qwen3_5::detail::accumulate_vision(cumulative, key); })) {
        out.push_back({turn.position, turn.key});
    }
    return out;
}

std::optional<std::uint32_t> ProgramImpl::last_user_end(const qwen3_5::PreparedPromptData& prompt) const {
    if (options_.gate_open_token < 0) { return std::nullopt; }
    const std::vector<GateTurn> turns = gate_turns(prompt);
    return turns.empty() ? std::nullopt : std::optional<std::uint32_t>(turns.back().position);
}

void ProgramImpl::ablation_plan(BasePlanImpl& base, const qwen3_5::PreparedPromptData& prompt,
                                const runtime::ResolvedExecutionOptions& options) {
    AblationGate& g = base.ablation;
    g               = AblationGate{};
    // Raw tokens and the Engine's next-turn history pass run stock (the gate reads templated prompts only).
    if (gate_ == nullptr || options.background || !options.templated_thinking) { return; }
    g.thinking = *options.templated_thinking;
    g.turns    = gate_turns(prompt);
    if (g.turns.empty()) { return; }
    // The deepest turn the table knows gives the highest score through it; the turns past it are probed.
    for (std::size_t t = g.turns.size(); t > 0; --t) {
        if (const std::optional<double> score = gate_table_.find(g.turns[t - 1].key)) {
            g.max   = *score;
            g.first = t;
            break;
        }
    }
    const double threshold = gate_->threshold(g.thinking);
    if (g.first > 0 && g.max >= threshold) {
        g.state = AblationGate::State::Cut;
        for (std::size_t t = 0; t < g.first && !g.trigger; ++t) {
            const std::optional<double> score = gate_table_.find(g.turns[t].key);
            if (score && *score >= threshold) { g.trigger = static_cast<std::uint32_t>(t); }
        }
        g.cut_prompt = cut_prompt(prompt);
        return;
    }
    g.state = g.first == g.turns.size() ? AblationGate::State::Stock : AblationGate::State::Undecided;
}

std::shared_ptr<const qwen3_5::PreparedPromptData> ProgramImpl::cut_prompt(const qwen3_5::PreparedPromptData& prompt) const {
    auto out          = std::make_shared<qwen3_5::PreparedPromptData>(prompt);
    out->block_extras = ablate::cut_extras(prompt.block_extras, prompt.token_ids.size());
    out->block_hashes = pc::block_lookup_hashes(out->token_ids, out->block_extras);
    return out;
}

const qwen3_5::PreparedPromptData& ProgramImpl::keyed_prompt(const BasePlanImpl& base, ResumeStateImpl* resume) {
    const AblationGate& g = resume != nullptr && resume->ablation.state != AblationGate::State::Off ? resume->ablation
                                                                                                      : base.ablation;
    if (g.cut()) {
        if (g.cut_prompt == nullptr) { throw std::logic_error("Qwen4: a cut request carries no cut keys"); }
        return *g.cut_prompt;
    }
    return qwen3_5::PreparedPromptAccess::view(*base.prompt);
}

std::uint64_t ProgramImpl::ablation_trailing_extra(const qwen3_5::PreparedPromptData& prompt, bool cut) {
    const std::uint64_t extra = prefix_trailing_extra(prompt);
    return cut ? ablate::cut_extra(extra) : extra;
}

void ProgramImpl::set_lane_cut(std::uint32_t index, bool cut) {
    if (gate_ == nullptr) { return; }
    gate_lanes_host_[index] = cut ? 1 : 0;
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint8_t*>(gate_lanes_.p) + index, cut ? 1 : 0, 1, device_.stream));
}

void ProgramImpl::ablation_bind(Lane& lane, std::uint32_t index, const BasePlanImpl& base, const ResumeStateImpl* resume) {
    lane.ablation_base.reset();
    lane.ablation = resume != nullptr && resume->ablation.state != AblationGate::State::Off ? resume->ablation
                                                                                           : base.ablation;
    lane.ablation.recut_below = 0; // a resume's rebuild is no cut pass's recomputation
    if (gate_ == nullptr) { return; }
    auto plan      = std::make_shared<BasePlanImpl>(base);
    plan->ablation = lane.ablation;
    lane.ablation_base = std::move(plan);
    set_lane_cut(index, lane.ablation.cut());
}

bool ProgramImpl::ablation_source_allowed(const AblationGate& g, std::uint32_t frontier) noexcept {
    if (g.cut() && frontier < pc::kBlockTokens) { return false; }
    const std::optional<std::uint32_t> limit = g.limit();
    return !limit || frontier <= *limit;
}

bool ProgramImpl::ablation_pending_in(const Lane& lane, std::uint32_t begin, std::uint32_t end) noexcept {
    return ablation_pending_count(lane, begin, end) != 0;
}

std::size_t ProgramImpl::ablation_pending_count(const Lane& lane, std::uint32_t begin, std::uint32_t end) noexcept {
    const AblationGate& g = lane.ablation;
    if (!g.undecided()) { return 0; }
    std::size_t n = 0;
    for (std::size_t t = g.first; t < g.turns.size(); ++t) {
        n += g.turns[t].position >= begin && g.turns[t].position < end ? 1U : 0U;
    }
    return n;
}

std::size_t ProgramImpl::ablation_probe(const Lane& lane, std::int32_t begin, std::int32_t width) {
    gate_probe_columns_.clear();
    const AblationGate& g = lane.ablation;
    if (gate_ == nullptr || !g.undecided()) { return 0; }
    const auto b = static_cast<std::uint32_t>(begin), e = static_cast<std::uint32_t>(begin + width);
    if (g.turns[g.first].position < b) {
        throw std::logic_error("Qwen4: a prompt call starts past a user message's end the gate has not read");
    }
    for (std::size_t t = g.first; t < g.turns.size() && g.turns[t].position < e; ++t) {
        if (gate_probe_columns_.size() == static_cast<std::size_t>(kGateProbeColumns)) {
            gate_probe_columns_.clear();
            throw std::logic_error("Qwen4: a prompt call holds more unread user messages' ends than the gate probe "
                                   "reads (ablation_fit_call did not end it)");
        }
        gate_probe_columns_.push_back(static_cast<std::int32_t>(g.turns[t].position - b));
    }
    return gate_probe_columns_.size();
}

void ProgramImpl::ablation_fit_call(Lane& lane) {
    const AblationGate& g = lane.ablation;
    if (gate_ == nullptr || !g.undecided() || lane.next_call >= lane.calls.size()) { return; }
    const std::uint32_t end = lane.calls[lane.next_call];
    std::size_t pending     = 0;
    for (std::size_t t = g.first; t < g.turns.size() && g.turns[t].position < end; ++t) {
        if (++pending > static_cast<std::size_t>(kGateProbeColumns)) {
            // The call ends after the kGateProbeColumns-th: the rest are the next call's.
            const std::uint32_t cut = g.turns[t - 1].position + 1;
            lane.calls.insert(lane.calls.begin() + static_cast<std::ptrdiff_t>(lane.next_call), cut);
            ++gate_split_calls_;
            if (gate_split_calls_ == 1) {
                diagnostic("--dynamic-ablation: a prompt call held more than " + std::to_string(kGateProbeColumns) +
                               " user messages' ends; it ends after the " + std::to_string(kGateProbeColumns) +
                               "th (its prompt's call plan, and on the default route its bits, then differ from a run "
                               "without the option)",
                           DiagnosticLevel::Warning);
            }
            return;
        }
    }
}

void ProgramImpl::ablation_arm(execution::ForwardBatch& batch) {
    if (gate_probe_columns_.empty()) { return; }
    // A row a stored layer: with a loop adapter a core layer's is its last pass's output (Forward::capture_hidden).
    const auto L = static_cast<std::int32_t>(c_.stored_layers());
    gate_probe_rows_.assign(c_.stored_layers(), 0);
    batch.hidden_out     = Tensor(gate_probe_.p, DType::BF16,
                                  {static_cast<std::int32_t>(c_.hidden_size), L * static_cast<std::int32_t>(gate_probe_columns_.size())});
    batch.hidden_columns = gate_probe_columns_;
    batch.hidden_rows    = &gate_probe_rows_;
}

bool ProgramImpl::ablation_decide(Lane& lane, std::uint32_t index) {
    (void)index;
    const std::size_t n = gate_probe_columns_.size();
    if (n == 0) { return false; }
    gate_probe_columns_.clear();
    if (std::any_of(gate_probe_rows_.begin(), gate_probe_rows_.end(), [](std::uint8_t r) { return r != 1; })) {
        throw std::logic_error("Qwen4: the gate probe's rows were not captured once per layer");
    }
    return ablation_read(lane, n);
}

bool ProgramImpl::ablation_read(Lane& lane, std::size_t n) {
    const std::size_t H = c_.hidden_size, L = c_.stored_layers();
    CUDA_CHECK(cudaMemcpyAsync(gate_probe_host_.data(), gate_probe_.p, 2 * H * L * n, cudaMemcpyDeviceToHost,
                               device_.stream));
    {
        const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
        device_.synchronize();
    }
    // A stalled or faulted call left wrong output: no decision is read from it.
    check_device_error();
    AblationGate& g            = lane.ablation;
    const auto* all            = static_cast<const std::uint16_t*>(gate_probe_host_.data());
    const double threshold     = gate_->threshold(g.thinking);
    std::vector<std::uint16_t> rows(gate_->layers.size() * H);
    for (std::size_t c = 0; c < n && g.state == AblationGate::State::Undecided; ++c) {
        for (std::size_t i = 0; i < gate_->layers.size(); ++i) {
            std::memcpy(rows.data() + i * H, all + (c * L + gate_->layers[i]) * H, 2 * H);
        }
        const double score  = ablate::gate_score(*gate_, rows.data(), static_cast<std::uint32_t>(H));
        const GateTurn turn = g.turns[g.first];
        const std::size_t t = g.first++;
        // A turn's score is a function of the prompt's tokens through it, and so is the highest of the turns': the
        // table keeps that (a non-finite hidden state adds nothing and never reaches a threshold).
        if (std::isfinite(score)) {
            g.max = std::max(g.max, score);
            gate_table_.put(turn.key, g.max);
        } else {
            diagnostic("--dynamic-ablation read a non-finite gate score; the turn counts as below the threshold",
                       DiagnosticLevel::Warning);
        }
        if (g.max >= threshold) {
            g.state   = AblationGate::State::Cut; // one turn's is enough: the conversation stays cut
            g.trigger = static_cast<std::uint32_t>(t);
        } else if (g.first == g.turns.size()) {
            g.state = AblationGate::State::Stock;
        }
    }
    return g.cut();
}

std::uint32_t ProgramImpl::ablation_restart(Lane& lane, std::uint32_t index) {
    if (lane.ablation_base == nullptr || lane.replay || walk_.active) {
        throw std::logic_error("Qwen4: a gate probe cut a lane that is not a stock prompt pass");
    }
    const BasePlanImpl& stock = *lane.ablation_base;
    const auto& data          = qwen3_5::PreparedPromptAccess::view(*stock.prompt);
    lane.ablation.cut_prompt  = cut_prompt(data);
    auto plan                 = std::make_shared<BasePlanImpl>(stock);
    plan->ablation            = lane.ablation;
    lane.ablation_base        = plan;
    const qwen3_5::PreparedPromptData& keyed = *lane.ablation.cut_prompt;
    // The Engine was told of the positions before the probing call (its progress is this unit's, which reports none);
    // the stock pass computed through the probing call.
    const std::uint32_t told   = lane.counted_tokens;
    const std::uint32_t reused = lane.begin.reused_prompt_tokens;
    lane.ablation.stock_tokens = lane.state_tokens - std::min(lane.state_tokens, reused);
    set_lane_cut(index, true);
    // The cut pass starts as a binding would: its MTP cells, ring and state come from its source.
    lane.state_tokens    = 0;
    lane.mtp_cells       = 0;
    lane.mtp_live        = mtp_;
    lane.dflash_frontier = 0;
    lane.next_call       = 0;
    clear_prompt_uses(lane);
    if (prefix_) {
        const bool reuse = lane.prefix.reuse;
        // The stock pass's pins and pages go; its published blocks and captures stay the cache's (stock state).
        prefix_release(lane);
        lane.pages.clear();
        lane.reservation.reset();
        lane.prefix.reuse          = reuse;
        lane.prefix.hashes         = keyed.block_hashes;
        lane.prefix.extras         = keyed.block_extras;
        lane.prefix.trailing_extra = ablation_trailing_extra(data, true);
        lane.prefix.hints          = data.tap_hints.hints;
        lane.prefix.exclusions     = prefix_exclusions(data);
        const std::uint32_t pages  = binding_pages(*plan, lane.prompt_tokens);
        std::optional<PrefixSelection> selection;
        // A throw from here on (out of device memory taking pages or at a restore copy, a failed activation) gives
        // back what the restart took, as a binding's does: the selection's pins before its activation, the cache once
        // an activation began (abandon_binding). The lane is released with them; the Engine's recovery fails its request.
        BindingStage stage = BindingStage::Taking;
        const BindingFailureGuard guard(*this, index, selection, stage);
        if (reuse) { selection = prefix_select(keyed, *plan, index, nullptr); } // a lane's selection reads no SSD
        if (!selection || !selection->snapshot) { selection = prefix_root(keyed, *plan); }
        prefix_pin(*selection);
        stage = BindingStage::Pinned;
        if (testing::take_ablation_restart_fault()) {
            throw DeviceMemoryExhausted("out of device memory (testing::set_ablation_restart_fault)");
        }
        const auto take = [&](std::uint32_t need) {
            pc_make_room(need);
            if (pool_->available_pages() < need) { (void)grow_kv(need); }
            while (pool_->available_pages() < need && prefix_->settle_oldest_transfer()) { pc_make_room(need); }
            return pool_->reserve(need);
        };
        std::optional<DeviceKVPageReservation> reservation = take(selection->need);
        std::uint32_t total = pages;
        if (!reservation && selection->snapshot) {
            prefix_unpin(*selection);
            stage     = BindingStage::Taking;
            selection = prefix_root(keyed, *plan);
            prefix_pin(*selection);
            stage       = BindingStage::Pinned;
            reservation = take(selection->need);
        }
        if (!reservation) {
            // A root start on what the pool holds now: the next prompt unit grows the lane (reserve_units), and the
            // Engine reclaims or pauses for it as for any growth.
            total       = std::min(pool_->available_pages(), selection->need);
            reservation = pool_->reserve(total);
            if (!reservation) { throw std::logic_error("Qwen4: the KV pool refused pages it reported available"); }
        }
        const std::uint64_t restored = prefix_->counters().host_restore_bytes;
        stage                        = BindingStage::Activating;
        prefix_activate(lane, index, *selection, *reservation, total, false);
        stage = BindingStage::Activated;
        // What the cut pass resumed from, as a binding records it (prefix_release zeroed the stock pass's): the
        // request's cache_created_prompt_tokens counts from it.
        lane.prefix.cached_tokens  = selection->cached_tokens;
        lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
        lane.prefix.reused         = selection->frontier;
        lane.reservation = std::move(*reservation);
        lane.calls       = selection->plan.ends;
        // No snapshot inside the prompt's first block: its key is its tokens alone, which a stock request reads.
        std::erase_if(lane.prefix.taps, [](const pc::PlannedTap& tap) { return tap.position < pc::kBlockTokens; });
    } else {
        reset_slot(index);
        lane.calls = plan_prefill(data, 0, {}, false).ends;
    }
    lane.counted_tokens       = std::max(lane.state_tokens, reused);
    lane.ablation.recut_below = lane.counted_tokens;
    ++revision_;
    return told > lane.counted_tokens ? told - lane.counted_tokens : 0U;
}

std::uint32_t ProgramImpl::ablation_recut(Lane& lane, std::int32_t begin, std::int32_t width) {
    if (!lane.ablation.cut() || lane.replay || width <= 0) { return 0; }
    lane.ablation.cut_tokens += static_cast<std::uint32_t>(width);
    const auto b = static_cast<std::uint32_t>(begin), e = static_cast<std::uint32_t>(begin + width);
    const std::uint32_t below = std::min(e, lane.ablation.recut_below);
    return below > b ? below - b : 0U;
}

std::optional<AblationGateDecision> ProgramImpl::ablation_decision(const Lane& lane) const {
    const AblationGate& g = lane.ablation;
    if (gate_ == nullptr || (g.state != AblationGate::State::Cut && g.state != AblationGate::State::Stock)) {
        return std::nullopt;
    }
    return AblationGateDecision{.score = std::isfinite(g.max) ? g.max : std::numeric_limits<double>::quiet_NaN(),
                                .threshold            = gate_->threshold(g.thinking),
                                .cut                  = g.cut(),
                                .cut_prefill_tokens   = g.cut() ? g.cut_tokens : 0U,
                                .stock_prefill_tokens = g.cut() ? g.stock_tokens : 0U,
                                .turn                 = g.cut() ? g.trigger : std::nullopt};
}

std::vector<std::byte> ProgramImpl::ablation_scores() const {
    return gate_ == nullptr ? std::vector<std::byte>{} : ablate::save_gate_scores(*gate_, gate_table_);
}

void ProgramImpl::take_ablation_scores(std::span<const std::byte> bytes) noexcept {
    if (gate_ != nullptr) { (void)ablate::load_gate_scores(*gate_, bytes, gate_table_); }
}

} // namespace infernix::models::qwen4::detail
