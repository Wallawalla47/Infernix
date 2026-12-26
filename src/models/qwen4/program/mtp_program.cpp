// The MTP drafter (design 11.2): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"
#include "core/gpu_steps.h"
#include "core/pinned_upload.h"

#include <array>

namespace infernix::models::qwen4::detail {

void ProgramImpl::allocate_mtp(std::int32_t lanes, std::uint64_t& allocated) {
    const std::size_t column = plan_.mtp_column_bytes;
    mtp_columns_ = plan_.mtp_columns;
    allocate(mtp_residuals_, column * lanes * max_width_, allocated);
    allocate(mtp_saved_, column * lanes, allocated);
    allocate(mtp_chain_, column * lanes, allocated);
    allocate(mtp_records_, 2ULL * di_ * max_width_ * lanes, allocated);
    mtp_saved_.fill(0);
    std::vector<float> ones(static_cast<std::size_t>(c_.hc.streams) * mtp_columns_, 1.0F);
    allocate(mtp_ones_, plan_.mtp_ones, allocated);
    mtp_ones_.copy_from_host(ones.data(), ones.size() * sizeof(float));
    mtp_io_ = plan_.mtp_io;
    allocate(mtp_device_, 4ULL * mtp_io_.words, allocated);
    mtp_host_ = PinnedHostBuffer(4ULL * mtp_io_.words);
    for (auto& d : mtp_drafts_) { d.assign(static_cast<std::size_t>(mtp_k_), 0); }
    mtp_catch_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
    mtp_draft_graphs_.resize(static_cast<std::size_t>(lanes) * mtp_k_);
    mtp_gated_graphs_.resize(static_cast<std::size_t>(mtp_k_));
    if (sampled_drafts_) { mtp_sampled_graphs_.resize(static_cast<std::size_t>(lanes) * mtp_k_); }
}

void ProgramImpl::create_drafter_pool(execution::ForwardExperts& experts, std::uint64_t& allocated) {
    const auto& m        = *parameters_.mtp;
    const Config& config = parameters_.model.config();
    const std::int32_t E = dim(c_.moe.experts), I = dim(c_.moe.intermediate), H = dim(c_.hidden_size);
    const auto slots     = dim(config.mtp_expert_slots);
    if (runtime::expert_offload::DrafterExpertPool::expert_bytes(m.experts_gate_up, m.experts_down, I, H) != config.mtp_expert_bytes) {
        throw std::logic_error("Qwen4: the drafter's bound experts differ from the drafter pool's plan");
    }
    allocate(drafter_pool_memory_, plan_.drafter_pool, allocated);
    drafter_pool_ = std::make_unique<runtime::expert_offload::DrafterExpertPool>(m.experts_gate_up, m.experts_down, E, I, H, slots,
                                                        drafter_pool_memory_.p, plan_.drafter_pool, device_.stream);
    experts.drafter_slots   = slots;
    experts.drafter_gate_up = drafter_pool_->gate_up();
    experts.drafter_down    = drafter_pool_->down();
    experts.drafter_slot_of = drafter_pool_->slot_of();
    experts.drafter_demand  = drafter_pool_->demand();
    drafter_reported_       = Clock::now();
    diagnostic("MTP drafter pool: " + std::to_string(slots) + " of its " + std::to_string(E) +
                   " routed experts in a VRAM pool (" + std::to_string(plan_.drafter_pool >> 20) +
                   " MiB), the rest pinned in RAM; draft steps route among the pooled experts",
               DiagnosticLevel::Debug);
}

void ProgramImpl::report_drafter_pool() {
    const auto now = Clock::now();
    if (now - drafter_reported_ < std::chrono::seconds(10)) { return; }
    drafter_reported_                    = now;
    const runtime::expert_offload::DrafterExpertPool::Stats& s = drafter_pool_->stats();
    if (s.picks == 0) { return; }
    char line[192];
    std::snprintf(line, sizeof(line), "MTP drafter pool: %.1f %% of %llu draft picks pooled, %llu swaps",
                  100.0 * static_cast<double>(s.picks - s.misses) / static_cast<double>(s.picks),
                  static_cast<unsigned long long>(s.picks), static_cast<unsigned long long>(s.swaps));
    diagnostic(line, DiagnosticLevel::Debug);
}

std::optional<execution::MtpChunk> ProgramImpl::stage_mtp_chunk(Lane& lane, std::uint32_t index, std::int32_t begin,
                                                       std::int32_t width) {
    if (!mtp_) { return std::nullopt; }
    const bool prepend = begin > 0 && lane.mtp_cells < static_cast<std::uint32_t>(begin);
    const bool known   = static_cast<std::int32_t>(lane.history.size()) > begin + width;
    const std::int32_t columns = known ? width : width - 1;
    const std::int32_t first   = prepend ? begin - 1 : begin;
    const std::int32_t cells   = (prepend ? 1 : 0) + columns;
    auto* ids   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mtp_ids);
    auto* cells_host = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mtp_cells);
    for (std::int32_t i = 0; i < cells; ++i) {
        cells_host[i] = first + i;
        ids[i]        = lane.history[static_cast<std::size_t>(first + i + 1)];
    }
    // Cell c takes the target's RoPE position of c (design §19.3.2), per sub-chunk.
    const std::int32_t subchunks = (cells + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns;
    stage_mtp_chunk_rope(lane.rope, static_cast<std::uint32_t>(first), cells, execution::kMtpChunkColumns,
                         static_cast<std::uint32_t>(r_), io_words(io_layout_.mtp_rope, 3ULL * cells),
                         io_words(io_layout_.mtp_block_rope, 3ULL * subchunks));
    lane.mtp_cells = static_cast<std::uint32_t>(begin + columns);
    lane.mtp_live  = true;
    auto* base = static_cast<std::byte*>(io_device_.p);
    execution::MtpChunk chunk;
    chunk.saved     = saved_column(index);
    chunk.prepend   = prepend;
    chunk.columns   = columns;
    // A one-token prompt has no cell yet (its only position is the pending cell).
    if (cells > 0) {
        chunk.ids              = Tensor(base + io_layout_.mtp_ids, DType::I32, {cells});
        chunk.positions        = Tensor(base + io_layout_.mtp_cells, DType::I32, {cells});
        chunk.rope_positions   = reinterpret_cast<std::int32_t*>(base + io_layout_.mtp_rope);
        chunk.block_start_rope = reinterpret_cast<std::int32_t*>(base + io_layout_.mtp_block_rope);
        chunk.vision           = stage_mtp_vision(lane, static_cast<std::uint32_t>(first), cells, subchunks);
    }
    return chunk;
}

std::int32_t ProgramImpl::draft_length_at(const Lane& lane, std::uint64_t round) const {
    const std::int32_t most = neural_k();
    // DFlash2 proposes its whole block; its length is chosen after the proposal (dflash2_auto_length).
    if (!options_.auto_draft_length || dflash2_) { return most; }
    std::int32_t best = 0;
    double best_score = 1.0;
    double reach = 1.0, tokens = 1.0;
    const double cost = width_cost();
    for (std::int32_t k = 1; k <= most; ++k) {
        reach *= lane.mtp_accept[static_cast<std::size_t>(k - 1)];
        tokens += reach;
        const double score = tokens / (1.0 + cost * k);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    if (round % kProbeInterval == 0) { best = std::min(best + 1, most); }
    return best;
}

void ProgramImpl::observe_round(Clock::time_point start, std::int32_t batch) {
    // A cycle that captured a CUDA graph (prepare_graph: a shape's first use, such as an n-gram copy's width past
    // the drafter's, capture_graph_set) holds its capture and instantiation, so it samples none of the estimates
    // below. A mean seeded by it stayed high: on Qwen4-35B-A3B Dense8 (2026-12-09, copy-heavy prompts) 16-column
    // copy rounds measured 9.8 ms after a first cycle of about 18.5 ms, but their EWMA read 13.9 ms after 8 cycles,
    // so the policy kept 7-draft copies and lost rounds to the drafter.
    // A call between the rounds (a prefill chunk, an admission, a pause, a finish, ...) or a capture interrupted the
    // cycle (interrupt_round): it measures nothing (RX-69).
    const bool interrupted = std::exchange(round_interrupted_, false);
    const double seconds   = std::chrono::duration<double>(start - last_round_start_).count();
    // The previous one-row round's cycle by its kind and columns (copy_choice).
    if (!interrupted && last_kind_ != CycleKind::None && batch == 1) { record_cycle(last_kind_, last_columns_, seconds); }
    // The previous rows round's cycle (rows_cost) when this round has as many rows: a drafted width, or a plain
    // round that proposed nothing. A plain cycle lost to a row change or an interruption brings its row count's
    // next plain probe earlier (PlainCycleProbe, RX-71).
    if (rows_last_ >= 2 && (rows_last_width_ > 1 || !rows_last_drafted_)) {
        if (!interrupted && batch == rows_last_) {
            record_rows_cycle(rows_last_, rows_last_width_, seconds);
        } else if (rows_last_width_ == 1) {
            rows_cycles_[static_cast<std::size_t>(rows_last_)].probe.lost();
        }
    }
    rows_last_ = 0;
    last_kind_    = CycleKind::None;
    last_columns_ = 0;
    if (last_round_steps_ >= 0 && batch == 1) {
        if (interrupted) {
            ++cost_cycles_interrupted_;
        } else if (round_cost_.observe(last_round_steps_, seconds)) {
            ++cost_cycles_taken_;
        } else {
            ++cost_cycles_gaps_;
        }
        if ((cost_cycles_taken_ + cost_cycles_gaps_ + cost_cycles_interrupted_) % kCycleReport == 0) {
            double a = 0.0, b = 0.0;
            char line[256];
            if (round_cost_.fit(a, b)) {
                std::snprintf(line, sizeof(line),
                              "MTP draft cost: %.3f rounds a draft (fit %.2f ms + %.2f ms a draft); one-row cycles "
                              "%llu taken, %llu gaps, %llu interrupted",
                              std::min(b / a, kCostMax), 1e3 * a, 1e3 * b,
                              static_cast<unsigned long long>(cost_cycles_taken_),
                              static_cast<unsigned long long>(cost_cycles_gaps_),
                              static_cast<unsigned long long>(cost_cycles_interrupted_));
            } else {
                std::snprintf(line, sizeof(line),
                              "MTP draft cost: the prior %.2f rounds a draft (no fit yet); one-row cycles %llu taken, "
                              "%llu gaps, %llu interrupted",
                              kWidthCost, static_cast<unsigned long long>(cost_cycles_taken_),
                              static_cast<unsigned long long>(cost_cycles_gaps_),
                              static_cast<unsigned long long>(cost_cycles_interrupted_));
            }
            diagnostic(line, DiagnosticLevel::Debug);
        }
    }
    last_round_start_ = start;
    last_round_steps_ = -1; // set by the round once its drafts are known
}

double ProgramImpl::cycle_seconds(CycleKind kind, std::int32_t columns) const noexcept {
    columns = std::clamp<std::int32_t>(columns, 1, static_cast<std::int32_t>(kCycleColumns) - 1);
    const double surcharge = kind == CycleKind::Tree || kind == CycleKind::NeuralTree ? 1.0 + kTreeRoundSurcharge : 1.0;
    if (cycle_measured(kind, columns)) { return cycle_at(kind, columns); }
    const auto nearest = [&](CycleKind k, std::int32_t& below, std::int32_t& above) {
        below = above = 0;
        for (std::int32_t c = 1; c < static_cast<std::int32_t>(kCycleColumns); ++c) {
            if (!cycle_measured(k, c)) { continue; }
            if (c <= columns) { below = c; }
            if (c >= columns && above == 0) { above = c; }
        }
    };
    std::int32_t below = 0, above = 0;
    nearest(kind, below, above);
    // A kernel change between the two measured columns: the nearer in kind is the one of this width's class, scaled by
    // the width model and held between the two. Offloaded experts keep the interpolation they were measured with: their cycles follow
    // the experts a round misses.
    if (options_.resident_experts && below > 0 && above > 0 && column_class(below) != column_class(above)) {
        const std::int32_t alike =
            column_class(columns) == column_class(below) ? below : column_class(columns) == column_class(above) ? above : 0;
        if (alike != 0) {
            const double low = cycle_at(kind, below), high = cycle_at(kind, above);
            return std::clamp(cycle_at(kind, alike) * width_model(columns) / width_model(alike), std::min(low, high),
                              std::max(low, high));
        }
    }
    if (below > 0 && above > 0) {
        const double t = static_cast<double>(columns - below) / static_cast<double>(above - below);
        return (1.0 - t) * cycle_at(kind, below) + t * cycle_at(kind, above);
    }
    const auto stand_ins = cycle_stand_ins(kind);
    for (const CycleKind k : stand_ins) {
        if (k != CycleKind::None && cycle_measured(k, columns)) { return cycle_at(k, columns) * surcharge; }
    }
    // Past a kind's widest measurement, its cycle grows by the steeper of its two widest measurements' slope and
    // the width model's (wider rounds leave the narrow expert kernels); below its narrowest, by the model.
    const auto scaled = [&](CycleKind k, std::int32_t at) {
        const double model = cycle_at(k, at) * width_model(columns) / width_model(at);
        if (columns <= at) { return model; }
        std::int32_t lower = 0;
        for (std::int32_t c = at - 1; c >= 1 && lower == 0; --c) {
            if (cycle_measured(k, c)) { lower = c; }
        }
        if (lower == 0) { return model; }
        const double slope = (cycle_at(k, at) - cycle_at(k, lower)) / static_cast<double>(at - lower);
        return std::max(model, cycle_at(k, at) + slope * static_cast<double>(columns - at));
    };
    if (below > 0 || above > 0) { return scaled(kind, below > 0 ? below : above); }
    for (const CycleKind k : stand_ins) {
        if (k == CycleKind::None) { continue; }
        nearest(k, below, above);
        if (below > 0 || above > 0) { return scaled(k, below > 0 ? below : above) * surcharge; }
    }
    return width_model(columns) * surcharge;
}

void ProgramImpl::record_cycle(CycleKind kind, std::int32_t columns, double seconds) {
    if (kind == CycleKind::None || columns < 1 || static_cast<std::size_t>(columns) >= kCycleColumns) { return; }
    // A cycle that held an idle gap or another call (a prefill chunk, an admission) is not a round's.
    if (any_cycle_measured() ? seconds > kCycleGapRatio * cycle_seconds(kind, columns) : seconds > kFirstCycleSeconds) {
        return;
    }
    CycleTimes& t = cycle_times_[static_cast<std::size_t>(kind)];
    auto& mean    = t.seconds[static_cast<std::size_t>(columns)];
    auto& n       = t.samples[static_cast<std::size_t>(columns)];
    mean          = n == 0 ? seconds : (1.0 - kTimeWeight) * mean + kTimeWeight * seconds;
    n             = std::min<std::uint32_t>(n + 1U, 1U << 30);
}

void ProgramImpl::observe_drafter_round(Lane& lane, double tokens, std::int32_t columns, bool copyable) {
    const auto ewma = [](double& mean, double x, std::uint64_t n) { mean = n == 0 ? x : (1.0 - kAcceptanceWeight) * mean + kAcceptanceWeight * x; };
    const auto width = static_cast<double>(columns);
    ewma(lane.drafter_tokens, tokens, lane.drafter_rounds);
    ewma(lane.drafter_columns, width, lane.drafter_rounds);
    ++lane.drafter_rounds;
    ewma(process_drafter_tokens_, tokens, process_drafter_rounds_);
    ewma(process_drafter_columns_, width, process_drafter_rounds_);
    ++process_drafter_rounds_;
    if (copyable) {
        ewma(lane.copyable_tokens, tokens, lane.copyable_rounds);
        ewma(lane.copyable_columns, width, lane.copyable_rounds);
        ++lane.copyable_rounds;
        ewma(process_copyable_tokens_, tokens, process_copyable_rounds_);
        ewma(process_copyable_columns_, width, process_copyable_rounds_);
        ++process_copyable_rounds_;
    }
}

std::int32_t ProgramImpl::copy_choice(const Lane& lane, int bucket, std::size_t available, std::int32_t drafter_extent) {
    if (available == 0 || bucket < 0) { return 0; }
    // The tree real test's coverage (ngram_tree_testing.h): every copy longer than the drafter's drafts, to a
    // two-path tree's depth, so a divergence falls inside some round's tree.
    if (testing::ngram_policy_override()) {
        const auto depth = static_cast<std::size_t>(std::max(1, chain_width_ / 2 - 1));
        return available > static_cast<std::size_t>(drafter_extent)
                   ? static_cast<std::int32_t>(std::min(available, depth))
                   : 0;
    }
    double alternative = 1.0 / cycle_seconds(CycleKind::Plain, 1);
    if (drafter_extent > 0) {
        double tokens = 0.0;
        std::int32_t columns = 1;
        // The drafter where a copy is available (its rounds there), else everywhere, else its acceptance model.
        if (lane.copyable_rounds > 0 || lane.drafter_rounds > 0) {
            const bool copyable = lane.copyable_rounds > 0;
            tokens  = copyable ? lane.copyable_tokens : lane.drafter_tokens;
            columns = std::clamp<std::int32_t>(
                static_cast<std::int32_t>(std::lround(copyable ? lane.copyable_columns : lane.drafter_columns)), 1,
                chain_width_);
        } else {
            double reach = 1.0;
            tokens       = 1.0;
            for (std::int32_t k = 0; k < drafter_extent; ++k) {
                reach *= lane.mtp_accept[static_cast<std::size_t>(k)];
                tokens += reach;
            }
            columns = 1 + drafter_extent;
        }
        alternative = tokens / cycle_seconds(CycleKind::Drafter, columns);
    }
    const double p = lane.ngram_accept[static_cast<std::size_t>(bucket)];
    double best      = 0.0;
    std::int32_t pick = 0;
    const auto most  = static_cast<std::int32_t>(std::min<std::size_t>(available, static_cast<std::size_t>(chain_width_ - 1)));
    for (std::int32_t e = 1; e <= most; ++e) {
        const double score = copy_tokens(p, e) / cycle_seconds(CycleKind::Copy, 1 + e);
        if (score > best) {
            best = score;
            pick = e;
        }
    }
    if (pick == 0 || best <= alternative * (1.0 + kCopyMargin)) { return 0; }
    // Probes, kProbeInterval rounds apart each: the drafter's round where a copy is available (its estimate
    // there stays current), and one draft more than the choice (the next width's cycle is measured).
    const std::uint64_t round = ++copy_policy_rounds_;
    if (drafter_extent > 0 && round % kProbeInterval == 0) { return 0; }
    if (round % kProbeInterval == kProbeInterval / 2) { pick = std::min(pick + 1, most); }
    return pick;
}

ProgramImpl::NeuralTreeShape ProgramImpl::neural_tree_choice(Lane& lane, std::int32_t extent) {
    if (extent < 1) { return {}; }
    const std::int32_t W     = extent + 1;
    const std::int32_t paths = std::min(plan_.neural_tree_paths, plan_.neural_tree_columns / W);
    if (paths < 2) { return {}; }
    const std::int32_t nodes = std::min(plan_.neural_tree_nodes, 1 + paths * extent);
    if (nodes < extent + 2) { return {}; }
    const NeuralTreeShape shape{paths, nodes};
    if (const testing::NeuralTreePolicy policy = testing::neural_tree_policy(); policy != testing::NeuralTreePolicy::Cost) {
        return policy == testing::NeuralTreePolicy::Always ? shape : NeuralTreeShape{};
    }
    const std::uint64_t offer = ++neural_tree_offers_;
    const double chain        = 1.0 / cycle_seconds(CycleKind::Drafter, W);
    const double tree         = lane.neural_tree_gain / cycle_seconds(CycleKind::NeuralTree, paths * W);
    if (tree > chain * (1.0 + kCopyMargin)) {
        neural_tree_probe_gap_  = kNeuralTreeProbeInterval;
        neural_tree_next_probe_ = offer + kNeuralTreeProbeInterval;
        return shape;
    }
    if (offer < neural_tree_next_probe_) { return {}; }
    neural_tree_probe_gap_  = std::min(2 * neural_tree_probe_gap_, kNeuralTreeProbeLimit);
    neural_tree_next_probe_ = offer + neural_tree_probe_gap_;
    return shape;
}

std::int32_t ProgramImpl::pair_draft_length_at(const Lane& a, const Lane& b, std::uint64_t round) const {
    if (!drafter_live(a) || !drafter_live(b)) { return 0; }
    const std::int32_t most = std::min(kPairMaxDrafts, neural_k());
    if (!options_.auto_draft_length || dflash2_) { return most; }
    std::int32_t best = 0;
    double best_score = 2.0;
    double reach_a = 1.0, reach_b = 1.0, tokens = 2.0;
    for (std::int32_t k = 1; k <= most; ++k) {
        reach_a *= a.mtp_accept[static_cast<std::size_t>(k - 1)];
        reach_b *= b.mtp_accept[static_cast<std::size_t>(k - 1)];
        tokens += reach_a + reach_b;
        const double score = tokens / (1.0 + kPairWidthCost * k);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    if (round % kProbeInterval == 0) { best = std::min(best + 1, most); }
    return best;
}

void ProgramImpl::mtp_draft(std::span<const std::uint32_t> lanes, std::int32_t steps,
                   const std::function<void()>& while_drafting) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    const std::size_t column = 2ULL * width_;
    mtp_sampled_round_       = false;
    bool any = false, unwritten = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        any |= lanes_[lanes[b]].mtp_live;
        unwritten |= lanes_[lanes[b]].mtp_live && lanes_[lanes[b]].mtp_cells < lanes_[lanes[b]].state_tokens;
    }
    // Without drafts (a gated or zero-length round) only unwritten pending cells need the drafter.
    if (!any || (steps == 0 && !unwritten)) { return; }
    const bool sampled = mtp_sampled(lanes);
    stage_mtp_draft(lanes, s);
    for (std::int32_t b = 0; b < batch; ++b) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(mtp_chain_.p) + column * b, saved_column(lanes[b]).data,
                                   column, cudaMemcpyDeviceToDevice, s));
    }
    if (unwritten) {
        // The pending cells' K/V (rewriting a written cell is idempotent).
        forward_->run_mtp({.residuals        = Tensor(mtp_chain_.p, DType::BF16, {width_, batch}),
                           .ids              = Tensor(mtp_device(mtp_io_.ids), DType::I32, {batch}),
                           .positions        = Tensor(mtp_device(mtp_io_.cells), DType::I32, {batch}),
                           .rope_positions   = Tensor(mtp_device(mtp_io_.rope_cells), DType::I32, {batch, 3}),
                           .block_start_rope = Tensor(mtp_device(mtp_io_.block_rope_cells), DType::I32, {batch, 3}),
                           .slots            = Tensor(mtp_device(mtp_io_.slots), DType::I32, {batch}),
                           .table_rows       = Tensor(mtp_device(mtp_io_.rows), DType::I32, {batch}),
                           .batch            = batch,
                           .width            = 1,
                           .kv_only          = true});
    }
    if (steps == 0) {
        // No synchronize here: the uploads above read mtp_host_, which is next written after the
        // round's synchronize.
        for (std::int32_t b = 0; b < batch; ++b) {
            Lane& lane = lanes_[lanes[b]];
            if (lane.mtp_live) { lane.mtp_cells = lane.state_tokens; }
        }
        return;
    }
    mtp_sampled_round_ = sampled;
    if (sampled) { stage_mtp_samplers(lanes, s); }
    run_mtp_draft_steps(batch, steps, sampled);
    // By the SMs, as every round's results: the one copy engine serves both directions in order, so a readback waited for the
    // promotions or the snapshot copy under way (IC-48).
    const std::array<PinnedResult, 2> drafted{
        PinnedResult{mtp_host(mtp_io_.drafts), mtp_device(mtp_io_.drafts), 4ULL * steps * batch},
        PinnedResult{mtp_host(mtp_io_.logprobs), mtp_device(mtp_io_.logprobs), 4ULL * steps * batch}};
    store_pinned_group(drafted, s);
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    wait_device();
    read_mtp_drafts(lanes, steps, unwritten, sampled);
}

void ProgramImpl::stage_mtp_draft(std::span<const std::uint32_t> lanes, cudaStream_t stream) {
    const auto batch = static_cast<std::int32_t>(lanes.size());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane = lanes_[lanes[b]];
        const std::int32_t cell  = static_cast<std::int32_t>(lane.state_tokens) - 1;
        const std::int32_t limit = mtp_last_cell(lane);
        mtp_host(mtp_io_.ids)[b] = lane.history.back();
        for (std::int32_t j = 0; j < mtp_k_; ++j) {
            const std::int32_t at = std::min(cell + j, limit);
            mtp_host(mtp_io_.cells)[j * batch + b] = at;
            const std::size_t step = 3ULL * static_cast<std::size_t>(batch) * j;
            stage_rope_value(rope_of(lane.rope, static_cast<std::uint32_t>(at)),
                             std::span<std::int32_t>(mtp_host(mtp_io_.rope_cells + step), 3ULL * batch), batch, b);
            stage_rope_value(block_start_rope(lane.rope, static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(r_)),
                             std::span<std::int32_t>(mtp_host(mtp_io_.block_rope_cells + step), 3ULL * batch), batch, b);
        }
        mtp_host(mtp_io_.slots)[b] = static_cast<std::int32_t>(lanes[b]);
        mtp_host(mtp_io_.rows)[b]  = static_cast<std::int32_t>(lanes[b]);
        mtp_cumulative_threshold_[static_cast<std::size_t>(b)] = lane.mtp_cumulative.threshold;
    }
    // The threshold the gated one-row graph compares with (read_mtp_drafts cuts with the same).
    std::memcpy(mtp_host(mtp_io_.cumulative), &mtp_cumulative_threshold_[0], sizeof(float));
    upload_pinned(mtp_device_.p, mtp_host_.data(), 4ULL * mtp_io_.drafts, stream);
}

void ProgramImpl::run_mtp_draft_steps(std::int32_t batch, std::int32_t steps, bool sampled) {
    const cudaStream_t s = device_.stream;
    const Tensor slot_tensor(mtp_device(mtp_io_.slots), DType::I32, {batch});
    const Tensor row_tensor(mtp_device(mtp_io_.rows), DType::I32, {batch});
    Tensor chain(mtp_chain_.p, DType::BF16, {width_, batch});
    Tensor anchors(mtp_device(mtp_io_.ids), DType::I32, {batch});
    const auto* samplers = reinterpret_cast<const ops::SamplingConfig*>(mtp_device(mtp_io_.configs));
    const auto draft_step = [&](std::int32_t j) {
        Tensor drafts(mtp_device(mtp_io_.drafts + static_cast<std::size_t>(j) * batch), DType::I32, {batch});
        const std::size_t step = 3ULL * static_cast<std::size_t>(batch) * j;
        // Sampled drafts: step j's top-rank scratch and proposal planes.
        const auto plane = [&](std::size_t offset, std::int32_t rows, DType type) {
            return sampled
                       ? Tensor(mtp_device(offset + static_cast<std::size_t>(rows) * batch * j), type, {rows, batch})
                       : Tensor{};
        };
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        forward_->run_mtp({.residuals    = chain,
                           .ids          = j == 0 ? anchors
                                                  : Tensor(mtp_device(mtp_io_.drafts + static_cast<std::size_t>(j - 1) * batch),
                                                           DType::I32, {batch}),
                           .positions    = Tensor(mtp_device(mtp_io_.cells + static_cast<std::size_t>(j) * batch),
                                                  DType::I32, {batch}),
                           .rope_positions   = Tensor(mtp_device(mtp_io_.rope_cells + step), DType::I32, {batch, 3}),
                           .block_start_rope = Tensor(mtp_device(mtp_io_.block_rope_cells + step), DType::I32, {batch, 3}),
                           .slots        = slot_tensor,
                           .table_rows   = row_tensor,
                           .batch        = batch,
                           .width        = 1,
                           .kv_only      = false,
                           .residual_out = chain,
                           .drafts       = drafts,
                           .draft_logprobs =
                               Tensor(mtp_device(mtp_io_.logprobs + static_cast<std::size_t>(j) * batch), DType::FP32,
                                      {1, batch}),
                           .sample_configs   = sampled ? samplers : nullptr,
                           .draft_step       = static_cast<std::uint32_t>(j),
                           .sample_rows      = plane(mtp_io_.sample_rows, kSampledDraftRanks, DType::I32),
                           .sample_logprobs  = plane(mtp_io_.sample_logprobs, kSampledDraftRanks, DType::FP32),
                           .draft_candidates = plane(mtp_io_.draft_candidates, C, DType::I32),
                           .draft_q          = plane(mtp_io_.draft_q, C, DType::FP32)});
    };
    DecodeGraph& graph = mtp_draft_graph(batch, steps, sampled);
    if (mtp_draft_gated(batch, steps, sampled)) {
        replay_gated(graph, steps, draft_step,
                     [&](std::int32_t j, cudaGraphConditionalHandle next) {
                         if (options_.auto_draft_length) {
                             // Steps 0..j's product against the round's threshold word (one row).
                             launch_graph_gate_product(reinterpret_cast<const float*>(mtp_device(mtp_io_.logprobs)),
                                                       1, j, kMtpCumulativeBins,
                                                       reinterpret_cast<const float*>(mtp_device(mtp_io_.cumulative)),
                                                       next, s);
                             return;
                         }
                         const auto* confidence =
                             reinterpret_cast<const float*>(mtp_device(mtp_io_.logprobs + static_cast<std::size_t>(j)));
                         launch_graph_gate(confidence, draft_min_logprob_, next, s);
                     });
    } else {
        replay(graph, [&] {
            for (std::int32_t j = 0; j < steps; ++j) { draft_step(j); }
        });
    }
}

void ProgramImpl::read_mtp_drafts(std::span<const std::uint32_t> lanes, std::int32_t steps, bool unwritten, bool sampled) {
    const auto batch = static_cast<std::int32_t>(lanes.size());
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane = lanes_[lanes[b]];
        if (unwritten && lane.mtp_live) { lane.mtp_cells = lane.state_tokens; }
        for (std::int32_t j = 0; j < steps; ++j) {
            mtp_drafts_[b][static_cast<std::size_t>(j)] = mtp_host(mtp_io_.drafts)[j * batch + b];
        }
        // The row's confident drafts: those before the first chain product below the staged
        // threshold with --draft-tokens auto, else before the first below draft_min_logprob_ (the
        // device gate's comparison for a gated one-row round); every sampled draft
        // with sampled-mtp-drafts (a sampled proposal's acceptance does not follow the head's top
        // probability, and its rounds were measured faster without a cut).
        mtp_confident_[b] = steps;
        if (sampled && lane.sampling.temperature > 0.0F) { continue; }
        const auto* logprobs = reinterpret_cast<const float*>(mtp_host(mtp_io_.logprobs));
        auto& kept           = mtp_draft_logprobs_[static_cast<std::size_t>(b)];
        for (std::int32_t j = 0; j < steps; ++j) { kept[static_cast<std::size_t>(j)] = logprobs[j * batch + b]; }
        for (std::int32_t j = 0; j < steps; ++j) {
            const bool cut = options_.auto_draft_length
                                 ? graph_gate_product(logprobs + b, batch, j, kMtpCumulativeBins) <
                                       mtp_cumulative_threshold_[static_cast<std::size_t>(b)]
                                 : logprobs[j * batch + b] < draft_min_logprob_;
            if (cut) {
                mtp_confident_[b] = j;
                break;
            }
        }
    }
}

void ProgramImpl::mtp_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const cudaStream_t s     = device_.stream;
    const auto batch         = static_cast<std::int32_t>(rows.size());
    const std::size_t column = 2ULL * width_;
    for (std::int32_t b = 0; b < batch; ++b) {
        const std::int32_t k = commit[b];
        for (std::int32_t j = 0; j < W; ++j) {
            mtp_host(mtp_io_.up_ids)[b * W + j] =
                j < k ? pending_tokens_[static_cast<std::size_t>(b * W + j)] : pending_tokens_[static_cast<std::size_t>(b * W)];
        }
    }
    upload_pinned(mtp_device(mtp_io_.up_ids), mtp_host(mtp_io_.up_ids), 4ULL * batch * W, s);
    replay(mtp_catch_graph(batch, W), [&] { mtp_catch_body(batch, W); });
    for (std::int32_t b = 0; b < batch; ++b) {
        const std::int32_t k = commit[b];
        const auto lane      = ContractAccess::lane(rows[static_cast<std::size_t>(b)]);
        if (k < 1) { continue; }
        CUDA_CHECK(cudaMemcpyAsync(saved_column(lane).data,
                                   static_cast<const std::byte*>(mtp_residuals_.p) + column * (b * W + k - 1),
                                   column, cudaMemcpyDeviceToDevice, s));
        lanes_[lane].mtp_cells = lanes_[lane].state_tokens;
    }
}

void ProgramImpl::sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions, bool prompts) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    // The sampler reads the FP32 logits, or BF16 (design §16.5); a constraint masks them in place (the prompt
    // readout has read them first).
    Tensor logits = read_logits(batch);
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    auto* sample_positions = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
    for (std::int32_t b = 0; b < batch; ++b) {
        configs[b]          = lanes_[lanes[b]].sampling;
        configs[b].mask     = grammar_mask(static_cast<std::size_t>(b), {});
        reasoning_ban(static_cast<std::size_t>(b), configs[b]);
        sample_positions[b] = positions[b];
    }
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    upload_pinned(sample_pos_.p, sample_positions, 4ULL * batch, s);
    const bool constrained = stage_constraints(lanes, RoundColumns::rectangle(static_cast<std::int32_t>(lanes.size()), 1));
    if (constrained) { constrain(logits, nullptr); }
    Tensor out(sampled_.p, DType::I32, {batch});
    Tensor logical(sample_pos_.p, DType::I32, {batch});
    {
        auto scope = work_->scope();
        ops::sample(logits, out, token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p), logical,
                    ops::kSamplePurposeDecode, *work_, s);
    }
    const PinnedResult sampled{host_sampled_.data(), sampled_.p, 4ULL * batch};
    store_pinned_group({&sampled, 1}, s);
    if (gpu_steps::enabled()) { gpu_steps::mark(s, "the output head and the sampler"); }
    if (prompts) { // the device has all its work: a short prompt's last call may already be done, and then waited for its sampler
        for (const std::uint32_t lane : lanes) { build_proposer(lanes_[lane]); }
    }
    wait_device();
    check_device_error();
    const auto* tokens = static_cast<const std::int32_t*>(host_sampled_.data());
    for (std::int32_t b = 0; b < batch; ++b) { pending_tokens_[b] = tokens[b]; }
    if (constrained) {
        for (std::int32_t b = 0; b < batch; ++b) {
            take_constraint_draws(lanes_[lanes[b]], static_cast<std::size_t>(b),
                                  std::span<const std::int32_t>(&pending_tokens_[b], 1));
        }
    }
}

} // namespace infernix::models::qwen4::detail
