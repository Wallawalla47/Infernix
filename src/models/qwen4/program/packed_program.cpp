// Packed rounds (packed_round.h): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

#include <array>
#include <optional>
#include <span>
#include <utility>

namespace infernix::models::qwen4::detail {

namespace {

// What a row may take with k drafts: the better of its drafter's first drafts and its copy's, each cut where it stops
// adding tokens.
struct RowSources {
    std::array<bool, kPackedDrafts + 1> copy{};              // [k]: the copy's
    std::array<std::int32_t, kPackedDrafts + 1> length{};    // [k]: the source's drafts, at most k
};

} // namespace

ops::PackedRows ProgramImpl::packed_rows(std::int32_t rows, std::int32_t columns) const {
    return {.first     = Tensor(spec_device(spec_layout_.first), DType::I32, {rows + 1}),
            .row       = Tensor(spec_device(spec_layout_.row), DType::I32, {columns}),
            .sequences = rows,
            .columns   = columns};
}

void ProgramImpl::packed_verify_body(std::int32_t rows, std::int32_t columns, bool screened) {
    if (columns > plan_.verify_columns || rows > plan_.verify_rows) {
        throw std::logic_error("Qwen4: a packed round of " + std::to_string(rows) + " requests and " + std::to_string(columns) +
                               " columns exceeds the plan's records");
    }
    const execution::NgramRowGate gate = row_gate();
    const ops::PackedRows packed       = packed_rows(rows, columns);
    execution::ForwardVerify view;
    view.gdn            = records_.narrowed(columns, 1);
    view.ple_inputs     = Tensor(ple_records_.p, DType::BF16, {width_, columns, 1});
    view.qsa_keys       = Tensor(qsa_records_.p, DType::BF16, {di_, columns, 1, dim(c_.attention_layers)});
    view.packed         = &packed;
    view.sequence_slots = Tensor(spec_device(spec_layout_.slots), DType::I32, {rows});
    forward_call(columns, 1, columns, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
}

execution::DFlash2ContextCall ProgramImpl::dflash2_packed_context_call(std::int32_t columns) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // Every column is a row of one: a request's committed columns follow each other in its ring, the others store nothing.
    return {.features  = dflash_feature_columns(0, columns).view({dflash_feature_rows(), 1, columns}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {1, columns}),
            .counts    = Tensor(spec_device(spec_layout_.commit + kPackedRows), DType::I32, {columns}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {columns}),
            .min_count = 0,
            .max_count = 1};
}

// commit_body's graphed commit with the drafter's context, over a packed round's columns.
void ProgramImpl::packed_commit_body(std::int32_t rows, std::int32_t columns) {
    const cudaStream_t s = device_.stream;
    auto* io             = static_cast<std::byte*>(io_device_.p);
    upload_pinned_when(spec_device(spec_layout_.commit), spec_host(spec_layout_.commit),
                       (4ULL * static_cast<std::size_t>(kPackedRows + columns) + 15) / 16 * 16, commit_gate_ready(),
                       reinterpret_cast<const std::uint32_t*>(spec_device(spec_layout_.gate)), nullptr, nullptr,
                       DeviceFault{.word  = static_cast<std::uint32_t*>(device_error_.data()),
                                   .value = execution::kErrorCommitGateTimeout},
                       s);
    const ops::PackedRows packed = packed_rows(rows, columns);
    const Tensor counts(spec_device(spec_layout_.commit), DType::I32, {rows});
    const Tensor slots(spec_device(spec_layout_.slots), DType::I32, {rows});
    const Tensor positions(io + io_layout_.positions, DType::I32, {columns, 1});
    const auto layers = dim(c_.attention_layers), lanes = dim(options_.max_concurrency);
    Tensor tails(tails_backing_.p, DType::BF16, {di_, r_ - 1, lanes, layers});
    Tensor ple_states(ple_backing_.p, DType::BF16, {width_, span_, lanes});
    const cudaStream_t cs = overlap_.commit_stream;
    CUDA_CHECK(cudaEventRecord(overlap_.commit_events[0], s));
    CUDA_CHECK(cudaStreamWaitEvent(cs, overlap_.commit_events[0], 0));
    packed_fold(columns).execute_device(slots, counts, rows, cs, &packed);
    ops::qsa_commit_tails(Tensor(qsa_records_.p, DType::BF16, {di_, columns, 1, layers}), positions, counts, tails, slots,
                          execution::qsa_geometry(c_), cs, &packed);
    ops::ple_conv_commit(Tensor(ple_records_.p, DType::BF16, {width_, columns, 1}), counts, ple_states, slots, cs, &packed);
    CUDA_CHECK(cudaEventRecord(overlap_.commit_events[1], cs));
    drafter_->materialize(dflash2_packed_context_call(columns));
    CUDA_CHECK(cudaStreamWaitEvent(s, overlap_.commit_events[1], 0));
}

std::optional<PendingBatch> ProgramImpl::packed_round(std::span<const SequenceHandle> sequences,
                                                      std::span<const std::uint32_t> lanes,
                                                      std::span<const std::int32_t> positions,
                                                      std::span<const runtime::RoundBudget> budgets, Clock::time_point start) {
    const auto rows       = static_cast<std::int32_t>(lanes.size());
    const auto count      = static_cast<std::size_t>(rows);
    const bool speculate  = rows_propose(rows);
    observe_round(start, rows);
    // Before the proposal: what each row may take at all, its copy, and the drafter's drafts it can use.
    std::array<PackedOffer, kPackedRows> offers{};
    std::array<std::vector<std::int32_t>, kPackedRows> copies;
    std::array<std::uint32_t, kPackedRows> matched{};
    std::array<std::int32_t, kPackedRows> drafts{};
    bool neural = false, any = false;
    for (std::size_t b = 0; b < count; ++b) {
        Lane& lane = lanes_[lanes[b]];
        drafts_[b].clear();
        from_ngram_[b]     = false;
        copy_available_[b] = false;
        ngram_bucket_[b]   = -1;
        // The other rows keep a column each. A row drafts at most one token fewer than it may still emit, and its columns
        // stay in its pages, its padding too (column_room).
        offers[b].room = std::clamp(column_room(lane), 1, kPackedColumns - rows + 1);
        const std::uint32_t remaining = b < budgets.size() ? budgets[b].generated_tokens_remaining : 0U;
        if (remaining < 2) { continue; }
        const std::int32_t limit =
            static_cast<std::int32_t>(std::min<std::uint32_t>({static_cast<std::uint32_t>(chain_width_ - 1), remaining - 1U,
                                                               static_cast<std::uint32_t>(offers[b].room - 1)}));
        const bool rested = lane.copy_cooldown.begin_round();
        if (!speculate || limit < 1) { continue; }
        if (drafter_live(lane)) { drafts[b] = std::min(limit, proposal_drafts(rows)); }
        if (lane.proposer && rested) {
            lane.copy_offer.settle(lane.history, lane.ngram_accept, kAcceptanceWeight);
            auto match         = lane.proposer->propose(lane.history, static_cast<std::uint32_t>(limit), options_.ngram_min_match);
            copy_available_[b] = !match.tokens.empty();
            matched[b]         = match.matched;
            if (const int bucket = ngram_bucket(match.matched); bucket >= 0) {
                lane.copy_offer.put(lane.history.size(), static_cast<std::size_t>(bucket), match.tokens);
            }
            copies[b]          = std::move(match.tokens);
        }
        neural = neural || drafts[b] > 0;
        any    = any || drafts[b] > 0 || copy_available_[b];
    }
    dflash_round_ = false;
    rows_last_         = rows;
    rows_last_width_   = 1;
    rows_last_drafted_ = false;
    if (!any) { return std::nullopt; }

    // The proposal, while the host settles the previous round's cache update and stages the anchors' n-gram rows, each in
    // the column its row would have with no drafts at all.
    const RoundColumns anchors = RoundColumns::rectangle(rows, 1);
    std::array<std::int32_t, kPackedRows> staged{};
    const auto stage_anchors = [&] {
        settle_round();
        for (std::size_t b = 0; b < count; ++b) {
            stage_verify_ngram(lanes_[lanes[b]], b, positions[b], anchors.begin(static_cast<std::int32_t>(b)), 0, 1);
            staged[b] = 1;
        }
    };
    if (neural) {
        dflash2_propose(lanes, stage_anchors);
        rows_last_drafted_ = true;
    } else {
        settle_round();
    }

    // Every row's expected tokens by its number of drafts: its drafts' from their calibrated probabilities, its copy's from
    // its bucket's acceptance a position.
    std::array<RowSources, kPackedRows> sources{};
    for (std::size_t b = 0; b < count; ++b) {
        const Lane& lane     = lanes_[lanes[b]];
        const std::int32_t n = std::min(drafts[b], dflash_confident_[b]);
        const int bucket     = ngram_bucket(matched[b]);
        const double accept  = lane.ngram_accept[static_cast<std::size_t>(bucket)];
        PackedOffer& offer   = offers[b];
        double reach = 1.0, copied = 1.0;
        for (std::int32_t k = 1; k <= kPackedDrafts; ++k) {
            const auto at     = static_cast<std::size_t>(k);
            offer.tokens[at]  = offer.tokens[at - 1];
            sources[b].copy[at]   = sources[b].copy[at - 1];
            sources[b].length[at] = sources[b].length[at - 1];
            const auto offered = [&](double tokens, bool copy) {
                if (tokens <= offer.tokens[at]) { return; }
                offer.tokens[at]      = tokens;
                offer.drafts          = k;
                sources[b].copy[at]   = copy;
                sources[b].length[at] = k;
            };
            if (k <= n) {
                offered(runtime::speculative::expected_draft_tokens(
                            lane.dflash_calibration, std::span<const float>(dflash_confidence_[b].data(), static_cast<std::size_t>(n)), k),
                        false);
            }
            if (at <= copies[b].size()) {
                reach *= accept;
                copied += reach;
                offered(copied, true);
            }
        }
    }

    // The round: a plain one still pays the proposal, as every packed total's measured cycles do.
    RowsCycles& cycles = rows_cycles_[count];
    const std::span<const PackedOffer> offered(offers.data(), count);
    const PackedChoice choice = choose_packed_round(
        offered, packed_sizes(rows), 1.0 + (neural ? dflash_proposal_cost() : 0.0),
        [&](std::int32_t columns) { return packed_cost(rows, columns); }, (cycles.rounds + 1) % kPackedProbe == 0);
    if (choice.best > 0.0) {
        const double gain   = choice.best / static_cast<double>(rows);
        const double weight = std::max(kRowsGainWeight, 1.0 / static_cast<double>(cycles.gain_rounds + 1)); // as rows_width's
        cycles.gain         = cycles.gain_rounds == 0 ? gain : (1.0 - weight) * cycles.gain + weight * gain;
        ++cycles.gain_rounds;
    }
    ++cycles.rounds;
    ++cycles.widths[static_cast<std::size_t>(std::max(choice.columns, 1))];
    if (cycles.rounds % kRowsReport == 0) { report_rows(rows); }
    if (choice.columns == 0) { return std::nullopt; }

    for (std::size_t b = 0; b < count; ++b) {
        const auto at             = static_cast<std::size_t>(choice.drafts[b]);
        const std::int32_t length = sources[b].length[at];
        if (length == 0) { continue; }
        const std::vector<std::int32_t>& from = sources[b].copy[at] ? copies[b] : dflash_drafts_[b];
        drafts_[b].assign(from.begin(), from.begin() + length);
        if (sources[b].copy[at]) {
            from_ngram_[b]    = true;
            ngram_bucket_[b]  = ngram_bucket(matched[b]);
            ngram_matched_[b] = matched[b];
        } else {
            dflash_round_ = true;
        }
    }
    const RoundColumns round = packed_columns(offered, choice);
    restage_verify_ngram(std::span<std::int32_t>(staged.data(), count), anchors, round);
    rows_last_width_   = round.columns();
    rows_last_drafted_ = true;
    return verify(sequences, lanes, positions, round, std::span<const std::int32_t>(staged.data(), count), start);
}

} // namespace infernix::models::qwen4::detail
