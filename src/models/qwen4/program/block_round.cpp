// block-copies (FastPath::BlockCopies; Qwen4-35B-A3B, experts in VRAM): a reply that reprints a long text verifies up to 127 copied
// tokens in one prompt call (runtime/speculative/block_copies.h decides when).
//
// The lane's state is copied first. The call runs over the pending token and the copy as a prompt's does, and keeps every column's final
// residual. The head and the acceptance then take them in tiles of a verification round's width, with the draws that decoding makes at
// those positions. A copy kept whole leaves the lane where the call left it. Any other goes back to the copied state and runs the call
// again over the tokens that were kept. So the reply's tokens are the target's own draws. The calls run the prompt kernels in the 16-bit class that
// decoding keeps (execution::reply_class), whatever class prompts run in: they round otherwise than a decode round, not more coarsely.

#include "models/qwen4/program/program_impl.h"

#include "core/pinned_upload.h"
#include "core/range_batch.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/speculative_round.h"

namespace infernix::models::qwen4::detail {

namespace {
double milliseconds(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
} // namespace

void ProgramImpl::copy_block_state(std::uint32_t index, bool save) {
    const std::vector<DeviceRange> ranges = state_ranges(index, true);
    std::vector<DeviceRangeCopy> copies;
    copies.reserve(ranges.size());
    std::size_t at = 0;
    for (const DeviceRange& range : ranges) {
        void* const kept = static_cast<std::byte*>(block_state_.p) + at;
        at += (range.bytes + 255U) / 256U * 256U;
        copies.push_back(save ? DeviceRangeCopy{kept, range.data, range.bytes} : DeviceRangeCopy{range.data, kept, range.bytes});
    }
    if (at > block_state_.bytes) { throw std::logic_error("Qwen4: a lane's state is larger than its planned copy"); }
    copy_device_ranges(copies, device_.stream);
}

void ProgramImpl::run_block(std::int32_t columns, bool residuals) {
    const struct Call {
        Block& block;
        ~Call() {
            block.runs    = false;
            block.columns = 0;
        }
    } call{block_call_};
    block_call_.runs    = true;
    block_call_.columns = residuals ? columns : 0;
    run(1, columns, unread_logit_columns(), nullptr);
}

std::optional<PendingBatch> ProgramImpl::block_round(std::span<const SequenceHandle> sequences, std::uint32_t index,
                                                     const runtime::RoundBudget& budget, Clock::time_point start) {
    using runtime::speculative::BlockCopies;
    Lane& lane = lanes_[index];
    // The round that ends here, unless another call came between.
    const double ms = milliseconds(start - last_round_start_);
    if (!round_interrupted_ && block_call_.epoch == lane.epoch) { lane.block.observe_block_time(ms); }
    if (!round_interrupted_ && last_kind_ == CycleKind::Copy && last_columns_ == chain_width_) { lane.block.observe_copy_time(chain_width_, ms); }
    block_call_.epoch = 0;
    if (!lane.block.ready() || !lane.proposer || lane.sampling.token_counts != nullptr || lane.constraint ||
        (grammar_ != nullptr && (grammar_->constrained(0) || grammar_->reasoning_ban(0).close >= 0))) {
        return std::nullopt;
    }
    // The staged inputs hold a prompt call's columns.
    const int most = std::min({BlockCopies::kLongest, column_room(lane) - 1, static_cast<int>(chunk_) - 1,
                               static_cast<int>(std::min<std::uint32_t>(budget.generated_tokens_remaining, 1U << 20U)) - 1});
    if (most < BlockCopies::kShortest) { return std::nullopt; }
    const auto match = lane.proposer->propose(lane.history, static_cast<std::uint32_t>(most), BlockCopies::kMatch);
    int drafts       = lane.block.length(static_cast<int>(match.tokens.size()));
    if (drafts % max_width_ == 0) { --drafts; } // no tile of one column
    if (drafts < BlockCopies::kShortest - 1) { return std::nullopt; }
    observe_round(start, 1); // the round before this one; this one is timed above
    last_round_start_ = start;

    const cudaStream_t s   = device_.stream;
    const std::int32_t T   = drafts + 1;
    const auto begin       = static_cast<std::int32_t>(lane.state_tokens);
    block_history_         = lane.history;
    block_history_.insert(block_history_.end(), match.tokens.begin(), match.tokens.begin() + drafts);
    settle_round();
    copy_block_state(index, true);
    stage_sequence(index, begin, T, block_history_);
    run_block(T, true);

    auto* const config = static_cast<ops::SamplingConfig*>(host_configs_.data());
    *config            = lane.sampling;
    upload_pinned(configs_.p, config, sizeof(ops::SamplingConfig), s);
    const std::size_t results = spec_layout_.commit - spec_layout_.licensed; // the words of one tile's outcome
    const auto token          = [&](std::int32_t column) { return block_history_[static_cast<std::size_t>(begin + column)]; };
    std::int32_t tiles        = 0;
    for (std::int32_t at = 0; at < T; at += max_width_, ++tiles) {
        const std::int32_t W = std::min(max_width_, T - at), K = W - 1;
        for (std::int32_t j = 0; j < K; ++j) { spec_host(spec_layout_.drafts)[j] = token(at + 1 + j); }
        spec_host(spec_layout_.extents)[0] = K;
        spec_host(spec_layout_.lengths)[0] = begin + at;
        spec_host(spec_layout_.anchors)[0] = token(at);
        if (dflash2_) { spec_host(spec_layout_.keep_laws)[0] = 0; }
        upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
        const Tensor residuals(static_cast<std::byte*>(block_residuals_.p) + 2ULL * width_ * static_cast<std::size_t>(at), DType::BF16, {width_, W});
        Tensor wide = head_logits(W);
        forward_->head_logits(residuals, wide);
        round_logits(W, s);
        Tensor logits = read_logits(W);
        Tensor target(spec_device(spec_layout_.target), DType::I32, {W});
        if (!(config->temperature > 0.0F)) { ops::argmax(logits, target, token_domain_, s); }
        Tensor copied(spec_device(spec_layout_.drafts), DType::I32, {K, 1});
        Tensor extents(spec_device(spec_layout_.extents), DType::I32, {1});
        Tensor lengths(spec_device(spec_layout_.lengths), DType::I32, {1});
        Tensor anchors(spec_device(spec_layout_.anchors), DType::I32, {1});
        Tensor licensed(spec_device(spec_layout_.licensed), DType::I32, {W, 1});
        Tensor counts(spec_device(spec_layout_.counts), DType::I32, {1});
        Tensor accepted(spec_device(spec_layout_.accepted), DType::I32, {1});
        auto scope = work_->scope();
        ops::speculative_accept_greedy_drafts(target.view({W, 1}), logits.view({vocab_, W, 1}), copied, extents, lengths, anchors, licensed,
                                              counts, accepted, token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p), *work_, s);
        const PinnedResult outcome{static_cast<std::int32_t*>(block_results_.data()) + static_cast<std::size_t>(tiles) * results, licensed.data,
                                   4ULL * results};
        store_pinned_group({&outcome, 1}, s);
    }
    wait_device();
    check_device_error();

    // Tile after tile, as far as the draws are the copy's tokens.
    grammar_dead_[0] = 0; // no grammar's row: a mark here is an earlier round's
    if (pending_tokens_.size() < static_cast<std::size_t>(T)) { pending_tokens_.resize(static_cast<std::size_t>(BlockCopies::kLongest) + 1U); }
    std::int32_t kept = 0;
    for (std::int32_t tile = 0; tile < tiles; ++tile) {
        const auto* const words = static_cast<const std::int32_t*>(block_results_.data()) + static_cast<std::size_t>(tile) * results;
        const std::int32_t W = std::min(max_width_, T - tile * max_width_), count = words[spec_layout_.counts - spec_layout_.licensed];
        if (count < 1 || count > W) { throw std::logic_error("Qwen4: a block's acceptance returned an invalid extent"); }
        std::copy_n(words, count, pending_tokens_.begin() + kept);
        kept += count;
        if (count < W || kept == T || pending_tokens_[static_cast<std::size_t>(kept - 1)] != token(kept)) { break; }
    }
    const std::int32_t accepted = kept - 1;
    std::fill(pending_tokens_.begin() + kept, pending_tokens_.begin() + T, 0);
    pending_counts_[0] = kept;
    lane.block.observe_block(drafts, accepted);
    lane.copy_offer.drop();
    auto& stats = lane.speculative;
    ++stats.rounds;
    ++stats.ngram_rounds;
    stats.drafted_tokens += static_cast<std::uint64_t>(drafts);
    stats.ngram_drafted_tokens += static_cast<std::uint64_t>(drafts);
    stats.accepted_tokens += static_cast<std::uint64_t>(accepted);
    stats.ngram_accepted_tokens += static_cast<std::uint64_t>(accepted);
    for (std::size_t j = 0; j < std::min(static_cast<std::size_t>(accepted), stats.accepted_per_position.size()); ++j) { ++stats.accepted_per_position[j]; }
    stats.round_steps.push_back({.drafted = static_cast<std::uint16_t>(drafts), .accepted = static_cast<std::uint16_t>(accepted), .ngram = true});

    block_call_.width = T;
    block_call_.epoch = lane.epoch;
    plain_round_ = false;
    const runtime::ExecutionTiming timing = timing_since(start);
    lane.decode_ns += timing.elapsed_ns();
    lane.decode_share_ns += timing.elapsed_ns();
    pending_transaction_ = ++next_transaction_;
    auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences, {pending_tokens_.data(), static_cast<std::size_t>(T)}, timing,
                                                {pending_counts_.data(), 1}, static_cast<std::uint32_t>(T));
    mark_row_failures(pending, {pending_counts_.data(), 1});
    return pending;
}

CommitResult ProgramImpl::commit_block(PendingBatch&& pending, const runtime::CommitDecision& decision, Clock::time_point start) {
    const auto rows       = ContractAccess::rows(pending);
    const auto index      = ContractAccess::lane(rows[0]);
    const std::int32_t T  = std::exchange(block_call_.width, 0);
    Lane& lane            = lanes_.at(index);
    const bool released   = decision.cancelled || decision.failed;
    const std::uint32_t k = released ? 0U : decision.accepted_tokens;
    if (!released && (k < 1 || k > static_cast<std::uint32_t>(pending_counts_[0]))) { throw std::logic_error("Qwen4: commit exceeds the licensed tokens"); }
    CommitResult out;
    out.row_count = 1;
    out.rows[0].speculative_counters = speculative_counters(lane.speculative);
    if (released) {
        const auto failure   = pending.row_failure(0);
        lane.prefix.withdraw = failure == runtime::PendingRowFailure::NonFiniteLogits || failure == runtime::PendingRowFailure::UnpackableKv;
        out.rows[0].speculative = lane.speculative;
        out.rows[0].disposition = decision.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
    } else {
        record_generated_split(lane, lane.history.size(), k, decision.prefix_execution_split_after);
        for (std::uint32_t j = 0; j < k; ++j) {
            lane.history.push_back(pending_tokens_[j]);
            if (lane.proposer) { lane.proposer->append(pending_tokens_[j]); }
        }
        if (k < static_cast<std::uint32_t>(T)) {
            // The kept tokens again, from the state before the block. Their keys and values take the block's places.
            copy_block_state(index, false);
            stage_sequence(index, static_cast<std::int32_t>(lane.state_tokens), static_cast<std::int32_t>(k), lane.history);
            run_block(static_cast<std::int32_t>(k), false);
        }
        lane.state_tokens += k;
        if (dflash2_) { context_advanced(lane, k); }
        if (decision.terminal) { lane.phase = Phase::Finishable; }
        out.rows[0].disposition = decision.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        prefix_publish(lane, prefix_frontier(lane, false));
    }
    charge_commit(rows, start, true);
    if (released) {
        out.rows[0].timings = final_timings(lane);
        release(index);
    }
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    return out;
}

} // namespace infernix::models::qwen4::detail
