#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

double ProgramImpl::copy_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t w) const noexcept {
    if (cost.copy_n[w] != 0) { return cost.copy_ms[w]; }
    std::size_t below = 0, above = 0;
    for (std::size_t c = 2; c < kCopyCostColumns; ++c) {
        if (cost.copy_n[c] == 0) { continue; }
        if (c < w) { below = c; }
        if (c > w && above == 0) { above = c; }
    }
    if (below != 0 && above != 0) {
        const double t = static_cast<double>(w - below) / static_cast<double>(above - below);
        return (1.0 - t) * cost.copy_ms[below] + t * cost.copy_ms[above];
    }
    if (w < kCopyCostColumns && cost.drafter_n[w] != 0 && cost.draft_n != 0 && cost.drafter_ms[w] > cost.draft_ms) {
        return cost.drafter_ms[w] - cost.draft_ms;
    }
    const double unit  = plain_unit(cost, processed);
    const double prior = unit * kDraftCost; // a verified column
    const std::size_t at = below != 0 ? below : above;
    if (at == 0) { return unit * (1.0 + kDraftCost * static_cast<double>(w - 1)); }
    // Past the widest measured width (or below the narrowest), by the slope of the two nearest measured ones, at
    // least the prior's.
    double slope = prior;
    for (std::size_t c = at - 1; at == below && c >= 2; --c) {
        if (cost.copy_n[c] != 0) {
            slope = std::max(prior, (cost.copy_ms[at] - cost.copy_ms[c]) / static_cast<double>(at - c));
            break;
        }
    }
    return std::max(unit, cost.copy_ms[at] + slope * (static_cast<double>(w) - static_cast<double>(at)));
}

std::int32_t ProgramImpl::copy_choice(const Lane& lane, int bucket, std::size_t available) {
    if (available == 0 || bucket < 0) { return 0; }
    if (inkling2::testing::copy_everything()) {
        return static_cast<std::int32_t>(std::min<std::size_t>(available, copy_window()));
    }
    const OneRowCost& cost = one_row_cost(lane.processed);
    double alternative     = 1.0 / plain_unit(cost, lane.processed);
    if (drafting()) {
        const double tokens = lane.copyable_rounds != 0 ? lane.copyable_tokens
                              : lane.drafter_rounds != 0 ? lane.drafter_tokens
                              : drafter_rounds_ != 0     ? drafter_tokens_
                                                         : kDrafterTokensPrior;
        alternative = tokens / drafter_estimate(cost, lane.processed);
    }
    const double p    = lane.ngram_accept[static_cast<std::size_t>(bucket)];
    const auto most   = static_cast<std::int32_t>(std::min<std::size_t>(available, copy_window()));
    double best       = 0.0;
    std::int32_t pick = 0;
    for (std::int32_t e = 1; e <= most; ++e) {
        const double score = copy_tokens(p, e) / copy_estimate(cost, lane.processed, static_cast<std::size_t>(e) + 1);
        if (score > best) {
            best = score;
            pick = e;
        }
    }
    if (pick == 0 || best <= alternative * (1.0 + kCopyMargin)) { return 0; }
    const std::uint64_t round = ++copy_policy_rounds_;
    if (drafting() && round % kCopyProbe == 0) { return 0; }
    if (round % kCopyProbe == kCopyProbe / 2) { pick = std::min(pick + 1, most); }
    return pick;
}

std::int32_t ProgramImpl::propose_copy(std::uint32_t index, std::uint32_t remaining) {
    Lane& lane      = lanes_[index];
    copy_available_ = false;
    copy_count_     = 0;
    index_copies(index, lane.tokens.size());
    lane.copy_offer.settle(lane.tokens, lane.ngram_accept, kAcceptanceWeight);
    const std::uint32_t limit = std::min({copy_window(), remaining - 1U, o_.max_context - 1U - lane.processed});
    if (limit == 0) { return 0; }
    runtime::speculative::NgramProposer::Match match =
        proposers_[index]->propose(lane.tokens, limit, o_.ngram_min_match);
    if (match.tokens.empty()) { return 0; }
    copy_available_      = true;
    const int bucket     = ngram_bucket(match.matched);
    lane.copy_offer.put(lane.tokens.size(), static_cast<std::size_t>(bucket), match.tokens);
    const std::int32_t e = copy_choice(lane, bucket, match.tokens.size());
    if (e == 0) { return 0; }
    copy_bucket_ = bucket;
    copy_count_  = e;
    std::copy_n(match.tokens.begin(), e, copy_drafts_.begin());
    if (e >= 8 && inkling2::testing::copy_everything() && inkling2::testing::corrupt_copy()) {
        copy_drafts_[0] = lane.tokens[lane.processed]; // the test's certain wide rejection (test_taps.h)
    }
    return e;
}

void ProgramImpl::observe_drafter_round(Lane& lane, std::int32_t columns, std::int32_t tokens, std::uint64_t draft_ns, std::uint64_t ns) {
        const auto ewma = [](double& mean, double x, std::uint64_t n) {
            mean = n == 0 ? x : (1.0 - kAcceptanceWeight) * mean + kAcceptanceWeight * x;
        };
        const auto t = static_cast<double>(tokens);
        ewma(lane.drafter_tokens, t, lane.drafter_rounds++);
        ewma(drafter_tokens_, t, drafter_rounds_++);
        if (copy_available_) { ewma(lane.copyable_tokens, t, lane.copyable_rounds++); }
        if (round_captured_) { return; } // a capture's time is no round's
        OneRowCost& cost = one_row_cost(lane.processed);
        rate_ms(cost.drafter_mean_ms, static_cast<double>(ns) * 1e-6, ++cost.drafter_mean_n, cost.plain_ms);
        rate_ms(cost.draft_ms, static_cast<double>(draft_ns) * 1e-6, ++cost.draft_n);
        const auto w = static_cast<std::size_t>(columns);
        rate_ms(cost.drafter_ms[w], static_cast<double>(ns) * 1e-6, ++cost.drafter_n[w], cost.drafter_mean_ms);
    }

PendingBatch ProgramImpl::decode_copy(SequenceHandle sequence, runtime::TokenMaskProvider* masks, Clock::time_point start) {
    const std::uint32_t index  = lane_of(sequence);
    Lane& lane                 = lanes_[index];
    const auto F               = static_cast<std::int32_t>(lane.processed);
    const std::int32_t k       = copy_count_;
    const std::int32_t columns = k + 1;
    const auto n               = static_cast<std::size_t>(columns);
    CallPlan call;
    call.first.assign(index + 1, 0);
    std::array<std::uint32_t, kCopyStride> rows{};
    std::array<std::int32_t, kCopyStride> logit_rows{}, positions{};
    for (std::int32_t i = 0; i < columns; ++i) {
        call.tokens.push_back(i == 0 ? lane.tokens[static_cast<std::size_t>(F)] : copy_drafts_[static_cast<std::size_t>(i - 1)]);
        call.lane.push_back(static_cast<std::int32_t>(index));
        call.position.push_back(F + i);
        rows[static_cast<std::size_t>(i)]       = index;
        logit_rows[static_cast<std::size_t>(i)] = i;
        positions[static_cast<std::size_t>(i)]  = F + i;
    }
    upload(call); // maps the pages through F + k
    const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
    stage_sample({rows.data(), n}, {logit_rows.data(), n}, ops::kSamplePurposeDecode, masks, {positions.data(), n},
                 true);
    CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
    // A constrained row: column i samples under the mask of its position after copied tokens 0 .. i - 1 (as a
    // drafter round's).
    std::uint64_t dead     = 0;
    const bool constrained = masks != nullptr && masks->constrained(0);
    if (constrained) {
        if (o_.use_cuda_graph) {
            verify_graph(index, columns, false).launch(device_.stream);
        } else {
            run_decode_call(columns, DraftContext::Commit);
        }
        fill_masks(*masks, 0, 0, std::span<const TokenId>(copy_drafts_.data(), static_cast<std::size_t>(k)));
        dead = mask_dead_[0];
        penalize_columns(index, call.tokens);
        launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
    } else if (o_.use_cuda_graph) {
        verify_graph(index, columns, draws_in_graph()).launch(device_.stream);
        if (!draws_in_graph()) {
            penalize_columns(index, call.tokens);
            launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
        }
    } else {
        run_decode_call(columns, DraftContext::Commit);
        penalize_columns(index, call.tokens);
        launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
    }
    CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
    finish_sample(n, true);
    {
        float verify = 0;
        CUDA_CHECK(cudaEventElapsedTime(&verify, round_events_[2], round_events_[3]));
        lane.verify_ms += verify;
    }
    // The accepted prefix: copied token i stands while it equals the target's own draw at its position.
    std::int32_t a = 0;
    while (a < k && copy_drafts_[static_cast<std::size_t>(a)] == sampled_tokens_[static_cast<std::size_t>(a)] &&
           failures_[static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
        ++a;
    }
    // The bucket's acceptance per position (the copy's own, before a reasoning close cuts the round).
    lane.copy_offer.drop();
    double& accept = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
    for (std::int32_t j = 0; j < k && j <= a; ++j) {
        accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < a ? 1.0 : 0.0);
    }
    ++lane.ngram_rounds;
    lane.ngram_drafted += static_cast<std::uint64_t>(k);
    lane.ngram_accepted += static_cast<std::uint64_t>(a);
    if (a < k && inkling2::testing::tree_probe()) {
        // The tree probe (test_taps.h): the first other source agreeing through a and holding the target's token.
        const TokenId drawn = sampled_tokens_[static_cast<std::size_t>(a)];
        std::int32_t source = -1, at = 0;
        for (const auto& other :
             proposers_[index]->propose_candidates(lane.tokens, static_cast<std::uint32_t>(k), o_.ngram_min_match, 16)) {
            if (source < 0 && at > 0 && other.tokens.size() > static_cast<std::size_t>(a) &&
                std::equal(other.tokens.begin(), other.tokens.begin() + a, copy_drafts_.begin()) &&
                other.tokens[static_cast<std::size_t>(a)] == drawn) {
                source = at;
            }
            ++at;
        }
        inkling2::testing::count_copy_probe(a, source);
    }
    // As a drafter round's: the round ends at the first reasoning close it draws, and a kept column's failure, dead
    // position or unpackable row fails the request (a cut column's does not count).
    const std::int32_t matched = a;
    bool closed                = false;
    if (ban.active()) {
        for (std::int32_t i = 0; i < a; ++i) {
            if (sampled_tokens_[static_cast<std::size_t>(i)] == ban.close) {
                a      = i;
                closed = true;
                break;
            }
        }
    }
    inkling2::testing::count_copy_round(k, matched, closed);
    runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
    for (std::int32_t i = 0; i <= a; ++i) {
        if (failures_[static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
            failure = failures_[static_cast<std::size_t>(i)];
            break;
        }
    }
    if (failure == runtime::PendingRowFailure::None && (dead & ((std::uint64_t{2} << a) - 1U)) != 0) {
        failure = runtime::PendingRowFailure::ConstraintDeadEnd;
    }
    if (const std::uint32_t at = unpackable_seen_[index]; at != kNoPosition) {
        if (at <= static_cast<std::uint32_t>(F + a)) {
            if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
        } else {
            clear_unpackable(index);
        }
    }
    failures_[0] = failure;
    if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
        lane.prefix.withdraw = true;
    }
    ++lane.rounds;
    lane.drafted += static_cast<std::uint64_t>(k);
    lane.accepted += static_cast<std::uint64_t>(a);
    for (std::int32_t i = 0; i < a; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
    row_counts_[0] = a + 1;
    std::copy_n(sampled_tokens_.begin(), a + 1, round_tokens_.begin());
    count_kept(index, a + 1);
    pending_draft_      = {.active = true, .copy = true, .stride = kCopyStride};
    pending_firsts_[0]  = static_cast<std::uint32_t>(F);
    pending_columns_[0] = 0;
    const std::uint64_t transaction = ++transaction_;
    const std::uint64_t ns          = elapsed_ns(start);
    if (!round_captured_) {
        OneRowCost& cost = one_row_cost(lane.processed);
        const double expected = copy_estimate(cost, lane.processed, n); // measured, or from the widths beside it
        rate_ms(cost.copy_ms[n], static_cast<double>(ns) * 1e-6, ++cost.copy_n[n], expected);
    }
    lane.decode_ns += ns;
    lane.decode_share_ns += ns;
    pending_      = transaction;
    pending_kind_ = PendingKind::Decode;
    return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), kCopyStride},
                                 timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, kCopyStride);
}

} // namespace infernix::models::inkling2::detail
