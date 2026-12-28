#include "models/inkling2/program/program_impl.h"
#include "models/inkling2/program/row_padding.h"

namespace infernix::models::inkling2::detail {

bool ProgramImpl::rows_eligible(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets) const {
        if ((!drafting() && copy_window() == 0) || lossless_ || sequences.size() < 2 || budgets.size() != sequences.size()) {
            return false;
        }
        bool drafts = false; // a row that drafts or copies (else every row rides: a plain round)
        for (std::size_t r = 0; r < sequences.size(); ++r) {
            const Lane& lane = lanes_[lane_of(sequences[r])];
            if ((lane.penalties && !rider(lane)) || lane.constraint || lane.processed == 0 ||
                lane.tokens.size() != lane.processed + 1U ||
                std::uint64_t{lane.processed} + ops::inkling2::kDSparkBlock > o_.max_context ||
                budgets[r].generated_tokens_remaining == 0) {
                return false;
            }
            drafts = drafts || !lane.penalties;
        }
        return drafts;
    }

bool ProgramImpl::propose_row_copies(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets) {
    bool any = false;
    for (std::size_t r = 0; r < sequences.size(); ++r) {
        RowCopy& copy             = row_copies_[r];
        copy                      = {};
        const std::uint32_t index = lane_of(sequences[r]);
        Lane& lane                = lanes_[index];
        if (lane.penalties) { continue; } // a rider (rows_eligible)
        index_copies(index, lane.tokens.size());
        lane.copy_offer.settle(lane.tokens, lane.ngram_accept, kAcceptanceWeight);
        const std::uint32_t limit =
            std::min({copy_window(), static_cast<std::uint32_t>(ops::inkling2::kMarkovSteps),
                      budgets[r].generated_tokens_remaining - 1U, o_.max_context - 1U - lane.processed});
        if (limit == 0) { continue; }
        const runtime::speculative::NgramProposer::Match match =
            proposers_[index]->propose(lane.tokens, limit, o_.ngram_min_match);
        if (match.tokens.empty()) { continue; }
        copy.count  = static_cast<std::int32_t>(match.tokens.size());
        copy.bucket = ngram_bucket(match.matched);
        std::copy(match.tokens.begin(), match.tokens.end(), copy.tokens.begin());
        lane.copy_offer.put(lane.tokens.size(), static_cast<std::size_t>(copy.bucket), match.tokens);
        any = true;
    }
    return any;
}

bool ProgramImpl::dspark_rows_round(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets) {
        if (!rows_eligible(sequences, budgets) || !o_.use_cuda_graph) { return false; }
        if (copy_window() != 0 && !propose_row_copies(sequences, budgets) && !drafting()) { return false; }
        RowsCost& cost = rows_cost(sequences);
        if (!o_.draft_tokens_auto && drafting()) { return true; } // a fixed --draft-tokens drafts every round
        // The plain rate is measured after the first drafted round, and kept measured by a plain round every
        // kRowsPlainProbe drafted rounds.
        if (cost.rounds != 0 && cost.skipped == 0 && (cost.plain_wall == 0.0 || cost.rounds % kRowsPlainProbe == 0)) {
            ++cost.skipped;
            return false;
        }
        if (cost.plain_wall == 0.0 || cost.draft_wall == 0.0) {
            cost.skipped = 0;
            return true;
        }
        const double drafted = cost.draft_tokens / cost.draft_wall;
        const double plain   = static_cast<double>(sequences.size()) / cost.plain_wall;
        if (drafted >= plain || ++cost.skipped >= kRowsProbe) {
            cost.skipped = 0;
            return true;
        }
        ++cost.plain_rounds;
        for (const SequenceHandle& s : sequences) { ++lanes_[lane_of(s)].rates_plain; }
        return false;
    }

void ProgramImpl::report_rows(std::size_t rows, std::size_t bucket, RowsCost& cost) {
    if (!o_.diagnostics.callback || cost.rounds % kRowsReport != 0) { return; }
    std::string widths;
    for (std::size_t k = 0; k < cost.widths.size(); ++k) {
        if (cost.widths[k] != 0) { widths += " K" + std::to_string(k) + ":" + std::to_string(cost.widths[k]); }
    }
    char text[768];
    std::snprintf(text, sizeof(text),
                  "Inkling 2 %s rounds of %zu rows, contexts up to %lluK: widths%s; %llu rounds plain by the "
                  "rates; plain round %.2f "
                  "ms (device), %.2f ms (host), %.3f tok/ms; drafted round %.2f ms (host), %.2f tokens, %.3f tok/ms; "
                  "verify ms by width %.2f %.2f %.2f %.2f %.2f %.2f %.2f; graphs of these rounds %llu captured, "
                  "%llu evicted; the drafts dealt by row expect %+.1f %% more tokens than K each at the same "
                  "columns; %llu rounds dealt a row every draft it had",
                  dflash2_ ? "DFlash2" : "DSpark", rows, static_cast<unsigned long long>(2ULL << bucket), widths.c_str(),
                  static_cast<unsigned long long>(cost.plain_rounds), cost.plain_ms,
                  cost.plain_wall, cost.plain_wall > 0.0 ? static_cast<double>(rows) / cost.plain_wall : 0.0,
                  cost.draft_wall, cost.draft_tokens, cost.draft_wall > 0.0 ? cost.draft_tokens / cost.draft_wall : 0.0,
                  cost.verify_ms[1], cost.verify_ms[2], cost.verify_ms[3], cost.verify_ms[4], cost.verify_ms[5],
                  cost.verify_ms[6], cost.verify_ms[7], static_cast<unsigned long long>(rows_captures_),
                  static_cast<unsigned long long>(rows_evictions_),
                  cost.own_rounds != 0 ? 100.0 * (cost.own_ratio / static_cast<double>(cost.own_rounds) - 1.0) : 0.0,
                  static_cast<unsigned long long>(cost.saturated));
    report(DiagnosticLevel::Debug, text);
    cost.widths       = {};
    cost.plain_rounds = 0;
    cost.own_ratio    = 0.0;
    cost.own_rounds   = 0;
    cost.saturated    = 0;
}

double ProgramImpl::verify_estimate(const RowsCost& cost, std::int32_t k) noexcept {
    double plain = cost.plain_ms;
    for (std::int32_t w = 1; plain == 0.0 && w < ops::inkling2::kDSparkBlock; ++w) {
        if (const double v = cost.verify_ms[static_cast<std::size_t>(w)]; v > 0.0) { plain = v / (1.0 + kColumnPrior * w); }
    }
    if (plain == 0.0) { plain = 1.0; }
    if (k == 0) { return plain; }
    if (cost.verify_ms[static_cast<std::size_t>(k)] > 0.0) { return cost.verify_ms[static_cast<std::size_t>(k)]; }
    const auto at = [&](std::int32_t w) { return w == 0 ? plain : cost.verify_ms[static_cast<std::size_t>(w)]; };
    std::int32_t lo = k - 1;
    while (lo > 0 && at(lo) == 0.0) { --lo; }
    std::int32_t hi = k + 1;
    while (hi < ops::inkling2::kDSparkBlock && at(hi) == 0.0) { ++hi; }
    if (hi < ops::inkling2::kDSparkBlock) { return at(lo) + (at(hi) - at(lo)) * (k - lo) / (hi - lo); }
    double slope = kColumnPrior * plain;
    if (lo > 0) {
        std::int32_t below = lo - 1;
        while (below > 0 && at(below) == 0.0) { --below; }
        slope = std::max(0.0, (at(lo) - at(below)) / (lo - below));
    }
    return at(lo) + slope * (k - lo);
}

std::optional<PendingBatch> ProgramImpl::decode_dspark_rows(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        namespace ik            = ops::inkling2;
        const std::size_t n     = sequences.size();
        RowsCost& cost          = rows_cost(sequences);
        const bool drafter      = drafting();
        const bool copies       = copy_window() != 0; // row_copies_ holds this round's copies (dspark_rows_round)
        const auto window       = drafter ? static_cast<std::int32_t>(o_.draft_tokens) : 0;
        // A fixed --draft-tokens verifies K of every row: there a row copies only a copy of K or more, and the round's
        // width is the drafter's. Otherwise the drafts are dealt (below).
        const bool dealt = o_.draft_tokens_auto || !drafter;
        std::array<std::uint32_t, kMaximumConcurrency> index{}, order{};
        std::int32_t draft_steps = 0, copy_steps = 0, room = 0;
        for (std::size_t r = 0; r < n; ++r) {
            index[r] = lane_of(sequences[r]);
            order[r] = static_cast<std::uint32_t>(r);
            const Lane& lane = lanes_[index[r]];
            if (drafter) { draft_steps = std::max(draft_steps, o_.draft_tokens_auto && !dflash2_ ? lane.step_cap : window); }
            if (copies && dealt) { copy_steps = std::max(copy_steps, row_copies_[r].count); }
            room  = std::max(room, static_cast<std::int32_t>(std::min<std::uint32_t>(budgets[r].generated_tokens_remaining,
                                   ik::kDSparkBlock)) - 1);
        }
        // The rows in the call's order: lanes ascending, each lane's columns consecutive.
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
                  [&](std::uint32_t a, std::uint32_t b) { return index[a] < index[b]; });
        // Drafts no row's budget can take are not drafted; the drafter drafts its rows' steps (a row's copy does not
        // widen them), and the round deals up to the longer of those and the copies.
        draft_steps = std::min({draft_steps, room, ik::kMarkovSteps});
        const bool drafted = drafter && draft_steps >= 1;
        std::int32_t steps = std::min({std::max(draft_steps, copy_steps), room, ik::kMarkovSteps});
        if (steps < 1) { return std::nullopt; }
        // Each row's block rows F .. F + 7 go to the full layer's pages first; the drafts are rows in the call's order. Copies
        // alone write the verify call's columns only, and their lanes have reserved no more (round_positions).
        std::array<ik::DSparkRound, kMaximumConcurrency> rounds{};
        for (std::size_t b = 0; b < n; ++b) {
            const std::uint32_t lane = index[order[b]];
            const auto F             = static_cast<std::int32_t>(lanes_[lane].processed);
            map_lane_pages(lane, F + (drafted ? ik::kDSparkBlock : 1 + steps));
            rounds[b] = {F, lanes_[lane].tokens[static_cast<std::size_t>(F)], static_cast<std::int32_t>(lane)};
        }
        if (dflash2_ && drafted) {
            std::array<ops::SamplingConfig, kMaximumConcurrency> draws{};
            for (std::size_t b = 0; b < n; ++b) { draws[b] = dflash2_draw(lanes_[index[order[b]]]); }
            dflash2_->stage(std::span<const ik::DSparkRound>(rounds.data(), n),
                            std::span<const ops::SamplingConfig>(draws.data(), n));
        } else if (drafted) {
            drafter_->stage(std::span<const ik::DSparkRound>(rounds.data(), n));
        }
        // The graph first (a first use captures it), so the events time the launch alone; copies alone draft nothing.
        // DSpark's full layer launches the widest row's active splits (a bucket of them), a graph each.
        std::int32_t launch = 0;
        if (drafted && drafter_) {
            std::array<std::int32_t, kMaximumConcurrency> firsts{};
            for (std::size_t b = 0; b < n; ++b) { firsts[b] = rounds[b].first; }
            launch = drafter_->full_launch_splits(std::span<const std::int32_t>(firsts.data(), n));
        }
        DecodeGraphExecutable* draft =
            drafted ? &rows_draft_graph(static_cast<std::int32_t>(n), draft_steps, launch) : nullptr;
        CUDA_CHECK(cudaEventRecord(round_events_[0], device_.stream));
        if (draft != nullptr) { draft->launch(device_.stream); }
        CUDA_CHECK(cudaEventRecord(round_events_[1], device_.stream));
        if (drafted) {
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        // Each row's drafts and confidences (draft row b is the call's b-th row), and its proposal: a row whose copy
        // expects more tokens than its drafter's block (or any copy without drafts, or every copy under the test's
        // copy_everything) verifies the copy instead. limit[b]: the drafts the row has.
        std::array<std::array<TokenId, ik::kMarkovSteps>, kMaximumConcurrency> drafts{};
        std::array<std::array<float, ik::kMarkovSteps>, kMaximumConcurrency> probabilities{};
        std::array<std::int32_t, kMaximumConcurrency> limit{};
        std::array<double, kMaximumConcurrency> copy_p{};
        std::array<bool, kMaximumConcurrency> copied{};
        for (std::size_t b = 0; b < n; ++b) {
            const auto row = static_cast<std::int32_t>(b);
            for (std::int32_t i = 0; drafted && i < draft_steps; ++i) {
                drafts[b][static_cast<std::size_t>(i)] = dflash2_ ? dflash2_->host_tokens(row)[i] : drafter_->host_tokens(row)[i];
                probabilities[b][static_cast<std::size_t>(i)] =
                    dflash2_ ? dflash2_->host_probabilities(row)[i] : drafter_->host_probabilities(row)[i];
                stage_draft(drafts[b][static_cast<std::size_t>(i)], probabilities[b][static_cast<std::size_t>(i)]);
            }
            const std::size_t r = order[b];
            // A rider (rows_eligible) verifies its pending input alone: no drafts, no copy, no padding below.
            limit[b] = drafted && !lanes_[index[r]].penalties ? draft_steps : 0;
            const RowCopy& copy = row_copies_[r];
            if (!copies || copy.count == 0 || (!dealt && copy.count < steps)) { continue; }
            const Lane& lane    = lanes_[index[r]];
            const auto licensed = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
            const std::int32_t c = std::min(copy.count, steps);
            const double p       = lane.ngram_accept[static_cast<std::size_t>(copy.bucket)];
            const bool take = !drafted || inkling2::testing::copy_everything() ||
                              copy_tokens(p, std::min(c, licensed - 1)) >
                                  runtime::speculative::expected_draft_tokens(
                                      lane.calibration,
                                      std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                                      std::min(draft_steps, licensed - 1));
            if (!take) { continue; }
            copied[b] = true;
            copy_p[b] = p;
            limit[b]  = c;
            std::copy_n(copy.tokens.begin(), c, drafts[b].begin());
        }
        // The round's columns, n (K + 1), and each row's share of its n x K drafts (a fixed --draft-tokens: K = all it
        // drafted, each row).
        //
        // The n x K drafts are dealt one at a time to the row whose expected tokens the next one raises most
        // (draft_length.h, each row at most the drafts it has, capped by its budget), not K each: the same columns, so
        // the same verify cost and graph (CallPlan::group_width), more tokens where the rows' confidences differ
        // (2026-11-26, the owner's configuration: +3.5 to +6.6 % expected tokens at 2K, +7.6 to +12.3 % at 100K). Every
        // row's expected gain falls draft by draft (each draft's reach is the one before it times an acceptance), so a
        // greedy deal is the best at each count, and one pass to n x steps gives them all: K maximizes the dealt tokens
        // at n x K over the verify call's device time at K.
        std::int32_t K = steps;
        std::array<std::int32_t, kMaximumConcurrency> own{};
        for (std::size_t b = 0; b < n; ++b) { own[b] = K; }
        if (dealt) {
            const auto row_tokens = [&](std::size_t b, std::int32_t k) {
                const std::size_t r = order[b];
                const auto licensed = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
                if (copied[b]) { return copy_tokens(copy_p[b], std::min({k, limit[b], licensed - 1})); }
                // No drafts (copies alone, or a rider): a row without a copy verifies its input only.
                if (!drafted || lanes_[index[r]].penalties) { return 1.0; }
                return runtime::speculative::expected_draft_tokens(
                    lanes_[index[r]].calibration,
                    std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                    std::min(k, licensed - 1));
            };
            // [k]: the expected tokens at n x k drafts and each row's share of them, to the widest k whose n x k drafts
            // the rows hold (`top`: rows past their copy's length or without drafts take none).
            std::array<double, ik::kDSparkBlock> tokens{};
            std::array<std::array<std::int32_t, kMaximumConcurrency>, ik::kDSparkBlock> share{};
            std::array<std::int32_t, kMaximumConcurrency> held{};
            std::int32_t top = steps;
            for (std::size_t b = 0; b < n; ++b) { tokens[0] += row_tokens(b, 0); }
            for (std::int32_t k = 1; k <= steps && top == steps; ++k) {
                tokens[static_cast<std::size_t>(k)] = tokens[static_cast<std::size_t>(k) - 1];
                for (std::size_t d = 0; d < n; ++d) {
                    double gain      = -1.0;
                    std::size_t pick = n;
                    for (std::size_t b = 0; b < n; ++b) {
                        if (held[b] >= limit[b]) { continue; }
                        if (const double g = row_tokens(b, held[b] + 1) - row_tokens(b, held[b]); g > gain) {
                            gain = g;
                            pick = b;
                        }
                    }
                    if (pick == n) { // the rows hold fewer than n x k drafts
                        top = k - 1;
                        break;
                    }
                    ++held[pick];
                    tokens[static_cast<std::size_t>(k)] += gain;
                }
                share[static_cast<std::size_t>(k)] = held;
            }
            double best = -1.0;
            for (std::int32_t k = 0; k <= top; ++k) {
                if (const double score = tokens[static_cast<std::size_t>(k)] / verify_estimate(cost, k); score > best) {
                    best = score;
                    K    = k;
                }
            }
            // One width more every kProbeInterval rounds, K each (at most what each row has), keeps the longer widths'
            // cost and acceptance measured and every row's acceptance (a row dealt no drafts observes none). A round
            // with a rider, whose one column takes no padding, probes with the next width's deal where the rows hold it.
            bool riders = false;
            for (std::size_t b = 0; b < n; ++b) { riders = riders || lanes_[index[order[b]]].penalties; }
            if (++cost.rounds % kProbeInterval == 0 && (!riders || K < top)) {
                K = std::min(K + 1, steps);
                if (riders) {
                    own = share[static_cast<std::size_t>(K)];
                } else {
                    for (std::size_t b = 0; b < n; ++b) { own[b] = std::min(K, limit[b]); }
                }
            } else {
                own = share[static_cast<std::size_t>(K)];
                double uniform = 0.0;
                for (std::size_t b = 0; b < n; ++b) { uniform += row_tokens(b, K); }
                if (K != 0 && uniform > 0.0) {
                    cost.own_ratio += tokens[static_cast<std::size_t>(K)] / uniform;
                    ++cost.own_rounds;
                }
            }
            if (K != 0 && !riders && inkling2::testing::skewed_dealing()) { // a rider takes no padding
                // The test seam: the n x K drafts from a rotating row on, each row all it drafted until none are left.
                std::int32_t left = static_cast<std::int32_t>(n) * K;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t b = (cost.rounds + i) % n;
                    own[b]              = std::min(limit[b], left);
                    left -= own[b];
                }
            }
            // A drafting row's next draft: 2 past what it verified, as a one-row round's (a copying row's drafter keeps
            // its step cap).
            std::int32_t widest = 0;
            for (std::size_t b = 0; b < n && drafted; ++b) {
                if (copied[b]) { continue; }
                Lane& lane    = lanes_[index[order[b]]];
                lane.step_cap = std::clamp(own[b] + 2, std::min(2, window), window);
                ++lane.policy_rounds;
                widest = std::max(widest, own[b]);
            }
            if (K != 0 && widest == draft_steps && draft_steps < window) { ++cost.saturated; }
        } else {
            ++cost.rounds;
        }
        ++cost.widths[static_cast<std::size_t>(K)];
        report_rows(n, context_bucket(longest_context(sequences)), cost);
        if (K == 0) { return std::nullopt; }
        inkling2::testing::count_dealing(std::span<const std::int32_t>(own.data(), n), steps);
        // Each row's columns: its input and its drafts, and, where the rows' drafts fall short of n x K (a probe or the
        // test's deal past a copy's length), padding to the round's n (K + 1) columns, at most the positions a row's lane has
        // reserved (round_positions; pad_rows): the row's last token again, at positions past its drafts (written as a
        // rejected draft's, never verified).
        std::array<std::int32_t, kMaximumConcurrency> width{};
        std::array<bool, kMaximumConcurrency> rides{};
        for (std::size_t b = 0; b < n; ++b) {
            width[b] = own[b] + 1;
            rides[b] = lanes_[index[order[b]]].penalties; // every column it has is sampled and counted
        }
        if (pad_rows({width.data(), n}, {rides.data(), n}, static_cast<std::int32_t>(n) * (K + 1), drafted ? ik::kDSparkBlock : 1 + steps) != 0) {
            throw std::logic_error("Inkling 2: a round of several rows has more columns than drafts");
        }
        for (std::size_t b = 0; b < n; ++b) {
            for (std::int32_t i = own[b]; i + 1 < width[b]; ++i) {
                drafts[b][static_cast<std::size_t>(i)] =
                    i == 0 ? lanes_[index[order[b]]].tokens[lanes_[index[order[b]]].processed]
                           : drafts[b][static_cast<std::size_t>(i - 1)];
            }
        }
        // The verify call: each row's pending input and its drafts at F .. F + own (and padding), in lane order, n (K + 1)
        // columns.
        CallPlan call;
        call.first.assign(lanes_.size(), 0); // every lane's entry: the call's graph is the same whichever lanes it has
        call.group_width = ik::kDSparkBlock; // a row's widest: one graph for every dealing of the round's columns
        std::array<std::uint32_t, kMaxSampleRows> sample_lanes{}, providers{};
        std::array<std::int32_t, kMaxSampleRows> logit_rows{}, positions{};
        std::array<std::int32_t, kMaximumConcurrency> offset{};
        for (std::size_t b = 0; b < n; ++b) {
            const std::size_t r      = order[b];
            const std::uint32_t lane = index[r];
            const auto F             = static_cast<std::int32_t>(lanes_[lane].processed);
            offset[r]                = static_cast<std::int32_t>(call.tokens.size());
            for (std::int32_t i = 0; i < width[b]; ++i) {
                const auto column = static_cast<std::size_t>(offset[r] + i);
                call.tokens.push_back(i == 0 ? lanes_[lane].tokens[static_cast<std::size_t>(F)]
                                             : drafts[b][static_cast<std::size_t>(i - 1)]);
                call.lane.push_back(static_cast<std::int32_t>(lane));
                call.position.push_back(F + i);
                sample_lanes[column] = lane;
                providers[column]    = static_cast<std::uint32_t>(r);
                logit_rows[column]   = static_cast<std::int32_t>(column);
                positions[column]    = F + i;
            }
        }
        upload(call);
        const auto T = static_cast<std::size_t>(call.columns());
        // Every column samples under its row's reasoning ban (read before the masks are filled, as a one-row round
        // reads it) and mask.
        std::array<runtime::ReasoningBan, kMaximumConcurrency> bans{};
        bool constrained = false;
        for (std::size_t r = 0; r < n && masks != nullptr; ++r) {
            bans[r]     = masks->reasoning_ban(r);
            constrained = constrained || masks->constrained(r);
        }
        stage_sample({sample_lanes.data(), T}, {logit_rows.data(), T}, ops::kSamplePurposeDecode, masks,
                     {positions.data(), T}, false, {providers.data(), T});
        DecodeGraphExecutable& verify = rows_verify_graph(static_cast<std::int32_t>(n), K + 1); // n (K + 1) columns
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        // The forward's graph, then (a constrained row's masks filled while it runs: column i samples under the mask of
        // its position after its drafts 0 .. i - 1) the sample of every column.
        verify.launch(device_.stream);
        std::array<std::uint64_t, kMaximumConcurrency> dead{};
        for (std::size_t b = 0; b < n && constrained; ++b) {
            const std::size_t r = order[b];
            if (!masks->constrained(r)) { continue; }
            fill_masks(*masks, r, static_cast<std::size_t>(offset[r]),
                       std::span<const TokenId>(drafts[b].data(), static_cast<std::size_t>(width[b] - 1)));
            dead[r] = mask_dead_[r];
        }
        launch_sample(T, {logit_rows.data(), T}, ops::kSamplePurposeDecode);
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(T, true);
        float draft_ms = 0, gap_ms = 0, verify_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&draft_ms, round_events_[0], round_events_[1]));
        CUDA_CHECK(cudaEventElapsedTime(&gap_ms, round_events_[1], round_events_[2]));
        CUDA_CHECK(cudaEventElapsedTime(&verify_ms, round_events_[2], round_events_[3]));
        // A round that captured a graph (or evicted one) is no sample of the cost line.
        if (!round_captured_) { ewma(cost.verify_ms[static_cast<std::size_t>(K)], verify_ms); }
        // Each row: its accepted prefix, as a one-row round decides it.
        std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures{};
        std::int32_t committed = 0;
        for (std::size_t b = 0; b < n; ++b) {
            const std::size_t r       = order[b];
            const std::uint32_t idx   = index[r];
            Lane& lane                = lanes_[idx];
            const auto F              = static_cast<std::int32_t>(lane.processed);
            const auto o              = static_cast<std::size_t>(offset[r]);
            const auto licensed       = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
            std::int32_t a            = 0;
            while (a < own[b] && drafts[b][static_cast<std::size_t>(a)] == sampled_tokens_[o + static_cast<std::size_t>(a)] &&
                   failures_[o + static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
                ++a;
            }
            if (copied[b]) {
                // A copying row: its match bucket's acceptance per position and the request's copy statistics (as a
                // one-row copy round's, before a reasoning close cuts the round).
                double& accept = lane.ngram_accept[static_cast<std::size_t>(row_copies_[r].bucket)];
                for (std::int32_t j = 0; j < own[b] && j <= a; ++j) {
                    accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < a ? 1.0 : 0.0);
                }
                if (own[b] != 0) {
                    lane.copy_offer.drop();
                    ++lane.ngram_rounds;
                    lane.ngram_drafted += static_cast<std::uint64_t>(own[b]);
                    lane.ngram_accepted += static_cast<std::uint64_t>(a);
                }
            } else if (drafted) {
                observe_drafts(lane, std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                               own[b], a);
            }
            // The row's round ends at the first reasoning close it draws, and at its budget.
            const std::int32_t matched = a;
            bool closed                = false;
            if (const runtime::ReasoningBan& ban = bans[r]; ban.active()) {
                for (std::int32_t i = 0; i < a; ++i) {
                    if (sampled_tokens_[o + static_cast<std::size_t>(i)] == ban.close) {
                        a      = i;
                        closed = true;
                        break;
                    }
                }
            }
            if (copied[b] && own[b] != 0) { inkling2::testing::count_copy_round(own[b], matched, closed); }
            const std::int32_t kept = std::min(a, licensed - 1);
            runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
            for (std::int32_t i = 0; i <= kept; ++i) {
                if (failures_[o + static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                    failure = failures_[o + static_cast<std::size_t>(i)];
                    break;
                }
            }
            if (failure == runtime::PendingRowFailure::None && (dead[r] & ((std::uint64_t{2} << kept) - 1U)) != 0) {
                failure = runtime::PendingRowFailure::ConstraintDeadEnd;
            }
            if (const std::uint32_t at = unpackable_seen_[idx]; at != kNoPosition) {
                if (at <= static_cast<std::uint32_t>(F + kept)) {
                    if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
                } else {
                    clear_unpackable(idx);
                }
            }
            if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
                lane.prefix.withdraw = true; // as finish_sample does for a plain row
            }
            row_failures[r] = failure;
            ++lane.rounds;
            lane.drafted += static_cast<std::uint64_t>(own[b]);
            lane.accepted += static_cast<std::uint64_t>(kept);
            for (std::int32_t i = 0; i < kept; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
            lane.draft_ms += draft_ms, lane.gap_ms += gap_ms, lane.verify_ms += verify_ms;
            row_counts_[r]      = kept + 1;
            pending_firsts_[r]  = static_cast<std::uint32_t>(F);
            pending_columns_[r] = offset[r];
            std::copy_n(sampled_tokens_.begin() + static_cast<std::ptrdiff_t>(o), kept + 1,
                        round_tokens_.begin() + static_cast<std::ptrdiff_t>(r * kRowStride));
            committed += kept + 1;
        }
        std::copy_n(row_failures.begin(), n, failures_.begin());
        inkling2::testing::count_rows_drafted(n);
        pending_draft_ = {true};
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (!round_captured_) {
            ++cost.draft_samples;
            rate_ms(cost.draft_wall, static_cast<double>(ns) * 1e-6, cost.draft_samples, cost.plain_wall);
            rate(cost.draft_tokens, static_cast<double>(committed), cost.draft_samples);
        }
        for (std::size_t r = 0; r < n; ++r) {
            lanes_[index[r]].decode_ns += ns;
            lanes_[index[r]].decode_share_ns += ns / n;
        }
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {round_tokens_.data(), n * kRowStride},
                                     timing_since(start), {failures_.data(), n}, {row_counts_.data(), n}, kRowStride);
    }

DecodeGraphExecutable& ProgramImpl::rows_draft_graph(std::int32_t rows, std::int32_t steps, std::int32_t launch) {
    if (dflash2_) { steps = DFlash2Drafter::kDrafts; } // its whole block, whatever the round verifies
    if (dflash2_) { launch = 0; }                      // the launch width is DSpark's attention
    const std::uint64_t key = (1ULL << 63) | (1ULL << 60) | static_cast<std::uint64_t>(launch) << 16 |
                              static_cast<std::uint64_t>(rows) << 8 | static_cast<std::uint32_t>(steps);
    return rows_graph(key, [&] {
        if (dflash2_) {
            dflash2_->draft(device_.stream, rows);
            dflash2_->download(device_.stream, rows);
        } else {
            drafter_->draft(steps, device_.stream, rows, launch);
            drafter_->download(steps, device_.stream, rows);
        }
    });
}

DecodeGraphExecutable& ProgramImpl::draft_graph(std::int32_t steps, std::int32_t launch) {
    if (dflash2_) { steps = DFlash2Drafter::kDrafts; } // its whole block, whatever the round verifies
    if (dflash2_) { launch = 0; }                      // the launch width is DSpark's attention
    const std::int32_t slot = steps | launch << 8;
    auto found = draft_graphs_.find(slot);
    if (found == draft_graphs_.end()) {
        DecodeGraphDefinition definition;
        definition.capture(device_.stream, [&] {
            if (dflash2_) {
                dflash2_->draft(device_.stream);
                dflash2_->download(device_.stream);
            } else {
                drafter_->draft(steps, device_.stream, 1, launch);
                drafter_->download(steps, device_.stream);
            }
        });
        DecodeGraphExecutable exec;
        instantiate_graph(exec, definition, 1ULL << 59 | static_cast<std::uint32_t>(slot));
        found = draft_graphs_.emplace(slot, std::move(exec)).first;
    }
    return found->second;
}

DecodeGraphExecutable& ProgramImpl::verify_graph(std::uint32_t lane, std::int32_t columns, bool sample) {
    const std::uint64_t key = (1ULL << 63) | (sample ? 0ULL : kForwardOnlyGraph) |
                              static_cast<std::uint64_t>(lane) << 32 | static_cast<std::uint32_t>(columns);
    auto found = graphs_.find(key);
    if (found == graphs_.end()) {
        std::vector<std::int32_t> identity(static_cast<std::size_t>(columns));
        for (std::int32_t i = 0; i < columns; ++i) { identity[static_cast<std::size_t>(i)] = i; }
        DecodeGraphDefinition definition;
        definition.capture(device_.stream, [&] {
            run_decode_call(columns, DraftContext::Commit);
            if (sample) { launch_sample(static_cast<std::size_t>(columns), identity, ops::kSamplePurposeDecode); }
        });
        DecodeGraphExecutable exec;
        instantiate_graph(exec, definition, key);
        found = graphs_.emplace(key, std::move(exec)).first;
    }
    return found->second;
}

void ProgramImpl::report_rounds(const Lane& lane) const noexcept {
    if ((!drafting() && copy_window() == 0) || lane.rounds == 0 || !o_.diagnostics.callback) { return; }
    try {
        const double n = static_cast<double>(lane.rounds);
        char text[320];
        std::snprintf(text, sizeof(text),
                      "Inkling 2 %s: %llu rounds (%llu plain), %llu of %llu drafts accepted; a round's draft "
                      "%.3f ms, host gap %.3f ms, verify call %.3f ms (device means); %llu rounds of several rows "
                      "plain by the rates",
                      dflash2_ ? "DFlash2" : drafter_ ? "DSpark" : "n-gram copies",
                      static_cast<unsigned long long>(lane.rounds), static_cast<unsigned long long>(lane.fallback),
                      static_cast<unsigned long long>(lane.accepted), static_cast<unsigned long long>(lane.drafted),
                      lane.draft_ms / n, lane.gap_ms / n, lane.verify_ms / n,
                      static_cast<unsigned long long>(lane.rates_plain));
        std::string message = text;
        if (copy_window() != 0) {
            message += "; of them n-gram copies: " + std::to_string(lane.ngram_rounds) + " rounds, " +
                       std::to_string(lane.ngram_accepted) + " of " + std::to_string(lane.ngram_drafted) +
                       " drafts accepted";
            // The copy policy's measured one-row round times at the lane's context (host ms, start to batch).
            const OneRowCost& cost = one_row_cost_[context_bucket(lane.processed)];
            char costs[96];
            std::snprintf(costs, sizeof(costs), "; one-row round ms: plain %.3f, drafter %.3f, copy by columns",
                          cost.plain_ms, cost.drafter_mean_ms);
            message += costs;
            for (std::size_t w = 2; w < cost.copy_ms.size(); ++w) {
                if (cost.copy_n[w] == 0) { continue; }
                std::snprintf(costs, sizeof(costs), " %zu:%.3f", w, cost.copy_ms[w]);
                message += costs;
            }
            message += ", drafter by columns";
            for (std::size_t w = 2; w < cost.drafter_ms.size(); ++w) {
                if (cost.drafter_n[w] == 0) { continue; }
                std::snprintf(costs, sizeof(costs), " %zu:%.3f", w, cost.drafter_ms[w]);
                message += costs;
            }
        }
        message += "; accepted/verified by probability decile:";
        for (std::size_t i = 0; i < lane.decile_verified.size(); ++i) {
            message += " " + std::to_string(lane.decile_accepted[i]) + "/" + std::to_string(lane.decile_verified[i]);
        }
        o_.diagnostics.callback(Diagnostic{.level = DiagnosticLevel::Debug, .message = message});
    } catch (...) {}
}

void ProgramImpl::speculative_of(const Lane& lane, CommitRowResult& row) const {
    if (!drafting() && copy_window() == 0) { return; }
    row.speculative_counters = {lane.rounds, lane.drafted, lane.accepted, lane.fallback};
    SpeculativeStats& s      = row.speculative;
    s.backend                = dflash2_ ? SpeculativeBackend::DFlash2
                               : drafter_ ? SpeculativeBackend::DSpark
                                          : SpeculativeBackend::None;
    s.enabled                = true;
    s.draft_window           = drafting() ? o_.draft_tokens : 0U;
    s.rounds                 = lane.rounds;
    s.drafted_tokens         = lane.drafted;
    s.accepted_tokens        = lane.accepted;
    s.fallback_steps         = lane.fallback;
    s.ngram_rounds           = lane.ngram_rounds;
    s.ngram_drafted_tokens   = lane.ngram_drafted;
    s.ngram_accepted_tokens  = lane.ngram_accepted;
    s.tree_rounds                     = lane.tree_rounds;
    s.tree_side_rounds                = lane.tree_side_rounds;
    s.tree_side_accepted_tokens       = lane.tree_side_accepted;
    s.ngram_tree_rounds               = lane.ngram_tree_rounds;
    s.ngram_tree_side_rounds          = lane.ngram_tree_side_rounds;
    s.ngram_tree_side_accepted_tokens = lane.ngram_tree_side_accepted;
    s.accepted_per_position.assign(lane.accepted_at.begin(),
                                   lane.accepted_at.begin() + std::max(s.draft_window, copy_window()));
}

} // namespace infernix::models::inkling2::detail
