#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

PendingBatch ProgramImpl::decode_dspark(SequenceHandle sequence, std::uint32_t remaining, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        const auto F              = static_cast<std::int32_t>(lane.processed);
        // Drafts whose positions fit the context and whose round (drafts + 1 tokens) fits the row's budget.
        // With the calibrated length the Markov head drafts at most two more steps than the last round verified (each
        // step reads the whole folded vocabulary): room for the policy's probe of one more.
        // DFlash2 drafts its whole block at one cost: every draft up to --draft-tokens.
        const std::int32_t most = o_.draft_tokens_auto && !dflash2_ ? lane.step_cap : static_cast<std::int32_t>(o_.draft_tokens);
        const std::int32_t steps =
            std::min({most, static_cast<std::int32_t>(o_.max_context) - 1 - F,
                      static_cast<std::int32_t>(std::min<std::uint32_t>(remaining - 1U, ops::inkling2::kMarkovSteps))});
        // The drafts: the block, the head over its rows and the Markov steps, read back before the verify call. The
        // block's rows F .. F + 7 go to the full layer's pages first (mapped here: the verify call maps no more).
        map_lane_pages(index, F + ops::inkling2::kDSparkBlock);
        const ops::inkling2::DSparkRound round{F, lane.tokens[static_cast<std::size_t>(F)], static_cast<std::int32_t>(index)};
        if (dflash2_) {
            const ops::SamplingConfig draw = dflash2_draw(lane);
            dflash2_->stage(round, &draw);
        } else {
            drafter_->stage(round);
        }
        // The full layer's launch width for this anchor's context (0: the whole launch; DFlash2 launches whole).
        const std::int32_t launch =
            dflash2_ ? 0 : drafter_->full_launch_splits(std::span<const std::int32_t>(&F, 1));
        CUDA_CHECK(cudaEventRecord(round_events_[0], device_.stream));
        if (o_.use_cuda_graph) {
            draft_graph(steps, launch).launch(device_.stream);
        } else if (dflash2_) {
            dflash2_->draft(device_.stream);
            dflash2_->download(device_.stream);
        } else {
            drafter_->draft(steps, device_.stream, 1, launch);
            drafter_->download(steps, device_.stream);
        }
        CUDA_CHECK(cudaEventRecord(round_events_[1], device_.stream));
        {
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        // The copy policy's and the DFlash2 tree policy's draft part.
        const std::uint64_t draft_ns = copy_window() != 0 || neural_trees() ? elapsed_ns(start) : 0U;
        std::array<TokenId, ops::inkling2::kMarkovSteps> drafts{};
        std::array<float, ops::inkling2::kMarkovSteps> probabilities{};
        for (std::int32_t i = 0; i < steps; ++i) {
            drafts[static_cast<std::size_t>(i)]        = dflash2_ ? dflash2_->host_tokens()[i] : drafter_->host_tokens()[i];
            probabilities[static_cast<std::size_t>(i)] =
                dflash2_ ? dflash2_->host_probabilities()[i] : drafter_->host_probabilities()[i];
            stage_draft(drafts[static_cast<std::size_t>(i)], probabilities[static_cast<std::size_t>(i)]);
        }
        std::int32_t k = steps;
        if (o_.draft_tokens_auto) {
            const std::span<const float> drafted(probabilities.data(), static_cast<std::size_t>(steps));
            if (dflash2_) {
                const ContextCost c = dflash2_cost(lane.processed);
                k = runtime::speculative::calibrated_draft_length(lane.calibration, drafted, steps, c.per_draft,
                                   c.proposal, c.verify);
            } else {
                k = runtime::speculative::calibrated_draft_length(lane.calibration, drafted, steps, kDraftCost,
                                   kProposalCost);
            }
            if (++lane.policy_rounds % kProbeInterval == 0) { k = std::min(k + 1, steps); }
            const auto window = static_cast<std::int32_t>(o_.draft_tokens);
            lane.step_cap     = std::clamp(k + 2, std::min(2, window), window);
        }
        // --draft-tree-nodes: a tree over the k drafts where the policy takes one (a grammar's row verifies its chain).
        // Its main chain is the draft's k drafts (build_tree's coupled draws under the row's staged draw), checked: a
        // tree that does not hold them verifies the chain instead.
        if (neural_trees() && !lane.penalties && !(masks != nullptr && masks->constrained(0))) {
            if (const NeuralTreeShape shape = neural_tree_choice(lane, k); shape.paths != 0) {
                dflash2_->build_tree(k, shape.nodes, shape.paths, device_.stream);
                {
                    const auto wait = Clock::now();
                    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
                    wait_ns_ += elapsed_ns(wait);
                }
                const ops::SpeculativeTreeRow& row = dflash2_->host_tree_row();
                const std::int32_t* tree_drafts    = dflash2_->host_tree_drafts();
                bool holds = row.tree != 0 && row.paths >= 2 && row.paths <= shape.paths && row.nodes >= k + 2 &&
                             row.nodes <= shape.nodes && row.main_depth == k && row.path_length[0] == k + 1;
                for (std::int32_t i = 1; holds && i <= k; ++i) {
                    const std::int32_t c = row.path_columns[0][i];
                    holds = c >= 1 && c < row.nodes && tree_drafts[c - 1] == drafts[static_cast<std::size_t>(i - 1)];
                }
                if (holds) {
                    return decode_tree(sequence, row, {tree_drafts, static_cast<std::size_t>(row.nodes - 1)},
        {.neural      = true,
         .chain       = k,
         .remaining   = remaining,
         .confidences = {probabilities.data(), static_cast<std::size_t>(steps)}},
        masks, start);
                }
            }
        }
        // The verify call: the pending input and the k drafts at F .. F + k, every column sampled as decoding would.
        CallPlan call;
        call.first.assign(index + 1, 0);
        const std::int32_t columns = k + 1;
        std::array<std::uint32_t, kMaximumConcurrency> rows{};
        std::array<std::int32_t, kMaximumConcurrency> logit_rows{}, positions{};
        for (std::int32_t i = 0; i < columns; ++i) {
            call.tokens.push_back(i == 0 ? lane.tokens[static_cast<std::size_t>(F)] : drafts[static_cast<std::size_t>(i - 1)]);
            call.lane.push_back(static_cast<std::int32_t>(index));
            call.position.push_back(F + i);
            rows[static_cast<std::size_t>(i)]       = index;
            logit_rows[static_cast<std::size_t>(i)] = i;
            positions[static_cast<std::size_t>(i)]  = F + i;
        }
        upload(call);
        const auto n = static_cast<std::size_t>(columns);
        // Every column samples under the row's reasoning ban (an open reasoning excludes its end tokens).
        const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
        stage_sample({rows.data(), n}, {logit_rows.data(), n}, ops::kSamplePurposeDecode, masks, {positions.data(), n},
                     true);
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        // A constrained row: column i samples under the mask of its position after drafts 0 .. i - 1 (an illegal draft
        // leaves the columns after it a filler: its own column's draw differs from it, so none of them is accepted). The
        // matcher walks the drafts while the verify forward runs; the sample follows the masks' upload.
        std::uint64_t dead = 0;
        const bool constrained = masks != nullptr && masks->constrained(0);
        if (constrained) {
            if (o_.use_cuda_graph) {
                verify_graph(index, columns, false).launch(device_.stream);
            } else {
                run_decode_call(columns, DraftContext::Commit);
            }
            fill_masks(*masks, 0, 0, std::span<const TokenId>(drafts.data(), static_cast<std::size_t>(k)));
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
            float draft = 0, gap = 0, verify = 0;
            CUDA_CHECK(cudaEventElapsedTime(&draft, round_events_[0], round_events_[1]));
            CUDA_CHECK(cudaEventElapsedTime(&gap, round_events_[1], round_events_[2]));
            CUDA_CHECK(cudaEventElapsedTime(&verify, round_events_[2], round_events_[3]));
            lane.draft_ms += draft, lane.gap_ms += gap, lane.verify_ms += verify;
        }
        // The accepted prefix: draft i stands while it equals the target's own draw at its position.
        std::int32_t a = 0;
        while (a < k && drafts[static_cast<std::size_t>(a)] == sampled_tokens_[static_cast<std::size_t>(a)] &&
               failures_[static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
            ++a;
        }
        observe_drafts(lane, std::span<const float>(probabilities.data(), static_cast<std::size_t>(steps)), k, a);
        if (dflash2_ && a < k && inkling2::testing::tree_probe()) {
            // The tree probe (test_taps.h): the target's token's rank among the head's alternates to the draft at the
            // rejected position, and whether that draft was the round's least confident.
            std::array<std::int32_t, DFlash2Drafter::kCandidates> candidates{};
            dflash2_->download_candidates(0, a, candidates.data(), device_.stream);
            const TokenId drawn = sampled_tokens_[static_cast<std::size_t>(a)];
            std::int32_t rank = -1, alternates = 0;
            for (const std::int32_t c : candidates) {
                if (c == drafts[static_cast<std::size_t>(a)]) { continue; }
                if (c == drawn) {
                    rank = alternates;
                    break;
                }
                ++alternates;
            }
            const auto verified = probabilities.begin() + std::min<std::ptrdiff_t>(k, static_cast<std::ptrdiff_t>(steps));
            const bool least    = std::min_element(probabilities.begin(), verified) - probabilities.begin() == a;
            inkling2::testing::count_neural_probe(a, rank, least);
        }
        // The round ends at the first reasoning close it draws: later columns sampled under the ban the close lifts.
        if (ban.active()) {
            for (std::int32_t i = 0; i < a; ++i) {
                if (sampled_tokens_[static_cast<std::size_t>(i)] == ban.close) {
                    a = i;
                    break;
                }
            }
        }
        // A kept column's failure (0 .. a) fails the request; a cut column's does not count. Under a grammar a column
        // past a drafted close can have no legal token outside the ban it still samples under (the tool-call opener the
        // ban withholds while thinking is open, after a drafted close and a tool's name): its draw is discarded.
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        for (std::int32_t i = 0; i <= a; ++i) {
            if (failures_[static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                failure = failures_[static_cast<std::size_t>(i)];
                break;
            }
        }
        // A dead position among the kept ones (0 .. a) fails the request as plain decoding would.
        if (failure == runtime::PendingRowFailure::None && (dead & ((std::uint64_t{2} << a) - 1U)) != 0) {
            failure = runtime::PendingRowFailure::ConstraintDeadEnd;
        }
        // bf16p: a row with no packed form at a kept position (the anchor's F .. F + a) fails the request as plain
        // decoding would; one at a rejected draft's position is forgotten (the next calls rewrite that row).
        if (const std::uint32_t at = unpackable_seen_[index]; at != kNoPosition) {
            if (at <= static_cast<std::uint32_t>(F + a)) {
                if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
            } else {
                clear_unpackable(index);
            }
        }
        failures_[0] = failure;
        if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
            lane.prefix.withdraw = true; // as finish_sample does for a plain row
        }
        ++lane.rounds;
        lane.drafted += static_cast<std::uint64_t>(k);
        lane.accepted += static_cast<std::uint64_t>(a);
        for (std::int32_t i = 0; i < a; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
        row_counts_[0] = a + 1;
        std::copy_n(sampled_tokens_.begin(), a + 1, round_tokens_.begin());
        count_kept(index, a + 1);
        pending_draft_      = {true};
        pending_firsts_[0]  = static_cast<std::uint32_t>(F);
        pending_columns_[0] = 0;
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (copy_window() != 0 || neural_trees()) { observe_drafter_round(lane, columns, a + 1, draft_ns, ns); }
        lane.decode_ns += ns;
        lane.decode_share_ns += ns;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), kRowStride},
      timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, kRowStride);
    }

} // namespace infernix::models::inkling2::detail
