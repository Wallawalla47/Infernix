#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

void ProgramImpl::build_tree_rings() {
    namespace ik                       = ops::inkling2;
    const StateLayout& layout          = forward_.layout();
    const std::int64_t lane_bytes      = layout.lane_words * 2;
    auto* images                       = static_cast<std::uint8_t*>(images_.p);
    constexpr std::int32_t kWindowRing = ik::kWindowRingPages * ik::kKeyUnit;
    std::vector<ik::LaneRing> rings;
    for (const VisitState& v : layout.visits) {
        for (const auto [first, second] : {std::pair{v.key_ring, v.value_ring}, std::pair{v.attention_ring, v.mlp_ring}}) {
            rings.push_back({.base        = images + first * 2,
                             .lane_stride = lane_bytes,
                             .head_stride = (second - first) * 2,
                             .heads       = 2,
                             .ring_rows   = ik::kRingPositions,
                             .row_bytes   = static_cast<std::int32_t>((second - first) * 2 / ik::kRingPositions)});
        }
        if (v.window_k >= 0) {
            const std::int64_t head = std::int64_t{kWindowRing} * ik::kHeadDim; // a head's words
            if (v.window_v != v.window_k + head * ik::kKvHeads) {
                throw std::logic_error("Inkling 2: a window's V does not follow its K");
            }
            rings.push_back({.base        = images + v.window_k * 2,
                             .lane_stride = lane_bytes,
                             .head_stride = head * 2,
                             .heads       = 2 * ik::kKvHeads,
                             .ring_rows   = kWindowRing,
                             .row_bytes   = ik::kHeadDim * 2});
        }
    }
    if (window_codes_.p != nullptr) {
        const ik::KvRowBytes bytes = ik::kv_row_bytes(o_.window_codec); // K and V rows alike (window_code_bytes)
        const std::int32_t heads   = 2 * layout.sliding_visits * ik::kKvHeads;
        const auto plane = [&](void* base, std::int64_t lane_stride, std::int32_t row) {
            rings.push_back({.base        = static_cast<std::uint8_t*>(base),
                             .lane_stride = lane_stride,
                             .head_stride = std::int64_t{kWindowRing} * row,
                             .heads       = heads,
                             .ring_rows   = kWindowRing,
                             .row_bytes   = row});
        };
        plane(window_codes_.p, window_code_bytes(layout, o_.window_codec), static_cast<std::int32_t>(bytes.key_code));
        plane(window_side_.p, window_side_bytes(layout, o_.window_codec), static_cast<std::int32_t>(bytes.key_side));
    }
    const auto upload_rings = [](const std::vector<ik::LaneRing>& from, DeviceBuffer& to, std::int32_t& count,
                                 std::int32_t& largest) {
        count   = static_cast<std::int32_t>(from.size());
        largest = 0;
        for (const ik::LaneRing& r : from) { largest = std::max(largest, r.ring_rows); }
        if (from.empty()) { return; }
        to = DeviceBuffer(sizeof(ik::LaneRing) * from.size());
        CUDA_CHECK(cudaMemcpy(to.p, from.data(), sizeof(ik::LaneRing) * from.size(), cudaMemcpyHostToDevice));
    };
    upload_rings(rings, tree_rings_, tree_ring_count_, tree_largest_ring_);
    if (drafter_) { upload_rings(drafter_->lane_rings(), dspark_rings_, dspark_ring_count_, dspark_largest_ring_); }
    std::vector<std::int32_t> ids(lanes_.size() * kCopyStride);
    for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(i / kCopyStride); }
    lane_ids_ = DeviceBuffer(4 * ids.size());
    CUDA_CHECK(cudaMemcpy(lane_ids_.p, ids.data(), 4 * ids.size(), cudaMemcpyHostToDevice));
}

void ProgramImpl::sync_shadows(std::uint32_t index, std::int32_t count, std::int32_t F, std::int32_t end) {
    namespace ik       = ops::inkling2;
    const Lane& lane   = lanes_[index];
    LaneKv& kv         = kv_lanes_[index];
    const auto N       = static_cast<std::uint32_t>(lanes_.size());
    const cudaStream_t s = device_.stream;
    map_lane_pages(index, end);
    const auto first_page = static_cast<std::uint32_t>(F / ik::kKeyUnit);
    const auto last_page  = static_cast<std::uint32_t>((end - 1) / ik::kKeyUnit);
    const std::uint32_t pages = last_page - first_page + 1U;
    if (count < 1 || static_cast<std::uint32_t>(count) > shadows_ || pages > 2U || last_page >= kv.mapped) {
        throw std::logic_error("Inkling 2: a tree round outside its shadow lanes or pages");
    }
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> cow;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
        if (!kv.pages[p].valid()) { throw std::logic_error("Inkling 2: a tree round writes a page its lane does not own"); }
    }
    for (std::int32_t k = 0; k < count; ++k) {
        const auto shadow   = static_cast<std::size_t>(k);
        const KVExecutionRowHandle row = kv_rows_[N + shadow].handle();
        const Tensor from   = tables_->row(kv_rows_[index].handle());
        const Tensor to     = tables_->row(row);
        CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, 4ULL * (last_page + 1U), cudaMemcpyDeviceToDevice, s));
        const auto own = std::span<const DeviceKVPageLease>(shadow_pages_).subspan(2U * shadow, pages);
        tables_->publish(row, first_page, own, s);
        for (std::uint32_t p = 0; p < pages; ++p) { cow.emplace_back(kv.pages[first_page + p].handle(), own[p].handle()); }
        Shadow& state  = shadow_state_[shadow];
        const bool full = state.owner != static_cast<std::int32_t>(index) || state.epoch != lane.epoch || state.synced > static_cast<std::uint32_t>(F);
        const ik::LaneCopyArgs args{.rings        = static_cast<const ik::LaneRing*>(tree_rings_.p),
                                    .count        = tree_ring_count_,
                                    .largest_ring = tree_largest_ring_,
                                    .source       = static_cast<std::int32_t>(index),
                                    .target       = static_cast<std::int32_t>(N + shadow),
                                    .first        = full ? 0 : static_cast<std::int32_t>(state.synced),
                                    .end          = full ? std::max(F, ik::kRingPositions) : F}; // a short text fills part of its windows
        ik::copy_lane_positions(args, s);
        inkling2::testing::count_shadow_sync(full);
        state = {.owner = static_cast<std::int32_t>(index), .epoch = lane.epoch, .synced = static_cast<std::uint32_t>(F)};
    }
    (void)pool_->copy_pages(cow, s);
}

void ProgramImpl::promote_shadow(std::uint32_t index, std::int32_t shadow, std::int32_t F, std::int32_t end, std::int32_t width) {
    namespace ik         = ops::inkling2;
    const cudaStream_t s = device_.stream;
    const auto from      = static_cast<std::int32_t>(lanes_.size()) + shadow;
    for (const auto& [rings, count, largest] :
         {std::tuple{&tree_rings_, tree_ring_count_, tree_largest_ring_},
          std::tuple{&dspark_rings_, dspark_ring_count_, dspark_largest_ring_}}) {
        if (count == 0) { continue; }
        ik::copy_lane_positions({.rings        = static_cast<const ik::LaneRing*>(rings->p),
                                 .count        = count,
                                 .largest_ring = largest,
                                 .source       = from,
                                 .target       = static_cast<std::int32_t>(index),
                                 .first        = F,
                                 .end          = end},
                                s);
    }
    LaneKv& kv            = kv_lanes_[index];
    const auto first_page = static_cast<std::uint32_t>(F / ik::kKeyUnit);
    const auto last_page  = static_cast<std::uint32_t>((F + width - 1) / ik::kKeyUnit);
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> back;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
        back.emplace_back(shadow_pages_[2U * static_cast<std::size_t>(shadow) + (p - first_page)].handle(),
                          kv.pages[p].handle());
    }
    (void)pool_->copy_pages(back, s);
}

double ProgramImpl::tree_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t columns, bool neural, std::int32_t width) const noexcept {
        const auto& ms = neural ? cost.neural_tree_ms : cost.tree_ms;
        const auto& n  = neural ? cost.neural_tree_n : cost.tree_n;
        columns        = std::min(columns, kTreeCostColumns - 1);
        if (n[columns] != 0) { return ms[columns]; }
        std::size_t below = 0, above = 0;
        for (std::size_t c = 2; c < kTreeCostColumns; ++c) {
            if (n[c] == 0) { continue; }
            if (c < columns) { below = c; }
            if (c > columns && above == 0) { above = c; }
        }
        if (below != 0 && above != 0) {
            const double t = static_cast<double>(columns - below) / static_cast<double>(above - below);
            return (1.0 - t) * ms[below] + t * ms[above];
        }
        // A verified column's cost: the measured copy widths' slope (narrowest to widest), at least the prior's.
        const double unit = plain_unit(cost, processed);
        double slope      = unit * kDraftCost;
        std::size_t narrow = 0, wide = 0;
        for (std::size_t w = 2; w < kCopyCostColumns; ++w) {
            if (cost.copy_n[w] == 0) { continue; }
            if (narrow == 0) { narrow = w; }
            wide = w;
        }
        if (wide > narrow) {
            slope = std::max(slope, (cost.copy_ms[wide] - cost.copy_ms[narrow]) / static_cast<double>(wide - narrow));
        }
        if (const std::size_t at = below != 0 ? below : above; at != 0) {
            return std::max(unit, ms[at] + slope * (static_cast<double>(columns) - static_cast<double>(at)));
        }
        const auto w     = static_cast<std::size_t>(std::clamp(width, 2, static_cast<std::int32_t>(kCopyStride)));
        const double base = neural ? drafter_round_estimate(cost, processed, w) : copy_estimate(cost, processed, w);
        return base + slope * (static_cast<double>(columns) - static_cast<double>(w));
    }

runtime::speculative::NgramTree ProgramImpl::ngram_tree_for(std::uint32_t index, std::uint32_t remaining) {
    using runtime::speculative::NgramTree;
    const inkling2::testing::TreePolicy policy = inkling2::testing::tree_policy();
    Lane& lane = lanes_[index];
    if (policy == inkling2::testing::TreePolicy::Never || copy_count_ < 2 || remaining < 3) { return {}; }
    const auto copy             = static_cast<std::uint32_t>(copy_count_);
    const std::uint32_t paths   = 1U + shadows_;
    // (at most --ngram-tree-nodes - 2 deep, so a side path has a column beside the main chain: a full window's copy,
    // 15 drafts, would otherwise leave a 16-node tree no room and never form one)
    const std::uint32_t depth   = std::min({copy, remaining - 1U, kCopyStride - 1U, o_.ngram_tree_nodes - 2U,
                                            static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxPathLength - 1)});
    if (depth < 2) { return {}; }
    std::vector<runtime::speculative::NgramMatch> candidates{runtime::speculative::NgramMatch{
        .tokens = std::vector<TokenId>(copy_drafts_.begin(), copy_drafts_.begin() + static_cast<std::ptrdiff_t>(copy)),
        .matched = 0}};
    // (the first candidate is usually the copy's own source again: build_ngram_tree drops the repeat)
    for (auto& other : proposers_[index]->propose_candidates(lane.tokens, depth, o_.ngram_min_match, 2U * paths + 1U)) {
        candidates.push_back(std::move(other));
    }
    if (candidates.size() < 2) { return {}; }
    const OneRowCost& cost = one_row_cost(lane.processed);
    const double p         = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
    double best_score      = -1.0;
    runtime::speculative::NgramTree best;
    for (std::uint32_t r = 2; r <= paths; ++r) {
        const std::uint32_t nodes = std::min(o_.ngram_tree_nodes, r * (depth + 1U));
        if (nodes < depth + 2U) { continue; }
        runtime::speculative::NgramTree tree = runtime::speculative::build_ngram_tree(candidates, {.depth = depth, .nodes = nodes, .paths = r}, vocab_);
        if (!tree.tree()) { continue; }
        std::int32_t W = 0;
        for (std::int32_t q = 0; q < tree.row.paths; ++q) { W = std::max<std::int32_t>(W, tree.row.path_length[q]); }
        const double score = lane.ngram_tree_gain * copy_tokens(p, tree.row.main_depth) /
                             tree_estimate(cost, lane.processed, static_cast<std::size_t>(tree.row.paths * W), false, W);
        if (score > best_score) {
            best_score = score;
            best       = std::move(tree);
        }
    }
    if (!best.tree() || policy == inkling2::testing::TreePolicy::Always) { return best; }
    // A probe takes what the estimates did not choose (both stay measured).
    const double alone = copy_tokens(p, copy_count_) / copy_estimate(cost, lane.processed, copy + 1U);
    return ngram_tree_probes_.take(best_score > alone) ? std::move(best) : runtime::speculative::NgramTree{};
}

ProgramImpl::NeuralTreeShape ProgramImpl::neural_tree_choice(Lane& lane, std::int32_t k) {
    if (k < 1) { return {}; }
    const std::int32_t W     = k + 1;
    const auto paths         = static_cast<std::int32_t>(1U + shadows_);
    const std::int32_t nodes = std::min(static_cast<std::int32_t>(o_.draft_tree_nodes), 1 + paths * k);
    if (nodes < k + 2) { return {}; }
    const NeuralTreeShape shape{paths, nodes};
    if (const inkling2::testing::TreePolicy policy = inkling2::testing::tree_policy();
        policy != inkling2::testing::TreePolicy::Cost) {
        return policy == inkling2::testing::TreePolicy::Always ? shape : NeuralTreeShape{};
    }
    const OneRowCost& cost = one_row_cost(lane.processed);
    const double chain     = 1.0 / drafter_round_estimate(cost, lane.processed, static_cast<std::size_t>(W));
    const double tree =
        lane.neural_tree_gain / tree_estimate(cost, lane.processed, static_cast<std::size_t>(paths * W), true, W);
    return neural_tree_probes_.take(tree > chain * (1.0 + kCopyMargin)) ? shape : NeuralTreeShape{};
}

PendingBatch ProgramImpl::decode_tree(SequenceHandle sequence, const ops::SpeculativeTreeRow& row, std::span<const TokenId> drafts, const TreeRound& round, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        const auto F              = static_cast<std::int32_t>(lane.processed);
        const std::int32_t R      = row.paths;
        const std::int32_t N      = row.nodes;
        std::int32_t W            = 2;
        for (std::int32_t r = 0; r < R; ++r) { W = std::max<std::int32_t>(W, row.path_length[r]); }
        if (R < 2 || R > static_cast<std::int32_t>(1U + shadows_) || N < 3 || static_cast<std::size_t>(N - 1) > drafts.size() ||
            W > static_cast<std::int32_t>(round.neural ? kRowStride : kCopyStride) || F + W > static_cast<std::int32_t>(o_.max_context)) {
            throw std::logic_error("Inkling 2: a tree round outside its plan");
        }
        // Each path's columns: the pending input, its drafts, then its last token again to the round's width (written at
        // positions past its drafts as a rejected draft's, never verified).
        std::array<std::array<TokenId, kCopyStride>, kMaxTreePaths> path{};
        for (std::int32_t r = 0; r < R; ++r) {
            auto& tokens = path[static_cast<std::size_t>(r)];
            tokens[0]    = lane.tokens[static_cast<std::size_t>(F)];
            for (std::int32_t i = 1; i < W; ++i) {
                tokens[static_cast<std::size_t>(i)] =
                    i < row.path_length[r] ? drafts[static_cast<std::size_t>(row.path_columns[r][i] - 1)]
              : tokens[static_cast<std::size_t>(i - 1)];
            }
        }
        // The verify call: row r's W columns at F .. F + W - 1 on its lane (the row's, then shadow r - 1), every column
        // sampled as the row's plain decoding at its position.
        CallPlan call;
        call.first.assign(physical_lanes_, 0);
        call.group_width = ops::inkling2::kDSparkBlock; // a round of several rows' call: its graph
        std::array<std::uint32_t, kMaxSampleRows> sample_lanes{};
        std::array<std::int32_t, kMaxSampleRows> logit_rows{}, positions{};
        for (std::int32_t r = 0; r < R; ++r) {
            const auto physical = static_cast<std::int32_t>(r == 0 ? index : lanes_.size() + static_cast<std::size_t>(r - 1));
            for (std::int32_t i = 0; i < W; ++i) {
                const auto column = static_cast<std::size_t>(r * W + i);
                call.tokens.push_back(path[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)]);
                call.lane.push_back(physical);
                call.position.push_back(F + i);
                sample_lanes[column] = index;
                logit_rows[column]   = static_cast<std::int32_t>(column);
                positions[column]    = F + i;
            }
        }
        if (prefix_) { order_after_cache(call); } // a restore of the lane lands before the shadows read it
        sync_shadows(index, R - 1, F, F + W);
        upload(call);
        const auto T = static_cast<std::size_t>(R * W);
        const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
        stage_sample({sample_lanes.data(), T}, {logit_rows.data(), T}, ops::kSamplePurposeDecode, masks,
                     {positions.data(), T}, true);
        DecodeGraphExecutable* verify = o_.use_cuda_graph ? &rows_verify_graph(R, W) : nullptr; // a capture first: untimed
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        if (verify != nullptr) {
            verify->launch(device_.stream);
        } else {
            run_decode_call(R * W, DraftContext::Commit);
        }
        launch_sample(T, {logit_rows.data(), T}, ops::kSamplePurposeDecode);
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(T, true);
        {
            float draft = 0, gap = 0, verify_ms = 0;
            if (round.neural) {
                CUDA_CHECK(cudaEventElapsedTime(&draft, round_events_[0], round_events_[1]));
                CUDA_CHECK(cudaEventElapsedTime(&gap, round_events_[1], round_events_[2]));
            }
            CUDA_CHECK(cudaEventElapsedTime(&verify_ms, round_events_[2], round_events_[3]));
            lane.draft_ms += draft, lane.gap_ms += gap, lane.verify_ms += verify_ms;
        }
        // Each path's accepted drafts (a draft stands while it equals the target's draw at the column before it); the
        // longest path wins, the main chain on a tie.
        std::array<std::int32_t, kMaxTreePaths> accepted{};
        std::int32_t best = 0;
        for (std::int32_t r = 0; r < R; ++r) {
            const auto o = static_cast<std::size_t>(r * W);
            std::int32_t a = 0;
            while (a + 1 < row.path_length[r] &&
                   path[static_cast<std::size_t>(r)][static_cast<std::size_t>(a + 1)] == sampled_tokens_[o + static_cast<std::size_t>(a)] &&
                   failures_[o + static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
                ++a;
            }
            accepted[static_cast<std::size_t>(r)] = a;
            if (a > accepted[static_cast<std::size_t>(best)]) { best = r; }
        }
        const auto o = static_cast<std::size_t>(best * W);
        std::int32_t a = accepted[static_cast<std::size_t>(best)];
        // As a chain round's: the round ends at the first reasoning close it draws (and at the budget), and a kept column's
        // failure fails the request (a cut column's does not count).
        bool closed = false;
        if (ban.active()) {
            for (std::int32_t i = 0; i < a; ++i) {
                if (sampled_tokens_[o + static_cast<std::size_t>(i)] == ban.close) {
                    a      = i;
                    closed = true;
                    break;
                }
            }
        }
        const std::int32_t kept = std::min(a, static_cast<std::int32_t>(round.remaining) - 1);
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        for (std::int32_t i = 0; i <= kept; ++i) {
            if (failures_[o + static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                failure = failures_[o + static_cast<std::size_t>(i)];
                break;
            }
        }
        failures_[0] = failure;
        if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
            lane.prefix.withdraw = true;
        }
        // A side path's committed positions' state into the row's lane.
        if (best != 0) { promote_shadow(index, best - 1, F, F + kept + 1, W); }
        // Statistics: a round of the tree's drafts, of which the winning path's; its depth past the main chain (the first
        // column it does not share with path 0) and the drafts it accepted from there.
        std::int32_t branch = 0;
        if (best != 0) {
            branch = 1;
            while (branch < row.path_length[best] && branch < row.path_length[0] &&
                   row.path_columns[best][branch] == row.path_columns[0][branch]) {
                ++branch;
            }
        }
        const std::int32_t side_tokens = best != 0 ? std::max(0, kept - branch + 1) : 0;
        inkling2::testing::count_tree_round(best != 0, side_tokens);
        // The main chain's outcome alone: path 0's accepted drafts, as the round cut them.
        const std::int32_t main_taken = std::min(accepted[0], kept);
        ++lane.rounds;
        lane.drafted += static_cast<std::uint64_t>(N - 1);
        lane.accepted += static_cast<std::uint64_t>(kept);
        for (std::int32_t i = 0; i < kept; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
        const auto gain_of = [](double& gain, double sample) {
            gain = (1.0 - kAcceptanceWeight) * gain + kAcceptanceWeight * sample;
        };
        if (round.neural) {
            ++lane.tree_rounds;
            if (best != 0) {
                ++lane.tree_side_rounds;
                lane.tree_side_accepted += static_cast<std::uint64_t>(side_tokens);
            }
            observe_drafts(lane, round.confidences, round.chain, std::min(accepted[0], round.chain));
            gain_of(lane.neural_tree_gain, static_cast<double>(kept + 1) / (1.0 + static_cast<double>(main_taken)));
        } else {
            ++lane.ngram_rounds;
            lane.ngram_drafted += static_cast<std::uint64_t>(N - 1);
            lane.ngram_accepted += static_cast<std::uint64_t>(kept);
            ++lane.ngram_tree_rounds;
            if (best != 0) {
                ++lane.ngram_tree_side_rounds;
                lane.ngram_tree_side_accepted += static_cast<std::uint64_t>(side_tokens);
            }
            // The copy's bucket learns its main chain's acceptance (the drafts path 0 held before it was rejected).
            lane.copy_offer.drop();
            double& accept = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
            for (std::int32_t j = 0; j < row.main_depth && j <= accepted[0]; ++j) {
                accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < accepted[0] ? 1.0 : 0.0);
            }
            // The tree's gain over the copy alone: the main chain's tokens, and where it took the whole main chain the
            // copy's expected rest past it.
            double chain = 1.0 + static_cast<double>(main_taken);
            if (!closed && accepted[0] == row.main_depth && kept == accepted[0] && round.chain > row.main_depth) {
                chain += copy_tokens(accept, round.chain - row.main_depth) - 1.0;
            }
            gain_of(lane.ngram_tree_gain, static_cast<double>(kept + 1) / chain);
        }
        // The pending round: the winning path's tokens, its columns the commit's (DFlash2's context: a side path's into
        // the row's lane).
        const std::uint32_t stride = round.neural ? kRowStride : kCopyStride;
        row_counts_[0]             = kept + 1;
        std::copy_n(sampled_tokens_.begin() + static_cast<std::ptrdiff_t>(o), kept + 1, round_tokens_.begin());
        pending_draft_ = round.neural ? PendingDraft{.active = true}
         : PendingDraft{.active = true, .copy = true, .stride = kCopyStride, .shadow = best != 0};
        pending_firsts_[0]  = static_cast<std::uint32_t>(F);
        pending_columns_[0] = best * W;
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (!round_captured_) {
            OneRowCost& cost       = one_row_cost(lane.processed);
            const auto columns     = static_cast<std::size_t>(R * W);
            auto& ms               = round.neural ? cost.neural_tree_ms : cost.tree_ms;
            auto& n                = round.neural ? cost.neural_tree_n : cost.tree_n;
            rate(ms[columns], static_cast<double>(ns) * 1e-6, ++n[columns]);
        }
        // (A DFlash2 tree round leaves the drafter rounds' statistics alone: drafter_estimate, the chain's cost where its
        // width is unmeasured, would take its time. The two-sided probe keeps the chain measured; copy_choice weighs a
        // copy against the chain round.)
        lane.decode_ns += ns;
        lane.decode_share_ns += ns;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), stride},
        timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, stride);
    }

} // namespace infernix::models::inkling2::detail
