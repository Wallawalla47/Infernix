// Tree rounds (draft_policy.h, draft_tree.h): every lane verifies a tree of drafts in one call of rows of four columns.
//
// A column is a node of its lane's tree. It keeps its key and value where a chain's column would, in the lane's slot of its place in the
// call, but takes the position of its depth, and reads the lane's history and its own ancestors (execution/target_attention_mma.h): its
// output has the bits it has in any other call. The draw then walks each tree from its root: the target's own token after a node picks
// the child to go on with. The rows of the accepted path that did not lie at their positions move there.

#include "infernix/ops/sample_top_k.h"
#include "core/plan_exceeded.h"
#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/program/program.h"


#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer {

void Program::find_copies(Lane& l, std::uint32_t slot, RowDrafts& row, std::uint32_t most) {
    row.matches.clear();
    row.copies.clear();
    if (most == 0) { return; }
    index_tokens(l, slot, l.tokens.size());
    auto best = propose_copy(l, slot, most);
    if (best.tokens.empty()) { return; }
    row.matches.push_back(std::move(best));
    // Other places the same text goes on from.
    for (auto& other : indexes_[slot]->propose_candidates(l.tokens, most, plan_.spec.copy_match, 2 * DraftTree::kCopies)) {
        if (row.matches.size() == DraftTree::kCopies - 1) { break; }
        const bool known = std::ranges::any_of(row.matches, [&](const auto& m) {
            return std::equal(other.tokens.begin(), other.tokens.begin() + static_cast<std::ptrdiff_t>(std::min(other.tokens.size(), m.tokens.size())), m.tokens.begin());
        });
        if (!known) { row.matches.push_back(std::move(other)); }
    }
    for (const auto& match : row.matches) { row.copies.push_back(tree_copy(l, match)); }
}

TreeCopy Program::tree_copy(const Lane& l, const runtime::speculative::NgramMatch& match) const noexcept {
    const std::size_t bucket = DraftHistory::copy_bucket(match.matched);
    return {.tokens = match.tokens, .rate = l.drafting.copies[bucket], .bucket = static_cast<std::uint8_t>(bucket), .archived = match.archived};
}

TreeCopy Program::extend_copy(const Lane& l, std::uint32_t slot, RowDrafts& row, const DraftTree& tree, std::uint32_t node) {
    const std::uint32_t depth = tree.node(node).depth;
    if (indexes_.empty() || depth >= row.source.depth) { return {}; }
    // The lane's last tokens, then the path's.
    const std::size_t kept = std::min(runtime::speculative::kNgramMatchHistoryTokens, l.tokens.size());
    std::array<std::uint8_t, kMaxLaneColumns> path{};
    tree.path(node, path);
    row.text.assign(l.tokens.end() - static_cast<std::ptrdiff_t>(kept), l.tokens.end());
    for (std::uint32_t d = 1; d <= depth; ++d) { row.text.push_back(tree.node(path[d]).token); }
    const std::uint32_t most = std::min(row.source.depth - depth, plan_.spec.copies);
    row.extension            = indexes_[slot]->propose(row.text, most, plan_.spec.copy_match);
    if (l.source->copy_snapshot) {
        const auto tail = std::span<const TokenId>(row.text).last(std::min(runtime::speculative::kNgramMatchHistoryTokens, row.text.size()));
        auto earlier    = l.source->copy_snapshot->propose(tail, most, plan_.spec.copy_match);
        if (earlier.matched > row.extension.matched) { row.extension = std::move(earlier); }
    }
    return tree_copy(l, row.extension);
}

PendingBatch Program::tree_round(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets, bool settled,
                                 runtime::TokenMaskProvider* masks) {
    const std::size_t count = rows.size();
    std::array<DraftPolicy::Lane, kMaxLanes> lanes{};
    std::array<RowTokens, kMaxLanes> promised{};
    std::uint32_t position = 0;
    for (std::size_t r = 0; r < count; ++r) {
        Lane& l        = lane(rows[r]);
        RowDrafts& row = drafts_[r];
        // A step-constrained row reports every draw: it verifies no draft. The positions of a round share the length of their
        // attention's segments.
        const std::uint32_t most = !l.options.constraint.empty() ? 0
                                                                 : std::min({budgets[r].generated_tokens_remaining - 1, plan_.spec.context - 1 - l.processed,
                                                                             target_segment_end(l.processed) - 1 - l.processed, kMaxLaneColumns - 1});
        find_copies(l, rows[r].lane, row, std::min(most, plan_.spec.copies));
        // A grammar's masks reach fewer than kMaskedNodes drafts (TokenMaskProvider::fill).
        const std::uint32_t nodes = masks != nullptr && masks->constrained(r) ? std::min(plan_.spec.lane_columns, runtime::kMaskedNodes) : plan_.spec.lane_columns;
        row.source = {.anchor = l.tokens.back(), .stop = kEndTurn, .copies = row.copies, .nodes = nodes, .depth = most, .second = l.drafting.second};
        row.tree.build(row.source, l.drafting.laws);
        promised[r] = tree_rows(row.tree);
        lanes[r]    = {.history = drafter_ && most != 0 ? &l.drafting : nullptr, .copied = promised[r], .copies = !row.copies.empty()};
        position    = std::max(position, l.processed);
    }
    using Clock        = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point began) { return std::chrono::duration<double, std::milli>(Clock::now() - began).count(); };
    auto began         = Clock::now();
    double before      = 0; // the proposal's time
    const auto plan    = policy_->plan(std::span(lanes).first(count), position);
    if (plan.proposes) {
        std::array<DFlash2Drafter::Anchor, kMaxLanes> anchors{};
        std::size_t proposals = 0;
        for (std::size_t r = 0; r < count; ++r) {
            if (!lanes[r].proposes) { continue; }
            const Lane& l = lane(rows[r]);
            const auto& s = l.options.sampling;
            anchors[proposals++] = {rows[r].lane, l.processed, l.tokens.back(), s.temperature, s.seed, s.top_k, s.top_p, s.min_p};
        }
        const std::uint32_t depth = std::min(kDraftDepths[plan.depth], static_cast<std::uint32_t>(DFlash2Drafter::kDrafts));
        drafter_->draft(std::span(anchors).first(proposals), device_.stream, depth);
        CUDA_CHECK(cudaEventRecord(drafted_, device_.stream));
        if (clock_ != nullptr) { clock_->begin_wait(); }
        CUDA_CHECK(cudaEventSynchronize(drafted_));
        if (clock_ != nullptr) { clock_->end_wait(); }
        if (settled) { policy_->observe(DraftPolicy::proposal(proposals, plan.depth), position, elapsed(began)); }
        for (std::size_t r = 0, at = 0; r < count; ++r) {
            if (!lanes[r].proposes) { continue; }
            Lane& l            = lane(rows[r]);
            RowDrafts& row     = drafts_[r];
            row.source.lattice = {drafter_->candidates(at), drafter_->law(at), std::min(depth, plan_.spec.drafts)};
            row.tree.build(row.source, l.drafting.laws, [&](const DraftTree& tree, std::uint32_t node) { return extend_copy(l, rows[r].lane, row, tree, node); });
            l.drafting.promise(row.tree, plan.depth);
            promised[r] = tree_rows(row.tree);
            ++at;
        }
        before = elapsed(began);
        began  = Clock::now();
    }
    const auto choice = policy_->choose(std::span(promised).first(count), before, position);
    Drawn drawn       = choice.plain ? plain_call(rows, masks) : tree_call(rows, choice, masks);
    PendingBatch batch = draw(rows, drawn, false, masks, {});
    if (settled) { policy_->observe(choice.plain ? DraftPolicy::plain(count) : DraftPolicy::tree(choice.shape), position, elapsed(began)); }
    tree_rounds_ += choice.plain ? 0 : 1;
    return batch;
}

Program::DrawKind Program::draw_kind(const Lane& l, bool masked) const noexcept {
    const auto& s = l.options.sampling;
    if (s.temperature > 0) { return ops::sample_top_k_admits(s.temperature, s.top_k) ? DrawKind::Small : DrawKind::General; }
    const bool plain = !masked && l.options.constraint.empty() && s.presence_penalty == 0 && s.frequency_penalty == 0;
    return plain ? DrawKind::Winner : DrawKind::Greedy;
}

void Program::stage_head(const CallWords& host, std::uint32_t column, bool winner, const runtime::ReasoningBan& ban, bool closed) {
    ops::HeadColumn& asked = host.head()[column];
    asked                  = {};
    if (!winner) { return; }
    asked.stored = 0;
    if (ban.close >= 0 && !closed) { asked.excluded[0] = ban.ends[0], asked.excluded[1] = ban.ends[1], asked.excluded[2] = ban.withheld; }
}

Program::Drawn Program::tree_call(std::span<const SequenceHandle> rows, const DraftPolicy::Choice& choice, runtime::TokenMaskProvider* masks) {
    const std::uint32_t blocks = policy_->rows()[choice.shape], total = blocks * kRowColumns;
    const CallWords host{words_.data(), total};
    if (!within_plan(CallWords::node_words(total) <= words_.size())) { throw PlanExceeded("Muse Glimmer: a call wider than planned"); }
    // Columns no node takes: the lane's last token again, or lane 0's first position, writing nothing.
    std::fill_n(words_.data(), CallWords::node_words(total), 0);
    std::fill_n(host.page_rows(), total, -1);
    std::fill_n(host.ring_rows(), total, -1);
    std::fill_n(host.head(), total, ops::HeadColumn{.stored = 0});
    Drawn drawn;
    drawn.columns = total;
    drawn.stride  = kMaxLaneColumns;
    drawn.trees   = true;
    std::array<std::size_t, kMaxLanes> order{}; // the lanes a sampling route takes together lie together
    std::array<DrawKind, kMaxLanes> kinds{};
    for (std::size_t r = 0; r < rows.size(); ++r) { order[r] = r, kinds[r] = draw_kind(lane(rows[r]), masks != nullptr && masks->constrained(r)); }
    std::stable_sort(order.begin(), order.begin() + rows.size(), [&](std::size_t a, std::size_t b) { return kinds[a] < kinds[b]; });
    std::uint32_t block = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const std::size_t r       = order[i];
        Lane& l                   = lane(rows[r]);
        const DraftTree& tree     = drafts_[r].tree;
        const std::uint32_t slot  = rows[r].lane, first = l.processed, columns = choice.rows[r] * kRowColumns, base = block * kRowColumns;
        const std::uint32_t nodes = std::min(tree.size(), columns);
        const bool winner         = kinds[r] == DrawKind::Winner;
        const auto ban            = masks != nullptr ? masks->reasoning_ban(r) : runtime::ReasoningBan{};
        drawn.first[r]  = base;
        drawn.drafts[r] = nodes - 1;
        drawn.kinds[r]  = kinds[r];
        map_pages(l, slot, first + nodes);
        std::uint32_t deepest = 0;
        std::array<bool, kMaxLaneColumns> closed{}; // the path to the node, itself included, closed the reasoning
        for (std::uint32_t c = 0; c < nodes; ++c) {
            const auto& node = tree.node(c);
            const std::uint32_t at = base + c, p = first + c;
            deepest                = std::max<std::uint32_t>(deepest, node.depth);
            closed[c]              = c != 0 && (closed[node.parent] || (ban.active() && node.token == ban.close));
            host.positions()[at]   = static_cast<int>(first + node.depth);
            host.page_rows()[at]   = l.mapped[p / kPageTokens] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens);
            host.ring_rows()[at]   = static_cast<int>(slot * kRingLaneRows + p % kTargetRingSlots);
            host.ids()[at]         = node.token;
            tree.path(c, std::span(host.ancestors() + std::size_t{at} * kTargetNodeDepth, kTargetNodeDepth));
            stage_head(host, at, winner, ban, closed[c]);
        }
        for (std::uint32_t c = nodes; c < columns; ++c) {
            host.positions()[base + c] = static_cast<int>(first);
            host.ids()[base + c]       = l.tokens.back();
        }
        for (std::uint32_t k = 0; k < choice.rows[r]; ++k, ++block) {
            host.firsts()[block] = static_cast<int>(first);
            host.lasts()[block]  = static_cast<int>(first + deepest);
            host.lanes()[block] = host.maps()[block] = static_cast<int>(slot);
        }
    }
    upload_pinned(plan_.call_words.bind(backing_).data, host.base, CallWords::node_words(total) * sizeof(int), device_.stream);
    if (!tree_graphs_.empty()) {
        tree_graphs_[choice.shape]->launch(device_.stream, stock_batch(rows));
    } else {
        enqueue_decode(blocks, kRowColumns, true, true, 0, kTargetLayers, stock_batch(rows));
    }
    return drawn;
}

void Program::settle_paths(std::span<const SequenceHandle> rows, const PendingBatch& batch) {
    // A path deeper than a launch's rows moves in several, each after the one before: a row's own source lies at its position or later.
    constexpr std::size_t kUnits = kMaxLaneColumns / kernels::kMoveRows;
    std::array<std::array<kernels::RowMoves, kMaxLanes>, kUnits> moves{};
    std::array<std::size_t, kUnits> blocks{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (batch.failures_[r] != runtime::PendingRowFailure::None) { continue; }
        const Lane& l             = lane(rows[r]);
        const std::uint32_t first = l.processed;
        std::size_t unit = 0;
        kernels::RowMoves* open = nullptr;
        for (std::uint32_t d = 1; d < static_cast<std::uint32_t>(batch.licensed_[r]); ++d) {
            const std::uint32_t column = batch.paths_.of[r][d];
            if (column == d) { continue; }
            if (open != nullptr && open->count == kernels::kMoveRows) { open = nullptr, ++unit; }
            if (open == nullptr) { open = &moves[unit][blocks[unit]++]; }
            const std::array<std::uint32_t, 2> ends{first + column, first + d};
            for (std::size_t end = 0; end < 2; ++end) {
                const std::uint32_t p      = ends[end];
                open->page[end][open->count] = l.mapped[p / kPageTokens] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens);
                open->ring[end][open->count] = static_cast<int>(rows[r].lane * kRingLaneRows + p % kTargetRingSlots);
            }
            ++open->count;
        }
    }
    auto* const device = static_cast<kernels::RowMoves*>(plan_.moves.bind(backing_).data);
    for (std::size_t u = 0; u < kUnits && blocks[u] != 0; ++u) {
        upload_pinned(device + u * kMaxLanes, moves[u].data(), blocks[u] * sizeof(kernels::RowMoves), device_.stream);
        kernels::move_rows(device + u * kMaxLanes, static_cast<int>(blocks[u]), static_cast<std::uint16_t*>(plan_.state.rings.bind(backing_).data), page_planes_, device_.stream);
    }
}

} // namespace infernix::models::muse_glimmer
