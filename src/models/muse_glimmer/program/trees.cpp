// Draft trees (docs/maintainer/tree-verification.md): a round of one lane may verify several paths of drafts, each a row of one
// call, where its chain would leave off at the first draft the target does not draw.
//
// The paths read the lane's own history and, after it, their own rows. On the sliding-window layers those stay beside the ring
// (TrunkCall::paths). On the global ones a path reads the pages its table row names: the lane's, but for the one or two
// the round writes, of which every side path has its own. The rows of the path that went furthest then move into the lane: a side
// path's pages, and any path's local rows.

#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/program/program.h"
#include "runtime/speculative/ngram_tree.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer {

Program::TreeRound Program::tree_round(const ops::SpeculativeTreeRow& row, std::span<const TokenId> drafts, TokenId anchor,
                                       std::uint32_t width, bool copied) const {
    TreeRound out;
    out.copied = copied;
    out.paths  = static_cast<std::uint32_t>(row.paths);
    out.width  = width;
    out.nodes  = static_cast<std::uint32_t>(row.nodes) - 1;
    out.shape  = trees_->find(out.paths, width);
    for (std::uint32_t r = 0; r < out.paths; ++r) {
        const auto length = static_cast<std::uint32_t>(row.path_length[r]);
        if (length < 2 || length > width) { throw std::logic_error("Muse Glimmer: a tree path outside its round"); }
        auto& tokens  = out.tokens[r];
        tokens[0]     = anchor;
        out.drafts[r] = length - 1;
        out.branch[r] = length;
        for (std::uint32_t c = 1; c < width; ++c) {
            if (c >= length) {
                tokens[c] = tokens[c - 1];
                continue;
            }
            tokens[c] = drafts[static_cast<std::size_t>(row.path_columns[r][c]) - 1];
            if (out.branch[r] == length && (c >= static_cast<std::uint32_t>(row.path_length[0]) || row.path_columns[r][c] != row.path_columns[0][c])) {
                out.branch[r] = c;
            }
        }
    }
    return out;
}

std::optional<Program::TreeRound> Program::plan_tree(const Lane& l, std::uint32_t slot, const DraftPolicy::Row& chain, std::uint32_t width,
                                                     std::uint32_t most, double before) {
    const std::uint32_t position = l.processed, paths = plan_.spec.tree_paths;
    const auto chosen            = static_cast<std::size_t>(std::ranges::find(widths_, width) - widths_.begin());
    const double alone           = policy_->expected(chain, width) / (before + policy_->milliseconds(1, chosen, position));
    const double gain            = chain.copied ? l.drafting.copy_tree_gain : l.drafting.draft_tree_gain;
    double best                  = 0;
    std::uint32_t last           = 0;
    if (!chain.copied) {
        if (plan_.spec.draft_tree_nodes == 0) { return std::nullopt; }
        std::uint32_t taken = 0;
        for (const auto& shape : trees_->shapes()) {
            // The main chain fills the width, and the tree has room for a column beside it.
            if (shape.paths != paths || shape.width - 1 > std::min(most, chain.most) || shape.width + 1 > plan_.spec.draft_tree_nodes) { continue; }
            const double rate = gain * policy_->expected(chain, shape.width) /
                                (before + trees_->milliseconds(trees_->find(paths, shape.width), position));
            if (rate > best) { best = rate, taken = shape.width; }
        }
        if (taken == 0 || !trees_->take(false, best > alone * TreePolicy::kMargin)) { return std::nullopt; }
        const std::uint32_t depth = taken - 1;
        drafter_->build_tree(depth, std::min(plan_.spec.draft_tree_nodes, 1 + paths * depth), paths, device_.stream);
        sync();
        const auto& row = drafter_->tree_row();
        if (row.tree == 0 || row.paths < 2) { return std::nullopt; }
        return tree_round(row, drafter_->tree_drafts(), l.tokens.back(), taken, false);
    }
    const auto& copy = copies_[0];
    if (plan_.spec.copy_tree_nodes == 0 || copy.tokens.size() < 2) { return std::nullopt; }
    std::vector<runtime::speculative::NgramMatch> sources{{.tokens = copy.tokens, .matched = 0}};
    for (auto& other : indexes_[slot]->propose_candidates(l.tokens, std::min(most, kMaxDraftWidth - 1), plan_.spec.copy_match, 2 * paths + 1)) {
        sources.push_back(std::move(other)); // the first is the copy's own again: the tree drops the repeat
    }
    if (l.source->copy_snapshot) {
        const auto history = std::span<const TokenId>(l.tokens).last(std::min(runtime::speculative::kNgramMatchHistoryTokens, l.tokens.size()));
        auto other         = l.source->copy_snapshot->propose(history, std::min(most, kMaxDraftWidth - 1), plan_.spec.copy_match);
        if (!other.tokens.empty()) { sources.push_back(std::move(other)); }
    }
    if (sources.size() < 2) { return std::nullopt; }
    std::optional<TreeRound> out;
    for (const auto& shape : trees_->shapes()) {
        if (shape.width == last) { continue; } // a width's shapes differ by the paths the tree turns out to have
        last                      = shape.width;
        const std::uint32_t depth = std::min({static_cast<std::uint32_t>(copy.tokens.size()), most, shape.width - 1, plan_.spec.copy_tree_nodes - 2});
        if (depth < 2) { continue; }
        const auto tree = runtime::speculative::build_ngram_tree(sources, {.depth = depth, .nodes = std::min(plan_.spec.copy_tree_nodes, 1 + paths * depth), .paths = paths},
                                                                 static_cast<std::int32_t>(kTargetVocabSize));
        if (!tree.tree()) { continue; }
        TreeRound round      = tree_round(tree.row, tree.drafts, l.tokens.back(), shape.width, true);
        const double rate    = gain * policy_->expected(chain, round.drafts[0] + 1) / trees_->milliseconds(round.shape, position);
        if (rate <= best) { continue; }
        best = rate;
        // What the copy would give past the tree's main chain, had the target drawn all of that.
        double reach = 1;
        for (std::uint32_t c = round.drafts[0] + 1; c < width && c <= chain.copies; ++c) { round.rest += reach *= chain.copy_rate; }
        out = std::move(round);
    }
    if (!out || !trees_->take(true, best > alone * TreePolicy::kMargin)) { return std::nullopt; }
    return out;
}

void Program::tree_call(SequenceHandle s, const TreeRound& tree) {
    Lane& l                   = lane(s);
    const std::uint32_t first = l.processed, total = tree.paths * tree.width, end = first + tree.width;
    const std::uint32_t page = first / kPageTokens, pages = (end - 1) / kPageTokens - page + 1;
    map_pages(l, s.lane, end);
    if (pages > 2 || !l.pages[page].valid()) { throw std::logic_error("Muse Glimmer: a tree round outside its lane's own pages"); }
    auto* const tables       = static_cast<int*>(plan_.state.tables.bind(backing_).data);
    const std::size_t stride = plan_.state.pages_per_lane;
    auto* const base         = static_cast<int*>(plan_.call_words.bind(backing_).data);
    const CallWords host{words_.data(), total};
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> copied;
    for (std::uint32_t r = 0; r < tree.paths; ++r) {
        std::array<int, 2> own{l.mapped[page], pages > 1 ? l.mapped[page + 1] : 0};
        const std::uint32_t map = r == 0 ? s.lane : plan_.spec.lanes + r - 1;
        if (r != 0) {
            for (std::uint32_t p = 0; p < pages; ++p) { own[p] = static_cast<int>(pool_->page_number(path_pages_[2 * (r - 1) + p].handle())); }
            int* const row = tables + map * stride;
            if (page != 0) { CUDA_CHECK(cudaMemcpyAsync(row, tables + s.lane * stride, page * sizeof(int), cudaMemcpyDeviceToDevice, device_.stream)); }
            upload_pinned(row + page, own.data(), pages * sizeof(int), device_.stream);
            if (first % kPageTokens != 0) { copied.emplace_back(l.pages[page].handle(), path_pages_[2 * (r - 1)].handle()); }
        }
        host.firsts()[r] = static_cast<int>(first);
        host.lanes()[r]  = static_cast<int>(s.lane);
        host.maps()[r]   = static_cast<int>(map);
        for (std::uint32_t c = 0; c < tree.width; ++c) {
            const std::uint32_t at = r * tree.width + c, p = first + c;
            host.positions()[at]   = static_cast<int>(p);
            host.page_rows()[at]   = own[p / kPageTokens - page] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens);
            host.ring_rows()[at]   = static_cast<int>(s.lane * kRingLaneRows + p % kTargetRingSlots); // not read: the paths' rows stay apart
            host.ids()[at]         = tree.tokens[r][c];
        }
    }
    (void)pool_->copy_pages(copied, device_.stream);
    upload_pinned(base, host.base, CallWords::words(total) * sizeof(int), device_.stream);
    if (!tree_graphs_.empty()) {
        tree_graphs_[tree.shape]->launch(device_.stream, plan_.spec.dynamic_lora && !l.gate.cut());
    } else {
        enqueue_decode(tree.paths, tree.width, true, true, 0, kTargetLayers, plan_.spec.dynamic_lora && !l.gate.cut());
    }
}

void Program::settle_tree(PendingBatch& batch, const TreeRound& tree, std::span<const std::uint32_t> reached) {
    const SequenceHandle s = batch.sequences_[0];
    Lane& l                = lane(s);
    // At one position every path that got there holds the same tokens before it: the furthest is the target's own text, and the
    // others' draws are its first ones.
    const auto best = static_cast<std::uint32_t>(std::ranges::max_element(reached) - reached.begin());
    const std::uint32_t first = l.processed, rows = reached[best] + 1;
    kernels::store_path(plan_.path_rows.bind(backing_).data, static_cast<int>(tree.paths * tree.width), static_cast<int>(best * tree.width),
                        static_cast<int>(rows), static_cast<std::uint16_t*>(plan_.state.rings.bind(backing_).data), static_cast<int>(s.lane),
                        static_cast<int>(first), device_.stream);
    if (best != 0) {
        const std::uint32_t page = first / kPageTokens;
        std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> back;
        for (std::uint32_t p = page; p <= (first + rows - 1) / kPageTokens; ++p) {
            back.emplace_back(path_pages_[2 * (best - 1) + p - page].handle(), l.pages[p].handle());
        }
        (void)pool_->copy_pages(back, device_.stream);
        std::copy_n(batch.tokens_.begin() + best * tree.width, tree.width, batch.tokens_.begin());
    }
    batch.rows_        = 1;
    batch.licensed_[0] = batch.licensed_[best];
    batch.failures_[0] = batch.failures_[best];
    batch.offered_[0]  = tree.nodes;
    batch.copied_[0]   = tree.copied;
    batch.tree_        = {tree.drafts[0], best * tree.width, best != 0 ? reached[best] - tree.branch[best] + 1 : 0};
    if (batch.failures_[0] != runtime::PendingRowFailure::None) { return; }
    double chain = 1.0 + reached[0];
    if (reached[0] == tree.drafts[0]) { chain += tree.rest; }
    auto& gain = tree.copied ? l.drafting.copy_tree_gain : l.drafting.draft_tree_gain;
    gain += 0.1 * ((1.0 + reached[best]) / chain - gain);
    if (tree.copied) {
        DraftPolicy::learn_copy(l.drafting, copies_[0].bucket, tree.drafts[0], reached[0]);
    } else {
        DraftPolicy::learn(l.drafting, drafter_->confidence(0), tree.drafts[0], reached[0]);
    }
}

} // namespace infernix::models::muse_glimmer
