// Tree rounds of one request (--ngram-tree-nodes, --draft-tree-nodes).
// A tree is verified as its root-to-leaf paths, one row each, from the
// lane's recurrent state and over its KV. A side path writes the round's
// positions into pages of its own, which start as copies of the lane's.
// When a side path matches furthest, its state record and its pages go
// to the lane, and the round commits as a chain would. With a windowed
// KV format each path also keeps the exact rows of its own columns, and
// the kept path's go to the lane's window.
#include "models/mistral5/program/program.h"

#include "core/kv_window_rows.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/rows.h"
#include "runtime/speculative/ngram_tree.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {
using Policy = runtime::speculative::CopyPolicy;
std::atomic<bool> always_trees{false};
} // namespace

void testing::set_always_trees(bool always) { always_trees = always; }

DraftPaths Program::copy_tree(SequenceHandle s, const runtime::speculative::NgramMatch& copy, int chain,
                              std::uint32_t remaining, const runtime::TokenMaskProvider* masks) {
    namespace sp = runtime::speculative;
    const auto& l = lane(s);
    if (!plan_.copy_nodes || chain < 2 || remaining < 3 || (masks && masks->constrained(0))) { return {}; }
    // A side path needs a column beside the main chain.
    const auto depth = static_cast<std::uint32_t>(std::min({chain, static_cast<int>(remaining) - 1, plan_.copy_nodes - 2}));
    if (depth < 2) { return {}; }
    std::vector<sp::NgramMatch> candidates{copy};
    candidates.front().tokens.resize(std::min<std::size_t>(copy.tokens.size(), chain));
    // The copy's own source usually comes back first. The tree drops it.
    for (auto& other : proposers_[s.lane]->propose_candidates(l.tokens, depth, plan_.copy_match, 2 * plan_.paths + 1)) {
        candidates.push_back(std::move(other));
    }
    if (candidates.size() < 2) { return {}; }
    const double p = l.copies.accept[Policy::match_bucket(copy.matched)];
    double best = -1;
    DraftPaths chosen;
    for (int paths = 2; paths <= plan_.paths; ++paths) {
        const auto nodes = std::min(static_cast<std::uint32_t>(plan_.copy_nodes), paths * (depth + 1));
        if (nodes < depth + 2) { continue; }
        const auto tree = sp::build_ngram_tree(candidates, {depth, nodes, static_cast<std::uint32_t>(paths)}, model_.head.n);
        if (!tree.tree() || (paths > 2 && tree.row.paths < paths)) { continue; }
        DraftPaths next;
        next.count = tree.row.paths;
        next.drafted = tree.row.nodes - 1;
        for (int r = 0; r < next.count; ++r) {
            const auto* columns = tree.row.path_columns[r];
            const int length = tree.row.path_length[r];
            for (int j = 1; j < length; ++j) { next.drafts[r].push_back(tree.drafts[columns[j] - 1]); }
            while (r && next.branch[r] + 1 < length && columns[next.branch[r] + 1] == tree.row.path_columns[0][next.branch[r] + 1]) {
                ++next.branch[r];
            }
            next.width = std::max(next.width, length);
        }
        const double rate = copy_policy_.tree_rate(l.copies, Policy::Tree::Copy, Policy::expected_tokens(p, tree.row.main_depth),
                                                   next.width, next.columns(), l.processed);
        if (rate > best) {
            best = rate;
            chosen = std::move(next);
        }
    }
    if (!chosen.count || always_trees) { return chosen; }
    const bool take = copy_policy_.take_tree(Policy::Tree::Copy, best, copy_policy_.copy_rate(l.copies, copy.matched, chain, l.processed));
    return take ? chosen : DraftPaths{};
}

DraftPaths Program::draft_tree(SequenceHandle s, int drafts, const runtime::TokenMaskProvider* masks) {
    const auto& l = lane(s);
    if (!plan_.draft_nodes || !l.options.constraint.empty() || (masks && masks->constrained(0))) { return {}; }
    // The chain, then one runner-up a side path.
    const int paths = std::min(plan_.paths, plan_.draft_nodes - drafts);
    if (paths < 2) { return {}; }
    // A request's first round is an ordinary one. Copies and trees are
    // both judged against its time.
    const double ordinary = copy_policy_.ordinary_rate(l.copies, l.processed);
    if (ordinary <= 0) { return {}; }
    if (!always_trees) {
        const double rate = copy_policy_.tree_rate(l.copies, Policy::Tree::Drafter, l.copies.tokens, drafts + 1,
                                                   paths * (drafts + 1), l.processed);
        if (!copy_policy_.take_tree(Policy::Tree::Drafter, rate, ordinary)) { return {}; }
    }
    const auto stream = device_.stream;
    const std::array<int, 3> params{drafts, static_cast<int>(l.processed), l.tokens.back()};
    upload_pinned(plan_.acceptance.bind(backing_).data, params.data(), sizeof(params), stream);
    if (plan_.lanes > 1) {
        const std::array slot{static_cast<int>(s.lane)};
        auto previous = plan_.previous.bind(backing_).slice(1, 0, 1);
        ops::gather_listed_columns(plan_.carry.bind(backing_), slot, previous, stream);
    }
    propose(page_call({&s, 1}, 0, drafts + 1, true), true);
    constexpr int kRanks = 4;
    std::array<TokenId, kRanks * kMaxDrafts> ids{};
    std::array<float, kRanks * kMaxDrafts> scores{};
    CUDA_CHECK(cudaMemcpyAsync(ids.data(), plan_.runner_ids.bind(backing_).data, kRanks * drafts * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(scores.data(), plan_.runner_scores.bind(backing_).data, kRanks * drafts * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    sync();
    DraftPaths tree;
    tree.neural = true;
    tree.count = paths;
    tree.width = drafts + 1;
    tree.drafted = drafts + paths - 1;
    struct Side {
        double chance;
        int depth, rank;
    };
    std::vector<Side> sides;
    double reach = 1;
    for (int j = 0; j < drafts; ++j) {
        tree.drafts[0].push_back(ids[j * kRanks]);
        // Shares among the four best. They only rank the side paths.
        double sum = 0;
        for (int r = 0; r < kRanks; ++r) { sum += std::exp(scores[j * kRanks + r] - scores[j * kRanks]); }
        for (int r = 1; r < kRanks; ++r) {
            sides.push_back({reach * std::exp(scores[j * kRanks + r] - scores[j * kRanks]) / sum, j, r});
        }
        reach /= sum;
    }
    std::stable_sort(sides.begin(), sides.end(), [](const Side& a, const Side& b) { return a.chance > b.chance; });
    for (int p = 1; p < paths; ++p) {
        const auto& side = sides[p - 1];
        tree.branch[p] = side.depth;
        tree.drafts[p].assign(tree.drafts[0].begin(), tree.drafts[0].begin() + side.depth);
        tree.drafts[p].push_back(ids[side.depth * kRanks + side.rank]);
    }
    return tree;
}

SparseMqaCall Program::path_call(SequenceHandle s, const DraftPaths& paths) {
    const int width = paths.width, n = paths.columns();
    const auto& l = lane(s);
    const int start = static_cast<int>(l.processed), slot = static_cast<int>(s.lane);
    if (paths.count < 2 || paths.count > plan_.paths || width < 2 || n > plan_.decode_columns()) {
        throw std::logic_error("Mistral 5 tree round outside its plan");
    }
    const auto stream = device_.stream;
    (void)page_call({&s, 1}, 0, width, true); // the lane's own pages
    const int first = start / kPagedKVPageSize, last = (start + width - 1) / kPagedKVPageSize;
    const auto table = plan_.pages.bind(backing_);
    const auto row = [&](int r) { return static_cast<int*>(table.data) + std::size_t(r) * plan_.pages_per_lane; };
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> copies;
    std::array<int, kMaxPaths> rows{slot}, slots{};
    std::array<int, kMaxPaths * (kMaxDrafts + 1)> positions{}, physical{};
    for (int p = 0; p < paths.count; ++p) {
        slots[p] = slot;
        std::array<int, 2> own{};
        for (int page = first; page <= last; ++page) {
            const auto mine = l.pages[page].handle();
            auto handle = mine;
            if (p) {
                handle = shadow_pages_[2 * (p - 1) + page - first].handle();
                copies.emplace_back(mine, handle);
            }
            own[page - first] = static_cast<int>(pool_->page_number(handle));
        }
        if (p) {
            rows[p] = plan_.lanes + p - 1;
            if (first) {
                CUDA_CHECK(cudaMemcpyAsync(row(rows[p]), row(slot), first * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            }
            upload_pinned(row(rows[p]) + first, own.data(), (last - first + 1) * sizeof(int), stream);
        }
        for (int j = 0; j < width; ++j) {
            const int at = start + j;
            positions[p * width + j] = at;
            physical[p * width + j] = own[at / kPagedKVPageSize - first] * kPagedKVPageSize + at % kPagedKVPageSize;
        }
    }
    (void)pool_->copy_pages(copies, stream);
    const auto selectors = plan_.rows.bind(backing_).slice(0, 0, paths.count);
    const auto locations = plan_.locations.bind(backing_).slice(0, 0, n);
    const auto append = plan_.append.bind(backing_).slice(0, 0, n);
    upload_pinned(selectors.data, rows.data(), selectors.bytes(), stream);
    upload_pinned(plan_.path_slots.bind(backing_).data, slots.data(), paths.count * sizeof(int), stream);
    upload_pinned(locations.data, positions.data(), n * sizeof(int), stream);
    upload_pinned(append.data, physical.data(), n * sizeof(int), stream);
    return {.batch = {.block_tables = table, .table_rows = selectors, .positions = locations,
                      .batch = paths.count, .width = width, .context_bound = start + width},
            .index_tables = table, .index_slots = append, .blocked_slots = append, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
}

PagedKVWindowView Program::held_rows(std::size_t layer, int width, int paths) {
    auto* base = static_cast<std::byte*>(plan_.held.bind(backing_).data);
    return kv_window_rows_view(base + layer * plan_.held_bytes, width, 1, paths);
}

void Program::commit_path(SequenceHandle s, const PendingBatch& batch, int accepted) {
    const auto stream = device_.stream;
    const int width = static_cast<int>(batch.width_);
    // The fold reads a one-row round's record.
    promote_gdn_replay_row(records_, width, batch.paths_, batch.winner_, plan_.lanes, stream);
    const auto& l = lane(s);
    if (accepted && plan_.held_bytes) {
        std::vector<PagedKVWindowView> windows, held;
        for (std::size_t i = 0; i < state_.attention.size(); ++i) {
            windows.push_back(state_.attention[i].layer.kv.window);
            held.push_back(held_rows(i, width, batch.paths_));
        }
        ops::kv_window_commit_rows(windows, held, batch.winner_, static_cast<int>(s.lane),
                                   static_cast<int>(l.processed), accepted, stream);
    }
    if (!batch.winner_ || !accepted) { return; }
    const int first = static_cast<int>(l.processed) / kPagedKVPageSize;
    const int last = (static_cast<int>(l.processed) + accepted - 1) / kPagedKVPageSize;
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> back;
    for (int page = first; page <= last; ++page) {
        back.emplace_back(shadow_pages_[2 * (batch.winner_ - 1) + page - first].handle(), l.pages[page].handle());
    }
    (void)pool_->copy_pages(back, stream);
}

} // namespace infernix::models::mistral5
