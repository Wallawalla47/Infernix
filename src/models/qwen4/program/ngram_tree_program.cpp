// N-gram trees and DFlash2 trees on Qwen4 (docs/maintainer/tree-verification.md, "N-gram trees" and "Qwen4
// DFlash2 trees"). QSA's block-sparse
// attention has no tree form (a tree column's visible keys, block count and the pooled key of a block completing
// inside the round all follow its own path), so a tree round verifies each root-to-leaf path of the row's tree as
// a verification row of its own over the lane's state, with every chain kernel: the rows read the lane's
// recurrent state, PLE history and QSA tails (verification leaves them in place) and the lane's KV pages, and
// each side row writes its columns' K/V and pooled keys into copies of the lane's last pages through a table row
// of its own. On a KV storage with an exact window every row reads the lane's window and keeps its own columns'
// exact rows apart (DeviceLayout::held_rows) until the accepted row's go to the window (commit_path_window). The tree's columns' targets are gathered from the rows' logits (a column shared by several paths
// from the first path holding it) and verified by tree acceptance, exactly as a tree row elsewhere. The accepted
// path's row then becomes row 0 of an ordinary one-row round of the round's width (its records, drafter inputs
// and, for a side row, its pages copied into place), which commit_verified commits as any other. An n-gram tree's
// columns are deterministic children (a transport row); a DFlash2 tree's are its drafter's draws, verified by
// recursive rejection with their laws (ops::candidate_selector_tree, which leaves them in the tree io).

#include "models/qwen4/program/ngram_tree_testing.h"
#include "core/pinned_upload.h"
#include "models/qwen4/program/program_impl.h"

#include "core/dtype.h"
#include "core/kv_window_rows.h"
#include "core/plan_exceeded.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/speculative_tree.h"

#include <algorithm>
#include <span>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen4::testing {
namespace {
std::atomic<bool> policy_override{false};
std::atomic<NeuralTreePolicy> neural_policy{NeuralTreePolicy::Cost};
std::atomic<bool> capture_trees{true};
std::atomic<bool> row_check{false};
std::mutex row_check_mutex;
PathRowCheck row_check_counts;
std::vector<PathRowRound> row_check_rounds;
} // namespace
void set_ngram_policy_override(bool override_policy) noexcept { policy_override.store(override_policy); }
bool ngram_policy_override() noexcept { return policy_override.load(); }
void set_neural_tree_policy(NeuralTreePolicy policy) noexcept { neural_policy.store(policy); }
NeuralTreePolicy neural_tree_policy() noexcept { return neural_policy.load(); }
void set_tree_capture(bool capture) noexcept { capture_trees.store(capture); }
bool tree_capture() noexcept { return capture_trees.load(); }
void set_path_row_check(bool check) noexcept {
    const std::lock_guard<std::mutex> lock(row_check_mutex);
    if (check) {
        row_check_counts = {};
        row_check_rounds.clear();
    }
    row_check.store(check);
}
bool path_row_check_enabled() noexcept { return row_check.load(); }
PathRowCheck path_row_check() noexcept {
    const std::lock_guard<std::mutex> lock(row_check_mutex);
    return row_check_counts;
}
std::vector<PathRowRound> path_row_rounds() {
    const std::lock_guard<std::mutex> lock(row_check_mutex);
    return row_check_rounds;
}
void add_path_row_check(const PathRowCheck& round, const PathRowRound& entry) {
    const std::lock_guard<std::mutex> lock(row_check_mutex);
    PathRowCheck& c = row_check_counts;
    c.rounds += round.rounds;
    c.referenced_rounds += round.referenced_rounds;
    c.reference_columns += round.reference_columns;
    c.reference_mismatches += round.reference_mismatches;
    c.reference_flips += round.reference_flips;
    c.reference_large += round.reference_large;
    c.reference_max_difference = std::max(c.reference_max_difference, round.reference_max_difference);
    c.padded_columns += round.padded_columns;
    c.padded_tree_mismatches += round.padded_tree_mismatches;
    c.padded_tree_flips += round.padded_tree_flips;
    c.padded_tree_large += round.padded_tree_large;
    c.padded_tree_max_difference = std::max(c.padded_tree_max_difference, round.padded_tree_max_difference);
    c.padded_reference_mismatches += round.padded_reference_mismatches;
    c.padded_reference_flips += round.padded_reference_flips;
    c.padded_reference_large += round.padded_reference_large;
    c.padded_reference_max_difference =
        std::max(c.padded_reference_max_difference, round.padded_reference_max_difference);
    c.shared_columns += round.shared_columns;
    c.shared_mismatches += round.shared_mismatches;
    c.shared_flips += round.shared_flips;
    c.shared_max_difference = std::max(c.shared_max_difference, round.shared_max_difference);
    c.gdn_mismatches += round.gdn_mismatches;
    c.qsa_mismatches += round.qsa_mismatches;
    c.ple_mismatches += round.ple_mismatches;
    c.drafter_mismatches += round.drafter_mismatches;
    c.record_max_difference = std::max(c.record_max_difference, round.record_max_difference);
    c.promoted_rounds += round.promoted_rounds;
    c.promoted_mismatches += round.promoted_mismatches;
    c.copied_rounds += round.copied_rounds;
    c.copied_mismatches += round.copied_mismatches;
    c.window_rounds += round.window_rounds;
    c.window_mismatches += round.window_mismatches;
    c.greedy_rounds += round.greedy_rounds;
    c.greedy_mismatches += round.greedy_mismatches;
    row_check_rounds.push_back(entry);
}
} // namespace infernix::models::qwen4::testing

namespace infernix::models::qwen4::detail {

namespace {

// testing::set_path_row_check's host side (logits FP32 or BF16; records BF16, the GDN gates FP32).
double host_value(const std::byte* data, std::size_t i, DType dtype) {
    float f = 0.0F;
    if (dtype == DType::FP32) {
        std::memcpy(&f, data + 4U * i, 4U);
        return static_cast<double>(f);
    }
    std::uint16_t h = 0;
    std::memcpy(&h, data + 2U * i, 2U);
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16U;
    std::memcpy(&f, &bits, 4U);
    return static_cast<double>(f);
}

// Whether `bytes` bytes of a and b differ; raises `largest` to their largest difference (NaN against a number:
// infinite).
bool differ(const std::byte* a, const std::byte* b, std::size_t bytes, DType dtype, double& largest) {
    if (std::memcmp(a, b, bytes) == 0) { return false; }
    const std::size_t size = dtype == DType::FP32 ? 4U : 2U;
    for (std::size_t i = 0; i < bytes / size; ++i) {
        const double x = host_value(a, i, dtype), y = host_value(b, i, dtype);
        if (x == y || (std::isnan(x) && std::isnan(y))) { continue; }
        const double d = std::fabs(x - y);
        largest        = std::max(largest, std::isnan(d) ? HUGE_VAL : d);
    }
    return true;
}

// The first largest of a column's values over [0, domain) (NaN never largest).
std::int32_t host_argmax(const std::byte* column, std::int32_t domain, DType dtype,
                         std::span<const std::int32_t> excluded = {}) {
    std::int32_t best = 0;
    double value      = -HUGE_VAL;
    for (std::int32_t v = 0; v < domain; ++v) {
        if (std::find(excluded.begin(), excluded.end(), v) != excluded.end()) { continue; }
        const double x = host_value(column, static_cast<std::size_t>(v), dtype);
        if (x > value) {
            value = x;
            best  = v;
        }
    }
    return best;
}

// One path's one-row verification (or the promoted one-row round): its logits [vocab, W] and its records in the
// one-row layout (each GDN plane's row-0 block of every layer; QSA keys [Di, W, 1, L]; PLE inputs [width, W, 1];
// the drafter's inputs: DFlash2's feature columns or MTP's residual columns).
struct RowReference {
    std::vector<std::byte> logits;
    std::array<std::vector<std::byte>, 4> gdn;
    std::vector<std::byte> qsa, ple, drafter;
};

} // namespace

runtime::speculative::NgramTree ProgramImpl::ngram_tree_for(std::uint32_t index, const runtime::RoundBudget& budget) const {
    const Lane& lane = lanes_[index];
    const auto& main = drafts_[0];
    if (!lane.proposer || main.empty() || plan_.ngram_tree_paths < 2) { return {}; }
    // Depth: a draft fewer than the row may still emit (its bonus), at most the copy the round chose.
    const std::uint32_t emit = budget.generated_tokens_remaining > 1 ? budget.generated_tokens_remaining - 1U : 0U;
    const auto copy          = static_cast<std::uint32_t>(main.size());
    const auto widest        = static_cast<std::uint32_t>(chain_width_);
    // The other sources, best first, to the deepest tree's depth (two paths').
    const std::uint32_t deepest = std::min({widest / 2U - 1U, emit, copy});
    if (deepest < 2) { return {}; }
    const auto history = std::span<const std::int32_t>(lane.history)
                             .last(std::min<std::size_t>(runtime::speculative::kNgramMatchHistoryTokens, lane.history.size()));
    std::vector<runtime::speculative::NgramMatch> candidates{runtime::speculative::NgramMatch{.tokens = main, .matched = 0}};
    for (auto& other : lane.proposer->propose_candidates(history, deepest, options_.ngram_min_match,
                                                         2U * static_cast<std::uint32_t>(plan_.ngram_tree_paths))) {
        candidates.push_back(std::move(other));
    }
    if (candidates.size() < 2) { return {}; }
    // A tree's rows together verify at most a one-row chain round's columns (paths x its longest path <= chain_width_), so
    // it needs no records, logits or io beyond a one-row round's. Of the trees of 2..tree_paths paths, the one with
    // the most expected tokens per measured round time, if it beats the copy alone (tree_score, copy_choice).
    const int bucket = ngram_bucket_[0];
    const double p   = bucket >= 0 ? lane.ngram_accept[static_cast<std::size_t>(bucket)] : 0.0;
    double best_score = testing::ngram_policy_override()
                            ? -1.0
                            : copy_tokens(p, static_cast<std::int32_t>(copy)) /
                                  cycle_seconds(CycleKind::Copy, 1 + static_cast<std::int32_t>(copy));
    runtime::speculative::NgramTree best;
    for (std::uint32_t paths = 2; paths <= static_cast<std::uint32_t>(plan_.ngram_tree_paths); ++paths) {
        const std::uint32_t depth = std::min({widest / paths - 1U, emit, copy,
                                              static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxPathLength - 1)});
        if (depth < 2) { break; }
        const std::uint32_t nodes = std::min(static_cast<std::uint32_t>(plan_.ngram_tree_nodes), paths * (depth + 1U));
        if (nodes < depth + 2U) { continue; }
        runtime::speculative::NgramTree tree = runtime::speculative::build_ngram_tree(
            candidates, {.depth = depth, .nodes = nodes, .paths = paths}, token_domain_);
        if (!tree.tree()) { continue; }
        const double score = tree_score(lane, tree, bucket);
        if (score > best_score) {
            best_score = score;
            best       = std::move(tree);
        }
    }
    return best;
}

void ProgramImpl::commit_path_window(std::uint32_t index, std::int32_t row, std::int32_t rows, std::int32_t W,
                                     std::int32_t p) {
    if (plan_.held_rows == 0) { return; }
    std::vector<PagedKVWindowView> windows, held;
    for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
        windows.push_back(prefix::kv_window_view(window_geometry_, window_backing_.p, l));
        held.push_back(kv_window_rows_view(static_cast<std::byte*>(held_backing_.p) + l * plan_.held_rows, W,
                                           window_geometry_.kv_heads, rows));
    }
    ops::kv_window_commit_rows(windows, held, row, static_cast<std::int32_t>(index), p, W, device_.stream);
}

void ProgramImpl::promote_path_row(std::int32_t row, std::int32_t rows, std::int32_t W) {
    const cudaStream_t s = device_.stream;
    const auto layers    = static_cast<std::size_t>(c_.attention_layers);
    // QSA key records: the verification's [Di, W, rows, L] into a one-row round's [Di, W, 1, L] (layer l's row 0
    // at l W Di), through a staging copy (the layers' regions overlap in place).
    {
        auto scope            = work_->scope();
        const std::size_t run = 2ULL * static_cast<std::size_t>(di_) * static_cast<std::size_t>(W);
        Tensor staged         = work_->alloc(DType::BF16, {di_, W, dim(layers)});
        auto* records         = static_cast<std::byte*>(qsa_records_.p);
        CUDA_CHECK(cudaMemcpy2DAsync(staged.data, run, records + run * static_cast<std::size_t>(row), run * rows, run,
                                     layers, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(records, staged.data, run * layers, cudaMemcpyDeviceToDevice, s));
    }
    // GDN replay records: the verification recorded `rows` rows of W columns a layer (layer l's row r at outer index
    // l * rows + r, verify_paths); the commit folds the one-row round's view of the storage (l * replay_rows(W)). Row
    // `row` of each layer moves to its place in one launch (candidates RX-106: a device copy a layer and plane cost the
    // host ~0.7 ms a tree round).
    promote_gdn_replay_row(records_, W, rows, row, replay_rows(W), s);
    if (row == 0) { return; }
    // PLE convolution inputs [width, W, rows]: row `row` onto row 0.
    {
        const std::size_t run = 2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(W);
        auto* base            = static_cast<std::byte*>(ple_records_.p);
        CUDA_CHECK(cudaMemcpyAsync(base, base + run * static_cast<std::size_t>(row), run, cudaMemcpyDeviceToDevice, s));
    }
    // The drafters' inputs: MTP's residual columns, DFlash2's target features (column row * W + j onto j).
    if (mtp_) {
        const std::size_t run = 2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(W);
        auto* base            = static_cast<std::byte*>(mtp_residuals_.p);
        CUDA_CHECK(cudaMemcpyAsync(base, base + run * static_cast<std::size_t>(row), run, cudaMemcpyDeviceToDevice, s));
    }
    if (dflash2_) {
        const Tensor to   = dflash_feature_columns(0, W);
        const Tensor from = dflash_feature_columns(row * W, W);
        CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, to.bytes(), cudaMemcpyDeviceToDevice, s));
    }
}

PendingBatch ProgramImpl::verify_paths(std::span<const SequenceHandle> sequences, std::uint32_t index,
                                       std::int32_t position, const runtime::speculative::NgramTree& tree,
                                       Clock::time_point start, bool neural) {
    const cudaStream_t s = device_.stream;
    Lane& lane           = lanes_[index];
    const ops::SpeculativeTreeRow& row = tree.row;
    const std::int32_t R = row.paths, N = static_cast<std::int32_t>(tree.columns), p = position;
    if (sequences.size() != 1 || R < 2 || R > (neural ? plan_.neural_tree_paths : plan_.ngram_tree_paths) ||
        N > plan_.tree_nodes || N < 3) {
        throw std::logic_error("Qwen4: a tree round is outside its plan");
    }
    grammar_dead_[0] = 0; // a constrained row verifies a chain: a mark here is an earlier round's (IC-D221)
    // The chain the round chose (drafts_[0], before the paths' drafts replace it: a copy, or the DFlash2 drafts
    // after the cut, the tree's main chain): the tree's gain is over it.
    const auto copy_drafts = static_cast<std::int32_t>(drafts_[0].size());
    // The tree round's acceptance replaces verify()'s, which consumes these flags.
    dflash_round_       = false;
    mtp_sampled_round_  = false;
    // The round's width: its longest path (shorter rows are padded with their last draft), so every written
    // position lies within the row's reservation (reserve_units: its frontier plus max_width_).
    std::int32_t W = 2;
    for (std::int32_t r = 0; r < R; ++r) { W = std::max<std::int32_t>(W, row.path_length[r]); }
    if (!within_plan(R * W <= (neural ? plan_.neural_tree_columns : chain_width_))) {
        throw PlanExceeded("Qwen4: a tree's rows exceed a one-row round's columns");
    }

    // Each path's drafts (verify_token's rows), and its side rows' copy-on-write pages: the lane's pages of the
    // round's positions, copied to the row's own pages, which its table row maps in their place.
    for (std::int32_t r = 0; r < R; ++r) {
        auto& drafts = drafts_[static_cast<std::size_t>(r)];
        drafts.clear();
        for (std::int32_t i = 1; i < row.path_length[r]; ++i) {
            drafts.push_back(tree.drafts[static_cast<std::size_t>(row.path_columns[r][i] - 1)]);
        }
    }
    const auto first_page = static_cast<std::uint32_t>(p) / static_cast<std::uint32_t>(kPagedKVPageSize);
    const auto last_page  = static_cast<std::uint32_t>(p + W - 1) / static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t pages = last_page - first_page + 1U;
    if (first_page < lane.prefix.page_base ||
        last_page - lane.prefix.page_base >= static_cast<std::uint32_t>(lane.pages.size())) {
        throw std::logic_error("Qwen4: an n-gram tree round's positions lie outside its lane's pages");
    }
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> cow;
    for (std::int32_t r = 1; r < R; ++r) {
        const KVExecutionRowHandle side = tree_rows_[static_cast<std::size_t>(r - 1)].handle();
        // The lane's mapping through its last page, then the side row's own pages in place of the round's.
        const Tensor from = tables_->row(lane.row.handle());
        const Tensor to   = tables_->row(side);
        CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, 4ULL * (last_page + 1U), cudaMemcpyDeviceToDevice, s));
        const auto own = std::span<const DeviceKVPageLease>(tree_pages_).subspan(2U * static_cast<std::size_t>(r - 1), pages);
        tables_->publish(side, first_page, own, s);
        for (std::uint32_t k = 0; k < pages; ++k) {
            cow.emplace_back(lane.pages[first_page + k - lane.prefix.page_base].handle(), own[k].handle());
        }
    }
    (void)pool_->copy_pages(cow, s);

    // The rows' io: every row the lane's slot (its state, read in place) at the same positions; row 0 the lane's
    // table row, side row r its own.
    auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
    auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
    auto* columns = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
    auto* slots   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
    auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
    // testing::set_path_row_check: the checks of the tree call's own data on every artifact (row_check), and on resident
    // experts without a CPU miss service (row_reference: the extra calls move no expert cache, and every expert's bits
    // are the GPU's) each path's columns first as a one-row verification, launched as a chain round launches its own
    // (verify), its logits and records copied to the host. The tree call below rewrites every page position, record and
    // drafter input these calls write.
    const bool row_check     = testing::path_row_check_enabled();
    const bool row_reference = row_check && options_.resident_experts && !cpu_service_;
    std::vector<RowReference> references;
    std::vector<std::vector<std::byte>> padded; // each path's call padded to R x W columns: its first W columns' logits
    testing::PathRowCheck checked{.rounds = 1, .referenced_rounds = row_reference ? 1U : 0U};
    const DType logits_dtype = options_.bf16_logits ? DType::BF16 : DType::FP32;
    const std::size_t column_size = static_cast<std::size_t>(vocab_) * dtype_size(logits_dtype);
    // The one-row round's records (verify_view(1, W) and the commit's layout) into `into`.
    const auto copy_records = [&](RowReference& into) {
        const GdnReplayRecords view = records_.narrowed(W, replay_rows(W));
        const auto layers           = static_cast<std::size_t>(records_.spec.layers);
        const auto capacity         = static_cast<std::size_t>(replay_rows(W));
        const std::array<const Tensor*, 4> planes{&view.conv, &view.key, &view.value, &view.gate};
        for (std::size_t k = 0; k < planes.size(); ++k) {
            const std::size_t run = planes[k]->bytes() / (capacity * layers);
            into.gdn[k].resize(run * layers);
            CUDA_CHECK(cudaMemcpy2DAsync(into.gdn[k].data(), run, planes[k]->data, run * capacity, run, layers,
                                         cudaMemcpyDeviceToHost, s));
        }
        into.qsa.resize(2ULL * static_cast<std::size_t>(di_) * static_cast<std::size_t>(W) *
                        static_cast<std::size_t>(c_.attention_layers));
        CUDA_CHECK(cudaMemcpyAsync(into.qsa.data(), qsa_records_.p, into.qsa.size(), cudaMemcpyDeviceToHost, s));
        into.ple.resize(2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(W));
        CUDA_CHECK(cudaMemcpyAsync(into.ple.data(), ple_records_.p, into.ple.size(), cudaMemcpyDeviceToHost, s));
        if (dflash2_) {
            const Tensor features = dflash_feature_columns(0, W);
            into.drafter.resize(features.bytes());
            CUDA_CHECK(cudaMemcpyAsync(into.drafter.data(), features.data, features.bytes(), cudaMemcpyDeviceToHost, s));
        } else if (mtp_) {
            into.drafter.resize(2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(W));
            CUDA_CHECK(cudaMemcpyAsync(into.drafter.data(), mtp_residuals_.p, into.drafter.size(), cudaMemcpyDeviceToHost, s));
        }
    };
    // The tree call's row `row` of R in the layout the call leaves (GDN: layer l's row at block l R + row of the view
    // narrowed(W, R); QSA keys [Di, W, R, L]; PLE inputs and MTP residuals [width, W, R]; DFlash2 features from column
    // row W), packed as copy_records packs the one-row round's: what promote_path_row must leave in the one-row layout.
    const auto copy_tree_row = [&](RowReference& into, std::int32_t row) {
        const GdnReplayRecords view = records_.narrowed(W, R);
        const auto layers           = static_cast<std::size_t>(records_.spec.layers);
        const std::array<const Tensor*, 4> planes{&view.conv, &view.key, &view.value, &view.gate};
        for (std::size_t k = 0; k < planes.size(); ++k) {
            const std::size_t run = planes[k]->bytes() / (static_cast<std::size_t>(R) * layers);
            into.gdn[k].resize(run * layers);
            CUDA_CHECK(cudaMemcpy2DAsync(into.gdn[k].data(), run,
                                         static_cast<const std::byte*>(planes[k]->data) + run * static_cast<std::size_t>(row),
                                         run * static_cast<std::size_t>(R), run, layers, cudaMemcpyDeviceToHost, s));
        }
        const std::size_t qsa_run = 2ULL * static_cast<std::size_t>(di_) * static_cast<std::size_t>(W);
        into.qsa.resize(qsa_run * static_cast<std::size_t>(c_.attention_layers));
        CUDA_CHECK(cudaMemcpy2DAsync(into.qsa.data(), qsa_run,
                                     static_cast<const std::byte*>(qsa_records_.p) + qsa_run * static_cast<std::size_t>(row),
                                     qsa_run * static_cast<std::size_t>(R), qsa_run,
                                     static_cast<std::size_t>(c_.attention_layers), cudaMemcpyDeviceToHost, s));
        const std::size_t width_run = 2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(W);
        into.ple.resize(width_run);
        CUDA_CHECK(cudaMemcpyAsync(into.ple.data(),
                                   static_cast<const std::byte*>(ple_records_.p) + width_run * static_cast<std::size_t>(row),
                                   width_run, cudaMemcpyDeviceToHost, s));
        if (dflash2_) {
            const Tensor features = dflash_feature_columns(row * W, W);
            into.drafter.resize(features.bytes());
            CUDA_CHECK(cudaMemcpyAsync(into.drafter.data(), features.data, features.bytes(), cudaMemcpyDeviceToHost, s));
        } else if (mtp_) {
            into.drafter.resize(width_run);
            CUDA_CHECK(cudaMemcpyAsync(into.drafter.data(),
                                       static_cast<const std::byte*>(mtp_residuals_.p) + width_run * static_cast<std::size_t>(row),
                                       width_run, cudaMemcpyDeviceToHost, s));
        }
    };
    if (row_reference) {
        settle_round();
        residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
        // The tree call's head (screened_round of its R x W columns), so the logits compare bit for bit: a W-column
        // call alone may take the screened head where the tree's columns exceed ops::kCertifiedHeadMaxColumns.
        const std::array<std::uint32_t, 1> one{index};
        const bool screened_one = stage_head(one, R * W);
        references.resize(static_cast<std::size_t>(R));
        for (std::int32_t r = 0; r < R; ++r) {
            for (std::int32_t j = 0; j < W; ++j) {
                ids[j]     = verify_token(lane, static_cast<std::size_t>(r), p, p + j);
                pos[j]     = p + j;
                columns[j] = j;
            }
            slots[0]       = static_cast<std::int32_t>(index);
            rows[0]        = static_cast<std::int32_t>(index);
            host_lanes_[0] = static_cast<std::int32_t>(index);
            stage_call_rope(lane, static_cast<std::uint32_t>(p), W, W, 0, 1, 0);
            // Path r's n-gram rows into the call's columns 0..W-1.
            const auto context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
            window_.clear();
            for (std::int32_t q = p - context; q < p + W; ++q) {
                window_.push_back(verify_token(lane, static_cast<std::size_t>(r), p, q));
            }
            read_ngram(lane, W, 0);
            publish_pinned_word(gate_ready(), next_gate_word());
            upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
            upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
            {
                const execution::NgramRowGate gate  = row_gate();
                const execution::ForwardVerify view = verify_view(1, W);
                forward_call(1, W, W, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened_one);
            }
            RowReference& reference = references[static_cast<std::size_t>(r)];
            reference.logits.resize(column_size * static_cast<std::size_t>(W));
            CUDA_CHECK(cudaMemcpyAsync(reference.logits.data(), read_logits(W).data, reference.logits.size(),
                                       cudaMemcpyDeviceToHost, s));
            copy_records(reference);
            wait_device();
            check_device_error();
        }
        // Each path once more, padded with its last draft to the tree call's R x W columns (positions within the
        // lane's reservation, which a later round writes before it reads them): their first W columns separate what
        // the call's column count alone changes from what the tree's rows change.
        const std::int32_t Wp = R * W;
        const auto padded_last = static_cast<std::uint32_t>(p + Wp - 1) / static_cast<std::uint32_t>(kPagedKVPageSize);
        const bool pad = Wp <= max_width_ &&
                         padded_last - lane.prefix.page_base < static_cast<std::uint32_t>(lane.pages.size());
        for (std::int32_t r = 0; pad && r < R; ++r) {
            for (std::int32_t j = 0; j < Wp; ++j) {
                ids[j]     = verify_token(lane, static_cast<std::size_t>(r), p, p + j);
                pos[j]     = p + j;
                columns[j] = j;
            }
            slots[0]       = static_cast<std::int32_t>(index);
            rows[0]        = static_cast<std::int32_t>(index);
            host_lanes_[0] = static_cast<std::int32_t>(index);
            stage_call_rope(lane, static_cast<std::uint32_t>(p), Wp, Wp, 0, 1, 0);
            const auto context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
            window_.clear();
            for (std::int32_t q = p - context; q < p + Wp; ++q) {
                window_.push_back(verify_token(lane, static_cast<std::size_t>(r), p, q));
            }
            read_ngram(lane, Wp, 0);
            publish_pinned_word(gate_ready(), next_gate_word());
            upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
            upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
            {
                const execution::NgramRowGate gate  = row_gate();
                const execution::ForwardVerify view = verify_view(1, Wp);
                forward_call(1, Wp, Wp, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened_one);
            }
            std::vector<std::byte>& into = padded.emplace_back(column_size * static_cast<std::size_t>(W));
            CUDA_CHECK(cudaMemcpyAsync(into.data(), read_logits(Wp).data, into.size(), cudaMemcpyDeviceToHost, s));
            wait_device();
            check_device_error();
        }
    }
    std::array<std::uint32_t, kNgramTreeMaximumPaths> round_lanes{};
    for (std::int32_t r = 0; r < R; ++r) {
        for (std::int32_t j = 0; j < W; ++j) {
            ids[r * W + j]     = verify_token(lane, static_cast<std::size_t>(r), p, p + j);
            pos[r * W + j]     = p + j;
            columns[r * W + j] = r * W + j;
        }
        slots[r] = static_cast<std::int32_t>(index);
        rows[r]  = r == 0 ? static_cast<std::int32_t>(index)
                          : tree_rows_[static_cast<std::size_t>(r - 1)].handle().row_index();
        host_lanes_[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(index);
        round_lanes[static_cast<std::size_t>(r)] = index;
        stage_call_rope(lane, static_cast<std::uint32_t>(p), W, R * W, r * W, R, r);
        stage_verify_ngram(lane, static_cast<std::size_t>(r), p, r * W, 0, W);
    }
    const std::span<const std::uint32_t> path_lanes(round_lanes.data(), static_cast<std::size_t>(R));
    // The n-gram rows are staged: the gate opens before the launch.
    publish_pinned_word(gate_ready(), next_gate_word());
    // The commit is the accepted path's one-row round, launched by commit_verified.
    if (!c_.lossless) { stage_commit_gate(RoundColumns::rectangle(1, W)); }
    const bool screened = stage_head(path_lanes, R * W);
    stage_miss_costs();
    upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
    upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
    if (cpu_service_) { cpu_service_->wake(); }
    settle_round();
    residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
    // On resident experts the shape's graph (tree_graph: the startup set holds every shape the plan allows); on
    // offloaded experts eagerly, as their graphs' memory would take expert frames from every round.
    choose_cut_round(path_lanes);
    if (!tree_graphs_.empty() && testing::tree_capture()) {
        replay(tree_graph(R, W, screened), [&] { tree_graph_body(R, W, screened); });
    } else {
        tree_graph_body(R, W, screened);
    }
    residency_->enqueue_route_download(s, R * W);

    // The tree's columns' logits: column c from the first path holding it (path q at depth d: row q's column d).
    Tensor logits = read_logits(R * W);
    std::vector<std::byte> tree_host; // testing::set_path_row_check: the call's logits [vocab, R x W]
    if (row_check) {
        // Each row's columns against its path's one-row call's; each side row's columns shared with row 0 (its path's
        // common prefix with row 0's) against row 0's.
        tree_host.resize(column_size * static_cast<std::size_t>(R * W));
        CUDA_CHECK(cudaMemcpyAsync(tree_host.data(), logits.data, tree_host.size(), cudaMemcpyDeviceToHost, s));
        wait_device();
        check_device_error();
        const auto column = [&](const std::vector<std::byte>& buffer, std::int32_t c) {
            return buffer.data() + column_size * static_cast<std::size_t>(c);
        };
        // One column pair: bits, an argmax flip over the token domain, and whether its largest difference exceeds 1.
        const auto compare = [&](const std::byte* a, const std::byte* b, std::uint64_t& mismatches,
                                 std::uint64_t& flips, double& largest, std::uint64_t* large = nullptr) {
            double here = 0.0;
            if (!differ(a, b, column_size, logits_dtype, here)) { return; }
            largest = std::max(largest, here);
            ++mismatches;
            if (large != nullptr && here > 1.0) { ++*large; }
            if (host_argmax(a, token_domain_, logits_dtype) != host_argmax(b, token_domain_, logits_dtype)) { ++flips; }
        };
        for (std::int32_t r = 0; row_reference && r < R; ++r) {
            for (std::int32_t j = 0; j < W; ++j) {
                ++checked.reference_columns;
                compare(column(tree_host, r * W + j), column(references[static_cast<std::size_t>(r)].logits, j),
                        checked.reference_mismatches, checked.reference_flips, checked.reference_max_difference,
                        &checked.reference_large);
            }
        }
        for (std::size_t r = 0; r < padded.size(); ++r) {
            for (std::int32_t j = 0; j < W; ++j) {
                ++checked.padded_columns;
                compare(column(tree_host, static_cast<std::int32_t>(r) * W + j), column(padded[r], j),
                        checked.padded_tree_mismatches, checked.padded_tree_flips, checked.padded_tree_max_difference,
                        &checked.padded_tree_large);
                compare(column(padded[r], j), column(references[r].logits, j), checked.padded_reference_mismatches,
                        checked.padded_reference_flips, checked.padded_reference_max_difference,
                        &checked.padded_reference_large);
            }
        }
        for (std::int32_t r = 1; r < R; ++r) {
            for (std::int32_t i = 0; i < std::min(row.path_length[r], row.path_length[0]) &&
                                     row.path_columns[r][i] == row.path_columns[0][i];
                 ++i) {
                ++checked.shared_columns;
                compare(column(tree_host, r * W + i), column(tree_host, i), checked.shared_mismatches,
                        checked.shared_flips, checked.shared_max_difference);
            }
        }
    }
    std::vector<std::int32_t> source(static_cast<std::size_t>(N), -1);
    for (std::int32_t r = 0; r < R; ++r) {
        for (std::int32_t i = 0; i < row.path_length[r]; ++i) {
            auto& at = source[static_cast<std::size_t>(row.path_columns[r][i])];
            if (at < 0) { at = r * W + i; }
        }
    }
    // The gathered columns live in the workspace until the acceptance has read them. One launch gathers them (a batch
    // of N device copies ran on a copy engine: 60-100 us a round, candidates RX-105).
    auto gather_scope        = work_->scope();
    const Tensor tree_logits = work_->alloc(logits.dtype, {vocab_, N, 1});
    {
        Tensor gathered = tree_logits.view({vocab_, N});
        ops::gather_listed_columns(logits, source, gathered, s);
    }
    const TreeIo& io = plan_.tree_io;
    const auto tree_word = [&](std::size_t offset) { return static_cast<std::int32_t*>(tree_device_.p) + offset; };
    auto* host_words     = static_cast<std::int32_t*>(tree_host_.data());
    Tensor target(tree_word(io.target), DType::I32, {N, 1});
    {
        const Tensor columns_of_tree = tree_logits.view({vocab_, N});
        Tensor flat_target           = target.view({N});
        ops::argmax(columns_of_tree, flat_target, token_domain_, s);
    }

    // The row's sampler (an unconstrained row: trees never verify a grammar's or a constraint's row).
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    configs[0]    = lane.sampling;
    reasoning_ban(0, configs[0]);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig), s);
    // The tree, its drafts and their parents' laws (a DFlash2 tree's are in place: dflash2_tree), the extent, round
    // length and anchor.
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    host_words[io.extents] = N - 1;
    host_words[io.lengths] = p;
    host_words[io.anchors] = lane.history.back();
    std::memcpy(host_words + io.row, &row, sizeof(ops::SpeculativeTreeRow));
    if (neural) {
        upload_pinned(tree_word(io.extents), host_words + io.extents, 4ULL * (io.licensed - io.extents), s);
    } else {
        std::copy(tree.drafts.begin(), tree.drafts.end(), host_words + io.drafts);
        std::copy(tree.candidate_ids.begin(), tree.candidate_ids.end(), host_words + io.candidates);
        std::copy(tree.proposal_q.begin(), tree.proposal_q.end(), reinterpret_cast<float*>(host_words + io.q));
        upload_pinned(tree_word(io.drafts), host_words + io.drafts, 4ULL * (io.licensed - io.drafts), s);
    }
    Tensor drafts(tree_word(io.drafts), DType::I32, {N - 1, 1});
    Tensor candidates(tree_word(io.candidates), DType::I32, {C, N - 1, 1});
    Tensor q(tree_word(io.q), DType::FP32, {C, N - 1, 1});
    Tensor extents(tree_word(io.extents), DType::I32, {1});
    Tensor lengths(tree_word(io.lengths), DType::I32, {1});
    Tensor anchors(tree_word(io.anchors), DType::I32, {1});
    Tensor tree_rows(tree_word(io.row), DType::I32, {ops::kSpeculativeTreeRowWords, 1});
    Tensor licensed(tree_word(io.licensed), DType::I32, {N, 1});
    Tensor counts(tree_word(io.counts), DType::I32, {1});
    Tensor accepted(tree_word(io.accepted), DType::I32, {1});
    Tensor path(tree_word(io.path), DType::I32, {N, 1});
    Tensor branch(tree_word(io.branch), DType::I32, {1});
    {
        auto scope = work_->scope();
        ops::speculative_accept_sparse_tree(target, tree_logits, drafts, candidates, q, extents, tree_rows, lengths,
                                            anchors, licensed, counts, accepted, path, branch, token_domain_,
                                            static_cast<const ops::SamplingConfig*>(configs_.p), *work_, s);
    }
    // The sparse acceptance leaves token counts to the caller (the next round's penalties).
    if (configs[0].token_counts != nullptr) {
        ops::increment_licensed_token_counts(licensed, counts, static_cast<const ops::SamplingConfig*>(configs_.p), s);
    }
    const PinnedResult accepted_words{host_words + io.licensed, tree_word(io.licensed), 4ULL * (io.words - io.licensed)};
    store_pinned_group({&accepted_words, 1}, s);
    wait_device();
    check_device_error();

    const std::int32_t A = host_words[io.accepted], L = host_words[io.counts];
    if (L < 1 || L > W || A != L - 1) { throw std::logic_error("Qwen4: tree acceptance returned an invalid extent"); }
    // The accepted path's row: the first path through the path's last column.
    const std::int32_t last = host_words[io.path + static_cast<std::size_t>(A)];
    std::int32_t taken      = -1;
    for (std::int32_t r = 0; r < R && taken < 0; ++r) {
        if (row.path_length[r] > A && row.path_columns[r][A] == last) { taken = r; }
    }
    if (taken < 0) { throw std::logic_error("Qwen4: tree acceptance returned a path of no verification row"); }
    // The acceptance's own sampler: the lane's with the reasoning ban applied (configs[0] above).
    const ops::SamplingConfig& sampling = configs[0];
    if (row_check && sampling.temperature <= 0.0F && sampling.presence_penalty == 0.0F &&
        sampling.frequency_penalty == 0.0F) {
        // A greedy walk of the tree over the call's own logits (each node's from the first row holding it): the
        // child carrying the node's argmax, until none does; its tokens and drafts must be the acceptance's. Under the
        // reasoning ban the turn ends and the withheld token take no probability until the walked prefix holds the
        // close token, as the acceptance applies it (candidates RX-108: an unrestricted maximum flagged a correct
        // round as a mismatch).
        std::vector<std::int32_t> banned;
        if (sampling.reasoning_close >= 0) {
            for (const std::int32_t id : {sampling.reasoning_ends[0], sampling.reasoning_ends[1], sampling.reasoning_withheld}) {
                if (id >= 0) { banned.push_back(id); }
            }
        }
        std::vector<std::int32_t> walked;
        std::int32_t node_row = 0, depth = 0, accepted = 0;
        for (;;) {
            const std::int32_t node   = row.path_columns[node_row][depth];
            const std::byte* node_logits = tree_host.data() + column_size * static_cast<std::size_t>(source[node]);
            const bool closed = std::find(walked.begin(), walked.end(), sampling.reasoning_close) != walked.end();
            const std::int32_t target = host_argmax(node_logits, token_domain_, logits_dtype,
                                                    closed ? std::span<const std::int32_t>{} : std::span<const std::int32_t>(banned));
            walked.push_back(target);
            std::int32_t next = -1;
            for (std::int32_t r = 0; r < R && next < 0; ++r) {
                if (row.path_length[r] > depth + 1 && row.path_columns[r][depth] == node &&
                    tree.drafts[static_cast<std::size_t>(row.path_columns[r][depth + 1] - 1)] == target) {
                    next = r;
                }
            }
            if (next < 0) { break; }
            ++accepted;
            node_row = next;
            ++depth;
        }
        ++checked.greedy_rounds;
        bool same = accepted == A && static_cast<std::int32_t>(walked.size()) == L;
        for (std::int32_t j = 0; same && j < L; ++j) {
            same = walked[static_cast<std::size_t>(j)] == host_words[io.licensed + static_cast<std::size_t>(j)];
        }
        if (!same) { ++checked.greedy_mismatches; }
    }
    // The accepted row becomes row 0 of a one-row round: its records and drafter inputs, then for a side row its
    // pages (its columns' K/V, MTP cells and pooled keys) over the lane's; the commit reads row 0's RoPE positions.
    RowReference accepted_row; // testing::set_path_row_check: the accepted row's records as the tree call left them
    if (row_check) { copy_tree_row(accepted_row, taken); }
    promote_path_row(taken, R, W);
    commit_path_window(index, taken, R, W, p);
    std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> back;
    if (taken != 0) {
        const auto own = std::span<const DeviceKVPageLease>(tree_pages_).subspan(2U * static_cast<std::size_t>(taken - 1), pages);
        for (std::uint32_t k = 0; k < pages; ++k) {
            back.emplace_back(own[k].handle(), lane.pages[first_page + k - lane.prefix.page_base].handle());
        }
        (void)pool_->copy_pages(back, s);
    }
    if (row_check) {
        // The promoted one-row round's records against the accepted row's as the tree call left them (a move: bit for
        // bit), and for a side row the lane's pages against the row's own (a copy: bit for bit).
        RowReference promoted;
        copy_records(promoted);
        wait_device();
        check_device_error();
        const auto same = [](const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
        };
        bool moved = same(promoted.qsa, accepted_row.qsa) && same(promoted.ple, accepted_row.ple) &&
                     same(promoted.drafter, accepted_row.drafter);
        for (std::size_t k = 0; k < promoted.gdn.size(); ++k) { moved = moved && same(promoted.gdn[k], accepted_row.gdn[k]); }
        ++checked.promoted_rounds;
        checked.promoted_mismatches += moved ? 0U : 1U;
        if (!back.empty()) {
            bool copied = true;
            std::vector<std::byte> lane_page, own_page;
            for (const auto& [own, onto] : back) {
                pool_->read_page(own, own_page, s);
                pool_->read_page(onto, lane_page, s);
                copied = copied && same(own_page, lane_page);
            }
            ++checked.copied_rounds;
            checked.copied_mismatches += copied ? 0U : 1U;
        }
        if (plan_.held_rows != 0) {
            // The lane's exact window at the accepted columns' positions against the accepted row's own exact rows.
            const auto heads = static_cast<std::size_t>(window_geometry_.kv_heads), width = static_cast<std::size_t>(W);
            bool committed = true;
            std::vector<std::byte> in_window, own_rows;
            for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
                const PagedKVWindowView window = prefix::kv_window_view(window_geometry_, window_backing_.p, l);
                const PagedKVWindowView held   = kv_window_rows_view(static_cast<std::byte*>(held_backing_.p) + l * plan_.held_rows,
                                                                   W, window_geometry_.kv_heads, R);
                const std::pair<const Tensor*, const Tensor*> planes[] = {{&window.k_codes, &held.k_codes},
                                                                          {&window.v_codes, &held.v_codes},
                                                                          {&window.k_scales, &held.k_scales},
                                                                          {&window.v_scales, &held.v_scales},
                                                                          {&window.tags, &held.tags}};
                for (const auto& [to, from] : planes) {
                    const std::size_t bytes = from->dtype == DType::I8 ? 256U : 8U; // a row's codes; its scales; its two tags
                    in_window.resize(bytes * static_cast<std::size_t>(kKVWindowSlots) * heads);
                    own_rows.resize(bytes * width * heads);
                    CUDA_CHECK(cudaMemcpy(in_window.data(), static_cast<const std::byte*>(to->data) + index * in_window.size(),
                                          in_window.size(), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(own_rows.data(),
                                          static_cast<const std::byte*>(from->data) + static_cast<std::size_t>(taken) * own_rows.size(),
                                          own_rows.size(), cudaMemcpyDeviceToHost));
                    for (std::size_t h = 0; h < heads; ++h) {
                        for (std::int32_t j = 0; j <= A; ++j) {
                            const std::int32_t position = p + j;
                            const std::size_t slot      = static_cast<std::size_t>(position < 64 ? position : 64 + position % 1024);
                            committed = committed &&
                                        std::memcmp(in_window.data() + (h * static_cast<std::size_t>(kKVWindowSlots) + slot) * bytes,
                                                    own_rows.data() + (h * width + static_cast<std::size_t>(j)) * bytes, bytes) == 0;
                        }
                    }
                }
            }
            ++checked.window_rounds;
            checked.window_mismatches += committed ? 0U : 1U;
        }
    }
    if (row_reference) {
        // The promoted one-row round's records against the accepted path's one-row call's.
        RowReference promoted;
        copy_records(promoted);
        wait_device();
        check_device_error();
        const RowReference& reference = references[static_cast<std::size_t>(taken)];
        double& largest = checked.record_max_difference;
        bool gdn        = false;
        for (std::size_t k = 0; k < promoted.gdn.size(); ++k) {
            gdn = differ(promoted.gdn[k].data(), reference.gdn[k].data(), promoted.gdn[k].size(),
                         k == 3 ? DType::FP32 : DType::BF16, largest) || gdn;
        }
        checked.gdn_mismatches += gdn ? 1U : 0U;
        checked.qsa_mismatches +=
            differ(promoted.qsa.data(), reference.qsa.data(), promoted.qsa.size(), DType::BF16, largest) ? 1U : 0U;
        checked.ple_mismatches +=
            differ(promoted.ple.data(), reference.ple.data(), promoted.ple.size(), DType::BF16, largest) ? 1U : 0U;
        checked.drafter_mismatches +=
            differ(promoted.drafter.data(), reference.drafter.data(), promoted.drafter.size(), DType::BF16, largest)
                ? 1U
                : 0U;
    }
    stage_call_rope(lane, static_cast<std::uint32_t>(p), W, W, 0, 1, 0);
    rows[0] = static_cast<std::int32_t>(index);
    upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);

    // The pending round: the accepted path's tokens, its columns live in the routes (row `taken`'s columns).
    for (std::int32_t j = 0; j < W; ++j) {
        pending_tokens_[static_cast<std::size_t>(j)] = j < L ? host_words[io.licensed + static_cast<std::size_t>(j)] : 0;
    }
    std::fill_n(live_.begin(), static_cast<std::size_t>(R * W), std::uint8_t{0});
    for (std::int32_t j = 0; j <= A; ++j) { live_[static_cast<std::size_t>(taken * W + j)] = 1; }
    pending_counts_[0] = L;
    // Statistics: a round of the tree's drafts, of which the accepted path's (an n-gram tree's a copy round's).
    const std::int32_t branch_at = host_words[io.branch];
    auto& stats                  = lane.speculative;
    ++stats.rounds;
    stats.drafted_tokens += static_cast<std::uint64_t>(N - 1);
    stats.accepted_tokens += static_cast<std::uint64_t>(A);
    if (branch_at > A) { throw std::logic_error("Qwen4: tree acceptance returned an invalid branch"); }
    if (row_check) {
        testing::add_path_row_check(checked, {.position = p, .paths = R, .width = W, .taken = taken, .accepted = A,
                                              .branch = branch_at, .neural = neural});
    }
    // The main chain's drafts the path took before it left them.
    const std::int32_t main_taken = branch_at > 0 ? branch_at - 1 : A;
    if (neural) {
        ++stats.tree_rounds;
        if (branch_at > 0) {
            ++stats.tree_side_rounds;
            stats.tree_side_accepted_tokens += static_cast<std::uint64_t>(A - branch_at + 1);
        }
        // The drafter's calibration learns its main chain's outcome, as a chain round of those drafts would have
        // verified it (verify()); the tree's gain over that chain: its tokens over the chain's.
        const auto verified = static_cast<std::uint32_t>(copy_drafts);
        const std::span<const float> confidences(dflash_confidence_[0].data(), verified);
        const auto taken = static_cast<std::uint32_t>(std::min(main_taken, copy_drafts));
        lane.dflash_calibration.observe(confidences, verified, taken, kAcceptanceWeight);
        dflash_process_calibration_.observe(confidences, verified, taken, kAcceptanceWeight);
        const double gain = static_cast<double>(L) / (1.0 + static_cast<double>(taken));
        lane.neural_tree_gain     = (1.0 - kAcceptanceWeight) * lane.neural_tree_gain + kAcceptanceWeight * gain;
        process_neural_tree_gain_ = (1.0 - kAcceptanceWeight) * process_neural_tree_gain_ + kAcceptanceWeight * gain;
        for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
        stats.round_steps.push_back(
            {.drafted = static_cast<std::uint16_t>(N - 1), .accepted = static_cast<std::uint16_t>(A), .ngram = false});
        last_kind_    = CycleKind::NeuralTree;
        last_columns_ = R * W;
        return finish_paths(sequences, lane, R, W, L, path_lanes, start);
    }
    ++stats.ngram_rounds;
    stats.ngram_drafted_tokens += static_cast<std::uint64_t>(N - 1);
    stats.ngram_accepted_tokens += static_cast<std::uint64_t>(A);
    ++stats.ngram_tree_rounds;
    if (branch_at > 0) {
        ++stats.ngram_tree_side_rounds;
        stats.ngram_tree_side_accepted_tokens += static_cast<std::uint64_t>(A - branch_at + 1);
    }
    lane.copy_cooldown.observe(static_cast<std::uint32_t>(N - 1), static_cast<std::uint32_t>(A));
    lane.copy_offer.drop();
    // The copy's bucket learns its main chain's acceptance (the drafts it held before the path left it).
    double accept                 = 0.0;
    if (ngram_bucket_[0] >= 0) {
        double& a = lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[0])];
        for (std::int32_t j = 0; j < row.main_depth && j <= main_taken; ++j) {
            const double hit = j < main_taken ? 1.0 : 0.0;
            a                = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * hit;
        }
        accept = a;
    }
    // The tree's gain over the copy the round would have verified (copy_choice's): the copy alone accepts the
    // main chain's drafts up to where the path left it, or, where the path took the whole main chain, the
    // expected rest of the copy past it.
    {
        double chain = 1.0 + static_cast<double>(main_taken);
        if (branch_at <= 0 && A == row.main_depth && copy_drafts > row.main_depth) {
            chain += copy_tokens(accept, copy_drafts - row.main_depth) - 1.0;
        }
        const double gain = static_cast<double>(L) / chain;
        lane.tree_gain    = (1.0 - kAcceptanceWeight) * lane.tree_gain + kAcceptanceWeight * gain;
    }
    last_kind_    = CycleKind::Tree;
    last_columns_ = R * W;
    for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
    stats.round_steps.push_back(
        {.drafted = static_cast<std::uint16_t>(N - 1), .accepted = static_cast<std::uint16_t>(A), .ngram = true});
    return finish_paths(sequences, lane, R, W, L, path_lanes, start);
}

PendingBatch ProgramImpl::finish_paths(std::span<const SequenceHandle> sequences, Lane& lane, std::int32_t R,
                                       std::int32_t W, std::int32_t L, std::span<const std::uint32_t> path_lanes,
                                       Clock::time_point start) {
    defer_round(R * W, static_cast<std::uint32_t>(L), true, W, path_lanes);
    round_width_   = W;
    round_columns_ = RoundColumns::rectangle(1, W);
    runtime::ExecutionTiming timing;
    timing = timing_since(start);
    lane.decode_ns += timing.elapsed_ns();
    lane.decode_share_ns += timing.elapsed_ns();
    pending_transaction_ = ++next_transaction_;
    auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences,
                                                {pending_tokens_.data(), static_cast<std::size_t>(W)}, timing,
                                                {pending_counts_.data(), 1}, static_cast<std::uint32_t>(W));
    mark_row_failures(pending, {pending_counts_.data(), 1});
    return pending;
}

} // namespace infernix::models::qwen4::detail
