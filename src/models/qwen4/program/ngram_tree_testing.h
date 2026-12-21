#pragma once

#include <cstdint>
#include <vector>

// A Qwen4 Program chooses a round's copy length, and whether to verify an n-gram tree or (experts resident) a DFlash2
// tree, by expected tokens per measured round time (ProgramImpl::copy_choice, ngram_tree_for and neural_tree_choice),
// so on an offloaded artifact copies are short and trees rare. These seams let the tree real test cover the tree
// rounds whatever the costs.

namespace infernix::models::qwen4::testing {

// With the override (true), a one-row round takes every copy longer than its drafter's drafts, to a two-path
// tree's depth, and verifies every eligible tree; without it (false, the default), the cost policy chooses. For
// the Programs' rounds after the call. For tests only.
void set_ngram_policy_override(bool override_policy) noexcept;
[[nodiscard]] bool ngram_policy_override() noexcept;

// Which one-row DFlash2 rounds that can form a tree (--draft-tree-nodes) verify it: those the cost policy chooses
// (the default), every one, or none (the engine still plans and drafts for trees). For the Programs' rounds after
// the call. For tests only.
enum class NeuralTreePolicy { Cost, Always, Never };
void set_neural_tree_policy(NeuralTreePolicy policy) noexcept;
[[nodiscard]] NeuralTreePolicy neural_tree_policy() noexcept;

// Whether a tree round on resident experts replays its shape's captured graph (true, the default) or launches the
// same forward eagerly (false), as tree rounds on offloaded experts always do: a tree round's time with and without
// its graph, in one process. For the Programs' rounds after the call. For tests only.
void set_tree_capture(bool capture) noexcept;
[[nodiscard]] bool tree_capture() noexcept;

// The path-row check (for tests only: its copies and synchronizations cost every tree round). On every artifact, from
// the tree call's own data: each side row's logits at the columns its path shares with row 0 against row 0's (the
// same tokens over the same state, in one call); for a greedy row without penalties, the round's emitted tokens
// against a greedy walk of the tree over the call's own logits (the gather and the acceptance); and the promoted
// one-row round's records (GDN replay, QSA keys, PLE inputs, drafter inputs) against the accepted row's records as
// the tree call left them (promote_path_row moves them, so they must match bit for bit), and after a side branch the
// lane's pages against the accepted row's own (the copy-back). On resident experts without
// a CPU miss service also, before the tree call, each path's columns verified as a one-row round (the call a chain
// round makes: verification leaves the lane's state in place, and the tree call rewrites every page position, record
// and drafter input these calls write), keeping its logits and records: each tree row's logits against its path's
// one-row call's (bits, argmax flips over the token domain, the largest difference), and the promoted records against
// the accepted path's one-row call's. Offloaded experts take none of these calls: they would move the expert cache,
// and experts the CPU computes give other bits than the GPU's. Every checked round is logged. The counts and the log
// accumulate over the process's Programs from the last set_path_row_check(true).
struct PathRowCheck {
    std::uint64_t rounds = 0;
    // Rounds that made the one-row reference calls (resident experts, no CPU miss service).
    std::uint64_t referenced_rounds = 0;
    // Tree rows' columns against their paths' one-row calls (large: columns whose largest difference exceeds 1).
    std::uint64_t reference_columns = 0, reference_mismatches = 0, reference_flips = 0, reference_large = 0;
    double reference_max_difference = 0.0;
    // Each path once more as a one-row call padded (its last draft repeated) to the tree call's R x W columns, its
    // first W columns against the tree's row and against the path's W-column call: what the column count alone
    // changes (the fast route's verification arithmetic depends on it), apart from what the tree's rows change.
    std::uint64_t padded_columns = 0, padded_tree_mismatches = 0, padded_tree_flips = 0, padded_tree_large = 0;
    double padded_tree_max_difference = 0.0;
    std::uint64_t padded_reference_mismatches = 0, padded_reference_flips = 0, padded_reference_large = 0;
    double padded_reference_max_difference = 0.0;
    // Side rows' columns shared with row 0, against row 0's.
    std::uint64_t shared_columns = 0, shared_mismatches = 0, shared_flips = 0;
    double shared_max_difference = 0.0;
    // Referenced rounds whose promoted records differ (bits) from the accepted path's one-row call's, per kind, and
    // the largest difference of any record value (the calls' column counts differ, so these are reported).
    std::uint64_t gdn_mismatches = 0, qsa_mismatches = 0, ple_mismatches = 0, drafter_mismatches = 0;
    double record_max_difference = 0.0;
    // Rounds whose promoted records differ (bits) from the accepted row's records in the tree call's layout.
    std::uint64_t promoted_rounds = 0, promoted_mismatches = 0;
    // Side-branch rounds whose lane pages, after the copy-back, differ (bits) from the accepted row's own pages.
    std::uint64_t copied_rounds = 0, copied_mismatches = 0;
    // KV formats with an exact recent-key window: rounds whose accepted columns' exact rows and tags in the lane's
    // window, after the commit, differ (bits) from the accepted row's own.
    std::uint64_t window_rounds = 0, window_mismatches = 0;
    // Greedy rounds whose emitted tokens or accepted count differ from the greedy walk of the call's logits.
    std::uint64_t greedy_rounds = 0, greedy_mismatches = 0;
};
// One checked tree round: its anchor position, rows and width, the accepted path's row, accepted drafts and branch
// depth (0: the main chain), whether a DFlash2 tree.
struct PathRowRound {
    std::int32_t position = 0, paths = 0, width = 0, taken = 0, accepted = 0, branch = 0;
    bool neural = false;
};
void set_path_row_check(bool check) noexcept;
[[nodiscard]] bool path_row_check_enabled() noexcept;
[[nodiscard]] PathRowCheck path_row_check() noexcept;
[[nodiscard]] std::vector<PathRowRound> path_row_rounds();
// For the Programs: one checked round's counts and log entry.
void add_path_row_check(const PathRowCheck& round, const PathRowRound& entry);

} // namespace infernix::models::qwen4::testing
