#pragma once

// Test seams of Inkling 2's Program (for tests only): a stall written into the MoE workspace's error word, as a down
// CTA's lost count sets it (infernix_inkling2_engine_real_test: the round fails its requests instead of committing their
// tokens, and the next request is served), counts of rows drafted in rounds of several rows and of how they dealt their
// drafts, a skewed deal, the capture results kept after a release, and the RAM reading the Host tier's resize follows.

#include <array>
#include <cstdint>
#include <functional>
#include <span>

namespace infernix::models::inkling2::testing {

// The next `rounds` sampled calls of any Program (0: none) find kErrorDownStalled in the MoE workspace's error word, as
// a stalled down CTA leaves it. take_forced_stall reads one and counts it down; it is the Program's.
void force_moe_stall(std::uint32_t rounds) noexcept;
[[nodiscard]] bool take_forced_stall() noexcept;

// Rows that drafted in DSpark rounds of several rows (decode_dspark_rows), every Program of the process together: the
// Engine tests' proof that those rounds engaged.
void count_rows_drafted(std::uint64_t rows) noexcept;
[[nodiscard]] std::uint64_t rows_drafted_together() noexcept;

// How those rounds dealt their drafts (count_dealing: a verified round's drafts by row, of `steps` drafted): the rounds
// whose rows verified different counts, and the rows that verified none and all `steps`. The Engine tests' proof that
// rows of unequal widths, empty and full ones, kept their plain tokens.
void count_dealing(std::span<const std::int32_t> drafts, std::int32_t steps) noexcept;
struct Dealing {
    std::uint64_t unequal_rounds = 0, empty_rows = 0, full_rows = 0;
};
[[nodiscard]] Dealing dealing() noexcept;

// With `on`, every Program's rounds of several rows under --draft-tokens auto deal their n x K drafts from a row that
// rotates round by round, each row all it drafted until none are left (so rows verify none and all their drafts), in
// place of the expected tokens' deal. Off by default.
void set_skewed_dealing(bool on) noexcept;
[[nodiscard]] bool skewed_dealing() noexcept;

// With `on`, every Program's one-row rounds copy whenever the lane's history has a match, every draft it continues (to
// --ngram-draft-tokens), in place of the cost policy's choice: wide copies follow each other. With `corrupt_every` n > 0
// as well, every n-th copy of at least 8 drafts proposes the round's input token again as its first draft (which the
// target's draw rejects unless it repeats that token), so wide copies rejected at their first draft are certain. Off by
// default. copy_rounds: the copy rounds of every Program, those that verified at least 8 drafts and accepted none (the
// copy test's proof that a rejected wide copy's ring writes leave the output plain decoding's), and those a reasoning
// close drawn within the copy's accepted drafts cut short.
void set_copy_everything(bool on, std::uint32_t corrupt_every = 0) noexcept;
[[nodiscard]] bool copy_everything() noexcept;
[[nodiscard]] bool corrupt_copy() noexcept; // counts a wide copy; true for every corrupt_every-th
void count_copy_round(std::int32_t drafts, std::int32_t accepted, bool closed) noexcept;
struct CopyRounds {
    std::uint64_t rounds = 0, wide_rejected = 0, closed = 0;
};
[[nodiscard]] CopyRounds copy_rounds() noexcept;

// With `on`, every Program's one-row rounds also measure what a tree would have gained (a probe for tests and
// measurement, off by default; host work beside each rejected round). A copy round rejected at depth a asks the
// proposer for its other sources (best first, index 0 the copy's own choice) and records the first that agrees with
// the copy through a and holds the target's token there: a tree of the copy and that source would have continued past
// a (a tree of 3 paths holds sources 1 and 2). A DFlash2 round rejected at depth a records the target's token's rank
// among the head's 16 candidates at that position other than the draft (descending head logits, logits_topk's order;
// rank 0 the first alternate) and whether a was the round's least confident verified draft (where a tree branches).
void set_tree_probe(bool on) noexcept;
[[nodiscard]] bool tree_probe() noexcept;
void count_copy_probe(std::int32_t at, std::int32_t source) noexcept;               // source -1: none continues
void count_neural_probe(std::int32_t at, std::int32_t rank, bool least) noexcept;  // rank -1: not a candidate
struct TreeProbe {
    std::uint64_t copy_rejected = 0, copy_side_hits = 0;
    std::array<std::uint64_t, 4> copy_source{};  // the hit's source index: 1, 2, 3, 4 or more
    std::array<std::uint64_t, 16> copy_at{};     // rejected copy rounds by depth
    std::uint64_t neural_rejected = 0, neural_candidate_hits = 0, neural_least = 0, neural_least_top2 = 0;
    std::array<std::uint64_t, 6> neural_rank{};  // rank 0, 1, 2, 3-7, 8-15, not a candidate
    std::array<std::uint64_t, 8> neural_at{};    // rejected DFlash2 rounds by depth
};
[[nodiscard]] TreeProbe tree_probes() noexcept;

// Tree verification (ProgramOptions::ngram_tree_nodes, draft_tree_nodes) for Programs' rounds after the call: Cost (the
// default) takes a tree where the policy expects it to beat the chain; Always takes every tree that forms (a copy round
// with another source that leaves the copy, every DFlash2 round with room for a side column); Never verifies chains.
// tree_rounds: every Program's tree rounds, those whose accepted path was a side path (on a shadow lane, its state
// copied back), the side paths' accepted tokens, and the shadow syncs that copied a whole ring (a new owner or binding).
enum class TreePolicy : std::uint8_t { Cost, Always, Never };
void set_tree_policy(TreePolicy policy) noexcept;
[[nodiscard]] TreePolicy tree_policy() noexcept;
void count_tree_round(bool side, std::int32_t side_tokens) noexcept;
void count_shadow_sync(bool full) noexcept;
struct TreeRounds {
    std::uint64_t rounds = 0, side_wins = 0, side_tokens = 0, full_syncs = 0, syncs = 0;
};
[[nodiscard]] TreeRounds tree_rounds() noexcept;

// The capture results a Program's prefix cache kept after its latest lane release (the last Program to release one):
// once no request is bound, paused or running, none. The preemption test's proof that a paused request cancelled before
// it resumes, and a lane released while its last capture still copies, leave none behind.
void record_known_captures(std::uint64_t count) noexcept;
[[nodiscard]] std::uint64_t known_captures() noexcept;

// The available RAM a Program's RAM monitor reads (start_ram_resize), for Programs started after the call: `reader`, or
// the system's reading when empty (the default). The prefix cache test drives a release and a growth with it.
void set_ram_available(std::function<std::uint64_t()> reader);
[[nodiscard]] std::function<std::uint64_t()> ram_available();

// With `on`, every Program takes the host prompt readout (the logits walked on the host, as the lossless route does) in
// place of the device readout of ops::readout_logits, for the prompts that complete after the call. Off by default. The
// constrained-decoding test's proof that the two agree.
void set_host_prompt_readout(bool on) noexcept;
[[nodiscard]] bool host_prompt_readout() noexcept;

// Called by every DFlash2 context call of the forward's sequential columns (DFlash2Drafter::context(first, count): a
// prompt call's, or a copy round's commit) with the columns' device features [count][features * H], their positions [count] and the call's stream,
// after the call is enqueued; none when empty (the default). The DFlash2 test reads a real prompt's features with it.
using ContextObserver =
    std::function<void(const std::uint16_t* features, const std::int32_t* positions, std::int32_t count, void* stream)>;
void set_context_observer(ContextObserver observer);
[[nodiscard]] ContextObserver context_observer();

} // namespace infernix::models::inkling2::testing
