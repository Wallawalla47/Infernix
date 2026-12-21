// Qwen4 n-gram trees (--ngram-tree-nodes; docs/maintainer/tree-verification.md, "N-gram trees") and DFlash2
// trees (--draft-tree-nodes; "Qwen4 DFlash2 trees") on a real artifact. Each prompt shows a code fragment twice, as
// version 1 and as version 2 (seven edits, each after more than 64 tokens both share), and asks for one of them again.
// Greedy streams with n-gram copies verified as trees and as chains (--ngram-draft-tokens 15, minimum match 12); both
// arms take every copy, to a two-path tree's depth, and the tree arm verifies every eligible tree
// (testing::set_ngram_policy_override), as the cost policy alone rarely would on an offloaded artifact. Each request
// generates kOutputs tokens with its stops off (the raw prompt has no chat template: the model first closes its turn
// with <|im_end|> and opens its own), past the answer's end (its first <|endoftext|>, after about 563 tokens on
// NVIDIA Dense8); the tokens after it carry no answer, and their logits move by several nats with the rounds'
// widths alone (on NVIDIA Dense8 a decode with copies and a plain decode of the same text put one such token 6.1 and
// 2.8 nats below their choices), so the regret criteria read the answers. Criteria:
//
//   exact       every tree arm runs the path-row check (testing::set_path_row_check) on every tree round: the round's
//               emitted tokens are the greedy walk of the tree over the call's own logits (gather and acceptance);
//               side rows' columns shared with row 0 give row 0's bits (the same tokens in the same call, on
//               offloaded experts too: the call's cache and CPU service serve both); the promoted one-row round's
//               records are the accepted row's as the tree call left them, and after a side branch the lane's pages
//               the row's own, bit for bit; with resident experts each tree row is its path's one-row call at the
//               tree's column count, bit for bit.
//   regret      each arm's stream scored on its own prefix by the lossless route (the exact model, BF16 KV, one
//               prefill): in its answer the tree arm has at most kExtraMisses more tokens whose regret (the
//               reference's top log-probability less the token's) exceeds 1 nat than the most any chain arm of the run
//               has on that prompt (chain arms of different drafters differ by up to 3 on NVIDIA Dense8), and none
//               above kStateRegret nats from its first difference with its own chain arm on (before it, its tokens are
//               the chain arm's choices). Verification widths differ between the arms, so the fast route's near-ties
//               may flip (FP4-Local: 1.9-2.2 nats); a state, gather or compaction error leaves tokens far below the
//               exact model's choice, and a state error keeps doing so. Each arm's worst regret after its answer is
//               reported, not judged.
//   engagement  the free-running tree arms verify trees. A copy meets its other source at the first edit only (after
//               it the followed version's match is the longer, so it leads the tree), so whether a free-running
//               stream ever takes a side branch depends on that one place. Side branches are required on anchored
//               requests instead: for each edit, a version pair that differs there alone, the request already
//               copying up to the edit's line, asked for version 1 and for version 2 (whichever source leads at the
//               tie, one of the two follows the other): at least one side branch over the 14.
//
// Without a drafter (n-gram copies alone), and with the DFlash2 companion when INFERNIX_QWEN4_DFLASH2 names it
// ("bundled": the artifact's own). With DFlash2 the run adds its trees, without copies, against its chains, held to
// the same criteria: a fixed block of INFERNIX_QWEN4_TREE_DRAFTS drafts (default 7: two paths of 8 with the experts
// in VRAM) and --draft-tokens auto (7 at most, the cut's length: up to three paths), each verifying every eligible
// tree (testing::set_neural_tree_policy(Always)) and taking side branches; trees enabled but never chosen (Never) give
// the chain arm's streams token for token (the option changes no chain round); the cost policy (the product's)
// verifies trees, at least its first probe (32 offers in); two requests at once in a four-lane Engine with every
// eligible tree (rounds of two rows verify chains, rounds of one may verify trees beside the other lane's state, and
// the records hold more rows than a tree's paths) against two requests' chains; and a seeded sampled tree arm (T 0.8)
// verifies trees, some taking a side branch, its mean regret reported beside a sampled chain arm's (the acceptance's
// law is the ops' test). On offloaded experts (Flash-Next) a tree round verifies at most 8 columns, so a fixed 7-draft
// block forms no tree: run it with INFERNIX_QWEN4_TREE_DRAFTS=3 (two paths of 4).
// Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact; INFERNIX_QWEN4_NGRAM names its n-gram volume
// (default <artifact>.ngram), INFERNIX_QWEN4_KV the KV storage (default int8). INFERNIX_QWEN4_TREE_NEURAL_ONLY runs
// the DFlash2 tree sections alone (another KV format's qualification of them), as k4v2 does, which refuses n-gram trees; INFERNIX_QWEN4_TREE_COSTS times
// DFlash2 tree rounds with their graphs and eagerly beside the chain's (costs; resident experts, a quiet GPU).

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/ngram_tree_testing.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "core/paged_kv_storage.h"
#include "models/qwen4/resident_experts.h"
#include "infernix/engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

constexpr std::uint32_t kOutputs         = 600;
constexpr std::uint32_t kAnchoredOutputs = 24;
constexpr std::uint32_t kContext          = 4096;
constexpr std::uint32_t kExtraMisses      = 2;
constexpr double kStateRegret             = 5.0;

// The lossless reference Engine, started the first time a comparison needs it (only streams that differ are scored),
// and stopped while a replay's Engine runs (one Program at a time: an offloaded artifact's expert cache takes the VRAM
// the other leaves).
class Reference {
public:
    Reference(const char* artifact, const char* ngram) : artifact_(artifact), ngram_(ngram) {}
    infernix::Engine& operator()();
    void release() { engine_.reset(); }

private:
    const char* artifact_;
    const char* ngram_;
    std::optional<infernix::Engine> engine_;
};

// Per-token regrets of `generated` after `prompt` under the lossless reference.
std::vector<double> regrets(infernix::Engine& reference, const Tokens& prompt, const Tokens& generated) {
    Tokens sequence = prompt;
    sequence.insert(sequence.end(), generated.begin(), generated.end());
    const infernix::ScoreResult scored =
        reference.score_tokens(std::move(sequence), static_cast<std::uint32_t>(prompt.size()), {.top_k = 1});
    std::vector<double> out(generated.size());
    for (std::size_t i = 0; i < generated.size(); ++i) {
        out[i] = static_cast<double>(scored.top_logprobs[i]) - static_cast<double>(scored.logprobs[i]);
    }
    return out;
}

constexpr const char* kVersionOne = R"(def merge_intervals(intervals):
    """Merge overlapping intervals and return them sorted by start."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


def total_coverage(intervals, limit=10):
    """Total length covered by the intervals, counting at most `limit` of them."""
    covered = 0
    for start, end in merge_intervals(intervals)[:limit]:
        covered += end - start
    return covered


def largest_gap(intervals):
    """The widest gap between consecutive merged intervals, 0 when they touch."""
    merged = merge_intervals(intervals)
    widest = 0
    for (_, previous_end), (next_start, _) in zip(merged, merged[1:]):
        widest = max(widest, next_start - previous_end)
    return widest


def clip_intervals(intervals, low, high):
    """Clip every interval to [low, high] and drop the ones left empty."""
    clipped = []
    for start, end in intervals:
        start, end = max(start, low), min(end, high)
        if start < end:
            clipped.append((start, end))
    return clipped


def intersect(first, second):
    """The intervals covered by both lists, merged and sorted by start."""
    result = []
    for a_start, a_end in merge_intervals(first):
        for b_start, b_end in merge_intervals(second):
            start, end = max(a_start, b_start), min(a_end, b_end)
            if start < end:
                result.append((start, end))
    return merge_intervals(result)


def summary(intervals):
    """A one-line description of the merged intervals."""
    merged = merge_intervals(intervals)
    count = len(merged)
    covered = total_coverage(merged, limit=count)
    return f"{count} intervals covering {covered} units, widest gap {largest_gap(merged)}"
)";

constexpr const char* kVersionTwo = R"(def merge_intervals(intervals):
    """Merge overlapping intervals and return them sorted by start."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start < last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


def total_coverage(intervals, limit=12):
    """Total length covered by the intervals, counting at most `limit` of them."""
    covered = 0
    for start, end in merge_intervals(intervals)[:limit]:
        covered += end - start
    return covered


def largest_gap(intervals):
    """The widest gap between consecutive merged intervals, 0 when they touch."""
    merged = merge_intervals(intervals)
    widest = 0
    for (_, previous_end), (next_start, _) in zip(merged, merged[1:]):
        widest = max(widest, next_start - previous_end - 1)
    return widest


def clip_intervals(intervals, low, high):
    """Clip every interval to [low, high] and drop the ones left empty."""
    clipped = []
    for start, end in intervals:
        start, end = max(start, low), min(end, high)
        if start <= end:
            clipped.append((start, end))
    return clipped


def intersect(first, second):
    """The intervals covered by both lists, merged and sorted by start."""
    result = []
    for a_start, a_end in merge_intervals(first):
        for b_start, b_end in merge_intervals(second):
            start, end = max(a_start, b_start), min(a_end, b_end)
            if start < end:
                result.append([start, end])
    return merge_intervals(result)


def summary(intervals):
    """A one-line description of the merged intervals."""
    merged = merge_intervals(intervals)
    count = len(merged) or 1
    covered = total_coverage(merged, limit=count)
    return f"{count} intervals covering {covered} units, largest gap {largest_gap(merged)}"
)";

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

// Two versions shown, then version `which` (1 or 2) asked for again and begun with `copied` (its text up to there).
std::string request(const std::string& one, const std::string& two, int which, const std::string& copied) {
    return "Two versions of intervals.py follow.\n\nVersion 1:\n```python\n" + one + "```\n\nVersion 2:\n```python\n" +
           two + "```\n\nWrite version " + std::to_string(which) + " again, exactly as it is above:\n```python\n" +
           copied;
}

// The free-running prompts: ask for version 1, or for version 2, begun with their shared first line.
std::vector<std::string> free_prompts() {
    return {request(kVersionOne, kVersionTwo, 1, "def merge_intervals(intervals):\n"),
            request(kVersionOne, kVersionTwo, 2, "def merge_intervals(intervals):\n")};
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end = text.find('\n', at);
        lines.push_back(text.substr(at, end - at));
        at = end == std::string::npos ? text.size() : end + 1;
    }
    return lines;
}

// The anchored prompts: for each line where the versions differ, version 1 beside version 1 with that line alone
// taken from version 2, asked for again as version 1 and as version 2, the copy already written up to that line (the
// versions' text up to there, which they share). At the edit both sources match the copy equally far back.
std::vector<std::string> anchored_prompts() {
    const std::vector<std::string> one = lines_of(kVersionOne), two = lines_of(kVersionTwo);
    std::vector<std::string> prompts;
    for (std::size_t e = 0; e < one.size() && e < two.size(); ++e) {
        if (one[e] == two[e]) { continue; }
        std::string single, copied;
        for (std::size_t i = 0; i < one.size(); ++i) { single += (i == e ? two[i] : one[i]) + "\n"; }
        for (std::size_t i = 0; i < e; ++i) { copied += one[i] + "\n"; }
        prompts.push_back(request(kVersionOne, single, 1, copied));
        prompts.push_back(request(kVersionOne, single, 2, copied));
    }
    return prompts;
}

using infernix::models::qwen4::testing::NeuralTreePolicy;
using infernix::models::qwen4::testing::PathRowCheck;
using infernix::models::qwen4::testing::PathRowRound;

struct ArmOptions {
    const char* draft_model       = nullptr; // DFlash2 (INFERNIX_QWEN4_DFLASH2), draft_tokens a block
    std::uint32_t draft_tokens    = 7;       // the block, or --draft-tokens auto's most
    bool copies                   = true;    // n-gram copies of 15 drafts, minimum match 12
    std::uint32_t ngram_tree_nodes = 0;
    std::uint32_t draft_tree_nodes = 0;      // DFlash2 trees (the first --draft-tree-nodes entry)
    bool auto_length              = false;   // --draft-tokens auto
    NeuralTreePolicy neural       = NeuralTreePolicy::Cost;
    float temperature             = 0.0F;    // seeded when positive
    std::uint32_t lanes           = 1;       // the Engine's lanes; above 1, the requests submitted at once
    bool row_check                = true;    // a tree arm checks its rounds (off to time them)
};

// The requests an arm runs: texts its own Engine tokenizes, each for `outputs` tokens.
struct Requests {
    std::vector<std::string> texts;
    std::uint32_t outputs = kOutputs;
};

struct Arm {
    ArmOptions options;
    std::vector<Tokens> prompts; // the requests as the arm's own Engine tokenized them
    std::vector<Tokens> streams;
    // N-gram tree rounds (tree_rounds, side_*) or, for a DFlash2 tree arm, DFlash2 tree rounds; copy rounds; and each
    // request's tree and side-branch rounds.
    std::uint64_t tree_rounds = 0, side_rounds = 0, side_drafts = 0, ngram_rounds = 0;
    std::vector<std::uint64_t> trees_by_request, sides_by_request;
    std::uint64_t shared_rounds = 0; // decode rounds of two or more rows (the Engine's runtime_stats)
    std::uint64_t rounds        = 0; // speculative rounds, every kind
    std::size_t tokens          = 0; // generated tokens
    double decode_seconds       = 0.0;
    infernix::TokenId end_of_text = 0; // <|endoftext|>
    // A tree arm's path-row check (testing::set_path_row_check) over its rounds, and its log of them.
    PathRowCheck checks;
    std::vector<PathRowRound> log;
};

// Each arm tokenizes its texts with its own Engine (one artifact, one tokenizer: no Engine of its own for that).
Arm run(const char* artifact, const char* ngram, const ArmOptions& arm_options, const Requests& requests) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    const char* kv  = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_context     = kContext;
    options.max_concurrency = arm_options.lanes;
    // Every lane's whole context: the pool holds at least one (the Engine refuses less), and with several lanes every
    // lane's request fits at once, so a round holds them all.
    options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(arm_options.lanes * kContext);
    if (arm_options.copies) {
        options.speculative.ngram_draft_tokens = 15;
        options.speculative.ngram_min_match    = 12;
        options.speculative.ngram_tree_nodes   = arm_options.ngram_tree_nodes;
    }
    if (arm_options.draft_model != nullptr) {
        options.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_model       = infernix::test::dflash2_draft_model(arm_options.draft_model);
        options.speculative.draft_tokens      = arm_options.draft_tokens;
        options.speculative.draft_tokens_auto = arm_options.auto_length;
        options.speculative.draft_tree_nodes.fill(arm_options.draft_tree_nodes);
    }
    // Copy arms take every copy, to a two-path tree's depth, and an n-gram tree arm verifies every eligible tree; a
    // DFlash2 tree arm verifies the trees its policy says; a tree arm checks every tree round. The overrides end with
    // the arm's Engine, on every path (the process's later Engines take the cost policies again).
    const bool trees = (arm_options.ngram_tree_nodes != 0 || arm_options.draft_tree_nodes != 0) && arm_options.row_check;
    struct PolicyOverride {
        PolicyOverride(NeuralTreePolicy neural, bool check) {
            infernix::models::qwen4::testing::set_ngram_policy_override(true);
            infernix::models::qwen4::testing::set_neural_tree_policy(neural);
            infernix::models::qwen4::testing::set_path_row_check(check);
        }
        ~PolicyOverride() {
            infernix::models::qwen4::testing::set_ngram_policy_override(false);
            infernix::models::qwen4::testing::set_neural_tree_policy(NeuralTreePolicy::Cost);
            infernix::models::qwen4::testing::set_path_row_check(false);
        }
        PolicyOverride(const PolicyOverride&)            = delete;
        PolicyOverride& operator=(const PolicyOverride&) = delete;
    } override_policy(arm_options.neural, trees);
    infernix::Engine engine(options, infernix::test::engine_host());
    Arm arm;
    arm.options = arm_options;
    for (const std::string& text : requests.texts) { arm.prompts.push_back(engine.tokenize_text(text)); }
    if (const Tokens end = engine.tokenize_text("<|endoftext|>"); end.size() == 1) {
        arm.end_of_text = end[0];
    } else {
        throw std::runtime_error("<|endoftext|> is not one token");
    }
    std::vector<infernix::GenerationHandle> handles;
    std::vector<infernix::GenerationResult> results;
    for (const Tokens& tokens : arm.prompts) {
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = requests.outputs;
        request.execution.sampling.temperature    = arm_options.temperature;
        request.execution.sampling.seed           = 20261207;
        request.execution.allow_prefix_reuse      = false;
        request.stop.include_model_defaults       = false;
        handles.push_back(engine.submit(engine.prepare_tokens(tokens), request));
        if (arm_options.lanes == 1) { results.push_back(handles.back().wait()); }
    }
    if (arm_options.lanes > 1) {
        for (infernix::GenerationHandle& handle : handles) { results.push_back(handle.wait()); }
    }
    for (const infernix::GenerationResult& result : results) {
        arm.streams.push_back(result.generated_token_ids);
        const bool neural = arm_options.draft_tree_nodes != 0;
        const std::uint64_t tree_rounds = neural ? result.speculative.tree_rounds : result.speculative.ngram_tree_rounds;
        const std::uint64_t side_rounds =
            neural ? result.speculative.tree_side_rounds : result.speculative.ngram_tree_side_rounds;
        arm.tree_rounds += tree_rounds;
        arm.side_rounds += side_rounds;
        arm.trees_by_request.push_back(tree_rounds);
        arm.sides_by_request.push_back(side_rounds);
        arm.side_drafts += neural ? result.speculative.tree_side_accepted_tokens
                                  : result.speculative.ngram_tree_side_accepted_tokens;
        arm.ngram_rounds += result.speculative.ngram_rounds;
        arm.rounds += result.speculative.rounds;
        arm.tokens += result.generated_token_ids.size();
        arm.decode_seconds += result.timings.decode_seconds;
    }
    const infernix::RuntimeStats stats = engine.runtime_stats();
    for (std::size_t b = 1; b < stats.execution.decode_by_batch.size(); ++b) {
        arm.shared_rounds += stats.execution.decode_by_batch[b].count;
    }
    if (trees) {
        arm.checks = infernix::models::qwen4::testing::path_row_check();
        arm.log    = infernix::models::qwen4::testing::path_row_rounds();
    }
    return arm;
}

Arm run(const char* artifact, const char* ngram, const ArmOptions& arm_options) {
    return run(artifact, ngram, arm_options, {.texts = free_prompts()});
}

// The lossless reference, as infernix_decode_quality_judge runs it: no fast path, BF16 KV, one prefill.
infernix::EngineOptions reference_options(const char* artifact, const char* ngram) {
    infernix::EngineOptions scoring;
    scoring.artifact_path = artifact;
    scoring.purpose       = infernix::EnginePurpose::CausalScoring;
    scoring.max_context   = kContext;
    scoring.prefill_chunk = kContext;
    scoring.kv_cache      = infernix::KvCacheStorage::BFloat16;
    scoring.lossless      = true;
    scoring.fast_paths    = false;
    if (ngram != nullptr) { scoring.ngram_volume_path = ngram; }
    return scoring;
}

infernix::Engine& Reference::operator()() {
    if (!engine_) { engine_.emplace(reference_options(artifact_, ngram_), infernix::test::engine_host()); }
    return *engine_;
}

// The path-row check of a tree arm's rounds (header: exact), with its counts. With resident experts each tree row is
// also held to its path's one-row call at the tree's column count, bit for bit (the fast route's verification
// arithmetic depends on a call's column count: the W-column calls' counts are reported).
int exact(const std::string& label, const Arm& tree) {
    const PathRowCheck& c = tree.checks;
    const auto u          = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    const bool referenced = c.referenced_rounds > 0;
    std::printf("  %s: path-row check of %llu tree rounds (%llu with their paths' one-row calls)\n", label.c_str(),
                u(c.rounds), u(c.referenced_rounds));
    std::printf("    greedy walks against the rounds' tokens: %llu of %llu rounds differ\n", u(c.greedy_mismatches),
                u(c.greedy_rounds));
    std::printf("    side rows' shared columns against row 0's: %llu of %llu differ in bits, %llu argmax flips, largest "
                "difference %.6g\n",
                u(c.shared_mismatches), u(c.shared_columns), u(c.shared_flips), c.shared_max_difference);
    std::printf("    promoted records against the accepted row's: %llu of %llu rounds differ; side branches' pages "
                "against the lane's after the copy-back: %llu of %llu rounds differ\n",
                u(c.promoted_mismatches), u(c.promoted_rounds), u(c.copied_mismatches), u(c.copied_rounds));
    if (referenced) {
        std::printf("    rows against their paths' one-row calls: %llu of %llu columns differ in bits (%llu by more "
                    "than 1), %llu argmax flips, largest difference %.6g\n",
                    u(c.reference_mismatches), u(c.reference_columns), u(c.reference_large), u(c.reference_flips),
                    c.reference_max_difference);
        std::printf("    paths padded to the tree's columns, against the tree's rows: %llu of %llu columns differ in "
                    "bits (%llu by more than 1), %llu argmax flips, largest difference %.6g\n",
                    u(c.padded_tree_mismatches), u(c.padded_columns), u(c.padded_tree_large), u(c.padded_tree_flips),
                    c.padded_tree_max_difference);
        std::printf("    paths padded, against their W-column calls: %llu of %llu columns differ in bits (%llu by "
                    "more than 1), %llu argmax flips, largest difference %.6g\n",
                    u(c.padded_reference_mismatches), u(c.padded_columns), u(c.padded_reference_large),
                    u(c.padded_reference_flips), c.padded_reference_max_difference);
        std::printf("    promoted records against the accepted path's one-row call's (rounds differing): GDN %llu, QSA "
                    "%llu, PLE %llu, drafter %llu; largest difference %.6g\n",
                    u(c.gdn_mismatches), u(c.qsa_mismatches), u(c.ple_mismatches), u(c.drafter_mismatches),
                    c.record_max_difference);
    }
    int failures = 0;
    failures += check(c.rounds == tree.tree_rounds, label + ": every tree round was checked");
    failures += check(c.greedy_mismatches == 0, label + ": each round emits the greedy walk of its tree");
    failures += check(c.shared_flips == 0 && c.shared_mismatches == 0,
                      label + ": side rows give row 0's bits at their shared columns");
    failures += check(c.promoted_rounds == c.rounds && c.promoted_mismatches == 0,
                      label + ": each round promotes its accepted row's records");
    failures += check(c.copied_rounds == tree.side_rounds && c.copied_mismatches == 0,
                      label + ": each side branch's pages are copied over the lane's");
    const char* kv = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    if (kv != nullptr && infernix::kv_storage_has_exact_window(infernix::test::parse_kv_cache_storage(kv))) {
        std::printf("    the lane's exact window against the accepted row's exact rows: %llu of %llu rounds differ\n",
                    u(c.window_mismatches), u(c.window_rounds));
        failures += check(c.window_rounds == c.rounds && c.window_mismatches == 0,
                          label + ": each round's accepted row gives the lane's window its exact rows");
    }
    if (referenced) {
        failures += check(c.padded_columns == c.reference_columns && c.padded_tree_mismatches == 0,
                          label + ": each tree row is its path's one-row call at the tree's columns, bit for bit");
    }
    return failures;
}

// The length of a stream's answer: its tokens before its first <|endoftext|> (the test generates past it, its stops
// off, so every stream has kOutputs tokens; the <|im_end|> that opens a stream closes the prompt's turn).
std::size_t answer_length(const Tokens& stream, infernix::TokenId end_of_text) {
    return static_cast<std::size_t>(std::find(stream.begin(), stream.end(), end_of_text) - stream.begin());
}

// The largest of r[from, to) and its index (from when empty: 0 at from).
std::pair<double, std::size_t> worst(const std::vector<double>& r, std::size_t from, std::size_t to) {
    std::pair<double, std::size_t> out{0.0, from};
    for (std::size_t i = from; i < to && i < r.size(); ++i) {
        if (r[i] > out.first) { out = {r[i], i}; }
    }
    return out;
}

std::uint32_t misses(const std::vector<double>& r, std::size_t length) {
    const auto end = r.begin() + static_cast<std::ptrdiff_t>(std::min(length, r.size()));
    return static_cast<std::uint32_t>(std::count_if(r.begin(), end, [](double x) { return x > 1.0; }));
}

// `chains`: every chain arm of the run (`chain`, the tree arm's own, among them), each a chain decoding of the same
// route; the tree arm's misses are held to the most of theirs, since chain arms of different drafters differ from
// each other too (NVIDIA Dense8, whose 4-bit expert activations flip more near-ties: 7 against 4 on one prompt).
// `require`: what the tree arm must have verified (tree rounds that took side branches, tree rounds, or nothing).
// The criteria read each stream's answer (answer_length); its worst regret after the answer is reported.
enum class Require { Sides, Trees, Nothing };
int compare(const char* label, Reference& reference, const std::vector<Tokens>& prompts, const Arm& tree,
            const Arm& chain, const std::vector<const Arm*>& chains, Require require = Require::Sides) {
    int failures = 0;
    std::printf("%s: tree arm %llu tree rounds, %llu took a side branch (%llu drafts), %llu copy rounds; "
                "chain arm %llu copy rounds\n",
                label, static_cast<unsigned long long>(tree.tree_rounds), static_cast<unsigned long long>(tree.side_rounds),
                static_cast<unsigned long long>(tree.side_drafts), static_cast<unsigned long long>(tree.ngram_rounds),
                static_cast<unsigned long long>(chain.ngram_rounds));
    if (require != Require::Nothing) {
        failures += check(tree.tree_rounds > 0, std::string(label) + ": the tree arm verified trees");
    }
    if (require == Require::Sides) {
        failures += check(tree.side_rounds > 0 && tree.side_drafts >= tree.side_rounds,
                          std::string(label) + ": some tree round accepted a side branch");
    }
    failures += exact(label, tree);
    // The log's requests (one lane: in order; a request starts where the position falls back).
    std::vector<std::vector<PathRowRound>> logged(1);
    for (std::size_t k = 0; k < tree.log.size(); ++k) {
        if (k > 0 && tree.log[k].position < tree.log[k - 1].position) { logged.emplace_back(); }
        logged.back().push_back(tree.log[k]);
    }
    for (std::size_t p = 0; p < prompts.size(); ++p) {
        const std::string name = std::string(label) + " prompt " + std::to_string(p);
        const Tokens& a        = tree.streams[p];
        const Tokens& b        = chain.streams[p];
        const std::size_t na = answer_length(a, tree.end_of_text), nb = answer_length(b, chain.end_of_text);
        if (na == 0 || nb == 0) {
            failures += check(false, name + ": both streams hold an answer before their end-of-text token");
            continue;
        }
        if (na == nb && std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(na), b.begin())) {
            // The answers' worst regret, and each stream's after the answer (reported, not judged).
            const std::vector<double> tree_regret  = regrets(reference(), prompts[p], a);
            const std::vector<double> chain_regret = regrets(reference(), prompts[p], b);
            const auto [answer_worst, answer_at]     = worst(chain_regret, 0, nb);
            const auto [tree_after, tree_after_at]   = worst(tree_regret, na, a.size());
            const auto [chain_after, chain_after_at] = worst(chain_regret, nb, b.size());
            std::printf("  %s: identical answers of %zu tokens, worst regret %.3f at %zu; after the answers' "
                        "end, worst regret tree %.3f at %zu, chain %.3f at %zu (not judged)\n",
                        name.c_str(), na, answer_worst, answer_at, tree_after, tree_after_at, chain_after,
                        chain_after_at);
            failures += check(true, name + ": identical answers");
            continue;
        }
        std::size_t at = 0;
        while (at < na && at < nb && a[at] == b[at]) { ++at; }
        const std::vector<double> tree_regret  = regrets(reference(), prompts[p], a);
        const std::vector<double> chain_regret = regrets(reference(), prompts[p], b);
        std::uint32_t chain_misses             = misses(chain_regret, nb);
        for (const Arm* other : chains) {
            if (other != &chain && p < other->streams.size()) {
                chain_misses = std::max(chain_misses, misses(regrets(reference(), prompts[p], other->streams[p]),
                                                             answer_length(other->streams[p], other->end_of_text)));
            }
        }
        // Before the first difference the tree arm's tokens are the chain arm's own choices. From it on the tree's
        // answer is judged through its own end token: an answer that stops while the chain's continues (a strict
        // prefix, at == na) differs exactly there, at its end token (RX-722).
        const auto [tree_worst, tree_worst_at] = worst(tree_regret, at, std::min(na + 1, a.size()));
        const double prefix_worst              = worst(tree_regret, 0, at).first;
        const double chain_worst               = worst(chain_regret, 0, nb).first;
        std::printf("  %s: answers of %zu and %zu tokens, first difference at %zu (regret tree %.3f, chain %.3f); worst "
                    "regret from there tree %.3f at %zu (before it %.3f), chain %.3f; tokens above 1 nat tree %u, chain "
                    "%u, most of the chain arms %u\n",
                    name.c_str(), na, nb, at, at < a.size() ? tree_regret[at] : 0.0, at < b.size() ? chain_regret[at] : 0.0,
                    tree_worst, tree_worst_at, prefix_worst, chain_worst, misses(tree_regret, na),
                    misses(chain_regret, nb), chain_misses);
        // After the answer (the text the stops would have cut): reported, as these tokens carry no answer.
        const auto [tree_after, tree_after_at]   = worst(tree_regret, na, a.size());
        const auto [chain_after, chain_after_at] = worst(chain_regret, nb, b.size());
        std::printf("  %s: after the answers' end, worst regret tree %.3f at %zu, chain %.3f at %zu (not judged)\n",
                    name.c_str(), tree_after, tree_after_at, chain_after, chain_after_at);
        if (tree.options.lanes == 1 && p < logged.size()) {
            const auto position = static_cast<std::int32_t>(prompts[p].size() + at);
            for (const PathRowRound& r : logged[p]) {
                if (r.position + r.width < position - 24 || r.position > position + 1) { continue; }
                std::printf("    tree round at %d (first difference at %d): %d paths of %d, took row %d, %d drafts, "
                            "branch %d\n",
                            r.position, position, r.paths, r.width, r.taken, r.accepted, r.branch);
            }
        }
        failures += check(misses(tree_regret, na) <= chain_misses + kExtraMisses,
                          name + ": no more answer tokens above 1 nat of regret than the chain arms' (+" +
                              std::to_string(kExtraMisses) + ")");
        failures += check(tree_worst <= kStateRegret,
                          name + ": no answer token from the first difference on far below the exact model's choice "
                                 "(worst regret " + std::to_string(tree_worst) + " nats)");
    }
    return failures;
}

// A sampled tree arm against a sampled chain arm (each seeded; their streams differ from the first draw on): both
// complete, the tree arm verifies trees, takes side branches and passes the path-row check, and both streams' mean
// regret under the reference is reported (a smoke check of the route; the acceptance's law is
// tests/ops/test_speculative_tree.cpp's).
int sampled(const char* label, Reference& reference, const std::vector<Tokens>& prompts, const Arm& tree,
            const Arm& chain) {
    int failures = 0;
    std::printf("%s: tree arm %llu tree rounds, %llu took a side branch (%llu drafts)\n", label,
                static_cast<unsigned long long>(tree.tree_rounds), static_cast<unsigned long long>(tree.side_rounds),
                static_cast<unsigned long long>(tree.side_drafts));
    failures += check(tree.tree_rounds > 0, std::string(label) + ": the tree arm verified trees");
    failures += check(tree.side_rounds > 0, std::string(label) + ": some tree round accepted a side branch");
    failures += exact(label, tree);
    for (std::size_t p = 0; p < prompts.size(); ++p) {
        const std::string name = std::string(label) + " prompt " + std::to_string(p);
        failures += check(tree.streams[p].size() == kOutputs && chain.streams[p].size() == kOutputs,
                          name + ": both streams complete");
        const auto mean = [](const std::vector<double>& r) {
            double sum = 0.0;
            for (const double x : r) { sum += x; }
            return r.empty() ? 0.0 : sum / static_cast<double>(r.size());
        };
        // Over each stream's answer (answer_length).
        const std::size_t na = answer_length(tree.streams[p], tree.end_of_text);
        const std::size_t nb = answer_length(chain.streams[p], chain.end_of_text);
        std::vector<double> tree_regret  = regrets(reference(), prompts[p], tree.streams[p]);
        std::vector<double> chain_regret = regrets(reference(), prompts[p], chain.streams[p]);
        tree_regret.resize(na);
        chain_regret.resize(nb);
        std::printf("  %s: answers of %zu and %zu tokens; mean regret tree %.4f, chain %.4f; tokens above 1 nat tree %u, "
                    "chain %u\n",
                    name.c_str(), na, nb, mean(tree_regret), mean(chain_regret), misses(tree_regret, na),
                    misses(chain_regret, nb));
    }
    return failures;
}

// The anchored requests (header: engagement) of an n-gram tree arm's options: the path-row check of their rounds, and
// at least one side branch over them.
int anchored(const char* label, const char* artifact, const char* ngram, const ArmOptions& options) {
    const Arm arm = run(artifact, ngram, options, {.texts = anchored_prompts(), .outputs = kAnchoredOutputs});
    const auto u  = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::printf("%s, anchored at each edit: %llu tree rounds, %llu took a side branch (%llu drafts)\n", label,
                u(arm.tree_rounds), u(arm.side_rounds), u(arm.side_drafts));
    for (std::size_t r = 0; r < arm.trees_by_request.size(); ++r) {
        std::printf("    edit %zu, version %zu asked: %llu tree rounds, %llu side branches\n", r / 2 + 1, r % 2 + 1,
                    u(arm.trees_by_request[r]), u(arm.sides_by_request[r]));
    }
    int failures = check(arm.side_rounds > 0 && arm.side_drafts >= arm.side_rounds,
                         std::string(label) + ", anchored: some tree round accepted a side branch");
    failures += exact(std::string(label) + ", anchored", arm);
    return failures;
}

// INFERNIX_QWEN4_TREE_COSTS: a DFlash2 tree round's time with its shape's graph and launched eagerly (testing::
// set_tree_capture), beside the chain rounds, one process: the 7-draft chain arm, then every eligible round a tree
// (Always) captured and eager, two repetitions in rotating order. Reports decode time per round and tokens per
// second (greedy, one lane; time it on a quiet GPU). Fails only if a tree arm verified no tree or the arms' tokens
// differ between captured and eager (one computation, launched two ways).
int costs(const char* artifact, const char* ngram, const char* dflash2) {
    namespace testing = infernix::models::qwen4::testing;
    if (dflash2 == nullptr) {
        std::printf("skip: INFERNIX_QWEN4_TREE_COSTS needs INFERNIX_QWEN4_DFLASH2\n");
        return 77;
    }
    const ArmOptions chain{.draft_model = dflash2, .copies = false};
    const ArmOptions trees{.draft_model = dflash2, .copies = false, .draft_tree_nodes = 16,
                           .neural = NeuralTreePolicy::Always, .row_check = false};
    struct Kind {
        const char* name;
        const ArmOptions* options;
        bool capture;
    };
    const std::array<Kind, 3> kinds{{{"chain", &chain, true}, {"trees, captured", &trees, true},
                                     {"trees, eager", &trees, false}}};
    int failures = 0;
    std::optional<std::vector<Tokens>> captured_streams;
    for (int rep = 0; rep < 2; ++rep) {
        for (int k = 0; k < 3; ++k) {
            const Kind& kind = kinds[static_cast<std::size_t>((k + rep) % 3)];
            testing::set_tree_capture(kind.capture);
            const Arm arm = run(artifact, ngram, *kind.options);
            testing::set_tree_capture(true);
            std::printf("[costs] rep %d %s: %llu rounds (%llu trees), %zu tokens, decode %.3f s, %.3f ms a round, "
                        "%.1f tok/s\n",
                        rep, kind.name, static_cast<unsigned long long>(arm.rounds),
                        static_cast<unsigned long long>(arm.tree_rounds), arm.tokens, arm.decode_seconds,
                        arm.rounds > 0 ? 1e3 * arm.decode_seconds / static_cast<double>(arm.rounds) : 0.0,
                        arm.decode_seconds > 0.0 ? static_cast<double>(arm.tokens) / arm.decode_seconds : 0.0);
            if (kind.options == &trees) {
                failures += check(arm.tree_rounds > 0, std::string(kind.name) + ": tree rounds ran");
                if (!captured_streams) {
                    captured_streams = arm.streams;
                } else {
                    failures += check(arm.streams == *captured_streams,
                                      std::string(kind.name) + ": the tree arms' tokens alike, captured or eager");
                }
            }
        }
    }
    std::printf(failures == 0 ? "ngram tree costs passed\n" : "ngram tree costs: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

} // namespace

INFERNIX_REAL_TEST(ngram_tree) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("skip: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram   = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const char* dflash2 = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    try {
        const bool with_dflash2 = dflash2 != nullptr && *dflash2 != '\0';
        const char* kv          = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
        const bool refuses      = kv != nullptr && infernix::test::parse_kv_cache_storage(kv) == infernix::KvCacheStorage::Q4KeyVq2Value;
        const bool neural_only  = refuses || ::infernix::test::test_env("INFERNIX_QWEN4_TREE_NEURAL_ONLY") != nullptr;
        if (refuses) {
            infernix::EngineOptions options;
            options.artifact_path = artifact;
            if (ngram != nullptr) { options.ngram_volume_path = ngram; }
            options.kv_cache                       = infernix::KvCacheStorage::Q4KeyVq2Value;
            options.speculative.ngram_draft_tokens = 15;
            options.speculative.ngram_tree_nodes   = 16;
            bool refused = false;
            try {
                (void)infernix::Engine::plan(options);
            } catch (const std::invalid_argument& error) {
                refused = std::string(error.what()).find("n-gram trees") != std::string::npos;
            }
            if (check(refused, "K4V2 KV refuses n-gram trees") != 0) { return 1; }
        }
        if (neural_only && !with_dflash2) {
            std::printf("skip: DFlash2 trees alone need INFERNIX_QWEN4_DFLASH2\n");
            return 77;
        }
        if (::infernix::test::test_env("INFERNIX_QWEN4_TREE_COSTS") != nullptr) {
            return costs(artifact, ngram, with_dflash2 ? dflash2 : nullptr);
        }
        std::optional<Arm> copies_tree, copies_chain, dflash2_tree, dflash2_chain;
        if (!neural_only) {
            copies_tree.emplace(run(artifact, ngram, {.ngram_tree_nodes = 16}));
            copies_chain.emplace(run(artifact, ngram, {}));
        }
        // DFlash2 trees, without copies: forced, never chosen, the chains; with --draft-tokens auto; the cost policy;
        // two requests at once; sampled.
        std::optional<Arm> neural_tree, neural_never, neural_chain, auto_tree, auto_chain, cost_tree, pair_tree,
            pair_chain, sampled_tree, sampled_chain;
        // The fixed block of the DFlash2 tree sections (INFERNIX_QWEN4_TREE_DRAFTS, 1-7). By default 7 (two paths of 8)
        // with resident experts and 3 (two paths of 4) with offloaded ones, which verify a tree round in at most 8
        // columns: the Engine refuses a longer fixed block beside --draft-tree-nodes there.
        std::uint32_t tree_drafts = 7;
        if (with_dflash2) {
            infernix::EngineOptions plan;
            plan.artifact_path = artifact;
            if (ngram != nullptr) { plan.ngram_volume_path = ngram; }
            plan.max_context = kContext;
            plan.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(kContext);
            if (!infernix::test::resident_experts(plan)) { tree_drafts = 3; }
        }
        if (const char* drafts = ::infernix::test::test_env("INFERNIX_QWEN4_TREE_DRAFTS"); drafts != nullptr && *drafts != '\0') {
            tree_drafts = static_cast<std::uint32_t>(std::stoul(drafts));
            if (tree_drafts < 1 || tree_drafts > 7) {
                std::printf("FAIL: INFERNIX_QWEN4_TREE_DRAFTS must be 1-7\n");
                return 1;
            }
        }
        const std::string fixed = "DFlash2 " + std::to_string(tree_drafts) + " trees";
        const bool neural = with_dflash2;
        int failures = 0;
        if (with_dflash2) {
            if (!neural_only) {
                dflash2_tree.emplace(run(artifact, ngram, {.draft_model = dflash2, .ngram_tree_nodes = 16}));
                dflash2_chain.emplace(run(artifact, ngram, {.draft_model = dflash2}));
            }
            // An N the block admits (draft tokens + 2 .. 32): 16, as the product's examples.
            const ArmOptions trees{.draft_model = dflash2, .draft_tokens = tree_drafts, .copies = false,
                                   .draft_tree_nodes = 16, .neural = NeuralTreePolicy::Always};
            const ArmOptions chains_only{.draft_model = dflash2, .draft_tokens = tree_drafts, .copies = false};
            ArmOptions never = trees, auto_trees = trees, auto_chains = chains_only, cost = trees, pair_trees = trees,
                       pair_chains = chains_only, sampled_trees = trees, sampled_chains = chains_only;
            never.neural            = NeuralTreePolicy::Never;
            auto_trees.draft_tokens  = 7;
            auto_chains.draft_tokens = 7;
            auto_trees.auto_length  = true;
            auto_chains.auto_length = true;
            cost.neural             = NeuralTreePolicy::Cost;
            pair_trees.lanes        = 4;
            pair_chains.lanes       = 4;
            sampled_trees.temperature  = 0.8F;
            sampled_chains.temperature = 0.8F;
            neural_tree.emplace(run(artifact, ngram, trees));
            neural_never.emplace(run(artifact, ngram, never));
            neural_chain.emplace(run(artifact, ngram, chains_only));
            auto_tree.emplace(run(artifact, ngram, auto_trees));
            auto_chain.emplace(run(artifact, ngram, auto_chains));
            cost_tree.emplace(run(artifact, ngram, cost));
            pair_tree.emplace(run(artifact, ngram, pair_trees));
            pair_chain.emplace(run(artifact, ngram, pair_chains));
            sampled_tree.emplace(run(artifact, ngram, sampled_trees));
            sampled_chain.emplace(run(artifact, ngram, sampled_chains));
        }
        const std::vector<Tokens>& prompts = neural_only ? neural_chain->prompts : copies_tree->prompts;
        bool alike                         = true;
        for (const std::optional<Arm>* arm :
             {&copies_tree, &copies_chain, &dflash2_tree, &dflash2_chain, &neural_tree, &neural_never, &neural_chain,
              &auto_tree, &auto_chain, &cost_tree, &pair_tree, &pair_chain, &sampled_tree, &sampled_chain}) {
            alike = alike && (!arm->has_value() || (*arm)->prompts == prompts);
        }
        failures += check(alike, "every arm tokenized the prompts alike");
        std::vector<const Arm*> chains;
        for (const std::optional<Arm>* arm : {&copies_chain, &dflash2_chain, &neural_chain, &auto_chain}) {
            if (arm->has_value()) { chains.push_back(&**arm); }
        }
        Reference reference(artifact, ngram);
        if (!neural_only) {
            failures += compare("copies alone", reference, prompts, *copies_tree, *copies_chain, chains,
                                Require::Trees);
        }
        if (with_dflash2 && !neural_only) {
            failures += compare("DFlash2 7 + copies", reference, prompts, *dflash2_tree, *dflash2_chain,
                                chains, Require::Trees);
        }
        if (neural) {
            failures += compare(fixed.c_str(), reference, prompts, *neural_tree, *neural_chain, chains);
            failures += compare("DFlash2 auto trees", reference, prompts, *auto_tree, *auto_chain, chains);
            failures += compare((fixed + ", cost policy").c_str(), reference, prompts, *cost_tree,
                                *neural_chain, chains, Require::Trees);
            std::vector<const Arm*> pair_chains = chains;
            pair_chains.push_back(&*pair_chain);
            failures += compare((fixed + ", two requests at once").c_str(), reference, prompts,
                                *pair_tree, *pair_chain, pair_chains, Require::Nothing);
            // The arm is only "at once" if the two requests shared decode rounds (those verify chains).
            std::printf("  %s, two requests at once: %llu shared rounds (chain arm %llu)\n", fixed.c_str(),
                        static_cast<unsigned long long>(pair_tree->shared_rounds),
                        static_cast<unsigned long long>(pair_chain->shared_rounds));
            failures += check(pair_tree->shared_rounds > 0 && pair_chain->shared_rounds > 0,
                              fixed + ", two requests at once: the requests shared decode rounds");
            failures += check(neural_never->tree_rounds == 0 && neural_never->streams == neural_chain->streams,
                              "DFlash2 trees enabled but never chosen: no tree round, the chain arm's streams");
            failures += sampled((fixed + " sampled").c_str(), reference, prompts, *sampled_tree, *sampled_chain);
        }
        // Side branches on the anchored requests, for each n-gram tree configuration (one Program at a time).
        reference.release();
        if (!neural_only) { failures += anchored("copies alone", artifact, ngram, {.ngram_tree_nodes = 16}); }
        if (with_dflash2 && !neural_only) {
            failures += anchored("DFlash2 7 + copies", artifact, ngram, {.draft_model = dflash2, .ngram_tree_nodes = 16});
        }
        std::printf(failures == 0 ? "ngram tree real test passed\n" : "ngram tree real test: %d failure(s)\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
