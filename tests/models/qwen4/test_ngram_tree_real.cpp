// Qwen4 n-gram trees (--ngram-tree-nodes; docs/maintainer/tree-verification.md, "N-gram trees") and DFlash2
// trees (--draft-tree-nodes; "Qwen4 DFlash2 trees") on a real artifact. Each prompt shows a code fragment twice, as version 1 and as version 2 (seven edits, each after
// more than 64 tokens both share), and asks for one of them again. While a copy runs through shared text both
// versions match equally and the newer, version 2, is the copy's main chain, so a copy of version 1 meets its
// other source as a side branch at every edit. Greedy streams with n-gram copies verified as trees and as
// chains (--ngram-draft-tokens 15, minimum match 12); both arms take every copy, to a two-path tree's depth, and
// the tree arm verifies every eligible tree (testing::set_ngram_policy_override), as the cost policy alone rarely
// would on an offloaded artifact:
//
//   rounds      the tree arm verifies n-gram tree rounds, and some accept the other source's branch;
//   exactness   each arm's stream scored on its own prefix by the lossless route (the exact model, BF16 KV, one
//               prefill): the tree arm has at most kExtraMisses more tokens whose regret (the reference's top
//               log-probability less the token's) exceeds 1 nat than the most any chain arm of the run has on
//               that prompt (copies alone and with DFlash2 are both chain decodings of the route, and differ by
//               up to 3 on NVIDIA Dense8), and none above kStateRegret nats from its first difference with its
//               own chain arm on (before it, its tokens are the chain arm's choices: Dense8's chain arms hold a
//               5.15-nat one, from its 4-bit expert activations). Verification widths differ between the arms,
//               so the fast route's near-ties may flip (FP4-Local: 1.9-2.2 nats, the chain arm's first token
//               among them); a state, gather or compaction error leaves tokens far below the exact model's
//               choice, and a state error keeps doing so. The first difference between the arms is reported
//               with both tokens' regrets.
//
// Without a drafter (n-gram copies alone), and with the DFlash2 companion when INFERNIX_QWEN4_DFLASH2 names it
// ("bundled": the artifact's own). With DFlash2 the run adds its trees, without copies, against its chains, held to
// the same criteria: a fixed block of INFERNIX_QWEN4_TREE_DRAFTS drafts (default 7: two paths of 8 with the experts
// in VRAM) and --draft-tokens auto (7 at most, the cut's length: up to three paths), each verifying every eligible
// tree (testing::set_neural_tree_policy(Always)); trees enabled but never chosen (Never) give the chain arm's streams
// token for token (the option changes no chain round); the cost policy (the product's) verifies trees, at least its
// first probe (32 offers in), under the same regret criteria; two requests at once with every eligible tree (rounds of
// two rows verify chains, rounds of one may verify trees beside the other lane's state) against two requests' chains,
// by the regret criteria alone; and a seeded sampled tree arm (T 0.8) verifies trees, some taking a side branch, its
// mean regret reported beside a sampled chain arm's (a smoke check: the acceptance's exactness is the ops' test). On
// offloaded experts (Flash-Next) a tree round verifies at most 8 columns, so a fixed 7-draft block forms no tree: run
// it with INFERNIX_QWEN4_TREE_DRAFTS=3 (two paths of 4).
// Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact; INFERNIX_QWEN4_NGRAM names its n-gram volume
// (default <artifact>.ngram), INFERNIX_QWEN4_KV the KV storage (default int8). INFERNIX_QWEN4_TREE_NEURAL_ONLY runs
// the DFlash2 tree sections alone (another KV format's qualification of them); INFERNIX_QWEN4_TREE_CHECK runs the
// path-row check alone instead (check_rows; resident experts; =auto its --draft-tokens auto arm alone);
// INFERNIX_QWEN4_TREE_COSTS times DFlash2 tree rounds with their graphs and eagerly beside the chain's (costs;
// resident experts, a quiet GPU).

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/ngram_tree_testing.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "models/qwen4/resident_experts.h"
#include "infernix/engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

// The lossless reference Engine, started the first time a comparison needs it (only streams that differ are scored).
using Reference = std::function<infernix::Engine&()>;

constexpr std::uint32_t kOutputs     = 600;
constexpr std::uint32_t kContext      = 4096;
constexpr std::uint32_t kExtraMisses  = 2;
constexpr double kStateRegret         = 5.0;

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

std::string prompt(int variant) {
    // Two prompts: ask for version 1 (the older source, a side branch), or for version 2 (the main chain).
    std::string text = std::string("Two versions of intervals.py follow.\n\nVersion 1:\n```python\n") + kVersionOne +
                       "```\n\nVersion 2:\n```python\n" + kVersionTwo + "```\n\n";
    text += variant == 0 ? "Write version 1 again, exactly as it is above:\n```python\ndef merge_intervals(intervals):\n"
                         : "Write version 2 again, exactly as it is above:\n```python\ndef merge_intervals(intervals):\n";
    return text;
}

using infernix::models::qwen4::testing::NeuralTreePolicy;

struct Arm {
    std::vector<Tokens> prompts; // the two prompts as the arm's own Engine tokenized them
    std::vector<Tokens> streams;
    // N-gram tree rounds (tree_rounds, side_*) or, for a DFlash2 tree arm, DFlash2 tree rounds; copy rounds.
    std::uint64_t tree_rounds = 0, side_rounds = 0, side_drafts = 0, ngram_rounds = 0;
    std::uint64_t shared_rounds = 0; // decode rounds of two or more rows (the Engine's runtime_stats)
    std::uint64_t rounds        = 0; // speculative rounds, every kind
    std::size_t tokens          = 0; // generated tokens
    double decode_seconds       = 0.0;
};

struct ArmOptions {
    const char* draft_model       = nullptr; // DFlash2 (INFERNIX_QWEN4_DFLASH2), draft_tokens a block
    std::uint32_t draft_tokens    = 7;       // the block, or --draft-tokens auto's most
    bool copies                   = true;    // n-gram copies of 15 drafts, minimum match 12
    std::uint32_t ngram_tree_nodes = 0;
    std::uint32_t draft_tree_nodes = 0;      // DFlash2 trees (the first --draft-tree-nodes entry)
    bool auto_length              = false;   // --draft-tokens auto
    NeuralTreePolicy neural       = NeuralTreePolicy::Cost;
    float temperature             = 0.0F;    // seeded when positive
    std::uint32_t lanes           = 1;       // above 1: the two prompts submitted at once
};

// Each arm tokenizes the prompts with its own Engine (one artifact, one tokenizer: no Engine of its own for that).
Arm run(const char* artifact, const char* ngram, const ArmOptions& arm_options) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    const char* kv  = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_context     = kContext;
    options.max_concurrency = arm_options.lanes;
    // Room for every lane's request at once: the default pool (2,048 tokens) holds one prompt and its kOutputs, so
    // the second request would wait for the first to finish and no round would hold both.
    if (arm_options.lanes > 1) {
        options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(arm_options.lanes * kContext);
    }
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
    // DFlash2 tree arm verifies the trees its policy says. The overrides end with the arm's Engine, on every path (the
    // process's later Engines take the cost policies again).
    struct PolicyOverride {
        explicit PolicyOverride(NeuralTreePolicy neural) {
            infernix::models::qwen4::testing::set_ngram_policy_override(true);
            infernix::models::qwen4::testing::set_neural_tree_policy(neural);
        }
        ~PolicyOverride() {
            infernix::models::qwen4::testing::set_ngram_policy_override(false);
            infernix::models::qwen4::testing::set_neural_tree_policy(NeuralTreePolicy::Cost);
        }
        PolicyOverride(const PolicyOverride&)            = delete;
        PolicyOverride& operator=(const PolicyOverride&) = delete;
    } override_policy(arm_options.neural);
    infernix::Engine engine(options, infernix::test::engine_host());
    Arm arm;
    for (int variant = 0; variant < 2; ++variant) { arm.prompts.push_back(engine.tokenize_text(prompt(variant))); }
    std::vector<infernix::GenerationHandle> handles;
    std::vector<infernix::GenerationResult> results;
    for (const Tokens& tokens : arm.prompts) {
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = kOutputs;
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
        arm.tree_rounds += neural ? result.speculative.tree_rounds : result.speculative.ngram_tree_rounds;
        arm.side_rounds += neural ? result.speculative.tree_side_rounds : result.speculative.ngram_tree_side_rounds;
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
    return arm;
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

std::uint32_t misses(const std::vector<double>& r) {
    return static_cast<std::uint32_t>(std::count_if(r.begin(), r.end(), [](double x) { return x > 1.0; }));
}

// `chains`: every chain arm of the run (`chain`, the tree arm's own, among them), each a chain decoding of the same
// route; the tree arm's misses are held to the most of theirs, since chain arms of different drafters differ from
// each other too (NVIDIA Dense8, whose 4-bit expert activations flip more near-ties: 7 against 4 on one prompt).
// `require`: what the tree arm must have verified (tree rounds that took side branches, tree rounds, or nothing).
enum class Require { Sides, Trees, Nothing };
int compare(const char* label, const Reference& reference, const std::vector<Tokens>& prompts, const Arm& tree,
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
    for (std::size_t p = 0; p < prompts.size(); ++p) {
        const std::string name = std::string(label) + " prompt " + std::to_string(p);
        const Tokens& a        = tree.streams[p];
        const Tokens& b        = chain.streams[p];
        if (a.size() != b.size()) {
            failures += check(false, name + ": one stream stopped early");
            continue;
        }
        if (a == b) {
            failures += check(true, name + ": identical streams");
            continue;
        }
        std::size_t at = 0;
        while (a[at] == b[at]) { ++at; }
        const std::vector<double> tree_regret  = regrets(reference(), prompts[p], a);
        const std::vector<double> chain_regret = regrets(reference(), prompts[p], b);
        std::uint32_t chain_misses             = misses(chain_regret);
        for (const Arm* other : chains) {
            if (other != &chain && p < other->streams.size()) {
                chain_misses = std::max(chain_misses, misses(regrets(reference(), prompts[p], other->streams[p])));
            }
        }
        // Before the first difference the tree arm's tokens are the chain arm's own choices.
        const double tree_worst    = *std::max_element(tree_regret.begin() + static_cast<std::ptrdiff_t>(at), tree_regret.end());
        const double prefix_worst  = at == 0 ? 0.0 : *std::max_element(tree_regret.begin(), tree_regret.begin() +
                                                                                               static_cast<std::ptrdiff_t>(at));
        const double chain_worst   = *std::max_element(chain_regret.begin(), chain_regret.end());
        std::printf("  %s: first difference at %zu (regret tree %.3f, chain %.3f); worst regret from there tree %.3f "
                    "(before it %.3f), chain %.3f; tokens above 1 nat tree %u, chain %u, most of the chain arms %u\n",
                    name.c_str(), at, tree_regret[at], chain_regret[at], tree_worst, prefix_worst, chain_worst,
                    misses(tree_regret), misses(chain_regret), chain_misses);
        failures += check(misses(tree_regret) <= chain_misses + kExtraMisses,
                          name + ": no more tokens above 1 nat of regret than the chain arms' (+" +
                              std::to_string(kExtraMisses) + ")");
        failures += check(tree_worst <= kStateRegret,
                          name + ": no token from the first difference on far below the exact model's choice (worst "
                                 "regret " + std::to_string(tree_worst) + " nats)");
    }
    return failures;
}

// A sampled tree arm against a sampled chain arm (each seeded; their streams differ from the first draw on): both
// complete, the tree arm verifies trees and takes side branches, and both streams' mean regret under the reference is
// reported (a smoke check of the route; the acceptance's exactness is tests/ops/test_speculative_tree.cpp's).
int sampled(const char* label, const Reference& reference, const std::vector<Tokens>& prompts, const Arm& tree,
            const Arm& chain) {
    int failures = 0;
    std::printf("%s: tree arm %llu tree rounds, %llu took a side branch (%llu drafts)\n", label,
                static_cast<unsigned long long>(tree.tree_rounds), static_cast<unsigned long long>(tree.side_rounds),
                static_cast<unsigned long long>(tree.side_drafts));
    failures += check(tree.tree_rounds > 0, std::string(label) + ": the tree arm verified trees");
    failures += check(tree.side_rounds > 0, std::string(label) + ": some tree round accepted a side branch");
    for (std::size_t p = 0; p < prompts.size(); ++p) {
        const std::string name = std::string(label) + " prompt " + std::to_string(p);
        failures += check(tree.streams[p].size() == kOutputs && chain.streams[p].size() == kOutputs,
                          name + ": both streams complete");
        const auto mean = [](const std::vector<double>& r) {
            double sum = 0.0;
            for (const double x : r) { sum += x; }
            return r.empty() ? 0.0 : sum / static_cast<double>(r.size());
        };
        const std::vector<double> tree_regret  = regrets(reference(), prompts[p], tree.streams[p]);
        const std::vector<double> chain_regret = regrets(reference(), prompts[p], chain.streams[p]);
        std::printf("  %s: mean regret tree %.4f, chain %.4f; tokens above 1 nat tree %u, chain %u\n", name.c_str(),
                    mean(tree_regret), mean(chain_regret), misses(tree_regret), misses(chain_regret));
    }
    return failures;
}

// INFERNIX_QWEN4_TREE_CHECK: the path-row check alone (testing::set_path_row_check; resident experts) over an n-gram
// tree arm and, with DFlash2, a 7-draft tree arm at one lane and at four (the records hold more rows than a tree's
// paths) and a --draft-tokens auto tree arm (its cuts give the short and three-path shapes: 3 x 2 .. 3 x 5, 2 x 6 ..
// 2 x 8), each verifying every eligible tree, beside each one's chain arm; `auto_only` the auto arm alone. Each tree row's logits against its path's
// one-row verification (the call a chain round makes) and each side row's shared columns against row 0's: argmax
// flips fail, differing bits are reported (the calls' column counts differ; only tokens are known alike across
// widths). The promoted records against the accepted path's one-row call's (reported), and a greedy walk of each tree
// over its call's logits against the round's tokens (must agree). Each arm's first difference from its chain arm
// is printed with the tree rounds just before it.
int check_rows(const char* artifact, const char* ngram, const char* dflash2, bool auto_only) {
    namespace testing = infernix::models::qwen4::testing;
    int failures   = 0;
    const auto arm = [&](const std::string& name, const ArmOptions& options, const ArmOptions& chain_options) {
        testing::set_path_row_check(true);
        const Arm tree = run(artifact, ngram, options);
        const testing::PathRowCheck c               = testing::path_row_check();
        const std::vector<testing::PathRowRound> log = testing::path_row_rounds();
        testing::set_path_row_check(false);
        const Arm chain = run(artifact, ngram, chain_options);
        const auto u    = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
        std::printf("  %s: %llu tree rounds checked (%llu in the results; %llu shared decode rounds)\n", name.c_str(),
                    u(c.rounds), u(tree.tree_rounds), u(tree.shared_rounds));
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
        std::printf("    side rows' shared columns against row 0's: %llu of %llu differ in bits, %llu argmax flips, "
                    "largest difference %.6g\n",
                    u(c.shared_mismatches), u(c.shared_columns), u(c.shared_flips), c.shared_max_difference);
        std::printf("    promoted records against the accepted path's call's (rounds differing): GDN %llu, QSA %llu, "
                    "PLE %llu, drafter %llu; largest difference %.6g\n",
                    u(c.gdn_mismatches), u(c.qsa_mismatches), u(c.ple_mismatches), u(c.drafter_mismatches),
                    c.record_max_difference);
        std::printf("    greedy walks against the rounds' tokens: %llu of %llu rounds differ\n", u(c.greedy_mismatches),
                    u(c.greedy_rounds));
        // Each prompt's first difference from the chain arm, with the tree rounds of that request just before it
        // (the log holds the requests' rounds in order; a request starts where the position falls back).
        std::vector<std::vector<testing::PathRowRound>> requests(1);
        for (std::size_t k = 0; k < log.size(); ++k) {
            if (k > 0 && log[k].position < log[k - 1].position) { requests.emplace_back(); }
            requests.back().push_back(log[k]);
        }
        for (std::size_t p = 0; p < tree.streams.size() && p < chain.streams.size(); ++p) {
            const Tokens& a = tree.streams[p];
            const Tokens& b = chain.streams[p];
            std::size_t at  = 0;
            while (at < a.size() && at < b.size() && a[at] == b[at]) { ++at; }
            const auto position = static_cast<std::int32_t>(tree.prompts[p].size() + at);
            std::printf("    prompt %zu: first difference from the chain arm at %zu of %zu (position %d)%s\n", p, at,
                        a.size(), position, at == a.size() && a.size() == b.size() ? ": identical" : "");
            if (options.lanes == 1 && p < requests.size()) {
                for (const testing::PathRowRound& r : requests[p]) {
                    if (r.position + r.width < position - 24 || r.position > position + 1) { continue; }
                    std::printf("      tree round at %d: %d paths of %d, took row %d, %d drafts, branch %d\n", r.position,
                                r.paths, r.width, r.taken, r.accepted, r.branch);
                }
            }
        }
        failures += check(c.rounds > 0 && c.shared_columns > 0, name + ": tree rounds were checked");
        // The fast route's verification arithmetic depends on a call's column count (a W-column call and the tree's
        // R x W columns differ in bits and may flip near-ties: the reference counts above), so each row is held to
        // its path's one-row call at the tree's column count, bit for bit, and side rows to row 0's bits.
        failures += check(c.padded_columns == c.reference_columns && c.padded_tree_mismatches == 0,
                          name + ": each tree row is its path's one-row call at the tree's columns, bit for bit");
        failures += check(c.shared_mismatches == 0, name + ": side rows give row 0's bits at their shared columns");
        failures += check(c.greedy_mismatches == 0, name + ": each round emits the greedy walk of its tree");
    };
    if (auto_only && dflash2 == nullptr) {
        std::printf("skip: INFERNIX_QWEN4_TREE_CHECK=auto needs INFERNIX_QWEN4_DFLASH2\n");
        return 77;
    }
    if (!auto_only) { arm("n-gram trees", {.ngram_tree_nodes = 16}, {}); }
    if (dflash2 != nullptr) {
        const ArmOptions trees{.draft_model = dflash2, .copies = false, .draft_tree_nodes = 16,
                               .neural = NeuralTreePolicy::Always};
        const ArmOptions chains{.draft_model = dflash2, .copies = false};
        ArmOptions trees4 = trees, chains4 = chains, auto_trees = trees, auto_chains = chains;
        trees4.lanes            = 4;
        chains4.lanes           = 4;
        auto_trees.auto_length  = true;
        auto_chains.auto_length = true;
        if (!auto_only) {
            arm("DFlash2 7 trees", trees, chains);
            arm("DFlash2 7 trees, four lanes", trees4, chains4);
        }
        arm("DFlash2 auto trees", auto_trees, auto_chains);
    }
    std::printf(failures == 0 ? "ngram tree row check passed\n" : "ngram tree row check: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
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
                           .neural = NeuralTreePolicy::Always};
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
        const bool neural_only  = ::infernix::test::test_env("INFERNIX_QWEN4_TREE_NEURAL_ONLY") != nullptr;
        if (neural_only && !with_dflash2) {
            std::printf("skip: INFERNIX_QWEN4_TREE_NEURAL_ONLY needs INFERNIX_QWEN4_DFLASH2\n");
            return 77;
        }
        if (const char* check = ::infernix::test::test_env("INFERNIX_QWEN4_TREE_CHECK"); check != nullptr) {
            return check_rows(artifact, ngram, with_dflash2 ? dflash2 : nullptr, std::string(check) == "auto");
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
            pair_trees.lanes        = 2;
            pair_chains.lanes       = 2;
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
        std::optional<infernix::Engine> reference_engine;
        const Reference reference = [&]() -> infernix::Engine& {
            if (!reference_engine) { reference_engine.emplace(reference_options(artifact, ngram), infernix::test::engine_host()); }
            return *reference_engine;
        };
        if (!neural_only) { failures += compare("copies alone", reference, prompts, *copies_tree, *copies_chain, chains); }
        if (with_dflash2 && !neural_only) {
            failures += compare("DFlash2 7 + copies", reference, prompts, *dflash2_tree, *dflash2_chain, chains);
        }
        if (neural) {
            failures += compare(fixed.c_str(), reference, prompts, *neural_tree, *neural_chain, chains);
            failures += compare("DFlash2 auto trees", reference, prompts, *auto_tree, *auto_chain, chains);
            failures += compare((fixed + ", cost policy").c_str(), reference, prompts, *cost_tree, *neural_chain, chains,
                                Require::Trees);
            std::vector<const Arm*> pair_chains = chains;
            pair_chains.push_back(&*pair_chain);
            failures += compare((fixed + ", two requests at once").c_str(), reference, prompts, *pair_tree, *pair_chain,
                                pair_chains, Require::Nothing);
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
        std::printf(failures == 0 ? "ngram tree real test passed\n" : "ngram tree real test: %d failure(s)\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
