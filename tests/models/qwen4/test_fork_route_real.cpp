// The fork route of Qwen3.8-Flash-Next's decode and verification expert calls (ops::moe_experts: the misses staged and
// computed on a side stream beside the resident experts), through the public Engine on the real artifact.
// A call takes it only when every job fits the staging slots, so a Program whose staging rule misses a job (a shared
// expert bank's, MoeConfig::shared_bank) loses it at its widest width with the same outputs: NVIDIA NVFP4-QAD's
// eight-column verification calls did with top_k x max_width (80) slots, MTP decode 14-16 % slower (design §6.1.3).
// Per drafter (arguments mtp, dflash2; seven drafts, so calls of up to eight columns), an Engine on the default
// expert layout and route with two lanes captures its graph set at startup and runs a code prompt alone and two
// together: at every width every call offered the fork (ops::testing::moe_forked_calls / moe_lost_forks) must take
// it, and an eight-column call must have. INFERNIX_TMP_STAGING_SLOTS=80 on NVFP4-QAD makes it fail (the eight-column
// calls lose the fork). The rule holds where every routed expert is in RAM or VRAM (the exclusive layout's tier): a
// start short of RAM reads the rest from the artifact and keeps 64 slots by design, so a drafter whose start did is
// skipped, reported (on 2026-11-18 a start right after another process freed its RAM did, and failed at 7-8 columns).
// The rows case (Qwen4-35B-A3B's FP8 artifact and its bundled DFlash2 drafter, dflash2-rows by default) runs eight
// lanes and eight requests: its rounds verify up to eight rows in one call of up to 16 columns, which a block-FP8 bank
// takes on its narrow kernels (ops::moe_narrow_call_columns), so every call of 1-16 columns must keep the fork and a
// 16-column call (an eight-row round's) must have; a bank whose narrow calls stop at 8 columns is skipped, reported. It asks for the
// exclusive layout: with every expert in RAM such a bank's decode stages nothing (expert-fp8-decode). There its staged misses must land in
// the expert cache, which keeps frames free for them: of a lone request's misses 6.5 % did, and 1.8 % when the calls' link shares were taken
// away in every layout (its hits 74 and 62 %, 26 December 2026).
// Skips (77) without INFERNIX_QWEN4_ARTIFACT or when every case is skipped; dflash2 and rows skip without
// INFERNIX_QWEN4_DFLASH2.
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=out.ngram] [INFERNIX_QWEN4_DFLASH2=drafter.infernix]
//   infernix_qwen4_fork_route_real_test mtp dflash2
//   INFERNIX_QWEN4_ARTIFACT=qwen4-35b-fp8.infernix INFERNIX_QWEN4_DFLASH2=bundled infernix_qwen4_fork_route_real_test rows

#include "real_test_env.h"
#include "real_family.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "resident_experts.h"
#include "infernix/engine.h"
#include "infernix/ops/offloaded_sparse_moe.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Setup {
    const char* artifact = nullptr;
    const char* ngram    = nullptr;
    const char* drafter  = nullptr;
};

// A code prompt whose answer repeats its own structure (long accepted drafts) and a prose prompt.
const char* const kPrompts[] = {
    "Write a C++ function `int classify(int code)` that returns 1 for each of the codes 100, 101, 102, 103, 104, 105, "
    "106, 107, 108 and 109 and 0 otherwise, as a switch statement with one case line per code.",
    "In two short paragraphs, explain why lighthouses were built on headlands.",
};
constexpr std::uint32_t kLanes     = 2;
constexpr std::uint32_t kDrafts    = 7; // Flash-Next's most: calls of up to eight columns
constexpr std::int32_t kWidest     = 8; // the fork route's widest call (and kDrafts + 1)
constexpr std::uint32_t kRowsLanes = 8;  // the rows case: rounds of up to eight rows
constexpr std::int32_t kRowsWidest = 16; // an eight-row round's verify call, one draft a row
constexpr std::int32_t kCounted    = 16; // the fork counters' widest call (ops::testing::moe_forked_calls)
constexpr std::uint32_t kMaxTokens = 96;

infernix::EngineOptions engine_options(const Setup& setup, std::string_view drafter) {
    const bool rows = drafter == "rows";
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.ngram != nullptr) { options.ngram_volume_path = setup.ngram; }
    options.max_context           = 4096;
    options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(4096);
    options.kv_cache              = infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency       = rows ? kRowsLanes : kLanes;
    options.max_pending_requests  = rows ? kRowsLanes : kLanes;
    options.context_cache.enabled = false;
    if (rows) { options.expert_ram_layout = infernix::ExpertRamLayout::Exclusive; }
    // The rows case as the bench's `auto` runs it: the drafter's whole block, --draft-tokens auto.
    options.speculative.draft_tokens      = rows ? 0U : kDrafts;
    options.speculative.draft_tokens_auto = true;
    if (drafter == "mtp") {
        options.speculative.backend = infernix::SpeculativeBackend::Mtp;
    } else if (drafter == "dflash2" || rows) {
        options.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_model = infernix::test::dflash2_draft_model(setup.drafter);
    } else {
        throw std::invalid_argument("the case must be mtp, dflash2 or rows");
    }
    return options;
}

infernix::PromptInput prompt_input(const char* text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::RequestOptions request_options() {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = kMaxTokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    return request;
}

// A drafter's checks failed, or the case was skipped (its start did not hold every expert in RAM or VRAM).
struct Outcome {
    int failures = 0;
    bool skipped = false;
};

Outcome run(const Setup& setup, std::string_view drafter) {
    namespace testing      = infernix::ops::testing;
    namespace program_taps = infernix::models::qwen4::testing;
    const std::string name(drafter);
    int failures     = 0;
    const auto check = [&](bool condition, const std::string& what) {
        if (!condition) {
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), what.c_str());
            ++failures;
        }
    };
    const bool rows            = drafter == "rows";
    const std::int32_t widest  = rows ? kRowsWidest : kWidest;
    const std::uint32_t lanes  = rows ? kRowsLanes : kLanes;
    // Per column count 1..kCounted: calls that forked and that lost the fork, at startup (the graph set's capture) and
    // in all (the runs' eager calls and any graph captured at its first use).
    struct Counts {
        std::uint64_t forked[kCounted + 1] = {}, lost[kCounted + 1] = {};
    };
    const auto read = [] {
        Counts c;
        for (std::int32_t w = 1; w <= kCounted; ++w) {
            c.forked[w] = testing::moe_forked_calls(w);
            c.lost[w]   = testing::moe_lost_forks(w);
        }
        return c;
    };
    const Counts before = read();
    Counts startup;
    program_taps::note_staging(0, false); // cleared: the Engine's Program notes its own
    {
        infernix::Engine engine(engine_options(setup, drafter), infernix::test::engine_host());
        startup = read();
        if (!rows) {
            const std::uint32_t drafts = engine.options().speculative.draft_tokens;
            check(drafts == kDrafts, "the Engine drafts at most " + std::to_string(drafts) + " tokens, not " +
                                         std::to_string(kDrafts) + ": the widest calls are not checked");
        }
        // The rule's case: every routed expert in RAM or VRAM (the Program notes its slots and tier at its start).
        const std::int32_t slots = program_taps::staging_slots();
        if (slots == 0) {
            check(false, "the Program noted no staging slots");
            return {.failures = failures, .skipped = false};
        }
        if (!program_taps::staging_full_tier()) {
            std::printf("skip %s: the start reads part of the experts from the artifact (short of RAM), so it keeps %d "
                        "staging slots by design; the rule is not checked\n",
                        name.c_str(), slots);
            return {.failures = failures, .skipped = true};
        }
        std::printf("%s: %d staging slots, every routed expert in RAM or VRAM\n", name.c_str(), slots);
        engine.generate(engine.prepare(prompt_input(kPrompts[0])), request_options());
        if (rows) {
            const auto cache = engine.runtime_stats().expert_cache;
            check(cache.has_value(), "the Engine reports no expert cache");
            if (cache) {
                std::printf("rows: a lone request: %llu uses of experts, %llu hits, %llu landed, %llu served by the CPU\n",
                            static_cast<unsigned long long>(cache->routed), static_cast<unsigned long long>(cache->hits),
                            static_cast<unsigned long long>(cache->landed), static_cast<unsigned long long>(cache->cpu_served));
                const double misses = static_cast<double>(cache->landed + cache->cpu_served);
                check(static_cast<double>(cache->landed) > 0.035 * misses, "a lone request's decode landed too few of its misses in the expert cache");
            }
        }
        std::vector<infernix::GenerationHandle> handles;
        for (std::uint32_t i = 0; i < lanes; ++i) {
            handles.push_back(engine.submit(engine.prepare(prompt_input(kPrompts[i % 2])), request_options()));
        }
        for (auto& handle : handles) { handle.wait(); }
    }
    const Counts after = read();
    std::printf("%s: calls offered the fork route, forked / lost (startup capture; all):\n", name.c_str());
    std::uint64_t past_eight = 0; // calls of more than 8 columns offered the fork
    for (std::int32_t w = 1; w <= kCounted; ++w) {
        const std::uint64_t forked = after.forked[w] - before.forked[w], lost = after.lost[w] - before.lost[w];
        if (w > widest && forked + lost == 0) { continue; }
        std::printf("  %d columns: %llu / %llu; %llu / %llu\n", w,
                    static_cast<unsigned long long>(startup.forked[w] - before.forked[w]),
                    static_cast<unsigned long long>(startup.lost[w] - before.lost[w]),
                    static_cast<unsigned long long>(forked), static_cast<unsigned long long>(lost));
        check(lost == 0, std::to_string(lost) + " expert calls of " + std::to_string(w) +
                             " columns lost the fork route: their jobs exceeded the staging slots");
        if (w > kWidest) { past_eight += forked + lost; }
    }
    if (rows && past_eight == 0 && failures == 0) {
        std::printf("skip rows: no expert call of more than %d columns was offered the fork (the bank's narrow calls "
                    "stop there: not a block-FP8 bank on its exact route)\n",
                    kWidest);
        return {.failures = failures, .skipped = true};
    }
    check(after.forked[widest] > before.forked[widest],
          "no expert call of " + std::to_string(widest) + " columns took the fork route (the widest was not checked)");
    return {.failures = failures, .skipped = false};
}

} // namespace

INFERNIX_REAL_TEST(fork_route) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Setup setup;
    setup.artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    setup.ngram    = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    setup.drafter  = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (setup.artifact == nullptr || *setup.artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    if (argc < 2) {
        // No case named: report it instead of passing with nothing checked.
        std::fprintf(stderr, "FAIL: usage: infernix_qwen4_fork_route_real_test mtp|dflash2|rows...\n");
        return 2;
    }
    if (infernix::test::resident_experts(engine_options(setup, "mtp"))) {
        std::printf("SKIP: the routed experts are resident (no staging slots or forked expert calls)\n");
        return 77;
    }
    try {
        int failures = 0;
        int cases    = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view drafter = argv[i];
            if ((drafter == "dflash2" || drafter == "rows") && (setup.drafter == nullptr || *setup.drafter == '\0')) {
                std::printf("skip %s: INFERNIX_QWEN4_DFLASH2 is not set\n", std::string(drafter).c_str());
                continue;
            }
            const Outcome outcome = run(setup, drafter);
            failures += outcome.failures;
            cases += outcome.skipped ? 0 : 1;
        }
        if (cases == 0 && failures == 0) {
            std::printf("SKIP: every named case was skipped\n");
            return 77;
        }
        std::printf(failures == 0 ? "fork route passed (%d cases)\n" : "FAIL: %d checks failed\n",
                    failures == 0 ? cases : failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
