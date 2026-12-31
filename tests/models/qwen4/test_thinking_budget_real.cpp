// Qwen4 thinking budgets in drafted rounds (docs/qwen4-35b-a3b.md, "Reasoning and tools"; the budget enters a
// round through RoundBudget::generated_tokens_remaining). A chat turn that opens in thinking runs under budgets of
// 1 to 39 tokens, greedy, on one Engine per arm:
//
//   plain       no drafter, Qwen's early-close guidance (no --thinking-budget-message);
//   message     no drafter, a custom --thinking-budget-message (the reference of the arms below);
//   mtp         MTP, --draft-tokens auto;           mtp-pairs   the same at two lanes (seven requests at once);
//   dflash2     DFlash2, --draft-tokens auto;       dflash2-rows the same at four lanes (rows rounds);
//   trees       DFlash2, 7 drafts, --draft-tree-nodes 16 (offloaded experts: 3 drafts, 8 nodes, the widest
//               tree the Engine accepts beside them), every eligible round a tree (testing::
//               set_neural_tree_policy(Always)), so the budget cuts tree rounds' depth and closes after them; its
//               thinking-only requests (budgets of 15 to 39, output capped at the budget, the control and the one
//               model token a budgeted request must leave room for) must verify trees inside the thinking itself.
//
// Every request: the budget is applied after exactly `budget` model tokens of thinking; the next tokens are the
// control, the message (or the guidance) closed by the template's own close (Qwen4-35B-A3B's tight `</think>`,
// Qwen3.8-Flash-Next's "\n</think>\n\n"; the spelling whose tokens match the Engine's close count), token for
// token; no </think> follows in the answer. One-request chain arms (mtp, dflash2) give the message arm's tokens
// (every decode and verification width computes a column alike on this model); the tree arm and the arms of several
// requests report their first difference from it. Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact;
// INFERNIX_QWEN4_NGRAM names its n-gram volume (default <artifact>.ngram), INFERNIX_QWEN4_KV the KV storage (default
// int8), INFERNIX_QWEN4_DFLASH2 the DFlash2 drafter ("bundled": the artifact's own; its arms skip without it).

#include "real_test_env.h"
#include "real_family.h"
#include "resident_experts.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/ngram_tree_testing.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <functional>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;
using infernix::models::qwen4::testing::NeuralTreePolicy;

constexpr std::array<std::uint32_t, 7> kBudgets{1, 4, 9, 15, 22, 30, 39};
constexpr std::uint32_t kAnswer = 96; // output tokens past the budget and the control

// Qwen's early-close guidance (docs/qwen4-35b-a3b.md: committed when no message is given), and the message arms' own.
constexpr const char* kGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the thinking directly now.";
constexpr const char* kMessage = " Time is up, so I will answer now with what I have.";

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

std::size_t common_prefix(const Tokens& a, const Tokens& b) {
    std::size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) { ++n; }
    return n;
}

infernix::PreparedPrompt turn(const infernix::Engine& engine) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back(infernix::MessagePart{
        .kind  = infernix::MessagePartKind::Text,
        .text  = "A train leaves Leeds at 3:15 pm and travels 210 km at 84 km/h. A second train leaves the same station "
                 "40 minutes later on the same line at 105 km/h. Where and when does the second train catch the first, "
                 "and which arrives first if the line is 210 km long?",
        .media = {}});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = true;
    return engine.prepare(std::move(input));
}

enum class Drafter { None, Mtp, DFlash2 };

struct ArmOptions {
    const char* name;
    Drafter drafter         = Drafter::None;
    const char* draft_model = nullptr;
    const char* message     = kMessage; // null: default guidance, empty: bare marker
    bool reproducible       = false;
    std::uint32_t lanes     = 1;
    bool trees              = false;
    bool short_prompts      = false;
};

constexpr std::array<std::uint32_t, 4> kThinkingOnly{15, 22, 30, 39};

struct Arm {
    std::vector<Tokens> replies;
    std::vector<infernix::GenerationResult> results;       // by kBudgets entry
    std::vector<infernix::GenerationResult> thinking_only; // trees arm: by kThinkingOnly entry
    std::uint32_t reused = 0;
    Tokens control;                                        // the control's tokens as this Engine encodes them
    infernix::TokenId close = 0;                           // the </think> token
};

Arm run(const char* artifact, const char* ngram, const ArmOptions& arm_options) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    const char* kv          = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache        = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_context     = 4096;
    options.max_concurrency = arm_options.lanes;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(arm_options.lanes * 4096U); // each lane's context
    if (arm_options.short_prompts) { options.prefill_chunk = 2048; }
    if (arm_options.reproducible) { options.fast_paths = false; }
    if (arm_options.message) { options.thinking_budget_message = *arm_options.message ? arm_options.message : "</think>"; }
    if (arm_options.drafter == Drafter::Mtp) {
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens      = 0; // --draft-tokens auto: the Engine's block of 7
        options.speculative.draft_tokens_auto = true;
    } else if (arm_options.drafter == Drafter::DFlash2) {
        options.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_model       = infernix::test::dflash2_draft_model(arm_options.draft_model);
        options.speculative.draft_tokens      = 7;
        options.speculative.draft_tokens_auto = !arm_options.trees;
        if (arm_options.trees) {
            // Offloaded experts verify a tree round in at most 8 columns: a second path fits beside 3 drafts.
            const bool resident = infernix::test::resident_experts(options);
            options.speculative.draft_tokens = resident ? 7U : 3U;
            options.speculative.draft_tree_nodes.fill(resident ? 16U : 8U);
        }
    }
    struct PolicyOverride {
        explicit PolicyOverride(bool trees) {
            infernix::models::qwen4::testing::set_neural_tree_policy(trees ? NeuralTreePolicy::Always
                                                                                : NeuralTreePolicy::Cost);
        }
        ~PolicyOverride() { infernix::models::qwen4::testing::set_neural_tree_policy(NeuralTreePolicy::Cost); }
        PolicyOverride(const PolicyOverride&)            = delete;
        PolicyOverride& operator=(const PolicyOverride&) = delete;
    } override_policy(arm_options.trees);
    infernix::Engine engine(options, infernix::test::engine_host());
    Arm arm;
    // The template's close: the spelling whose control, with the one model token after it, is the Engine's
    // thinking_close_tokens (Qwen4-35B-A3B closes tight, the Qwen3.5 template with newlines around it).
    const infernix::PreparedPrompt probe = turn(engine);
    for (const char* spelling : {"</think>", "\n</think>\n\n"}) {
        Tokens tokens = engine.tokenize_text(std::string(arm_options.message ? arm_options.message : kGuidance) + spelling);
        if (tokens.size() + 1U == probe.summary().thinking_close_tokens) {
            arm.control = std::move(tokens);
            break;
        }
    }
    const Tokens close = engine.tokenize_text("</think>");
    if (close.size() == 1U) { arm.close = close.front(); }
    std::vector<infernix::GenerationHandle> handles;
    for (const std::uint32_t budget : kBudgets) {
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = budget + static_cast<std::uint32_t>(arm.control.size()) + kAnswer;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        request.execution.thinking.budget         = budget;
        handles.push_back(engine.submit(turn(engine), request));
        // One-lane arms decode one request at a time, so each request's rounds are its own.
        if (arm_options.lanes == 1) { arm.results.push_back(handles.back().wait()); }
    }
    if (arm_options.lanes > 1) {
        for (infernix::GenerationHandle& handle : handles) { arm.results.push_back(handle.wait()); }
    }
    for (const std::uint32_t budget : arm_options.trees ? std::span<const std::uint32_t>(kThinkingOnly)
                                                        : std::span<const std::uint32_t>()) {
        infernix::RequestOptions request;
        // The least a budgeted request may ask for: the budget, the control and one model token after the close
        // (thinking_close_tokens; validate_generation_capacity refuses less).
        request.execution.requested_output_tokens = budget + static_cast<std::uint32_t>(arm.control.size()) + 1U;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        request.execution.thinking.budget         = budget;
        arm.thinking_only.push_back(engine.submit(turn(engine), request).wait());
    }
    if (arm_options.short_prompts) {
        for (const int width : {15, 16, 32, 48, 49, 56, 57, 1018, 1024, 2049, 2080}) {
            infernix::RequestOptions request;
            // Reproducible generation resumes at chunk taps, not endpoints.
            // Prime the drafted arm with a tap inside the 2049-token input.
            // The next call has 32 new tokens. Keep the plain reference cold.
            request.execution.allow_prefix_reuse = width >= 2049 && arm_options.drafter == Drafter::DFlash2;
            struct Tap {
                explicit Tap(bool active) {
                    if (active) { infernix::models::qwen4::testing::set_forced_tap(2048); }
                }
                ~Tap() { infernix::models::qwen4::testing::set_forced_tap(std::nullopt); }
            } tap(width == 2049 && request.execution.allow_prefix_reuse);
            request.execution.sampling.temperature = 0.0F;
            request.execution.requested_output_tokens = 16;
            const auto ids = probe.token_ids();
            if (ids.size() < 57) { break; }
            // The 1018 and 1024 token inputs also exercise verification across
            // the transition from bounded to full-context attention.
            Tokens input;
            while (input.size() < static_cast<std::size_t>(width)) {
                const auto take = std::min<std::size_t>(ids.size(), width - input.size());
                input.insert(input.end(), ids.begin(), ids.begin() + take);
            }
            auto prompt = engine.prepare_tokens(std::move(input));
            auto result = engine.generate(std::move(prompt), request);
            if (width == 2080) { arm.reused = result.reused_prompt_tokens; }
            arm.replies.push_back(std::move(result.generated_token_ids));
        }
        if (arm_options.lanes > 1) {
            // Occupy the first slot with a distinct, longer prompt. The
            // short prompt must use its own convolution and GDN state.
            infernix::RequestOptions lead;
            lead.execution.requested_output_tokens = kBudgets.front() + static_cast<std::uint32_t>(arm.control.size()) + kAnswer;
            lead.execution.sampling.temperature = 0.0F;
            lead.execution.allow_prefix_reuse = false;
            lead.execution.thinking.budget = kBudgets.front();
            auto short_request = lead;
            short_request.execution.thinking.budget.reset();
            short_request.execution.requested_output_tokens = 16;
            const auto ids = probe.token_ids();
            if (ids.size() < 48) { throw std::runtime_error("short Qwen prompt fixture"); }
            const auto prepare = [&] { return engine.prepare_tokens(Tokens(ids.end() - 48, ids.end())); };
            const auto expected = engine.generate(prepare(), short_request);
            auto follower = prepare();
            // Submit after the first draw so both inputs cannot be
            // combined in a grouped prefill.
            struct AfterDraw final : infernix::OutputSink {
                std::function<void()> submit;
                void start(infernix::GenerationStart) override {}
                void progress(infernix::PromptProgress) override {}
                void timing(infernix::GenerationTimingObservation) override {}
                void tool_call(infernix::ToolCallDelta) override {}
                void publish(infernix::OutputDelta) override {
                    if (submit) { submit(); submit = {}; }
                }
            } sink;
            infernix::GenerationHandle second;
            sink.submit = [&] { second = engine.submit(std::move(follower), short_request); };
            auto first = engine.submit(turn(engine), lead, infernix::OutputConsumerMode::Streaming);
            const auto a = first.wait(&sink);
            if (!second) { throw std::runtime_error("no first draw for overlapping prompts"); }
            const auto b = second.wait();
            if (a.generated_token_ids != arm.results.front().generated_token_ids || b.generated_token_ids != expected.generated_token_ids) {
                throw std::runtime_error("overlapping Qwen prompt replies differ from the individual replies");
            }
        }
    }
    return arm;
}

// The budget's semantics on every request of an arm.
int check_arm(const ArmOptions& options, const Arm& arm) {
    int failures = 0;
    failures += check(!arm.control.empty() && arm.close != 0,
                      std::string(options.name) + ": the control matches a template close spelling, </think> one token");
    std::uint64_t trees = 0, sides = 0, rounds = 0;
    for (std::size_t i = 0; i < kBudgets.size(); ++i) {
        const std::uint32_t budget             = kBudgets[i];
        const infernix::GenerationResult& r    = arm.results[i];
        const Tokens& out                      = r.generated_token_ids;
        const std::string name                 = std::string(options.name) + " budget " + std::to_string(budget);
        trees += r.speculative.tree_rounds;
        sides += r.speculative.tree_side_rounds;
        rounds += r.speculative.rounds;
        const bool at = out.size() >= budget + arm.control.size() &&
                        std::equal(arm.control.begin(), arm.control.end(), out.begin() + budget);
        failures += check(r.thinking.applied && r.thinking.model_thinking_tokens == budget &&
                              r.thinking.injected_tokens == arm.control.size() && at,
                          name + ": closed after exactly the budget's tokens by the control (model tokens " +
                              std::to_string(r.thinking.model_thinking_tokens) + ", injected " +
                              std::to_string(r.thinking.injected_tokens) + " of " + std::to_string(arm.control.size()) +
                              ", control at the budget: " + (at ? "yes" : "no") + ")");
        if (at) {
            const auto answer = out.begin() + static_cast<std::ptrdiff_t>(budget + arm.control.size());
            failures += check(std::find(answer, out.end(), arm.close) == out.end(),
                              name + ": no close in the answer (" + std::to_string(out.end() - answer) + " tokens)");
        }
    }
    std::printf("  %s: %llu rounds, %llu tree rounds, %llu took a side branch\n", options.name,
                static_cast<unsigned long long>(rounds), static_cast<unsigned long long>(trees),
                static_cast<unsigned long long>(sides));
    if (options.trees) { failures += check(trees > 0, std::string(options.name) + ": tree rounds ran"); }
    std::uint64_t thinking_trees = 0, thinking_sides = 0;
    for (std::size_t i = 0; i < arm.thinking_only.size(); ++i) {
        const std::uint32_t budget          = kThinkingOnly[i];
        const infernix::GenerationResult& r = arm.thinking_only[i];
        const Tokens& out                   = r.generated_token_ids;
        thinking_trees += r.speculative.tree_rounds;
        thinking_sides += r.speculative.tree_side_rounds;
        // At most one model token follows the close (the request's capacity; an end of turn may stop it sooner).
        const std::size_t closed = budget + arm.control.size();
        const bool at = out.size() >= closed && out.size() <= closed + 1U &&
                        std::equal(arm.control.begin(), arm.control.end(), out.begin() + budget) &&
                        (out.size() == closed || out.back() != arm.close);
        failures += check(r.thinking.applied && r.thinking.model_thinking_tokens == budget && at,
                          std::string(options.name) + " thinking only, budget " + std::to_string(budget) +
                              ": the budget's tokens, then the control, and at most one token after it (" +
                              std::to_string(out.size()) + " tokens)");
    }
    if (!arm.thinking_only.empty()) {
        std::printf("  %s thinking only: %llu tree rounds, %llu took a side branch\n", options.name,
                    static_cast<unsigned long long>(thinking_trees), static_cast<unsigned long long>(thinking_sides));
        failures += check(thinking_trees > 0, std::string(options.name) + ": tree rounds ran inside the thinking");
    }
    return failures;
}

// Against the reference arm: `require` holds the arm to its tokens, otherwise the first difference is reported.
int compare(const ArmOptions& options, const Arm& arm, const Arm& reference, bool require) {
    int failures = 0;
    for (std::size_t i = 0; i < kBudgets.size(); ++i) {
        const Tokens& a      = arm.results[i].generated_token_ids;
        const Tokens& b      = reference.results[i].generated_token_ids;
        const std::string what = std::string(options.name) + " budget " + std::to_string(kBudgets[i]) +
                                 ": the reference arm's tokens (first difference at " +
                                 std::to_string(common_prefix(a, b)) + " of " + std::to_string(a.size()) + "/" +
                                 std::to_string(b.size()) + ")";
        if (require) {
            failures += check(a == b, what);
        } else {
            std::printf("  info %s%s\n", what.c_str(), a == b ? ": identical" : "");
        }
    }
    return failures;
}

} // namespace

INFERNIX_REAL_TEST(thinking_budget) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("skip: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram   = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const char* dflash2 = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (dflash2 != nullptr && *dflash2 == '\0') { dflash2 = nullptr; }
    try {
        int failures = 0;
        const ArmOptions plain{.name = "plain", .message = nullptr};
        const ArmOptions message{.name = "message"};
        const Arm guidance  = run(artifact, ngram, plain);
        failures += check_arm(plain, guidance);
        const Arm reference = run(artifact, ngram, message);
        failures += check_arm(message, reference);
        std::vector<std::pair<ArmOptions, bool>> arms{
            {ArmOptions{.name = "mtp", .drafter = Drafter::Mtp}, true},
            {ArmOptions{.name = "mtp-pairs", .drafter = Drafter::Mtp, .lanes = 2}, false},
        };
        if (dflash2 != nullptr) {
            arms.push_back({ArmOptions{.name = "dflash2", .drafter = Drafter::DFlash2, .draft_model = dflash2}, true});
            arms.push_back(
                {ArmOptions{.name = "dflash2-rows", .drafter = Drafter::DFlash2, .draft_model = dflash2, .lanes = 4}, false});
            arms.push_back(
                {ArmOptions{.name = "trees", .drafter = Drafter::DFlash2, .draft_model = dflash2, .trees = true}, false});
        } else {
            std::printf("skip: the DFlash2 arms (INFERNIX_QWEN4_DFLASH2 is not set)\n");
        }
        for (const auto& [options, require] : arms) {
            const Arm arm = run(artifact, ngram, options);
            failures += check_arm(options, arm);
            failures += compare(options, arm, reference, require);
        }
        std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}

// Both control lengths must advance the target and drafter to the same
// answer as plain generation, even when the budget cuts a drafted round.
INFERNIX_REAL_TEST(thinking_close) {
    const char* artifact = infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    const char* draft = infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (!artifact || !*artifact || !draft || !*draft) { return 77; }
    const char* ngram = infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    int failures = 0;
    for (const char* message : std::array<const char*, 2>{nullptr, ""}) {
        const ArmOptions plain{.name = "plain", .message = message, .reproducible = true, .short_prompts = !message};
        const ArmOptions drafted{.name = message ? "bare" : "guidance", .drafter = Drafter::DFlash2,
                                 .draft_model = draft, .message = message, .reproducible = true, .short_prompts = !message};
        const Arm reference = run(artifact, ngram, plain);
        const Arm actual = run(artifact, ngram, drafted);
        if (!message) {
            failures += check(actual.reused == 2048 && reference.reused == 0, "long prefix with short suffix, reused " + std::to_string(actual.reused));
            failures += check(actual.replies.size() == 11 && actual.replies == reference.replies, "short prompt boundaries");
            auto paired = drafted;
            paired.lanes = 2;
            paired.name = "two lanes";
            const auto multi = run(artifact, ngram, paired);
            failures += check(multi.reused == 2048 && multi.replies == reference.replies, "two-lane prompt replay");
            failures += check_arm(paired, multi);
            failures += compare(paired, multi, reference, true);
        }
        failures += check_arm(plain, reference);
        failures += check_arm(drafted, actual);
        failures += compare(drafted, actual, reference, true);
    }
    return failures != 0;
}
