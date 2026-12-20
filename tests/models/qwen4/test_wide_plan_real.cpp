// The wide prefill workspace against its plan on the real artifact (design §19.3.7, "the wide workspace"; candidates
// QG-01). A prefill call wider than the static arena runs in an arena lent from the expert frames, sized by the
// forward's own allocation plan of the scope (Forward::plan_run and its siblings). Each scenario runs prompts whose
// calls are that wide and records every wide scope (testing::record_wide_scopes): where it was entered, the columns
// it was entered with, the widest call it ran (a layer walk's MoE runs over a group of chunks), the bytes its arena
// was given, the plan and the arena's peak. Every scope is given at least its plan, and peaks within it (the arena
// throws past what it was given). One line is printed per scope, with the plan's headroom over the peak.
//
//   infernix_qwen4_wide_plan_real_test SCENARIO...
//   SCENARIO: banks (the experts in RAM as banks), tier (the SSD tier: INFERNIX_EXPERT_RAM_MIB, default 30000),
//             mtp, dflash2 (INFERNIX_QWEN4_DFLASH2 names the drafter companion), dspine2 (INFERNIX_QWEN4_DSPINE2 names
//             Qwen4-35B-A3B's DSpine2 drafter; its FP8 artifact), two-lanes (two prompts at once),
//             scoring (CausalScoring), a8 (--a8-activations), bf16p (the packed BF16 KV cache), chat (a chat prompt of
//             530-565 tokens with prefix reuse: its opener tap makes the last call a wide pair call, which must run),
//             reproducible (--reproducible: no fast path), kv-<bf16|fp8|nvfp4|k8v4|vq2|k4v2> (that KV storage),
//             a4 (--expert-a4-activations), a4-residual / a4-residual-3 (the expert-a4-residual candidates),
//             long (48,000 tokens at max context 65,536: a 32,768-column MoE group, then a second group, which must run),
//             cut (a system block and a user message of about 10K tokens each with prefix reuse: a walk whose chunks
//             the structural tap cuts below the prefill chunk, grouped past the widest, which must run)
// Every scope must carry the forward's plan (none on the lossless route, which keeps its formula).
// Several SCENARIOs run one after another in one process, each Engine on the process's EngineHost (engine_host.h), so
// every start after the first skips the SSD tier's page-locking and record reads; each prints its own verdict and a
// failed one does not stop the rest. The exit is 1 when any scenario failed, 77 when every one skipped, 0 otherwise.
// A scenario skips without INFERNIX_QWEN4_ARTIFACT (INFERNIX_QWEN4_NGRAM: its n-gram volume, default
// <artifact>.ngram), dflash2 without INFERNIX_QWEN4_DFLASH2, dspine2 without INFERNIX_QWEN4_DSPINE2, a4* on an artifact whose experts do not offer 4-bit
// activations as an option (every one but FP4-Local and Qwen4-35B-A3B), and every scenario whose start keeps the
// routed experts resident (no expert frames to lend a wide arena from).

#include "real_test_env.h"
#include "real_family.h"
#include "scope_exit.h"
#include "resident_experts.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "infernix/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace q4t = infernix::models::qwen4::testing;

std::vector<infernix::TokenId> synthetic_tokens(std::size_t count, std::uint32_t seed) {
    std::vector<infernix::TokenId> tokens;
    tokens.reserve(count);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        tokens.push_back(static_cast<infernix::TokenId>(1000U + (state >> 8U) % 30000U));
    }
    return tokens;
}

infernix::RequestOptions one_token(bool reuse = false) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = 1;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse; // without it every call is computed, none resumed
    options.stop.include_model_defaults       = false;
    return options;
}

// A chat prompt of one user message whose rendered tokens number from `low` to `high`: its generation opener
// tap cuts the last call into the pair call's head and tail (a wide one past the static arena's 512 columns,
// below the 576 a call streams from on FP4-Local and IQ3_S).
infernix::PromptInput chat_prompt(infernix::Engine& engine, std::size_t low, std::size_t high) {
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    std::string text;
    for (int i = 0; i < 400; ++i) {
        text += "Box " + std::to_string(i) + " goes to shelf " + std::to_string((i * 7) % 13) + ". ";
        input.messages.clear();
        infernix::ChatMessage user;
        user.role = infernix::ChatRole::User;
        user.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = text});
        input.messages.push_back(user);
        infernix::PromptInput probe = input;
        const std::size_t tokens    = engine.prepare(std::move(probe)).token_ids().size();
        if (tokens >= low && tokens <= high) { return input; }
        if (tokens > high) { break; }
    }
    throw std::runtime_error("no chat prompt rendered to " + std::to_string(low) + ".." + std::to_string(high) + " tokens");
}

const char* site_name(q4t::WideSite site) {
    switch (site) {
        case q4t::WideSite::Call: return "call";
        case q4t::WideSite::WalkSpan: return "walk-span";
        case q4t::WideSite::WalkStep: return "walk-step";
        case q4t::WideSite::PairCall: return "pair";
    }
    return "?";
}

// Prints every recorded scope and checks it; returns the failures.
int check_scopes(const std::string& scenario) {
    const std::vector<q4t::WideScope> scopes = q4t::wide_scopes();
    int failures = 0;
    if (scopes.empty()) {
        std::printf("FAIL %s: no wide scope was recorded (no call ran wider than the static arena)\n", scenario.c_str());
        return 1;
    }
    std::uint64_t widest_peak = 0, widest_given = 0, widest_planned = 0;
    double min_ratio = 1e30, max_ratio = 0.0;
    std::uint64_t min_margin = ~std::uint64_t{0};
    for (const q4t::WideScope& s : scopes) {
        const auto mib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / (1 << 20); };
        std::printf("  %-9s %6d columns (widest call %6d): given %8.1f MiB, planned %8.1f MiB, peak %8.1f MiB", site_name(s.site),
                    s.columns, s.inner, mib(s.given), mib(s.planned), mib(s.peak));
        if (s.peak > 0) {
            std::printf(", given/peak %.2f", static_cast<double>(s.given) / static_cast<double>(s.peak));
            if (s.planned > 0) { std::printf(", planned/peak %.2f", static_cast<double>(s.planned) / static_cast<double>(s.peak)); }
        }
        std::printf("\n");
        if (s.peak > s.given) {
            std::printf("FAIL %s: a %d-column scope's peak exceeds its arena\n", scenario.c_str(), s.columns);
            ++failures;
        }
        if (s.planned == 0) {
            std::printf("FAIL %s: a %d-column scope carries no plan\n", scenario.c_str(), s.columns);
            ++failures;
        } else if (s.given < s.planned) {
            std::printf("FAIL %s: a %d-column scope was given less than its plan\n", scenario.c_str(), s.columns);
            ++failures;
        } else if (s.peak > s.planned) {
            std::printf("FAIL %s: a %d-column scope's peak exceeds the forward's plan\n", scenario.c_str(), s.columns);
            ++failures;
        }
        if (s.peak > widest_peak) {
            widest_peak    = s.peak;
            widest_given   = s.given;
            widest_planned = s.planned;
        }
        // The plan's slack over the heavier scopes (a narrow chunk's scope inside a wide span peaks far below it).
        if (s.planned > 0 && s.peak * 2 >= s.planned) {
            const double ratio = static_cast<double>(s.planned) / static_cast<double>(s.peak);
            min_ratio          = std::min(min_ratio, ratio);
            max_ratio          = std::max(max_ratio, ratio);
        }
        if (s.planned >= s.peak) { min_margin = std::min(min_margin, s.planned - s.peak); }
    }
    if (max_ratio > 0.0) {
        std::printf("%s: planned/peak over the scopes peaking at half their plan or more: %.3f to %.3f; the smallest "
                    "margin %llu bytes\n",
                    scenario.c_str(), min_ratio, max_ratio, static_cast<unsigned long long>(min_margin));
    }
    std::printf("%s: %zu wide scopes; the heaviest peaked at %.1f MiB of %.1f MiB given (%.2fx)", scenario.c_str(), scopes.size(),
                static_cast<double>(widest_peak) / (1 << 20), static_cast<double>(widest_given) / (1 << 20),
                widest_peak > 0 ? static_cast<double>(widest_given) / static_cast<double>(widest_peak) : 0.0);
    if (widest_planned > 0) {
        std::printf(", planned %.1f MiB (%.2fx)", static_cast<double>(widest_planned) / (1 << 20),
                    static_cast<double>(widest_planned) / static_cast<double>(widest_peak));
    }
    std::printf("\n");
    return failures;
}

// Whether the artifact's routed experts offer 4-bit activations as an option (FP4-Local, Qwen4-35B-A3B), which the a4 scenarios need:
// a plan with --expert-a4-activations starts on such an artifact and is refused on any other (its config check). Any
// other refusal is not this one and fails the scenario.
bool offers_optional_a4(infernix::EngineOptions options) {
    options.expert_a4_activations = true;
    options.fast_path_candidates.clear();
    try {
        (void)infernix::Engine::plan(std::move(options));
        return true;
    } catch (const std::runtime_error& error) { // the config check's ArtifactError
        if (std::string_view(error.what()).find("--expert-a4-activations needs") == std::string_view::npos) { throw; }
        return false;
    }
}

constexpr std::string_view kScenarios[] = {"banks",   "tier",    "mtp",     "dflash2", "two-lanes",
                                           "scoring", "a8",      "bf16p",   "chat",    "reproducible",
                                           "kv-bf16", "kv-fp8",  "kv-nvfp4", "kv-k8v4", "kv-vq2",
                                           "kv-k4v2", "a4",      "a4-residual", "a4-residual-3", "long",
                                           "cut",     "dspine2"};

// One scenario on `artifact`: 0 when its checks pass, 1 when one fails, 77 when it skips.
int run_scenario(const std::string& scenario, const char* artifact) {
    const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (scenario == "dflash2" && (drafter == nullptr || *drafter == '\0')) {
        std::printf("skip dflash2: INFERNIX_QWEN4_DFLASH2 is not set\n");
        return 77;
    }
    const char* dspine2 = ::infernix::test::test_env("INFERNIX_QWEN4_DSPINE2");
    if (scenario == "dspine2" && (dspine2 == nullptr || *dspine2 == '\0')) {
        std::printf("skip dspine2: INFERNIX_QWEN4_DSPINE2 is not set\n");
        return 77;
    }
    try {
        // Prompt lengths: one call just past the static arena's 512 columns (its last layer trimmed: on Qwen4-35B-A3B's
        // FP8 experts its untrimmed plan was 1.1 MiB short, GitHub #115), one call under the chunk, one near it, one past
        // it (a full chunk, then the rest).
        const std::vector<std::size_t> lengths = {550, 3000, 9000, 20000};
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }
        options.max_context      = 32768;
        options.prefill_chunk    = 16384;
        options.kv_capacity      = infernix::KvCapacityPolicy::automatic();
        options.kv_cache         = infernix::KvCacheStorage::Int8Group64;
        options.max_concurrency  = scenario == "two-lanes" ? 2U : 1U;
        options.max_pending_requests = 4;
        if (scenario == "tier") {
            const char* mib         = ::infernix::test::test_env("INFERNIX_EXPERT_RAM_MIB");
            options.expert_ram_bytes = (mib != nullptr ? std::stoull(mib) : 30000ULL) << 20;
        }
        if (scenario == "mtp") {
            options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = 3;
        }
        if (scenario == "dflash2") {
            options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
            options.speculative.draft_tokens = 3;
            options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
        }
        if (scenario == "dspine2") {
            options.speculative.backend      = infernix::SpeculativeBackend::DSpine;
            options.speculative.draft_tokens = 3;
            options.speculative.draft_model  = dspine2;
        }
        if (scenario == "a8") { options.a8_activations = true; }
        if (scenario == "bf16p") { options.kv_cache = infernix::KvCacheStorage::Bf16Packed; }
        if (scenario == "reproducible") { options.fast_paths = false; }
        if (scenario.starts_with("kv-")) { options.kv_cache = infernix::test::parse_kv_cache_storage(scenario.substr(3)); }
        if (scenario == "a4") { options.expert_a4_activations = true; }
        if (scenario == "a4-residual") { options.fast_path_candidates = {infernix::FastPath::ExpertA4Residual}; }
        if (scenario == "a4-residual-3") { options.fast_path_candidates = {infernix::FastPath::ExpertA4Residual3}; }
        if (scenario == "scoring") {
            options.purpose       = infernix::EnginePurpose::CausalScoring;
            options.max_context   = 9000;
            options.prefill_chunk = 9000;
        }
        if (scenario == "long") { options.max_context = 65536; }
        if (scenario.starts_with("a4") && !offers_optional_a4(options)) {
            std::printf("skip: %s needs an artifact whose routed experts offer 4-bit activations as an option "
                        "(FP4-Local, Qwen4-35B-A3B); this one refuses --expert-a4-activations\n", scenario.c_str());
            return 77;
        }
        // Decided from the plan, before an Engine starts (a start pins the automatic Host tier).
        if (infernix::test::resident_experts(options)) {
            std::printf("skip: %s keeps the routed experts resident on this artifact and card, so no wide arena is "
                        "lent from expert frames\n", scenario.c_str());
            return 77;
        }
        infernix::Engine engine(options, infernix::test::engine_host());
        q4t::record_wide_scopes(true);
        if (scenario == "scoring") {
            (void)engine.score_tokens(synthetic_tokens(9000, 5), 1, infernix::ScoreOptions{});
        } else if (scenario == "chat") {
            q4t::record_wide_scopes(false);
            infernix::PromptInput prompt = chat_prompt(engine, 530, 565);
            q4t::record_wide_scopes(true);
            (void)engine.generate(engine.prepare(std::move(prompt)), one_token(true));
        } else if (scenario == "long") {
            // 48,000 tokens: one walk span of two full chunks (a 32,768-column MoE group) and the rest (a second group).
            (void)engine.generate(engine.prepare_tokens(synthetic_tokens(48000, 7)), one_token());
        } else if (scenario == "cut") {
            // A system block and a user message of about 10K tokens each, with prefix reuse: the system block's
            // structural tap cuts the walk's calls below the chunk, and its MoE groups them past the widest one.
            infernix::PromptInput input;
            input.options.enable_thinking = false;
            for (const auto role : {infernix::ChatRole::System, infernix::ChatRole::User}) {
                std::string text;
                for (int i = 0; i < 1100; ++i) {
                    text += "Box " + std::to_string(i) + " goes to shelf " + std::to_string((i * 7 + (role == infernix::ChatRole::User ? 3 : 0)) % 13) + ". ";
                }
                infernix::ChatMessage m;
                m.role = role;
                m.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = text});
                input.messages.push_back(m);
            }
            (void)engine.generate(engine.prepare(std::move(input)), one_token(true));
        } else if (scenario == "two-lanes") {
            auto a = engine.submit(engine.prepare_tokens(synthetic_tokens(9000, 1)), one_token());
            auto b = engine.submit(engine.prepare_tokens(synthetic_tokens(9000, 2)), one_token());
            (void)a.wait();
            (void)b.wait();
        } else {
            std::uint32_t seed = 10;
            for (const std::size_t length : lengths) {
                (void)engine.generate(engine.prepare_tokens(synthetic_tokens(length, seed++)), one_token());
            }
        }
        q4t::record_wide_scopes(false);
        std::printf("== %s\n", scenario.c_str());
        int failures = check_scopes(scenario);
        const std::vector<q4t::WideScope> scopes = q4t::wide_scopes();
        const auto any = [&](auto&& predicate) { return std::any_of(scopes.begin(), scopes.end(), predicate); };
        const auto walks = [](const q4t::WideScope& s) {
            return s.site == q4t::WideSite::WalkSpan || s.site == q4t::WideSite::WalkStep;
        };
        if (scenario == "chat" && !any([](const q4t::WideScope& s) { return s.site == q4t::WideSite::PairCall; })) {
            std::printf("FAIL chat: the prompt ran no wide pair call\n");
            ++failures;
        }
        if (scenario == "long" && !any([&](const q4t::WideScope& s) { return walks(s) && s.inner >= 32768; })) {
            std::printf("FAIL long: no walk ran a 32,768-column MoE group\n");
            ++failures;
        }
        if (scenario == "cut" &&
            !any([&](const q4t::WideScope& s) { return walks(s) && s.columns < options.prefill_chunk && s.inner > s.columns; })) {
            std::printf("FAIL cut: no walk grouped chunks cut below the prefill chunk\n");
            ++failures;
        }
        if (failures == 0) { std::printf("%s: wide plan checks passed\n", scenario.c_str()); }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        q4t::record_wide_scopes(false);
        std::printf("FAIL %s: %s\n", scenario.c_str(), error.what());
        return 1;
    }
}

} // namespace

INFERNIX_REAL_TEST(wide_plan) {
    // The next case of the family runs in this process: no switch of this test outlives it.
    const infernix::test::ScopeExit clear_switches([] {
        infernix::models::qwen4::testing::record_wide_scopes(false);
    });
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("skip: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    std::vector<std::string> scenarios;
    for (int i = 1; i < argc; ++i) { scenarios.emplace_back(argv[i]); }
    if (scenarios.empty()) { scenarios.emplace_back("banks"); }
    for (const std::string& scenario : scenarios) {
        if (std::find(std::begin(kScenarios), std::end(kScenarios), scenario) == std::end(kScenarios)) {
            std::printf("unknown scenario %s\n", scenario.c_str());
            return 2;
        }
    }
    std::vector<std::string> failed, skipped;
    for (const std::string& scenario : scenarios) {
        const auto start  = std::chrono::steady_clock::now();
        const int verdict = run_scenario(scenario, artifact);
        std::printf("-- %s: %s (%.1f s)\n", scenario.c_str(), verdict == 0 ? "PASS" : verdict == 77 ? "SKIP" : "FAIL",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
        if (verdict == 77) { skipped.push_back(scenario); }
        if (verdict != 0 && verdict != 77) { failed.push_back(scenario); }
    }
    const auto join = [](const std::vector<std::string>& names) {
        std::string text;
        for (const std::string& name : names) { text += (text.empty() ? "" : " ") + name; }
        return text;
    };
    std::printf("%zu scenarios: %zu failed%s%s, %zu skipped%s%s\n", scenarios.size(), failed.size(),
                failed.empty() ? "" : ": ", join(failed).c_str(), skipped.size(), skipped.empty() ? "" : ": ",
                join(skipped).c_str());
    if (!failed.empty()) { return 1; }
    return skipped.size() == scenarios.size() ? 77 : 0;
}
