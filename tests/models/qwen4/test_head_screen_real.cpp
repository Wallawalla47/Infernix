// The default route's screened-lm-head on the real artifact (INFERNIX_QWEN4_ARTIFACT; INFERNIX_QWEN4_NGRAM its n-gram
// volume, default <artifact>.ngram; INFERNIX_QWEN4_KV the KV format, default int8). Where the artifact's fast-path
// configuration is registered for the path (docs/maintainer/model-quality.md section 6.7) and its LM head can be
// screened (a stored screen, or a row-split q8_g32_fp16 head the load fits one for: a `--fast-path screened-lm-head`
// plan holds it), a default plan holds the same device weights as that candidate plan, and
// `--no-fast-path screened-lm-head` is accepted (the path is selected) and holds the fitted screen's bytes less (a
// stored screen's stay). Engine::plan reads no weights. The configuration is read from the plan's stored formats (config.json does not say the dense format), as
// the Engine selects with them: until 2026-12-14 the fit was judged from config.json alone, so the default route on
// NVIDIA NVFP4 Dense8 fitted no screen and never ran the registered path. Skips without the artifact and where the
// head has no screen.
//
// Then eleven replies of one lane with seven fixed DFlash2 drafts, greedy and drawn, each with and without the presence penalty of
// 1.5 that the Qwen models ask for without thinking, and three greedy ones that think: a round of such rows takes the screened head (ProgramImpl::
// screened_round), whose 128 rescored rows a column hold every row a draw or a penalised argmax reads, so the tokens are the whole
// head's. Six more, greedy and drawn, write under a grammar: with a tool declared, JSON, and text without the letter e, whose masks forbid
// most of the tokens that the whole vocabulary's best rows are. The screen then lists the rows that each column's mask allows
// (ops::ScreenedHeadRows); an 8-bit head takes it under a declared tool's fixed masks only, a BF16 head (the bit-exact artifact's) always.
// Resident experts only (Qwen4-35B-A3B): offloaded ones are placed by measured times.

#include "real_family.h"
#include "real_test_env.h"
#include "kv_cache_storage.h"
#include "resident_experts.h"
#include "artifact/reader.h"
#include "models/engine_host.h"
#include "models/load_options.h"
#include "models/qwen4/load.h"
#include "models/qwen4/program/fast_paths.h"
#include "infernix/engine.h"
#include "infernix/ops/screened_head.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace {

infernix::EngineOptions base_options(const char* artifact) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != '\0') {
        options.ngram_volume_path = ngram;
    }
    const char* kv     = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache   = kv != nullptr && *kv != '\0' ? infernix::test::parse_kv_cache_storage(kv)
                                                      : infernix::KvCacheStorage::Int8Group64;
    options.max_context = 8192;
    options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(8192);
    return options;
}

infernix::PreparedPrompt ask(const infernix::Engine& engine, const char* text, bool thinking = false, bool tool = false) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = text, .media = {}});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = thinking;
    if (tool) {
        input.options.tool_jsons.push_back(R"({"type":"function","function":{"name":"look_up","description":"Looks a plant up","parameters":)"
                                           R"({"type":"object","properties":{"plant":{"type":"string"}},"required":["plant"]}}})");
    }
    return engine.prepare(std::move(input));
}

std::vector<std::vector<infernix::TokenId>> replies(infernix::EngineOptions options, bool screened) {
    options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
    options.speculative.draft_tokens = 7;
    if (!screened) { options.fast_path_exclusions = {infernix::FastPath::ScreenedLmHead}; }
    infernix::Engine engine(options, infernix::test::engine_host());
    std::vector<std::vector<infernix::TokenId>> out;
    for (const char* text : {"Explain how a B-tree differs from an LSM tree, with a worked example of each.", "Write an essay on the Odyssey."}) {
        for (const float temperature : {0.0F, 0.8F}) {
            for (const float penalty : {0.0F, 1.5F}) {
                infernix::RequestOptions request;
                request.execution.requested_output_tokens   = 384;
                request.execution.sampling.temperature      = temperature;
                request.execution.sampling.top_p            = 0.95F;
                request.execution.sampling.presence_penalty = penalty;
                request.execution.sampling.seed             = 40 + out.size();
                request.execution.allow_prefix_reuse        = false;
                out.push_back(engine.generate(ask(engine, text), request).generated_token_ids);
            }
        }
    }
    // An open thinking bans tokens after the head: a greedy row reads the leaders behind them (IC-D33).
    for (const char* text : {"What is 2 + 2?", "Name a colour.", "Write a haiku about rain."}) {
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = 384;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        out.push_back(engine.generate(ask(engine, text, true), request).generated_token_ids);
    }
    for (const float temperature : {0.0F, 0.8F}) {
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = 384;
        request.execution.sampling.temperature    = temperature;
        request.execution.sampling.top_p          = 0.95F;
        request.execution.sampling.seed           = 60 + out.size();
        request.execution.allow_prefix_reuse      = false;
        out.push_back(engine.generate(ask(engine, "Without looking anything up, tell me how to plant a young tree.", false, true), request).generated_token_ids);
    }
    for (const char* pattern : {R"([ABCDFGHIJKLMNOPQRSTUVWXYZabcdfghijklmnopqrstuvwxyz ,.;:'\n-]{600,1200})",
                                R"(\{"title": "[^"\\]{5,60}", "steps": \[("[^"\\]{10,90}", ){7}"[^"\\]{10,90}"\]\})"}) {
        for (const float temperature : {0.0F, 0.8F}) {
            infernix::RequestOptions request;
            request.constraint                        = infernix::OutputConstraint::regex(pattern);
            request.execution.requested_output_tokens = 256;
            request.execution.sampling.temperature    = temperature;
            request.execution.sampling.top_p          = 0.95F;
            request.execution.sampling.seed           = 70 + out.size();
            request.execution.allow_prefix_reuse      = false;
            out.push_back(engine.generate(ask(engine, "Tell me how to plant a young tree in a garden."), request).generated_token_ids);
        }
    }
    engine.stop();
    return out;
}

} // namespace

INFERNIX_REAL_TEST(head_screen) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    try {
        const infernix::EngineOptions options = base_options(artifact);
        infernix::EngineOptions candidate     = options;
        candidate.fast_path_candidates        = {infernix::FastPath::ScreenedLmHead};
        const infernix::artifact::Reader reader(artifact);
        const auto load = infernix::models::load_options(options, infernix::models::Architecture::Qwen4);
        const infernix::models::qwen4::LoadPlan plan = infernix::models::qwen4::plan_load(reader, load);
        const infernix::models::qwen4::FastPathConfiguration configuration =
            infernix::models::qwen4::fast_path_configuration(plan.config(), options);
        const bool qualified =
            infernix::models::qwen4::fast_path_qualified(infernix::FastPath::ScreenedLmHead, configuration);
        // Only a head without a screen is a reason to skip. A plan of a registered configuration that fails, or that fails for
        // another reason, is the defect this test is for.
        infernix::EnginePlan screened;
        try {
            screened = infernix::Engine::plan(candidate);
        } catch (const std::exception& error) {
            if (qualified || plan.has_output_head_screen() || plan.head_screen_available()) {
                std::printf("FAIL: the LM head has a screen or the configuration is registered, and its plan is refused (%s)\n", error.what());
                return 1;
            }
            std::printf("SKIP: the LM head has no screen here (%s)\n", error.what());
            return 77;
        }
        const infernix::EnginePlan by_default = infernix::Engine::plan(options);
        std::printf("%s: screened-lm-head %s; weights %llu bytes by default, %llu as a candidate\n",
                    infernix::models::qwen4::describe(configuration).c_str(), qualified ? "registered" : "not registered",
                    static_cast<unsigned long long>(by_default.vram.weights_bytes),
                    static_cast<unsigned long long>(screened.vram.weights_bytes));
        if (!qualified) {
            std::printf("PASS (nothing to check: the configuration is not registered for screened-lm-head)\n");
            return 0;
        }
        int failures = 0;
        if (by_default.vram.weights_bytes != screened.vram.weights_bytes) {
            std::printf("FAIL: the default plan does not hold the screen the registered path runs\n");
            ++failures;
        }
        // The fitted screen's bytes: the head has no stored screen and is one the load fits a screen for.
        const bool fitted            = !plan.has_output_head_screen() && plan.head_screen_available();
        const std::uint64_t fit_bytes = fitted ? infernix::ops::screened_head_screen_bytes(
                                                     static_cast<std::int32_t>(plan.config().text.vocab_size),
                                                     static_cast<std::int32_t>(plan.config().text.hidden_size))
                                               : 0;
        infernix::EngineOptions excluded  = options;
        excluded.fast_path_exclusions     = {infernix::FastPath::ScreenedLmHead};
        try {
            const infernix::EnginePlan without = infernix::Engine::plan(excluded);
            std::printf("--no-fast-path screened-lm-head: weights %llu bytes (%s screen, %llu bytes)\n",
                        static_cast<unsigned long long>(without.vram.weights_bytes), fitted ? "a fitted" : "a stored",
                        static_cast<unsigned long long>(fit_bytes));
            if (without.vram.weights_bytes + fit_bytes != screened.vram.weights_bytes) {
                std::printf("FAIL: leaving the path out does not leave out just the fitted screen\n");
                ++failures;
            }
        } catch (const std::exception& error) {
            std::printf("FAIL: --no-fast-path screened-lm-head refused (%s)\n", error.what());
            ++failures;
        }
        if (infernix::test::resident_experts(options)) {
            const auto with = replies(options, true), without = replies(options, false);
            for (std::size_t i = 0; i < with.size(); ++i) {
                const bool same = with[i] == without[i];
                std::printf("%s reply %zu, %zu tokens (%s, presence penalty %s)\n", same ? "  ok  " : "  FAIL", i, with[i].size(),
                            i >= 11  ? (i % 2 == 1 ? "greedy, a grammar" : "drawn, a grammar")
                            : i >= 8 ? "greedy, thinking"
                            : i / 2 % 2 == 0 ? "greedy" : "drawn", i >= 8 || i % 2 == 0 ? "0" : "1.5");
                failures += same ? 0 : 1;
            }
        }
        if (failures == 0) { std::printf("PASS: the default route holds the registered path's screen\n"); }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
