// The certified output head (ops/certified_head.h) on the real artifact (INFERNIX_QWEN4_ARTIFACT; INFERNIX_QWEN4_NGRAM its n-gram volume, default <artifact>.ngram;
// INFERNIX_QWEN4_KV the KV format, default int8): every reply is the one of an Engine that computes every head whole (EngineOptions::head_screens off), token for
// token. Skips without the artifact and where the head has no certified form (a GGUF head).
//
// The requests are those whose draws reach furthest: greedy and drawn, with the presence penalty of 1.5 that the Qwen models ask for without thinking, thinking
// (which bans tokens after the head), with a declared tool, under a grammar whose masks forbid most of the best tokens, and, beside them, requests that read the
// whole head (the whole vocabulary, a frequency penalty).
//   1. The default route without a drafter, one request at a time: both Engines run the same rounds, so the head alone could tell them apart.
//   2. The reproducible route with DFlash2 drafts of seven tokens, four requests at once: its tokens do not depend on the rounds.
// On both, a reply forced token by token and observed: its probabilities are normalized over the whole vocabulary, so they need the whole head's bits.
// Resident experts only (Qwen4-35B-A3B): the default route's offloaded ones are placed by measured times.

#include "real_family.h"
#include "real_test_env.h"
#include "kv_cache_storage.h"
#include "resident_experts.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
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
    const char* kv      = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache    = kv != nullptr && *kv != '\0' ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_context = 8192;
    options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(32768);
    return options;
}

infernix::PreparedPrompt ask(const infernix::Engine& engine, const char* text, bool thinking, bool tool) {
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

struct Case {
    std::string name;
    const char* text;
    bool thinking = false, tool = false;
    infernix::RequestOptions request;
};

std::vector<Case> cases() {
    std::vector<Case> out;
    const auto add = [&](std::string name, const char* text, float temperature, int tokens) -> Case& {
        Case& c = out.emplace_back();
        c.name = std::move(name), c.text = text;
        c.request.execution.requested_output_tokens = tokens;
        c.request.execution.sampling.temperature    = temperature;
        c.request.execution.sampling.top_p          = 0.95F;
        c.request.execution.sampling.seed           = 40 + out.size();
        c.request.execution.allow_prefix_reuse      = false;
        return c;
    };
    const char* const texts[] = {"Explain how a B-tree differs from an LSM tree, with a worked example of each.", "Write an essay on the Odyssey."};
    for (const char* text : texts) {
        for (const float temperature : {0.0F, 0.8F}) {
            for (const float penalty : {0.0F, 1.5F}) {
                add(std::string(temperature > 0 ? "drawn" : "greedy") + (penalty > 0 ? ", presence penalty 1.5" : ""), text, temperature, 256)
                    .request.execution.sampling.presence_penalty = penalty;
            }
        }
    }
    add("drawn hot", texts[1], 1.6F, 256).request.execution.sampling.top_p = 1.0F;
    add("drawn, top_k 3", texts[0], 1.0F, 128).request.execution.sampling.top_k = 3;
    add("drawn, min_p", texts[0], 1.0F, 128).request.execution.sampling.min_p = 0.05F;
    // Two that read the whole head, in between.
    add("drawn, the whole vocabulary", texts[1], 1.0F, 128).request.execution.sampling.top_k = 0;
    add("drawn, frequency penalty", texts[0], 0.8F, 128).request.execution.sampling.frequency_penalty = 0.5F;
    for (const char* text : {"What is 2 + 2?", "Name a colour.", "Write a haiku about rain."}) { add("greedy, thinking", text, 0.0F, 256).thinking = true; }
    for (const float temperature : {0.0F, 0.8F}) {
        add("a declared tool", "Without looking anything up, tell me how to plant a young tree.", temperature, 256).tool = true;
        for (const char* pattern : {R"([ABCDFGHIJKLMNOPQRSTUVWXYZabcdfghijklmnopqrstuvwxyz ,.;:'\n-]{600,1200})",
                                    R"(\{"title": "[^"\\]{5,60}", "steps": \[("[^"\\]{10,90}", ){7}"[^"\\]{10,90}"\]\})"}) {
            add("a grammar", "Tell me how to plant a young tree in a garden.", temperature, 192).request.constraint = infernix::OutputConstraint::regex(pattern);
        }
    }
    return out;
}

struct Replies {
    std::vector<std::vector<infernix::TokenId>> tokens;
    std::vector<float> observed; // log-probabilities of the first reply's tokens, forced again
    std::uint64_t copy = 0;      // the bytes of the head's copy
};

// Every case's tokens, `at_once` requests at a time.
Replies replies(const infernix::EngineOptions& options, std::size_t at_once) {
    infernix::Engine engine(options, infernix::test::engine_host());
    const std::uint64_t copy = engine.load_summary().certified_head_bytes;
    std::vector<std::vector<infernix::TokenId>> out;
    const std::vector<Case> all = cases();
    for (std::size_t from = 0; from < all.size(); from += at_once) {
        std::vector<infernix::GenerationHandle> handles;
        for (std::size_t i = from; i < std::min(all.size(), from + at_once); ++i) {
            handles.push_back(engine.submit(ask(engine, all[i].text, all[i].thinking, all[i].tool), all[i].request));
        }
        for (auto& handle : handles) { out.push_back(handle.wait().generated_token_ids); }
    }
    infernix::RequestOptions forced = all.front().request;
    forced.execution.requested_output_tokens = static_cast<std::uint32_t>(out.front().size());
    forced.stop.include_model_defaults       = false;
    for (const infernix::TokenId token : out.front()) {
        forced.execution.constraint.steps.push_back({token});
        forced.execution.constraint.observe.push_back({token});
    }
    std::vector<float> observed;
    for (const infernix::ConstrainedDraw& draw : engine.submit(ask(engine, all.front().text, false, false), forced).wait().constrained_draws) {
        observed.insert(observed.end(), draw.observed_logprobs.begin(), draw.observed_logprobs.end());
    }
    engine.stop();
    return {std::move(out), std::move(observed), copy};
}

} // namespace

INFERNIX_REAL_TEST(certified_head) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    try {
        const infernix::EngineOptions options = base_options(artifact);
        if (!infernix::test::resident_experts(options)) {
            std::printf("SKIP: this artifact's experts are offloaded\n");
            return 77;
        }
        int failures = 0;
        const std::vector<Case> all = cases();
        for (const bool drafts : {false, true}) {
            infernix::EngineOptions certified = options;
            if (drafts) {
                certified.fast_paths               = false;
                certified.max_concurrency          = 4;
                certified.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
                certified.speculative.draft_tokens = 7;
            } else {
                certified.speculative.backend = infernix::SpeculativeBackend::None;
            }
            infernix::EngineOptions whole = certified;
            whole.head_screens            = false;
            const auto [with, seen, copy] = replies(certified, drafts ? 4 : 1);
            if (copy == 0) {
                std::printf("SKIP: this artifact's output head has no certified form\n");
                return 77;
            }
            const auto [without, exact, none] = replies(whole, drafts ? 4 : 1);
            failures += none == 0 ? 0 : 1;
            std::printf("%s: the head's copy %llu bytes, %llu without head screens\n", drafts ? "reproducible route, DFlash2, four at once" : "default route, no drafter",
                        static_cast<unsigned long long>(copy), static_cast<unsigned long long>(none));
            for (std::size_t i = 0; i < with.size(); ++i) {
                const bool same = with[i] == without[i];
                std::printf("%s reply %zu, %zu tokens (%s)\n", same ? "  ok  " : "  FAIL", i, with[i].size(), all[i].name.c_str());
                failures += same ? 0 : 1;
            }
            const bool observed = !seen.empty() && seen.size() == with.front().size() && seen == exact;
            std::printf("%s %zu observed log-probabilities of a forced reply\n", observed ? "  ok  " : "  FAIL", seen.size());
            failures += observed ? 0 : 1;
        }
        if (failures == 0) { std::printf("PASS: the certified head gives the whole head's replies\n"); }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
