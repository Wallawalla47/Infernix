// Mistral 5 Nano's 8-bit output head stored by bits (ops::SplitHead, ops/certified_head.h) on the real artifact (INFERNIX_TEST_MISTRAL5_FULL): every reply is the one of
// an Engine that keeps the head row by row and computes all of it (EngineOptions::head_screens off), token for token. Skips without the artifact.
//
// The requests are those whose draws reach furthest: greedy and drawn, a presence penalty, a declared tool, thinking (which bans tokens behind the head), a grammar whose
// masks forbid most of the best tokens; and, beside them, requests that read the whole head (the whole vocabulary, min_p, a frequency penalty), which the head by bits has
// to give bit for bit. One request at a time, then two at once. The two Engines draft from different candidates, which changes no token: a draft takes the draw that verifies it.
// Then a reply forced token by token and observed: its probabilities are normalized over the whole vocabulary.

#include "infernix/engine.h"
#include "models/engine_host.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

struct Case {
    std::string name;
    const char* text;
    bool thinking = false, tool = false;
    RequestOptions request;
};

PreparedPrompt ask(const Engine& engine, const Case& c) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = c.text, .media = {}});
    input.messages.push_back(std::move(user));
    input.options.reasoning_effort = c.thinking ? ReasoningEffort::High : ReasoningEffort::Low; // Nano always thinks
    if (c.tool) {
        input.options.tool_jsons.push_back(R"({"type":"function","function":{"name":"look_up","description":"Looks a plant up","parameters":)"
                                           R"({"type":"object","properties":{"plant":{"type":"string"}},"required":["plant"]}}})");
    }
    return engine.prepare(std::move(input));
}

std::vector<Case> cases() {
    std::vector<Case> out;
    const auto add = [&](std::string name, const char* text, float temperature, std::uint32_t top_k) -> Case& {
        Case& c = out.emplace_back();
        c.name = std::move(name), c.text = text;
        auto& run                       = c.request.execution;
        run.requested_output_tokens     = 128;
        run.sampling.temperature        = temperature;
        run.sampling.top_p              = 0.95F;
        run.sampling.top_k              = top_k;
        run.sampling.seed               = 70 + out.size();
        run.allow_prefix_reuse          = false;
        return c;
    };
    const char* const trees  = "Explain how a B-tree differs from an LSM tree, with a worked example of each.";
    const char* const garden = "Tell me how to plant a young tree in a garden.";
    add("greedy", trees, 0.0F, 0);
    add("drawn, top_k 20", trees, 1.0F, 20);
    add("drawn, top_k 20, thinking", garden, 1.0F, 20).thinking = true;
    add("drawn hot, top_k 20", garden, 1.6F, 20).request.execution.sampling.top_p = 1.0F;
    add("drawn, top_k 3", trees, 1.0F, 3);
    add("greedy, presence penalty 1.5", garden, 0.0F, 0).request.execution.sampling.presence_penalty = 1.5F;
    add("drawn, top_k 5, presence penalty 0.8", trees, 0.7F, 5).request.execution.sampling.presence_penalty = 0.8F;
    add("a declared tool", garden, 1.0F, 20).tool = true;
    for (const float temperature : {0.0F, 0.8F}) {
        for (const char* pattern : {R"([ABCDFGHIJKLMNOPQRSTUVWXYZabcdfghijklmnopqrstuvwxyz ,.;:'\n-]{400,900})",
                                    R"(\{"title": "[^"\\]{5,60}", "steps": \[("[^"\\]{10,90}", ){7}"[^"\\]{10,90}"\]\})"}) {
            // Four tokens of thinking, whose grammar takes nearly every token: in the answer each mask hangs on the proposals before it.
            auto& request                     = add("a grammar", garden, temperature, 20).request;
            request.constraint                = OutputConstraint::regex(pattern);
            request.execution.thinking.budget = 4;
        }
    }
    // Those that read the whole head.
    add("drawn, the whole vocabulary", trees, 1.0F, 0);
    add("drawn, min_p", garden, 1.0F, 0).request.execution.sampling.min_p = 0.05F;
    add("drawn, frequency penalty", trees, 0.8F, 20).request.execution.sampling.frequency_penalty = 0.5F;
    return out;
}

struct Replies {
    std::vector<std::vector<TokenId>> tokens; // every case one at a time, then two at once
    std::vector<float> observed;              // log-probabilities of the first reply's tokens, forced again
    std::uint64_t extra = 0;                  // LoadSummary::certified_head_bytes
};

Replies replies(const EngineOptions& options, const std::vector<Case>& all) {
    Engine engine = infernix::test::start_engine(options);
    Replies out;
    out.extra = engine.load_summary().certified_head_bytes;
    for (const std::size_t at_once : {std::size_t{1}, std::size_t{2}}) {
        for (std::size_t from = 0; from < all.size(); from += at_once) {
            std::vector<GenerationHandle> handles;
            for (std::size_t i = from; i < std::min(all.size(), from + at_once); ++i) { handles.push_back(engine.submit(ask(engine, all[i]), all[i].request)); }
            for (auto& handle : handles) { out.tokens.push_back(handle.wait().generated_token_ids); }
        }
    }
    RequestOptions forced                    = all.front().request;
    forced.execution.requested_output_tokens = static_cast<std::uint32_t>(out.tokens.front().size());
    forced.stop.include_model_defaults       = false;
    for (const TokenId token : out.tokens.front()) {
        forced.execution.constraint.steps.push_back({token});
        forced.execution.constraint.observe.push_back({token});
    }
    for (const ConstrainedDraw& draw : engine.submit(ask(engine, all.front()), forced).wait().constrained_draws) {
        out.observed.insert(out.observed.end(), draw.observed_logprobs.begin(), draw.observed_logprobs.end());
    }
    engine.stop();
    return out;
}

} // namespace

int main() {
    const char* const artifact = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (artifact == nullptr || *artifact == '\0') {
        std::puts("SKIP: INFERNIX_TEST_MISTRAL5_FULL is not set");
        return 77;
    }
    try {
        EngineOptions options;
        options.artifact_path                 = artifact;
        options.kv_cache                      = KvCacheStorage::Int8Group64;
        options.max_context                   = 8192;
        options.max_concurrency               = 2;
        options.kv_capacity                   = KvCapacityPolicy::explicit_capacity(2 * 8192);
        options.speculative.backend_auto      = true;
        options.speculative.draft_tokens_auto = true;
        EngineOptions whole = options;
        whole.head_screens  = false;
        const auto all      = cases();
        const Replies with = replies(options, all), without = replies(whole, all);
        int failures = 0;
        const auto expect = [&](bool ok, const std::string& what) {
            std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
            failures += ok ? 0 : 1;
        };
        expect(with.extra != 0 && without.extra == 0, "the head by bits takes " + std::to_string(with.extra) + " bytes more, " + std::to_string(without.extra) + " without head screens");
        for (std::size_t i = 0; i < with.tokens.size(); ++i) {
            expect(with.tokens[i] == without.tokens[i] && !with.tokens[i].empty(),
                   all[i % all.size()].name + (i < all.size() ? ", alone: " : ", two at once: ") + std::to_string(with.tokens[i].size()) + " tokens");
        }
        expect(!with.observed.empty() && with.observed.size() == with.tokens.front().size() && with.observed == without.observed,
               std::to_string(with.observed.size()) + " observed log-probabilities of a forced reply");
        std::puts(failures == 0 ? "PASS: the head by bits gives the whole head's replies" : "FAIL");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
