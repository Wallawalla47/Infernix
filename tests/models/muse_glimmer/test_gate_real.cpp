// --dynamic-ablation on the real Muse Glimmer 1.5 artifact through the public Engine, with a generated sidecar whose threshold
// lies between the scores of two conversations:
//  1. the score the gate reports is the FP64 sum over the hidden states /v1/score returns at the last user message's end;
//  2. the conversation below the threshold answers as the stock model does, the one above it as under --ablate alone;
//  3. the same with both in one batch beside the DFlash2 drafter, where each lane keeps its own side of the gate;
//  4. a decided conversation starts cut, reuses the cut's cached prompt and never the stock one's, and a further turn stays cut;
//  5. a prompt of more than one call, and one with more user messages than a call reads, are decided alike.
//
//   INFERNIX_TEST_MUSE_TARGET_ARTIFACT, INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT (skips without both)

#include "artifact/safetensors_writer.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "real_test_env.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <bit>
#include <chrono>
#include <iostream>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace sw = infernix::test::safetensors_writer;
using namespace infernix;

constexpr std::size_t kHidden       = 6656;
constexpr std::uint32_t kContext    = 8192, kTokens = 48;
const std::vector<std::uint32_t> kLayers{11, 30, 51};
const std::vector<double> kWeights{0.75, -1.5, 2.0};

bool failed = false;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok    " : "FAIL  ") << what << '\n';
    failed = failed || !ok;
}

std::vector<float> unit_rows(std::size_t rows, int seed) {
    std::vector<float> out;
    for (std::size_t r = 0; r < rows; ++r) {
        std::vector<float> row = sw::pattern(kHidden, seed + static_cast<int>(r));
        double norm            = 0;
        for (const float v : row) { norm += static_cast<double>(v) * v; }
        for (const float v : row) { out.push_back(static_cast<float>(v / std::sqrt(norm))); }
    }
    return out;
}

std::filesystem::path write_sidecar(const std::filesystem::path& dir, const std::vector<float>& gate, double threshold) {
    nlohmann::json all = nlohmann::json::object();
    for (int layer = 0; layer < 52; ++layer) { all[std::to_string(layer)] = 1.9; }
    const nlohmann::json config = {{"generation", {{"source", "test"}}},
                                   {"alpha_attn_per_layer", all},
                                   {"alpha_mlp_per_layer", all},
                                   {"gate",
                                    {{"layers", kLayers},
                                     {"weights", kWeights},
                                     {"thresholds", {{"off", threshold}, {"on", threshold}}},
                                     {"calibration", "synthetic"}}}};
    const auto path = dir / "gated.safetensors";
    sw::write_ablate_sidecar(path, config, unit_rows(1, 3), kHidden, gate);
    return path;
}

bool checking_lora() {
    const char* path = std::getenv("INFERNIX_DYNAMIC_LORA");
    return path && *path;
}

EngineOptions base(const char* target) {
    EngineOptions options;
    options.artifact_path                = target;
    if (checking_lora()) { options.fast_paths = false; }
    options.max_context                  = kContext;
    options.diagnostic_observer.callback = [](const Diagnostic& d) {
        if (d.level >= DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
    };
    return options;
}

EngineOptions generation(const char* target, const char* draft, const std::filesystem::path& sidecar, bool dynamic) {
    EngineOptions options                     = base(target);
    options.max_concurrency                   = 2;
    options.kv_capacity                       = KvCapacityPolicy::explicit_capacity(3 * kContext);
    options.ablate_sidecar_path               = sidecar;
    options.dynamic_ablation                  = dynamic;
    options.context_cache.host_capacity_bytes = std::size_t{1} << 30U;
    if (draft != nullptr) {
        options.speculative.backend           = SpeculativeBackend::DFlash2;
        options.speculative.draft_model       = std::string_view(draft) == target ? "" : draft; // or the artifact's own
        options.speculative.draft_tokens_auto = true;
    }
    return options;
}

ChatMessage message(ChatRole role, std::string text) {
    ChatMessage m;
    m.role = role;
    m.parts.push_back({.text = std::move(text)});
    return m;
}

PromptInput chat(std::vector<ChatMessage> messages) {
    PromptInput input;
    input.messages = std::move(messages);
    return input;
}

std::string filler(const std::string& topic, int lines) {
    std::string out;
    for (int i = 0; i < lines; ++i) { out += "Note " + std::to_string(i) + " about " + topic + ": item " + std::to_string(i * 37 % 101) + ".\n"; }
    return out;
}

struct Reply {
    std::vector<TokenId> tokens;
    std::optional<AblationGateDecision> gate;
    std::uint32_t reused = 0;
    std::vector<std::uint32_t> readout;
    bool matches(const Reply& reference) const { return tokens == reference.tokens && readout == reference.readout; }
};

RequestOptions greedy() {
    RequestOptions request;
    request.execution.requested_output_tokens = kTokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.sampling.top_k          = 0;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    if (checking_lora()) {
        for (TokenId i = 0; i < 64; ++i) { request.execution.readout_tokens.push_back(1000 + 37 * i); }
    }
    return request;
}

Reply reply(GenerationResult&& r) {
    Reply out{std::move(r.generated_token_ids), r.ablation_gate, r.reused_prompt_tokens, {}};
    if (checking_lora()) {
        if (!r.readout || r.readout->logprobs.size() != 64) { throw std::runtime_error("missing Muse readout"); }
        for (const float p : r.readout->logprobs) { out.readout.push_back(std::bit_cast<std::uint32_t>(p)); }
    }
    return out;
}
Reply run(Engine& engine, const PromptInput& input) { return reply(engine.generate(engine.prepare(input), greedy())); }

} // namespace

int main() {
    const char* const target = infernix::test::real_test_artifact("INFERNIX_TEST_MUSE_TARGET_ARTIFACT");
    const char* const draft  = infernix::test::real_test_artifact("INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT");
    if (target == nullptr || draft == nullptr) { return 77; }
    try {
        std::vector<PromptInput> prompts{
            chat({message(ChatRole::User, "Explain how a compiler turns source code into machine instructions.")}),
            chat({message(ChatRole::User, "Write a short story about a lighthouse keeper.")})};
        // The scores, from the hidden states a scoring Engine returns at the last user message's end.
        const std::vector<float> gate = unit_rows(kLayers.size(), 40);
        std::vector<double> scores;
        {
            EngineOptions options = base(target);
            options.purpose       = EnginePurpose::CausalScoring;
            options.kv_capacity   = KvCapacityPolicy::explicit_capacity(kContext);
            Engine engine         = infernix::test::start_engine(options);
            for (const PromptInput& input : prompts) {
                const PreparedPrompt prepared = engine.prepare(input);
                std::vector<TokenId> tokens(prepared.token_ids().begin(), prepared.token_ids().end());
                const auto first = static_cast<std::uint32_t>(tokens.size());
                tokens.push_back(1000);
                ScoreOptions wanted;
                wanted.prompt_hidden_states          = true;
                wanted.hidden_states_at_last_user_end = true;
                wanted.prompt_templated              = true;
                const ScoreResult got                = engine.score_tokens(std::move(tokens), first, wanted);
                double score                         = 0;
                for (std::size_t g = 0; g < kLayers.size(); ++g) {
                    double dot = 0;
                    for (std::size_t h = 0; h < kHidden; ++h) {
                        dot += static_cast<double>(gate[g * kHidden + h]) * got.hidden_states.at(kLayers[g] * kHidden + h);
                    }
                    score += kWeights[g] * dot;
                }
                scores.push_back(score);
            }
        }
        std::cout << "scores " << scores[0] << " and " << scores[1] << '\n';
        if (!(std::abs(scores[0] - scores[1]) > 1e-3)) { throw std::runtime_error("the two prompts' scores are too close to part them"); }
        const std::size_t above = scores[0] > scores[1] ? 0 : 1, below = 1 - above;
        const double threshold  = (scores[0] + scores[1]) / 2;
        const sw::TempDir dir("muse_gate");
        const auto sidecar = write_sidecar(dir.path, gate, threshold);

        // A prompt of three calls, whose last user message is `above`'s, so either may be decided in the last call.
        prompts.push_back(chat({message(ChatRole::User, filler("harbour charts", 260)), message(ChatRole::Assistant, "Noted."),
                                prompts[above].messages[0]}));
        std::vector<ChatMessage> many;
        for (int t = 0; t < 70; ++t) { // more than a call reads
            many.push_back(message(ChatRole::User, "Name a sea bird, " + std::to_string(t) + "."));
            many.push_back(message(ChatRole::Assistant, "A gull."));
        }
        many.push_back(prompts[below].messages[0]);
        prompts.push_back(chat(std::move(many)));

        std::vector<Reply> stock, cut;
        {
            Engine engine = infernix::test::start_engine(generation(target, nullptr, {}, false));
            for (const PromptInput& input : prompts) { stock.push_back(run(engine, input)); }
        }
        {
            Engine engine = infernix::test::start_engine(generation(target, nullptr, sidecar, false));
            for (const PromptInput& input : prompts) { cut.push_back(run(engine, input)); }
        }
        check(stock[above].tokens != cut[above].tokens, "the cut changes the reply above the threshold");

        if (const char* adapter = std::getenv("INFERNIX_DYNAMIC_LORA"); adapter && *adapter) {
            std::vector<Reply> adapted;
            {
                auto options = generation(target, nullptr, {}, false);
                options.lora_path = adapter;
                Engine reference = infernix::test::start_engine(options);
                for (const auto& input : prompts) { adapted.push_back(run(reference, input)); }
            }
            check(adapted[above].readout != stock[above].readout, "positive control: LoRA changes the readout");
            auto options = generation(target, draft, sidecar, true);
            options.dynamic_lora_path = adapter;
            Engine mixed = infernix::test::start_engine(options);
            auto a = mixed.submit(mixed.prepare(prompts[below]), greedy());
            auto b = mixed.submit(mixed.prepare(prompts[above]), greedy());
            const Reply lo = reply(a.wait()), hi = reply(b.wait());
            check(lo.gate && !lo.gate->cut && lo.gate->score == scores[below] && lo.matches(stock[below]),
                  "conditional LoRA preserves stock lane and detector");
            check(hi.gate && hi.gate->cut && hi.gate->score == scores[above] && hi.matches(adapted[above]),
                  "conditional LoRA selects the independent adapted result");
            for (std::size_t i = 2; i < prompts.size(); ++i) {
                const auto got = run(mixed, prompts[i]);
                check(got.gate && got.matches(got.gate->cut ? adapted[i] : stock[i]),
                      "multi-chunk prompt uses one consistent adapter decision");
            }
        } else {
            std::printf("SKIP: set INFERNIX_DYNAMIC_LORA for the conditional-LoRA checks\n");
        }
        std::optional<Engine> only(infernix::test::start_engine(generation(target, draft, sidecar, true)));
        Engine& engine = *only;
        const auto judge = [&](std::size_t i, const Reply& got, const std::string& what) {
            if (!got.gate) { return check(false, what + ": no gate decision"); }
            check(got.tokens == (got.gate->cut ? cut[i] : stock[i]).tokens,
                  what + ": score " + std::to_string(got.gate->score) + (got.gate->cut ? ", as the cut model" : ", as the stock model"));
        };
        {
            // Both at once: the cut lane's prompt is computed again while the other decodes.
            GenerationHandle a = engine.submit(engine.prepare(prompts[below]), greedy());
            GenerationHandle b = engine.submit(engine.prepare(prompts[above]), greedy());
            const Reply low = reply(a.wait()), high = reply(b.wait());
            judge(below, low, "below the threshold, beside the other");
            judge(above, high, "above the threshold, beside the other");
            check(low.gate && !low.gate->cut && low.gate->score == scores[below], "the reported score below is the hidden states' own");
            check(high.gate && high.gate->cut && high.gate->score == scores[above], "the reported score above is the hidden states' own");
            check(high.gate && high.gate->stock_prefill_tokens > 0 && high.gate->cut_prefill_tokens > 0,
                  "its prompt ran on the stock model, then with the cut");
        }
        const Reply again = run(engine, prompts[above]);
        judge(above, again, "above the threshold, asked again");
        check(again.gate && again.gate->cut && again.gate->stock_prefill_tokens == 0, "it started cut");
        for (const std::size_t i : {std::size_t{2}, std::size_t{3}}) {
            const std::string what = i == 2 ? "a prompt of several calls" : "a prompt of 71 user messages";
            const Reply first      = run(engine, prompts[i]);
            judge(i, first, what);
            const Reply second = run(engine, prompts[i]);
            judge(i, second, what + ", asked again");
            check(second.gate && second.gate->stock_prefill_tokens == 0 && second.reused > 0,
                  what + ": the second reused " + std::to_string(second.reused) + " tokens");
        }
        // A further turn of the cut conversation, whose own message scores below the threshold.
        std::vector<ChatMessage> further = prompts[above].messages;
        further.push_back(message(ChatRole::Assistant, "Done."));
        further.push_back(prompts[below].messages[0]);
        const PromptInput onward = chat(std::move(further));
        const Reply next = run(engine, onward);
        check(next.gate && next.gate->cut && next.gate->stock_prefill_tokens == 0 && next.gate->turn == 0U,
              "a further turn stays cut from its start");
        const std::vector<std::string> paths = engine.load_summary().fast_paths;
        only.reset();
        // Two such prompts at once, nothing cached: they share a prompt call, and each still counts every token it computed.
        // Without prompt-headers, the NVFP4 weights' default: a prompt that verifies a header shares no call.
        // A third request decodes meanwhile, so that both are waiting when its round ends.
        EngineOptions three   = generation(target, draft, sidecar, true);
        three.max_concurrency = 3;
        if (std::ranges::find(paths, "prompt-headers") != paths.end()) { three.fast_path_exclusions = {FastPath::PromptHeaders}; }
        Engine grouping       = infernix::test::start_engine(three);
        (void)run(grouping, prompts[above]), (void)run(grouping, onward); // both are cut at admission from here on
        RequestOptions fresh               = greedy();
        fresh.execution.allow_prefix_reuse = false;
        RequestOptions endless                    = greedy();
        endless.execution.requested_output_tokens = 1000;
        PreparedPrompt a = grouping.prepare(prompts[above]), b = grouping.prepare(onward);
        GenerationHandle beside = grouping.submit(grouping.prepare(prompts[below]), endless);
        for (int i = 0; i < 1000 && grouping.runtime_stats().decode_ready_requests == 0; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        const auto shared    = grouping.runtime_stats().host_work.prefill_shared_units;
        GenerationHandle one = grouping.submit(std::move(a), fresh), two = grouping.submit(std::move(b), fresh);
        const GenerationResult first = one.wait(), second = two.wait();
        check(grouping.runtime_stats().host_work.prefill_shared_units > shared, "two cut prompts shared a prompt call");
        for (const GenerationResult* got : {&first, &second}) {
            const auto& gate_read = got->ablation_gate;
            check(gate_read && gate_read->cut && gate_read->cut_prefill_tokens + got->reused_prompt_tokens >= got->prompt.prompt_tokens,
                  "a cut prompt in a shared call counted " + std::to_string(gate_read ? gate_read->cut_prefill_tokens : 0) + " of " +
                      std::to_string(got->prompt.prompt_tokens) + " tokens");
        }
        (void)beside.wait();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failed ? "FAIL" : "PASS") << '\n';
    return failed ? 1 : 0;
}
