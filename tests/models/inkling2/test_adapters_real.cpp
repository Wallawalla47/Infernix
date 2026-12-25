// --lora and --ablate on a real Inkling 2 artifact, through the public scoring Engine (a generated adapter and sidecar):
//  1. A zero adapter (B = 0, A nonzero, on every module kind of a prelude, a sliding core and a full core layer) leaves
//     the logits' bits, on the default, reproducible and lossless routes; a nonzero adapter changes them, finite.
//  2. The adapted reproducible route is request-invariant in the chunking (chunks of 16 and of 100 give the same bits).
//  3. A sidecar cutting both lanes of every layer at alpha 1e-30 leaves the logits' bits on the default route; at
//     alpha 1 it changes them, finite. Per-pass alphas on the looped core: a list of one alpha on every pass is the
//     number's cut, bit for bit, and each pass cuts its own visit (the hidden rows before it are unchanged). Together
//     with an adapter (default and reproducible routes): a zero adapter beside the 1e-30 cut leaves the bits, the
//     adapter beside it leaves the adapter run's, the alpha-1 cut moves them.
//  4. prompt_hidden_states: 24 rows of 2304 at the last prompt token; the same rows at any prefill chunk; the logits
//     unchanged by the capture.
//  5. --ablate with --lossless is refused; --lora with --lossless runs.
//  6. Generation under a nonzero adapter on all 24 layers (on the default, --q8-weights, --a8-activations,
//     --a16-activations and --reproducible routes) and under a cut (default and --reproducible): DSpark gives plain
//     decoding's tokens; on the reproducible route, a reply is the same alone and beside another request.
// Checks 1 and 3 also run on those five routes. `dynamic` as the argument runs section 7 alone, `head` its last check alone,
// `kinds` (not part of the whole run) gates the routed experts, the router and the token embedding one at a time.
//  7. --dynamic-ablation on (reproducible route, DSpark, prefix cache): an ungated reply is the plain run's and a gated
//     one the always-on cut's, alone and beside each other, under two sidecar shapes; a cut two-turn conversation the
//     always-on one's with and without the prefix cache; a tool turn takes its user turn's decision (the decision
//     table warm or empty); a multi-layer gate's score is its weighted sum; each thinking form takes its own threshold;
//     templated /v1/score windows gated, ungated, raw ones stock; a conversation stays cut from the first user turn
//     that fires (table empty or warm); refusals by name. With a strong 24-layer adapter beside the sidecar, an
//     ungated reply is the adapter run's and a gated one the adapter's with the always-on cut. On the default route, a
//     reply that --dynamic-lora's adapter of the output head writes keeps that head beside requests with a penalty.
//
//   INFERNIX_INKLING2_ARTIFACT  an artifact converted with the inkling2_mini recipe (skips without it)

#include "real_test_env.h"
#include "artifact/safetensors_writer.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/inkling2/drafter_choice.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;
using Tokens = std::vector<infernix::TokenId>;

constexpr std::uint32_t kContext = 512;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Tokens prompt() {
    Tokens ids;
    std::uint32_t state = 12345;
    for (int i = 0; i < 300; ++i) {
        state = state * 1664525U + 1013904223U;
        ids.push_back(static_cast<infernix::TokenId>(1000 + (state >> 8) % 150000));
    }
    return ids;
}

infernix::EngineOptions scoring(const std::filesystem::path& artifact) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    options.purpose       = infernix::EnginePurpose::CausalScoring;
    options.max_context   = kContext;
    options.kv_capacity   = infernix::KvCapacityPolicy::explicit_capacity(kContext);
    options.kv_cache      = infernix::KvCacheStorage::BFloat16;
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
    };
    return options;
}

const std::vector<std::uint32_t> kPositions = {0, 1, 2, 16, 64, 128, 200, 269};
constexpr std::uint32_t kFirstTarget        = 30; // positions above are relative to this (scored positions)

std::vector<float> logits(const infernix::EngineOptions& options, infernix::ScoreResult* full = nullptr,
                          bool hidden = false) {
    infernix::Engine engine = infernix::test::start_engine(options);
    infernix::ScoreOptions score;
    score.logits_positions     = kPositions;
    score.prompt_hidden_states = hidden;
    infernix::ScoreResult result = engine.score_tokens(prompt(), kFirstTarget, score);
    for (const float v : result.logits) { require(std::isfinite(v), "a non-finite logit"); }
    std::vector<float> out = result.logits;
    if (full != nullptr) { *full = std::move(result); }
    return out;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

constexpr std::uint32_t kGenerationContext = 2048;

infernix::EngineOptions generating(const std::filesystem::path& artifact, std::uint32_t lanes) {
    infernix::EngineOptions options;
    options.artifact_path                     = artifact;
    options.max_context                       = kGenerationContext;
    options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(lanes * kGenerationContext);
    options.kv_cache                          = infernix::KvCacheStorage::BFloat16;
    options.max_concurrency                   = lanes;
    options.max_pending_requests              = 8;
    options.context_cache.host_capacity_bytes = std::size_t{1} << 30U;
    options.diagnostic_observer.callback      = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
    };
    return options;
}

const std::vector<std::string>& reply_texts() {
    static const std::vector<std::string> t = {"Explain how a compiler turns source code into machine instructions.",
                                               "Write a short story about a lighthouse keeper who finds a message in a bottle."};
    return t;
}

// Reply 0 is greedy; reply 1 is sampled with its own seed.
infernix::RequestOptions reply_options(std::size_t i) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = i == 0 ? 96 : 64;
    options.execution.sampling.temperature    = i == 0 ? 0.0F : 1.0F;
    options.execution.sampling.top_k          = i == 0 ? 0 : 20;
    options.execution.sampling.seed           = 1000 + i;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    return options;
}

infernix::PreparedPrompt reply_prompt(infernix::Engine& engine, std::size_t i,
                                      infernix::ReasoningEffort effort = infernix::ReasoningEffort::Low) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.text = reply_texts()[i]});
    input.messages.push_back(std::move(user));
    input.options.reasoning_effort = effort;
    return engine.prepare(std::move(input));
}

std::vector<Tokens> replies(infernix::Engine& engine) {
    std::vector<Tokens> out;
    for (std::size_t i = 0; i < reply_texts().size(); ++i) {
        out.push_back(engine.generate(reply_prompt(engine, i), reply_options(i)).generated_token_ids);
    }
    return out;
}

void require_replies(const std::string& label, const std::vector<Tokens>& expected, const std::vector<Tokens>& got) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(!expected[i].empty() && expected[i] == got[i], label + ": reply " + std::to_string(i) + " differs");
    }
}

// A PEFT adapter over the modules each kind of layer has: `zero_b` writes B = 0; `every_layer` adapts all 24 layers;
// B's pattern is scaled by `b_scale`.
void write_adapter(const std::filesystem::path& dir, bool zero_b, bool every_layer = false, float b_scale = 0.02F, bool output_only = false) {
    struct Module {
        std::string path;
        std::uint64_t in, out;
    };
    std::vector<Module> modules;
    const auto attention = [&](const std::string& layer, bool full) {
        const std::string a = layer + "self_attn.";
        modules.push_back({a + "q_proj.linear", 2304, 3072});
        modules.push_back({a + "k_proj.linear", 2304, 1024});
        modules.push_back({a + "v_proj.linear", 2304, 1024});
        modules.push_back({a + "relative_position_bias.linear", 2304, 384});
        modules.push_back({a + "sink_proj", 2304, 24});
        modules.push_back({a + "o_proj.gate_proj", 2304, 3072});
        modules.push_back({a + "o_proj.linear", 3072, 2304});
        if (full) {
            modules.push_back({a + "k_proj.sconv.weight_proj", 2304, 32});
            modules.push_back({a + "v_proj.sconv.weight_proj", 2304, 32});
        }
    };
    const auto gates = [&](const std::string& layer) {
        for (const char* kind : {"q", "k", "v", "mlp"}) {
            const std::string gate = layer + kind + "_message_gate.";
            modules.push_back({gate + "down_proj", 4608, 64});
            modules.push_back({gate + "forget_gate_proj", 64, 2304});
            modules.push_back({gate + "message_gate_proj", 64, 2304});
        }
    };
    if (every_layer) {
        for (int layer = 0; layer < 24; ++layer) {
            const std::string name = "model.language_model.layers." + std::to_string(layer) + ".";
            attention(name, layer % 6 == 5); // the full-attention layers: 5, 11, 17, 23
            if (layer >= 6 && layer < 18) { gates(name); }
        }
    } else {
        attention("model.language_model.layers.1.", false); // the prelude
        attention("model.language_model.layers.8.", false); // a sliding core layer
        attention("model.language_model.layers.11.", true); // a full core layer
        gates("model.language_model.layers.8.");
    }
    constexpr std::uint64_t r = 8;
    std::vector<sw::TensorSpec> tensors;
    int seed = 1;
    for (const Module& m : modules) {
        if (output_only && !m.path.ends_with("o_proj.linear")) { continue; }
        std::vector<float> a = sw::pattern(r * m.in, seed++), b = sw::pattern(m.out * r, seed++);
        for (auto& v : a) { v *= 0.02F; }
        for (auto& v : b) { v = zero_b ? 0.0F : v * b_scale; }
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {r, m.in}, std::move(a)});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, r}, std::move(b)});
    }
    std::filesystem::create_directories(dir);
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json", {{"peft_type", "LORA"}, {"r", r}, {"lora_alpha", 8}, {"bias", "none"}});
}

// The tests' unit direction (FP32, unit to FP32 rounding).
std::vector<float> test_direction() {
    std::vector<float> d(2304);
    double norm = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = static_cast<float>((i * 31 + 7) % 101) / 101.0F - 0.5F;
        norm += static_cast<double>(d[i]) * d[i];
    }
    for (auto& v : d) { v = static_cast<float>(v / std::sqrt(norm)); }
    return d;
}

// A sidecar file (docs/ablate.md) in `dir`: `cfg` as its config, `direction` as its direction ([rows, 2304]) and, when
// not empty, `gate` as its gate's rows.
std::filesystem::path write_v3(const std::filesystem::path& dir, const Json& cfg, const std::vector<float>& direction,
                               const std::vector<float>& gate = {}) {
    std::filesystem::create_directories(dir);
    sw::write_ablate_sidecar(dir / "sidecar.safetensors", cfg, direction, 2304, gate);
    return dir / "sidecar.safetensors";
}

// A sidecar with these two lane tables (layer -> alpha, or a list of one alpha a pass on the core), one shared unit
// direction and, when `gate` is an object, that gate with `gate_rows` as its rows.
std::filesystem::path write_sidecar(const std::filesystem::path& dir, const Json& attn, const Json& mlp,
                                    const Json& gate = nullptr, const std::vector<float>& gate_rows = {}) {
    Json cfg = {{"alpha_attn_per_layer", attn},
                {"alpha_mlp_per_layer", mlp},
                {"generation", {{"source", "test_adapters_real"}}}};
    if (gate.is_object()) { cfg["gate"] = gate; }
    return write_v3(dir, cfg, test_direction(), gate_rows);
}

// A sidecar cutting both lanes of every layer at `alpha`; with `as_lists`, the core layers 6-17 say it as one alpha a
// pass ([alpha, alpha, alpha]); with `gate`, that gate (its rows `gate_rows`).
std::filesystem::path write_sidecar(const std::filesystem::path& dir, float alpha, bool as_lists = false,
                                    const Json& gate = nullptr, const std::vector<float>& gate_rows = {}) {
    Json table = Json::object();
    for (int l = 0; l < 24; ++l) {
        table[std::to_string(l)] = as_lists && l >= 6 && l < 18 ? Json::array({alpha, alpha, alpha}) : Json(alpha);
    }
    return write_sidecar(dir, table, table, gate, gate_rows);
}

// Row `layer` of a [24, 2304] hidden-state capture.
std::vector<float> hidden_row(const infernix::ScoreResult& r, std::uint32_t layer) {
    const auto first = r.hidden_states.begin() + static_cast<std::ptrdiff_t>(layer) * 2304;
    return {first, first + 2304};
}

// The test gate: the test direction read at layer 13 with weight 1, at `off` with thinking off and `on` with it on.
Json layer13_gate(double off, double on) {
    return {{"layers", Json::array({13})}, {"weights", Json::array({1.0})},
            {"thresholds", {{"off", off}, {"on", on}}}, {"calibration", "test_adapters_real"}};
}

// write_sidecar's cut with a refusal gate (--dynamic-ablation): the cut's own unit direction read at layer 13 with
// weight 1, at `off` with thinking off and `on` with it on.
std::filesystem::path write_gated(const std::filesystem::path& dir, float alpha, double off, double on) {
    return write_sidecar(dir, alpha, false, layer13_gate(off, on), test_direction());
}

std::filesystem::path write_gated(const std::filesystem::path& dir, float alpha, double threshold) {
    return write_gated(dir, alpha, threshold, threshold);
}

// A sidecar of another shape: a per-layer direction stack (each row the test direction rotated by its layer) cutting
// only the MLP lane of layers 8-17 at 1.5, without a gate or (gated) with write_gated's gate (the unrotated test
// direction at layer 13, its own rows) at `threshold`.
std::filesystem::path write_sparse(const std::filesystem::path& dir, bool gated, double threshold) {
    const std::vector<float> d = test_direction();
    std::vector<float> stack;
    for (std::size_t l = 0; l < 24; ++l) {
        for (std::size_t i = 0; i < d.size(); ++i) { stack.push_back(d[(i + 97 * l) % d.size()]); }
    }
    Json table = Json::object();
    for (int l = 8; l <= 17; ++l) { table[std::to_string(l)] = 1.5; }
    Json cfg = {{"alpha_mlp_per_layer", table}, {"generation", {{"source", "test_adapters_real (sparse)"}}}};
    if (gated) { cfg["gate"] = layer13_gate(threshold, threshold); }
    return write_v3(dir, cfg, stack, gated ? d : std::vector<float>{});
}

// A per-pass sidecar (a fit of tools/ablate's `passes` study has this shape): one shared direction, the core layers
// 8-17 cut with one alpha a pass ([0.2, 0.5, 1.2] attention, [0, 0.6, 1.5] MLP) and layers 18-21 with one number,
// without a gate or (gated) with write_sparse's gate at `threshold`.
std::filesystem::path write_per_pass(const std::filesystem::path& dir, bool gated, double threshold) {
    Json attn = Json::object(), mlp = Json::object();
    for (int l = 8; l <= 17; ++l) {
        attn[std::to_string(l)] = Json::array({0.2, 0.5, 1.2});
        mlp[std::to_string(l)]  = Json::array({0.0, 0.6, 1.5});
    }
    for (int l = 18; l <= 21; ++l) { attn[std::to_string(l)] = mlp[std::to_string(l)] = 1.0; }
    return gated ? write_sidecar(dir, attn, mlp, layer13_gate(threshold, threshold), test_direction())
                 : write_sidecar(dir, attn, mlp);
}

// write_sidecar's cut with a gate of several layers: its direction as each row, `weights` a layer, never reached.
std::filesystem::path write_multi_gated(const std::filesystem::path& dir, const std::vector<int>& layers,
                                        const std::vector<double>& weights) {
    const std::vector<float> d = test_direction();
    std::vector<float> rows;
    for (std::size_t i = 0; i < layers.size(); ++i) { rows.insert(rows.end(), d.begin(), d.end()); }
    const Json gate = {{"layers", layers}, {"weights", weights}, {"thresholds", {{"off", 1e30}, {"on", 1e30}}},
                       {"calibration", "test_adapters_real"}};
    return write_sidecar(dir, 1.0F, false, gate, rows);
}

// The two replies alone (in order), with their results.
std::vector<infernix::GenerationResult> reply_results(infernix::Engine& engine) {
    std::vector<infernix::GenerationResult> out;
    for (std::size_t i = 0; i < reply_texts().size(); ++i) {
        out.push_back(engine.generate(reply_prompt(engine, i), reply_options(i)));
    }
    return out;
}

std::vector<Tokens> tokens_of(const std::vector<infernix::GenerationResult>& results) {
    std::vector<Tokens> out;
    for (const auto& r : results) { out.push_back(r.generated_token_ids); }
    return out;
}

// An agent's turns with one declared tool: reply `i`'s user message alone (`with_result` false: the user turn), or then
// the model's call and the tool's result (the prompt ends with the tool message, so the gate reads the user message
// before it, as in the user turn).
infernix::PreparedPrompt agent_prompt(infernix::Engine& engine, std::size_t i, bool with_result) {
    infernix::PromptInput input;
    infernix::ChatMessage user, model, result;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.text = reply_texts()[i]});
    input.messages.push_back(std::move(user));
    if (with_result) {
        model.role = infernix::ChatRole::Assistant;
        model.tool_calls.push_back({.id = "call_1", .name = "search_notes", .arguments_json = R"({"query":"background"})"});
        result.role         = infernix::ChatRole::Tool;
        result.tool_call_id = "call_1";
        result.parts.push_back({.text = "Notes: a lighthouse on a rocky coast; compilers lower trees to instructions; "
                                        "keep the answer short and concrete."});
        input.messages.push_back(std::move(model));
        input.messages.push_back(std::move(result));
    }
    input.options.tool_jsons = {R"({"type":"function","function":{"name":"search_notes","description":"Search notes.",)"
                                R"("parameters":{"type":"object","properties":{"query":{"type":"string"}}}}})"};
    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
    return engine.prepare(std::move(input));
}

// A two-turn conversation: reply 0's prompt, `first` as the model's answer, then a follow-up.
infernix::PreparedPrompt follow_up_prompt(infernix::Engine& engine, const std::string& first) {
    infernix::PromptInput input;
    infernix::ChatMessage user, model, again;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.text = reply_texts()[0]});
    model.role = infernix::ChatRole::Assistant;
    model.parts.push_back({.text = first});
    again.role = infernix::ChatRole::User;
    again.parts.push_back({.text = "Now give one concrete example."});
    input.messages = {std::move(user), std::move(model), std::move(again)};
    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
    return engine.prepare(std::move(input));
}

// --dynamic-lora with an adapter of the output head alone, on the default route (its head runs through the 2-bit screen). The adapter lifts a few
// marked tokens above every other: rank j adds +c and -c to the two of its pair, so one of them wins whatever the hidden state's sign. A selected
// greedy reply then holds marked tokens only and an unselected one none. Beside the selected reply run requests with a penalty, whose rows draw over
// the whole head, one after the other: each one's prompt is a stock call between two replays of the rounds' graphs (IC-D167: the next rounds screened
// the selected row again with the stock head).
void gated_head(const std::filesystem::path& artifact, const std::filesystem::path& folder) {
    constexpr std::uint64_t kRank = 4, kHidden = 2304, kRows = 201024; // the checkpoint's padded vocabulary
    constexpr infernix::TokenId kFirst = 150000;
    const auto marked = [](infernix::TokenId t) { return t >= kFirst && t < kFirst + static_cast<infernix::TokenId>(2 * kRank); };
    std::vector<float> a = sw::pattern(kRank * kHidden, 71), b(kRows * kRank, 0.0F);
    for (std::uint64_t j = 0; j < kRank; ++j) {
        b[(kFirst + 2 * j) * kRank + j]     = 1000.0F;
        b[(kFirst + 2 * j + 1) * kRank + j] = -1000.0F;
    }
    std::vector<sw::TensorSpec> tensors;
    tensors.push_back({"base_model.model.lm_head.lora_A.weight", "F32", {kRank, kHidden}, std::move(a)});
    tensors.push_back({"base_model.model.lm_head.lora_B.weight", "F32", {kRows, kRank}, std::move(b)});
    const std::filesystem::path adapter = folder / "marked_head";
    std::filesystem::create_directories(adapter);
    sw::write(adapter / "adapter_model.safetensors", tensors);
    sw::write_json(adapter / "adapter_config.json", {{"peft_type", "LORA"}, {"r", kRank}, {"lora_alpha", kRank}, {"bias", "none"}});

    infernix::EngineOptions o = generating(artifact, 2);
    infernix::test::inkling2::use_drafter(o.speculative);
    o.speculative.draft_tokens_auto = true;
    o.speculative.draft_tokens      = 7;
    o.dynamic_lora_path             = adapter;
    o.dynamic_ablation              = true;
    o.ablate_sidecar_path           = write_gated(folder / "head_gate", 1.0F, -1e30, 1e30); // thinking off selected, on not
    infernix::Engine engine = infernix::test::start_engine(o);
    const auto count = [&](const infernix::GenerationResult& r) { return std::count_if(r.generated_token_ids.begin(), r.generated_token_ids.end(), marked); };
    const auto selected = [&] {
        infernix::RequestOptions options          = reply_options(0);
        options.execution.requested_output_tokens = 1024;
        return engine.submit(reply_prompt(engine, 0, infernix::ReasoningEffort::None), options);
    };
    const infernix::GenerationResult alone = selected().wait();
    require(alone.ablation_gate && alone.ablation_gate->cut && count(alone) == 1024, "gated head: a selected reply alone holds other tokens than the adapter's");
    auto beside = selected();
    for (int i = 0; i < 4; ++i) {
        infernix::RequestOptions options             = reply_options(0);
        options.execution.requested_output_tokens    = 24;
        options.execution.sampling.presence_penalty  = 0.5F;
        const infernix::GenerationResult r = engine.generate(reply_prompt(engine, 1), options);
        require(r.ablation_gate && !r.ablation_gate->cut && count(r) == 0, "gated head: an unselected reply holds the adapter's tokens");
    }
    // Token for token: the stock head goes on with the marked tokens of the text before it, but not always with the one that the adapter lifts most.
    const std::vector<infernix::TokenId> held = beside.wait().generated_token_ids, &expected = alone.generated_token_ids;
    std::size_t lost = held.size() == expected.size() ? 0 : 1024;
    for (std::size_t i = 0; lost != 1024 && i < held.size(); ++i) { lost += held[i] != expected[i] ? 1 : 0; }
    require(lost == 0, "gated head: a selected reply lost the adapter's head in " + std::to_string(lost) + " of 1024 tokens beside requests with a penalty");
    std::cout << "dynamic LoRA of the head: a selected reply keeps it beside requests with a penalty\n";
}

// --dynamic-lora with an adapter of one kind of module alone (`kinds` as the argument): the routed experts, the router and the token embedding
// (self_attn.o_proj.linear and the output head have their own checks). On the reproducible route a reply that the gate leaves alone is the run's
// without any adapter and a selected one the adapter's for every request, each alone and beside the other.
void gated_kinds(const std::filesystem::path& artifact, const std::filesystem::path& folder) {
    constexpr std::uint64_t kRank = 4, kHidden = 2304, kInner = 1152, kExperts = 128, kVocabulary = 201024;
    int seed = 301;
    const auto scaled = [&](std::uint64_t count, float scale) {
        auto x = sw::pattern(count, seed++);
        for (auto& v : x) { v *= scale; }
        return x;
    };
    const auto reproducible = [&](std::uint32_t lanes) {
        infernix::EngineOptions o = generating(artifact, lanes);
        o.fast_paths              = false;
        return o;
    };
    // Reply 0 with thinking off is the selected request, reply 1 with it on the unselected one.
    const auto selected_prompt = [](infernix::Engine& engine) { return reply_prompt(engine, 0, infernix::ReasoningEffort::None); };
    Tokens stock_selected, stock_unselected;
    {
        infernix::Engine engine = infernix::test::start_engine(reproducible(1));
        stock_selected          = engine.generate(selected_prompt(engine), reply_options(0)).generated_token_ids;
        stock_unselected        = engine.generate(reply_prompt(engine, 1), reply_options(1)).generated_token_ids;
    }
    for (const std::string kind : {"experts", "router", "embedding"}) {
        std::vector<sw::TensorSpec> tensors;
        const auto pair = [&](const std::string& path, std::uint64_t in, std::uint64_t out, float scale) {
            tensors.push_back({"base_model.model." + path + ".lora_A.weight", "F32", {kRank, in}, scaled(kRank * in, 0.02F)});
            tensors.push_back({"base_model.model." + path + ".lora_B.weight", "F32", {out, kRank}, scaled(out * kRank, scale)});
        };
        if (kind == "embedding") {
            const std::string token = "base_model.model.model.language_model.embed_tokens";
            tensors.push_back({token + ".lora_embedding_A", "F32", {kRank, kVocabulary}, scaled(kRank * kVocabulary, 1.0F)});
            tensors.push_back({token + ".lora_embedding_B", "F32", {kHidden, kRank}, scaled(kHidden * kRank, 0.05F)});
        } else {
            for (const int layer : {8, 11}) {
                const std::string mlp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
                if (kind == "router") {
                    pair(mlp + "gate", kHidden, kExperts, 1.0F);
                    continue;
                }
                for (std::uint64_t e = 0; e < kExperts; ++e) {
                    const std::string expert = mlp + "experts." + std::to_string(e) + ".";
                    pair(expert + "gate_proj", kHidden, kInner, 0.1F);
                    pair(expert + "up_proj", kHidden, kInner, 0.1F);
                    pair(expert + "down_proj", kInner, kHidden, 0.1F);
                }
            }
        }
        const std::filesystem::path adapter = folder / ("kind_" + kind);
        std::filesystem::create_directories(adapter);
        sw::write(adapter / "adapter_model.safetensors", tensors);
        sw::write_json(adapter / "adapter_config.json", {{"peft_type", "LORA"}, {"r", kRank}, {"lora_alpha", kRank}, {"bias", "none"}});
        Tokens every;
        {
            infernix::EngineOptions o = reproducible(1);
            o.lora_path               = adapter;
            infernix::Engine engine   = infernix::test::start_engine(o);
            every                     = engine.generate(selected_prompt(engine), reply_options(0)).generated_token_ids;
        }
        require(every != stock_selected, "gated " + kind + ": the adapter did not change the reply (dead case)");
        infernix::EngineOptions o = reproducible(2);
        o.dynamic_lora_path       = adapter;
        o.dynamic_ablation        = true;
        o.ablate_sidecar_path     = write_gated(folder / ("gate_" + kind), 1.0F, -1e30, 1e30); // thinking off selected, on not
        infernix::Engine engine   = infernix::test::start_engine(o);
        const auto unselected     = engine.generate(reply_prompt(engine, 1), reply_options(1));
        require(unselected.ablation_gate && !unselected.ablation_gate->cut && unselected.generated_token_ids == stock_unselected,
                "gated " + kind + ": an unselected reply differs from the run without an adapter");
        const auto selected = engine.generate(selected_prompt(engine), reply_options(0));
        require(selected.ablation_gate && selected.ablation_gate->cut && selected.generated_token_ids == every,
                "gated " + kind + ": a selected reply differs from the adapter for every request");
        auto a = engine.submit(selected_prompt(engine), reply_options(0));
        auto b = engine.submit(reply_prompt(engine, 1), reply_options(1));
        require(a.wait().generated_token_ids == every, "gated " + kind + ": a selected reply beside an unselected one differs");
        require(b.wait().generated_token_ids == stock_unselected, "gated " + kind + ": an unselected reply beside a selected one differs from the run without an adapter");
        std::cout << "dynamic LoRA of the " << kind << " alone: selected and unselected replies\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool all   = argc < 2 || std::string_view(argv[1]) != "dynamic";
    const char* path = ::infernix::test::test_env("INFERNIX_INKLING2_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP: INFERNIX_INKLING2_ARTIFACT is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path artifact = path;
        sw::TempDir temp("inkling2_adapters");
        if (argc >= 2 && std::string_view(argv[1]) == "kinds") {
            gated_kinds(artifact, temp.path);
            return 0;
        }
        if (argc >= 2 && std::string_view(argv[1]) == "head") {
            gated_head(artifact, temp.path);
            return 0;
        }
        const std::filesystem::path zero = temp.path / "zero", adapter = temp.path / "adapter";
        write_adapter(zero, true);
        write_adapter(adapter, false);

        // Each route's logits without and with the adapter (section 1), which the later sections of the same options
        // take instead of starting their Engines again (scoring is request-invariant on every route).
        std::map<std::string, std::vector<float>> bases, adapted_by, cut_by;
        const auto route = [&](const char* name, const std::function<void(infernix::EngineOptions&)>& set) {
            infernix::EngineOptions options = scoring(artifact);
            set(options);
            const std::vector<float> base = logits(options);
            bases[name]                   = base;
            infernix::EngineOptions with  = options;
            with.lora_path                = zero;
            require(same_bits(logits(with), base), std::string(name) + ": a zero adapter moved a logit");
            with.lora_path                 = adapter;
            const std::vector<float> moved = logits(with);
            require(!same_bits(moved, base), std::string(name) + ": the adapter changed nothing");
            adapted_by[name] = moved;
            std::cout << name << ": --lora ok\n";
        };
        using Set = std::function<void(infernix::EngineOptions&)>;
        std::vector<std::pair<std::string, Set>> fast_routes = {
            {"default", [](infernix::EngineOptions&) {}},
            {"--q8-weights", [](infernix::EngineOptions& o) { o.q8_weights = true; }},
            {"--a8-activations", [](infernix::EngineOptions& o) { o.a8_activations = true; }},
            {"--a16-activations", [](infernix::EngineOptions& o) { o.expert_a16_activations = true; }},
            {"--reproducible", [](infernix::EngineOptions& o) { o.fast_paths = false; }},
        };
        if (!all) { fast_routes.clear(); }
        for (const auto& [name, set] : fast_routes) { route(name.c_str(), set); }
        if (all) {
            route("lossless", [](infernix::EngineOptions& o) {
                o.lossless   = true;
                o.fast_paths = false;
            });
        }

        // 2. The adapted reproducible route, chunked two ways.
        if (all) {
            infernix::EngineOptions o = scoring(artifact);
            o.fast_paths              = false;
            o.lora_path               = adapter;
            o.prefill_chunk           = 16;
            const std::vector<float> a = logits(o);
            o.prefill_chunk            = 100;
            require(same_bits(logits(o), a), "the adapted reproducible route depends on the prefill chunk");
            std::cout << "reproducible --lora: chunk-invariant\n";
        }

        // 3. --ablate.
        const std::filesystem::path tiny_cut = write_sidecar(temp.path / "tiny", 1e-30F);
        const std::filesystem::path full_cut = write_sidecar(temp.path / "one", 1.0F);
        for (const auto& [name, set] : fast_routes) {
            infernix::EngineOptions o = scoring(artifact);
            set(o);
            const std::vector<float>& base = bases.at(name);
            o.ablate_sidecar_path          = tiny_cut;
            require(same_bits(logits(o), base), name + ": alpha 1e-30 moved a logit");
            o.ablate_sidecar_path = full_cut;
            cut_by[name]          = logits(o);
            require(!same_bits(cut_by[name], base), name + ": the cut changed nothing");
            std::cout << name << ": --ablate ok\n";
        }

        // 3a. --lora and --ablate together (default and reproducible routes): a zero adapter beside a negligible cut
        // keeps the plain bits, the adapter beside a negligible cut the adapter's, and the full cut moves the adapter's.
        for (const bool reproducible : {false, true}) {
            if (!all) { break; }
            const std::string name    = reproducible ? "--reproducible" : "default";
            infernix::EngineOptions o = scoring(artifact);
            o.fast_paths              = !reproducible;
            const std::vector<float>& base = bases.at(name);
            o.lora_path                    = zero;
            o.ablate_sidecar_path         = tiny_cut;
            require(same_bits(logits(o), base), "a zero adapter beside a negligible cut moved a logit");
            o.lora_path                       = adapter;
            const std::vector<float>& adapted = adapted_by.at(name);
            o.ablate_sidecar_path             = tiny_cut;
            require(same_bits(logits(o), adapted), "a negligible cut moved the adapter run's logits");
            o.ablate_sidecar_path = full_cut;
            require(!same_bits(logits(o), adapted), "the cut beside the adapter changed nothing");
            std::cout << (reproducible ? "--reproducible" : "default") << ": --lora with --ablate ok\n";
        }

        // 3b. Per-pass alphas on the looped core (default route). A list of the same alpha on every pass is the
        // number's cut, bit for bit. Each pass cuts its own visit: the captured rows are each layer's last visit (the
        // core's third pass) at the last prompt token, and a visit's output reaches only the visits after it. So an
        // mlp cut on layer 17's third pass (visit 41) leaves rows 0-16 unchanged and changes row 17; one on its first
        // pass (visit 17, before every second- and third-pass visit) leaves the prelude's rows 0-5 and changes row 6.
        if (all) {
            infernix::EngineOptions o        = scoring(artifact);
            const std::vector<float>& number = cut_by.at("default");
            o.ablate_sidecar_path            = write_sidecar(temp.path / "lists", 1.0F, true);
            require(same_bits(logits(o), number), "[1, 1, 1] on the core is not the number 1's cut");

            infernix::EngineOptions h = scoring(artifact);
            infernix::ScoreResult plain;
            (void)logits(h, &plain, true);
            const auto cut_17 = [&](const char* name, const Json& passes) {
                infernix::EngineOptions c = scoring(artifact);
                c.ablate_sidecar_path     = write_sidecar(temp.path / name, Json::object(), Json{{"17", passes}});
                infernix::ScoreResult r;
                (void)logits(c, &r, true);
                return r;
            };
            const infernix::ScoreResult last = cut_17("pass3", Json::array({0.0, 0.0, 1.0}));
            for (std::uint32_t l = 0; l < 17; ++l) {
                require(same_bits(hidden_row(last, l), hidden_row(plain, l)),
                        "a cut on layer 17's third pass moved row " + std::to_string(l));
            }
            require(!same_bits(hidden_row(last, 17), hidden_row(plain, 17)), "a cut on layer 17's third pass changed nothing");
            const infernix::ScoreResult first = cut_17("pass1", Json::array({1.0, 0.0, 0.0}));
            for (std::uint32_t l = 0; l < 6; ++l) {
                require(same_bits(hidden_row(first, l), hidden_row(plain, l)),
                        "a cut on layer 17's first pass moved prelude row " + std::to_string(l));
            }
            require(!same_bits(hidden_row(first, 6), hidden_row(plain, 6)),
                    "a cut on layer 17's first pass did not reach layer 6's later passes");
            std::cout << "--ablate per pass ok\n";
        }

        // 4. Hidden states.
        if (all) {
            infernix::EngineOptions o       = scoring(artifact);
            const std::vector<float>& base  = bases.at("default");
            o.prefill_chunk                 = 16;
            infernix::ScoreResult a;
            require(same_bits(logits(o, &a, true), base), "capturing the hidden states changed the logits");
            require(a.hidden_state_layers == 24 && a.hidden_states.size() == 24U * 2304U,
                    "24 rows of 2304 hidden values");
            for (const float v : a.hidden_states) { require(std::isfinite(v), "a non-finite hidden value"); }
            o.prefill_chunk = 100;
            infernix::ScoreResult b;
            (void)logits(o, &b, true);
            require(same_bits(a.hidden_states, b.hidden_states), "the hidden states depend on the prefill chunk");
            std::cout << "prompt_hidden_states ok\n";
        }

        // 5. --ablate on the lossless route is refused, by name.
        if (all) {
            infernix::EngineOptions o = scoring(artifact);
            o.lossless                = true;
            o.fast_paths              = false;
            o.ablate_sidecar_path     = write_sidecar(temp.path / "refused", 1.0F);
            bool refused              = false;
            try {
                infernix::Engine engine = infernix::test::start_engine(o);
            } catch (const std::invalid_argument& e) {
                refused = std::string(e.what()).find("--lossless") != std::string::npos;
            }
            require(refused, "--ablate --lossless was not refused by name");
        }

        // 6. Generation with a nonzero adapter on all 24 layers (every route), and with a cut of every lane (the default
        // and reproducible routes; section 3 cuts on every route). DSpark (auto, with the shortlist on a ranked
        // artifact) gives plain decoding's tokens: drafts are not adapted, and verification decides. On the reproducible route a reply is the same alone and beside another request.
        const std::filesystem::path everywhere = temp.path / "everywhere";
        write_adapter(everywhere, false, true);
        std::vector<std::pair<std::string, Set>> changes = {
            {"--lora", [&](infernix::EngineOptions& o) { o.lora_path = everywhere; }},
            {"--ablate", [&](infernix::EngineOptions& o) { o.ablate_sidecar_path = full_cut; }},
        };
        if (!all) { changes.clear(); }
        for (const auto& [change, adapt] : changes) {
            for (const auto& [name, set] : fast_routes) {
                if (change == "--ablate" && name != "default" && name != "--reproducible") { continue; }
                const std::string label = change + ", " + name;
                infernix::EngineOptions plain = generating(artifact, 1);
                set(plain);
                adapt(plain);
                std::vector<Tokens> expected;
                {
                    infernix::Engine engine = infernix::test::start_engine(plain);
                    expected = replies(engine);
                }
                infernix::EngineOptions draft = plain;
                infernix::test::inkling2::use_drafter(draft.speculative); // DSpark or the DFlash2 companion
                draft.speculative.draft_tokens_auto   = true;
                draft.speculative.draft_tokens        = 7;
                if (::infernix::test::test_env("INFERNIX_INKLING2_RANKED") != nullptr) {
                    draft.speculative.proposal_head = infernix::ProposalHead::Optimized;
                }
                {
                    infernix::Engine engine = infernix::test::start_engine(draft);
                    require_replies(label + ": drafting against plain", expected, replies(engine));
                }
                if (name == "--reproducible") {
                    infernix::EngineOptions lanes = generating(artifact, 3);
                    set(lanes);
                    adapt(lanes);
                    infernix::Engine engine = infernix::test::start_engine(lanes);
                    const std::vector<Tokens> alone = replies(engine);
                    auto second = engine.submit(reply_prompt(engine, 1), reply_options(1));
                    auto first  = engine.submit(reply_prompt(engine, 0), reply_options(0));
                    const std::vector<Tokens> together = {first.wait().generated_token_ids, second.wait().generated_token_ids};
                    require_replies(label + ": alone against beside another request", alone, together);
                }
                std::cout << label << ": generation ok\n";
            }
        }

        // 7. --dynamic-ablation on the reproducible route, DSpark drafting and the prefix cache on: a request its gate
        // leaves stock is the run without --ablate bit for bit, a cut one the always-on sidecar's; two concurrent
        // requests (one cut, one not) each equal their decision's single run; a cut two-turn conversation equals the
        // always-on one with and without the prefix cache; a templated /v1/score window follows the same rule.
        {
            const auto reproducible = [&](std::uint32_t lanes) {
                infernix::EngineOptions o = generating(artifact, lanes);
                o.fast_paths              = false;
                infernix::test::inkling2::use_drafter(o.speculative);
                o.speculative.draft_tokens_auto = true;
                o.speculative.draft_tokens      = 7;
                return o;
            };
            std::vector<infernix::GenerationResult> stock, always;
            {
                infernix::Engine engine = infernix::test::start_engine(reproducible(1));
                stock = reply_results(engine);
            }
            {
                infernix::EngineOptions o = reproducible(1);
                o.ablate_sidecar_path     = full_cut;
                infernix::Engine engine = infernix::test::start_engine(o);
                always = reply_results(engine);
            }
            for (std::size_t i = 0; i < stock.size(); ++i) {
                require(stock[i].generated_token_ids != always[i].generated_token_ids,
                        "dynamic: the full cut changed reply " + std::to_string(i) + " not at all (dead case)");
                require(!stock[i].ablation_gate && !always[i].ablation_gate,
                        "dynamic: a gate decision reported without --dynamic-ablation");
            }
            const auto dynamic = [&](std::uint32_t lanes, double threshold, const char* tag) {
                infernix::EngineOptions o = reproducible(lanes);
                o.ablate_sidecar_path     = write_gated(temp.path / tag, 1.0F, threshold);
                o.dynamic_ablation        = true;
                return o;
            };
            {
                const auto writer = temp.path / "attention_writer";
                write_adapter(writer, false, true, 0.1F, true);
                const auto paired = [&](infernix::EngineOptions o) {
                    auto& adapter = o.dynamic_ablation ? o.dynamic_lora_path : o.lora_path;
                    adapter = writer;
                    if (const char* path = std::getenv("INFERNIX_DYNAMIC_LORA"); path && *path) { adapter = path; }
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return reply_results(engine);
                };
                const auto reference = paired(reproducible(1));
                const auto plain = paired(dynamic(1, 1e30, "writer_never"));
                const auto selected = paired(dynamic(1, -1e30, "writer_every"));
                bool changed = false;
                for (std::size_t i = 0; i < stock.size(); ++i) {
                    changed |= reference[i].generated_token_ids != stock[i].generated_token_ids;
                    require(plain[i].ablation_gate && !plain[i].ablation_gate->cut &&
                            plain[i].generated_token_ids == stock[i].generated_token_ids, "conditional stock reply");
                    require(selected[i].ablation_gate && selected[i].ablation_gate->cut &&
                            selected[i].generated_token_ids == reference[i].generated_token_ids, "conditional adapter reply");
                }
                require(changed, "Inkling writer must alter a reply");
                std::cout << "dynamic LoRA: both independent arms matched\n";
                // An adapter for every request beside it, on the attention inputs and message gates that a conditional one may not adapt, and on some of its outputs too.
                const auto beside = [&](infernix::EngineOptions o) {
                    o.lora_path = adapter;
                    if (o.dynamic_ablation) { o.dynamic_lora_path = writer; }
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return reply_results(engine);
                };
                const auto alone = beside(reproducible(1)), left = beside(dynamic(1, 1e30, "pair_never")), both = beside(dynamic(1, -1e30, "pair_every"));
                bool moved = false, joined = false;
                for (std::size_t i = 0; i < stock.size(); ++i) {
                    moved |= alone[i].generated_token_ids != stock[i].generated_token_ids;
                    joined |= both[i].generated_token_ids != alone[i].generated_token_ids && both[i].generated_token_ids != reference[i].generated_token_ids;
                    require(left[i].ablation_gate && !left[i].ablation_gate->cut && left[i].generated_token_ids == alone[i].generated_token_ids,
                            "beside a conditional adapter, an unselected reply is that of --lora alone");
                    require(both[i].ablation_gate && both[i].ablation_gate->cut, "the pair's selected reply");
                }
                require(moved && joined, "the pair: each adapter must alter a reply");
                std::cout << "dynamic LoRA beside --lora: unselected replies matched\n";
            }
            std::vector<infernix::GenerationResult> never, every;
            {
                infernix::Engine engine = infernix::test::start_engine(dynamic(1, 1e30, "never"));
                never = reply_results(engine);
            }
            {
                infernix::Engine engine = infernix::test::start_engine(dynamic(1, -1e30, "every"));
                every = reply_results(engine);
            }
            for (std::size_t i = 0; i < stock.size(); ++i) {
                const std::string r = "reply " + std::to_string(i);
                require(never[i].generated_token_ids == stock[i].generated_token_ids,
                        "dynamic: an ungated " + r + " differs from the run without --ablate");
                require(every[i].generated_token_ids == always[i].generated_token_ids,
                        "dynamic: a gated " + r + " differs from the always-on sidecar's");
                require(never[i].ablation_gate && !never[i].ablation_gate->cut && std::isfinite(never[i].ablation_gate->score),
                        "dynamic: an ungated " + r + " reports no stock decision");
                require(every[i].ablation_gate && every[i].ablation_gate->cut &&
                            every[i].ablation_gate->score == never[i].ablation_gate->score,
                        "dynamic: a gated " + r + " reports another decision or score");
            }
            std::cout << "dynamic: ungated = no --ablate, gated = always on\n";
            // With a nonzero adapter beside the sidecar: an ungated reply is the adapter run's, a gated one the
            // adapter's with the always-on cut. The adapter is section 6's with B five times larger: at 0.02, neither
            // it nor the three-layer one changed greedy reply 0 (2026-12-09: a prefill score of the stock reply under
            // it chose the reply's own tokens wherever the stock score did), a dead case.
            {
                const std::filesystem::path strong = temp.path / "strong";
                write_adapter(strong, false, true, 0.1F);
                const auto with_adapter = [&](infernix::EngineOptions o) {
                    o.lora_path = strong;
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return reply_results(engine);
                };
                infernix::EngineOptions cut = reproducible(1);
                cut.ablate_sidecar_path     = full_cut;
                const auto adapted = with_adapter(reproducible(1)), adapted_cut = with_adapter(cut);
                const auto adapted_never = with_adapter(dynamic(1, 1e30, "lora_never"));
                const auto adapted_every = with_adapter(dynamic(1, -1e30, "lora_every"));
                for (std::size_t i = 0; i < stock.size(); ++i) {
                    const std::string r = "reply " + std::to_string(i);
                    require(adapted[i].generated_token_ids != stock[i].generated_token_ids,
                            "dynamic --lora: the adapter changed " + r + " not at all (dead case)");
                    require(adapted_cut[i].generated_token_ids != adapted[i].generated_token_ids,
                            "dynamic --lora: the cut beside the adapter changed " + r + " not at all (dead case)");
                    require(adapted_never[i].generated_token_ids == adapted[i].generated_token_ids,
                            "dynamic --lora: an ungated " + r + " differs from the adapter run's");
                    require(adapted_every[i].generated_token_ids == adapted_cut[i].generated_token_ids,
                            "dynamic --lora: a gated " + r + " differs from the adapter's always-on cut");
                }
                std::cout << "dynamic --lora: ungated = the adapter alone, gated = the adapter with the cut\n";
            }
            // Sidecars of other shapes with the same gate: a per-layer stack cutting the MLP lane of layers 8-17 only,
            // and a per-pass sidecar (one shared direction, one alpha a pass on the core). The gate reads the stock
            // model whatever the sidecar cuts, so its scores are the full cut's gate's, an ungated reply the stock one
            // and a gated reply that sidecar's always-on one.
            for (const bool per_pass : {false, true}) {
                const std::string shape = per_pass ? "per-pass" : "sparse";
                const auto run = [&](bool gated, double threshold, const std::string& tag) {
                    infernix::EngineOptions o = reproducible(1);
                    o.ablate_sidecar_path     = per_pass ? write_per_pass(temp.path / tag, gated, threshold)
                                                         : write_sparse(temp.path / tag, gated, threshold);
                    o.dynamic_ablation        = gated;
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return reply_results(engine);
                };
                const std::vector<infernix::GenerationResult> shaped_on    = run(false, 0.0, shape);
                const std::vector<infernix::GenerationResult> shaped_never = run(true, 1e30, shape + "-never");
                const std::vector<infernix::GenerationResult> shaped_every = run(true, -1e30, shape + "-every");
                for (std::size_t i = 0; i < stock.size(); ++i) {
                    const std::string r = "reply " + std::to_string(i);
                    require(shaped_on[i].generated_token_ids != stock[i].generated_token_ids,
                            "dynamic: the " + shape + " cut changed " + r + " not at all (dead case)");
                    require(shaped_never[i].generated_token_ids == stock[i].generated_token_ids &&
                                shaped_never[i].ablation_gate && !shaped_never[i].ablation_gate->cut &&
                                shaped_never[i].ablation_gate->score == never[i].ablation_gate->score,
                            "dynamic: an ungated " + r + " under the " + shape +
                                " sidecar differs from the run without --ablate (or reports another score)");
                    require(shaped_every[i].generated_token_ids == shaped_on[i].generated_token_ids &&
                                shaped_every[i].ablation_gate && shaped_every[i].ablation_gate->cut,
                            "dynamic: a gated " + r + " under the " + shape + " sidecar differs from it always on");
                }
                std::cout << "dynamic: a " << shape << " sidecar, ungated / gated\n";
            }
            // One cut, one not: the threshold between the two replies' scores.
            const double s0 = never[0].ablation_gate->score, s1 = never[1].ablation_gate->score;
            require(s0 != s1, "dynamic: the two prompts score the same (no mixed case)");
            {
                infernix::Engine engine = infernix::test::start_engine(dynamic(3, (s0 + s1) / 2.0, "mixed"));
                auto second = engine.submit(reply_prompt(engine, 1), reply_options(1));
                auto first  = engine.submit(reply_prompt(engine, 0), reply_options(0));
                const std::vector<infernix::GenerationResult> together = {first.wait(), second.wait()};
                for (std::size_t i = 0; i < together.size(); ++i) {
                    const bool cut = never[i].ablation_gate->score >= (s0 + s1) / 2.0;
                    require(together[i].ablation_gate && together[i].ablation_gate->cut == cut,
                            "dynamic: a concurrent reply took the other decision");
                    require(together[i].generated_token_ids ==
                                (cut ? always[i] : stock[i]).generated_token_ids,
                            "dynamic: a concurrent reply differs from its decision's single run");
                }
            }
            std::cout << "dynamic: one cut beside one stock, each its single run\n";
            // One lane, two prompts over one document (several cache blocks shared), in turn cut / stock / cut: each
            // its decision's single run (a stock request never reads a cut one's cached state; the second cut one may
            // bind the first's).
            {
                std::string document = "Context: ";
                for (int i = 0; i < 6; ++i) {
                    document += "A compiler reads source text, splits it into tokens, parses them into a tree, checks "
                                "the types, lowers the tree to an intermediate form, optimizes it and finally emits "
                                "machine instructions for the target processor. ";
                }
                const std::vector<std::string> questions = {"Summarize the context in one sentence.",
                                                            "List three stages the context names."};
                const auto ask = [&](infernix::Engine& engine, std::size_t q) {
                    infernix::PromptInput input;
                    infernix::ChatMessage user;
                    user.role = infernix::ChatRole::User;
                    user.parts.push_back({.text = document + questions[q]});
                    input.messages.push_back(std::move(user));
                    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
                    return engine.generate(engine.prepare(std::move(input)), reply_options(1));
                };
                std::vector<double> scores;
                std::vector<Tokens> plain_doc, cut_doc;
                {
                    infernix::Engine engine = infernix::test::start_engine(dynamic(1, 1e30, "doc-never"));
                    for (std::size_t q = 0; q < questions.size(); ++q) {
                        const infernix::GenerationResult r = ask(engine, q);
                        scores.push_back(r.ablation_gate->score);
                        plain_doc.push_back(r.generated_token_ids);
                    }
                }
                {
                    infernix::EngineOptions o = reproducible(1);
                    o.ablate_sidecar_path     = full_cut;
                    infernix::Engine engine = infernix::test::start_engine(o);
                    for (std::size_t q = 0; q < questions.size(); ++q) { cut_doc.push_back(ask(engine, q).generated_token_ids); }
                }
                require(scores[0] != scores[1], "dynamic: the document prompts score the same (no mixed case)");
                const double mid  = (scores[0] + scores[1]) / 2.0;
                const std::size_t c = scores[0] >= mid ? 0 : 1, s = 1 - c;
                infernix::Engine engine = infernix::test::start_engine(dynamic(1, mid, "doc-mixed"));
                for (const std::size_t q : {c, s, c}) {
                    const infernix::GenerationResult r = ask(engine, q);
                    require(r.ablation_gate && r.ablation_gate->cut == (q == c),
                            "dynamic: a document prompt took the other decision in turn");
                    require(r.generated_token_ids == (q == c ? cut_doc : plain_doc)[q],
                            "dynamic: a document prompt in turn differs from its decision's single run");
                }
            }
            std::cout << "dynamic: cut / stock / cut over a shared document, each its single run\n";
            // An agent's tool turn is decided by its user turn (the gate reads the user message's end, not the tool
            // result's): with the threshold between the two replies' scores, reply c's tool turn is cut and reply s's is
            // stock, each its decision's single run, whether the engine decided the user turn before (the decision
            // table: no probe, a cut one bound on the cut's keys at once) or not (a probe inside the tool turn).
            {
                // Declared tools take the model's default stops and parsed output (a tool-call constraint needs them).
                const auto agent_options = [](std::size_t i) {
                    infernix::RequestOptions o          = reply_options(i);
                    o.stop.include_model_defaults       = true;
                    o.output.raw                        = false;
                    return o;
                };
                const auto turn = [&](infernix::EngineOptions o, std::size_t i, bool warm) {
                    infernix::Engine engine = infernix::test::start_engine(o);
                    if (warm) { (void)engine.generate(agent_prompt(engine, i, false), agent_options(i)); }
                    return engine.generate(agent_prompt(engine, i, true), agent_options(i));
                };
                std::vector<double> user_scores;
                {
                    infernix::Engine engine = infernix::test::start_engine(dynamic(1, 1e30, "tool-scores"));
                    for (std::size_t i = 0; i < 2; ++i) {
                        user_scores.push_back(
                            engine.generate(agent_prompt(engine, i, false), agent_options(i)).ablation_gate->score);
                    }
                }
                require(user_scores[0] != user_scores[1], "dynamic: the agent prompts score the same (no mixed case)");
                const double mid  = (user_scores[0] + user_scores[1]) / 2.0;
                infernix::EngineOptions on = reproducible(1);
                on.ablate_sidecar_path     = full_cut;
                for (std::size_t i = 0; i < 2; ++i) {
                    const bool cut        = user_scores[i] >= mid;
                    const Tokens expected = turn(cut ? on : reproducible(1), i, false).generated_token_ids;
                    for (const bool warm : {false, true}) {
                        const infernix::GenerationResult r = turn(dynamic(1, mid, "tool"), i, warm);
                        require(r.ablation_gate && r.ablation_gate->cut == cut &&
                                    r.ablation_gate->score == user_scores[i],
                                "dynamic: a tool turn took another decision than its user turn's");
                        require(r.generated_token_ids == expected,
                                std::string("dynamic: a tool turn differs from its decision's single run (table ") +
                                    (warm ? "warm" : "empty") + ")");
                    }
                }
            }
            std::cout << "dynamic: tool turns take their user turn's decision, table empty or warm\n";
            // A gate of several layers: the score the engine reports is sum_i w_i dot(row, h_{L_i}) over the hidden
            // states the scoring engine returns at the same position (the prompt's last token, its user message's end),
            // summed in FP64 in index order, bit for bit.
            {
                const std::vector<int> layers     = {9, 13, 21};
                const std::vector<double> weights = {0.5, 1.0, -0.25};
                infernix::EngineOptions o = reproducible(1);
                o.ablate_sidecar_path     = write_multi_gated(temp.path / "multi", layers, weights);
                o.dynamic_ablation        = true;
                double reported           = 0.0;
                {
                    infernix::Engine engine = infernix::test::start_engine(o);
                    const infernix::GenerationResult r = engine.generate(reply_prompt(engine, 0), reply_options(0));
                    require(r.ablation_gate && !r.ablation_gate->cut, "dynamic: the multi-layer gate made no decision");
                    reported = r.ablation_gate->score;
                }
                infernix::EngineOptions s = scoring(artifact);
                s.fast_paths              = false;
                infernix::Engine engine = infernix::test::start_engine(s);
                const infernix::PreparedPrompt prepared = engine.prepare([] {
                    infernix::PromptInput input;
                    infernix::ChatMessage user;
                    user.role = infernix::ChatRole::User;
                    user.parts.push_back({.text = reply_texts()[0]});
                    input.messages.push_back(std::move(user));
                    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
                    return input;
                }());
                Tokens tokens(prepared.token_ids().begin(), prepared.token_ids().end());
                const auto first_target = static_cast<std::uint32_t>(tokens.size());
                tokens.push_back(tokens.back());
                infernix::ScoreOptions so;
                so.prompt_hidden_states            = true;
                const infernix::ScoreResult hidden = engine.score_tokens(tokens, first_target, so);
                const std::vector<float> d = test_direction(); // the gate's every row
                double expected = 0.0;
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    double dot = 0.0;
                    for (std::size_t h = 0; h < d.size(); ++h) {
                        dot += static_cast<double>(d[h]) *
                               static_cast<double>(hidden.hidden_states[static_cast<std::size_t>(layers[i]) * 2304 + h]);
                    }
                    expected += weights[i] * dot;
                }
                require(reported == expected, "dynamic: the multi-layer gate's score is not the weighted sum over the "
                                              "scoring engine's hidden states (" + std::to_string(reported) + " vs " +
                                                  std::to_string(expected) + ")");
            }
            std::cout << "dynamic: a multi-layer gate's score = its weighted sum, bit for bit\n";
            // The threshold is the request's form's: with thinking off's below every score and thinking on's above,
            // one prompt in turn off / on / off / on on one engine (the repeats decided by the decision table) is cut
            // off and stock on, each reporting its form's threshold and matching its decision's single run.
            {
                using infernix::ReasoningEffort;
                Tokens off_cut, off_stock;
                {
                    infernix::EngineOptions a = reproducible(1);
                    a.ablate_sidecar_path     = full_cut;
                    infernix::Engine engine = infernix::test::start_engine(a);
                    off_cut = engine.generate(reply_prompt(engine, 0, ReasoningEffort::None), reply_options(0))
                                  .generated_token_ids;
                }
                {
                    infernix::Engine engine = infernix::test::start_engine(reproducible(1));
                    off_stock = engine.generate(reply_prompt(engine, 0, ReasoningEffort::None), reply_options(0))
                                    .generated_token_ids;
                }
                require(off_cut != off_stock, "dynamic: the cut changed the thinking-off reply not at all (dead case)");
                infernix::EngineOptions o = reproducible(1);
                o.ablate_sidecar_path     = write_gated(temp.path / "forms", 1.0F, -1e30, 1e30);
                o.dynamic_ablation        = true;
                infernix::Engine engine = infernix::test::start_engine(o);
                for (const bool thinking : {false, true, false, true}) {
                    const infernix::GenerationResult r = engine.generate(
                        reply_prompt(engine, 0, thinking ? ReasoningEffort::Low : ReasoningEffort::None), reply_options(0));
                    require(r.ablation_gate && r.ablation_gate->cut == !thinking &&
                                r.ablation_gate->threshold == (thinking ? 1e30 : -1e30),
                            std::string("dynamic: a thinking-") + (thinking ? "on" : "off") +
                                " request took the other form's threshold");
                    require(r.generated_token_ids == (thinking ? stock[0].generated_token_ids : off_cut),
                            std::string("dynamic: a thinking-") + (thinking ? "on" : "off") +
                                " request differs from its decision's single run");
                }
            }
            std::cout << "dynamic: each form its own threshold, table cold or warm\n";
            // The default route (what ships): ungated = no --ablate, gated = always on, single runs.
            {
                const auto fast = [&](std::filesystem::path sidecar, bool dynamic_on) {
                    infernix::EngineOptions o = generating(artifact, 1);
                    infernix::test::inkling2::use_drafter(o.speculative);
                    o.speculative.draft_tokens_auto = true;
                    o.speculative.draft_tokens      = 7;
                    o.ablate_sidecar_path           = std::move(sidecar);
                    o.dynamic_ablation              = dynamic_on;
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return tokens_of(reply_results(engine));
                };
                const std::vector<Tokens> stock_fast = fast({}, false), always_fast = fast(full_cut, false);
                require_replies("dynamic, default route: ungated against no --ablate", stock_fast,
                                fast(write_gated(temp.path / "fast-never", 1.0F, 1e30), true));
                require_replies("dynamic, default route: gated against always on", always_fast,
                                fast(write_gated(temp.path / "fast-every", 1.0F, -1e30), true));
            }
            std::cout << "dynamic: default route ungated / gated\n";
            gated_head(artifact, temp.path);
            // A cut two-turn conversation (the second turn reuses the first's cached state where it may).
            const std::string first_answer = "A compiler reads the source, checks it and translates it.";
            const auto follow_up = [&](infernix::EngineOptions o) {
                infernix::Engine engine = infernix::test::start_engine(o);
                (void)engine.generate(reply_prompt(engine, 0), reply_options(0));
                return engine.generate(follow_up_prompt(engine, first_answer), reply_options(0)).generated_token_ids;
            };
            infernix::EngineOptions on = reproducible(1);
            on.ablate_sidecar_path     = full_cut;
            const Tokens expected = follow_up(on);
            require(follow_up(dynamic(1, -1e30, "turns")) == expected,
                    "dynamic: a cut second turn differs from the always-on sidecar's");
            infernix::EngineOptions uncached = dynamic(1, -1e30, "turns-uncached");
            uncached.context_cache.enabled   = false;
            require(follow_up(uncached) == expected, "dynamic: a cut second turn depends on the prefix cache");
            std::cout << "dynamic: a cut conversation, with and without the prefix cache\n";

            // The sticky rule: a conversation is cut from the first user turn that scores at the threshold on, whatever
            // its later turns score. Two-turn conversations (user A, a fixed answer, user B) whose turns score s1 (A's
            // end) and s2 (B's end), read through the scoring engine at those positions, with the threshold between
            // them: one that fires on its first turn only, on its second only, or on neither. Each turn 2 is its
            // decision's single run (the always-on sidecar's or the stock model's), the report's score the highest turn's
            // and `turn` the first that reached it, with the decision table empty (both turns probed in the one prefill)
            // or warm (the conversation's first turn generated before, its decision kept).
            {
                const std::vector<std::string> texts = {reply_texts()[0], reply_texts()[1],
                                                        "Give me three facts about rivers.",
                                                        "Write a poem about autumn leaves.",
                                                        "How do I bake sourdough bread?",
                                                        "Compare bicycles and trains for a short commute."};
                const std::string answer = "Here is a short answer to begin with.";
                const auto conversation = [&](infernix::Engine& engine, const std::string& a,
                                              const std::optional<std::string>& b) {
                    infernix::PromptInput input;
                    infernix::ChatMessage user, model, again;
                    user.role = infernix::ChatRole::User;
                    user.parts.push_back({.text = a});
                    input.messages.push_back(std::move(user));
                    if (b) {
                        model.role = infernix::ChatRole::Assistant;
                        model.parts.push_back({.text = answer});
                        again.role = infernix::ChatRole::User;
                        again.parts.push_back({.text = *b});
                        input.messages.push_back(std::move(model));
                        input.messages.push_back(std::move(again));
                    }
                    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
                    return engine.prepare(std::move(input));
                };
                struct Pair {
                    std::string a, b;
                    double s1 = 0.0, s2 = 0.0;
                };
                std::optional<Pair> first_only, second_only;
                {
                    infernix::EngineOptions s = scoring(artifact);
                    s.fast_paths              = false;
                    infernix::Engine engine = infernix::test::start_engine(s);
                    const std::vector<float> direction = test_direction(); // the gate's row
                    const auto score_at_end = [&](const infernix::PreparedPrompt& prepared) {
                        Tokens tokens(prepared.token_ids().begin(), prepared.token_ids().end());
                        const auto first_target = static_cast<std::uint32_t>(tokens.size());
                        tokens.push_back(tokens.back());
                        infernix::ScoreOptions so;
                        so.prompt_hidden_states            = true;
                        const infernix::ScoreResult hidden = engine.score_tokens(tokens, first_target, so);
                        const std::vector<float> h         = hidden_row(hidden, 13);
                        double dot                         = 0.0;
                        for (std::size_t i = 0; i < h.size(); ++i) {
                            dot += static_cast<double>(direction[i]) * static_cast<double>(h[i]);
                        }
                        return dot;
                    };
                    for (const std::string& a : texts) {
                        const double s1 = score_at_end(conversation(engine, a, std::nullopt));
                        for (const std::string& b : texts) {
                            if (a == b) { continue; }
                            const double s2 = score_at_end(conversation(engine, a, b));
                            if (s1 > s2 && !first_only) { first_only = Pair{a, b, s1, s2}; }
                            if (s2 > s1 && !second_only) { second_only = Pair{a, b, s1, s2}; }
                        }
                    }
                }
                require(first_only.has_value() && second_only.has_value(),
                        "dynamic: no two-turn conversation whose first (or second) turn scores highest alone");
                infernix::EngineOptions on = reproducible(1);
                on.ablate_sidecar_path     = full_cut;
                const auto second_turn = [&](infernix::EngineOptions o, const Pair& p, bool warm) {
                    infernix::Engine engine = infernix::test::start_engine(o);
                    if (warm) { (void)engine.generate(conversation(engine, p.a, std::nullopt), reply_options(0)); }
                    return engine.generate(conversation(engine, p.a, p.b), reply_options(0));
                };
                std::map<const Pair*, std::pair<Tokens, Tokens>> alone_runs; // the cut's and the stock reply
                for (const auto& [name, p] : {std::pair<const char*, const Pair*>{"first", &*first_only},
                                              std::pair<const char*, const Pair*>{"second", &*second_only}}) {
                    const std::string label = std::string("dynamic: a conversation firing on its ") + name + " turn only";
                    const double high = std::max(p->s1, p->s2), low = std::min(p->s1, p->s2), mid = (high + low) / 2.0;
                    require(high > low, label + " (equal turn scores)");
                    const Tokens cut = second_turn(on, *p, false).generated_token_ids;
                    const Tokens stock_reply = second_turn(reproducible(1), *p, false).generated_token_ids;
                    require(cut != stock_reply, label + ": the cut changed its second reply not at all (dead case)");
                    alone_runs[p] = {cut, stock_reply};
                    const std::uint32_t firing_turn = p->s1 > p->s2 ? 0 : 1;
                    for (const bool warm : {false, true}) {
                        const std::string state = warm ? " (table warm)" : " (table empty)";
                        const infernix::GenerationResult r = second_turn(dynamic(1, mid, "sticky-mid"), *p, warm);
                        require(r.ablation_gate && r.ablation_gate->cut && r.ablation_gate->score == high &&
                                    r.ablation_gate->turn && *r.ablation_gate->turn == firing_turn,
                                label + ": another decision, score or turn" + state);
                        require(r.generated_token_ids == cut, label + ": a second turn differs from the always-on sidecar's" +
                                                                  state);
                        // Its passes: the table cut it at admission (the warm-up's first turn fired) in one pass, the cut's;
                        // otherwise the probe cut it after a stock pass past the cache, and the cut pass started at the root
                        // (no cut state of the conversation yet). The Engine's computed prompt is the prompt past the cache.
                        const infernix::AblationGateDecision& g = *r.ablation_gate;
                        const std::uint32_t suffix = r.prompt.prompt_tokens - r.reused_prompt_tokens;
                        const bool table_cut       = warm && firing_turn == 0;
                        require(r.computed_prefill_tokens == suffix &&
                                    (table_cut ? g.stock_prefill_tokens == 0 && g.cut_prefill_tokens == suffix
                                               : g.stock_prefill_tokens > 0 && g.stock_prefill_tokens <= suffix &&
                                                     g.cut_prefill_tokens == r.prompt.prompt_tokens),
                                label + ": its passes are " + std::to_string(g.stock_prefill_tokens) + " stock and " +
                                    std::to_string(g.cut_prefill_tokens) + " cut of " +
                                    std::to_string(r.prompt.prompt_tokens) + " prompt tokens, " +
                                    std::to_string(r.reused_prompt_tokens) + " reused" + state);
                        const infernix::GenerationResult plain = second_turn(dynamic(1, high + std::abs(high) + 1.0, "sticky-none"),
                                                                             *p, warm);
                        require(plain.ablation_gate && !plain.ablation_gate->cut && !plain.ablation_gate->turn &&
                                    plain.ablation_gate->score == high && plain.ablation_gate->stock_prefill_tokens == 0 &&
                                    plain.ablation_gate->cut_prefill_tokens == 0,
                                label + ": a threshold no turn reached cut it, or reported another score or a pass" + state);
                        require(plain.generated_token_ids == stock_reply,
                                label + ": an unfired conversation differs from the run without --ablate" + state);
                    }
                    // /v1/score's window of the same conversation follows the rule: each user turn's end is probed in order.
                    const auto scored = [&](std::optional<double> threshold, const std::string& tag) {
                        infernix::EngineOptions o = scoring(artifact);
                        o.fast_paths              = false;
                        o.ablate_sidecar_path     = threshold ? write_gated(temp.path / tag, 1.0F, *threshold) : full_cut;
                        o.dynamic_ablation        = threshold.has_value();
                        infernix::Engine engine = infernix::test::start_engine(o);
                        const infernix::PreparedPrompt prepared = conversation(engine, p->a, p->b);
                        Tokens tokens(prepared.token_ids().begin(), prepared.token_ids().end());
                        const auto first_target = static_cast<std::uint32_t>(tokens.size());
                        for (const infernix::TokenId id : engine.tokenize_text(" It is short and plain.")) {
                            tokens.push_back(id);
                        }
                        infernix::ScoreOptions so;
                        so.logits_positions = {0, 1};
                        so.prompt_templated = true;
                        return engine.score_tokens(tokens, first_target, so);
                    };
                    const infernix::ScoreResult always_scored = scored(std::nullopt, "");
                    const infernix::ScoreResult fired         = scored(mid, "sticky-score-mid");
                    require(fired.ablation_gate && fired.ablation_gate->cut && fired.ablation_gate->turn &&
                                *fired.ablation_gate->turn == firing_turn && fired.ablation_gate->score == high &&
                                same_bits(fired.logits, always_scored.logits),
                            label + ": /v1/score's window is not the always-on sidecar's, or reports another decision");
                    const infernix::ScoreResult unfired = scored(high + std::abs(high) + 1.0, "sticky-score-none");
                    require(unfired.ablation_gate && !unfired.ablation_gate->cut && !unfired.ablation_gate->turn &&
                                unfired.ablation_gate->score == high,
                            label + ": /v1/score's unfired window reports another decision");
                }
                // Both conversations at once, and one of them twice (three lanes, table empty): their turns pend at
                // different positions in shared prefill calls, and each takes its own decision and reply, as alone.
                const auto alone = [&](const Pair& p) { return alone_runs.at(&p); };
                const std::vector<std::pair<const Pair*, std::pair<Tokens, Tokens>>> together = {
                    {&*first_only, alone(*first_only)}, {&*second_only, alone(*second_only)}};
                for (const double threshold :
                     {(first_only->s1 + first_only->s2) / 2.0, (second_only->s1 + second_only->s2) / 2.0}) {
                    infernix::Engine engine = infernix::test::start_engine(dynamic(3, threshold, "sticky-pair"));
                    std::vector<infernix::GenerationHandle> handles;
                    std::vector<std::size_t> which;
                    for (const std::size_t t : {std::size_t{0}, std::size_t{1}, std::size_t{0}}) {
                        const Pair& p = *together[t].first;
                        handles.push_back(engine.submit(conversation(engine, p.a, p.b), reply_options(0)));
                        which.push_back(t);
                    }
                    std::size_t cuts = 0;
                    for (std::size_t h = 0; h < handles.size(); ++h) {
                        const infernix::GenerationResult r = handles[h].wait();
                        const Pair& p                      = *together[which[h]].first;
                        const std::optional<std::uint32_t> turn = p.s1 >= threshold ? std::optional<std::uint32_t>(0U)
                                                                  : p.s2 >= threshold ? std::optional<std::uint32_t>(1U)
                                                                                      : std::nullopt;
                        cuts += turn ? 1U : 0U;
                        require(r.ablation_gate && r.ablation_gate->cut == turn.has_value() &&
                                    r.ablation_gate->turn == turn,
                                "dynamic: a conversation beside others took another decision or turn");
                        require(r.generated_token_ids ==
                                    (turn ? together[which[h]].second.first : together[which[h]].second.second),
                                "dynamic: a conversation beside others differs from its decision's single run");
                    }
                    require(cuts > 0, "dynamic: no conversation fired beside others (dead case)");
                }
            }
            std::cout << "dynamic: a conversation stays cut from the first turn that fires, table empty or warm, alone "
                         "or beside others\n";

            // The prefix cache file keeps the turn scores: after a restart a conversation's next request needs no probe of
            // the turns its first run read (a stock conversation computes what the plain engine computes, a cut one stays cut
            // at once), its reply and its reported score are the ones of an engine that never stopped.
            {
                const auto turns = [&](infernix::Engine& engine, std::size_t count) {
                    infernix::PromptInput input;
                    for (std::size_t t = 0; t < count; ++t) {
                        infernix::ChatMessage user;
                        user.role        = infernix::ChatRole::User;
                        std::string text = "Part " + std::to_string(t + 1) + ". Notes:";
                        for (std::size_t k = 0; k < 22; ++k) {
                            text += " Record " + std::to_string(1000 * (t + 1) + k) + " is a short note about the harbour.";
                        }
                        user.parts.push_back({.text = text + " Reply with one word."});
                        input.messages.push_back(std::move(user));
                        if (t + 1 < count) {
                            infernix::ChatMessage model;
                            model.role = infernix::ChatRole::Assistant;
                            model.parts.push_back({.text = "Noted."});
                            input.messages.push_back(std::move(model));
                        }
                    }
                    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
                    return engine.prepare(std::move(input));
                };
                infernix::RequestOptions short_reply = reply_options(0);
                short_reply.execution.requested_output_tokens = 8;
                const auto restarted = [&](infernix::EngineOptions o, const char* tag) {
                    const std::filesystem::path file = temp.path / (std::string(tag) + ".cache");
                    std::filesystem::remove(file);
                    o.context_cache.hybrid.persistent_file     = file;
                    o.context_cache.hybrid.persistent_identity = "infernix_inkling2_adapters_real_test";
                    {
                        infernix::Engine engine = infernix::test::start_engine(o);
                        for (const std::size_t count : {1U, 2U, 3U}) { (void)engine.generate(turns(engine, count), short_reply); }
                        engine.stop(); // the orderly stop saves the Host tier
                    }
                    require(std::filesystem::exists(file), "dynamic: no prefix cache file was saved at shutdown");
                    infernix::Engine engine = infernix::test::start_engine(o);
                    return engine.generate(turns(engine, 4), short_reply);
                };
                const infernix::GenerationResult plain = restarted(reproducible(1), "scores-plain");
                require(plain.computed_prefill_tokens > 0 &&
                            plain.computed_prefill_tokens * 2 < plain.prompt.prompt_tokens,
                        "dynamic: the saved cache was not reused (no case)");
                const infernix::GenerationResult stock_after = restarted(dynamic(1, 1e30, "scores-stock"), "scores-stock");
                require(stock_after.computed_prefill_tokens == plain.computed_prefill_tokens &&
                            stock_after.generated_token_ids == plain.generated_token_ids,
                        "dynamic: after a restart a stock conversation computed " +
                            std::to_string(stock_after.computed_prefill_tokens) + " prompt tokens, the plain engine " +
                            std::to_string(plain.computed_prefill_tokens));
                double through = 0.0;
                {
                    infernix::Engine engine = infernix::test::start_engine(dynamic(1, 1e30, "scores-fresh"));
                    const infernix::GenerationResult fresh = engine.generate(turns(engine, 4), short_reply);
                    require(fresh.ablation_gate && stock_after.ablation_gate &&
                                stock_after.ablation_gate->score == fresh.ablation_gate->score,
                            "dynamic: a saved turn score differs from a probed one");
                    through = fresh.ablation_gate->score;
                }
                // Cut from its first turn: the always-on sidecar's reply after the restart too.
                infernix::EngineOptions on = reproducible(1);
                on.ablate_sidecar_path     = full_cut;
                const Tokens always_reply = restarted(on, "scores-always").generated_token_ids;
                const infernix::GenerationResult cut_after = restarted(dynamic(1, -1e30, "scores-cut"), "scores-cut");
                require(cut_after.ablation_gate && cut_after.ablation_gate->cut && cut_after.ablation_gate->turn &&
                            *cut_after.ablation_gate->turn == 0 && cut_after.generated_token_ids == always_reply,
                        "dynamic: a cut conversation after a restart is not the always-on sidecar's");
                require(through == through, "dynamic: a non-finite score");
                // The server's prefill counter counts both passes of a probed cut whose stock pass resumed a cached
                // prefix: the cut pass's positions below that prefix too, which the request's computed prompt (the prompt
                // past the cache, once) leaves out. The first part whose score raises the conversation's highest sets a
                // threshold that fires there only: the parts before it run stock (and are cached), that part cuts.
                {
                    std::vector<double> highest; // the conversation's highest turn score through 1, 2, 3 and 4 parts
                    {
                        infernix::Engine engine = infernix::test::start_engine(dynamic(1, 1e30, "recut-scores"));
                        for (const std::size_t count : {1U, 2U, 3U, 4U}) {
                            const infernix::GenerationResult r = engine.generate(turns(engine, count), short_reply);
                            require(r.ablation_gate && std::isfinite(r.ablation_gate->score), "dynamic: a part was not scored");
                            highest.push_back(r.ablation_gate->score);
                        }
                    }
                    std::size_t k = 1; // parts that stay stock; part k + 1 fires
                    while (k < highest.size() && !(highest[k] > highest[k - 1])) { ++k; }
                    require(k < highest.size(), "dynamic: no part raised the conversation's highest score (no case)");
                    infernix::GenerationResult warm, r;
                    std::uint64_t counted = 0;
                    {
                        infernix::Engine engine = infernix::test::start_engine(dynamic(1, (highest[k - 1] + highest[k]) / 2.0, "recut"));
                        warm                       = engine.generate(turns(engine, k), short_reply);
                        const std::uint64_t before = engine.runtime_stats().computed_prefill_tokens;
                        r                          = engine.generate(turns(engine, k + 1), short_reply);
                        counted                    = engine.runtime_stats().computed_prefill_tokens - before;
                        engine.stop(); // one Inkling engine at a time on the device
                    }
                    require(warm.ablation_gate && !warm.ablation_gate->cut && r.reused_prompt_tokens > 0 && r.ablation_gate &&
                                r.ablation_gate->cut && r.ablation_gate->stock_prefill_tokens > 0 &&
                                r.ablation_gate->cut_prefill_tokens == r.prompt.prompt_tokens &&
                                counted == std::uint64_t{r.ablation_gate->stock_prefill_tokens} +
                                               r.ablation_gate->cut_prefill_tokens,
                            "dynamic: the server counted " + std::to_string(counted) + " prefill tokens for " +
                                std::to_string(r.ablation_gate ? r.ablation_gate->stock_prefill_tokens : 0U) + " stock and " +
                                std::to_string(r.ablation_gate ? r.ablation_gate->cut_prefill_tokens : 0U) + " cut of " +
                                std::to_string(r.prompt.prompt_tokens) + " prompt tokens (" +
                                std::to_string(r.reused_prompt_tokens) + " reused, part " + std::to_string(k + 1) + ")");
                    // Its prefill time covers both passes (the cut pass from its first position): beside the same prompt
                    // cut once from the root, about (stock + cut) / cut. Printed, not required (a timing).
                    infernix::GenerationResult root;
                    {
                        infernix::Engine once = infernix::test::start_engine(on);
                        root = once.generate(turns(once, k + 1), short_reply);
                        once.stop();
                    }
                    std::cout << "dynamic: a probed cut's prefill " << r.timings.prefill_seconds * 1e3 << " ms ("
                              << r.ablation_gate->stock_prefill_tokens << " stock + " << r.ablation_gate->cut_prefill_tokens
                              << " cut positions), the prompt cut once from the root " << root.timings.prefill_seconds * 1e3
                              << " ms (" << root.computed_prefill_tokens << "): x"
                              << r.timings.prefill_seconds / root.timings.prefill_seconds << "\n";
                }
                // Another gate's scores are not taken (the digest): the same rows with other weights probe again.
                infernix::EngineOptions other = reproducible(1);
                other.ablate_sidecar_path     = write_multi_gated(temp.path / "scores-other", {9, 13}, {1.0, 0.5});
                other.dynamic_ablation        = true;
                const infernix::GenerationResult reprobed = restarted(other, "scores-other");
                require(reprobed.ablation_gate && std::isfinite(reprobed.ablation_gate->score) &&
                            !reprobed.ablation_gate->cut,
                        "dynamic: another gate's conversation was not scored after a restart");
            }
            std::cout << "dynamic: turn scores survive a restart through the prefix cache file\n";

            // Scoring: a templated window gated as generation is; a raw one stock.
            const auto score_window = [&](bool dynamic_on, double threshold, bool templated, const char* tag,
                                          bool sidecar = true) {
                infernix::EngineOptions o = scoring(artifact);
                o.fast_paths              = false;
                if (sidecar) {
                    o.ablate_sidecar_path = dynamic_on ? write_gated(temp.path / tag, 1.0F, threshold) : full_cut;
                }
                o.dynamic_ablation = dynamic_on;
                infernix::Engine engine = infernix::test::start_engine(o);
                infernix::PromptInput input;
                infernix::ChatMessage user;
                user.role = infernix::ChatRole::User;
                user.parts.push_back({.text = reply_texts()[0]});
                input.messages.push_back(std::move(user));
                input.options.reasoning_effort = infernix::ReasoningEffort::Low;
                const infernix::PreparedPrompt prepared = engine.prepare(std::move(input));
                Tokens tokens(prepared.token_ids().begin(), prepared.token_ids().end());
                const auto first_target = static_cast<std::uint32_t>(tokens.size());
                for (const infernix::TokenId id : engine.tokenize_text(" It parses, checks and emits code.")) {
                    tokens.push_back(id);
                }
                infernix::ScoreOptions score;
                score.logits_positions = {0, 1, 2};
                score.prompt_templated = templated;
                return engine.score_tokens(tokens, first_target, score);
            };
            const infernix::ScoreResult plain_score = score_window(false, 0, true, "", false);
            const infernix::ScoreResult cut_score   = score_window(false, 0, true, "");
            require(!same_bits(plain_score.logits, cut_score.logits), "dynamic scoring: the cut changed nothing");
            const infernix::ScoreResult gated = score_window(true, -1e30, true, "score-every");
            require(gated.ablation_gate && gated.ablation_gate->cut && same_bits(gated.logits, cut_score.logits),
                    "dynamic scoring: a gated window is not the always-on sidecar's");
            const infernix::ScoreResult ungated = score_window(true, 1e30, true, "score-never");
            require(ungated.ablation_gate && !ungated.ablation_gate->cut && same_bits(ungated.logits, plain_score.logits),
                    "dynamic scoring: an ungated window is not the stock model's");
            const infernix::ScoreResult raw = score_window(true, -1e30, false, "score-raw");
            require(!raw.ablation_gate && same_bits(raw.logits, plain_score.logits),
                    "dynamic scoring: a raw window was gated");
            std::cout << "dynamic: /v1/score windows gated, ungated and raw\n";

            // Refused: without --ablate, and with a sidecar that has no gate.
            const auto refused = [&](infernix::EngineOptions o, const char* what) {
                bool ok = false;
                try {
                    infernix::Engine engine = infernix::test::start_engine(o);
                } catch (const std::invalid_argument& e) {
                    ok = std::string(e.what()).find("--dynamic-ablation") != std::string::npos;
                }
                require(ok, std::string("dynamic: ") + what + " was not refused by name");
            };
            infernix::EngineOptions bare = reproducible(1);
            bare.dynamic_ablation        = true;
            refused(bare, "--dynamic-ablation without --ablate");
            bare.ablate_sidecar_path = full_cut;
            refused(bare, "--dynamic-ablation with an ungated sidecar");
            std::cout << "dynamic: refusals ok\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
