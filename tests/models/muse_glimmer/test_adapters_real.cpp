// --lora, --ablate and the scored hidden states on the real Muse Glimmer 1.5 artifact through the public Engine. On generated
// adapters over all eight projections of every layer:
//  1. a zero adapter (B = 0, A nonzero) leaves every logit's bits; a nonzero one changes them, finite;
//  2. an adapted prompt's logits do not depend on the prefill chunk (24 and 640); of an NVFP4 artifact 1 and 2 hold with
//     --a8-activations and --a16-activations too, whose MLP an adapter splits into its projections;
//  3. adapted generation gives the same tokens with the DFlash2 drafter as without it, greedy and sampled.
//     The same on --lossless, where the adapter's effect on the logits is the default route's to within a tenth of it; the design
//     reference (--reference) and BF16 logits each change the values, the reference by less than the adapter.
// On a generated sidecar:
//  4. a cut of layer 20's MLP at alpha 1 leaves the layers before it their bits and moves layer 20's output along the
//     direction alone: the difference's part across it is within BF16 rounding, its part along it is not; a cut of 1e-30 on
//     every lane leaves every bit;
//  5. with every layer cut the hidden states and logits do not depend on the prefill chunk (24 and 640), and a cut reply
//     is the same with the drafter, some of whose drafts it accepts, as without.
//
//   INFERNIX_TEST_MUSE_TARGET_ARTIFACT, INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT (skips without both)

#include "artifact/safetensors_writer.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "real_test_env.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace sw = infernix::test::safetensors_writer;
using namespace infernix;
using Tokens = std::vector<TokenId>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void write_adapter(const std::filesystem::path& dir, float b_scale) {
    struct Projection {
        const char* name;
        std::uint64_t in, out;
    };
    constexpr Projection kProjections[] = {
        {"self_attn.q_proj", 6656, 4096}, {"self_attn.k_proj", 6656, 256},  {"self_attn.v_proj", 6656, 256},
        {"self_attn.gate_proj", 6656, 4096}, {"self_attn.o_proj", 4096, 6656}, {"mlp.gate_proj", 6656, 19968},
        {"mlp.up_proj", 6656, 19968},     {"mlp.down_proj", 19968, 6656}};
    std::vector<sw::TensorSpec> tensors;
    int seed = 1;
    for (int layer = 0; layer < 52; ++layer) {
        for (const Projection& p : kProjections) {
            const std::string name = "base_model.model.model.language_model.layers." + std::to_string(layer) + "." + p.name;
            auto b                 = sw::pattern(p.out * 8, seed + 1);
            for (float& v : b) { v *= b_scale; }
            tensors.push_back({name + ".lora_A.weight", "BF16", {8, p.in}, sw::pattern(p.in * 8, seed)});
            tensors.push_back({name + ".lora_B.weight", "BF16", {p.out, 8}, std::move(b)});
            seed += 2;
        }
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 8}, {"lora_alpha", 8}, {"bias", "none"}});
}

// `layer` < 0: both lanes of every layer.
std::filesystem::path write_sidecar(const std::filesystem::path& dir, double alpha, int layer, std::vector<float>& direction) {
    direction = sw::pattern(6656, 3);
    double norm = 0;
    for (const float v : direction) { norm += static_cast<double>(v) * v; }
    for (float& v : direction) { v = static_cast<float>(v / std::sqrt(norm)); }
    nlohmann::json table = nlohmann::json::object();
    for (int l = 0; l < 52; ++l) {
        if (layer < 0 || l == layer) { table[std::to_string(l)] = alpha; }
    }
    nlohmann::json config = {{"alpha_mlp_per_layer", table}, {"generation", {{"source", "test"}}}};
    if (layer < 0) { config["alpha_attn_per_layer"] = table; }
    const auto path = dir / "cut.safetensors";
    sw::write_ablate_sidecar(path, config, direction, 6656);
    return path;
}

struct Start {
    std::filesystem::path adapter, sidecar;
    bool lossless = false, reference = false;
    LogitsDtype logits = LogitsDtype::FP32;
    int bits = 0; // 8, 16: --a8-activations, --a16-activations
};

EngineOptions base(const char* target, const Start& start, std::uint32_t context) {
    EngineOptions options;
    options.artifact_path = target;
    options.lora_path     = start.adapter;
    options.ablate_sidecar_path = start.sidecar;
    options.lossless = start.lossless;
    options.reference = start.reference;
    options.logits_dtype = start.logits;
    options.a8_activations = start.bits == 8;
    options.expert_a16_activations = start.bits == 16;
    if (start.lossless) { options.fast_paths = false; }
    options.max_context   = context;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(context);
    options.diagnostic_observer.callback = [](const Diagnostic& d) {
        if (d.level >= DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
    };
    return options;
}

struct Scored {
    std::vector<float> logits, hidden; // hidden: [layers][6656] at the last prompt token
};

Scored score(const char* target, const Start& start, std::uint32_t chunk) {
    EngineOptions options = base(target, start, 1024);
    options.purpose       = EnginePurpose::CausalScoring;
    options.prefill_chunk = chunk;
    Engine engine         = infernix::test::start_engine(options);
    Tokens ids;
    std::uint32_t state = 12345;
    for (int i = 0; i < 700; ++i) {
        state = state * 1664525U + 1013904223U;
        ids.push_back(static_cast<TokenId>(1000 + (state >> 8) % 150000));
    }
    ScoreOptions wanted;
    wanted.logits_positions     = {0, 5, 100, 399, 668};
    wanted.prompt_hidden_states = !start.lossless; // the lossless route scores logits alone
    auto result                 = engine.score_tokens(std::move(ids), 30, wanted);
    require(start.lossless || (result.hidden_state_layers == 52 && result.hidden_states.size() == 52U * 6656U), "the hidden states' shape");
    for (const auto* values : {&result.logits, &result.hidden_states}) {
        for (const float v : *values) { require(std::isfinite(v), "a non-finite value"); }
    }
    return {std::move(result.logits), std::move(result.hidden_states)};
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
bool same_bits(const Scored& a, const Scored& b) { return same_bits(a.logits, b.logits) && same_bits(a.hidden, b.hidden); }

// Whether the artifact's weights are the 8-bit ones, whose inputs have 16 bits by themselves.
bool refuses_more_bits(const char* target) {
    try {
        (void)score(target, {.bits = 16}, 640);
    } catch (const std::invalid_argument& refusal) {
        if (std::string_view(refusal.what()).find("8-bit weights take 16-bit activations") == std::string_view::npos) { throw; }
        return true;
    }
    return false;
}

// Check 4: what the cut did to layer `layer`'s output.
void cut_moves_along(const Scored& plain, const Scored& cut, int layer, const std::vector<float>& direction) {
    const std::size_t at = static_cast<std::size_t>(layer) * 6656;
    require(std::memcmp(plain.hidden.data(), cut.hidden.data(), at * 4) == 0, "the cut changed a layer before its own");
    double along = 0, rounding = 0, across = 0;
    for (std::size_t i = 0; i < 6656; ++i) { along += (static_cast<double>(cut.hidden[at + i]) - plain.hidden[at + i]) * direction[i]; }
    for (std::size_t i = 0; i < 6656; ++i) {
        const double a = plain.hidden[at + i], b = cut.hidden[at + i], rest = b - a - along * direction[i];
        across += rest * rest;
        rounding += std::ldexp(a * a + b * b, -16); // each output's own rounding, at most 2^-8 of it
    }
    require(std::sqrt(across) <= std::sqrt(rounding) && std::abs(along) > 4 * std::sqrt(rounding / 6656),
            "the cut moved layer " + std::to_string(layer) + " by " + std::to_string(along) + " along its direction and " +
                std::to_string(std::sqrt(across)) + " across it (rounding " + std::to_string(std::sqrt(rounding)) + ")");
    require(!same_bits(plain.logits, cut.logits), "the cut changed no logit");
}

std::vector<Tokens> replies(const char* target, const char* draft, const Start& start) {
    EngineOptions options = base(target, start, 2048);
    if (draft != nullptr) {
        options.speculative.backend           = SpeculativeBackend::DFlash2;
        options.speculative.draft_model       = std::string_view(draft) == target ? "" : draft; // or the artifact's own
        options.speculative.draft_tokens_auto = true;
    }
    options.context_cache.host_capacity_bytes = std::size_t{1} << 30U;
    Engine engine                             = infernix::test::start_engine(options);
    std::vector<Tokens> out;
    std::uint64_t drafted = 0, accepted = 0;
    for (int kind = 0; kind < 2; ++kind) {
        PromptInput input;
        ChatMessage user;
        user.role = ChatRole::User;
        user.parts.push_back({.text = kind == 0 ? "Explain how a compiler turns source code into machine instructions."
                                                : "Write a short story about a lighthouse keeper."});
        input.messages.push_back(std::move(user));
        RequestOptions request;
        request.execution.requested_output_tokens = 96;
        request.execution.sampling.temperature    = kind == 0 ? 0.0F : 1.0F;
        request.execution.sampling.top_k          = kind == 0 ? 0 : 20;
        request.execution.sampling.seed           = 1000;
        request.stop.include_model_defaults       = false;
        request.output.raw                        = true;
        auto result = engine.generate(engine.prepare(std::move(input)), request);
        if (draft != nullptr) { // equal replies say something about drafting only where it took part
            const SpeculativeStats& s = result.speculative;
            std::cout << "drafted reply " << kind << ": " << s.accepted_tokens << " of " << s.drafted_tokens << " drafts accepted in "
                      << s.rounds << " rounds\n";
            drafted += s.drafted_tokens;
            accepted += s.accepted_tokens;
        }
        out.push_back(std::move(result.generated_token_ids));
    }
    require(draft == nullptr || (drafted != 0 && accepted != 0),
            "the drafter took no part in the replies: " + std::to_string(accepted) + " of " + std::to_string(drafted) + " drafts accepted");
    return out;
}

} // namespace

int main() {
    const char* const target = infernix::test::real_test_artifact("INFERNIX_TEST_MUSE_TARGET_ARTIFACT");
    const char* const draft  = infernix::test::real_test_artifact("INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT");
    if (target == nullptr || draft == nullptr) { return 77; }
    try {
        const sw::TempDir zero("muse_lora_zero"), adapter("muse_lora_real");
        write_adapter(zero.path, 0.0F);
        write_adapter(adapter.path, 1.0F / 512.0F); // the values stay exact in BF16
        const auto plain = score(target, {}, 640);
        require(same_bits(plain, score(target, {.adapter = zero.path}, 640)), "a zero adapter changed a value");
        const auto adapted = score(target, {.adapter = adapter.path}, 640);
        require(!same_bits(plain.logits, adapted.logits), "the adapter changed nothing");
        require(same_bits(adapted, score(target, {.adapter = adapter.path}, 24)), "the adapted values depend on the prefill chunk");

        for (const int bits : refuses_more_bits(target) ? std::vector<int>{} : std::vector<int>{8, 16}) {
            const auto finer = score(target, {.bits = bits}, 640), moved = score(target, {.adapter = adapter.path, .bits = bits}, 640);
            require(!same_bits(finer.logits, plain.logits), "more activation bits changed nothing");
            require(same_bits(finer, score(target, {.adapter = zero.path, .bits = bits}, 24)), "a zero adapter changed a value of finer activations");
            require(!same_bits(finer.logits, moved.logits) && same_bits(moved, score(target, {.adapter = adapter.path, .bits = bits}, 24)),
                    "the adapted values of finer activations depend on the prefill chunk");
        }
        { // --lossless
            const auto exact = score(target, {.lossless = true}, 640);
            require(same_bits(exact.logits, score(target, {.adapter = zero.path, .lossless = true}, 640).logits), "a zero adapter changed a lossless value");
            const auto moved = score(target, {.adapter = adapter.path, .lossless = true}, 640);
            const auto distance = [](const Scored& a, const Scored& b, const Scored* c = nullptr, const Scored* d = nullptr) {
                double sum = 0; // of (a - b) - (c - d)
                for (std::size_t i = 0; i < a.logits.size(); ++i) {
                    const double x = static_cast<double>(a.logits[i]) - b.logits[i] - (c != nullptr ? static_cast<double>(c->logits[i]) - d->logits[i] : 0.0);
                    sum += x * x;
                }
                return std::sqrt(sum);
            };
            const double effect = distance(moved, exact), off = distance(moved, exact, &adapted, &plain);
            const double routes = distance(exact, plain);
            const auto designed = score(target, {.lossless = true, .reference = true}, 640);
            const double design = distance(designed, exact);
            const auto rounded  = score(target, {.logits = LogitsDtype::BF16}, 640);
            std::cout << "lossless: the adapter moves the logits by " << effect << " (the default route's effect is " << off << " from it), the routes are "
                      << routes << " apart, the design reference " << design << ", BF16 logits " << distance(rounded, plain) << '\n';
            require(effect > 0 && off <= 0.1 * effect + 2 * routes, "the lossless adapter's effect is not the default route's");
            require(design > 0 && design < effect, "the design reference");
            require(same_bits(rounded.hidden, plain.hidden) && !same_bits(rounded.logits, plain.logits) && distance(rounded, plain) < routes, "BF16 logits");
        }

        sw::TempDir one("muse_cut_one"), all("muse_cut_all"), tiny("muse_cut_tiny");
        std::vector<float> direction;
        const auto single = write_sidecar(one.path, 1.0, 20, direction), every = write_sidecar(all.path, 1.0, -1, direction),
                   none = write_sidecar(tiny.path, 1e-30, -1, direction);
        cut_moves_along(plain, score(target, {.sidecar = single}, 640), 20, direction);
        require(same_bits(plain, score(target, {.sidecar = none}, 640)), "a cut of 1e-30 changed a value");
        const auto cut = score(target, {.sidecar = every}, 640);
        require(!same_bits(plain.hidden, cut.hidden), "a cut of every layer changed no hidden state");
        require(same_bits(cut, score(target, {.sidecar = every}, 24)), "the cut values depend on the prefill chunk");

        // Both at once: an adapted and cut model, plain and drafted.
        const Start both{adapter.path, every};
        const auto expected = replies(target, nullptr, both), drafted = replies(target, draft, both);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            require(expected[i].size() == 96 && expected[i] == drafted[i], "drafting changed adapted reply " + std::to_string(i));
        }
        require(replies(target, nullptr, {.adapter = adapter.path}) != expected, "the cut changed no adapted reply");
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
