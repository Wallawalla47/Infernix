// --lora on Qwen4-35B-A3B (docs/lora.md), against the same artifact without it. The test writes its own PEFT adapters on
// every module kind Infernix adapts, on every layer: the Gated DeltaNet layers' in_proj_qkv, in_proj_z, in_proj_a,
// in_proj_b and out_proj, the attention layers' q_proj, k_proj, v_proj, indexer.index_qk_proj and o_proj, and every
// layer's shared expert (gate_proj, up_proj, down_proj, shared_expert_gate). Ranks vary by module (4 to 64: each padded
// to its site's largest, a multiple of 16; the attention input's site stacks four modules at rank 64). A zero adapter
// has B = 0 (A nonzero), the strong one random factors that move the output clearly. The zero adapter leaves out the shared expert's gate_proj and up_proj:
// adapted, they project to BF16 and take the SwiGLU after their terms (PEFT's arithmetic), where the unadapted shared
// expert's fused gate/up SwiGLU (linear_swiglu) reads its FP32 accumulators, so a zero adapter of them changes the bits
// on the routes that fuse it (docs/lora.md#qwen4-35b-a3b); "zero, all" adds them.
//
// Scoring (the first 1,500 tokens of the perplexity corpus's first WikiText stream, and 3,000 for the indexer; the
// scoring Engine, prefill calls of 512, the lossless route's one call):
//   1. A zero adapter keeps the plain run's bits (log-probabilities and top tokens) on the reproducible and lossless
//      routes, the lossless route also with gate_proj and up_proj ("zero, all": it projects them to BF16 unadapted
//      too); the reproducible route's "zero, all" result is printed (the default route's fused producers give way to
//      composed ones under an adapter, so it is not compared).
//   2. The strong adapter moves every route's scores; all finite.
//   3. Oracle: the lossless route computes PEFT's adapter path exactly (ops::lossless_lora_*, apart from the fast
//      routes' ops::lora_shrink and ops::lora_term_add over BF16 factors). An adapter's effect on a route is its scores with the adapter less without, token by
//      token. The routes' own rounding changes discrete choices (routed experts, the indexer's blocks, the sharpest
//      attention keys) differently with and without an adapter, so every route's effect, an ideal implementation's too,
//      carries noise of the routes' own error's size (docs/lora.md#qwen4-35b-a3b): the checks compare effects by their
//      correlation and the ratio of their standard deviations (the deviation ratio).
//      a. The strong adapter at full depth: each fast route's mean |log-probability error| against the lossless route
//         with the adapter stays within 1.5 x its error without it + 0.005; its effect's correlation with the lossless
//         route's is at least 0.6 (every module's factors moved four layers on: 0.11), deviation ratio 0.8-1.25.
//      b. Each module alone on the last two layers, where little depth is left to amplify the noise, its factors
//         scaled to lift its effect clear of it (kOracleModules: the bounds and what they separate).
//      c. The decode path (the generation Engine on the reproducible route): Dense8's decode and verification calls
//         take a site's terms in the projections' epilogues (ops::LoraAddend over the parent's segments), the prompt
//         calls scored above add them after the projections. From the window's first 1,000 tokens, its next 300
//         forced one decode step each and observed, with and without the strong adapter: the adapter's effect on the
//         decode path follows its effect on the prefill path's scores of the same tokens (section 3a's bounds; each
//         effect stays on one path, so the paths' own difference cancels); then each module of section 3b alone (its
//         bounds), which a term on the wrong rows, U slots or scale fails where the whole adapter may not. With
//         INFERNIX_QWEN4_LOOP_ADAPTER, the whole adapter again beside the loop (the adapter's terms before each
//         visit's loop update, on both paths).
// Generation (the reproducible route, eight lanes, prefill calls of 512, 24 greedy tokens and the first token's
// log-probabilities of 64 fixed tokens, compared bit for bit):
//   4. A zero adapter keeps the plain run's outcome; the strong adapter moves it.
//   5. Request invariance under the adapter: eight prompts of different lengths submitted together give each one's
//      outcome alone; a repeated prompt reusing its cached prefix gives its first run's.
//   6. DFlash2 drafting (INFERNIX_QWEN4_DFLASH2, "bundled" for the artifact's own) gives plain decoding's outcomes.
//   7. --ablate beside the adapter: a negligible cut (alpha 1e-30) keeps the adapter run's outcome, a strong cut
//      (alpha 4) moves it. --dynamic-ablation beside it (a synthetic gate: thinking off always cut, on never): an
//      ungated request gives the adapter run's outcome, a gated one the adapter's with the always-on cut.
//   8. With INFERNIX_QWEN4_LOOP_ADAPTER (a Looped Qwen4-35B-A3B checkpoint, --loop-adapter): a zero adapter keeps the
//      loop's outcome, the strong one moves it and stays request-invariant at eight lanes, and a negligible cut beside
//      both keeps the looped adapter run's outcome.
//   9. The parts beside those projections (an adapter of its own): every layer's routed experts, the router, the
//      per-layer embeddings' key_proj and value_proj, the output head and the token embedding. The lossless route takes
//      none of them, so the routes are held to each other: a zero adapter keeps the reproducible route's bits, the
//      strong one moves them, its effect on the default route follows the reproducible route's, and on the decode path
//      (whose experts run other kernels, with the down terms inside them on the default route) the prefill path's; eight
//      prompts together give each one's outcome alone, and drafting plain decoding's. `lora mixture` runs it alone.
//  10. --lora beside --dynamic-lora, under a synthetic gate (thinking off always selected, on never): the strong adapter
//      with section 9's gated, and section 9's with a gated one on out_proj and o_proj, so each of the two adapts what
//      the other leaves alone. A request that the gate leaves alone gives the --lora run's outcome and a selected one
//      moves; eight requests of both kinds together give each one's outcome alone. `lora pair` runs it alone.
//  11. --dynamic-lora alone, one kind of module gated at a time: a request that the gate leaves alone gives the outcome
//      without any adapter, alone and beside selected ones. An adapter of several kinds can hide a site that forgets the
//      mask: the shared expert's gate_proj and up_proj reached every request of a decode round, but only in an adapter
//      without the router and the shared expert's score (IC-D165). An artifact with BF16 dense layers refuses that kind
//      on this route. `lora kinds` runs it alone.
//
// Runs on a resident-expert artifact (Dense8) and an offloaded one (FP8) alike. Skips (77) without
// INFERNIX_QWEN4_ARTIFACT or when the artifact is not Qwen4-35B-A3B; INFERNIX_QWEN4_NGRAM names the n-gram volume.
//
//   INFERNIX_QWEN4_ARTIFACT=Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix infernix_qwen4_real_cases lora

#include "real_test_env.h"
#include "artifact/safetensors_writer.h"
#include "dflash2_drafter.h"
#include "real_family.h"
#include "models/resume_cold_probe.h"
#include "models/engine_host.h"
#include "infernix/engine.h"
#include "artifact/reader.h"
#include "models/load_options.h"
#include "models/qwen4/load.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace sw = infernix::test::safetensors_writer;

// Qwen4-35B-A3B's geometry (its config.json): 40 layers of 2,048, full attention every fourth layer (3, 7, ..., 39).
constexpr std::uint64_t kHidden = 2048, kLayers = 40;
constexpr std::uint64_t kQueryWidth = 16 * 256, kKeyWidth = 2 * 256, kIndexRows = 4 * 128 + 128;
constexpr std::uint64_t kConvChannels = 2 * 16 * 128 + 32 * 128, kValueWidth = 32 * 128, kValueHeads = 32;
constexpr std::uint64_t kShared = 512;
constexpr std::uint32_t kMaxContext = 8192, kChunk = 512, kDecode = 24, kLanes = 8;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::filesystem::path g_dir;

struct DirRemover {
    ~DirRemover() {
        std::error_code ignored;
        if (!g_dir.empty()) { std::filesystem::remove_all(g_dir, ignored); }
    }
} dir_remover;

// Uniform values in [-scale, scale) from a 32-bit LCG.
std::vector<float> uniform(std::size_t count, std::uint32_t seed, float scale) {
    std::vector<float> out(count);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (float& v : out) {
        state = state * 1664525U + 1013904223U;
        v     = scale * (static_cast<float>(state >> 8) / static_cast<float>(1U << 23) - 1.0F);
    }
    return out;
}

// Every module Infernix adapts (without `gate_up`, not the shared expert's gate_proj and up_proj), on layers
// first_layer onwards; with `only`, just the modules whose paths end with one of its suffixes. Ranks by module (r 16 by
// default; rank_pattern for the others).
void write_adapter(const std::filesystem::path& dir, bool zero_b, bool gate_up = true,
                   const std::vector<std::string>& only = {}, std::uint64_t first_layer = 0, float b_scale = 0.08F) {
    struct Module {
        std::string path;
        std::uint64_t in, out;
        std::uint32_t rank;
    };
    std::vector<Module> modules;
    for (std::uint64_t layer = first_layer; layer < kLayers; ++layer) {
        const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
        if (layer % 4 == 3) {
            modules.push_back({p + "self_attn.q_proj", kHidden, 2 * kQueryWidth, 64});
            modules.push_back({p + "self_attn.k_proj", kHidden, kKeyWidth, 8});
            modules.push_back({p + "self_attn.v_proj", kHidden, kKeyWidth, 64});
            modules.push_back({p + "self_attn.indexer.index_qk_proj", kHidden, kIndexRows, 16});
            modules.push_back({p + "self_attn.o_proj", kQueryWidth, kHidden, 16});
        } else {
            modules.push_back({p + "linear_attn.in_proj_qkv", kHidden, kConvChannels, 16});
            modules.push_back({p + "linear_attn.in_proj_z", kHidden, kValueWidth, 16});
            modules.push_back({p + "linear_attn.in_proj_a", kHidden, kValueHeads, 6});
            modules.push_back({p + "linear_attn.in_proj_b", kHidden, kValueHeads, 16});
            modules.push_back({p + "linear_attn.out_proj", kValueWidth, kHidden, 16});
        }
        if (gate_up) {
            modules.push_back({p + "mlp.shared_expert.gate_proj", kHidden, kShared, 16});
            modules.push_back({p + "mlp.shared_expert.up_proj", kHidden, kShared, 16});
        }
        modules.push_back({p + "mlp.shared_expert.down_proj", kShared, kHidden, 16});
        modules.push_back({p + "mlp.shared_expert_gate", kHidden, 1, 4});
    }
    if (!only.empty()) {
        std::erase_if(modules, [&](const Module& m) {
            return std::none_of(only.begin(), only.end(), [&](const std::string& suffix) {
                return m.path.size() >= suffix.size() &&
                       m.path.compare(m.path.size() - suffix.size(), suffix.size(), suffix) == 0;
            });
        });
    }
    std::vector<sw::TensorSpec> tensors;
    nlohmann::json ranks = nlohmann::json::object();
    for (const Module& m : modules) {
        // Each module's factors from its own path (FNV-1a), so an adapter of fewer modules holds the same factors.
        std::uint32_t seed = 2166136261U;
        for (const char c : m.path) { seed = (seed ^ static_cast<unsigned char>(c)) * 16777619U; }
        // A ~ U(+-1 / sqrt(in)), B ~ U(+-b_scale): at 0.08 each update about a fifth of its projection's output.
        std::vector<float> a = uniform(m.rank * m.in, seed, 1.0F / std::sqrt(static_cast<float>(m.in)));
        std::vector<float> b = uniform(m.out * m.rank, seed ^ 0x9E3779B9U, b_scale);
        if (zero_b) { std::fill(b.begin(), b.end(), 0.0F); }
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {m.rank, m.in}, std::move(a)});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, m.rank}, std::move(b)});
        if (m.rank != 16) { ranks[m.path] = m.rank; }
    }
    std::filesystem::create_directories(dir);
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json", {{"peft_type", "LORA"},
                                                 {"r", 16},
                                                 {"lora_alpha", 32},
                                                 {"rank_pattern", ranks},
                                                 {"bias", "none"},
                                                 {"base_model_name_or_path", "Qwen4-35B-A3B"}});
}

// Section 9's adapter. The experts come in their stacked form, one A for every expert's gate and up and one B for every
// expert's down: the shapes a refusal adapter has, which the down terms inside the kernels and the combine serve.
void write_mixture_adapter(const std::filesystem::path& dir, bool zero_b, float strength = 1.0F, const std::string& only = {}) {
    constexpr std::uint64_t kExperts = 256, kVocabulary = 248320, kKeyRows = 4 * kHidden;
    std::vector<sw::TensorSpec> tensors;
    nlohmann::json ranks = nlohmann::json::object();
    std::uint32_t seed   = 0xE7;
    const auto pair = [&](const std::string& path, std::vector<std::uint64_t> a_shape, std::vector<std::uint64_t> b_shape, float a_scale, float b_scale, std::uint32_t rank,
                          const std::string& a_name = ".lora_A.weight", const std::string& b_name = ".lora_B.weight") {
        const auto count = [](const std::vector<std::uint64_t>& shape) {
            std::size_t n = 1;
            for (const std::uint64_t d : shape) { n *= d; }
            return n;
        };
        std::vector<float> a = uniform(count(a_shape), ++seed, a_scale), b = uniform(count(b_shape), ++seed, zero_b ? 0.0F : strength * b_scale);
        if (path.find(only) == std::string::npos) { return; } // the seeds go on, so a part alone holds the whole adapter's factors
        tensors.push_back({"base_model.model." + path + a_name, "F32", std::move(a_shape), std::move(a)});
        tensors.push_back({"base_model.model." + path + b_name, "F32", std::move(b_shape), std::move(b)});
        ranks[path] = rank;
    };
    const auto root = [](std::uint64_t in) { return 1.0F / std::sqrt(static_cast<float>(in)); };
    for (std::uint64_t layer = 0; layer < kLayers; ++layer) {
        const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
        pair(p + "mlp.experts.w1", {1, 2, kHidden}, {kExperts, kShared, 2}, root(kHidden), 0.04F, 2);
        pair(p + "mlp.experts.w3", {1, 2, kHidden}, {kExperts, kShared, 2}, root(kHidden), 0.04F, 2);
        pair(p + "mlp.experts.w2", {kExperts, 2, kShared}, {1, kHidden, 2}, root(kShared), 0.08F, 2);
        pair(p + "mlp.gate", {4, kHidden}, {kExperts, 4}, root(kHidden), 0.02F, 4);
        if (layer == 1) {
            pair(p + "ple.key_proj", {4, kHidden}, {kKeyRows, 4}, root(kHidden), 0.02F, 4);
            pair(p + "ple.value_proj", {4, kHidden}, {kHidden, 4}, root(kHidden), 0.02F, 4);
        }
    }
    pair("lm_head", {8, kHidden}, {kVocabulary, 8}, root(kHidden), 0.02F, 8);
    pair("model.language_model.embed_tokens", {4, kVocabulary}, {kHidden, 4}, 1.0F, 0.002F, 4, ".lora_embedding_A", ".lora_embedding_B");
    std::filesystem::create_directories(dir);
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 2}, {"lora_alpha", 4}, {"rank_pattern", ranks}, {"bias", "none"}});
}

// A unit direction cut from both lanes of every layer at `alpha`; with `gated`, the dynamic gate (thinking off always
// cut, on never: thresholds -1e30 / +1e30 by form) on three layers.
void write_sidecar(const std::filesystem::path& path, double alpha, bool gated) {
    std::vector<float> d = uniform(kHidden, 0x5EED, 1.0F);
    double norm          = 0.0;
    for (const float v : d) { norm += static_cast<double>(v) * v; }
    for (float& v : d) { v = static_cast<float>(v / std::sqrt(norm)); }
    nlohmann::json all = nlohmann::json::object();
    for (std::uint64_t l = 0; l < kLayers; ++l) { all[std::to_string(l)] = alpha; }
    nlohmann::json config = {{"generation", {{"source", "infernix_qwen4_lora_real_test"}}},
                             {"alpha_attn_per_layer", all},
                             {"alpha_mlp_per_layer", all}};
    if (!gated) {
        sw::write_ablate_sidecar(path, config, d, kHidden);
        return;
    }
    const std::vector<std::uint32_t> layers{8, 20, 39};
    std::vector<float> rows = uniform(layers.size() * kHidden, 0xD00D, 1.0F);
    for (std::size_t r = 0; r < layers.size(); ++r) { // each gate row a unit vector
        double row_norm = 0.0;
        for (std::size_t i = 0; i < kHidden; ++i) { row_norm += double(rows[r * kHidden + i]) * rows[r * kHidden + i]; }
        for (std::size_t i = 0; i < kHidden; ++i) {
            rows[r * kHidden + i] = static_cast<float>(rows[r * kHidden + i] / std::sqrt(row_norm));
        }
    }
    config["gate"]          = {{"layers", layers},
                               {"weights", {0.75, -1.5, 2.0}},
                               {"thresholds", {{"off", -1e30}, {"on", 1e30}}},
                               {"calibration", "synthetic: thinking off always cut, thinking on never"}};
    sw::write_ablate_sidecar(path, config, d, kHidden, rows);
}

const char* g_artifact = nullptr;

void common(infernix::EngineOptions& options) {
    options.artifact_path = g_artifact;
    if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != 0) {
        options.ngram_volume_path = ngram;
    }
}

// ---- Scoring ----

struct Scores {
    std::vector<float> logprobs, top_logprobs;
    std::vector<infernix::TokenId> top_ids;
    bool operator==(const Scores& o) const {
        return std::memcmp(logprobs.data(), o.logprobs.data(), logprobs.size() * 4) == 0 &&
               logprobs.size() == o.logprobs.size() && top_ids == o.top_ids &&
               std::memcmp(top_logprobs.data(), o.top_logprobs.data(), top_logprobs.size() * 4) == 0;
    }
};

enum class Route { Default, Reproducible, Lossless };
const char* route_name(Route r) {
    return r == Route::Default ? "default" : r == Route::Reproducible ? "reproducible" : "lossless";
}

// The scoring window: the first 1,500 tokens of the perplexity corpus's first WikiText stream, natural text whose
// tokens the model is unsure of often enough that an adapter's effect shows on many of them (a templated prompt left
// 97 % of its tokens near-certain, and its log-probability changes to the few uncertain ones, which also carry the
// routes' own expert-selection flips).
std::vector<infernix::TokenId> scoring_window(infernix::Engine& tokenizer, std::size_t tokens = 1500) {
    std::ifstream in(std::filesystem::path(INFERNIX_SOURCE_DIR) / "eval" / "corpora" / "perplexity-1m" / "data" /
                         "wikitext" / "00.txt",
                     std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read the WikiText stream of eval/corpora/perplexity-1m"); }
    std::string text(tokens * 12, ' ');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<std::size_t>(in.gcount()));
    std::vector<infernix::TokenId> window = tokenizer.tokenize_text(text);
    if (window.size() < tokens) { throw std::runtime_error("the WikiText stream is shorter than the scoring window"); }
    window.resize(tokens);
    return window;
}

Scores score(Route route, const std::filesystem::path& lora, const std::vector<infernix::TokenId>& tokens,
             const std::filesystem::path& loop = {}) {
    infernix::EngineOptions options;
    common(options);
    options.purpose           = infernix::EnginePurpose::CausalScoring;
    options.max_context       = tokens.size() < 2048 ? 2048 : 4096;
    options.prefill_chunk     = route == Route::Lossless ? options.max_context : kChunk; // the lossless route: one call
    options.kv_cache          = infernix::KvCacheStorage::BFloat16;
    options.fast_paths        = route == Route::Default;
    options.lossless          = route == Route::Lossless;
    options.lora_path         = lora;
    options.loop_adapter_path = loop;
    std::printf("engine: scoring, %s route%s%s\n", route_name(route),
                lora.empty() ? "" : (", --lora " + lora.filename().string()).c_str(),
                loop.empty() ? "" : ", --loop-adapter");
    infernix::Engine engine(options, infernix::test::engine_host());
    const infernix::ScoreResult r = engine.score_tokens(tokens, 1, {.top_k = 4});
    if (r.logprobs.size() != tokens.size() - 1) { throw std::runtime_error("a score returned the wrong shape"); }
    return {r.logprobs, r.top_logprobs, r.top_ids};
}

bool finite(const Scores& s) {
    return std::all_of(s.logprobs.begin(), s.logprobs.end(), [](float v) { return std::isfinite(v) && v <= 0.0F; });
}

double mean_gap(const Scores& a, const Scores& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.logprobs.size(); ++i) { sum += std::abs(double(a.logprobs[i]) - b.logprobs[i]); }
    return sum / static_cast<double>(a.logprobs.size());
}

// Section 3b's modules, each adapted alone on the last two layers (38, a Gated DeltaNet layer, and 39, an attention
// layer; the shared expert's on both), with the scale of its lora_B entries that lifts its effect clear of the routes'
// own noise (Dense8: effects on the lossless route of 0.012-0.52 a token, correlations 0.71-0.99), and the bounds on
// the effects' correlation and deviation ratio. Against them, on Dense8: one module's effect against another's
// correlates at -0.15 to 0.26; q_proj's term in its gate rows at 0.11; a term at half or twice its scale gives deviation
// ratios of 0.51 and 1.92. index_qk_proj runs on the long window (the indexer selects blocks only past its 2,048-token
// budget), where its effect is the indexer's block choice: an ideal implementation's (the lossless route's noise twin,
// docs/maintainer/lossless-route.md section 5) correlates at 0.64 with the lossless route's, deviation ratio 0.76.
struct OracleModule {
    const char* name;
    float b_scale;
    double min_correlation = 0.5, min_ratio = 0.67, max_ratio = 1.5;
    bool long_window = false;
};
constexpr OracleModule kOracleModules[] = {
    {"linear_attn.in_proj_qkv", 0.36F},
    {"linear_attn.in_proj_z", 0.36F},
    {"linear_attn.in_proj_a", 1.2F},
    {"linear_attn.in_proj_b", 1.2F},
    {"linear_attn.out_proj", 0.36F},
    {"self_attn.q_proj", 0.36F},
    {"self_attn.k_proj", 0.36F},
    {"self_attn.v_proj", 1.2F}, // at 0.36 its effect is a third of the paths' own difference on the bit-exact NVFP4 artifact (0.020 against 0.068)
    {"self_attn.o_proj", 0.36F},
    {"shared_expert.gate_proj", 0.36F},
    {"shared_expert.up_proj", 0.36F},
    {"shared_expert.down_proj", 0.36F},
    {"mlp.shared_expert_gate", 0.36F},
    {"indexer.index_qk_proj", 4.0F, 0.35, 0.5, 2.0, true},
};

// A route's effect (with - plain) against the lossless route's, token by token: their Pearson correlation and the ratio
// of their standard deviations. The routes' own expert-selection flips add noise to both effects alike; a misplaced
// term correlates near 0 (or below), a wrong sign below 0, a wrong scale moves the deviation ratio.
struct Agreement {
    double correlation, deviation_ratio;
};

Agreement agreement(const Scores& with, const Scores& plain, const Scores& l_with, const Scores& l_plain) {
    const std::size_t n = with.logprobs.size();
    std::vector<double> r(n), l(n);
    double mr = 0.0, ml = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = double(with.logprobs[i]) - plain.logprobs[i];
        l[i] = double(l_with.logprobs[i]) - l_plain.logprobs[i];
        mr += r[i];
        ml += l[i];
    }
    mr /= static_cast<double>(n);
    ml /= static_cast<double>(n);
    double rl = 0.0, rr = 0.0, ll = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        rl += (r[i] - mr) * (l[i] - ml);
        rr += (r[i] - mr) * (r[i] - mr);
        ll += (l[i] - ml) * (l[i] - ml);
    }
    return {rl / std::sqrt(rr * ll), std::sqrt(rr / ll)};
}

double top1_agreement(const Scores& a, const Scores& b) {
    const std::size_t k = 4, n = a.top_ids.size() / k;
    std::size_t same = 0;
    for (std::size_t i = 0; i < n; ++i) { same += a.top_ids[i * k] == b.top_ids[i * k] ? 1 : 0; }
    return static_cast<double>(same) / static_cast<double>(n);
}

// ---- Generation ----

infernix::ChatMessage message(infernix::ChatRole role, std::string text) {
    infernix::ChatMessage m;
    m.role = role;
    m.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = std::move(text)});
    return m;
}

// Eight prompts of 2 to ~1,300 tokens' worth of text (one to three prefill calls), on their own themes.
infernix::PromptInput prompt(std::uint32_t i, bool thinking = false) {
    static const char* themes[] = {"lighthouse keepers and their lamps", "tide pools and their inhabitants",
                                   "harbour pilots and their boats",     "glassblowers and their furnaces",
                                   "beekeepers and their hives",         "mapmakers and their surveys",
                                   "clockmakers and their gears",        "orchard keepers and their trees"};
    static const int sentences[] = {170, 25, 90, 4, 130, 50, 10, 110};
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User,
                                     infernix::test::resume_probe_text(themes[i], sentences[i]) +
                                         "\nSummarise this in two sentences."));
    input.options.enable_thinking = thinking;
    return input;
}

infernix::RequestOptions greedy() {
    infernix::RequestOptions options = infernix::test::resume_probe_request(kDecode, true);
    for (infernix::TokenId id = 0; id < 64; ++id) { options.execution.readout_tokens.push_back(1000 + 37 * id); }
    return options;
}

struct Outcome {
    std::vector<infernix::TokenId> tokens;
    std::vector<std::uint32_t> readout; // the first token's log-probabilities' bits
    std::uint32_t reused = 0;
    bool operator==(const Outcome& o) const { return tokens == o.tokens && readout == o.readout; }
};

Outcome outcome(const infernix::GenerationResult& r) {
    if (r.generated_token_ids.size() != kDecode) { throw std::runtime_error("a request stopped early"); }
    if (!r.readout || r.readout->logprobs.size() != 64) { throw std::runtime_error("a request returned no readout"); }
    Outcome out{r.generated_token_ids, {}, r.reused_prompt_tokens};
    for (const float v : r.readout->logprobs) {
        if (!std::isfinite(v)) { throw std::runtime_error("a readout log-probability is not finite"); }
        std::uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        out.readout.push_back(b);
    }
    return out;
}

struct Setup {
    std::filesystem::path lora, sidecar, loop, gated_lora;
    bool dynamic = false, drafter = false, fast = false; // fast: the default route
};

infernix::EngineOptions generation(const Setup& setup) {
    infernix::EngineOptions options;
    common(options);
    options.max_context          = kMaxContext;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.kv_cache             = infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency      = kLanes;
    options.max_pending_requests = kLanes;
    options.prefill_chunk        = kChunk;
    options.fast_paths           = setup.fast; // else the reproducible route
    options.context_cache.host_capacity_bytes = 1ULL << 30;
    options.lora_path            = setup.lora;
    options.ablate_sidecar_path  = setup.sidecar;
    options.dynamic_ablation     = setup.dynamic;
    options.loop_adapter_path    = setup.loop;
    options.dynamic_lora_path    = setup.gated_lora;
    if (setup.drafter) {
        const char* named = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(named != nullptr ? named : "bundled");
    }
    return options;
}

// Each listed prompt alone (one after another), then every one of `together` at once.
struct Runs {
    std::map<std::uint32_t, Outcome> alone, together;
    std::optional<Outcome> repeat; // the first listed prompt again (its cached prefix reused)
};

Runs runs(const std::string& name, const Setup& setup, const std::vector<std::uint32_t>& alone,
          const std::vector<std::uint32_t>& together, bool thinking = false, bool repeat = false) {
    std::printf("engine: %s\n", name.c_str());
    infernix::Engine engine(generation(setup), infernix::test::engine_host());
    Runs out;
    for (const std::uint32_t i : alone) {
        out.alone[i] = outcome(engine.generate(engine.prepare(prompt(i, thinking)), greedy()));
    }
    if (repeat && !alone.empty()) {
        out.repeat = outcome(engine.generate(engine.prepare(prompt(alone.front(), thinking)), greedy()));
    }
    std::vector<std::pair<std::uint32_t, infernix::GenerationHandle>> handles;
    for (const std::uint32_t i : together) {
        handles.emplace_back(i, engine.submit(engine.prepare(prompt(i, thinking)), greedy()));
    }
    for (auto& [i, handle] : handles) { out.together[i] = outcome(handle.wait()); }
    return out;
}

// The prompts both runs hold, compared: each that differs named with its first differing token and whether the first
// token's readout (the prompt's last call) differs too.
struct Comparison {
    std::size_t compared = 0, same_readouts = 0;
    std::string differing;
};

Comparison compare(const std::map<std::uint32_t, Outcome>& reference, const std::map<std::uint32_t, Outcome>& run) {
    Comparison out;
    for (const auto& [i, o] : run) {
        const auto found = reference.find(i);
        if (found == reference.end()) { continue; }
        ++out.compared;
        out.same_readouts += found->second.readout == o.readout ? 1 : 0;
        if (found->second == o) { continue; }
        std::size_t t = 0;
        while (t < o.tokens.size() && o.tokens[t] == found->second.tokens[t]) { ++t; }
        out.differing += " " + std::to_string(i) + " (readout " +
                         (found->second.readout == o.readout ? "same" : "differs") + ", tokens from " +
                         std::to_string(t) + ", reused " + std::to_string(o.reused) + ")";
    }
    return out;
}

// log p(tokens[k] | prompt + tokens[0..k)) on the decode path (section 3c): the tokens forced step by step and observed,
// one request on its own.
std::vector<float> forced_logprobs(const Setup& setup, const std::vector<infernix::TokenId>& prompt,
                                   const std::vector<infernix::TokenId>& tokens) {
    std::printf("engine: forced decode%s%s\n",
                setup.lora.empty() ? "" : (", --lora " + setup.lora.filename().string()).c_str(),
                setup.loop.empty() ? "" : ", --loop-adapter");
    infernix::Engine engine(generation(setup), infernix::test::engine_host());
    infernix::RequestOptions options =
        infernix::test::resume_probe_request(static_cast<std::uint32_t>(tokens.size()), false);
    for (const infernix::TokenId token : tokens) {
        options.execution.constraint.steps.push_back({token});
        options.execution.constraint.observe.push_back({token});
    }
    const infernix::GenerationResult result = engine.generate(engine.prepare_tokens(prompt), options);
    if (result.generated_token_ids != tokens || result.constrained_draws.size() != tokens.size()) {
        throw std::runtime_error("a forced decode did not produce its tokens");
    }
    std::vector<float> out;
    for (const infernix::ConstrainedDraw& draw : result.constrained_draws) {
        if (draw.observed_logprobs.size() != 1) { throw std::runtime_error("a forced step observed no log-probability"); }
        out.push_back(draw.observed_logprobs.front());
    }
    return out;
}

// Section 3c: the decode path's effect of the strong adapter (`with` - `plain`, forced decode) against the prefill
// path's on the same tokens (scores `s_with` - `s_plain` of the window from `first`).
void check_decode_effect(const std::string& what, const std::vector<float>& with, const std::vector<float>& plain,
                         const Scores& s_with, const Scores& s_plain, std::size_t first, double min_correlation = 0.6,
                         double min_ratio = 0.8, double max_ratio = 1.25) {
    Scores d_with, d_plain, p_with, p_plain;
    d_with.logprobs  = with;
    d_plain.logprobs = plain;
    for (std::size_t k = 0; k < with.size(); ++k) { // score i is log p(window[i + 1] | window[0..i])
        p_with.logprobs.push_back(s_with.logprobs[first + k - 1]);
        p_plain.logprobs.push_back(s_plain.logprobs[first + k - 1]);
    }
    const Agreement a = agreement(d_with, d_plain, p_with, p_plain);
    std::printf("  %s: the adapter's effect on %zu forced decode steps %.5f (prefill %.5f), correlation %.3f, "
                "deviation ratio %.3f; decode against prefill: mean |dlogp| %.5f plain, %.5f with the adapter\n",
                what.c_str(), with.size(), mean_gap(d_with, d_plain), mean_gap(p_with, p_plain), a.correlation,
                a.deviation_ratio, mean_gap(d_plain, p_plain), mean_gap(d_with, p_with));
    check(a.correlation >= min_correlation && a.deviation_ratio >= min_ratio && a.deviation_ratio <= max_ratio,
          "3c. " + what + ": the adapter's effect on the decode path follows the prefill path's");
}

// Every compared prompt keeps the reference's outcome.
bool keeps(const Comparison& c, std::size_t prompts) { return c.compared == prompts && c.differing.empty(); }

// Every compared prompt's first-token readout moved.
bool moves(const Comparison& c, std::size_t prompts) { return c.compared == prompts && c.same_readouts == 0; }

void mixture_section(const std::vector<infernix::TokenId>& window) {
    const std::filesystem::path zero = g_dir / "mixture_zero", strong = g_dir / "mixture_strong", loud = g_dir / "mixture_loud";
    write_mixture_adapter(zero, true);
    write_mixture_adapter(strong, false);
    write_mixture_adapter(loud, false, 4.0F);
    const Scores plain = score(Route::Reproducible, {}, window), with = score(Route::Reproducible, strong, window);
    check(score(Route::Reproducible, zero, window) == plain, "9. a zero adapter keeps the plain scores' bits");
    check(!(with == plain) && finite(with), "9. the adapter moves the scores, all finite");
    const Scores fast = score(Route::Default, strong, window), fast_plain = score(Route::Default, {}, window);
    const Agreement a = agreement(fast, fast_plain, with, plain);
    std::printf("  default against reproducible: effect %.5f, correlation %.3f, deviation ratio %.3f\n", mean_gap(with, plain), a.correlation, a.deviation_ratio);
    check(a.correlation >= 0.6 && a.deviation_ratio >= 0.8 && a.deviation_ratio <= 1.25, "9. the default route's effect follows the reproducible route's");
    constexpr std::size_t kFirst = 1000, kForced = 300;
    const std::vector<infernix::TokenId> start(window.begin(), window.begin() + kFirst), forced(window.begin() + kFirst, window.begin() + kFirst + kForced);
    // Four times as strong: at 0.13 a token the adapter's effect is little more than what the two paths are apart without one (0.08).
    check_decode_effect("the mixture's parts, reproducible", forced_logprobs({.lora = loud}, start, forced), forced_logprobs({}, start, forced),
                        score(Route::Reproducible, loud, window), plain, kFirst);
    check_decode_effect("the mixture's parts, default", forced_logprobs({.lora = loud, .fast = true}, start, forced), forced_logprobs({.fast = true}, start, forced),
                        score(Route::Default, loud, window), fast_plain, kFirst);
    const std::vector<std::uint32_t> every{0, 1, 2, 3, 4, 5, 6, 7};
    const Runs stock = runs("plain, reproducible", {}, {0, 3}, {}), nothing = runs("--lora mixture_zero", {.lora = zero}, {0, 3}, {});
    Comparison c = compare(stock.alone, nothing.alone);
    check(keeps(c, 2), "9. a zero adapter keeps the plain outcome" + c.differing);
    const Runs lora = runs("--lora mixture_strong, eight lanes", {.lora = strong}, every, every, false, true);
    check(moves(compare(stock.alone, lora.alone), 2), "9. the adapter moves the outcome (prompts 0 and 3)");
    c = compare(lora.alone, lora.together);
    check(keeps(c, 8), "9. eight prompts together give each one's outcome alone (request-invariant)" + c.differing);
    check(lora.repeat && lora.repeat->reused > 0 && *lora.repeat == lora.alone.at(0), "9. a repeated prompt reuses its cached prefix and keeps its outcome");
    if (::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2") != nullptr) {
        const Runs drafted = runs("--lora mixture_strong, DFlash2, eight lanes", {.lora = strong, .drafter = true}, {}, every);
        c                  = compare(lora.alone, drafted.together);
        check(keeps(c, 8), "9. DFlash2 drafting under the adapter gives plain decoding's outcomes" + c.differing);
    }
}

// Prompts 1, 3, 5 and 7 think, so the synthetic gate leaves them alone; the others it selects.
using Outcomes = std::map<std::uint32_t, Outcome>;

// The eight prompts one after the other, then together.
std::pair<Outcomes, Outcomes> play(const std::string& name, const Setup& setup) {
    std::printf("engine: %s\n", name.c_str());
    infernix::Engine engine(generation(setup), infernix::test::engine_host());
    Outcomes alone, together;
    std::vector<infernix::GenerationHandle> handles;
    for (std::uint32_t i = 0; i < 8; ++i) { alone[i] = outcome(engine.generate(engine.prepare(prompt(i, i % 2 == 1)), greedy())); }
    for (std::uint32_t i = 0; i < 8; ++i) { handles.push_back(engine.submit(engine.prepare(prompt(i, i % 2 == 1)), greedy())); }
    for (std::uint32_t i = 0; i < 8; ++i) { together[i] = outcome(handles[i].wait()); }
    return {std::move(alone), std::move(together)};
}

Outcomes of_kind(const Outcomes& of, bool selected) {
    Outcomes out;
    for (const auto& [i, o] : of) {
        if ((i % 2 == 0) == selected) { out.emplace(i, o); }
    }
    return out;
}

// One kind of module gated alone, against the outcomes without any adapter.
void check_gated_kind(const Outcomes& stock, const std::string& name, const std::filesystem::path& dir) {
    const auto [alone, together] = play(name, {.sidecar = g_dir / "gated.safetensors", .gated_lora = dir, .dynamic = true});
    Comparison c = compare(of_kind(stock, false), alone);
    check(keeps(c, 4), name + ": a request the gate leaves alone gives the outcome without an adapter" + c.differing);
    check(moves(compare(of_kind(stock, true), alone), 4), name + ": the adapter moves a selected request's outcome");
    c = compare(alone, together);
    check(keeps(c, 8), name + ": eight requests of both kinds together give each one's outcome alone" + c.differing);
}

// The writers and each part of the mixture, one at a time (`lora kinds-more`, not part of the whole run).
void more_kinds_section() {
    const Outcomes stock = play("12. no adapter", {}).first;
    const std::filesystem::path writers = g_dir / "kind_writers";
    write_adapter(writers, false, true, {"out_proj", "o_proj"});
    check_gated_kind(stock, "12. writers gated alone", writers);
    // Four times section 9's strength, so that each part alone moves the four selected prompts' first tokens.
    for (const auto& [kind, part] : {std::pair{"experts", "mlp.experts."}, std::pair{"router", "mlp.gate"}, std::pair{"per_layer_embeddings", ".ple."},
                                     std::pair{"head", "lm_head"}, std::pair{"embedding", "embed_tokens"}}) {
        const std::filesystem::path dir = g_dir / (std::string("kind_") + kind);
        write_mixture_adapter(dir, false, 4.0F, part);
        check_gated_kind(stock, std::string("12. ") + kind + " gated alone", dir);
    }
}

// Whether the artifact stores its dense layers in BF16 (Qwen's FP8 and BF16 repositories): the plan names their format without loading them.
bool dense_bf16() {
    infernix::models::LoadOptions load;
    load.stream_experts = true;
    load.pack_bf16      = false;
    const infernix::artifact::Reader reader{std::filesystem::path(g_artifact)};
    return infernix::models::qwen4::plan_load(reader, load).config().text.dense_format == infernix::QType::BF16;
}

// What the Engine says when it does not start; empty when it does.
std::string refusal(const Setup& setup) {
    try {
        const infernix::Engine engine(generation(setup), infernix::test::engine_host());
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

void kinds_section() {
    const bool bf16 = dense_bf16();
    const Outcomes stock = play("11. no adapter", {}).first;
    struct Kind {
        const char* name;
        std::vector<std::string> modules;
    };
    const std::vector<Kind> kinds{{"shared_gate_up", {"shared_expert.gate_proj", "shared_expert.up_proj"}},
                                  {"shared_down", {"shared_expert.down_proj"}},
                                  {"shared_score", {"shared_expert_gate"}},
                                  {"gdn_input", {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"}},
                                  {"attention_input", {"q_proj", "k_proj", "v_proj", "index_qk_proj"}}};
    for (const Kind& kind : kinds) {
        const std::filesystem::path dir = g_dir / (std::string("kind_") + kind.name);
        write_adapter(dir, false, true, kind.modules);
        const std::string name = std::string("11. ") + kind.name + " gated alone";
        if (bf16 && std::string(kind.name) == "shared_gate_up") {
            // Unadapted, a BF16 shared expert never rounds these two; for an adapter's terms it does, for every request of a round.
            const std::string said = refusal({.sidecar = g_dir / "gated.safetensors", .gated_lora = dir, .dynamic = true});
            check(said.find("takes no adapter on the shared expert's gate_proj or up_proj") != std::string::npos,
                  name + ": refused on the reproducible route where the artifact stores them in BF16" + (said.empty() ? " (the Engine started)" : ""));
            continue;
        }
        check_gated_kind(stock, name, dir);
    }
}

void pair_section() {
    const std::filesystem::path projections = g_dir / "pair_projections", writers = g_dir / "pair_writers", mixture = g_dir / "pair_mixture";
    write_adapter(projections, false);
    write_adapter(writers, false, true, {"out_proj", "o_proj"});
    write_mixture_adapter(mixture, false);
    struct Pair {
        const char* name;
        std::filesystem::path always, gated;
    };
    for (const Pair& pair : {Pair{"the projections, the mixture's parts gated", projections, mixture}, Pair{"the mixture's parts, the writers gated", mixture, writers}}) {
        const std::string name = std::string("10. ") + pair.name;
        const Outcomes lora    = play(name + ": --lora alone", {.lora = pair.always}).first;
        const auto [alone, together] = play(name + ": both", {.lora = pair.always, .sidecar = g_dir / "gated.safetensors", .gated_lora = pair.gated, .dynamic = true});
        Comparison c = compare(of_kind(lora, false), alone);
        check(keeps(c, 4), name + ": a request the gate leaves alone gives the --lora run's outcome" + c.differing);
        check(moves(compare(of_kind(lora, true), alone), 4), name + ": the gated adapter moves a selected request's outcome");
        c = compare(alone, together);
        check(keeps(c, 8), name + ": eight requests of both kinds together give each one's outcome alone" + c.differing);
    }
}

} // namespace

INFERNIX_REAL_TEST(lora) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    g_artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (g_artifact == nullptr || *g_artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    try {
        {
            infernix::EngineOptions probe;
            common(probe);
            probe.max_context = kMaxContext;
            probe.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(kMaxContext);
            const std::string architecture = infernix::Engine::plan(probe).architecture;
            if (architecture != "Qwen4MoeForCausalLM") {
                std::printf("SKIP: --lora's Qwen4 real test runs on Qwen4-35B-A3B (this artifact is %s)\n",
                            architecture.c_str());
                return 77;
            }
        }
        g_dir = std::filesystem::temp_directory_path() / "infernix_qwen4_lora_real";
        std::filesystem::remove_all(g_dir);
        const std::filesystem::path zero = g_dir / "zero", zero_all = g_dir / "zero_all", strong = g_dir / "strong";
        write_adapter(zero, true, false);
        write_adapter(zero_all, true);
        write_adapter(strong, false);
        write_sidecar(g_dir / "tiny.safetensors", 1e-30, false);
        write_sidecar(g_dir / "cut.safetensors", 4.0, false);
        write_sidecar(g_dir / "gated.safetensors", 4.0, true);

        // ---- Scoring: sections 1-3 ----
        std::vector<infernix::TokenId> window, long_window;
        {
            infernix::EngineOptions options;
            common(options);
            options.purpose     = infernix::EnginePurpose::CausalScoring;
            options.max_context = 2048;
            infernix::Engine tokenizer(options, infernix::test::engine_host());
            window      = scoring_window(tokenizer);
            long_window = scoring_window(tokenizer, 3000);
        }
        std::printf("scoring windows: %zu and %zu tokens\n", window.size(), long_window.size());
        if (argc > 1 && std::string(argv[1]) == "mixture") {
            mixture_section(window);
            std::printf(failures == 0 ? "lora mixture: ok\n" : "lora mixture: %d failure(s)\n", failures);
            return failures == 0 ? 0 : 1;
        }
        if (argc > 1 && std::string(argv[1]) == "pair") {
            pair_section();
            std::printf(failures == 0 ? "lora pair: ok\n" : "lora pair: %d failure(s)\n", failures);
            return failures == 0 ? 0 : 1;
        }
        if (argc > 1 && std::string(argv[1]) == "kinds-more") {
            more_kinds_section();
            std::printf(failures == 0 ? "lora kinds-more: ok\n" : "lora kinds-more: %d failure(s)\n", failures);
            return failures == 0 ? 0 : 1;
        }
        if (argc > 1 && std::string(argv[1]) == "kinds") {
            kinds_section();
            std::printf(failures == 0 ? "lora kinds: ok\n" : "lora kinds: %d failure(s)\n", failures);
            return failures == 0 ? 0 : 1;
        }
        // lora modules [NAME...]: sections 3b and 3c of these modules of kOracleModules (all without a name) and nothing else.
        const bool modules = argc > 1 && std::string(argv[1]) == "modules";
        const auto wanted  = [&](const OracleModule& m) {
            return !modules || argc == 2 || std::any_of(argv + 2, argv + argc, [&](const char* name) { return std::string(name) == m.name; });
        };
        std::map<Route, Scores> base, adapted;
        for (const Route route : {Route::Default, Route::Reproducible, Route::Lossless}) {
            if (modules) { break; }
            base[route] = score(route, {}, window);
            if (route != Route::Default) {
                check(score(route, zero, window) == base[route],
                      std::string("1. ") + route_name(route) + ": a zero adapter keeps the plain scores' bits");
            }
            if (route == Route::Lossless) {
                check(score(route, zero_all, window) == base[route],
                      "1. lossless: a zero adapter with gate_proj and up_proj keeps the plain scores' bits");
            } else if (route == Route::Reproducible) {
                const Scores all = score(route, zero_all, window);
                std::printf("  reproducible, zero adapter with gate_proj and up_proj: %s (mean |dlogp| %.3g)\n",
                            all == base[route] ? "the plain bits" : "not the plain bits", mean_gap(all, base[route]));
            }
            adapted[route] = score(route, strong, window);
            check(!(adapted[route] == base[route]) && finite(adapted[route]),
                  std::string("2. ") + route_name(route) + ": the adapter moves the scores, all finite");
        }
        // 3a. The strong adapter at full depth: each fast route's error against the lossless route with it, and the
        // adapter's effect on it against its effect on the lossless route.
        if (!modules) {
        std::printf("  the strong adapter's effect on the lossless route: mean |dlogp| %.5f, top-1 agreement %.3f\n",
                    mean_gap(adapted[Route::Lossless], base[Route::Lossless]),
                    top1_agreement(adapted[Route::Lossless], base[Route::Lossless]));
        for (const Route route : {Route::Default, Route::Reproducible}) {
            const double plain = mean_gap(base[route], base[Route::Lossless]);
            const double with  = mean_gap(adapted[route], adapted[Route::Lossless]);
            const Agreement a  = agreement(adapted[route], base[route], adapted[Route::Lossless], base[Route::Lossless]);
            std::printf("  %s against lossless: mean |dlogp| %.5f plain, %.5f with the adapter; the adapter's effect: "
                        "correlation %.3f, deviation ratio %.3f\n",
                        route_name(route), plain, with, a.correlation, a.deviation_ratio);
            check(with <= 1.5 * plain + 0.005, std::string("3a. ") + route_name(route) +
                                                   ": the adapter adds no error of its own against the lossless route");
            check(a.correlation >= 0.6 && a.deviation_ratio >= 0.8 && a.deviation_ratio <= 1.25,
                  std::string("3a. ") + route_name(route) + ": the adapter's effect follows the lossless route's");
        }
        }
        // 3b. Each module alone on the last two layers (kOracleModules): each fast route's effect against the lossless
        // route's.
        std::map<Route, Scores> long_base;
        std::map<std::string, Scores> module_reproducible; // section 3c's prefill effects, by module
        for (const OracleModule& m : kOracleModules) {
            if (!wanted(m)) { continue; }
            const std::vector<infernix::TokenId>& tokens = m.long_window ? long_window : window;
            std::map<Route, Scores>& plain               = m.long_window ? long_base : base;
            if (plain.empty()) {
                for (const Route route : {Route::Default, Route::Reproducible, Route::Lossless}) {
                    plain[route] = score(route, {}, tokens);
                }
            }
            const std::filesystem::path dir = g_dir / ("module_" + std::string(m.name));
            write_adapter(dir, false, true, {m.name}, kLayers - 2, m.b_scale);
            const Scores exact = score(Route::Lossless, dir, tokens);
            for (const Route route : {Route::Default, Route::Reproducible}) {
                const Scores fast = score(route, dir, tokens);
                if (route == Route::Reproducible && !m.long_window) { module_reproducible[m.name] = fast; }
                const Agreement a = agreement(fast, plain[route], exact, plain[Route::Lossless]);
                std::printf("  %s, %s: effect %.5f (lossless), correlation %.3f, deviation ratio %.3f\n", m.name,
                            route_name(route), mean_gap(exact, plain[Route::Lossless]), a.correlation,
                            a.deviation_ratio);
                check(a.correlation >= m.min_correlation && a.deviation_ratio >= m.min_ratio &&
                          a.deviation_ratio <= m.max_ratio,
                      std::string("3b. ") + m.name + ", " + route_name(route) +
                          ": the adapter's effect follows the lossless route's");
            }
        }

        // 3c. The decode path's terms against the prefill path's (the reproducible route's scores above).
        {
            constexpr std::size_t kFirst = 1000, kForced = 300;
            const std::vector<infernix::TokenId> start(window.begin(), window.begin() + kFirst);
            const std::vector<infernix::TokenId> forced(window.begin() + kFirst, window.begin() + kFirst + kForced);
            const std::vector<float> forced_plain = forced_logprobs({}, start, forced);
            if (!modules) {
                check_decode_effect("reproducible", forced_logprobs({.lora = strong}, start, forced), forced_plain,
                                    adapted[Route::Reproducible], base[Route::Reproducible], kFirst);
            }
            // Each module of section 3b alone (its bounds): a module whose decode term lands on the wrong rows, U
            // slots or scale moves the decode path unlike the prefill path, which the whole adapter can hide.
            for (const OracleModule& m : kOracleModules) {
                if (m.long_window || !wanted(m)) { continue; }
                const std::filesystem::path dir = g_dir / ("module_" + std::string(m.name));
                check_decode_effect(std::string("reproducible, ") + m.name, forced_logprobs({.lora = dir}, start, forced),
                                    forced_plain, module_reproducible.at(m.name), base[Route::Reproducible], kFirst,
                                    m.min_correlation, m.min_ratio, m.max_ratio);
            }
            if (modules) {
                std::printf(failures == 0 ? "lora modules: ok\n" : "lora modules: %d failure(s)\n", failures);
                return failures == 0 ? 0 : 1;
            }
            if (const char* loop = ::infernix::test::test_env("INFERNIX_QWEN4_LOOP_ADAPTER"); loop != nullptr && *loop != '\0') {
                check_decode_effect("reproducible, --loop-adapter",
                                    forced_logprobs({.lora = strong, .loop = loop}, start, forced),
                                    forced_logprobs({.loop = loop}, start, forced),
                                    score(Route::Reproducible, strong, window, loop),
                                    score(Route::Reproducible, {}, window, loop), kFirst);
            }
        }

        // ---- Generation: sections 4-7 ----
        const std::vector<std::uint32_t> every{0, 1, 2, 3, 4, 5, 6, 7};
        const Runs plain = runs("plain, reproducible", {}, {0, 3}, {});
        const Runs zeroed = runs("--lora zero, eight lanes", {.lora = zero}, every, every);
        Comparison c = compare(plain.alone, zeroed.alone);
        check(keeps(c, 2), "4. a zero adapter keeps the plain outcome" + c.differing);
        c = compare(zeroed.alone, zeroed.together);
        check(keeps(c, 8), "5. a zero adapter: eight prompts together give each one's outcome alone" + c.differing);
        const Runs lora = runs("--lora strong, eight lanes", {.lora = strong}, every, every, false, true);
        c = compare(plain.alone, lora.alone);
        check(moves(c, 2), "4. the adapter moves the outcome (prompts 0 and 3)");
        c = compare(lora.alone, lora.together);
        check(keeps(c, 8), "5. eight prompts together give each one's outcome alone (request-invariant)" + c.differing);
        check(lora.repeat && lora.repeat->reused > 0 && *lora.repeat == lora.alone.at(0),
              "5. a repeated prompt reuses its cached prefix and keeps its outcome");
        if (::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2") != nullptr) {
            const Runs drafted = runs("--lora strong, DFlash2, eight lanes", {.lora = strong, .drafter = true}, {}, every);
            c = compare(lora.alone, drafted.together);
            check(keeps(c, 8), "6. DFlash2 drafting under the adapter gives plain decoding's outcomes" + c.differing);
        } else {
            std::printf("  (6. skipped: INFERNIX_QWEN4_DFLASH2 is not set)\n");
        }
        {
            const Runs tiny = runs("--lora strong, --ablate 1e-30", {.lora = strong, .sidecar = g_dir / "tiny.safetensors"},
                                   {0, 3}, {});
            c = compare(lora.alone, tiny.alone);
            check(keeps(c, 2), "7. a negligible cut beside the adapter keeps its outcome" + c.differing);
            // The always-on cut and the dynamic gate's, thinking on (never cut) and off (always cut).
            const Runs cut_off = runs("--lora strong, --ablate alpha 4", {.lora = strong, .sidecar = g_dir / "cut.safetensors"},
                                      {0, 3}, {});
            check(moves(compare(lora.alone, cut_off.alone), 2), "7. a strong cut beside the adapter moves its outcome");
            const Runs lora_on = runs("--lora strong, thinking on", {.lora = strong}, {0, 3}, {}, true);
            const Setup dynamic{.lora = strong, .sidecar = g_dir / "gated.safetensors", .dynamic = true};
            const Runs gated_on  = runs("--lora strong, --dynamic-ablation, thinking on", dynamic, {0, 3}, {}, true);
            const Runs gated_off = runs("--lora strong, --dynamic-ablation, thinking off", dynamic, {0, 3}, {});
            c = compare(lora_on.alone, gated_on.alone);
            check(keeps(c, 2), "7. --dynamic-ablation: an ungated request gives the adapter run's outcome" + c.differing);
            c = compare(cut_off.alone, gated_off.alone);
            check(keeps(c, 2),
                  "7. --dynamic-ablation: a gated request gives the adapter's with the always-on cut" + c.differing);
        }

        // ---- The loop adapter: section 8 ----
        if (const char* loop = ::infernix::test::test_env("INFERNIX_QWEN4_LOOP_ADAPTER"); loop != nullptr && *loop != '\0') {
            // The loop alone at eight lanes: its own low-rank updates run through the hooks the adapter's do.
            const Runs looped = runs("--loop-adapter, eight lanes", {.loop = loop}, every, every);
            c = compare(looped.alone, looped.together);
            check(keeps(c, 8), "8. the loop alone is request-invariant at eight lanes" + c.differing);
            const Runs looped_zero = runs("--loop-adapter, --lora zero", {.lora = zero, .loop = loop}, {0, 3}, {});
            c = compare(looped.alone, looped_zero.alone);
            check(keeps(c, 2), "8. a zero adapter keeps the loop's outcome" + c.differing);
            const Runs looped_lora =
                runs("--loop-adapter, --lora strong, eight lanes", {.lora = strong, .loop = loop}, every, every);
            check(moves(compare(looped.alone, looped_lora.alone), 8), "8. the adapter moves the loop's outcome");
            c = compare(looped_lora.alone, looped_lora.together);
            check(keeps(c, 8), "8. the looped adapter run is request-invariant at eight lanes" + c.differing);
            const Runs all = runs("--loop-adapter, --lora strong, --ablate 1e-30",
                                  {.lora = strong, .sidecar = g_dir / "tiny.safetensors", .loop = loop}, {0, 3}, {});
            c = compare(looped_lora.alone, all.alone);
            check(keeps(c, 2), "8. a negligible cut beside the loop and the adapter keeps their outcome" + c.differing);
        } else {
            std::printf("  (8. skipped: INFERNIX_QWEN4_LOOP_ADAPTER is not set)\n");
        }
        mixture_section(window);
        pair_section();
        kinds_section();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "lora: ok\n" : "lora: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
