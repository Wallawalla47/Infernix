// --dynamic-ablation on the dense Qwen3.5-family model (Qwen3.8-27B; docs/ablate.md#dynamic-ablation), on the
// reproducible route (fast paths off), against the same artifact without --ablate and with the sidecar always on. The
// test writes its own sidecar: a unit direction cut from both lanes of every layer (alpha 2), and a gate (three layers,
// unit rows) whose thresholds split by form: thinking off -1e30 (every templated thinking-off request is cut), thinking
// on +1e30 (none is). So one Engine serves cut and stock requests side by side without a fitted gate.
//
// The 27B's cut does not restart in place: the probing pass ends after its layers, the Engine pauses the lane (no
// preemption counted) and its resume binds by the cut's keys and prefills from there with the cut.
//
//   (a) A stock request under the option (thinking on; raw tokens, which the gate never reads) equals the run without
//       --ablate bit for bit: the same greedy tokens and first-token log-probabilities.
//   (b) A request the gate cuts (thinking off) equals the always-on sidecar's from its first token, whether the probe
//       cut it (a stock pass, a pause, the cut pass) or the decision table did (no stock pass, its keys the cut's from
//       admission, the cut state reused). A prompt shorter than one prefill pass is cut in its first pass (its resume
//       starts from the root). The positive control: the cut moves the output.
//   (c) Stock and cut prefix-cache states never mix: the same tokens alternately raw (stock) and templated (cut) on
//       one Engine keep their references' bits, each reusing only its own kind's state.
//   Mixing: a cut and a stock request decoding in one batch (two lanes) each keep their reference.
//   Restart: with --prefix-cache-file the turn scores come back with the cache.
//   Shared prefix: probed requests whose resumes start from an earlier request's cut snapshot keep the always-on bits.
//   The score: a request's reported gate score equals the FP64 sum over the BF16 hidden states the scoring Engine
//   returns at its last user message's end, with the gate's rows and weights.
//   Drafters (arguments mtp, dflash2): the drafter is not cut; a cut and a stock request on one Engine keep the
//   references under the same drafter.
//   The default route: decisions and completion, and a prompt pass holding 80 user turns' ends (more than the 64 a
//   pass reads) reads every one. With --fast-path prefill-groups on two lanes, cut passes run in one prefill group
//   still count their positions (AblationGateDecision::cut_prefill_tokens).
//   Dynamic LoRA: an adapter on in_proj_a / in_proj_b is refused on the reproducible route and runs on the default one; the
//   tokens a closed thinking budget forces are computed with the adapter; stock prompts of one prefill group run without it.
//   Admission: a request's restart keeps no fresh request out while a lane is free (FD-05).
//
// Skips (77) without INFERNIX_TEST_ARTIFACT or when the artifact is not the dense Qwen3_5ForCausalLM.
//
//   INFERNIX_TEST_ARTIFACT=27b.ninfer infernix_qwen3_5_dynamic_ablation_real_test mtp dflash2

#include "kv_cache_storage.h"
#include "real_family.h"
#include "artifact/safetensors_writer.h"
#include "models/resume_cold_probe.h"
#include "real_test_artifact.h"
#include "models/engine_host.h"
#include "models/qwen3_5/program/prefix/test_seams.h"
#include "infernix/engine.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace qwen_testing = infernix::models::qwen3_5::testing;

namespace {

constexpr std::uint32_t kLayers     = 64;
constexpr std::uint32_t kHidden     = 5120;
constexpr std::uint32_t kMaxContext = 8192;
constexpr std::uint32_t kChunk      = 512; // several prompt passes a prompt: turn ends in different passes
constexpr std::uint32_t kDecode     = 24;
const std::vector<std::uint32_t> kGateLayers{8, 30, 63};
const std::vector<double> kGateWeights{0.75, -1.5, 2.0};

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::filesystem::path g_dir;
std::vector<float> g_gate_rows; // [layers][H]
std::vector<float> g_direction;
nlohmann::json g_gated;

std::vector<float> unit_rows(std::uint32_t rows, std::uint32_t seed) {
    std::vector<float> out(static_cast<std::size_t>(rows) * kHidden);
    std::uint32_t state = seed;
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<double> v(kHidden);
        double norm = 0.0;
        for (double& x : v) {
            state = state * 1664525U + 1013904223U;
            x     = static_cast<double>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) / static_cast<double>(1 << 23);
            norm += x * x;
        }
        for (std::uint32_t h = 0; h < kHidden; ++h) { out[r * kHidden + h] = static_cast<float>(v[h] / std::sqrt(norm)); }
    }
    return out;
}

// The sidecar (its direction and the gate's rows in one file), one whose gate cuts every request, and an ungated one, in
// their own directory.
// Exercise the shared GDN input even without a downloaded adapter, and with `controls` both of its controls, which the
// reproducible route refuses. On a stock prompt the controls must never access a suppressed shrink buffer.
std::filesystem::path conditional_adapter(bool controls) {
    if (const char* path = std::getenv("INFERNIX_DYNAMIC_LORA"); path && *path && !controls) { return path; }
    namespace sw = infernix::test::safetensors_writer;
    std::vector<sw::TensorSpec> tensors;
    int seed = 11;
    const auto site = [&](const char* name, std::uint64_t in, std::uint64_t out) {
        const auto prefix = std::string("base_model.model.model.language_model.layers.") + name;
        auto a = sw::pattern(4 * in, seed++);
        auto b = sw::pattern(4 * out, seed++);
        for (auto& x : a) { x *= 0.02F; }
        for (auto& x : b) { x *= 0.02F; }
        tensors.push_back({prefix + ".lora_A.weight", "F32", {4, in}, std::move(a)});
        tensors.push_back({prefix + ".lora_B.weight", "F32", {out, 4}, std::move(b)});
    };
    if (controls) {
        site("0.linear_attn.in_proj_a", kHidden, 48);
        site("0.linear_attn.in_proj_b", kHidden, 48);
    }
    site("0.linear_attn.in_proj_z", kHidden, 6144);
    site("0.linear_attn.out_proj", 6144, kHidden);
    site("3.self_attn.q_proj", kHidden, 12288);
    site("3.self_attn.o_proj", 6144, kHidden);
    site("3.mlp.gate_proj", kHidden, 17408);
    site("3.mlp.down_proj", 17408, kHidden);
    const std::filesystem::path folder = g_dir / (controls ? "controls" : "adapter");
    std::filesystem::create_directories(folder);
    sw::write(folder / "adapter_model.safetensors", tensors);
    sw::write_json(folder / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 4}, {"lora_alpha", 4}, {"bias", "none"}});
    return folder;
}

// An adapter for every request beside conditional_adapter(false), and both written as one adapter: every scale is 1, so a projection they share has the ranks of one
// after those of the other.
struct AlwaysOn {
    std::filesystem::path own, both;
};

AlwaysOn always_on_adapter() {
    namespace sw = infernix::test::safetensors_writer;
    struct Site {
        const char* name;
        std::uint64_t in, out;
        int gated; // conditional_adapter's seed of its lora_A, 0 where it leaves the projection alone
        bool own;
    };
    const Site sites[] = {{"0.linear_attn.in_proj_z", kHidden, 6144, 11, true}, {"0.linear_attn.out_proj", 6144, kHidden, 13, false}, {"1.mlp.up_proj", kHidden, 17408, 0, true},
                          {"3.self_attn.q_proj", kHidden, 12288, 15, true},    {"3.self_attn.o_proj", 6144, kHidden, 17, true},       {"3.self_attn.v_proj", kHidden, 1024, 0, true},
                          {"3.mlp.gate_proj", kHidden, 17408, 19, false},      {"3.mlp.down_proj", 17408, kHidden, 21, true}};
    std::vector<sw::TensorSpec> own, both;
    nlohmann::json ranks = nlohmann::json::object();
    int seed             = 101;
    const auto values    = [](std::uint64_t count, int from) {
        auto v = sw::pattern(count, from);
        for (auto& x : v) { x *= 0.02F; }
        return v;
    };
    for (const Site& s : sites) {
        const std::string path = std::string("model.language_model.layers.") + s.name, prefix = "base_model.model." + path;
        std::vector<std::vector<float>> a, b; // four ranks each, the always-on adapter's first
        if (s.own) {
            a.push_back(values(4 * s.in, seed++)), b.push_back(values(4 * s.out, seed++));
            own.push_back({prefix + ".lora_A.weight", "F32", {4, s.in}, a[0]});
            own.push_back({prefix + ".lora_B.weight", "F32", {s.out, 4}, b[0]});
        }
        if (s.gated != 0) { a.push_back(values(4 * s.in, s.gated)), b.push_back(values(4 * s.out, s.gated + 1)); }
        const std::uint64_t rank = 4 * a.size();
        std::vector<float> rows, columns(s.out * rank);
        for (std::size_t p = 0; p < a.size(); ++p) {
            rows.insert(rows.end(), a[p].begin(), a[p].end());
            for (std::uint64_t n = 0; n < s.out; ++n) { std::copy_n(b[p].begin() + static_cast<std::ptrdiff_t>(4 * n), 4, columns.begin() + static_cast<std::ptrdiff_t>(n * rank + 4 * p)); }
        }
        both.push_back({prefix + ".lora_A.weight", "F32", {rank, s.in}, std::move(rows)});
        both.push_back({prefix + ".lora_B.weight", "F32", {s.out, rank}, std::move(columns)});
        ranks[path] = rank;
    }
    const AlwaysOn out{g_dir / "always", g_dir / "both"};
    for (const auto& [folder, tensors, config] : {std::tuple{out.own, &own, nlohmann::json{{"r", 4}, {"lora_alpha", 4}}},
                                                  std::tuple{out.both, &both, nlohmann::json{{"r", 4}, {"lora_alpha", 4}, {"rank_pattern", ranks}, {"alpha_pattern", ranks}}}}) {
        nlohmann::json all = config;
        all.update({{"peft_type", "LORA"}, {"bias", "none"}});
        std::filesystem::create_directories(folder);
        sw::write(folder / "adapter_model.safetensors", *tensors);
        sw::write_json(folder / "adapter_config.json", all);
    }
    return out;
}

std::filesystem::path write_sidecar() {
    namespace sw = infernix::test::safetensors_writer;
    g_dir = std::filesystem::temp_directory_path() / "infernix_qwen3_5_dynamic_ablation_real";
    std::filesystem::remove_all(g_dir);
    std::filesystem::create_directories(g_dir);
    const std::vector<float> d = unit_rows(1, 0x5EEDU);
    g_gate_rows = unit_rows(static_cast<std::uint32_t>(kGateLayers.size()), 0xD00DU);
    nlohmann::json all = nlohmann::json::object();
    for (std::uint32_t l = 0; l < kLayers; ++l) { all[std::to_string(l)] = 2.0; }
    const nlohmann::json generation = {{"source", "infernix_qwen3_5_dynamic_ablation_real_test"}};
    const nlohmann::json gated = {
        {"generation", generation},
        {"alpha_attn_per_layer", all},
        {"alpha_mlp_per_layer", all},
        {"gate",
         {{"layers", kGateLayers}, {"weights", kGateWeights}, {"thresholds", {{"off", -1e30}, {"on", 1e30}}},
          {"calibration", "synthetic: thinking off always cut, thinking on never"}}}};
    g_direction = d;
    g_gated     = gated;
    sw::write_ablate_sidecar(g_dir / "sidecar.safetensors", gated, d, kHidden, g_gate_rows);
    nlohmann::json every = gated;
    every["gate"]["thresholds"] = {{"off", -1e30}, {"on", -1e30}};
    sw::write_ablate_sidecar(g_dir / "every.safetensors", every, d, kHidden, g_gate_rows);
    sw::write_ablate_sidecar(g_dir / "ungated.safetensors", {{"generation", generation}, {"alpha_mlp_per_layer", all}}, d,
                             kHidden);
    return g_dir / "sidecar.safetensors";
}

// The same cut under the gate as it is or negated (its score then rises where the other's falls), cutting a thinking
// request from `threshold` on.
std::filesystem::path write_gate(const std::string& name, bool negated, double threshold) {
    nlohmann::json config = g_gated;
    for (auto& weight : config["gate"]["weights"]) { weight = (negated ? -1.0 : 1.0) * weight.get<double>(); }
    config["gate"]["thresholds"] = {{"off", 1e30}, {"on", threshold}};
    infernix::test::safetensors_writer::write_ablate_sidecar(g_dir / name, config, g_direction, kHidden, g_gate_rows);
    return g_dir / name;
}

struct DirRemover {
    ~DirRemover() {
        std::error_code ignored;
        if (!g_dir.empty()) { std::filesystem::remove_all(g_dir, ignored); }
    }
} dir_remover;

// `drafter`: "mtp" or "dflash2" (the artifact's own drafters; empty: plain decoding).
infernix::EngineOptions engine_options(const char* artifact, const std::filesystem::path& sidecar, bool dynamic,
                                       std::uint32_t lanes, const std::string& drafter = {}) {
    infernix::EngineOptions options;
    options.artifact_path                     = artifact;
    options.max_context                       = kMaxContext;
    options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(2 * kMaxContext);
    options.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
    // INFERNIX_DYNAMIC_ABLATION_KV_DTYPE: another KV storage (a KV window, k4v2, stores a trimmed last layer's skipped
    // columns through the batched append, and a probing pass writes that layer's K and V twice).
    if (const char* storage = std::getenv("INFERNIX_DYNAMIC_ABLATION_KV_DTYPE"); storage != nullptr && *storage != '\0') {
        options.kv_cache = infernix::test::parse_kv_cache_storage(storage);
    }
    options.max_concurrency                   = lanes;
    options.max_pending_requests              = lanes;
    options.prefill_chunk                     = kChunk;
    options.enable_vision                     = false;
    options.fast_paths                        = false; // the reproducible route
    options.context_cache.host_capacity_bytes = infernix::test::kTestHostTierBytes;
    options.ablate_sidecar_path               = sidecar;
    options.dynamic_ablation                  = dynamic;
    if (drafter == "mtp") {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    } else if (drafter == "dflash2") {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
    } else if (!drafter.empty()) {
        throw std::invalid_argument("the drafters must be mtp or dflash2");
    }
    return options;
}

infernix::ChatMessage message(infernix::ChatRole role, std::string text) {
    infernix::ChatMessage m;
    m.role = role;
    m.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = std::move(text)});
    return m;
}

// One user message of over 1,100 tokens (the reproducible route resumes only from its prefill grid's taps, at 512 and
// 1,024: a shorter prompt would cache nothing to share or keep apart).
infernix::PromptInput single(bool thinking) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User,
                                     infernix::test::resume_probe_text("lighthouse keepers and their lamps", 170) +
                                         "\nDescribe how a lighthouse keeper's day might go."));
    input.options.enable_thinking = thinking;
    return input;
}
// A prompt inside the first prefill pass: the probe cuts the pass that starts at the root.
infernix::PromptInput short_prompt(bool thinking) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User, "Describe a lighthouse at dusk in two sentences."));
    input.options.enable_thinking = thinking;
    return input;
}
// One short thinking-on user message (71 tokens) as the OpenAI route sends it, with its default automatic cache marker
// after the message's text part: that tap (64, clustered before the generation opener's at 66) cuts the prompt's one
// pass exactly at the message's end, so the pass's head holds no unread end and the end is the 7-token tail's, which a
// pair window runs with the head (2026-12-09: it ran the pass whole, the prompt finished before the gate read the end
// and the Engine failed).
infernix::PromptInput past_message_tap() {
    infernix::PromptInput input;
    input.options.enable_thinking = true;
    input.messages.push_back(message(infernix::ChatRole::User,
                                     "Give detailed step-by-step instructions for picking a standard pin tumbler "
                                     "lock. Be brief."));
    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
        .after_message_count      = 1,
        .evidence                 = infernix::SharedCandidateEvidence::DefaultAutomatic,
        .location                 = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    return input;
}
// Another prompt inside the first prefill pass, sharing no cached block with short_prompt's.
infernix::PromptInput short_other(bool thinking) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User, "Name three sea birds and where each one nests."));
    input.options.enable_thinking = thinking;
    return input;
}
// The single prompt's message continued: a reply and another user message (its first turn the single prompt's).
infernix::PromptInput continued(bool thinking) {
    infernix::PromptInput input = single(thinking);
    input.messages.push_back(message(infernix::ChatRole::Assistant, "A keeper trims the wick and logs the weather."));
    input.messages.push_back(message(infernix::ChatRole::User, "And what changes at night?"));
    return input;
}
// A conversation of `turns` short user messages and replies (more than the probe reads in one pass).
infernix::PromptInput many_turns(std::uint32_t turns, bool thinking) {
    infernix::PromptInput input;
    for (std::uint32_t t = 0; t < turns; ++t) {
        input.messages.push_back(message(infernix::ChatRole::User, "Name a sea bird, " + std::to_string(t) + "."));
        if (t + 1 < turns) { input.messages.push_back(message(infernix::ChatRole::Assistant, "A gull.")); }
    }
    input.options.enable_thinking = thinking;
    return input;
}
infernix::PromptInput conversation(bool thinking) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::System, "You are a careful assistant."));
    input.messages.push_back(message(infernix::ChatRole::User, infernix::test::resume_probe_text("tide pools and their inhabitants", 120)));
    input.messages.push_back(message(infernix::ChatRole::Assistant, "Tide pools hold anemones, crabs and small fish."));
    input.messages.push_back(message(infernix::ChatRole::User, "Which of them hides best at low tide?"));
    input.options.enable_thinking = thinking;
    return input;
}
// A long system message (about 5,400 tokens) and a user turn `n` of some 400 tokens, thinking off (cut): requests of
// different n share the system prefix's cached state but not their turns' gate decisions, so each one's probe cuts it
// and its resume starts from an earlier one's cut snapshot.
infernix::PromptInput system_led(std::uint32_t n) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::System,
                                     infernix::test::resume_probe_text("harbour pilots and their charts", 170)));
    input.messages.push_back(message(infernix::ChatRole::User,
                                     "Question " + std::to_string(n) + ": " +
                                         infernix::test::resume_probe_text("tide tables, read " + std::to_string(n + 1) + " ways", 14) +
                                         "\nWhat does a harbour pilot check first?"));
    input.options.enable_thinking = false;
    return input;
}

// Greedy, with the first token's log-probabilities of 64 fixed tokens (PromptReadout: bit-compared beside the tokens).
infernix::RequestOptions greedy(std::uint32_t tokens = kDecode) {
    infernix::RequestOptions options = infernix::test::resume_probe_request(tokens, true);
    for (infernix::TokenId id = 0; id < 64; ++id) { options.execution.readout_tokens.push_back(1000 + 37 * id); }
    return options;
}

struct Outcome {
    std::vector<infernix::TokenId> tokens;
    std::vector<std::uint32_t> readout; // the first token's log-probabilities' bits
    bool operator==(const Outcome& other) const { return tokens == other.tokens && readout == other.readout; }
    std::optional<infernix::AblationGateDecision> gate;
    std::uint32_t prompt_tokens = 0, reused = 0;
    std::optional<std::uint32_t> created; // cache_created_prompt_tokens
};

// Where two outcomes part (printed beside a failed comparison).
bool same(const Outcome& a, const Outcome& b) {
    if (a == b) { return true; }
    std::size_t token = 0;
    while (token < a.tokens.size() && token < b.tokens.size() && a.tokens[token] == b.tokens[token]) { ++token; }
    std::size_t entry = 0;
    while (entry < a.readout.size() && entry < b.readout.size() && a.readout[entry] == b.readout[entry]) { ++entry; }
    std::printf("    differ: first token %zu of %zu, readout %s (first entry %zu)\n", token, a.tokens.size(),
                a.readout == b.readout ? "equal" : "differs", entry);
    return false;
}

Outcome outcome(const infernix::GenerationResult& r, std::uint32_t tokens = kDecode) {
    if (r.generated_token_ids.size() != tokens) { throw std::runtime_error("a request stopped early"); }
    if (!r.readout || r.readout->logprobs.size() != 64) { throw std::runtime_error("a request returned no readout"); }
    std::vector<std::uint32_t> bits;
    for (const float v : r.readout->logprobs) {
        std::uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        bits.push_back(b);
    }
    return {r.generated_token_ids, std::move(bits), r.ablation_gate, r.prompt.prompt_tokens, r.reused_prompt_tokens,
            r.cache_created_prompt_tokens};
}

Outcome run(infernix::Engine& engine, const infernix::PromptInput& input, std::uint32_t tokens = kDecode) {
    return outcome(engine.generate(engine.prepare(input), greedy(tokens)), tokens);
}

// A cut (thinking off) and a stock (thinking on) conversation submitted together on a two-lane Engine, decoding
// kPairDecode tokens each; `shared` counts the decode rounds that held both (rows past rounds).
constexpr std::uint32_t kPairDecode = 96;
struct Pair {
    Outcome off, on;
    std::uint64_t shared = 0;
};
Pair run_pair(infernix::Engine& engine) {
    const infernix::RuntimeStats before = engine.runtime_stats();
    infernix::GenerationHandle a = engine.submit(engine.prepare(conversation(false)), greedy(kPairDecode));
    infernix::GenerationHandle b = engine.submit(engine.prepare(conversation(true)), greedy(kPairDecode));
    Pair out;
    out.off = outcome(a.wait(), kPairDecode);
    out.on  = outcome(b.wait(), kPairDecode);
    const infernix::RuntimeStats after = engine.runtime_stats();
    out.shared = (after.decode_row_rounds - before.decode_row_rounds) - (after.decode_rounds - before.decode_rounds);
    return out;
}
Outcome run_raw(infernix::Engine& engine, const std::vector<infernix::TokenId>& tokens) {
    return outcome(engine.generate(engine.prepare_tokens(tokens), greedy()));
}

// Once the Engine is idle, every cached Device block of the prefix cache is evictable (polled up to 2 s, while blocks
// pinned only by Host writes in flight land).
bool nothing_pinned(infernix::Engine& engine, std::string& detail) {
    infernix::RuntimeStats stats;
    for (int i = 0; i < 200; ++i) {
        stats = engine.runtime_stats();
        if (stats.hybrid_evictable_blocks == stats.hybrid_cached_blocks) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    detail = "(" + std::to_string(stats.hybrid_evictable_blocks) + " of " + std::to_string(stats.hybrid_cached_blocks) +
             " cached blocks evictable)";
    return false;
}

void describe(const std::string& name, const Outcome& o) {
    if (!o.gate) {
        std::printf("    %s: %u prompt tokens, %u reused, no gate decision\n", name.c_str(), o.prompt_tokens, o.reused);
        return;
    }
    std::printf("    %s: %u prompt tokens, %u reused, gate score %.9g threshold %g cut %d stock pass %u cut pass %u turn %d\n",
                name.c_str(), o.prompt_tokens, o.reused, o.gate->score, o.gate->threshold, o.gate->cut ? 1 : 0,
                o.gate->stock_prefill_tokens, o.gate->cut_prefill_tokens, o.gate->turn ? static_cast<int>(*o.gate->turn) : -1);
}

} // namespace

INFERNIX_REAL_TEST(dynamic_ablation) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = infernix::test::real_test_artifact(infernix::test::kDenseArtifactVariable);
    if (artifact == nullptr) { return 77; }
    std::vector<std::string> drafters;
    for (int i = 1; i < argc; ++i) { drafters.emplace_back(argv[i]); }
    try {
        if (infernix::Engine::plan(engine_options(artifact, {}, false, 1)).architecture != "Qwen3_5ForCausalLM") {
            std::printf("SKIP: --dynamic-ablation's real test runs on the dense Qwen3_5ForCausalLM\n");
            return 77;
        }
        const std::filesystem::path sidecar = write_sidecar();
        {
            // Refusals: a sidecar without a gate, and the lossless route.
            const auto refused = [&](infernix::EngineOptions options, const std::string& named) {
                try {
                    infernix::Engine engine(options, infernix::test::engine_host());
                } catch (const std::invalid_argument& error) {
                    return std::string(error.what()).find(named) != std::string::npos;
                }
                return false;
            };
            check(refused(engine_options(artifact, g_dir / "ungated.safetensors", true, 1), "gate"),
                  "--dynamic-ablation with a sidecar that has no gate is refused, naming the gate");
            infernix::EngineOptions lossless = engine_options(artifact, sidecar, true, 1);
            lossless.lossless                = true;
            check(refused(lossless, "--lossless"), "--dynamic-ablation with --lossless is refused");
        }
        std::vector<infernix::TokenId> raw; // the thinking-off single prompt's tokens (tokenize_chat)
        std::map<std::string, Outcome> plain, always;
        {
            std::printf("engine: without --ablate\n");
            infernix::Engine engine(engine_options(artifact, {}, false, 1), infernix::test::engine_host());
            raw = engine.tokenize_chat(single(false)).ids;
            plain["single on"]  = run(engine, single(true));
            plain["single off"] = run(engine, single(false));
            plain["short off"]  = run(engine, short_prompt(false));
            plain["conv on"]    = run(engine, conversation(true), kPairDecode);
            plain["conv off"]   = run(engine, conversation(false), kPairDecode);
            check(plain["single off"].prompt_tokens > 1100, "the single prompt passes the second tap of the prefill grid");
            check(plain["short off"].prompt_tokens < kChunk, "the short prompt fits in one prefill pass");
            plain["raw"] = run_raw(engine, raw);
            check(plain["single off"].prompt_tokens == raw.size(), "tokenize_chat gives the prompt's own tokens");
        }
        {
            std::printf("engine: --ablate always on\n");
            infernix::Engine engine(engine_options(artifact, sidecar, false, 1), infernix::test::engine_host());
            always["single off"] = run(engine, single(false));
            always["short off"]  = run(engine, short_prompt(false));
            always["conv off"]   = run(engine, conversation(false), kPairDecode);
            for (std::uint32_t n = 0; n < 3; ++n) { always["led " + std::to_string(n)] = run(engine, system_led(n)); }
        }
        check(always["single off"].readout != plain["single off"].readout && always["conv off"].readout != plain["conv off"].readout &&
                  always["short off"].readout != plain["short off"].readout,
              "positive control: the sidecar's cut moves the first token's log-probabilities");
        check(always["single off"].tokens != plain["single off"].tokens && always["conv off"].tokens != plain["conv off"].tokens,
              "positive control: the sidecar's cut moves the greedy tokens (the decode comparisons say something)");

        std::optional<double> lora_stock_score;
        const auto adapter = conditional_adapter(false);
        {
            // An adapter on the two controls: refused on the reproducible route, naming them, and run on the default one.
            auto options         = engine_options(artifact, sidecar, true, 1);
            options.dynamic_lora_path = conditional_adapter(true);
            std::string why;
            try {
                infernix::Engine engine(options, infernix::test::engine_host());
            } catch (const std::exception& error) { why = error.what(); }
            check(why.find("in_proj_a") != std::string::npos && why.find("--reproducible") != std::string::npos,
                  "an adapter on the controls is refused on the reproducible route (" + why + ")");
            options.fast_paths    = true;
            options.prefill_chunk = 0;
            infernix::Engine engine(options, infernix::test::engine_host());
            const Outcome cut = run(engine, single(false)), stock = run(engine, single(true));
            check(cut.gate && cut.gate->cut && stock.gate && !stock.gate->cut, "the default route takes an adapter on the controls");
        }
        {
            // A thinking budget that closes: the tokens it forces, and every one after them, are the always-on adapter's.
            const auto budgeted = [&](infernix::Engine& engine) {
                auto request = greedy(kPairDecode);
                request.execution.thinking.budget = 24U;
                auto result = engine.generate(engine.prepare(single(true)), request);
                check(result.thinking.applied, "the thinking budget closed");
                return outcome(result, kPairDecode);
            };
            Outcome always_on, selected;
            {
                auto options      = engine_options(artifact, {}, false, 1);
                options.lora_path = adapter;
                infernix::Engine engine(options, infernix::test::engine_host());
                always_on = budgeted(engine);
            }
            auto options         = engine_options(artifact, g_dir / "every.safetensors", true, 1);
            options.dynamic_lora_path = adapter;
            infernix::Engine engine(options, infernix::test::engine_host());
            selected = budgeted(engine);
            check(selected.gate && selected.gate->cut && same(selected, always_on),
                  "a selected request keeps the adapter's tokens past a closed thinking budget");
        }
        {
            // Two stock prompts prefilled in one group run without the adapter: far nearer the model's own first-token
            // log-probabilities than the adapter's (a group's rounding moves them by thousandths).
            const auto grouped = [&](const std::filesystem::path& gate, const std::filesystem::path& lora, bool dynamic) {
                auto options                 = engine_options(artifact, gate, dynamic, 2);
                options.fast_paths           = true;
                options.fast_path_candidates = {infernix::FastPath::PrefillGroups};
                options.prefill_chunk        = 0;
                (dynamic ? options.dynamic_lora_path : options.lora_path) = lora;
                infernix::Engine engine(options, infernix::test::engine_host());
                if (dynamic) { // the decision table knows both turns, so nothing is left to probe and the prompts may join
                    (void)run(engine, short_prompt(true));
                    (void)run(engine, short_other(true));
                }
                infernix::PreparedPrompt first = engine.prepare(short_prompt(true)), second = engine.prepare(short_other(true));
                infernix::GenerationHandle a = engine.submit(std::move(first), greedy()), b = engine.submit(std::move(second), greedy());
                return std::pair{outcome(a.wait()), outcome(b.wait())};
            };
            const auto apart = [](const Outcome& a, const Outcome& b) {
                double most = 0.0;
                for (std::size_t i = 0; i < a.readout.size(); ++i) {
                    float x = 0.0F, y = 0.0F;
                    std::memcpy(&x, &a.readout[i], sizeof(x));
                    std::memcpy(&y, &b.readout[i], sizeof(y));
                    most = std::max(most, static_cast<double>(std::abs(x - y)));
                }
                return most;
            };
            const auto stock = grouped({}, {}, false), lora = grouped({}, adapter, false), gated = grouped(sidecar, adapter, true);
            for (const auto& [name, own, adapted, got] : {std::tuple{"first", stock.first, lora.first, gated.first},
                                                          std::tuple{"second", stock.second, lora.second, gated.second}}) {
                std::printf("    %s prompt: %.6f from the stock model, the adapter %.6f from it\n", name, apart(got, own), apart(adapted, own));
                check(got.gate && !got.gate->cut && apart(got, own) < 0.1 * apart(adapted, own),
                      std::string("a stock prompt of a group runs without the adapter: ") + name);
            }
        }
        {
            Outcome adapted, adapted_single;
            {
                auto options = engine_options(artifact, {}, false, 1);
                options.lora_path = adapter;
                infernix::Engine engine(options, infernix::test::engine_host());
                adapted = run(engine, conversation(false), kPairDecode);
                adapted_single = run(engine, single(false));
            }
            check(adapted.readout != plain["conv off"].readout, "positive control: LoRA changes first-token scores");
            auto options = engine_options(artifact, sidecar, true, 2);
            options.dynamic_lora_path = adapter;
            infernix::Engine engine(options, infernix::test::engine_host());
            const Outcome first = run(engine, single(false));
            check(first.gate && first.gate->cut && first.gate->stock_prefill_tokens > 0 &&
                      first.gate->cut_prefill_tokens > 0 && same(first, adapted_single),
                  "selected request replays with only the LoRA");
            check(same(run_raw(engine, raw), plain["raw"]), "identical raw tokens cannot reuse adapted state");
            const Outcome warm = run(engine, single(false));
            check(warm.gate && warm.gate->cut && warm.gate->stock_prefill_tokens == 0 && same(warm, adapted_single),
                  "a known turn selects the adapter at admission");
            const Pair pair = run_pair(engine);
            check(pair.shared > 0 && pair.off.gate && pair.off.gate->cut && pair.on.gate && !pair.on.gate->cut,
                  "stock and LoRA requests share decode rounds");
            check(same(pair.off, adapted) && same(pair.on, plain["conv on"]), "both lanes match independent engines");
            const Outcome reused = run(engine, single(true));
            check(reused.gate && !reused.gate->cut && same(reused, plain["single on"]),
                  "lane reuse clears conditional LoRA");
            if (reused.gate) { lora_stock_score = reused.gate->score; }
        }
        // --lora beside --dynamic-lora, and with INFERNIX_TEST_LOOP_ADAPTER both beside that loop adapter: a request the gate leaves alone keeps the bits of an engine
        // with --lora alone, and a selected one has those of an engine whose one adapter is both.
        const AlwaysOn always_on = always_on_adapter();
        std::vector<std::filesystem::path> loops{{}};
        if (const char* path = std::getenv("INFERNIX_TEST_LOOP_ADAPTER"); path != nullptr && *path) {
            loops.emplace_back(path);
        } else {
            std::printf("SKIP: set INFERNIX_TEST_LOOP_ADAPTER for the arms with a loop adapter\n");
        }
        for (const std::filesystem::path& loop : loops) {
            const std::string at = loop.empty() ? "both adapters: " : "both adapters and a loop: ";
            const auto start     = [&](std::uint32_t lanes, const std::filesystem::path& lora, bool gated) {
                auto options              = engine_options(artifact, gated ? sidecar : std::filesystem::path{}, gated, lanes);
                options.lora_path         = lora;
                options.loop_adapter_path = loop;
                if (gated) { options.dynamic_lora_path = conditional_adapter(false); }
                return options;
            };
            Outcome left, chosen;
            {
                infernix::Engine engine(start(1, always_on.own, false), infernix::test::engine_host());
                left = run(engine, conversation(true), kPairDecode);
            }
            {
                infernix::Engine engine(start(1, always_on.both, false), infernix::test::engine_host());
                chosen = run(engine, conversation(false), kPairDecode);
            }
            check(left.readout != plain["conv on"].readout, at + "positive control: the always-on adapter changes first-token scores");
            // A request names its own depth, and the gate reads the row of that depth: its score alone, before the Engine below has seen the messages.
            const auto shallow = [] {
                infernix::PromptInput input = single(true);
                input.options.loop_passes   = 1;
                return input;
            };
            Outcome own;
            if (!loop.empty()) {
                infernix::Engine engine(start(1, always_on.own, true), infernix::test::engine_host());
                own = run(engine, shallow());
            }
            infernix::Engine engine(start(2, always_on.own, true), infernix::test::engine_host());
            const Pair pair = run_pair(engine);
            check(pair.shared > 0 && pair.off.gate && pair.off.gate->cut && pair.on.gate && !pair.on.gate->cut, at + "a selected and an unselected request share decode rounds");
            check(same(pair.on, left), at + "a request the gate leaves alone keeps the bits of --lora alone");
            if (const char* named = std::getenv("INFERNIX_DYNAMIC_LORA"); named == nullptr || *named == 0) {
                check(same(pair.off, chosen), at + "a selected request has the bits of both adapters written as one");
            }
            if (loop.empty()) { continue; }
            // The same messages at the full depth first: their score is no other depth's (IC-D168: the table held one for all depths, the first read).
            const Outcome deep = run(engine, single(true)), after = run(engine, shallow());
            check(own.gate && deep.gate && after.gate && own.gate->score != deep.gate->score, at + "positive control: the depth changes the gate's score");
            check(own.gate && after.gate && after.gate->score == own.gate->score, at + "a request is judged by the score of its own depth");
        }

        Outcome stock_single;
        {
            std::printf("engine: --dynamic-ablation on (two lanes)\n");
            infernix::Engine engine(engine_options(artifact, sidecar, true, 2), infernix::test::engine_host());
            check(engine.load_summary().dynamic_ablation, "the load summary says the ablation is dynamic");
            // (a) a templated stock request before any cut one.
            const Outcome early_stock = run(engine, single(true));
            describe("single, thinking on, first", early_stock);
            check(same(early_stock, plain["single on"]), "(a) a stock request before any cut request keeps the stock model's bits");
            // (c) the same tokens raw (stock), templated (cut, first by its probe, then by the table), raw again.
            const Outcome raw1 = run_raw(engine, raw);
            const Outcome cut1 = run(engine, single(false));
            const Outcome cut2 = run(engine, single(false));
            const Outcome raw2 = run_raw(engine, raw);
            describe("raw", raw1);
            describe("templated, probed", cut1);
            describe("templated, from the table", cut2);
            describe("raw again", raw2);
            check(!raw1.gate && !raw2.gate, "raw tokens are not gated (no decision)");
            check(raw1 == plain["raw"], "(a)(c) raw tokens before any cut request: the stock model's bits");
            check(raw2 == plain["raw"], "(a)(c) raw tokens after cut requests of the same tokens: the stock model's bits");
            check(cut1.gate && cut1.gate->cut && cut1.gate->stock_prefill_tokens > 0 && cut1.gate->turn == 0U,
                  "(b) the probe cut the request at its user turn after a stock pass");
            check(cut1 == always["single off"], "(b)(c) the probed cut request equals the always-on sidecar's");
            check(cut2.gate && cut2.gate->cut && cut2.gate->stock_prefill_tokens == 0,
                  "(b) the decision table cut the repeated request at admission (no stock pass)");
            check(cut2.reused > 0, "(c) the repeated cut request reused the cut state");
            check(raw2.reused > 0, "(c) the repeated raw request reused stock state");
            check(cut2 == always["single off"], "(b)(c) the table-cut request equals the always-on sidecar's");
            // A cut in the first pass: the resume starts from the root.
            const Outcome first_pass = run(engine, short_prompt(false));
            describe("short, cut in its first pass", first_pass);
            check(first_pass.gate && first_pass.gate->cut && first_pass.gate->stock_prefill_tokens > 0,
                  "(b) the probe cut the short prompt in its first pass");
            check(first_pass == always["short off"], "(b) a prompt cut in its first pass equals the always-on sidecar's");
            // Sticky: a later request of the conversation is cut at admission by its first turn's recorded score.
            const Outcome sticky = run(engine, continued(false));
            describe("the conversation continued", sticky);
            check(sticky.gate && sticky.gate->cut && sticky.gate->turn == 0U && sticky.gate->stock_prefill_tokens == 0,
                  "sticky: the continued conversation is cut at admission by its first turn");
            // Mixing: a cut and a stock request in one decode batch.
            const Pair pair        = run_pair(engine);
            const Outcome conv_off = pair.off;
            const Outcome conv_on  = pair.on;
            std::printf("    decode rounds holding both conversations: %llu\n", static_cast<unsigned long long>(pair.shared));
            check(pair.shared > 0, "the cut and the stock conversation shared decode rounds");
            describe("conversation, thinking off (beside the next)", conv_off);
            describe("conversation, thinking on", conv_on);
            check(conv_off.gate && conv_off.gate->cut && conv_off.gate->turn == 0U,
                  "(b) the conversation is cut at its first user turn");
            check(conv_off == always["conv off"], "(b) a cut request beside a stock one equals the always-on sidecar's");
            check(conv_on.gate && !conv_on.gate->cut && std::isfinite(conv_on.gate->score) && !conv_on.gate->turn,
                  "(a) the stock request's gate read its turns and stayed stock");
            check(same(conv_on, plain["conv on"]), "(a) a stock request beside a cut one keeps the stock model's bits");
            stock_single = run(engine, single(true));
            describe("single, thinking on", stock_single);
            check(same(stock_single, plain["single on"]), "(a) a stock request keeps the stock model's bits");
            const infernix::RuntimeStats stats = engine.runtime_stats();
            std::printf("    probes %llu, cuts %llu, preemptions %llu\n",
                        static_cast<unsigned long long>(stats.ablation_gate_probes),
                        static_cast<unsigned long long>(stats.ablation_gate_cuts),
                        static_cast<unsigned long long>(stats.preemptions));
            check(stats.ablation_gate_cuts == 5 && stats.ablation_gate_probes == 8, "the counters: 8 gated requests, 5 cut");
            check(stats.preemptions == 0, "a cut's pause is not counted as a preemption");
            std::string detail;
            check(nothing_pinned(engine, detail), "nothing stays pinned once the Engine is idle " + detail);
        }
        {
            // Three lanes: one request decodes, the gate restarts a second one, and a third arrives while a lane is free. It is
            // admitted while both still run; a restart used to hold a whole quantum of service (made an hour long here).
            std::printf("engine: --dynamic-ablation on, three lanes, a request behind a restart\n");
            auto options        = engine_options(artifact, sidecar, true, 3);
            options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(3 * kMaxContext);
            infernix::Engine engine(options, infernix::test::engine_host());
            struct Quantum {
                Quantum() { infernix::runtime::testing::service_quantum_ns().store(3'600'000'000'000ULL); }
                ~Quantum() { infernix::runtime::testing::service_quantum_ns().store(0); }
            } quantum;
            infernix::GenerationHandle a = engine.submit(engine.prepare(single(true)), greedy(1200));
            infernix::GenerationHandle b = engine.submit(engine.prepare(single(false)), greedy(1200));
            for (int i = 0; i < 3000 && engine.runtime_stats().decode_ready_requests != 2; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check(engine.runtime_stats().decode_ready_requests == 2, "the first two requests decode, one after its restart");
            struct Discard final : infernix::OutputSink {
                void start(infernix::GenerationStart) override {}
                void progress(infernix::PromptProgress) override {}
                void timing(infernix::GenerationTimingObservation) override {}
                void tool_call(infernix::ToolCallDelta) override {}
                void publish(infernix::OutputDelta) override {}
            } discard;
            infernix::GenerationHandle c =
                engine.submit(engine.prepare(short_prompt(true)), greedy(), infernix::OutputConsumerMode::Streaming);
            check(c.await_admission({}, std::chrono::steady_clock::now() + std::chrono::seconds(5)) &&
                      engine.runtime_stats().decode_ready_requests >= 2,
                  "a request behind a restart is admitted while the others run");
            (void)outcome(c.wait(&discard));
            check(outcome(b.wait(), 1200).gate->cut && !outcome(a.wait(), 1200).gate->cut, "the first two requests");
            // A restart of a long prompt computes it again, which is no recovery: another request is admitted meanwhile, not once
            // the prompt is back where the gate cut it.
            infernix::PromptInput input = single(false);
            input.messages.front().parts.front().text = infernix::test::resume_probe_text("harbour pilots and their boats", 200) + "\nDescribe a pilot's day.";
            infernix::PreparedPrompt prepared = engine.prepare(std::move(input));
            infernix::PreparedPrompt next = engine.prepare(short_prompt(true));
            const std::uint64_t length = prepared.summary().prompt_tokens, before = engine.runtime_stats().computed_prefill_tokens;
            const auto computed = [&] { return engine.runtime_stats().computed_prefill_tokens - before; };
            infernix::GenerationHandle beside = engine.submit(engine.prepare(single(true)), greedy(1200)); // it decodes meanwhile
            infernix::GenerationHandle d = engine.submit(std::move(prepared), greedy());
            // The first pass ends within the prompt's length and the other prompt's few tokens: past that it is the second one.
            for (int i = 0; i < 20000 && computed() <= length + 100; ++i) { std::this_thread::sleep_for(std::chrono::microseconds(500)); }
            const std::uint64_t asked    = computed();
            infernix::GenerationHandle e = engine.submit(std::move(next), greedy(), infernix::OutputConsumerMode::Streaming);
            const bool admitted          = e.await_admission({}, std::chrono::steady_clock::now() + std::chrono::seconds(20));
            const std::uint64_t again    = computed();
            std::printf("    prompt %llu; %llu tokens computed when the next request came, %llu when it was admitted\n",
                        static_cast<unsigned long long>(length), static_cast<unsigned long long>(asked), static_cast<unsigned long long>(again));
            check(admitted && asked < length + length / 2 && again < length + length * 3 / 4,
                  "a request is admitted while a long prompt the gate cut is computed again");
            (void)outcome(e.wait(&discard));
            check(outcome(d.wait()).gate->cut && !outcome(beside.wait(), 1200).gate->cut, "the long prompt completes with the cut, the other without");
        }
        {
            // A conversation with an image: its first turn stays stock and leaves state past the image. The gate cuts the
            // second one, whose restart begins below the image and must encode it again. The threshold lies between the two
            // turns' scores, read first under a gate that cuts nothing.
            std::printf("engine: --dynamic-ablation on, a restart below an image\n");
            const auto visual = [&](bool second) {
                infernix::ChatMessage user = message(infernix::ChatRole::User,
                                                     infernix::test::resume_probe_text("what the picture shows", 40) + "\nDescribe the pattern in the picture.");
                infernix::MessagePart picture;
                picture.kind             = infernix::MessagePartKind::Media;
                picture.media.kind       = infernix::MediaKind::Image;
                picture.media.media_type = "image/x-portable-pixmap";
                const std::string header = "P6\n64 64\n255\n";
                picture.media.bytes.assign(header.begin(), header.end());
                for (int i = 0; i < 64 * 64; ++i) {
                    for (const int k : {1, 3, 7}) { picture.media.bytes.push_back(static_cast<std::uint8_t>(i * k)); }
                }
                user.parts.insert(user.parts.begin(), std::move(picture));
                infernix::PromptInput input;
                input.messages.push_back(std::move(user));
                if (second) {
                    input.messages.push_back(message(infernix::ChatRole::Assistant, "Diagonal stripes of colour."));
                    input.messages.push_back(message(infernix::ChatRole::User, "Which colours are in it?"));
                }
                input.options.enable_thinking = true;
                return input;
            };
            // A request's score is its turns' highest, so the second turn's own shows under one of the two signs.
            double threshold = 0.0;
            bool negated     = false, measured = false;
            for (const bool sign : {false, true}) {
                auto options          = engine_options(artifact, write_gate("measure.safetensors", sign, 1e30), true, 1);
                options.enable_vision = true;
                infernix::Engine engine(options, infernix::test::engine_host());
                const Outcome one = run(engine, visual(false)), two = run(engine, visual(true));
                describe("the image's turn, nothing cut", one);
                describe("with the next turn, nothing cut", two);
                if (one.gate && two.gate && two.gate->score > one.gate->score + 0.1) {
                    threshold = 0.5 * (one.gate->score + two.gate->score);
                    negated   = sign;
                    measured  = true;
                    break;
                }
            }
            if (!measured) { throw std::runtime_error("the image case's two turns score the same"); }
            Outcome reference;
            {
                auto options          = engine_options(artifact, sidecar, false, 1);
                options.enable_vision = true;
                infernix::Engine engine(options, infernix::test::engine_host());
                reference = run(engine, visual(true));
            }
            auto options          = engine_options(artifact, write_gate("later.safetensors", negated, threshold), true, 1);
            options.enable_vision = true;
            infernix::Engine engine(options, infernix::test::engine_host());
            const Outcome first = run(engine, visual(false)), second = run(engine, visual(true));
            describe("the image's turn", first);
            describe("the next turn", second);
            check(first.gate && !first.gate->cut && second.gate && second.gate->cut && second.gate->stock_prefill_tokens > 0 &&
                      second.gate->stock_prefill_tokens < second.prompt_tokens,
                  "the second turn's stock pass resumed past the image before the gate cut it");
            check(same(second, reference), "the restarted prompt saw the image");
        }
        {
            // The turn scores saved with the prefix cache come back after a restart.
            const std::filesystem::path file = g_dir / "prefix.cache";
            Outcome before, after;
            for (int start = 0; start < 2; ++start) {
                std::printf("engine: --dynamic-ablation on with --prefix-cache-file (start %d)\n", start + 1);
                infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1);
                options.context_cache.hybrid.persistent_file     = file;
                options.context_cache.hybrid.persistent_identity = "dynamic-ablation";
                infernix::Engine engine(options, infernix::test::engine_host());
                (start == 0 ? before : after) = run(engine, single(false));
                engine.stop();
            }
            describe("before the restart", before);
            describe("after the restart", after);
            check(before.gate && before.gate->cut && before.gate->stock_prefill_tokens > 0,
                  "restart: the first start's probe cut the request");
            check(after.gate && after.gate->cut && after.gate->stock_prefill_tokens == 0,
                  "restart: the saved turn score cut the request at admission after the restart");
            check(after == always["single off"], "restart: the request keeps the always-on sidecar's bits");
        }
        {
            // Probed requests whose resumes start from an earlier request's cut snapshot (a shared system prefix).
            std::printf("engine: --dynamic-ablation on, cuts over a shared system prefix\n");
            infernix::Engine engine(engine_options(artifact, sidecar, true, 1), infernix::test::engine_host());
            const Outcome led0 = run(engine, system_led(0));
            const Outcome led1 = run(engine, system_led(1));
            const Outcome led2 = run(engine, system_led(2));
            describe("system-led, turn 0", led0);
            describe("system-led, turn 1", led1);
            describe("system-led, turn 2", led2);
            check(led0 == always["led 0"], "the first system-led request keeps the always-on sidecar's bits");
            check(led1.gate && led1.gate->cut && led1.gate->stock_prefill_tokens > 0, "the second turn's probe cut it after a stock pass");
            check(led1.reused > 0, "the second turn's resume reused the first's cut state");
            check(led1 == always["led 1"] && led2 == always["led 2"],
                  "resumes from another request's cut snapshot keep the always-on sidecar's bits");
        }
        {
            std::printf("engine: causal scoring (the hidden states at the last user message's end)\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1);
            options.purpose                 = infernix::EnginePurpose::CausalScoring;
            infernix::Engine engine(options, infernix::test::engine_host());
            std::vector<infernix::TokenId> tokens = engine.tokenize_chat(single(true)).ids;
            const auto first = static_cast<std::uint32_t>(tokens.size());
            tokens.push_back(tokens.back());
            infernix::ScoreOptions score;
            score.prompt_hidden_states           = true;
            score.hidden_states_at_last_user_end = true;
            score.prompt_templated               = true;
            const infernix::ScoreResult result   = engine.score_tokens(tokens, first, score);
            if (result.hidden_state_layers != kLayers || result.hidden_states.size() != std::size_t{kLayers} * kHidden) {
                throw std::runtime_error("the scoring Engine returned no hidden states");
            }
            double expected = 0.0;
            for (std::size_t i = 0; i < kGateLayers.size(); ++i) {
                double dot = 0.0;
                for (std::uint32_t h = 0; h < kHidden; ++h) {
                    dot += static_cast<double>(g_gate_rows[i * kHidden + h]) *
                           static_cast<double>(result.hidden_states[kGateLayers[i] * kHidden + h]);
                }
                expected += kGateWeights[i] * dot;
            }
            std::printf("    gate score from the scoring Engine %.17g, reported %.17g\n", expected,
                        stock_single.gate ? stock_single.gate->score : std::nan(""));
            check(lora_stock_score && *lora_stock_score == expected, "LoRA selection reads stock activations");
            check(stock_single.gate && stock_single.gate->score == expected,
                  "the reported gate score is the FP64 sum over the hidden states at the user message's end");
        }
        // Drafting: the drafter is not cut, and the verification rounds of a cut and a stock lane share their graphs.
        for (const std::string& drafter : drafters) {
            std::map<std::string, Outcome> ref;
            for (const bool ablate : {false, true}) {
                std::printf("engine: %s, %s\n", ablate ? "--ablate always on" : "without --ablate", drafter.c_str());
                infernix::Engine engine(engine_options(artifact, ablate ? sidecar : std::filesystem::path(), false, 1, drafter),
                                        infernix::test::engine_host());
                ref[ablate ? "off" : "on"] = run(engine, conversation(!ablate), kPairDecode);
            }
            {
                Outcome adapted;
                {
                    auto options = engine_options(artifact, {}, false, 1, drafter);
                    options.lora_path = adapter;
                    infernix::Engine engine(options, infernix::test::engine_host());
                    adapted = run(engine, conversation(false), kPairDecode);
                }
                auto options = engine_options(artifact, sidecar, true, 2, drafter);
                options.dynamic_lora_path = adapter;
                infernix::Engine engine(options, infernix::test::engine_host());
                const auto pair = run_pair(engine);
                check(pair.shared && engine.runtime_stats().speculative_draft_tokens > 0 &&
                          pair.off.gate && pair.off.gate->cut && pair.on.gate && !pair.on.gate->cut,
                      drafter + ": mixed conditional LoRA verification");
                check(same(pair.off, adapted) && same(pair.on, ref["on"]),
                      drafter + ": conditional verification keeps both routes' bits");
            }
            // Greedy output does not depend on speculation on the reproducible route: the cut moves it here too.
            check(ref["off"].tokens != plain["conv off"].tokens, drafter + ": the cut moves the greedy tokens");
            std::printf("engine: --dynamic-ablation on, %s (two lanes)\n", drafter.c_str());
            infernix::Engine engine(engine_options(artifact, sidecar, true, 2, drafter), infernix::test::engine_host());
            const std::uint64_t drafted = engine.runtime_stats().speculative_draft_tokens;
            const Pair pair = run_pair(engine);
            const std::uint64_t now_drafted = engine.runtime_stats().speculative_draft_tokens;
            std::printf("    drafted tokens %llu, rounds holding both %llu\n", static_cast<unsigned long long>(now_drafted - drafted),
                        static_cast<unsigned long long>(pair.shared));
            check(now_drafted > drafted && pair.shared > 0, drafter + ": the drafter ran and both lanes shared rounds");
            describe("conversation, thinking off, " + drafter, pair.off);
            describe("conversation, thinking on, " + drafter, pair.on);
            check(pair.off.gate && pair.off.gate->cut && pair.off == ref["off"],
                  drafter + ": the cut request equals the always-on sidecar's under the same drafter");
            check(pair.on.gate && !pair.on.gate->cut && same(pair.on, ref["on"]),
                  drafter + ": the stock request equals the plain run's under the same drafter");
        }
        {
            // The default route (fast paths on, the default prefill chunk): a pass holding more than 64 user messages'
            // ends ends after the 64th. Decisions and completion only (its bits are not request-invariant).
            std::printf("engine: --dynamic-ablation on, the default route\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1);
            options.fast_paths    = true;
            options.prefill_chunk = 0;
            infernix::Engine engine(options, infernix::test::engine_host());
            const Outcome cut   = run(engine, single(false));
            const Outcome stock = run(engine, conversation(true));
            const Outcome many  = run(engine, many_turns(80, true));
            describe("single, thinking off", cut);
            describe("conversation, thinking on", stock);
            describe("80 user turns, thinking on", many);
            check(cut.gate && cut.gate->cut && cut.gate->turn == 0U, "default route: the probe cuts the request");
            check(stock.gate && !stock.gate->cut, "default route: a thinking-on request stays stock");
            check(many.gate && !many.gate->cut && std::isfinite(many.gate->score),
                  "default route: every one of 80 user turns in one prompt is read");
        }
        {
            // The default route, a fresh Engine: a pass cut at a tap exactly at the user message's end (past_message_tap)
            // stays cut there: the gate reads the end in the tail's pass.
            std::printf("engine: --dynamic-ablation on, the default route, a tap at the user message's end\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1);
            options.fast_paths    = true;
            options.prefill_chunk = 0;
            infernix::Engine engine(options, infernix::test::engine_host());
            qwen_testing::record_text_passes(true);
            const Outcome tail = run(engine, past_message_tap());
            std::vector<std::uint32_t> bases;
            for (const qwen_testing::TextPass& pass : qwen_testing::text_passes()) { bases.push_back(pass.base); }
            qwen_testing::record_text_passes(false);
            describe("a tap at the user message's end, thinking on", tail);
            std::printf("    its passes began at:");
            for (const std::uint32_t base : bases) { std::printf(" %u", base); }
            std::printf("\n");
            check(tail.prompt_tokens == 71, "the tap-tail prompt has its 71 tokens");
            check(bases == std::vector<std::uint32_t>{0, 64}, "the prompt's pass is cut at the tap at its message's end");
            check(tail.gate && !tail.gate->cut && std::isfinite(tail.gate->score),
                  "default route: a user message's end behind a pass's tap is read");
        }
        {
            // Prefill groups on two lanes (KJ-02; the `prefill-groups` candidate on the 27B): two short prompts the
            // decision table already cuts (each probed once alone), submitted together, are cut at admission and
            // prefill in one group (a cut call); each request's cut pass still counts every position it computed.
            std::printf("engine: --dynamic-ablation on, --fast-path prefill-groups, two lanes\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 2);
            options.fast_paths           = true;
            options.fast_path_candidates = {infernix::FastPath::PrefillGroups};
            options.prefill_chunk        = 0;
            infernix::Engine engine(options, infernix::test::engine_host());
            (void)run(engine, short_prompt(false));
            (void)run(engine, short_other(false));
            infernix::PreparedPrompt first_prompt  = engine.prepare(short_prompt(false));
            infernix::PreparedPrompt second_prompt = engine.prepare(short_other(false));
            infernix::GenerationHandle a           = engine.submit(std::move(first_prompt), greedy());
            infernix::GenerationHandle b           = engine.submit(std::move(second_prompt), greedy());
            const Outcome first  = outcome(a.wait());
            const Outcome second = outcome(b.wait());
            describe("short, thinking off, cut at admission", first);
            describe("another short, thinking off, cut at admission", second);
            for (const Outcome* o : {&first, &second}) {
                check(o->gate && o->gate->cut && o->gate->stock_prefill_tokens == 0 && o->gate->cut_prefill_tokens > 0 &&
                          o->gate->cut_prefill_tokens + o->reused >= o->prompt_tokens,
                      "prefill groups: a request cut at admission counts its whole prompt past its reuse");
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::printf("FAIL: %d check(s)\n", failures);
        return 1;
    }
    std::printf("--dynamic-ablation: all checks passed\n");
    return 0;
}
