// --dynamic-ablation on Qwen4-35B-A3B and Qwen3.8-Flash-Next (docs/ablate.md#dynamic-ablation; design §15A.2), on the reproducible route
// (fast paths off), against the same artifact without --ablate and with the sidecar always on. The test writes its own
// sidecar: a unit direction cut from both lanes of every layer (alpha 4), and a gate (three layers, unit rows) whose
// thresholds split by form: thinking off -1e30 (every templated thinking-off request is cut), thinking on +1e30 (none
// is). So one Engine serves cut and stock requests side by side without a fitted gate.
//
//   (a) A stock request under the option (thinking on; raw tokens, which the gate never reads) equals the run without
//       --ablate bit for bit: the same greedy tokens.
//   (b) A request the gate cuts (thinking off) equals the always-on sidecar's from its first token: the same greedy
//       tokens, whether the probe cut it (a stock pass, then the cut pass) or the decision table did (no stock pass,
//       its keys the cut's from admission, the cut state reused). The positive control: the cut moves the output.
//   (c) Stock and cut prefix-cache states never mix: the same tokens alternately raw (stock) and templated (cut) on
//       one Engine keep their references' bits, each reusing only its own kind's state.
//   Mixing: a cut and a stock request decoding in one batch (two lanes) each keep their reference.
//   Restart: with --prefix-cache-file the turn scores come back with the cache, so a request a probe cut before the
//       restart is cut at admission after it (no stock pass) and keeps the always-on sidecar's bits.
//   The score: a request's reported gate score equals the FP64 sum over the BF16 hidden states the scoring Engine
//   returns at its last user message's end (ScoreOptions::hidden_states_at_last_user_end), with the gate's rows and
//   weights.
//
// Skips (77) without INFERNIX_QWEN4_ARTIFACT or when the artifact is neither Qwen4-35B-A3B nor Flash-Next; INFERNIX_QWEN4_KV names the KV
// format (default int8).
//
//   INFERNIX_QWEN4_ARTIFACT=Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix infernix_qwen4_dynamic_ablation_real_test

#include "real_test_env.h"
#include "artifact/safetensors_writer.h"
#include "real_family.h"
#include "scope_exit.h"
#include "dflash2_drafter.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "models/resume_cold_probe.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

// The artifact's shape (main, from its architecture): the 35B's 40 layers of 2,048, Flash-Next's 48 of 2,560.
std::uint32_t kLayers               = 40;
std::uint32_t kHidden               = 2048;
constexpr std::uint32_t kMaxContext = 8192;
constexpr std::uint32_t kChunk      = 512; // several prompt calls a prompt: turn ends in different calls
constexpr std::uint32_t kDecode     = 24;
std::vector<std::uint32_t> kGateLayers{8, 20, 39};
const std::vector<double> kGateWeights{0.75, -1.5, 2.0};

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::filesystem::path g_dir;
std::vector<float> g_gate_rows; // [layers][H]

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

// The sidecar (its direction and the gate's rows in one file) and an ungated one, in their own directory.
std::filesystem::path write_sidecar() {
    namespace sw = infernix::test::safetensors_writer;
    g_dir = std::filesystem::temp_directory_path() / "infernix_dynamic_ablation_real";
    std::filesystem::remove_all(g_dir);
    std::filesystem::create_directories(g_dir);
    const std::vector<float> d = unit_rows(1, 0x5EEDU);
    g_gate_rows = unit_rows(static_cast<std::uint32_t>(kGateLayers.size()), 0xD00DU);
    nlohmann::json all = nlohmann::json::object();
    for (std::uint32_t l = 0; l < kLayers; ++l) { all[std::to_string(l)] = 4.0; }
    const nlohmann::json generation = {{"source", "infernix_qwen4_dynamic_ablation_real_test"}};
    const nlohmann::json gated = {
        {"generation", generation},
        {"alpha_attn_per_layer", all},
        {"alpha_mlp_per_layer", all},
        {"gate",
         {{"layers", kGateLayers}, {"weights", kGateWeights}, {"thresholds", {{"off", -1e30}, {"on", 1e30}}},
          {"calibration", "synthetic: thinking off always cut, thinking on never"}}}};
    sw::write_ablate_sidecar(g_dir / "sidecar.safetensors", gated, d, kHidden, g_gate_rows);
    sw::write_ablate_sidecar(g_dir / "ungated.safetensors", {{"generation", generation}, {"alpha_mlp_per_layer", all}}, d,
                             kHidden);
    return g_dir / "sidecar.safetensors";
}

struct DirRemover {
    ~DirRemover() {
        std::error_code ignored;
        if (!g_dir.empty()) { std::filesystem::remove_all(g_dir, ignored); }
    }
} dir_remover;

// `drafter`: DFlash2 drafting (INFERNIX_QWEN4_DFLASH2, "bundled" for the artifact's own; null: plain decoding).
infernix::EngineOptions engine_options(const char* artifact, const std::filesystem::path& sidecar, bool dynamic,
                                       std::uint32_t lanes, const char* drafter = nullptr) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != '\0') {
        options.ngram_volume_path = ngram;
    }
    options.max_context          = kMaxContext;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(2 * kMaxContext);
    const char* kv               = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache             = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency      = lanes;
    options.max_pending_requests = lanes;
    options.prefill_chunk        = kChunk;
    options.fast_paths           = false; // the reproducible route
    options.context_cache.host_capacity_bytes = 1ULL << 30;
    options.ablate_sidecar_path  = sidecar;
    options.dynamic_ablation     = dynamic;
    if (drafter != nullptr) {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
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
// 1,024: a shorter prompt would cache nothing to share or keep apart), and a conversation of two user turns (the first
// long: its end and the second's lie in different prompt calls at kChunk).
infernix::PromptInput single(bool thinking) {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User,
                                     infernix::test::resume_probe_text("lighthouse keepers and their lamps", 170) +
                                         "\nDescribe how a lighthouse keeper's day might go."));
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
// A conversation of `turns` short user messages and replies (more than the probe reads in one call).
infernix::PromptInput many_turns(std::uint32_t turns, bool thinking) {
    infernix::PromptInput input;
    for (std::uint32_t t = 0; t < turns; ++t) {
        input.messages.push_back(message(infernix::ChatRole::User, "Name a sea bird, " + std::to_string(t) + "."));
        if (t + 1 < turns) { input.messages.push_back(message(infernix::ChatRole::Assistant, "A gull.")); }
    }
    input.options.enable_thinking = thinking;
    return input;
}
// One user message of about 2,000 tokens (several kChunk calls), thinking off (the synthetic gate cuts it), whose
// tokens no other prompt here shares.
infernix::PromptInput fresh_message() {
    infernix::PromptInput input;
    input.messages.push_back(message(infernix::ChatRole::User,
                                     infernix::test::resume_probe_text("harbour pilots and their boats", 60) +
                                         "\nDescribe how a harbour pilot's shift might go."));
    input.options.enable_thinking = false;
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
// A long system message (about 5,400 tokens, its last prefill-grid tap at 5,120) and a user turn `n` of some 400 tokens,
// thinking off (cut): requests of different n share the system prefix's cached state but not their turns' gate
// decisions, so each one's probe cuts it and its restart resumes from an earlier one's cut snapshot; the turn carries
// the prompt past the next tap (5,632), so the cut pass publishes state past where it resumed.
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

// A streamed request's prompt progress (GenerationObservationOptions::prompt_progress) as its consumer receives it.
class ProgressSink final : public infernix::OutputSink {
public:
    void start(infernix::GenerationStart start) override {
        starts_ += 1;
        reused_ = start.reused_prompt_tokens;
    }
    void progress(infernix::PromptProgress progress) override { seen_.push_back(progress); }
    void timing(infernix::GenerationTimingObservation) override {}
    void publish(infernix::OutputDelta) override {}
    void tool_call(infernix::ToolCallDelta) override {}

    // One start, then a frontier that never moves backwards from the start's reuse to the prompt's total, its total and
    // reuse those of the start (serving.md, `prompt_progress`: a stream encoder refuses anything else).
    [[nodiscard]] bool monotonic(std::uint32_t prompt_tokens, std::string& detail) const {
        std::uint32_t last = reused_;
        for (const infernix::PromptProgress& p : seen_) {
            detail += " " + std::to_string(p.processed_prompt_tokens);
            if (p.total_prompt_tokens != prompt_tokens || p.reused_prompt_tokens != reused_ ||
                p.processed_prompt_tokens < last) {
                return false;
            }
            last = p.processed_prompt_tokens;
        }
        return starts_ == 1 && !seen_.empty() && last == prompt_tokens;
    }

private:
    std::vector<infernix::PromptProgress> seen_;
    std::uint32_t reused_ = 0;
    int starts_           = 0;
};

// `run` streamed with prompt progress: the same outcome, and `monotonic` whether the progress never moved backwards.
Outcome run_streamed(infernix::Engine& engine, const infernix::PromptInput& input, bool& monotonic, std::string& detail) {
    ProgressSink sink;
    infernix::GenerationHandle handle =
        engine.submit(engine.prepare(input), greedy(), infernix::OutputConsumerMode::Streaming,
                      infernix::GenerationObservationOptions{.prompt_progress = true});
    const infernix::GenerationResult result = handle.wait(&sink);
    monotonic = sink.monotonic(result.prompt.prompt_tokens, detail);
    return outcome(result);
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

// Once the Engine is idle, every cached Device block of the prefix cache is evictable: nothing a failure left still pins
// one (memory_exhausted_recovery.h's check). Polled up to 2 s, while blocks pinned only by Host writes in flight land.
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
    // The next case of the family runs in this process: no switch of this test outlives it.
    const infernix::test::ScopeExit clear_switches([] {
        (void)infernix::models::qwen4::testing::take_ablation_restart_fault();
    });
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    try {
        const std::string architecture = infernix::Engine::plan(engine_options(artifact, {}, false, 1)).architecture;
        if (architecture == "Qwen4ExpForCausalLM") {
            kLayers     = 48;
            kHidden     = 2560;
            kGateLayers = {8, 24, 47};
        } else if (architecture != "Qwen4MoeForCausalLM") {
            std::printf("SKIP: --dynamic-ablation's real test runs on Qwen4-35B-A3B and Qwen3.8-Flash-Next\n");
            return 77;
        }
        std::printf("artifact: %s, %u layers of %u\n", architecture.c_str(), kLayers, kHidden);
        const std::filesystem::path sidecar = write_sidecar();
        {
            // Refusals before anything loads: a sidecar without a gate, and the lossless route.
            const auto refused = [&](infernix::EngineOptions options, const std::string& named) {
                try {
                    (void)infernix::Engine::plan(options);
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
            plain["conv on"]    = run(engine, conversation(true), kPairDecode);
            plain["conv off"]   = run(engine, conversation(false), kPairDecode);
            check(plain["single off"].prompt_tokens > 1100, "the single prompt passes the second tap of the prefill grid");
            plain["raw"]        = run_raw(engine, raw);
            check(plain["single off"].prompt_tokens == raw.size(), "tokenize_chat gives the prompt's own tokens");
        }
        {
            std::printf("engine: --ablate always on\n");
            infernix::Engine engine(engine_options(artifact, sidecar, false, 1), infernix::test::engine_host());
            always["single off"] = run(engine, single(false));
            always["conv off"]   = run(engine, conversation(false), kPairDecode);
            for (std::uint32_t n = 0; n < 3; ++n) { always["led " + std::to_string(n)] = run(engine, system_led(n)); }
        }
        check(always["single off"].readout != plain["single off"].readout && always["conv off"].readout != plain["conv off"].readout,
              "positive control: the sidecar's cut moves the first token's log-probabilities");
        check(always["single off"].tokens != plain["single off"].tokens && always["conv off"].tokens != plain["conv off"].tokens,
              "positive control: the sidecar's cut moves the greedy tokens (the decode comparisons say something)");

        if (const char* adapter = std::getenv("INFERNIX_DYNAMIC_LORA");
            adapter && *adapter) {
            Outcome adapted;
            {
                auto options = engine_options(artifact, {}, false, 1);
                options.lora_path = adapter;
                infernix::Engine engine(options, infernix::test::engine_host());
                adapted = run(engine, conversation(false), kPairDecode);
            }
            check(adapted.readout != plain["conv off"].readout, "LoRA positive control changes first-token readout");
            auto options = engine_options(artifact, sidecar, true, 2);
            options.dynamic_lora_path = adapter;
            infernix::Engine engine(options, infernix::test::engine_host());
            const Pair mixed = run_pair(engine);
            check(mixed.shared > 0 && mixed.off.gate && mixed.off.gate->cut && mixed.on.gate && !mixed.on.gate->cut,
                  "conditional LoRA and stock lanes share decode rounds");
            check(mixed.off == adapted && mixed.on == plain["conv on"], "conditional LoRA matches both independent arms");
            check(run(engine, conversation(false), kPairDecode) == adapted, "known turn reuses the LoRA route");
        } else {
            std::printf("SKIP: set INFERNIX_DYNAMIC_LORA for the conditional-LoRA checks\n");
        }
        Outcome stock_single;
        {
            std::printf("engine: --dynamic-ablation on (two lanes)\n");
            std::atomic<int> cut_graphs{0}; // made for rounds in which the gate cut a lane
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 2);
            options.diagnostic_observer.callback = [&cut_graphs](const infernix::Diagnostic& d) {
                if (d.message.find("CUDA graph cut ") != std::string::npos) { ++cut_graphs; }
            };
            infernix::Engine engine(options, infernix::test::engine_host());
            check(engine.load_summary().dynamic_ablation, "the load summary says the ablation is dynamic");
            // (c) the same tokens raw (stock), templated (cut, first by its probe, then by the table), raw again.
            const Outcome raw1 = run_raw(engine, raw);
            check(cut_graphs == 0, "rounds without a cut lane replay the stock model's graphs");
            const Outcome cut1 = run(engine, single(false));
            check(cut_graphs > 0, "a round with a cut lane has a graph of its own");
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
            check(conv_on == plain["conv on"], "(a) a stock request beside a cut one keeps the stock model's bits");
            stock_single = run(engine, single(true));
            describe("single, thinking on", stock_single);
            check(stock_single == plain["single on"], "(a) a stock request keeps the stock model's bits");
            const infernix::RuntimeStats stats = engine.runtime_stats();
            std::printf("    probes %llu, cuts %llu\n", static_cast<unsigned long long>(stats.ablation_gate_probes),
                        static_cast<unsigned long long>(stats.ablation_gate_cuts));
            check(stats.ablation_gate_cuts == 4 && stats.ablation_gate_probes == 6, "the counters: 6 gated requests, 4 cut");
            // A prompt no Engine has cut (no cut state cached): its cut pass restarts from the root and counts every
            // position, those of a layer walk's earlier calls too (on Flash-Next its three 512-token calls walk).
            const Outcome fresh = run(engine, many_turns(60, false));
            describe("60 user turns, thinking off", fresh);
            check(fresh.gate && fresh.gate->cut && fresh.gate->cut_prefill_tokens == fresh.prompt_tokens,
                  "(b) a cut pass from the root counts every prompt position");
        }
        {
            // A first message of several prompt calls, nothing cached for it, streamed with its prompt progress on the
            // default route (fast paths on, as a server runs): the stock pass publishes its calls' progress before the
            // probe at the user message's end cuts it, and the cut restart takes those positions back. The published
            // frontier holds them until the cut pass passes it (a Chat Completions stream with return_progress refused
            // a frontier that moved backwards: HTTP 500 on a served first message the gate cut, 2026-12-09).
            std::printf("engine: --dynamic-ablation on, default route, a streamed first message\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1);
            options.fast_paths              = true;
            infernix::Engine engine(options, infernix::test::engine_host());
            bool monotonic = false;
            std::string progress;
            const Outcome fresh = run_streamed(engine, fresh_message(), monotonic, progress);
            describe("a first message, streamed", fresh);
            check(fresh.gate && fresh.gate->cut && fresh.reused == 0 && fresh.gate->stock_prefill_tokens > kChunk,
                  "the fresh message is cut by its probe after a stock pass of more than one call");
            check(monotonic, "its streamed prompt progress never moves backwards (processed:" + progress + ")");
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
            // Probed requests whose restarts resume from an earlier request's cut snapshot (a shared system prefix).
            std::printf("engine: --dynamic-ablation on, restarts over a shared system prefix\n");
            infernix::Engine engine(engine_options(artifact, sidecar, true, 1), infernix::test::engine_host());
            const Outcome led0 = run(engine, system_led(0));
            const Outcome led1 = run(engine, system_led(1));
            describe("system-led, turn 0", led0);
            describe("system-led, turn 1", led1);
            const auto created = [](const Outcome& o) { return o.created ? static_cast<long long>(*o.created) : -1LL; };
            std::printf("    cache_created_prompt_tokens: turn 1 %lld, the always-on sidecar's (its binding resumed) %lld\n",
                        created(led1), created(always["led 1"]));
            check(led1.gate && led1.gate->cut && led1.gate->stock_prefill_tokens > 0, "the second turn's probe cut it after a stock pass");
            check(led1 == always["led 1"], "a restart resumed from another request's cut snapshot keeps the always-on sidecar's bits");
            check(always["led 1"].reused > 0 && always["led 1"].created && *always["led 1"].created > 0 &&
                      led1.created == always["led 1"].created,
                  "a restarted request's cache_created_prompt_tokens counts from the cut snapshot it resumed from");
            // A restart out of device memory once its source is pinned: the request fails retryably, the source's pins
            // go back, and the Engine serves on.
            infernix::models::qwen4::testing::set_ablation_restart_fault();
            std::string error = "no error";
            try {
                (void)run(engine, system_led(2));
            } catch (const std::exception& e) { error = e.what(); }
            const bool fired = !infernix::models::qwen4::testing::take_ablation_restart_fault();
            std::printf("    restart fault: %s\n", error.c_str());
            check(fired && error.find("out of device memory") != std::string::npos,
                  "a restart out of device memory fails its request retryably");
            std::string detail;
            check(nothing_pinned(engine, detail),
                  "nothing stays pinned after the failed restart " + detail);
            const Outcome led2 = run(engine, system_led(2));
            describe("system-led, turn 2, retried", led2);
            check(led2 == always["led 2"], "the retried request (cut by its recorded decision) keeps the always-on sidecar's bits");
        }
        {
            std::printf("engine: causal scoring (the hidden states at the last user message's end)\n");
            infernix::EngineOptions options = engine_options(artifact, sidecar, true, 1); // under the option: scored stock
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
            check(stock_single.gate && stock_single.gate->score == expected,
                  "the reported gate score is the FP64 sum over the hidden states at the user message's end");
        }
        // DFlash2 drafting (the 35B's default speculation): the drafter is not cut, and the verification rounds of a cut and
        // a stock lane share their graphs.
        if (const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2"); drafter != nullptr) {
            std::map<std::string, Outcome> ref;
            for (const bool ablate : {false, true}) {
                std::printf("engine: %s, DFlash2\n", ablate ? "--ablate always on" : "without --ablate");
                infernix::Engine engine(engine_options(artifact, ablate ? sidecar : std::filesystem::path(), false, 1, drafter),
                                        infernix::test::engine_host());
                ref[ablate ? "off" : "on"] = run(engine, conversation(!ablate), kPairDecode);
            }
            // Greedy output does not depend on speculation on the reproducible route: the cut moves it here too.
            check(ref["off"].tokens != plain["conv off"].tokens, "DFlash2: the cut moves the greedy tokens");
            std::printf("engine: --dynamic-ablation on, DFlash2 (two lanes)\n");
            infernix::Engine engine(engine_options(artifact, sidecar, true, 2, drafter), infernix::test::engine_host());
            const std::uint64_t drafted = engine.runtime_stats().speculative_draft_tokens;
            const Pair pair = run_pair(engine);
            const std::uint64_t now_drafted = engine.runtime_stats().speculative_draft_tokens;
            std::printf("    drafted tokens %llu\n", static_cast<unsigned long long>(now_drafted - drafted));
            check(now_drafted > drafted && pair.shared > 0, "DFlash2: the drafter ran and both lanes shared rounds");
            describe("conversation, thinking off, DFlash2", pair.off);
            describe("conversation, thinking on, DFlash2", pair.on);
            std::printf("    verification or decode rounds holding both: %llu\n", static_cast<unsigned long long>(pair.shared));
            check(pair.off.gate && pair.off.gate->cut && pair.off == ref["off"],
                  "DFlash2: the cut request equals the always-on sidecar's under the same drafter");
            check(pair.on.gate && !pair.on.gate->cut && pair.on == ref["on"],
                  "DFlash2: the stock request equals the plain run's under the same drafter");
        } else {
            std::printf("SKIP: set INFERNIX_QWEN4_DFLASH2 for the DFlash2 checks\n");
        }
        {
            // The default route (fast paths on, the resident 4,096-token chunk): pair calls probe their head, and a call
            // holding more than 64 user messages' ends ends after the 64th. Decisions and completion only (its bits
            // are not request-invariant).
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
                  "default route: every one of 80 user turns in one prompt call is read");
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
