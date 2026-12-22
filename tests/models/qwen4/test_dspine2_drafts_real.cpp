// DSpine2's drafts on Qwen4-35B-A3B (docs/maintainer/dspine2.md), greedy on the reproducible route with a fixed number
// of drafts, so that equal inputs of the drafter give equal draft statistics:
//   1. --loop-adapter with every gate zero: each pass repeats the first, so the run is the unlooped one. The drafter reads
//      each layer it uses at its last visit; the replies and the drafts taken are those of the run without the adapter.
//   2. With the routed experts offloaded, a prompt its layer walk takes: the drafter's first round reads the prompt's
//      last row of the final mixer, which the walk must write. The prompt runs before and after a shorter one whose call
//      writes the same rows; its drafts stay the same.
// Skips (77) without INFERNIX_QWEN4_ARTIFACT and INFERNIX_QWEN4_DSPINE2 (the drafter's artifact) or on another model;
// part 2 needs an artifact whose experts do not fit the card (FP8) and is left out, with a note, on the others.
//
//   INFERNIX_QWEN4_ARTIFACT=Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix
//   INFERNIX_QWEN4_DSPINE2=Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix infernix_qwen4_real_cases dspine2_drafts

#include "real_test_env.h"
#include "real_family.h"
#include "artifact/safetensors_writer.h"
#include "models/engine_host.h"
#include "resident_experts.h"
#include "infernix/engine.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace sw = infernix::test::safetensors_writer;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

// What a drafted reply shows of its drafts.
struct Drafted {
    std::vector<infernix::TokenId> tokens;
    std::uint64_t rounds = 0, drafted = 0, accepted = 0;
    std::vector<std::uint64_t> per_position;
    bool operator==(const Drafted&) const = default;
};

Drafted run(infernix::Engine& engine, infernix::PreparedPrompt prompt, std::uint32_t tokens) {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    const infernix::GenerationResult result     = engine.generate(std::move(prompt), request);
    const infernix::SpeculativeStats& s         = result.speculative;
    return {result.generated_token_ids, s.rounds, s.drafted_tokens, s.accepted_tokens, s.accepted_per_position};
}

std::string counts(const Drafted& d) {
    return std::to_string(d.accepted) + " of " + std::to_string(d.drafted) + " drafts in " + std::to_string(d.rounds) + " rounds";
}

infernix::PromptInput question(const std::string& text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

// Field reports from `seed`, about 34 tokens each, then a task.
std::string reports(std::size_t count, std::uint32_t seed, const std::string& task) {
    static const char* const kSites[]  = {"north ridge", "river delta", "salt flats", "old quarry", "pine basin", "east meadow"};
    static const char* const kEvents[] = {"a rise in water level", "unusual bird activity", "a minor rockfall",
                                          "a drop in soil moisture", "fresh animal tracks", "a broken fence post"};
    std::uint32_t state = seed;
    const auto next     = [&] { return (state = state * 1664525U + 1013904223U) >> 8U; };
    std::string out;
    for (std::size_t i = 0; i < count; ++i) {
        out += "Report " + std::to_string(i + 1) + ": at the " + kSites[next() % 6] + " the team observed " + kEvents[next() % 6] +
               " at " + std::to_string(next() % 24) + ":" + std::to_string(10 + next() % 50) + " and measured " +
               std::to_string(next() % 1000) + " units.\n";
    }
    return out + task;
}

// Tasks whose replies begin in unlike ways, so that the first drafts hang on the prompt's last row.
const std::vector<std::string> kTasks = {
    "Write a limerick about the river delta.\n\n",
    "Explain in German which site worries you most.\n\n",
    "def count_sites(reports):\n    \"\"\"Count the reports of each site.\"\"\"\n",
    "Question: what would a geologist check first at the old quarry, and why?\nAnswer:",
    "Dear district office,\n\n",
    "Give the three most common events as a JSON list, then a one-line comment.\n\n",
    "Now forget the reports. My favourite opening line of a novel is",
    "Translate the last report into French:\n",
    "| Site | Reports |\n|---|---|\n",
    "The moral of these reports is that",
};

// A version 1 adapter over layers 12-27 (2 passes, mixers before 15, 19, 23 and 27) whose gates are all zero: the entry
// gives the core its first pass's input again and the mixers add nothing.
void write_closed_adapter(const std::filesystem::path& dir) {
    constexpr std::uint64_t kStreams = 4, kHidden = 2048, kWidth = kStreams * kHidden, kRank = 8, kSlots = 7;
    std::vector<sw::TensorSpec> tensors;
    int seed          = 1;
    const auto vec    = [&](const std::string& name, bool zero) {
        tensors.push_back({name, "F32", {kStreams, kHidden}, zero ? std::vector<float>(kWidth) : sw::pattern(kWidth, seed++)});
    };
    const auto table  = [&](const std::string& name) {
        tensors.push_back({name, "F32", {kSlots, kStreams, kHidden}, std::vector<float>(kSlots * kWidth)});
    };
    const auto matrix = [&](const std::string& name, std::uint64_t rows, std::uint64_t columns) {
        tensors.push_back({name, "F32", {rows, columns}, sw::pattern(rows * columns, seed++)});
    };
    vec("workspace_entry.norm_s.weight", false);
    vec("workspace_entry.norm_a.weight", false);
    matrix("workspace_entry.entry_a", kRank, 2 * kWidth);
    matrix("workspace_entry.entry_b", kWidth, kRank);
    for (const std::string gate : {"workspace_entry.g_state", "workspace_entry.g_mix"}) {
        vec(gate + "_base", true);
        table(gate + "_pass");
        table(gate + "_rem");
    }
    for (const int layer : {15, 19, 23, 27}) {
        const std::string prefix = "cross_pass_mixers." + std::to_string(layer) + ".";
        vec(prefix + "norm.weight", false);
        matrix(prefix + "mix_a", kRank, kWidth);
        matrix(prefix + "mix_b", kWidth, kRank);
        vec(prefix + "delta_kappa", true);
        vec(prefix + "gamma", true);
        for (const char* t : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) { table(prefix + t); }
    }
    sw::write(dir / "ckpt_final.safetensors", tensors);
    sw::write_json(dir / "ckpt_final.json",
                   {{"loop_config",
                     {{"core_start", 12}, {"core_end", 28}, {"entry_rank", kRank}, {"mixer_rank", kRank},
                      {"max_passes", kSlots + 1}, {"max_trained_passes", 3}, {"num_passes", 2}, {"hc_count", kStreams},
                      {"hidden_size", kHidden}, {"mixer_layers", {15, 19, 23, 27}}, {"mixer_source", "core_exit"},
                      {"s_hat_mode", "rms_match"}, {"delta_rms_match", true}}}});
}

} // namespace

INFERNIX_REAL_TEST(dspine2_drafts) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    const char* drafter  = ::infernix::test::test_env("INFERNIX_QWEN4_DSPINE2");
    if (artifact == nullptr || drafter == nullptr || *drafter == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT and INFERNIX_QWEN4_DSPINE2\n");
        return 77;
    }
    try {
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }
        options.max_context              = 12288;
        options.kv_capacity              = infernix::KvCapacityPolicy::explicit_capacity(12288);
        options.kv_cache                 = infernix::KvCacheStorage::Int8Group64;
        options.max_concurrency          = 1;
        options.prefill_chunk            = 1024;
        options.fast_paths               = false;
        options.context_cache.enabled    = false; // every prompt runs in full
        options.speculative.backend      = infernix::SpeculativeBackend::DSpine;
        options.speculative.draft_tokens = 5;
        options.speculative.draft_model  = drafter;
        if (infernix::Engine::plan(options).architecture != "Qwen4MoeForCausalLM") {
            std::printf("SKIP: DSpine2 drafts for Qwen4-35B-A3B\n");
            return 77;
        }
        const bool offloaded = !infernix::test::resident_experts(options);

        const std::vector<std::string> questions = {
            "Explain in three sentences how a compiler turns source code into machine instructions.",
            "Write a Python function that returns the median of a list of numbers, with a docstring.",
            "List eight uses for a paperclip, one sentence each.",
        };
        std::vector<Drafted> plain;
        {
            infernix::Engine engine(options, infernix::test::engine_host());
            for (const std::string& q : questions) { plain.push_back(run(engine, engine.prepare(question(q)), 96)); }
            if (offloaded) {
                bool same = true;
                std::uint64_t drafted = 0;
                for (std::uint32_t seed = 1; seed <= kTasks.size(); ++seed) {
                    // About 7,500 tokens: calls of 1,024 and a last one of a few hundred, all in one walk (the CPU shares
                    // the experts of up to 4,096 tokens, which then run call by call). The shorter prompt between is one
                    // call of its own past the last one's width.
                    const auto walked = engine.tokenize_text(reports(235, 100 + seed, kTasks[seed - 1]));
                    auto other        = engine.tokenize_text(reports(40, 900 + seed, ""));
                    other.resize(1000 < other.size() ? 1000 : other.size());
                    if (seed == 1) { std::printf("walked prompt %zu tokens, the one between %zu\n", walked.size(), other.size()); }
                    check(walked.size() % options.prefill_chunk < other.size() && walked.size() > 2 * options.prefill_chunk,
                          "the prompt between covers the walked one's last row");
                    if (walked.size() < 5000) { throw std::runtime_error("the walked prompt is too short to walk"); }
                    const Drafted before = run(engine, engine.prepare_tokens(walked), 6); // the first rounds alone
                    (void)run(engine, engine.prepare_tokens(other), 2);
                    const Drafted after = run(engine, engine.prepare_tokens(walked), 6);
                    std::printf("  walked prompt %u: %s, again %s\n", seed, counts(before).c_str(), counts(after).c_str());
                    drafted += before.drafted;
                    same = same && before == after;
                }
                check(drafted != 0 && same, "2. a walked prompt's drafts do not depend on the calls before it");
            } else {
                std::printf("part 2 left out: the routed experts are resident, so no prompt walks\n");
            }
        }
        const sw::TempDir dir("closed_loop");
        write_closed_adapter(dir.path);
        options.loop_adapter_path = dir.path;
        infernix::Engine engine(options, infernix::test::engine_host());
        check(!engine.load_summary().loop_adapter.empty(), "the loop adapter runs");
        for (std::size_t i = 0; i < questions.size(); ++i) {
            const Drafted looped = run(engine, engine.prepare(question(questions[i])), 96);
            std::printf("  question %zu: %s, with the closed adapter %s\n", i + 1, counts(plain[i]).c_str(), counts(looped).c_str());
            check(looped.tokens == plain[i].tokens, "1. a closed loop keeps the reply");
            check(looped == plain[i], "1. a closed loop keeps the drafts taken");
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) { std::printf("%d checks failed\n", failures); }
    return failures != 0 ? 1 : 0;
}
