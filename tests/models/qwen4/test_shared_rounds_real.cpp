// Qwen4 rounds that several requests share, drafting, on a real artifact with its DFlash2 drafter (--draft-tokens auto) and n-gram copies:
// Qwen4-35B-A3B's packed rounds (qwen4_35b_a3b-design.md §12.1: every request its own number of drafts, of two to eight requests) and
// Qwen3.8-Flash-Next's rounds of two at one width.
//
//   together    Eight texts of different kinds (code, an edited file to copy, prose, lists, JSON), greedy: each alone in one-row rounds,
//               then two, three, five and all eight at once (Flash-Next: two). The fast route's bits depend on a call's column count, so
//               a near-tie may flip and the texts part there. Each stream is therefore scored on its own prefix by the lossless route
//               (the exact model, BF16 KV, one prefill), as test_ngram_tree_real.cpp does: over the eight texts together at most
//               kExtraMisses more tokens lie over 1 nat below the exact model's choice than of the requests alone, and none more than
//               kStateRegret. Plain decoding has some 3.5 such tokens in 1,000, clustered in some texts, so 2 to 8 an arrangement; a
//               state, history or acceptance taken from another request, or from a padding column, leaves many more (the n-gram rows of
//               another column 25 to 50).
//   drafts      The shared rounds drafted, and where they are packed some request took more drafts than an even share of a round's 16
//               columns: rounds of eight more than one, of five more than two.
//   page ends   A long request that copies a file beside sixteen short ones, one after another, whose output limits end exactly on a page
//               boundary, in rounds of two at one width (at most three drafts: such a block packs no rounds). A short request at its last
//               token drafts nothing, and only one of the columns that pad it to the long one's width lies on a page it holds: behind it
//               the block table names an earlier request's. The Engine refuses such a round (verify()); the long request's stream is
//               held to the same criteria. (Packed rounds pad within each request's room: infernix_qwen4_packed_round_test.)
//   sampled     Eight seeded requests at T 0.8 at once complete, drafting; their mean regret is reported beside the greedy streams'.
//
// Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact and INFERNIX_QWEN4_DFLASH2 its drafter ("bundled": the artifact's own).
// INFERNIX_QWEN4_NGRAM names the n-gram volume (default <artifact>.ngram), INFERNIX_QWEN4_KV the KV storage (default int8).

#include "real_test_env.h"
#include "real_family.h"
#include "dflash2_drafter.h"
#include "kv_cache_storage.h"
#include "models/engine_host.h"
#include "models/qwen4/resident_experts.h"
#include "infernix/engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

constexpr std::uint32_t kOutputs     = 320;
constexpr std::uint32_t kContext     = 4096;
constexpr std::uint32_t kExtraMisses = 12; // over an arrangement's texts
constexpr std::uint32_t kPage        = 64; // positions a KV page holds
constexpr double kStateRegret        = 15.0;

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

constexpr const char* kFile = R"(class Inventory:
    """Counts of named items, with a floor below which an item is reported."""

    def __init__(self, floor=5):
        self.floor = floor
        self.items = {}

    def add(self, name, count=1):
        if count < 0:
            raise ValueError("count must not be negative")
        self.items[name] = self.items.get(name, 0) + count

    def remove(self, name, count=1):
        held = self.items.get(name, 0)
        if count > held:
            raise KeyError(f"only {held} of {name} are held")
        self.items[name] = held - count
        if self.items[name] == 0:
            del self.items[name]

    def low(self):
        return sorted(name for name, count in self.items.items() if count < self.floor)

    def total(self):
        return sum(self.items.values())
)";

std::vector<std::string> texts() {
    const std::string file = kFile;
    return {
        "The file inventory.py:\n```python\n" + file + "```\n\nThe same file with the default floor raised to 8:\n```python\nclass Inventory:\n",
        "Write a Python function that returns the n-th Fibonacci number, then explain its complexity.\n",
        "The three most important causes of the French Revolution were",
        "A shopping list as JSON, twelve entries with name, quantity and unit:\n[\n  {\"name\": \"flour\", \"quantity\": 1000, \"unit\": \"g\"},\n",
        "The old lighthouse keeper climbed the stairs one last time before the storm. At the top, he",
        "The planets of the solar system, one a line, with their radius in kilometres and their number of moons:\n1. Mercury",
        "Proof that the square root of two is irrational. Suppose it were a fraction",
        "The file inventory.py:\n```python\n" + file + "```\n\nThe same file, unchanged:\n```python\nclass Inventory:\n",
    };
}

struct Stream {
    Tokens prompt, tokens;
    infernix::SpeculativeStats speculative;
};

infernix::RequestOptions request_of(std::uint32_t outputs, float temperature, std::uint64_t seed) {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = outputs;
    request.execution.sampling.temperature    = temperature;
    request.execution.sampling.seed           = seed;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    return request;
}

// The requests `which`, `at_once` of them at a time.
std::vector<Stream> run(infernix::Engine& engine, std::span<const Tokens> prompts, std::size_t at_once, float temperature = 0.0F) {
    std::vector<Stream> out;
    for (std::size_t first = 0; first < prompts.size(); first += at_once) {
        std::vector<infernix::GenerationHandle> handles;
        for (std::size_t i = first; i < std::min(prompts.size(), first + at_once); ++i) {
            handles.push_back(engine.submit(engine.prepare_tokens(prompts[i]), request_of(kOutputs, temperature, 20261223 + i)));
        }
        for (infernix::GenerationHandle& handle : handles) {
            const infernix::GenerationResult result = handle.wait();
            out.push_back({prompts[out.size()], result.generated_token_ids, result.speculative});
        }
    }
    return out;
}

// The rounds of `rows` requests or more the Engine has decoded so far.
std::uint64_t shared_rounds(const infernix::Engine& engine, std::size_t rows) {
    const infernix::RuntimeStats stats = engine.runtime_stats();
    std::uint64_t n                    = 0;
    for (std::size_t b = rows - 1; b < stats.execution.decode_by_batch.size(); ++b) { n += stats.execution.decode_by_batch[b].count; }
    return n;
}

std::vector<double> regrets(infernix::Engine& reference, const Stream& stream) {
    Tokens sequence = stream.prompt;
    sequence.insert(sequence.end(), stream.tokens.begin(), stream.tokens.end());
    const infernix::ScoreResult scored =
        reference.score_tokens(std::move(sequence), static_cast<std::uint32_t>(stream.prompt.size()), {.top_k = 1});
    std::vector<double> out(stream.tokens.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<double>(scored.top_logprobs[i]) - static_cast<double>(scored.logprobs[i]);
    }
    return out;
}

std::uint32_t misses(const std::vector<double>& r) {
    return static_cast<std::uint32_t>(std::count_if(r.begin(), r.end(), [](double x) { return x > 1.0; }));
}

double mean(const std::vector<double>& r) {
    double sum = 0.0;
    for (const double x : r) { sum += x; }
    return r.empty() ? 0.0 : sum / static_cast<double>(r.size());
}

int judge(infernix::Engine& reference, const std::string& label, const std::vector<Stream>& shared, const std::vector<Stream>& alone,
          const std::vector<std::vector<double>>& alone_regrets) {
    int failures = 0;
    std::uint32_t over = 0, over_alone = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < shared.size(); ++i) {
        const std::string name = label + ", text " + std::to_string(i);
        const Tokens &a = shared[i].tokens, &b = alone[i].tokens;
        failures += check(a.size() == b.size(), name + ": " + std::to_string(a.size()) + " tokens");
        over_alone += misses(alone_regrets[i]);
        const auto at = static_cast<std::size_t>(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
        if (at == a.size()) {
            over += misses(alone_regrets[i]);
            std::printf("  %s: the request alone's tokens\n", name.c_str());
            continue;
        }
        const std::vector<double> r = regrets(reference, shared[i]);
        const double text_worst     = *std::max_element(r.begin() + static_cast<std::ptrdiff_t>(at), r.end());
        worst                       = std::max(worst, text_worst);
        over += misses(r);
        std::printf("  %s: first difference at %zu, worst regret from there %.3f; over 1 nat %u (alone %u); mean %.4f (alone %.4f)\n",
                    name.c_str(), at, text_worst, misses(r), misses(alone_regrets[i]), mean(r), mean(alone_regrets[i]));
    }
    failures += check(over <= over_alone + kExtraMisses, label + ": " + std::to_string(over) + " tokens over 1 nat below the exact model's choice, of the requests alone " +
                                                             std::to_string(over_alone));
    failures += check(worst <= kStateRegret, label + ": the worst token lies " + std::to_string(worst) + " nats below it");
    return failures;
}

infernix::EngineOptions engine_options(const char* artifact, const char* ngram, const char* dflash2, std::uint32_t lanes) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    const char* kv          = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache        = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_context     = kContext;
    options.max_concurrency = lanes;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(lanes * kContext);
    options.speculative.backend            = infernix::SpeculativeBackend::DFlash2;
    options.speculative.draft_model        = infernix::test::dflash2_draft_model(dflash2);
    options.speculative.draft_tokens       = 7;
    options.speculative.draft_tokens_auto  = true;
    options.speculative.ngram_draft_tokens = 15;
    options.speculative.ngram_min_match    = 12;
    return options;
}

} // namespace

INFERNIX_REAL_TEST(shared_rounds) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    const char* dflash2  = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (artifact == nullptr || *artifact == '\0' || dflash2 == nullptr || *dflash2 == '\0') {
        std::printf("skip: INFERNIX_QWEN4_ARTIFACT and INFERNIX_QWEN4_DFLASH2 name a Qwen4 artifact and its drafter\n");
        return 77;
    }
    const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    try {
        int failures      = 0;
        const bool packed = infernix::test::resident_experts(engine_options(artifact, ngram, dflash2, 2));
        std::vector<Stream> alone, beside, sampled;
        std::vector<std::pair<std::size_t, std::vector<Stream>>> together;
        {
            infernix::Engine engine(engine_options(artifact, ngram, dflash2, packed ? 8 : 4), infernix::test::engine_host());
            std::vector<Tokens> prompts;
            for (const std::string& text : texts()) { prompts.push_back(engine.tokenize_text(text)); }
            alone = run(engine, prompts, 1);
            for (const std::size_t rows : packed ? std::vector<std::size_t>{2, 3, 5, 8} : std::vector<std::size_t>{2}) {
                const std::uint64_t before = shared_rounds(engine, rows);
                together.emplace_back(rows, run(engine, prompts, rows));
                const std::string label = std::to_string(rows) + " at once";
                std::uint64_t accepted = 0, copies = 0;
                std::uint16_t most = 0;
                for (const Stream& stream : together.back().second) {
                    accepted += stream.speculative.accepted_tokens;
                    copies += stream.speculative.ngram_rounds;
                    for (const auto& step : stream.speculative.round_steps) { most = std::max(most, step.drafted); }
                }
                const std::uint64_t rounds = shared_rounds(engine, rows) - before;
                std::printf("%s: %llu rounds of %zu or more, %llu drafts accepted, %llu copy rounds, at most %u drafts a request\n", label.c_str(),
                            static_cast<unsigned long long>(rounds), rows, static_cast<unsigned long long>(accepted),
                            static_cast<unsigned long long>(copies), static_cast<unsigned>(most));
                failures += check(rounds > 20 && accepted > 0, label + ": the requests shared rounds and took drafts");
                // The last text of an uneven division may run alone at the end; the bound only has to tell a packed round from an even one.
                if (packed && rows >= 5) {
                    failures += check(most > 16U / rows, label + ": some request took more drafts than an even share of the columns");
                }
            }
            sampled = run(engine, prompts, packed ? 8 : 2, 0.8F);
            for (const Stream& stream : sampled) {
                failures += check(stream.tokens.size() == kOutputs && stream.speculative.drafted_tokens > 0, "sampled: a request completed, drafting");
            }
        }
        // Short requests that end on a page boundary beside a long one, once both lanes' table rows have held a longer request.
        {
            infernix::EngineOptions options        = engine_options(artifact, ngram, dflash2, 2);
            options.speculative.draft_tokens       = 3;
            options.speculative.ngram_draft_tokens = 0;
            infernix::Engine engine(options, infernix::test::engine_host());
            std::vector<Tokens> prompts;
            for (const std::string& text : texts()) { prompts.push_back(engine.tokenize_text(text)); }
            (void)run(engine, std::span<const Tokens>(prompts).first(2), 2);
            infernix::GenerationHandle longer = engine.submit(engine.prepare_tokens(prompts[0]), request_of(kOutputs, 0.0F, 1));
            bool complete                     = true;
            const std::uint64_t before        = shared_rounds(engine, 2);
            for (std::size_t i = 0; i < 16; ++i) {
                const Tokens& prompt = prompts[2 + i % 6];
                const auto n         = static_cast<std::uint32_t>(prompt.size());
                const infernix::GenerationResult result =
                    engine.submit(engine.prepare_tokens(prompt), request_of((n + 12 + kPage - 1) / kPage * kPage - n, 0.0F, 1)).wait();
                complete = complete && (prompt.size() + result.generated_token_ids.size()) % kPage == 0;
            }
            failures += check(complete, "page ends: sixteen requests ran to a page boundary");
            failures += check(shared_rounds(engine, 2) > before + 20, "page ends: they shared rounds with the long request");
            const infernix::GenerationResult result = longer.wait();
            beside.push_back({prompts[0], result.generated_token_ids, result.speculative});
        }
        infernix::EngineOptions scoring;
        scoring.artifact_path = artifact;
        scoring.purpose       = infernix::EnginePurpose::CausalScoring;
        scoring.max_context   = kContext;
        scoring.prefill_chunk = kContext;
        scoring.kv_cache      = infernix::KvCacheStorage::BFloat16;
        scoring.lossless      = true;
        scoring.fast_paths    = false;
        if (ngram != nullptr) { scoring.ngram_volume_path = ngram; }
        infernix::Engine reference(scoring, infernix::test::engine_host());
        std::vector<std::vector<double>> alone_regrets;
        for (const Stream& stream : alone) { alone_regrets.push_back(regrets(reference, stream)); }
        for (const auto& [rows, streams] : together) { failures += judge(reference, std::to_string(rows) + " at once", streams, alone, alone_regrets); }
        failures += judge(reference, "page ends", beside, alone, alone_regrets);
        double greedy_mean = 0.0, sampled_mean = 0.0;
        for (std::size_t i = 0; i < sampled.size(); ++i) {
            greedy_mean += mean(alone_regrets[i]) / static_cast<double>(sampled.size());
            sampled_mean += mean(regrets(reference, sampled[i])) / static_cast<double>(sampled.size());
        }
        std::printf("mean regret: sampled at T 0.8 %.4f, greedy %.4f\n", sampled_mean, greedy_mean);
        std::printf(failures == 0 ? "shared rounds passed\n" : "shared rounds: %d failure(s)\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
