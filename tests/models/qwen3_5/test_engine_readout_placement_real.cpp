// Prompt-readout placement (candidates RX-60): a readout request takes its log-probabilities from the first head's
// logits where that head covers the prompt's last row, and projects the saved hidden row separately where it does not.
// No switch forces either path, so the placement is checked by engagement (a counter of readouts taken from the head)
// and by observable invariants of the readout (validity below, and the constraint case: the readout is the unmasked
// distribution while the staged token obeys the mask). Where the two placements agree bit for bit is not asserted: a
// prefill group's separate projection runs the MLP over the group's columns and may differ from a lone row's by float rounding.
// Per route (default, reproducible = --fast-paths off, lossless), on the artifact INFERNIX_TEST_ARTIFACT (the 27B):
//   cold         one prompt each of 37, 200 and 700 tokens, no prefix reuse;
//   suffix       a 600-token prompt, then it plus 8, 40 and 128 new tokens with prefix reuse (a cache hit and a suffix);
//   full hit     one prompt twice with prefix reuse (the second takes the cached tail hidden: sample_from_hidden);
//   constraint   readout plus a constraint that excludes the top token, cold and as a full hit (the readout must be
//                the unmasked distribution and the staged token must obey the mask);
//   lanes        1, 2, 4 and 8 readout prompts admitted together behind a blocker, and 4 readouts beside 4 ordinary
//                requests.
// A readout is the log-probabilities of 256 tokens, the unrestricted top token and its log-probability. The plain Engine
// (no groups) makes every readout request a single row, so exactly that many readouts must come from the head's logits;
// the default route also runs the lanes on an Engine with prefill groups (the candidate fast path), where a group's
// rows keep the separate projection and a lone row takes the head's logits.
//
//   INFERNIX_TEST_ARTIFACT=model.infernix infernix_qwen3_5_readout_placement_real_test [default] [reproducible] [lossless]
//
// Skips (77) without the artifact.

#include "real_family.h"
#include "real_test_artifact.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/qwen3_5/program/prompt_readout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;
namespace seam = infernix::models::qwen3_5::testing;

constexpr std::uint32_t kMaxContext = 2048;
constexpr std::uint32_t kReply      = 6;

enum class Route { Default, Reproducible, Lossless };

const char* name_of(Route route) {
    return route == Route::Default ? "default" : route == Route::Reproducible ? "reproducible" : "lossless";
}

struct Out {
    std::string label;
    bool readout = false;
    std::vector<float> logprobs;
    infernix::TokenId top = 0;
    float top_logprob     = 0.0F;
    Tokens tokens;
};

Out collect(std::string label, const infernix::GenerationResult& result, bool readout_expected) {
    Out out;
    out.label  = std::move(label);
    out.tokens = result.generated_token_ids;
    if (readout_expected) {
        if (!result.readout.has_value() || result.readout->logprobs.size() != infernix::kMaximumReadoutTokens) {
            throw std::runtime_error(out.label + ": a readout request returned no (or a short) readout");
        }
        out.readout     = true;
        out.logprobs    = result.readout->logprobs;
        out.top         = result.readout->top_token;
        out.top_logprob = result.readout->top_logprob;
    }
    return out;
}

infernix::EngineOptions engine_options(const char* artifact, Route route, bool groups) {
    infernix::EngineOptions options;
    options.artifact_path                              = artifact;
    options.context_cache.host_capacity_bytes          = infernix::test::kTestHostTierBytes;
    options.max_context                                = kMaxContext;
    options.kv_capacity                                = infernix::KvCapacityPolicy::explicit_capacity(8 * kMaxContext);
    options.max_concurrency                            = 8;
    options.max_pending_requests                       = 16;
    options.context_cache.hybrid.device_snapshot_slots = 8;
    options.speculative.backend                        = infernix::SpeculativeBackend::None;
    options.enable_vision                              = false;
    if (route != Route::Default) { options.fast_paths = false; }
    if (route == Route::Lossless) {
        options.lossless = true;
        options.kv_cache = infernix::KvCacheStorage::BFloat16;
    }
    options.prefill_groups = groups;
    if (groups) { options.fast_path_candidates = {infernix::FastPath::PrefillGroups}; }
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::fprintf(stderr, "%s\n", d.message.c_str()); }
    };
    return options;
}

// The prompt's distinct tokens, then ids counting up: kMaximumReadoutTokens in all.
Tokens readout_tokens(std::span<const infernix::TokenId> prompt) {
    Tokens out;
    for (const infernix::TokenId t : prompt) {
        if (out.size() >= infernix::kMaximumReadoutTokens / 2) { break; }
        if (std::find(out.begin(), out.end(), t) == out.end()) { out.push_back(t); }
    }
    for (infernix::TokenId id = 0; out.size() < infernix::kMaximumReadoutTokens; ++id) {
        if (std::find(out.begin(), out.end(), id) == out.end()) { out.push_back(id); }
    }
    return out;
}

infernix::RequestOptions request(const Tokens& readout, bool reuse, std::uint32_t outputs = kReply) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.sampling.seed           = 0;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.readout_tokens          = readout;
    options.stop.include_model_defaults       = false;
    return options;
}

Tokens synthetic(const infernix::Engine& engine, std::size_t count, int seed) {
    static const char* const words[] = {"quiet", "amber", "harbour", "ledger", "orchard", "signal", "bridge", "lantern",
                                        "archive", "valley", "engine", "garden", "compass", "river", "meadow"};
    std::string text;
    for (int i = 0; text.size() < count * 12; ++i) {
        text += std::string("Note ") + std::to_string(i * 7 + seed) + ": the " + words[(i + seed) % 15] + " near the " +
                words[(i * 3 + seed) % 15] + " was " + std::to_string((i * 13 + seed) % 97) + " steps away.\n";
    }
    Tokens ids = engine.tokenize_text(text);
    if (ids.size() < count) { throw std::runtime_error("a synthetic prompt's text is too short"); }
    ids.resize(count);
    return ids;
}

struct Session {
    infernix::Engine& engine;
    std::vector<Out> outs;
    std::uint64_t readout_requests = 0;
};

Out run_one(Session& s, const std::string& label, const Tokens& prompt, infernix::RequestOptions options) {
    const bool wants = !options.execution.readout_tokens.empty();
    if (wants) { ++s.readout_requests; }
    Out out = collect(label, s.engine.generate(s.engine.prepare_tokens(prompt), std::move(options)), wants);
    s.outs.push_back(out);
    return out;
}

// `readouts` prompts behind a blocker (admitted together), then `ordinary` plain requests beside them.
void lanes(Session& s, const std::string& label, std::size_t readouts, std::size_t ordinary) {
    auto blocker = s.engine.submit(s.engine.prepare_tokens(synthetic(s.engine, 900, 99)), request({}, false, 2));
    struct Pending {
        std::string label;
        bool readout;
        infernix::GenerationHandle handle;
    };
    std::vector<Pending> pending;
    for (std::size_t i = 0; i < readouts; ++i) {
        const Tokens prompt = synthetic(s.engine, 37 + 23 * i, static_cast<int>(10 + i));
        ++s.readout_requests;
        pending.push_back({label + " readout " + std::to_string(i), true,
                           s.engine.submit(s.engine.prepare_tokens(prompt), request(readout_tokens(prompt), false))});
    }
    for (std::size_t i = 0; i < ordinary; ++i) {
        const Tokens prompt = synthetic(s.engine, 90 + 31 * i, static_cast<int>(40 + i));
        pending.push_back({label + " ordinary " + std::to_string(i), false,
                           s.engine.submit(s.engine.prepare_tokens(prompt), request({}, false, 16))});
    }
    for (Pending& p : pending) { s.outs.push_back(collect(p.label, p.handle.wait(), p.readout)); }
    (void)blocker.wait();
}

void single_scenarios(Session& s) {
    for (const std::size_t length : {37U, 200U, 700U}) {
        const Tokens prompt = synthetic(s.engine, length, 1);
        run_one(s, "cold " + std::to_string(length), prompt, request(readout_tokens(prompt), false));
    }
    {
        const Tokens base = synthetic(s.engine, 600, 2);
        run_one(s, "suffix base", base, request(readout_tokens(base), true));
        for (const std::size_t extra : {8U, 40U, 128U}) {
            Tokens longer = base;
            const Tokens tail = synthetic(s.engine, extra, static_cast<int>(50 + extra));
            longer.insert(longer.end(), tail.begin(), tail.end());
            run_one(s, "suffix +" + std::to_string(extra), longer, request(readout_tokens(longer), true));
        }
    }
    {
        const Tokens prompt = synthetic(s.engine, 300, 3);
        run_one(s, "full hit first", prompt, request(readout_tokens(prompt), true));
        run_one(s, "full hit second", prompt, request(readout_tokens(prompt), true));
    }
    {
        // The mask excludes the unrestricted top token: the readout must still name it, the staged token must not be it.
        const Tokens prompt   = synthetic(s.engine, 250, 4);
        const Tokens readout  = readout_tokens(prompt);
        const Out probe       = run_one(s, "constraint probe", prompt, request(readout, false, 1));
        Tokens allowed; // a constraint step permits at most kMaximumConstraintChoices tokens
        for (const infernix::TokenId t : readout) {
            if (allowed.size() == infernix::kMaximumConstraintChoices) { break; }
            if (t != probe.top) { allowed.push_back(t); }
        }
        for (const bool reuse : {false, true, true}) {
            infernix::RequestOptions options = request(readout, reuse, 1);
            options.execution.constraint.steps = {allowed};
            const Out out = run_one(s, std::string("constraint ") + (reuse ? "reuse" : "cold"), prompt, std::move(options));
            if (out.top != probe.top || std::memcmp(out.logprobs.data(), probe.logprobs.data(), out.logprobs.size() * sizeof(float)) != 0 ||
                out.tokens.size() != 1 || out.tokens[0] == probe.top ||
                std::find(allowed.begin(), allowed.end(), out.tokens[0]) == allowed.end()) {
                throw std::runtime_error(out.label + ": the readout moved with the constraint, or the staged token ignored the mask");
            }
        }
    }
}

void lane_scenarios(Session& s) {
    for (const std::size_t n : {1U, 2U, 4U, 8U}) { lanes(s, "lanes " + std::to_string(n), n, 0); }
    lanes(s, "mixed 4+4", 4, 4);
}

// A readout's observable invariants, independent of where the Program took it: finite log-probabilities of a
// distribution (each at most 0, their probabilities summing to at most 1), a top log-probability at least every
// listed one, and, unconstrained at temperature 0, the staged first token being the readout's top token. A listed
// token that is the top token carries the top log-probability (two reductions of one row: equal to float rounding).
int check_valid(const Out& out) {
    constexpr float kSlack = 1.0e-4F;
    int failures           = 0;
    auto fail              = [&](const char* what) {
        std::printf("FAIL %s: %s\n", out.label.c_str(), what);
        ++failures;
    };
    if (!out.readout) { return 0; }
    double mass = 0.0;
    for (const float v : out.logprobs) {
        if (!std::isfinite(v) || v > kSlack) { fail("a log-probability is not finite or exceeds 0"); break; }
        if (v > out.top_logprob + kSlack) { fail("a listed log-probability exceeds the top log-probability"); break; }
        mass += std::exp(static_cast<double>(v));
    }
    if (mass > 1.0 + 1.0e-3) { fail("the listed probabilities sum past 1"); }
    if (!std::isfinite(out.top_logprob) || out.top_logprob > kSlack) { fail("the top log-probability is not finite or exceeds 0"); }
    if (out.label.rfind("constraint ", 0) != 0 && (out.tokens.empty() || out.tokens[0] != out.top)) {
        fail("the staged first token is not the readout's top token");
    }
    return failures;
}

// One Engine's scenarios: its results and how many readouts it took from the head's logits.
struct Run {
    std::vector<Out> outs;
    std::uint64_t requests  = 0;
    std::uint64_t from_head = 0;
};

Run run_engine(const char* artifact, Route route, bool groups) {
    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, route, groups));
    const std::uint64_t before = seam::prompt_readouts_from_head();
    Session session{engine, {}, 0};
    if (!groups) { single_scenarios(session); }
    lane_scenarios(session);
    return {std::move(session.outs), session.readout_requests, seam::prompt_readouts_from_head() - before};
}

} // namespace

INFERNIX_REAL_TEST(readout_placement) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_TEST_ARTIFACT\n");
        return 77;
    }
    std::vector<Route> routes;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "default") { routes.push_back(Route::Default); }
        if (arg == "reproducible") { routes.push_back(Route::Reproducible); }
        if (arg == "lossless") { routes.push_back(Route::Lossless); }
    }
    if (routes.empty()) { routes = {Route::Default, Route::Reproducible, Route::Lossless}; }

    int failures = 0;
    try {
        for (const Route route : routes) {
            // The plain Engine (no groups): every readout is a single row. The group Engine: default route only (the other
            // routes form no groups).
            for (const bool groups : {false, true}) {
                if (groups && route != Route::Default) { continue; }
                const std::string where = std::string(name_of(route)) + (groups ? " with prefill groups" : "");
                const Run run           = run_engine(artifact, route, groups);
                for (const Out& out : run.outs) { failures += check_valid(out); }
                std::printf("%s: %zu results; readouts taken from the head's logits: %llu of %llu readout requests\n",
                            where.c_str(), run.outs.size(), static_cast<unsigned long long>(run.from_head),
                            static_cast<unsigned long long>(run.requests));
                if (!groups && run.from_head != run.requests) {
                    std::printf("FAIL %s: every single-row readout must take the placement (%llu of %llu did)\n", where.c_str(),
                                static_cast<unsigned long long>(run.from_head),
                                static_cast<unsigned long long>(run.requests));
                    ++failures;
                }
                if (groups && (run.from_head == 0 || run.from_head > run.requests)) {
                    std::printf("FAIL %s: expected some lone rows on the placement and never more than the requests\n",
                                where.c_str());
                    ++failures;
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf(failures == 0 ? "PASS\n" : "FAIL: %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
