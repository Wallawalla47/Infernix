// A chain is a different physical execution of the same sampled requests.
// Compare to the public plain route, including across a page boundary.
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "core/paged_kv_storage.h"
#include "core/weight_view.h"
#include "models/mistral5/program/program.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <map>
#include <vector>

namespace {
using namespace infernix;

void check(bool result, const char* message) {
    if (!result) { throw std::runtime_error(message); }
}

struct Trial {
    std::vector<TokenId> input;
    RequestOptions request;
    std::vector<TokenId> plain;
    FinishReason reason{};
};

void verify_penalties(Engine& engine, const Trial& t) {
    auto capture = t.request;
    capture.execution.constraint.capture_logits = true;
    for (const auto id : t.plain) { capture.execution.constraint.steps.push_back({id}); }
    const auto replay = engine.generate(engine.prepare_tokens(t.input), capture);
    check(replay.constrained_draws.size() == t.plain.size(), "penalty logit history");
    std::vector<int> count(262144);
    for (std::size_t i = 0; i < t.plain.size(); ++i) {
        const auto& logits = replay.constrained_draws[i].logits;
        check(logits.size() == count.size(), "penalty vocabulary");
        int winner = 0;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int id = 0; id < 262144; ++id) {
            const float score = logits[id] - count[id] * 2.0F;
            if (score > maximum) { maximum = score; winner = id; }
        }
        check(winner == t.plain[i], "frequency penalty counted incorrectly");
        ++count[t.plain[i]];
    }
    // Force an observable decision between the first generated token and
    // a fresh one. Put the crossover between one and two occurrences.
    const auto& logits = replay.constrained_draws[1].logits;
    const auto prior = t.plain.front();
    int other = -1;
    for (int id = 0; id < 262144; ++id) {
        const float gap = logits[prior] - logits[id];
        if (std::abs(gap) >= 0.125F && std::abs(gap) < 3.0F) { other = id; break; }
    }
    check(other >= 0, "need two logits within penalty range");
    const float penalty = (logits[prior] - logits[other]) / 1.5F;
    const auto choose = [&](int occurrences) {
        return logits[prior] - penalty * occurrences > logits[other] ? prior : other;
    };
    check(choose(1) != choose(2), "mutation did not change the predicted winner");
    capture.execution.requested_output_tokens = 2;
    capture.execution.sampling.frequency_penalty = penalty;
    capture.execution.constraint.steps = {{prior}, {prior, other}};
    const auto probe = engine.generate(engine.prepare_tokens(t.input), capture);
    check(probe.generated_token_ids == std::vector<TokenId>{prior, choose(1)}, "doubled penalty on second draw");
    std::printf("penalty %.6f: one count %d, two counts %d\n", penalty, choose(1), choose(2));
}

void confidence_cut(EngineOptions options, const std::vector<Trial>& cases) {
    options.speculative.draft_tokens = 3;
    for (float p : {-0.1F, 1.01F, std::numeric_limits<float>::quiet_NaN()}) {
        options.speculative.draft_min_p = p;
        bool rejected = false;
        try { (void)Engine::plan(options); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "invalid proposal probability");
    }
    struct Totals {
        std::uint64_t offered = 0, accepted = 0, ordinary = 0;
        bool operator==(const Totals&) const = default;
    };
    auto run = [&](float p, bool graph) {
        options.speculative.draft_min_p = p;
        options.use_cuda_graph = graph;
        Engine engine = infernix::test::start_engine(options);
        check(engine.options().speculative.draft_min_p == p && engine.options().use_cuda_graph == graph,
              "confidence gate discarded at startup");
        if (options.speculative.proposal_head == ProposalHead::Optimized) {
            check(engine.options().speculative.proposal_head == ProposalHead::Optimized, "indexed draft disabled");
            check(!engine.load_summary().draft_head_screen, "proposal cut used a screened denominator");
        }
        Totals totals;
        for (const auto& t : cases) {
            const auto got = engine.generate(engine.prepare_tokens(t.input), t.request);
            check(got.generated_token_ids == t.plain && got.finish_reason == t.reason,
                  "gated verification changed plain IDs or termination");
            if (!t.request.execution.constraint.empty()) {
                check(!got.speculative.rounds, "forced token entered gated MTP");
                continue;
            }
            totals.offered += got.speculative.drafted_tokens;
            totals.accepted += got.speculative.accepted_tokens;
            totals.ordinary += got.speculative.fallback_steps;
        }
        check(!engine.runtime_stats().device_main_kv_occupied_pages, "gated MTP leaked pages");
        std::printf("gate %.3f graph=%d drafts %llu accepted %llu ordinary %llu\n", p, graph,
                    static_cast<unsigned long long>(totals.offered),
                    static_cast<unsigned long long>(totals.accepted),
                    static_cast<unsigned long long>(totals.ordinary));
        return totals;
    };
    const auto all = run(0, true);
    const auto some = run(0.5F, true);
    const auto eager = run(0.5F, false);
    const auto strict = run(1, false);
    check(eager == some && all.offered > some.offered && some.offered > strict.offered &&
          some.accepted && strict.ordinary > some.ordinary && some.ordinary > all.ordinary,
          "threshold failed to shorten the verified chain");
    std::puts("PASS confidence cuts and uncapped target draws");
}

// The two comparisons below run in steps, so that starts on the same weights follow each other and take the model the last one
// kept (models/engine_host.h): the plans, which read the free memory, before the first start of the process; the plain
// replies; then the drafted ones.
// What the output head stored by bits (ops::SplitHead) takes beyond the same head row by row, which scoring and --no-head-screens keep.
constexpr std::uint64_t kHeadByBits = 262144ULL * (3072 / 64 * (736 + 384) / 16 + 4 - (3072 + 3072 / 32 * 2));

struct AutomaticDepth {
    struct History {
        RequestOptions request;
        std::vector<ConstrainedDraw> observed;
    };
    EngineOptions plain, automatic;
    EnginePlan captured;
    std::vector<std::vector<TokenId>> expected;
    std::array<History, 2> histories;
};

AutomaticDepth plan_automatic_depth(EngineOptions options) {
    options.kv_cache = KvCacheStorage::Int8Group64;
    options.max_concurrency = 1;
    options.speculative = {};
    const auto plain = Engine::plan(options);
    auto automatic = options;
    automatic.speculative.backend_auto = automatic.speculative.draft_tokens_auto = true;
    auto fixed = options;
    fixed.speculative.backend = SpeculativeBackend::Mtp;
    fixed.speculative.draft_tokens = 1;
    fixed.speculative.ngram_draft_tokens = 7; // as --spec auto
    const auto one = Engine::plan(fixed);
    const auto same = [](const EnginePlan& a, const EnginePlan& b) {
        return a.fits && b.fits && a.vram.weights_bytes == b.vram.weights_bytes &&
               a.vram.minimum_reservation_bytes == b.vram.minimum_reservation_bytes;
    };
    check(one.vram.weights_bytes > plain.vram.weights_bytes, "K1 plan");
    fixed.speculative.draft_tokens = 0;
    check(same(one, Engine::plan(fixed)), "implicit K1 plan");
    fixed.speculative.draft_tokens = 3;
    check(!same(one, Engine::plan(fixed)), "fixed draft depth ignored");
    fixed.speculative.draft_tokens = 0;
    fixed.speculative.draft_tokens_auto = true;
    check(same(Engine::plan(automatic), Engine::plan(fixed)), "automatic drafter and automatic length plan");
    for (const auto count : {4U, 5U}) {
        auto lanes = automatic, expected = count == 4 ? fixed : options;
        lanes.max_concurrency = expected.max_concurrency = count;
        check(same(Engine::plan(lanes), Engine::plan(expected)), "automatic drafting ends at four lanes");
    }
    auto scoring = automatic;
    scoring.purpose = EnginePurpose::CausalScoring;
    check(Engine::plan(scoring).vram.weights_bytes == plain.vram.weights_bytes - kHeadByBits, "scoring loaded a draft");
    auto invalid = automatic;
    invalid.speculative.draft_tokens_auto = false;
    bool refused = false;
    try { (void)Engine::plan(invalid); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "automatic backend accepted fixed depth");
    automatic.use_cuda_graph = true;
    AutomaticDepth out;
    out.captured = Engine::plan(automatic);
    out.plain = std::move(options);
    out.automatic = std::move(automatic);
    return out;
}

void plain_replies(AutomaticDepth& depth, const std::vector<Trial>& cases) {
    auto& expected = depth.expected;
    Engine engine = infernix::test::start_engine(depth.plain);
    check(engine.options().speculative.backend == SpeculativeBackend::None, "disabled drafter");
    check(!engine.options().speculative.ngram_draft_tokens, "copies without a drafter or a window");
    for (const auto& t : cases) {
        expected.push_back(engine.generate(engine.prepare_tokens(t.input), t.request).generated_token_ids);
    }
    // K1 can put step 10 on a bonus, which is never compared
    // to a proposal. Keep that trajectory and change a run of
    // consecutive positions too, so it must reach a draft slot.
    check(expected[1].size() > 15, "short observation history");
    for (std::size_t h = 0; h < depth.histories.size(); ++h) {
        auto& [forced, observed] = depth.histories[h];
        forced.output.raw = true;
        forced.stop.include_model_defaults = false;
        forced.execution.sampling.temperature = 0.0F;
        forced.execution.requested_output_tokens = 16;
        auto& trajectory = forced.execution.constraint;
        trajectory.capture_logits = true;
        for (int i = 0; i < 16; ++i) {
            const auto id = expected[1][i];
            const bool change = h == 0 ? i == 10 : i >= 9 && i < 13;
            trajectory.steps.push_back({change ? (id + 1) % 262144 : id});
            trajectory.observe.push_back({0, 77, 1223, 262143});
        }
        auto run = engine.generate(engine.prepare_tokens(cases[1].input), forced);
        observed = std::move(run.constrained_draws);
        check(observed.size() == 16 && !run.speculative.rounds, "plain observation length");
    }
}

void automatic_depth(AutomaticDepth& depth, const std::vector<Trial>& cases, bool indexed_test = false) {
    using History = AutomaticDepth::History;
    const auto& captured = depth.captured;
    Engine engine = infernix::test::start_engine(depth.automatic);
    check(engine.options().use_cuda_graph && captured.vram.graph_allowance_bytes.value_or(0) &&
          captured.vram.graph_allowance_bytes == engine.memory_summary().cuda_graph_allowance_bytes,
          "startup graph budget for automatic MTP");
    const auto& spec = engine.options().speculative;
    if (indexed_test) {
        const bool selected = depth.plain.logits_dtype == LogitsDtype::FP32;
        check(spec.proposal_head == (selected ? ProposalHead::Optimized : ProposalHead::Full),
              "wrong automatic proposal head");
        const bool screened = std::getenv("INFERNIX_TEST_MISTRAL5_SCREENED") != nullptr;
        check(engine.load_summary().draft_head_screen == (selected && screened), "wrong automatic screen");
    }
    check(spec.backend == SpeculativeBackend::Mtp && spec.draft_tokens == 3 &&
          !spec.backend_auto && spec.draft_tokens_auto, "automatic backend unresolved");
    check(spec.ngram_draft_tokens == 7 && !spec.ngram_draft_tokens_auto, "automatic copies unresolved");
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& t = cases[i];
        const auto got = engine.generate(engine.prepare_tokens(t.input), t.request);
        check(got.generated_token_ids == depth.expected[i], "automatic chain changed greedy or sampled IDs");
    }
    check(engine.runtime_stats().speculative_accepted_tokens > 0, "auto never accepted");
    auto replay = [&](History& history, bool capture) {
        auto& [forced, observed] = history;
        auto& trajectory = forced.execution.constraint;
        trajectory.capture_logits = capture;
        auto run = engine.generate(engine.prepare_tokens(cases[1].input), forced);
        const auto& stats = run.speculative;
        std::printf("observed history full=%d rows=%zu rounds=%llu accepted %llu/%llu\n", capture,
                    run.constrained_draws.size(), static_cast<unsigned long long>(stats.rounds),
                    static_cast<unsigned long long>(stats.accepted_tokens),
                    static_cast<unsigned long long>(stats.drafted_tokens));
        check(stats.rounds && stats.drafted_tokens, "missing verification on measured history");
        check(run.constrained_draws.size() == observed.size(), "lost committed observation");
        for (std::size_t i = 0; i < observed.size(); ++i) {
            const auto& a = observed[i];
            const auto& b = run.constrained_draws[i];
            check(a.token == trajectory.steps[i][0] && a.token == b.token && a.mass == b.mass &&
                  a.log_mass == b.log_mass && a.probabilities == b.probabilities &&
                  a.top_logprob == b.top_logprob && a.observed_logprobs == b.observed_logprobs &&
                  a.logits.size() == 262144 && (capture ? a.logits == b.logits : b.logits.empty()),
                  "provisional observation published or target values changed");
        }
        return stats.accepted_tokens > 0 && stats.accepted_tokens < stats.drafted_tokens;
    };
    for (bool capture : {true, false}) {
        const auto single = replay(depth.histories[0], capture);
        const auto span = replay(depth.histories[1], capture);
        check(single || span, "no history exercised both a matching draft and a correction");
    }
}

void check_packed_failures() {
    using namespace models::mistral5;
    for (int width = 2; width <= kMaxDrafts + 1; ++width) {
        for (int bad = 0; bad < width * 3; ++bad) {
            std::array<int, kMaxVerifyColumns> faults{};
            faults[bad] = 1;
            for (int row = 0; row < 3; ++row) {
                for (int kept = 0; kept < width; ++kept) {
                    const bool visible = bad / width == row && bad % width <= kept;
                    check(reached_unpackable(faults, row, width, kept + 1) == visible,
                          "packed fault in wrong lane or outside accepted prefix");
                }
            }
        }
    }
}

struct ConcurrentChain {
    EngineOptions plain, drafted;
    EnginePlan plan;
    KvCacheStorage storage{};
    unsigned depth = 0;
    bool window = false; // the ring wraps
    struct Replies {
        Trial wrap;
        std::vector<ConstrainedDraw> reference;
        std::vector<Trial> jobs;
    } replies;
};

ConcurrentChain plan_concurrent_chain(EngineOptions options, KvCacheStorage storage, unsigned depth) {
    const auto head = options.speculative.proposal_head;
    options.speculative = {};
    options.kv_cache = storage;
    options.max_concurrency = 1;
    options.prefill_chunk = 128;
    ConcurrentChain out;
    out.storage = storage;
    out.depth = depth;
    out.window = kv_storage_has_exact_window(storage);
    if (out.window) { options.max_context = 1152; }
    out.plain = options;
    options.max_concurrency = 8;
    options.use_cuda_graph = depth != 3;
    options.speculative.backend = SpeculativeBackend::Mtp;
    options.speculative.proposal_head = head;
    options.speculative.draft_tokens = depth;
    const auto full = Engine::plan(options);
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(out.window ? 1152 : 513);
    if (storage == KvCacheStorage::Fp8E4M3Row256) {
        const auto room = full.vram.headroom_bytes + full.vram.left_bytes + full.vram.expert_cache_bytes.value_or(0);
        constexpr auto allowance = 1536ULL << 20;
        if (room > allowance) { options.vram_headroom_bytes = room - allowance; }
    }
    out.plan = Engine::plan(options);
    check(full.fits && out.plan.fits && out.plan.vram.kv_tokens == (out.window ? 1152 : 576), "shared MTP pool");
    out.drafted = std::move(options);
    return out;
}

void plain_replies(ConcurrentChain& chain) {
    auto& [wrap, reference, jobs] = chain.replies;
    Engine plain = infernix::test::start_engine(chain.plain);
    const auto text = plain.tokenize_text("Paris is the capital of France. The capital of Italy is Rome. ");
    if (chain.window) {
        // The first non-sink slot (64) wraps at position 1088.
        // Force improbable continuations across it and observe
        // all logits, including those after rejected writes.
        for (int j = 0; j < 1084; ++j) { wrap.input.push_back(text[j % text.size()]); }
        auto& r = wrap.request;
        r.output.raw = true;
        r.stop.include_model_defaults = false;
        r.execution.requested_output_tokens = 14;
        r.execution.sampling.temperature = 0.0F;
        r.execution.constraint.capture_logits = true;
        for (int j = 0; j < 14; ++j) { r.execution.constraint.steps.push_back({1200 + j * 881}); }
        reference = plain.generate(plain.prepare_tokens(wrap.input), r).constrained_draws;
        check(reference.size() == 14, "missing plain wrap history");
    }
    for (int i = 0; i < 9; ++i) {
        Trial t;
        const int n = i == 0 ? 60 : i == 8 ? 67 : i + 5;
        for (int j = 0; j < n; ++j) { t.input.push_back(text[(j + 2 * i) % text.size()]); }
        t.request.output.raw = true;
        t.request.stop.include_model_defaults = false;
        t.request.execution.requested_output_tokens = i == 0 ? 44 : 26 + i;
        auto& sample = t.request.execution.sampling;
        sample.temperature = (i % 2) ? 0.8F : 0.0F;
        sample.top_k = (i == 1 || i == 5) ? 0 : 16;
        if (i == 1) { sample.min_p = 0.005F; }
        if (i == 5) { sample.top_p = 0.84F; }
        sample.seed = 317 + i;
        sample.presence_penalty = i % 3 == 0 ? 0.0F : 0.625F;
        sample.frequency_penalty = i % 3 == 0 ? 0.0F : 0.25F;
        const auto result = plain.generate(plain.prepare_tokens(t.input), t.request);
        t.plain = result.generated_token_ids;
        t.reason = result.finish_reason;
        check(t.plain.size() == t.request.execution.requested_output_tokens, "concurrency baseline");
        jobs.push_back(std::move(t));
    }
}

// The nine-page pool fills with one crossing row and seven one-page
// rows. A ninth request needs two pages as the earlier rows retire.
void concurrent_chain(const ConcurrentChain& chain) {
    const auto& [wrap, reference, jobs] = chain.replies;
    const auto& options = chain.drafted;
    const auto& plan = chain.plan;
    const auto depth = chain.depth;
    Engine engine = infernix::test::start_engine(options);
    const auto memory = engine.memory_summary();
    check(engine.options().use_cuda_graph == options.use_cuda_graph &&
          plan.vram.graph_allowance_bytes == memory.cuda_graph_allowance_bytes &&
          bool(memory.cuda_graph_allowance_bytes) == options.use_cuda_graph, "C8 graph resolution");
    std::printf("C8 K%u graph allowance %llu actual %llu bytes\n", depth,
                static_cast<unsigned long long>(memory.cuda_graph_allowance_bytes),
                static_cast<unsigned long long>(memory.cuda_graph_measured_bytes));
    const auto submit = [&](const Trial& t) { return engine.submit(engine.prepare_tokens(t.input), t.request); };
    std::vector<GenerationHandle> handles;
    for (const auto& t : jobs) { handles.push_back(submit(t)); }
    unsigned long long drafted = 0, accepted = 0, verification = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const auto result = handles[i].wait();
        const auto& t = jobs[i];
        if (result.generated_token_ids != t.plain || result.finish_reason != t.reason) {
            throw std::runtime_error("concurrent chain vs plain, row " + std::to_string(i) +
                                     ", K=" + std::to_string(depth));
        }
        verification += result.speculative.rounds;
        drafted += result.speculative.drafted_tokens;
        accepted += result.speculative.accepted_tokens;
    }
    const auto stats = engine.runtime_stats();
    const auto rounds = stats.execution.decode_by_batch[7].count;
    std::printf("MTP K%u eight-row batches %llu accepted %llu/%llu frames %u\n", depth,
                static_cast<unsigned long long>(rounds), accepted, drafted, stats.memory.device.expert_frames);
    check(verification > stats.execution.decode_by_batch[0].count, "verified only solo rows");
    check(rounds && accepted && accepted < drafted && !stats.device_main_kv_occupied_pages &&
          stats.memory.device.mtp_kv, "missing concurrent verification or leaked pages");
    if (chain.storage == KvCacheStorage::Fp8E4M3Row256) {
        check(stats.expert_cache && stats.expert_cache->promotions > stats.expert_cache->frames,
              "missing cache replacement under pressure");
    }

    // Shorten one row at a stop, run a forced row one token at a time,
    // and require an independent penalized row to survive compaction.
    auto forced = jobs[1];
    forced.request.execution.requested_output_tokens = 3;
    const std::vector<TokenId> wanted(forced.input.begin(), forced.input.begin() + 3);
    forced.request.execution.constraint.steps = {{wanted[0]}, {wanted[1]}, {wanted[2]}};
    auto stopped = jobs[2];
    stopped.request.stop.token_ids = {stopped.plain[5]};
    auto a = submit(jobs[0]);
    auto b = submit(forced);
    auto c = submit(stopped);
    auto d = submit(jobs[5]);
    const auto constrained = b.wait();
    const auto early = c.wait();
    check(constrained.generated_token_ids == wanted && !constrained.speculative.rounds,
          "mixed forced row");
    check(early.finish_reason == FinishReason::StopToken && early.generated_token_ids.size() < stopped.plain.size(),
          "independent stop");
    check(a.wait().generated_token_ids == jobs[0].plain && d.wait().generated_token_ids == jobs[5].plain,
          "constrained sibling changed another row");

    auto survivor = submit(jobs[3]);
    auto cancelled = submit(jobs[4]);
    check(cancelled.wait(nullptr, CancellationView([] { return true; })).finish_reason == FinishReason::Cancelled,
          "MTP cancellation");
    check(survivor.wait().generated_token_ids == jobs[3].plain, "MTP cancellation damaged sibling");
    check(submit(jobs[4]).wait().generated_token_ids == jobs[4].plain, "MTP slot reuse after cancellation");
    check(!engine.runtime_stats().device_main_kv_occupied_pages, "MTP pages leaked");
    if (chain.window) {
        const auto probe = submit(wrap).wait();
        check(probe.constrained_draws.size() == reference.size() &&
              probe.speculative.drafted_tokens > probe.speculative.accepted_tokens, "wrap missing rejections");
        for (std::size_t i = 0; i < reference.size(); ++i) {
            check(reference[i].logits.size() == 262144 && reference[i].logits == probe.constrained_draws[i].logits,
                  "VQ wrap or rejected tail changed logits");
        }
        std::printf("PASS window wrap K%u 14 x 262144 logits\n", depth);
    }
}

void concurrent_chain(EngineOptions options, KvCacheStorage storage, unsigned depth) {
    auto chain = plan_concurrent_chain(std::move(options), storage, depth);
    plain_replies(chain);
    concurrent_chain(chain);
}

// The last thinking token and its forced close can share a forward call.
void control_pairs(const char* path) {
    EngineOptions options;
    options.artifact_path = path;
    options.max_context = 4096;
    options.max_concurrency = 1;
    options.expert_state_off = true;
    options.kv_cache = KvCacheStorage::Int8Group64;
    options.kv_capacity = KvCapacityPolicy::automatic();
    options.context_cache.enabled = false;
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Explain why tides occur in three sentences."}}});
    input.options.reasoning_effort = ReasoningEffort::Low;
    std::array<std::vector<TokenId>, 4> expected;
    for (bool automatic : {false, true}) {
        options.speculative.backend_auto = options.speculative.draft_tokens_auto = automatic;
        Engine engine = infernix::test::start_engine(options);
        if (automatic) { check(engine.options().speculative.backend == SpeculativeBackend::Mtp, "expected automatic MTP"); }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            // With budget two, the last thinking token and the close
            // finish at 2048 or 2049. The second call also crosses a page.
            auto prompt = input;
            if (i >= 2) {
                const auto goal = 2045 + (i - 2);
                const auto length = engine.prepare(input).token_ids().size();
                check(length < goal, "unexpected length of control prompt");
                auto& text = prompt.messages.front().parts.front().text;
                for (std::size_t j = length; j < goal; ++j) { text += " blue"; }
            }
            auto prepared = engine.prepare(prompt);
            if (i >= 2) { check(prepared.token_ids().size() == 2045 + (i - 2), "control prompt missed boundary"); }
            RequestOptions request;
            auto& e = request.execution;
            e.requested_output_tokens = 64;
            e.thinking.budget = i == 1 ? 5 : 2;
            e.sampling.temperature = i == 1 ? 0.7F : 0.0F;
            e.sampling.top_k = 20;
            e.sampling.seed = 73;
            e.sampling.frequency_penalty = i == 1 ? 0.2F : 0.0F;
            auto result = engine.generate(std::move(prepared), request);
            check(result.thinking.injected_tokens == 1 && result.generated_token_ids.size() > 12, "expected a close and reply");
            if (automatic) { check(result.generated_token_ids == expected[i], "MTP changed the reply after the control"); }
            else { expected[i] = std::move(result.generated_token_ids); }
        }
    }
    // Hold speculation and prefix publication fixed while testing
    // graph replay. The control comparison above runs without a cache.
    options.context_cache.enabled = true;
    options.context_cache.host_capacity_bytes = 1ULL << 30;
    options.speculative.backend_auto = options.speculative.draft_tokens_auto = true;
    for (const auto lanes : {1U, 2U}) {
        options.max_concurrency = lanes;
        std::map<int, std::vector<TokenId>> short_replies;
        std::array<std::vector<TokenId>, 2> pair_replies;
        for (const bool graphs : {false, true}) {
            options.use_cuda_graph = graphs;
            Engine engine = infernix::test::start_engine(options);
            check(engine.options().speculative.backend == SpeculativeBackend::Mtp, "short prompt requires MTP");
            // Eager and captured prompt suffixes must lead to the same
            // reply, including at the transitions between dispatches.
            for (int width : {41, 40, 32, 25, 24, 20, 19, 16, 8, 7, 1}) {
                auto ids = engine.tokenize_text("A walk in the woods at dawn can be an opportunity to find wildlife. "
                                                "Write a short guide to birdwatching and describe two suitable binoculars. "
                                                "Include some advice about picking the best weather, location and time of year.");
                check(ids.size() >= 41, "short prompt fixture");
                ids.resize(width);
                RequestOptions request;
                request.execution.requested_output_tokens = 16;
                request.execution.sampling.temperature = 0.0F;
                auto result = engine.generate(engine.prepare_tokens(std::move(ids)), request);
                if (graphs) { check(result.generated_token_ids == short_replies.at(width), "short prompt graph reply"); }
                else { short_replies.emplace(width, std::move(result.generated_token_ids)); }
            }
            if (lanes == 2) {
                // After a one-draft round only a matching row needs its next MTP
                // history entry. Exercise both rows over a page boundary, then
                // let the longer reply continue with one active lane.
                const auto submit = [&](int row) {
                    auto prompt = engine.tokenize_text(row ? "Write a detailed guide to keeping a garden in winter."
                                                           : "List the capitals of Europe in alphabetical order.");
                    prompt.resize(121 + row, prompt.back());
                    RequestOptions request;
                    request.output.raw = true;
                    request.stop.include_model_defaults = false;
                    request.execution.requested_output_tokens = row ? 87 : 63;
                    request.execution.sampling.temperature = 0.0F;
                    request.execution.sampling.presence_penalty = row ? 0.1F : 0.0F;
                    return engine.submit(engine.prepare_tokens(std::move(prompt)), request);
                };
                auto first = submit(0);
                auto second = submit(1);
                std::array replies{first.wait(), second.wait()};
                for (std::size_t i = 0; i < replies.size(); ++i) {
                    auto& reply = replies[i];
                    check(reply.speculative.accepted_tokens > 0, "pair never accepted a draft");
                    if (graphs) { check(reply.generated_token_ids == pair_replies[i], "two-lane MTP history"); }
                    else { pair_replies[i] = std::move(reply.generated_token_ids); }
                }
            }
        }
    }
}

// Rows of one round with different depths, grammar rows that draft, and
// copies from the history. Every reply is the plain route's.
void draft_rows(const char* path) {
    EngineOptions options;
    options.artifact_path = path;
    options.max_context = 512;
    options.max_concurrency = 2;
    options.expert_state_off = true;
    options.kv_cache = KvCacheStorage::Int8Group64;
    options.kv_capacity = KvCapacityPolicy::automatic();
    options.context_cache.enabled = false;
    options.fast_paths = false;
    RequestOptions raw;
    raw.output.raw = true;
    raw.stop.include_model_defaults = false;
    raw.execution.requested_output_tokens = 48;
    raw.execution.sampling.temperature = 0.0F;
    const auto question = [] {
        PromptInput input;
        input.messages.push_back({.role = ChatRole::User, .parts = {{.text =
            "Give the capitals of France, Italy and Spain as JSON with the keys france, italy and spain."}}});
        input.options.reasoning_effort = ReasoningEffort::Low;
        return input;
    };
    RequestOptions json;
    json.execution.requested_output_tokens = 64;
    json.execution.thinking.budget = 4;
    json.execution.sampling.temperature = 0.0F;
    json.constraint = OutputConstraint::json_schema(
        R"({"type":"object","properties":{"france":{"type":"string"},"italy":{"type":"string"},"spain":{"type":"string"}},)"
        R"("required":["france","italy","spain"],"additionalProperties":false})");
    auto drawn = json; // the same grammar filters a full-vocabulary draw
    drawn.execution.sampling.temperature = 0.9F;
    drawn.execution.sampling.top_k = 0;
    drawn.execution.sampling.seed = 77;

    std::vector<Trial> texts;
    std::array<std::vector<TokenId>, 2> replies;
    {
        Engine plain = infernix::test::start_engine(options);
        const auto words = plain.tokenize_text("def area(width, height):\n    return width * height\n\n");
        const auto lines = plain.tokenize_text("def area(width, height):\n    return width * height\n\n"
                                               "def rim(width, height):\n    return 2 * (width + height)\n\n");
        for (int i = 0; i < 5; ++i) {
            Trial t;
            const auto& phrase = i == 2 || i == 4 ? lines : words; // a copy ends where its source does
            for (int j = 0; j < 150; ++j) { t.input.push_back(phrase[j % phrase.size()]); }
            t.request = raw;
            if (i == 1) { t.request.execution.sampling.frequency_penalty = 0.5F; }
            if (i == 2 || i == 4) { // the whole vocabulary: by a floor alone, and by a nucleus with counts
                t.request.execution.sampling.temperature = 0.7F;
                t.request.execution.sampling.top_k = 0;
                t.request.execution.sampling.top_p = i == 2 ? 1.0F : 0.9F;
                t.request.execution.sampling.frequency_penalty = i == 2 ? 0.0F : 0.02F;
                t.request.execution.sampling.seed = 3 + i;
            }
            if (i == 3) { t.request.execution.requested_output_tokens = 3; }
            auto result = plain.generate(plain.prepare_tokens(t.input), t.request);
            t.plain = std::move(result.generated_token_ids);
            t.reason = result.finish_reason;
            texts.push_back(std::move(t));
        }
        replies[0] = plain.generate(plain.prepare(question()), json).generated_token_ids;
        replies[1] = plain.generate(plain.prepare(question()), drawn).generated_token_ids;
        check(replies[0].size() > 10 && replies[1].size() > 10, "grammar controls");
    }
    const auto equals = [](const Trial& t, const GenerationResult& r) {
        return r.generated_token_ids == t.plain && r.finish_reason == t.reason;
    };
    options.speculative.ngram_draft_tokens = 7;
    options.speculative.ngram_min_match = 8;
    for (const bool mtp : {true, false}) {
        if (mtp) {
            options.speculative.backend = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = 3;
        } else {
            options.speculative.backend = SpeculativeBackend::None;
            options.speculative.draft_tokens = 0;
            options.max_concurrency = 1;
        }
        options.use_cuda_graph = mtp;
        Engine engine = infernix::test::start_engine(options);
        std::uint64_t copied = 0, accepted = 0;
        for (const auto& t : texts) {
            const auto got = engine.generate(engine.prepare_tokens(t.input), t.request);
            check(equals(t, got), "a copied reply differs from plain decoding");
            copied += got.speculative.ngram_drafted_tokens;
            accepted += got.speculative.ngram_accepted_tokens;
        }
        std::printf("copies, MTP=%d: accepted %llu of %llu\n", mtp, static_cast<unsigned long long>(accepted),
                    static_cast<unsigned long long>(copied));
        check(copied && accepted, "repeated text was never copied");
        for (int i = 0; i < 2; ++i) {
            const auto got = engine.generate(engine.prepare(question()), i ? drawn : json);
            check(got.generated_token_ids == replies[i], "a drafted grammar reply differs from plain decoding");
            check(!mtp || got.speculative.rounds, "a grammar row did not draft");
        }
        if (!mtp) { continue; }
        // The three-token row ends first. The grammar row keeps drafting
        // beside a free one.
        auto a = engine.submit(engine.prepare_tokens(texts[0].input), texts[0].request);
        auto b = engine.submit(engine.prepare_tokens(texts[3].input), texts[3].request);
        check(equals(texts[0], a.wait()) && equals(texts[3], b.wait()), "rows of different depth");
        auto c = engine.submit(engine.prepare(question()), drawn);
        auto d = engine.submit(engine.prepare_tokens(texts[2].input), texts[2].request);
        const auto grammar = c.wait();
        const auto free_row = d.wait();
        check(grammar.generated_token_ids == replies[1] && equals(texts[2], free_row), "a grammar row beside a free one");
        check(grammar.speculative.rounds && free_row.speculative.rounds, "the grammar row stopped its batch drafting");
        check(!engine.runtime_stats().device_main_kv_occupied_pages, "drafted rows leaked pages");
    }
    // Copies of up to fifteen tokens. A request that draws from the whole vocabulary filters up to sixteen columns then.
    options.speculative.ngram_draft_tokens = 15;
    options.use_cuda_graph = true;
    models::mistral5::testing::set_long_copies(true);
    {
        Engine engine = infernix::test::start_engine(options);
        for (std::size_t i = 0; i < texts.size(); ++i) {
            const auto got = engine.generate(engine.prepare_tokens(texts[i].input), texts[i].request);
            check(equals(texts[i], got), "a long copy's reply differs from plain decoding");
            const auto& kept = got.speculative.accepted_per_position;
            const auto whole = kept.size() > 14 ? kept[14] : 0;
            std::printf("copies of 15, reply %zu: accepted %llu of %llu, whole %llu\n", i,
                        static_cast<unsigned long long>(got.speculative.ngram_accepted_tokens),
                        static_cast<unsigned long long>(got.speculative.ngram_drafted_tokens), static_cast<unsigned long long>(whole));
            check(whole || (i != 2 && i != 4), "no copy of fifteen tokens was kept");
        }
    }
    // Two requests in one round: both copy, or one beside a row of its own kind, each to its own depth.
    options.max_concurrency = 2;
    {
        Engine engine = infernix::test::start_engine(options);
        std::uint64_t copied = 0;
        for (std::size_t i = 0; i < texts.size(); ++i) {
            const std::size_t j = (i + 2) % texts.size();
            auto a = engine.submit(engine.prepare_tokens(texts[i].input), texts[i].request);
            auto b = engine.submit(engine.prepare_tokens(texts[j].input), texts[j].request);
            const auto first = a.wait(), second = b.wait();
            check(equals(texts[i], first) && equals(texts[j], second), "a reply copied beside another request differs from plain decoding");
            std::printf("copies of two requests, replies %zu and %zu: %llu and %llu drafts\n", i, j,
                        static_cast<unsigned long long>(first.speculative.ngram_drafted_tokens),
                        static_cast<unsigned long long>(second.speculative.ngram_drafted_tokens));
            copied += std::min(first.speculative.ngram_drafted_tokens, second.speculative.ngram_drafted_tokens);
        }
        check(copied != 0, "no two requests copied beside each other");
        check(!engine.runtime_stats().device_main_kv_occupied_pages, "copies of two requests leaked pages");
    }
    options.max_concurrency = 1;
    models::mistral5::testing::set_long_copies(false);
    options.speculative.ngram_draft_tokens = 7;
    std::puts("PASS row depths, drafted grammar rows and history copies");

    // Trees, every one offered. The text has two versions of each line,
    // so a copy has sources that continue differently.
    options.speculative.ngram_draft_tokens = 7;
    options.speculative.ngram_tree_nodes = 16;
    models::mistral5::testing::set_always_trees(true);
    // K4V2, NVFP4 and K8V4 have an exact window, whose rows each path keeps to itself until one is accepted.
    constexpr std::array<std::pair<KvCacheStorage, int>, 6> kTrees{{{KvCacheStorage::Int8Group64, 1},
                                                                    {KvCacheStorage::Int8Group64, 2},
                                                                    {KvCacheStorage::Q4KeyVq2Value, 2},
                                                                    {KvCacheStorage::Nvfp4Group16, 1},
                                                                    {KvCacheStorage::Nvfp4Group16, 2},
                                                                    {KvCacheStorage::Fp8KeyNvfp4Value, 2}}};
    const auto n = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::array<std::vector<Trial>, kTrees.size()> plain_replies;
    // First every start without a drafter, then every one with it: each pass loads the weights once.
    for (std::size_t c = 0; c < kTrees.size(); ++c) {
        const auto [kv, lanes] = kTrees[c];
        options.kv_cache = kv;
        options.max_concurrency = lanes;
        options.use_cuda_graph = lanes == 1;
        options.speculative = {};
        options.speculative.backend = SpeculativeBackend::None;
        std::vector<Trial>& forks = plain_replies[c];
        {
            Engine plain = infernix::test::start_engine(options);
            const auto first = plain.tokenize_text("total = price * count + shipping\nprint(total)\n");
            const auto second = plain.tokenize_text("total = price * count - discount\nprint(total)\n");
            for (int i = 0; i < 3; ++i) {
                Trial t;
                for (int j = 0; j < 8; ++j) {
                    const auto& line = (0x6996 >> (j + i)) & 1 ? first : second; // no period to copy
                    t.input.insert(t.input.end(), line.begin(), line.end());
                }
                t.request = raw;
                t.request.execution.requested_output_tokens = 100;
                if (i == 1) { t.request.execution.sampling.presence_penalty = 0.2F; }
                if (i == 2) {
                    t.request.execution.sampling.temperature = 0.8F;
                    t.request.execution.sampling.seed = 11;
                }
                auto result = plain.generate(plain.prepare_tokens(t.input), t.request);
                t.plain = std::move(result.generated_token_ids);
                t.reason = result.finish_reason;
                forks.push_back(std::move(t));
            }
        }
        if (kv != KvCacheStorage::Int8Group64) { continue; }
        // The same copies without MTP, whose options kept neither the tree's size nor its paths (RX-1450). The Engine above is gone
        // first: a stopped one still holds the experts.
        options.speculative = {};
        options.speculative.backend = SpeculativeBackend::None;
        options.speculative.ngram_draft_tokens = 7;
        options.speculative.ngram_tree_nodes = 16;
        options.speculative.ngram_min_match = 4;
        Engine undrafted = infernix::test::start_engine(options);
        std::uint64_t rounds = 0, won = 0;
        for (const auto& t : forks) {
            const auto got = undrafted.generate(undrafted.prepare_tokens(t.input), t.request);
            check(equals(t, got), "a copy tree's reply without MTP differs from plain decoding");
            rounds += got.speculative.ngram_tree_rounds;
            won += got.speculative.ngram_tree_side_rounds;
        }
        std::printf("trees without MTP, %d lanes: %llu rounds, %llu won by a side path\n", lanes, n(rounds), n(won));
        check(rounds, "no copy tree was verified without MTP");
    }
    for (std::size_t c = 0; c < kTrees.size(); ++c) {
        const auto [kv, lanes] = kTrees[c];
        const std::vector<Trial>& forks = plain_replies[c];
        options.kv_cache = kv;
        options.max_concurrency = lanes;
        options.use_cuda_graph = lanes == 1;
        options.speculative = {};
        options.speculative.ngram_draft_tokens = 7;
        options.speculative.ngram_tree_nodes = 16;
        options.speculative.ngram_min_match = 4;
        options.speculative.backend = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_tree_nodes.fill(8);
        {
            Engine engine = infernix::test::start_engine(options);
            SpeculativeStats sum;
            for (const auto& t : forks) {
                const auto got = engine.generate(engine.prepare_tokens(t.input), t.request);
                check(equals(t, got), "a tree's reply differs from plain decoding");
                const auto& s = got.speculative;
                sum.tree_rounds += s.tree_rounds;
                sum.tree_side_rounds += s.tree_side_rounds;
                sum.tree_side_accepted_tokens += s.tree_side_accepted_tokens;
                sum.ngram_tree_rounds += s.ngram_tree_rounds;
                sum.ngram_tree_side_rounds += s.ngram_tree_side_rounds;
                sum.ngram_tree_side_accepted_tokens += s.ngram_tree_side_accepted_tokens;
            }
            std::printf("trees, KV %d, %d lanes: MTP %llu rounds, %llu won by a side path (%llu tokens), copies %llu, %llu (%llu)\n", static_cast<int>(kv), lanes,
                        n(sum.tree_rounds), n(sum.tree_side_rounds), n(sum.tree_side_accepted_tokens), n(sum.ngram_tree_rounds),
                        n(sum.ngram_tree_side_rounds), n(sum.ngram_tree_side_accepted_tokens));
            check(sum.tree_rounds && sum.ngram_tree_rounds, "no tree was verified");
            check(sum.tree_side_rounds + sum.ngram_tree_side_rounds, "no side path ever won");
            check(!engine.runtime_stats().device_main_kv_occupied_pages, "tree rounds leaked pages");
        }
    }
    models::mistral5::testing::set_always_trees(false);
    std::puts("PASS trees of copies and MTP drafts");
}

// One cold chat, then branches after the system prompt and after the tools.
// The first branch reads the idle slot's image, the second the original lane's.
void grouped_boundaries(const char* path, bool mtp) {
    EngineOptions o;
    o.artifact_path = path;
    o.max_context = o.prefill_chunk = 8192;
    o.max_concurrency = 2;
    o.expert_state_off = true;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1024ULL << 20;
    if (mtp) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    std::string system, description;
    for (int i = 0; i < 320; ++i) {
        system += " Read each file before making changes.";
        description += " Return the contents of a file.";
    }
    const auto replay = [&](bool group) {
        o.prefill_groups = group;
        auto engine = infernix::test::start_engine(o);
        const auto words = engine.tokenize_text("Paris is the capital of France.");
        RequestOptions forced;
        forced.tool_choice.constraints = ToolConstraintMode::Automatic; // non-strict schema, raw teacher-forced draws
        forced.output.raw = true;
        forced.stop.include_model_defaults = false;
        forced.execution.requested_output_tokens = 3;
        forced.execution.sampling.temperature = 0.0F;
        forced.execution.constraint.steps = {{words[1]}, {words[2]}, {words[3]}};
        forced.execution.constraint.capture_logits = true;
        std::array<GenerationResult, 3> results;
        for (int i = 0; i < 3; ++i) {
            const std::string name = i == 1 ? "inspect" : "read";
            const auto tool = R"({"type":"function","function":{"name":")" + name +
                              R"(","description":")" + description + R"(","parameters":{"type":"object"}}})";
            PromptInput chat;
            chat.messages.push_back({.role = ChatRole::System, .parts = {{.text = system}}});
            chat.messages.push_back({.role = ChatRole::User, .parts = {{.text = i == 2 ? "Explain this." : "Read this."}}});
            chat.options.tool_jsons = {tool};
            results[i] = engine.generate(engine.prepare(std::move(chat)), forced);
            check(results[i].constrained_draws.size() == 3, "boundary draws");
        }
        check(!results[0].reused_prompt_tokens && results[1].reused_prompt_tokens >= 1536 &&
              results[2].reused_prompt_tokens >= results[1].reused_prompt_tokens + 1536, "missing chat boundary");
        return results;
    };
    const auto serial = replay(false);
    const auto shared = replay(true);
    check(serial[0].engine_timing.prefill_units == shared[0].engine_timing.prefill_units + 1,
          "the two chat boundaries did not share one call");
    for (int i = 0; i < 3; ++i) {
        check(shared[i].reused_prompt_tokens == serial[i].reused_prompt_tokens, "chat boundary moved");
        for (int j = 0; j < 3; ++j) {
            const auto& a = serial[i].constrained_draws[j].logits;
            const auto& b = shared[i].constrained_draws[j].logits;
            check(a.size() == 262144 && b.size() == a.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)),
                  "chat boundary changed logits");
        }
    }
    std::printf("PASS shared chat boundaries (MTP %d): %u and %u tokens reused\n", mtp,
                shared[1].reused_prompt_tokens, shared[2].reused_prompt_tokens);
}

// Compare every logit across the staged prompt boundary, with and without a draft history.
// An active CPU team shares the shorter prompts. Crossing into BF16 would change those logits.
void grouped_prompts(const char* path, bool mtp) {
    EngineOptions o;
    o.artifact_path = path;
    o.max_context = o.prefill_chunk = 8192;
    o.max_concurrency = mtp ? 4 : 8;
    o.expert_state_off = true;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1024ULL << 20;
    if (mtp) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    std::optional<Engine> engine(infernix::test::start_engine(o));
    const auto words = engine->tokenize_text("Paris is the capital of France. The capital of Italy is Rome. ");
    RequestOptions forced;
    forced.output.raw = true;
    forced.stop.include_model_defaults = false;
    forced.execution.requested_output_tokens = 3;
    forced.execution.sampling.temperature = 0.0F;
    forced.execution.constraint.steps = {{words[1]}, {words[2]}, {words[3]}};
    forced.execution.constraint.capture_logits = true;
    const auto exercise = [&](std::vector<int> lengths, bool reuse = false) {
        std::vector<std::vector<TokenId>> prompts;
        std::vector<GenerationResult> alone;
        forced.execution.allow_prefix_reuse = reuse;
        for (const int n : lengths) {
            std::vector<TokenId> ids;
            for (int j = 0; j < n; ++j) { ids.push_back(words[(j + prompts.size()) % words.size()]); }
            prompts.push_back(std::move(ids));
            alone.push_back(engine->generate(engine->prepare_tokens(prompts.back()), forced));
            check(alone.back().constrained_draws.size() == 3, "solo draws");
        }
        if (reuse) {
            // The solo prompt must stop at the same taps. Start cold again so the group creates its own snapshots.
            engine.reset();
            engine.emplace(infernix::test::start_engine(o));
        }
        const auto before = engine->runtime_stats().host_work.prefill_shared_units;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<PreparedPrompt> inputs;
            for (const auto& ids : prompts) { inputs.push_back(engine->prepare_tokens(ids)); }
            std::vector<GenerationHandle> handles;
            for (auto& input : inputs) { handles.push_back(engine->submit(std::move(input), forced)); }
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto got = handles[i].wait();
                check(got.constrained_draws.size() == 3, "grouped draws");
                if (reuse && pass) { check(got.reused_prompt_tokens > 0, "a grouped prompt lost its snapshot"); }
                for (int j = 0; j < 3; ++j) {
                    const auto& logits = got.constrained_draws[j].logits;
                    check(logits.size() == 262144 && alone[i].constrained_draws[j].logits.size() == logits.size() &&
                          !std::memcmp(logits.data(), alone[i].constrained_draws[j].logits.data(), logits.size() * sizeof(float)),
                          "a grouped prompt's logits differ from its own");
                }
            }
        }
        const auto shared = engine->runtime_stats().host_work.prefill_shared_units - before;
        std::printf("prompt groups: first width %d, %llu shared units\n", lengths.front(), static_cast<unsigned long long>(shared));
        return shared;
    };
    if (mtp) {
        check(!exercise({9, 1, 40, 23}), "short requests waited for a group");
        check(exercise({323, 390, 511, 280}), "no staged prompts grouped");
        check(exercise({800, 802, 817, 853}), "no prompts grouped across the expert threshold");
        // Up to four lanes such calls count how many of their tokens an expert takes, and hold one request's.
        check(!exercise({1601, 1640, 1900, 2112}), "wide prompts shared a call whose sums depend on its tokens");
        exercise({360, 1630}); // the individual calls can require different expert arithmetic
        {
            struct RestoreLoans {
                ~RestoreLoans() { models::mistral5::testing::set_prompt_loans(true); }
            } restore;
            models::mistral5::testing::set_prompt_loans(false);
            exercise({256, 267, 281, 288}); // resident chunks, then shorter tails that can share scratch
        }
        check(exercise({260, 275, 287, 298}, true), "no cached prompts grouped");
    } else {
        check(exercise({129, 136, 153, 167, 184, 192, 213, 219}), "no eight-lane prompts grouped");
        check(exercise({1601, 1640, 1900, 2112}), "no wide prompts grouped");
    }
    std::puts("PASS grouped prompts");
}

// The paths the default route selects beside a trial's candidate.
std::vector<std::string> with_prompt_paths(DenseWeights weights, std::vector<std::string> candidates = {}) {
    if (weights != DenseWeights::Exact) { candidates.insert(candidates.begin(), "q8-dual-int8"); }
    candidates.insert(candidates.begin(), {"mxfp4-bf16-prompt", "bf16-prompt-mma"});
    return candidates;
}

// Rejection sampling changes seeded text. Check each draw against
// the full target on the actual published history, including after
// another lane shortens a round or leaves the compact batch.
void sampled_trial(const char* path) {
    EngineOptions o;
    o.artifact_path = path;
    o.dense_weights = DenseWeights::Mixed8;
    o.max_context = 192;
    o.prefill_chunk = 128;
    o.expert_state_off = true;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.context_cache.enabled = false;
    o.fast_paths = true;
    std::vector<Trial> trials;
    {
        Engine plain(o);
        const auto prompt = plain.tokenize_text("There are six ships in the harbor, and each has a flag. ");
        for (int i = 0; i < 8; ++i) {
            Trial t;
            for (int j = 0; j < (i ? 12 + i : 62); ++j) { t.input.push_back(prompt[j % prompt.size()]); }
            t.request.output.raw = true;
            t.request.stop.include_model_defaults = false;
            auto& e = t.request.execution;
            e.requested_output_tokens = 17 + i;
            e.sampling.temperature = i == 1 ? 0.0F : 0.9F;
            e.sampling.seed = 131 + i;
            e.sampling.top_k = i == 2 || i == 5 || i == 6 ? 0 : 9;
            e.sampling.top_p = i == 5 ? .84F : 1.0F;
            e.sampling.min_p = i == 2 ? .005F : 0.0F;
            if (i % 2) {
                e.sampling.frequency_penalty = .25F;
                e.sampling.presence_penalty = .625F;
            }
            t.plain = plain.generate(plain.prepare_tokens(t.input), t.request).generated_token_ids;
            check(t.plain.size() == e.requested_output_tokens, "sampled control length");
            trials.push_back(std::move(t));
        }
    }
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 2;
    o.fast_path_candidates = {FastPath::SampledMtpDrafts};
    for (int i = 0; i < 4; ++i) {
        auto bad = o;
        if (i == 0) { bad.speculative = {}; }
        if (i == 1) { bad.speculative.draft_min_p = .65F; }
        if (i == 2) { bad.fast_paths = false; }
        if (i == 3) { bad.fast_path_candidates.push_back(FastPath::SampledMtpDrafts); }
        try { (void)Engine::plan(bad); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("incompatible sampled route accepted");
    }

    for (int mode = 0; mode < 3; ++mode) {
        o.speculative.proposal_head = mode == 0 ? ProposalHead::Full : ProposalHead::Optimized;
        o.head_screens = mode == 2;
        o.use_cuda_graph = mode != 1;
        o.max_concurrency = mode == 2 ? 8 : 1;
        Engine engine(o);
        const auto& report = engine.load_summary();
        check(report.fast_paths == with_prompt_paths(o.dense_weights, {"sampled-mtp-drafts"}) &&
              report.draft_head_screen == o.head_screens && !report.request_invariant, "sampled path selection");
        std::vector<GenerationHandle> handles;
        for (const auto& t : trials) { handles.push_back(engine.submit(engine.prepare_tokens(t.input), t.request)); }
        unsigned long long accepted = 0, drafted = 0;
        int changed = 0, unlimited_changed = 0;
        unsigned long long unlimited_accepted = 0, unlimited_drafted = 0;
        for (int i = 0; i < 8; ++i) {
            const auto result = handles[i].wait();
            const auto& t = trials[i];
            const auto& ids = result.generated_token_ids;
            check(ids.size() == t.plain.size() && ids.front() == t.plain.front(), "sampled prefill or length");
            if (i == 1) {
                check(ids == t.plain, "greedy changed");
                continue;
            }
            const bool unlimited = t.request.execution.sampling.top_k == 0;
            if (unlimited) {
                unlimited_accepted += result.speculative.accepted_tokens;
                unlimited_drafted += result.speculative.drafted_tokens;
                unlimited_changed += ids != t.plain;
            } else {
                accepted += result.speculative.accepted_tokens;
                drafted += result.speculative.drafted_tokens;
                changed += ids != t.plain;
            }
            auto forced = t.request;
            forced.execution.sampling.temperature = 0.0F;
            forced.execution.constraint.capture_logits = true;
            for (auto id : ids) { forced.execution.constraint.steps.push_back({id}); }
            const auto replay = engine.generate(engine.prepare_tokens(t.input), forced);
            check(replay.generated_token_ids == ids && replay.constrained_draws.size() == ids.size(), "sampled replay");
            std::vector<int> counts(262144);
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const auto& logits = replay.constrained_draws[j].logits;
                check(logits.size() == counts.size(), "sampled target vocabulary");
                const auto score = [&](int id) {
                    const int n = counts[id];
                    return double(logits[id]) - ((i % 2 && n) ? .625 + .25 * n : 0.0);
                };
                const double chosen = score(ids[j]);
                int better = 0;
                double peak = chosen;
                for (int id = 0; id < 262144; ++id) {
                    const double value = score(id);
                    peak = std::max(peak, value);
                    better += value > chosen || (value == chosen && id < ids[j]);
                }
                check(std::isfinite(chosen) && (unlimited || better < 9), "sampled outside target support");
                if (i == 2) {
                    check(std::exp((chosen - peak) / .9F) >= .005F, "sampled below target min-p");
                } else if (i == 5) {
                    double before = 0, total = 0;
                    for (int id = 0; id < 262144; ++id) {
                        const double value = score(id);
                        const double mass = std::exp((value - peak) / .9F);
                        total += mass;
                        if (value > chosen || (value == chosen && id < ids[j])) { before += mass; }
                    }
                    check(before < .84F * total, "sampled outside target nucleus");
                }
                ++counts[ids[j]];
            }
        }
        std::printf("sampled MTP head %d bounded %llu/%llu changed %d/4, unlimited %llu/%llu changed %d/3\n",
                    mode, accepted, drafted, changed, unlimited_accepted, unlimited_drafted, unlimited_changed);
        check(unlimited_accepted && unlimited_accepted < unlimited_drafted && unlimited_changed,
              "unlimited branch coverage");
        check(accepted && accepted < drafted && changed, "sampled branch coverage");
        if (mode == 2) { check(engine.runtime_stats().execution.decode_by_batch[7].count, "missing compact C8"); }
    }
}

void chains(const char* path, bool indexed_test) {
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 128;
    opts.prefill_chunk = 13;
    opts.expert_state_off = true; // exercise cold landings explicitly
    if (std::getenv("INFERNIX_TEST_MISTRAL5_BF16")) { opts.logits_dtype = LogitsDtype::BF16; }
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    if (std::getenv("INFERNIX_TEST_MISTRAL5_BLOCKED")) {
        concurrent_chain(opts, KvCacheStorage::Fp8Blocked, 2);
        std::puts("PASS blocked FP8, eight-lane graphed MTP vs plain");
        return;
    }
    std::vector<Trial> cases;
    const auto plain_plan = Engine::plan(opts);
    const bool gate = !indexed_test && std::getenv("INFERNIX_TEST_MISTRAL5_GATE");
    auto mtp = opts;
    mtp.speculative.backend = SpeculativeBackend::Mtp;
    mtp.max_concurrency = 1;
    constexpr std::array kDepths{1U, 3U, 7U};
    std::optional<AutomaticDepth> automatic_plan;
    std::vector<ConcurrentChain> lanes;
    if (indexed_test) {
        mtp.speculative.draft_tokens = 3;
        mtp.speculative.proposal_head = ProposalHead::Full;
        const auto full = Engine::plan(mtp);
        mtp.speculative.proposal_head = ProposalHead::Optimized;
        const auto indexed = Engine::plan(mtp);
        auto unscreened = mtp;
        unscreened.head_screens = false;
        const auto direct = Engine::plan(unscreened);
        const bool screened = std::getenv("INFERNIX_TEST_MISTRAL5_SCREENED") != nullptr;
        const auto plane = 131072ULL * (3072 / 4 + 3072 / 64 * 2);
        check(direct.fits && indexed.vram.weights_bytes == direct.vram.weights_bytes + kHeadByBits + (screened ? plane : 0),
              "proposal screen plan");
        if (screened) {
            auto cut = mtp;
            cut.speculative.draft_min_p = 0.5F;
            check(Engine::plan(cut).vram.weights_bytes == direct.vram.weights_bytes + kHeadByBits,
                  "cut must use the complete indexed head");
        }
        check(full.fits && indexed.fits && indexed.vram.weights_bytes >=
              full.vram.weights_bytes + 131072ULL * (3072 / 2 + 3072 / 64 * 2 + 4), "missing indexed weight cost");
        auto automatic = mtp;
        automatic.kv_cache = KvCacheStorage::Int8Group64;
        automatic.speculative = {};
        automatic.speculative.backend_auto = automatic.speculative.draft_tokens_auto = true;
        const auto selected = Engine::plan(automatic);
        check(selected.fits && selected.vram.weights_bytes ==
              (mtp.logits_dtype == LogitsDtype::FP32 ? indexed : full).vram.weights_bytes, "auto Q4 plan");
        automatic.speculative.backend_auto = automatic.speculative.draft_tokens_auto = false;
        automatic.speculative.backend = SpeculativeBackend::Mtp;
        automatic.speculative.draft_tokens = 1;
        automatic.speculative.draft_min_p = 0.5F;
        check(Engine::plan(automatic).vram.weights_bytes == full.vram.weights_bytes, "implicit changed denominator");
        automatic.speculative.draft_min_p.reset();
        automatic.speculative.proposal_head = ProposalHead::Full;
        check(Engine::plan(automatic).vram.weights_bytes == full.vram.weights_bytes, "full head override");
        lanes.push_back(plan_concurrent_chain(mtp, KvCacheStorage::Int8Group64, 2));
    } else if (!gate) {
        for (const auto depth : kDepths) {
            mtp.speculative.draft_tokens = depth;
            const auto plan = Engine::plan(mtp);
            check(plan.fits && plan.vram.weights_bytes > plain_plan.vram.weights_bytes &&
                  plan.vram.minimum_reservation_bytes > plain_plan.vram.minimum_reservation_bytes, "missing draft cost");
        }
        lanes.push_back(plan_concurrent_chain(mtp, KvCacheStorage::BFloat16, 1));
        lanes.push_back(plan_concurrent_chain(mtp, KvCacheStorage::Int8Group64, 3));
        lanes.push_back(plan_concurrent_chain(mtp, KvCacheStorage::Fp8E4M3Row256, 7));
    }
    if (!gate) { automatic_plan = plan_automatic_depth(mtp); }
    {
        Engine plain = infernix::test::start_engine(opts);
        const auto text = plain.tokenize_text("The capital of France is Paris. The capital of Italy is Rome. ");
        RequestOptions greedy;
        greedy.output.raw = true;
        greedy.stop.include_model_defaults = false;
        greedy.execution.requested_output_tokens = 22;
        greedy.execution.sampling.temperature = 0.0F;
        greedy.execution.sampling.seed = 17;
        for (int n : {1, 61, 125}) {
            Trial trial;
            for (int i = 0; i < n; ++i) { trial.input.push_back(text[i % text.size()]); }
            trial.request = greedy;
            cases.push_back(trial);
        }
        auto sampled = greedy;
        sampled.execution.sampling.temperature = 0.8F;
        sampled.execution.sampling.top_k = 10;
        sampled.execution.sampling.presence_penalty = 0.625F;
        sampled.execution.sampling.frequency_penalty = 0.25F;
        cases.push_back({text, sampled});
        auto penalized = greedy;
        penalized.execution.sampling.frequency_penalty = 2.0F;
        cases.push_back({text, penalized});
        auto forced = greedy;
        forced.execution.requested_output_tokens = 2;
        forced.execution.constraint.steps = {{text.front()}, {text.back()}};
        cases.push_back({text, forced});
        // The Nano preset has no rank cap. All three force a
        // positive-temperature target draw over the full vocabulary.
        auto card = greedy;
        card.execution.sampling = {};
        card.execution.sampling.seed = 401;
        const auto preset = cases.size();
        cases.push_back({text, card});
        auto full = sampled;
        full.execution.sampling.top_k = 0;
        full.execution.sampling.top_p = 0.89F;
        full.execution.sampling.min_p = 0.003F;
        cases.push_back({text, full});
        full.execution.sampling.top_p = 1.0F;
        full.execution.sampling.min_p = 0.0F;
        cases.push_back({text, full});
        for (auto& t : cases) {
            auto result = plain.generate(plain.prepare_tokens(t.input), t.request);
            t.plain = std::move(result.generated_token_ids);
            t.reason = result.finish_reason;
        }
        auto capped = card;
        capped.execution.sampling.top_k = 20;
        const auto limited = plain.generate(plain.prepare_tokens(text), capped);
        check(cases[preset].plain != limited.generated_token_ids, "Nano preset collapsed to top-20");
        verify_penalties(plain, cases[4]);
        auto stop = greedy;
        stop.stop.token_ids = {cases[1].plain.at(4)};
        auto result = plain.generate(plain.prepare_tokens(cases[1].input), stop);
        check(result.finish_reason == FinishReason::StopToken, "plain stop");
        cases.push_back({cases[1].input, stop, std::move(result.generated_token_ids), result.finish_reason});
    }
    if (automatic_plan) { plain_replies(*automatic_plan, cases); }
    for (auto& chain : lanes) { plain_replies(chain); }
    if (indexed_test) {
        confidence_cut(mtp, cases); // on the complete indexed head, the two after it on its screen too
        automatic_depth(*automatic_plan, cases, true);
        concurrent_chain(lanes.front());
        std::puts("PASS Q4 indexed MTP, single and concurrent draft IDs");
        return;
    }
    if (gate) {
        confidence_cut(mtp, cases);
        return;
    }
    for (const auto depth : kDepths) {
        mtp.speculative.draft_tokens = depth;
        Engine engine = infernix::test::start_engine(mtp);
        check(engine.options().speculative.backend == SpeculativeBackend::Mtp &&
              engine.options().speculative.draft_tokens == depth, "MTP not resolved");
        std::size_t accepted = 0, drafted = 0;
        for (const auto& t : cases) {
            const auto result = engine.generate(engine.prepare_tokens(t.input), t.request);
            const auto& stats = result.speculative;
            std::printf("depth %u prompt %zu emitted %zu rounds %llu accepted %llu/%llu fallback %llu\n",
                        depth, t.input.size(), result.generated_token_ids.size(),
                        static_cast<unsigned long long>(stats.rounds), static_cast<unsigned long long>(stats.accepted_tokens),
                        static_cast<unsigned long long>(stats.drafted_tokens), static_cast<unsigned long long>(stats.fallback_steps));
            if (result.generated_token_ids != t.plain) {
                for (std::size_t i = 0; i < t.plain.size() && i < result.generated_token_ids.size(); ++i) {
                    if (t.plain[i] != result.generated_token_ids[i]) {
                        std::printf("first mismatch at %zu: plain %d, chain %d\n", i, t.plain[i], result.generated_token_ids[i]);
                        break;
                    }
                }
                throw std::runtime_error("MTP vs plain");
            }
            check(result.finish_reason == t.reason, "MTP finish reason");
            check(stats.enabled && stats.backend == SpeculativeBackend::Mtp && stats.draft_window == depth, "stats");
            if (!t.request.execution.constraint.empty()) {
                check(!stats.rounds && stats.fallback_steps, "constrained step should use plain sampler");
            } else if (t.plain.size() > 2) {
                check(stats.rounds && stats.drafted_tokens <= stats.rounds * depth, "missing verification");
                check(result.expert_cache && result.expert_cache->decode_routed > 0 &&
                      result.expert_cache->decode_hits <= result.expert_cache->decode_routed, "cache interval");
                if (depth == 1 && &t == &cases.front()) {
                    // The first prompt can land every prefill miss.
                    // Require additional landings during verification.
                    const auto cache = engine.runtime_stats().expert_cache;
                    const auto& uses = *result.expert_cache;
                    check(cache && cache->landed > uses.routed - uses.decode_routed,
                          "no verification records landed");
                }
            }
            accepted += stats.accepted_tokens;
            drafted += stats.drafted_tokens;
        }
        check(accepted && accepted < drafted, "need both matched and rejected proposals");
        const auto& t = cases[1];
        runtime::testing::set_nonfinite_fault(2);
        bool failed = false;
        try { (void)engine.generate(engine.prepare_tokens(t.input), t.request); }
        catch (const std::exception& e) { failed = std::string_view(e.what()).find("non-finite") != std::string_view::npos; }
        runtime::testing::set_nonfinite_fault(0);
        check(failed, "verification fault not propagated");
        const auto retry = engine.generate(engine.prepare_tokens(t.input), t.request);
        check(retry.generated_token_ids == t.plain, "stale provisional state on reuse");
        const auto stats = engine.runtime_stats();
        check(stats.memory.device.mtp_kv && !stats.device_main_kv_occupied_pages &&
              stats.speculative_accepted_tokens >= accepted, "chain resource and acceptance counters");
    }
    for (const auto& chain : lanes) { concurrent_chain(chain); }
    automatic_depth(*automatic_plan, cases);
    std::puts("PASS greedy and sampled MTP, termination, frontier, fault recovery and automatic INT8 depth");
}
} // namespace

int main(int argc, char** argv) {
    const bool sampled = argc == 2 && std::string_view(argv[1]) == "--sampled";
    const bool rows = argc == 2 && std::string_view(argv[1]) == "--rows";
    const bool indexed = sampled || (argc == 2 && std::string_view(argv[1]) == "--indexed");
    const auto* path = std::getenv(indexed ? "INFERNIX_TEST_MISTRAL5_INDEXED" : "INFERNIX_TEST_MISTRAL5_FULL");
    if (!path || !*path) { return 77; }
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--kv") {
            EngineOptions opts;
            opts.artifact_path = path;
            opts.max_context = 128;
            opts.expert_state_off = true;
            opts.kv_capacity = KvCapacityPolicy::automatic();
            opts.context_cache.enabled = false;
            opts.use_cuda_graph = false;
            opts.fast_paths = false;
            const std::string_view codec(argv[2]);
            using K = KvCacheStorage;
            if (codec == "bf16p") { check_packed_failures(); concurrent_chain(opts, K::Bf16Packed, 4); }
            else if (codec == "nvfp4") { concurrent_chain(opts, K::Nvfp4Group16, 2); }
            else if (codec == "k8v4") { concurrent_chain(opts, K::Fp8KeyNvfp4Value, 3); }
            else if (codec == "k4v2") { concurrent_chain(opts, K::Q4KeyVq2Value, 3); }
            else { return 2; }
            std::printf("PASS chain vs plain %s\n", argv[2]);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--groups") {
            grouped_boundaries(path, true);
            grouped_boundaries(path, false);
            grouped_prompts(path, true);
            grouped_prompts(path, false);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--controls") {
            control_pairs(path);
            return 0;
        }
        if (rows) {
            draft_rows(path);
            return 0;
        }
        if (sampled) {
            sampled_trial(path);
            return 0;
        }
        chains(path, indexed);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
