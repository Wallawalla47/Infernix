// Whole vs split public execution on the same histories. Include the
// first sparse decision in decode and in prefill, and a full 4K call.
// Other checks by variable (tests/README.md): INFERNIX_TEST_MISTRAL5_FAST,
// _GRAPHS (with _K3, _BLOCKED, _A8 or _A4), _LENT and _WIDE.
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/mistral5/program/program.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <string>
#include <chrono>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace infernix;

std::vector<std::uint32_t> capture(Engine& engine, const std::vector<TokenId>& ids, int length, bool timed = false) {
    RequestOptions request;
    request.execution.requested_output_tokens = 3;
    request.execution.sampling.temperature = 0.0F;
    request.execution.constraint.capture_logits = true;
    request.stop.include_model_defaults = false;
    request.output.raw = true;
    for (int i = 0; i < 3; ++i) {
        request.execution.constraint.steps.push_back({ids[(length + i) % ids.size()]});
    }
    const std::vector<TokenId> prompt(ids.begin(), ids.begin() + length);
    const auto result = engine.generate(engine.prepare_tokens(prompt), request);
    if (timed) {
        if (!result.expert_cache) { throw std::runtime_error("missing wide request hit counters"); }
        const auto& cache = *result.expert_cache;
        std::printf("width %u prompt %d first %.5f s prefill %.2f tok/s hits %llu/%llu\n",
                    engine.options().prefill_chunk, length, result.timings.first_token_seconds,
                    length / result.timings.prefill_seconds,
                    static_cast<unsigned long long>(cache.hits - cache.decode_hits),
                    static_cast<unsigned long long>(cache.routed - cache.decode_routed));
    }
    if (result.constrained_draws.size() != 3) { throw std::runtime_error("incomplete draws"); }
    std::vector<std::uint32_t> words;
    for (const auto& draw : result.constrained_draws) {
        if (draw.logits.size() != 262144) { throw std::runtime_error("incomplete logits"); }
        for (float x : draw.logits) {
            if (!std::isfinite(x)) { throw std::runtime_error("nonfinite logit"); }
            words.push_back(std::bit_cast<std::uint32_t>(x));
        }
    }
    return words;
}

// INFERNIX_TEST_MISTRAL5_FAST runs the prompt fast paths. Their
// results depend on chunk boundaries only through the experts'
// arithmetic, which goes by the call's width (kWidestSharedCall).
void select_prompt_paths(EngineOptions& options) {
    if (!std::getenv("INFERNIX_TEST_MISTRAL5_FAST")) { return; }
    options.fast_paths = true;
    options.dense_weights = DenseWeights::Dense8;
    options.fast_path_candidates = {FastPath::Bf16PromptMma, FastPath::Mxfp4Bf16Prompt, FastPath::Q8DualInt8};
}

// The widest of the chunks below whose calls share their missing
// experts with the CPU team. Those compute experts exactly, wider ones
// on BF16 tensor cores (Program::prompt_experts).
constexpr std::uint32_t kWidestSharedCall = 1024;

void wide_test(const char* path, const char* corpus, bool draft, DenseWeights weights) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(16384);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 16384 Tekken IDs"); }
    }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 16388;
    opts.dense_weights = weights;
    opts.expert_state_off = true;
    opts.kv_cache = KvCacheStorage::Int8Group64;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = opts.use_cuda_graph = opts.fast_paths = false;
    if (draft) {
        opts.speculative.backend = SpeculativeBackend::Mtp;
        opts.speculative.draft_tokens = 1;
    }
    opts.prefill_chunk = 16384;
    auto invalid = opts;
    const auto reject = [](const EngineOptions& options) {
        try { (void)Engine::plan(options); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid wide profile admitted");
    };
    invalid.prefill_chunk = 16385;
    reject(invalid);
    invalid.prefill_chunk = 8192;
    invalid.kv_cache = KvCacheStorage::BFloat16;
    reject(invalid);
    const auto widest = Engine::plan(opts);
    if (!widest.fits || !widest.vram.expert_frames.value_or(0)) { throw std::runtime_error("wide plan"); }
    const auto fixed = [](const EnginePlan& p) {
        return p.vram.planned_bytes - p.vram.expert_cache_bytes.value();
    };
    std::vector<std::uint32_t> reference[2];
    std::vector<TokenId> generated;
    for (const auto width : {4096U, 8192U, 16384U}) {
        opts.prefill_chunk = width == 16384 ? 0 : width; // the widest is the automatic choice
        opts.vram_headroom_bytes.reset();
        const auto natural = Engine::plan(opts);
        if (!natural.fits || fixed(natural) > fixed(widest)) { throw std::runtime_error("wide fixed bytes"); }
        opts.vram_headroom_bytes = widest.vram.headroom_bytes + (fixed(widest) - fixed(natural));
        const auto plan = Engine::plan(opts);
        Engine engine(opts);
        const auto memory = engine.memory_summary();
        if (!memory.expert_cache) { throw std::runtime_error("missing wide cache memory summary"); }
        const auto frames = memory.expert_cache->frames;
        std::printf("chunk %u natural %u planned %u actual %u workspace %llu planned bytes %llu\n", width,
                    natural.vram.expert_frames.value(), plan.vram.expert_frames.value(), frames,
                    static_cast<unsigned long long>(plan.vram.workspace_bytes.value()),
                    static_cast<unsigned long long>(plan.vram.planned_bytes));
        if (!plan.fits || engine.options().prefill_chunk != width || frames != plan.vram.expert_frames.value()) {
            throw std::runtime_error("wide load and plan differ");
        }
        for (int i = 0; i < 2; ++i) {
            auto words = capture(engine, ids, i ? 8193 : 16384, true);
            if (reference[i].empty()) { reference[i] = words; }
            if (reference[i] != words) { throw std::runtime_error("wide prefill logits or successors"); }
        }
        if (draft) {
            RequestOptions request;
            request.execution.requested_output_tokens = 7;
            request.execution.sampling.temperature = 0.0F;
            request.stop.include_model_defaults = false;
            request.output.raw = true;
            auto result = engine.generate(engine.prepare_tokens(std::vector<TokenId>(ids.begin(), ids.end() - 7)), request);
            if (generated.empty()) { generated = result.generated_token_ids; }
            if (generated.size() != 7 || generated != result.generated_token_ids || !result.speculative.rounds) {
                throw std::runtime_error("wide MTP frontier");
            }
        }
    }
    std::puts("PASS wide call logits and successors");
}

// A lone prompt of 57,000 tokens in calls of one chunk of 8,192 each, then in the automatic calls of up to two chunks of 16,384:
// the same logits, and the same drafted reply behind them.
void paired_chunks_test(const char* path, const char* corpus, DenseWeights weights) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(16384);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 16384 Tekken IDs"); }
    }
    for (std::size_t i = 0; ids.size() < 57000; ++i) { ids.push_back(ids[(i * 7 + i / 16384) % 16384]); }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 57344;
    opts.dense_weights = weights;
    opts.expert_state_off = true;
    opts.kv_cache = KvCacheStorage::Int8Group64;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = opts.use_cuda_graph = opts.fast_paths = false;
    opts.speculative.backend = SpeculativeBackend::Mtp;
    opts.speculative.draft_tokens = 1;
    std::vector<std::uint32_t> logits;
    std::vector<TokenId> reply;
    std::uint64_t routed = 0;
    for (const auto width : {8192U, 0U}) {
        opts.prefill_chunk = width;
        Engine engine = infernix::test::start_engine(opts);
        const auto words = capture(engine, ids, 57000, true);
        RequestOptions request;
        request.execution.requested_output_tokens = 7;
        request.execution.sampling.temperature = 0.0F;
        request.stop.include_model_defaults = false;
        request.output.raw = true;
        const auto result = engine.generate(engine.prepare_tokens(ids), request);
        if (!result.expert_cache || !result.speculative.rounds) { throw std::runtime_error("missing counters of a long prompt"); }
        const auto seen = result.expert_cache->routed - result.expert_cache->decode_routed;
        if (width) {
            logits = words;
            reply  = result.generated_token_ids;
            routed = seen;
            continue;
        }
        // Each call counts a layer's experts once: seven calls against one, or against two where the cache cannot lend the four
        // chunks' memory.
        std::printf("experts of the prompt's calls: %llu, before %llu; one call is a seventh\n", static_cast<unsigned long long>(seen),
                    static_cast<unsigned long long>(routed));
        if (seen * 9 > routed * 4) { throw std::runtime_error("the prompt's chunks did not share calls"); }
        if (words != logits || result.generated_token_ids != reply) { throw std::runtime_error("chunks in one call change the output"); }
    }
    std::puts("PASS two chunks in one call");
}

void graph_test(const char* path, const char* corpus) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(4096);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 4096 Tekken IDs"); }
    }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 4100;
    opts.expert_state_off = true; // graph comparison starts cold
    const bool blocked = std::getenv("INFERNIX_TEST_MISTRAL5_BLOCKED") != nullptr;
    opts.kv_cache = blocked ? KvCacheStorage::Fp8Blocked : KvCacheStorage::Int8Group64;
    const bool deep = std::getenv("INFERNIX_TEST_MISTRAL5_K3") != nullptr;
    if (blocked || deep) { opts.prefill_chunk = 4096; }
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = false;
    opts.a8_activations = std::getenv("INFERNIX_TEST_MISTRAL5_A8") != nullptr;
    opts.expert_a4_activations = std::getenv("INFERNIX_TEST_MISTRAL5_A4") != nullptr;
    opts.fast_paths = opts.a8_activations || opts.expert_a4_activations;
    const bool mma = std::getenv("INFERNIX_TEST_MISTRAL5_BF16_MMA") != nullptr;
    if (mma) {
        opts.fast_paths = true;
        opts.prefill_chunk = 4096;
        opts.fast_path_candidates = {FastPath::Bf16PromptMma};
        opts.fast_path_exclusions = {FastPath::Mxfp4Bf16Prompt};
        for (int i = 0; i < 4; ++i) {
            auto invalid = opts;
            if (i == 0) { invalid.fast_paths = false; }
            if (i == 1) { invalid.dense_weights = DenseWeights::Dense8; }
            if (i == 2) { invalid.dense_weights = DenseWeights::Exact; }
            if (i == 3) { invalid.fast_path_candidates.push_back(FastPath::Bf16PromptMma); }
            try { (void)Engine::plan(invalid); }
            catch (const std::invalid_argument&) { continue; }
            throw std::runtime_error("invalid BF16 prompt MMA profile accepted");
        }
    }
    if (opts.expert_a4_activations) {
        if (const char* restricted = std::getenv("INFERNIX_TEST_MISTRAL5_A8_ONLY")) {
            auto incompatible = opts;
            incompatible.artifact_path = restricted;
            bool denied = false;
            try { (void)Engine::plan(incompatible); }
            catch (const std::runtime_error& e) { denied = std::string_view(e.what()).find("AllowA4") != std::string_view::npos; }
            if (!denied) { throw std::runtime_error("MXFP4 inputs require a permitted bank"); }
        }
        for (int i = 0; i < 3; ++i) {
            auto bad = opts;
            bad.fast_paths = i != 0;
            bad.a8_activations = i == 1;
            bad.expert_a16_activations = i == 2;
            try { (void)Engine::plan(bad); }
            catch (const std::invalid_argument&) { continue; }
            throw std::runtime_error("incompatible A4 combination");
        }
    }
    std::vector<std::uint32_t> reference[2];
    std::vector<TokenId> expected;
    unsigned long long gold_drafts = 0, gold_accepted = 0;
    const bool check_fork = deep && std::getenv("INFERNIX_TEST_MISTRAL5_VERIFY_FORK");
    // A 512-token prompt still uses the transfer stream, but leaves
    // less than 40 records in the expert arena for K3 verification.
    // Only compare different chunks on the invariant arithmetic.
    const bool check_small = check_fork && !opts.fast_paths && !blocked;
    const int modes = check_small ? 7 : deep ? 6 : 4;
    // Every plan before the first start: a plan reads the free memory, and after it the process keeps a loaded model.
    std::vector<std::pair<EngineOptions, EnginePlan>> planned;
    for (int mode = 0; mode < modes; ++mode) {
        const bool small = mode == 6;
        if (small) { opts.prefill_chunk = 512; }
        const bool draft = mode >= 2;
        opts.use_cuda_graph = small || (mode & 1) != 0;
        if (draft) {
            opts.speculative.backend = SpeculativeBackend::Mtp;
            opts.speculative.draft_tokens = mode >= 4 ? 3 : 1;
            if (mode >= 4) { opts.speculative.proposal_head = ProposalHead::Optimized; }
        }
        planned.emplace_back(opts, Engine::plan(opts));
    }
    for (int mode = 0; mode < modes; ++mode) {
        const bool small = mode == 6;
        const bool draft = mode >= 2;
        const auto before = ops::testing::moe_forked_calls(4);
        const auto lost = ops::testing::moe_lost_forks(4);
        opts = planned[mode].first;
        const auto& plan = planned[mode].second;
        Engine engine = infernix::test::start_engine(opts);
        const auto memory = engine.memory_summary();
        if (opts.a8_activations && (!engine.options().a8_activations ||
            !engine.load_summary().prefill_signature.starts_with("mistral5-mxfp8"))) {
            throw std::runtime_error("missing native MXFP8 route");
        }
        if (mma && (engine.load_summary().prefill_signature.find("bf16-prompt-mma") == std::string::npos ||
                    !engine.load_summary().request_invariant || engine.load_summary().fast_paths_disabled)) {
            throw std::runtime_error("missing BF16 prompt MMA candidate");
        }
        if (opts.expert_a4_activations && (!engine.options().expert_a4_activations ||
            !engine.load_summary().prefill_signature.starts_with("mistral5-mxfp4-prompt") ||
            engine.load_summary().request_invariant || engine.load_summary().fast_paths_disabled)) {
            throw std::runtime_error("missing MXFP4 prompt route");
        }
        if (!plan.fits || engine.options().use_cuda_graph != opts.use_cuda_graph ||
            bool(memory.cuda_graph_allowance_bytes) != opts.use_cuda_graph ||
            memory.cuda_graph_allowance_bytes != plan.vram.graph_allowance_bytes) {
            throw std::runtime_error("graph allowance or route");
        }
        std::printf("draft %d graph %d allowance %llu measured %llu frames %u\n", draft, opts.use_cuda_graph,
                    static_cast<unsigned long long>(memory.cuda_graph_allowance_bytes),
                    static_cast<unsigned long long>(memory.cuda_graph_measured_bytes), memory.expert_cache.value().frames);
        // The second and third draws straddle the two graph shapes.
        for (int i = 0; i < 2; ++i) {
            auto got = capture(engine, ids, i ? 4096 : 2047, true);
            if (reference[i].empty()) { reference[i] = got; }
            if (got != reference[i]) { throw std::runtime_error("captured target logits changed"); }
        }
        RequestOptions r;
        r.output.raw = true;
        r.stop.include_model_defaults = false;
        r.execution.requested_output_tokens = 31;
        r.execution.sampling.temperature = 0.0F;
        auto run = engine.generate(engine.prepare_tokens(std::vector<TokenId>(ids.begin(), ids.begin() + 2047)), r);
        if (expected.empty()) { expected = run.generated_token_ids; }
        if (expected.size() != 31 || run.generated_token_ids != expected) {
            throw std::runtime_error("graph or MTP changed the sparse continuation");
        }
        const auto& s = run.speculative;
        if (draft && !opts.use_cuda_graph) {
            gold_drafts = s.drafted_tokens;
            gold_accepted = s.accepted_tokens;
        }
        if (draft && (!s.drafted_tokens || s.drafted_tokens != gold_drafts || s.accepted_tokens != gold_accepted)) {
            throw std::runtime_error("graph changed proposal verification");
        }
        std::printf("sparse continuation accepted %llu/%llu\n", gold_accepted, gold_drafts);
        if (mode >= 4 && check_fork) {
            const auto calls = ops::testing::moe_forked_calls(4) - before;
            const auto missed = ops::testing::moe_lost_forks(4) - lost;
            std::printf("four-column expert calls forked %llu missed %llu\n",
                        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(missed));
            if (missed || (small && calls) || (!small && !calls)) {
                throw std::runtime_error("K3 expert staging used the wrong verification route");
            }
        }
    }
    std::printf("PASS eager and graph dense/sparse logits, greedy IDs and %s acceptance\n",
                deep ? "K1 and K3" : "K1");
}

// Two K3 lanes whose prompt calls borrow the expert cache. Every
// output must equal the same request's in calls of at most 128, on the
// exact route: a fast path's wide calls compute otherwise.
void lent_test(const char* path, const char* corpus) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(4096);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 4096 Tekken IDs"); }
    }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.dense_weights = DenseWeights::Dense8;
    opts.max_context = 4160;
    opts.max_concurrency = 2;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.kv_cache = KvCacheStorage::Int8Group64;
    opts.context_cache.enabled = opts.fast_paths = false;
    opts.expert_state_off = true;
    opts.speculative.backend = SpeculativeBackend::Mtp;
    opts.speculative.draft_tokens = 3;
    const std::vector<std::vector<TokenId>> prompts{
        {ids.begin(), ids.end()}, {ids.begin() + 700, ids.begin() + 2801}, {ids.begin() + 30, ids.begin() + 330}};
    RequestOptions request;
    request.execution.requested_output_tokens = 24;
    request.execution.sampling.temperature = 0.0F;
    request.stop.include_model_defaults = false;
    request.output.raw = true;
    std::vector<std::vector<TokenId>> want;
    const auto solo = [&](Engine& engine, const char* what) {
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto got = engine.generate(engine.prepare_tokens(prompts[i]), request).generated_token_ids;
            if (want.size() == i) { want.push_back(got); }
            if (got.size() != 24 || got != want[i]) { throw std::runtime_error(std::string("lent prompt: ") + what); }
        }
        std::printf("PASS lent prompt: %s\n", what);
    };
    {
        auto narrow = opts;
        narrow.prefill_chunk = 128;
        Engine engine = infernix::test::start_engine(narrow);
        solo(engine, "128-token calls");
    }
    Engine engine = infernix::test::start_engine(opts);
    if (engine.options().prefill_chunk != 4096) { throw std::runtime_error("automatic K3 two-lane chunk is not 4096"); }
    solo(engine, "automatic chunk");
    const auto together = [&](bool cancel, const char* what) {
        std::vector<GenerationHandle> handles;
        for (const auto& p : prompts) { handles.push_back(engine.submit(engine.prepare_tokens(p), request)); }
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            if (cancel && i == 0) {
                const auto r = handles[i].wait(nullptr, CancellationView([] { return true; }));
                if (r.finish_reason != FinishReason::Cancelled) { throw std::runtime_error("lent prompt not cancelled"); }
            } else if (handles[i].wait().generated_token_ids != want[i]) {
                throw std::runtime_error(std::string("lent prompt: ") + what);
            }
        }
        std::printf("PASS lent prompt: %s\n", what);
    };
    together(false, "two lanes and a queued request");
    together(true, "cancelled beside two others");
    struct Restore {
        ~Restore() { models::mistral5::testing::set_prompt_loans(true); }
    } restore;
    models::mistral5::testing::set_prompt_loans(false);
    solo(engine, "every loan refused");
    std::jthread toggle([](std::stop_token stop) {
        for (bool lent = true; !stop.stop_requested(); lent = !lent) {
            models::mistral5::testing::set_prompt_loans(lent);
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
        }
    });
    together(false, "loans refused and granted in turn");
    toggle.request_stop();
    toggle.join();
    models::mistral5::testing::set_prompt_loans(true);
    solo(engine, "after the refusals");
}

void prompt_routes(const char* path, const char* corpus) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(4096);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 4096 Tekken IDs"); }
    }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 4100;
    opts.expert_state_off = true;
    opts.max_concurrency = 1;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.kv_cache = KvCacheStorage::Int8Group64;
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    select_prompt_paths(opts);
    {
        // These paths are the default route of this configuration. Each can
        // be left out, and nothing else can: the head's screen, which runs
        // only where it is asked for, is none of them.
        auto chosen = opts;
        chosen.fast_path_candidates.clear();
        const auto selected = [&](std::vector<FastPath> without, std::vector<std::string> expected) {
            chosen.fast_paths = true;
            chosen.prefill_chunk = 128;
            chosen.fast_path_exclusions = std::move(without);
            Engine engine = infernix::test::start_engine(chosen);
            if (engine.load_summary().fast_paths != expected) { throw std::runtime_error("default prompt path selection"); }
        };
        selected({}, {"mxfp4-bf16-prompt", "bf16-prompt-mma", "q8-dual-int8"});
        selected({FastPath::Mxfp4Bf16Prompt}, {"bf16-prompt-mma", "q8-dual-int8"});
        selected({FastPath::Q8DualInt8}, {"mxfp4-bf16-prompt", "bf16-prompt-mma"});
        selected({FastPath::Mxfp4Bf16Prompt, FastPath::Bf16PromptMma, FastPath::Q8DualInt8}, {});
        for (int i = 0; i < 4; ++i) {
            auto bad = chosen;
            bad.fast_path_exclusions = {FastPath::Bf16PromptMma};
            if (i == 0) { bad.fast_paths = false; }
            if (i == 1) { bad.kv_cache = KvCacheStorage::BFloat16; }
            if (i == 2) { bad.fast_path_exclusions = {FastPath::SampledMtpDrafts}; }
            if (i == 3) { bad.fast_path_candidates = {FastPath::Bf16PromptMma}; }
            try { (void)Engine::plan(bad); }
            catch (const std::invalid_argument&) { continue; }
            throw std::runtime_error("invalid prompt path exclusion accepted");
        }
    }
    infernix::test::engine_host().release(); // the plans read the free memory
    const auto automatic = Engine::plan(opts);
    auto forced = opts;
    forced.prefill_chunk = 4096;
    const auto fixed = Engine::plan(forced);
    if (!automatic.fits || !fixed.fits || automatic.vram.workspace_bytes != fixed.vram.workspace_bytes) {
        throw std::runtime_error("expected full-width automatic prefill on the test GPU");
    }
    const auto room = automatic.vram.headroom_bytes + automatic.vram.left_bytes +
                      automatic.vram.expert_cache_bytes.value_or(0);
    // Leave the expert cache 512 MiB. That is too little to keep the
    // full-width scratch or to lend it, so automatic must go narrower.
    const auto pressure = room - (512ULL << 20);
    auto limited = opts;
    limited.vram_headroom_bytes = pressure;
    forced.vram_headroom_bytes = pressure;
    const auto smaller = Engine::plan(limited);
    const bool refused = !Engine::plan(forced).fits;
    std::printf("under pressure: automatic fits %d, explicit 4096 refused %d\n", smaller.fits, refused);
    if (!smaller.fits || !refused) { throw std::runtime_error("automatic vs explicit prefill under pressure"); }
    {
        Engine engine = infernix::test::start_engine(limited);
        const auto chunk = engine.options().prefill_chunk;
        std::printf("under pressure: automatic chunk %u\n", chunk);
        if (chunk >= 4096) { throw std::runtime_error("automatic prefill ignored the memory pressure"); }
    }
    const bool by_width = !opts.fast_path_candidates.empty();
    // On the BF16 paths a call of more than kWidestSharedCall tokens picks each expert's sums by how many of them it takes: one call of the
    // same tokens gives the same bits whatever the chunk, and so does the same split.
    std::vector<std::uint32_t> narrow, wide[2];
    bool different = false;
    std::vector<std::uint32_t> chunks{128, 512, 1024, 2048, 4096};
    if (by_width) { chunks.insert(chunks.end(), {2048, 4096}); }
    for (auto chunk : chunks) {
        opts.prefill_chunk = chunk == 4096 ? 0 : chunk;
        Engine engine = infernix::test::start_engine(opts);
        if (engine.options().prefill_chunk != chunk || engine.load_summary().prefill_chunk != chunk) {
            throw std::runtime_error("resolved chunk differs at load");
        }
        if (engine.load_summary().fast_paths.size() < opts.fast_path_candidates.size()) {
            throw std::runtime_error("a requested prompt path did not engage");
        }
        std::vector<std::uint32_t> got;
        std::size_t one_call = 0; // the words of the prompt that every wide chunk takes whole
        for (int length : {2047, 4096}) {
            const auto words = capture(engine, ids, length);
            got.insert(got.end(), words.begin(), words.end());
            if (length == 2047) { one_call = got.size(); }
        }
        const bool counted = by_width && chunk > kWidestSharedCall;
        auto& reference    = counted ? wide[chunk == 4096] : narrow;
        if (reference.empty()) { reference = got; }
        std::size_t count = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            count += got[i] != reference[i] || (counted && i < one_call && got[i] != wide[0][i]);
        }
        std::printf("chunk %u differing %zu/%zu\n", chunk, count, got.size());
        different |= count != 0;
    }
    if (different) { throw std::runtime_error("forced logits changed with prefill chunk"); }
}
} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        const auto* corpus = std::getenv("INFERNIX_TEST_MISTRAL5_CORPUS");
        if (!path || !*path || !corpus || !*corpus) { return 77; }
        if (std::getenv("INFERNIX_TEST_MISTRAL5_GRAPHS")) {
            graph_test(path, corpus);
        } else if (std::getenv("INFERNIX_TEST_MISTRAL5_LENT")) {
            lent_test(path, corpus);
        } else if (const auto* mode = std::getenv("INFERNIX_TEST_MISTRAL5_WIDE")) {
            const auto weights = std::getenv("INFERNIX_TEST_MISTRAL5_WIDE_MIXED8")
                                     ? DenseWeights::Mixed8 : DenseWeights::Dense8;
            if (*mode == '2') {
                paired_chunks_test(path, corpus, weights);
            } else {
                wide_test(path, corpus, *mode == '1', weights);
            }
        } else {
            prompt_routes(path, corpus);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
