// Public generation, with greedy teacher forcing on a separate scoring
// Engine. Two requests share no state except immutable model resources.
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "runtime/contract/execution.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

void check(bool ok, const char* why) {
    if (!ok) { throw std::runtime_error(why); }
}

// Before the first start: the plans read the free memory, and after it the process keeps the loaded model.
std::pair<EngineOptions, EnginePlan> plan_pool(EngineOptions opts) {
    opts.prefill_chunk = 67;
    opts.max_concurrency = 8;
    opts.kv_cache = KvCacheStorage::Fp8E4M3Row256;
    const auto automatic = Engine::plan(opts);
    check(automatic.fits && automatic.vram.kv_tokens == 1024, "automatic pool");
    for (const auto invalid : {64U, 1025U}) {
        opts.kv_capacity = KvCapacityPolicy::explicit_capacity(invalid);
        bool refused = false;
        try { refused = !Engine::plan(opts).fits; }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "out-of-range KV pool accepted");
    }
    // One request crosses page 64 during decode, the other seven fit
    // a page each. Later, admit a prefill that spans the same boundary.
    opts.kv_capacity = KvCapacityPolicy::explicit_capacity(513);
    // Leave enough beyond fixed allocations for a small cache. With this
    // many different routes it must replace experts while the jobs run.
    constexpr std::uint64_t allowance = 1536ULL << 20;
    const auto headroom = automatic.vram.headroom_bytes + automatic.vram.left_bytes +
                          automatic.vram.expert_cache_bytes.value_or(0);
    if (headroom > allowance) { opts.vram_headroom_bytes = headroom - allowance; }
    auto plan = Engine::plan(opts);
    check(plan.fits && plan.vram.kv_tokens == 576 && plan.vram.kv_bytes * 16 == automatic.vram.kv_bytes * 9,
          "odd FP8 page count");
    return {std::move(opts), std::move(plan)};
}

void test_pool(const EngineOptions& opts, const EnginePlan& plan, const std::vector<TokenId>& prompt) {
    Engine engine = infernix::test::start_engine(opts);
    const auto memory = engine.memory_summary();
    check(memory.kv_capacity == 576 && memory.kv_capacity_max_page_groups == 16 &&
          memory.kv_payload_bytes == plan.vram.kv_bytes,
          "resolved KV memory");
    RequestOptions request;
    request.execution.requested_output_tokens = 12;
    request.execution.sampling.temperature = 0.0F;
    request.stop.include_model_defaults = false;
    request.output.raw = true;
    std::vector<GenerationHandle> jobs;
    std::vector<std::vector<TokenId>> inputs;
    for (int i = 0; i < 9; ++i) {
        auto& ids = inputs.emplace_back(i == 0 ? 60 : i == 8 ? 67 : i + 4);
        for (std::size_t j = 0; j < ids.size(); ++j) { ids[j] = prompt[(i + j) % prompt.size()]; }
        jobs.push_back(engine.submit(engine.prepare_tokens(ids), request));
    }
    std::vector<std::vector<TokenId>> generated;
    for (auto& job : jobs) { generated.push_back(job.wait().generated_token_ids); }
    const auto stats = engine.runtime_stats();
    const auto& usage = stats.memory;
    const auto& d = usage.device;
    const auto parts  = d.kv + d.prefix + d.state + d.workspace + d.experts + d.staging;
    const auto frames = memory.expert_cache ? memory.expert_cache->frames : 0;
    check(memory.runtime_reservation_bytes == parts && usage.device.expert_frames && frames == usage.device.expert_frames,
          ("frame memory accounting: " + std::to_string(memory.runtime_reservation_bytes) + " bytes reserved at the start and " +
           std::to_string(parts) + " in use, " + std::to_string(frames) + " and " + std::to_string(usage.device.expert_frames) + " frames").c_str());
    std::printf("eight-row rounds %llu, preemptions %llu, occupied %u\n",
                static_cast<unsigned long long>(stats.execution.decode_by_batch[7].count),
                static_cast<unsigned long long>(stats.preemptions), stats.device_main_kv_occupied_pages);
    check(stats.execution.decode_by_batch[7].count && !stats.preemptions, "eight-row generation");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto solo = engine.generate(engine.prepare_tokens(inputs[i]), request);
        check(generated[i].size() == 12 && generated[i] == solo.generated_token_ids, "shared KV changed output");
    }
    const auto totals = engine.runtime_stats().expert_cache;
    check(totals && totals->promotions > totals->frames && totals->hits, "exercise frame replacement");
    std::printf("pressure %u frames, %llu promotions, %llu hits\n", totals->frames,
                static_cast<unsigned long long>(totals->promotions), static_cast<unsigned long long>(totals->hits));
    std::puts("PASS shared FP8 KV, eight lanes, odd pool, page crossing and serial comparison");
}

void generation(const char* path) {
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 128;
    opts.expert_state_off = true; // require cold landings and complete repeat hits
    opts.prefill_chunk = 4;
    opts.max_concurrency = 2;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    std::vector<TokenId> prompt, generated;
    std::vector<float> cached_logits;
    float readout = 0;
    const auto [pool, pool_plan] = plan_pool(opts);
    {
        const auto plan = Engine::plan(opts);
        check(plan.fits && plan.vram.kv_tokens == 256, "generation plan");
        opts.kv_capacity = KvCapacityPolicy::explicit_capacity(128);
        Engine engine = infernix::test::start_engine(opts);
        const auto loaded = engine.load_summary().weights_converted_at_load;
        const auto& cache = engine.options().context_cache;
        check(!cache.enabled && cache.host_capacity_bytes == 0 && cache.hybrid.device_snapshot_slots == 0,
              "unresolved prefix capacity in request log or metrics");
        // dense8 converts every large dense matrix and the head to Q8 (serve_real.py's check_conversion has the
        // same counts by weight set).
        check(loaded && plan.weights_converted_at_load && loaded->weight_set == "dense8" &&
              plan.weights_converted_at_load->weight_set == "dense8" &&
              loaded->q8_head_parameters == 3072ULL * 262144 && loaded->q8_projection_parameters == 3328180224ULL &&
              !loaded->mxfp8_parameters &&
              loaded->matrices == 209 && loaded->seconds.value_or(0.0) > 0 &&
              loaded->bf16_bytes == plan.weights_converted_at_load->bf16_bytes &&
              loaded->encoded_bytes == plan.weights_converted_at_load->encoded_bytes,
              "plan and load conversion disclosure");
        prompt = engine.tokenize_text("The capital of France is");
        const auto other = engine.tokenize_text("The colour of the sky is");
        RequestOptions request;
        request.execution.requested_output_tokens = 6;
        request.execution.sampling.temperature = 0.0F;
        request.execution.sampling.seed = 33;
        request.execution.readout_tokens = {prompt[0], other.back()};
        request.stop.include_model_defaults = false;
        request.output.raw = true;
        const auto solo = engine.generate(engine.prepare_tokens(prompt), request);
        generated = solo.generated_token_ids;
        check(solo.finish_reason == FinishReason::OutputLimit && generated.size() == 6, "greedy generation length");
        check(solo.readout && solo.readout->top_token == generated[0], "prompt readout");
        readout = solo.readout->top_logprob;
        std::printf("greedy %s\n", engine.detokenize(generated).c_str());
        const auto cold = engine.runtime_stats().expert_cache;
        const auto again = engine.generate(engine.prepare_tokens(prompt), request);
        const auto warm = engine.runtime_stats().expert_cache;
        check(again.generated_token_ids == generated && again.readout && again.readout->top_logprob == readout,
              "cached experts changed the greedy output or prompt readout");
        // With free frames, every staged miss lands. A CPU job
        // returns only a vector. The cache can promote its record
        // separately with the remaining per-layer budget.
        check(cold && warm, "missing expert traffic counters");
        for (const auto& t : {*cold, *warm}) {
            std::printf("routed %llu, hits %llu, staged landings %llu, CPU %llu, promotions %llu, duplicates %llu\n",
                        static_cast<unsigned long long>(t.routed), static_cast<unsigned long long>(t.hits),
                        static_cast<unsigned long long>(t.landed), static_cast<unsigned long long>(t.cpu_served),
                        static_cast<unsigned long long>(t.promotions),
                        static_cast<unsigned long long>(t.duplicate_landings));
            check(t.hits + t.landed + t.duplicate_landings + t.cpu_served == t.routed,
                  "unaccounted cold or repeat miss");
        }
        check(cold->frames > cold->routed && cold->promotions <= cold->cpu_served &&
              warm->promotions <= warm->cpu_served &&
              cold->landed > 0 && warm->hits - cold->hits >= cold->hits + cold->landed &&
              warm->routed == 2 * cold->routed, "incomplete PCIe landings or repeat misses");
        auto capture = request;
        for (const auto token : generated) { capture.execution.constraint.steps.push_back({token}); }
        capture.execution.constraint.capture_logits = true;
        const auto replay = engine.generate(engine.prepare_tokens(prompt), capture);
        for (const auto& draw : replay.constrained_draws) {
            cached_logits.insert(cached_logits.end(), draw.logits.begin(), draw.logits.end());
        }
        std::printf("frames %u, first %llu/%llu hits, repeat %llu/%llu, promotions %llu, landed %llu\n",
                    warm->frames, static_cast<unsigned long long>(cold->hits),
                    static_cast<unsigned long long>(cold->routed),
                    static_cast<unsigned long long>(warm->hits - cold->hits),
                    static_cast<unsigned long long>(warm->routed - cold->routed),
                    static_cast<unsigned long long>(warm->promotions), static_cast<unsigned long long>(warm->landed));
        auto a = engine.submit(engine.prepare_tokens(other), request);
        auto b = engine.submit(engine.prepare_tokens(prompt), request);
        const auto sibling = a.wait();
        check(b.wait().generated_token_ids == generated, "greedy batching");
        check(sibling.generated_token_ids == engine.generate(engine.prepare_tokens(other), request).generated_token_ids,
              "sibling batching");
        auto survivor = engine.submit(engine.prepare_tokens(prompt), request);
        auto cancel = engine.submit(engine.prepare_tokens(other), request);
        const auto aborted = cancel.wait(nullptr, CancellationView([] { return true; }));
        check(aborted.finish_reason == FinishReason::Cancelled, "cancelled row");
        check(survivor.wait().generated_token_ids == generated, "surviving row");
        auto sampled = request;
        sampled.execution.sampling.temperature = 0.8F;
        sampled.execution.sampling.top_k = 10;
        sampled.execution.sampling.presence_penalty = 0.5F;
        const auto first = engine.generate(engine.prepare_tokens(prompt), sampled);
        auto c = engine.submit(engine.prepare_tokens(other), request);
        auto d = engine.submit(engine.prepare_tokens(prompt), sampled);
        check(d.wait().generated_token_ids == first.generated_token_ids, "sampling seed or penalties");
        (void)c.wait();

        auto forced = request;
        forced.execution.requested_output_tokens = 2;
        forced.execution.constraint.steps = {{prompt[0]}, {other.back()}};
        forced.execution.constraint.observe = {{other.back()}, {prompt[0]}};
        const auto constrained = engine.generate(engine.prepare_tokens(prompt), forced);
        check(constrained.generated_token_ids == std::vector<TokenId>{prompt[0], other.back()} &&
              constrained.constrained_draws.size() == 2 && constrained.constrained_draws[0].mass > 0,
              "constrained draws");
        const auto stats = engine.runtime_stats();
        check(stats.execution.decode_by_batch[1].count > 0, "no two-row decode ran");
        std::printf("two-row decode rounds %llu\n", static_cast<unsigned long long>(stats.execution.decode_by_batch[1].count));
        std::vector<TokenId> boundary(125);
        for (std::size_t i = 0; i < boundary.size(); ++i) { boundary[i] = prompt[i % prompt.size()]; }
        const auto capped = engine.generate(engine.prepare_tokens(boundary), request);
        check(capped.generated_token_ids.size() == 4 && capped.finish_reason == FinishReason::ContextCapacity,
              "terminal context boundary");
        const auto pairs = engine.runtime_stats().execution.decode_by_batch[1].count;
        auto full = engine.submit(engine.prepare_tokens(boundary), request);
        auto waiting = engine.submit(engine.prepare_tokens(prompt), request);
        check(full.wait().generated_token_ids == capped.generated_token_ids &&
              waiting.wait().generated_token_ids == generated, "pool contention");
        check(engine.runtime_stats().execution.decode_by_batch[1].count == pairs, "oversubscribed page pool");
        check(engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids == generated, "lane reuse");
        runtime::testing::set_nonfinite_fault(2);
        bool rejected = false;
        try { (void)engine.generate(engine.prepare_tokens(prompt), request); }
        catch (const std::exception& e) { rejected = std::string_view(e.what()).find("non-finite") != std::string_view::npos; }
        runtime::testing::set_nonfinite_fault(0);
        check(rejected && engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids == generated,
              "bad row recovery");
        PromptInput question;
        question.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Reply with red or green."}}});
        question.options.reasoning_effort = ReasoningEffort::Low;
        RequestOptions choice;
        choice.execution.requested_output_tokens = 32;
        choice.execution.thinking.budget = 3;
        choice.execution.sampling.temperature = 0.0F;
        choice.constraint = OutputConstraint::choice({"red", "green"});
        const auto answer = engine.generate(engine.prepare(std::move(question)), choice);
        check(answer.content == "red" || answer.content == "green", "chat choice");
        std::puts("PASS context limit, slot reuse, failed row cleanup and choice grammar");
        std::puts("PASS generation, concurrent rows, cancellation, sampling and constrained draws");
    }

    opts.kv_capacity = KvCapacityPolicy::automatic();
    test_pool(pool, pool_plan, prompt);
    {
        // An engine with a cold expert cache stages every miss or serves it on the CPU. Its
        // first run must give the logits the resident experts gave.
        Engine cold = infernix::test::start_engine(opts);
        RequestOptions capture;
        capture.execution.requested_output_tokens = 6;
        capture.execution.sampling.temperature = 0.0F;
        capture.execution.constraint.capture_logits = true;
        for (const auto token : generated) { capture.execution.constraint.steps.push_back({token}); }
        capture.stop.include_model_defaults = false;
        capture.output.raw = true;
        const auto run = cold.generate(cold.prepare_tokens(prompt), capture);
        std::vector<float> staged;
        for (const auto& draw : run.constrained_draws) { staged.insert(staged.end(), draw.logits.begin(), draw.logits.end()); }
        const auto traffic = cold.runtime_stats().expert_cache;
        check(traffic && traffic->hits < traffic->routed, "the cold run had no misses");
        check(staged.size() == 6 * 262144 && staged == cached_logits, "frame vs staged logits");
    }
    opts.purpose = EnginePurpose::CausalScoring;
    Engine scoring = infernix::test::start_engine(opts);
    auto ids = prompt;
    ids.insert(ids.end(), generated.begin(), generated.end());
    ScoreOptions query;
    query.top_k = 1;
    query.logits_positions = {0, 1, 2, 3, 4, 5};
    const auto oracle = scoring.score_tokens(ids, static_cast<std::uint32_t>(prompt.size()), query);
    // Q8 matrices sum generated tokens in another order than a
    // prompt, so only the prompt's own row has scoring's exact bits.
    check(oracle.logits.size() == cached_logits.size() &&
          std::equal(oracle.logits.begin(), oracle.logits.begin() + 262144, cached_logits.begin()),
          "prompt logits differ from scoring");
    check(oracle.top_ids == generated, "greedy continuation differs from teacher forcing");
    check(std::abs(oracle.top_logprobs.front() - readout) < 2e-5, "readout differs from teacher forcing");
    std::puts("PASS teacher forcing and readout");
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!path || !*path) { return 77; }
        generation(path);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
