// Requests that together outgrow the shared KV pool. Each reserves the
// pages of its next unit only, so the Engine pauses one and replays its
// ledger later. Every output must equal the same request run alone in
// the same Engine, where nothing competes for pages.
//   INFERNIX_TEST_MISTRAL5_FULL  a full artifact with its MTP drafter
#include "infernix/engine.h"
#include "models/engine_host.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infernix;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Job {
    std::vector<TokenId> input;
    RequestOptions request;
};

RequestOptions greedy(std::uint32_t outputs) {
    RequestOptions r;
    r.output.raw = true;
    r.stop.include_model_defaults = false;
    r.execution.requested_output_tokens = outputs;
    r.execution.sampling.temperature = 0.0F;
    return r;
}

RequestOptions sampled(std::uint32_t outputs, std::uint64_t seed, float presence) {
    auto r = greedy(outputs);
    r.execution.sampling.temperature = 1.0F;
    r.execution.sampling.seed = seed;
    r.execution.sampling.presence_penalty = presence;
    return r;
}

// What the prefix cache keeps: nothing without one, prompts alone (--no-fast-path free-cache-resume: a pause replays what it had
// generated), or replies and paused states too (the default: it goes on from there).
enum class Cache { None, Prompts, Replies };

// The pool holds one full context. Two of these jobs together do not fit.
void pressure(const char* file, const char* label, KvCacheStorage kv, int drafts, Cache cache, std::uint32_t lanes) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = lanes;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
    o.kv_cache = kv;
    o.expert_state_off = true;
    o.context_cache.enabled = cache != Cache::None;
    if (cache == Cache::Prompts) { o.fast_path_exclusions = {FastPath::FreeCacheResume}; }
    if (std::getenv("INFERNIX_TEST_MISTRAL5_FAST")) {
        o.fast_path_candidates = {FastPath::Bf16PromptMma, FastPath::Mxfp4Bf16Prompt, FastPath::Q8DualInt8};
    }
    if (cache != Cache::None) { o.context_cache.host_capacity_bytes = 1ULL << 30; }
    if (drafts) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = static_cast<std::uint32_t>(drafts);
    }
    Engine engine = infernix::test::start_engine(o);
    const auto text = engine.tokenize_text("A river crosses a bridge. The nearest village is on a hill. ");
    const auto prompt = [&](int n, int offset) {
        std::vector<TokenId> ids;
        for (int i = 0; i < n; ++i) { ids.push_back(text[(i * (offset + 1) + offset) % text.size()]); }
        return ids;
    };
    // Growth in decode, growth across prompt calls, and the counts and
    // sampled positions a replay has to rebuild.
    std::vector<Job> jobs;
    jobs.push_back({prompt(180, 0), greedy(150)});
    jobs.push_back({prompt(330, 1), sampled(90, 41, 0.0F)});
    jobs.push_back({prompt(150, 2), sampled(170, 97, 0.7F)});
    jobs.push_back({prompt(255, 3), greedy(130)});
    std::vector<std::vector<TokenId>> alone;
    for (const auto& job : jobs) {
        const auto r = engine.generate(engine.prepare_tokens(job.input), job.request);
        require(!r.scheduling.preemptions && r.generated_token_ids.size() == job.request.execution.requested_output_tokens,
                std::string(label) + ": solo control");
        alone.push_back(r.generated_token_ids);
    }
    std::vector<GenerationHandle> handles;
    for (const auto& job : jobs) { handles.push_back(engine.submit(engine.prepare_tokens(job.input), job.request)); }
    GenerationSchedulingStats total;
    for (std::size_t i = 0; i < handles.size(); ++i) {
        const auto r = handles[i].wait();
        const auto& got = r.generated_token_ids;
        std::size_t at = 0;
        while (at < got.size() && at < alone[i].size() && got[at] == alone[i][at]) { ++at; }
        require(got == alone[i], std::string(label) + ": request " + std::to_string(i) + " differs at output " +
                                     std::to_string(at) + " of " + std::to_string(alone[i].size()));
        total.preemptions += r.scheduling.preemptions;
        total.replay_restores += r.scheduling.replay_restores;
        total.replayed_tokens += r.scheduling.replayed_tokens;
        total.paused_ns += r.scheduling.paused_ns;
    }
    const auto stats = engine.runtime_stats();
    std::printf("%s: preemptions %llu, replays %llu, replayed tokens %llu, paused %.1f ms\n", label,
                static_cast<unsigned long long>(total.preemptions),
                static_cast<unsigned long long>(total.replay_restores),
                static_cast<unsigned long long>(total.replayed_tokens), total.paused_ns * 1e-6);
    require(total.preemptions != 0, std::string(label) + ": the pool was never short");
    require(cache == Cache::Replies ? total.replay_restores < total.preemptions : total.replayed_tokens != 0,
            std::string(label) + (cache == Cache::Replies ? ": every pause was replayed" : ": no pause was replayed"));
    // A cached block keeps its page, a finished request keeps none.
    require(cache != Cache::None || !stats.device_main_kv_occupied_pages, std::string(label) + ": pages leaked");
}
// A request paused with its state at a whole number of pages resumes from the cache with nothing to replay
// (free-cache-resume) and only borrows those pages. Its history repeats, so its first round, alone, verifies copies without a
// drafter; that round must not look for the drafter's row before it, in a page the request does not own. The other
// request's shortage pauses it a few tokens past its prompt, so the prompt's length is varied to let a pause fall there.
void copies_after_resume(const char* file) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 2;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.expert_state_off = true;
    o.context_cache.host_capacity_bytes = 1ULL << 30;
    o.fast_path_candidates = {FastPath::FreeCacheResume};
    o.speculative.ngram_draft_tokens = 4;
    o.speculative.ngram_min_match = 4;
    Engine engine = infernix::test::start_engine(o);
    const auto line = engine.tokenize_text("one two three four five six seven eight nine ten, ");
    TokenId opening = 2000; // each prompt its own, so none shares a page with another
    const auto prompt = [&](int tokens) {
        std::vector<TokenId> ids{opening++};
        for (int i = 1; i < tokens; ++i) { ids.push_back(line[i % line.size()]); }
        return ids;
    };
    std::uint64_t pauses = 0, drafts = 0;
    for (int tokens = 164; tokens <= 179; ++tokens) {
        // The second reaches the end of its fourth page while the first, a few tokens past its prompt, holds the last one.
        auto a = engine.submit(engine.prepare_tokens(prompt(tokens)), greedy(60));
        auto b = engine.submit(engine.prepare_tokens(prompt(246)), greedy(60));
        const auto first = a.wait(), second = b.wait();
        require(first.generated_token_ids.size() == 60 && second.generated_token_ids.size() == 60, "a request ended early");
        for (const auto* r : {&first, &second}) {
            if (r->scheduling.preemptions && !r->scheduling.replayed_tokens) { ++pauses; }
            drafts += r->speculative.ngram_drafted_tokens;
        }
    }
    std::printf("copies after a resume: %llu of 16 pairs paused without a replay, %llu copied drafts\n",
                static_cast<unsigned long long>(pauses), static_cast<unsigned long long>(drafts));
    require(pauses && drafts, "no request was paused and resumed without a replay");
}

// A --thinking-budget-message of more tokens than the resident prompt columns (128): its forced tokens run the exact experts in
// calls their workspace holds. The weight sets that store the recurrent input projections in 12 bits unpack one beside the
// call's whole output there, which a prompt call does not: the resident workspace was sized for the prompt's form alone.
void long_message(const char* file, Mistral5Weights weights) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 2;
    o.max_context = 4096;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(8192);
    o.kv_cache = KvCacheStorage::Int8Group64; // with the prompt route's own kernels
    o.expert_state_off = true;
    o.mistral5_weights = weights;
    for (int i = 0; i < 16; ++i) {
        o.thinking_budget_message += "I have used the time I was given and will now write the best answer I have found. ";
    }
    Engine engine = infernix::test::start_engine(o);
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Plan a three-day trip to Rome."}}});
    RequestOptions r;
    r.execution.requested_output_tokens = 400;
    r.execution.sampling.temperature = 0.0F;
    r.execution.thinking.budget = 8;
    auto beside = engine.submit(engine.prepare_tokens(engine.tokenize_text("A river crosses a bridge.")), greedy(200));
    const auto got = engine.generate(engine.prepare(input), r);
    std::printf("a control of %u tokens, %zu tokens in all\n", got.thinking.injected_tokens, got.generated_token_ids.size());
    require(got.thinking.applied && got.thinking.injected_tokens > 200, "the long control was not injected");
    require(beside.wait().generated_token_ids.size() == 200, "a request beside the long control failed");
}
} // namespace

// One case by name: pressure, copies or message; without one, all.
int main(int argc, char** argv) {
    const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (!file || !*file) { return 77; }
    const std::string_view only = argc > 1 ? argv[1] : "";
    const auto runs = [&](std::string_view name) { return only.empty() || only == name; };
    try {
        if (runs("pressure")) {
            pressure(file, "plain INT8, two lanes", KvCacheStorage::Int8Group64, 0, Cache::None, 2);
            pressure(file, "MTP 3 INT8 with prefixes, three lanes", KvCacheStorage::Int8Group64, 3, Cache::Prompts, 3);
            pressure(file, "MTP 3 INT8 with replies, three lanes", KvCacheStorage::Int8Group64, 3, Cache::Replies, 3);
            pressure(file, "MTP 1 BF16, three lanes", KvCacheStorage::BFloat16, 1, Cache::None, 3);
        }
        if (runs("copies")) { copies_after_resume(file); }
        if (runs("message")) {
            long_message(file, Mistral5Weights::Dense8);
            long_message(file, Mistral5Weights::Mixed8);
        }
        std::puts("PASS preemption and replay");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
