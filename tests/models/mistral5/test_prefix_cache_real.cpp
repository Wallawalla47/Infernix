// Real Nano prefix images. Compare complete logits after a restore
// with the same Engine run from the root, including page eviction.
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "runtime/expert_offload/prefix_pressure.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace infernix::models::mistral5::testing {
std::uint64_t snapshots_inside_calls() noexcept;
}

namespace {
using namespace infernix;

void require(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

RequestOptions request(bool reuse, unsigned outputs) {
    RequestOptions r;
    r.output.raw = true;
    r.stop.include_model_defaults = false;
    r.execution.requested_output_tokens = outputs;
    r.execution.sampling.temperature = 0.0F;
    r.execution.allow_prefix_reuse = reuse;
    return r;
}

void compare(Engine& engine, const std::vector<TokenId>& prompt, unsigned reuse) {
    auto forced = request(false, 3);
    forced.execution.constraint.steps = {{prompt[2]}, {prompt[3]}, {prompt[4]}};
    forced.execution.constraint.capture_logits = true;
    const auto root = engine.generate(engine.prepare_tokens(prompt), forced);
    require(!root.reused_prompt_tokens && root.constrained_draws.size() == 3, "cold controls");
    forced.execution.allow_prefix_reuse = true;
    const auto resumed = engine.generate(engine.prepare_tokens(prompt), forced);
    std::printf("prompt %zu reused %u expected %u, cold %.4f s, reuse %.4f s\n", prompt.size(),
                resumed.reused_prompt_tokens, reuse, root.timings.prefill_seconds, resumed.timings.prefill_seconds);
    require(resumed.reused_prompt_tokens == reuse && resumed.constrained_draws.size() == 3, "wrong prefix");
    for (int i = 0; i < 3; ++i) {
        const auto& logits = resumed.constrained_draws[i].logits;
        const auto& control = root.constrained_draws[i].logits;
        require(logits.size() == 262144 && control.size() == logits.size() &&
                !std::memcmp(logits.data(), control.data(), logits.size() * sizeof(float)), "stale restored logits");
    }
}

// The prompt fast paths on the weights that have both.
void select_prompt_paths(EngineOptions& o) {
    if (!std::getenv("INFERNIX_TEST_MISTRAL5_FAST")) { return; }
    o.fast_paths = true;
    o.dense_weights = DenseWeights::Dense8;
    o.fast_path_candidates = {FastPath::Bf16PromptMma, FastPath::Mxfp4Bf16Prompt, FastPath::Q8DualInt8};
}

void exercise(const char* file, bool mtp) {
    std::atomic<std::uint64_t> available{64ULL << 30};
    struct ResetReader {
        ~ResetReader() { runtime::paged_prefix::testing::set_ram_available({}); }
    } reset;
    runtime::paged_prefix::testing::set_ram_available([&] { return available.load(); });
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 2;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
    o.kv_cache = mtp ? KvCacheStorage::Int8Group64 : KvCacheStorage::BFloat16;
    o.context_cache.enabled = true;
    o.ram_resize = mtp;
    o.context_cache.host_capacity_bytes = 1ULL << 20;
    o.fast_paths = o.use_cuda_graph = false;
    select_prompt_paths(o);
    if (mtp) {
        o.use_cuda_graph = true;
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    require(!Engine::plan(o).fits, "one MiB cannot hold a GDP image");
    o.context_cache.host_capacity_bytes = 384ULL << 20;
    const auto plan = Engine::plan(o);
    require(plan.fits && plan.ram.host_context_bytes.value_or(0) > (350ULL << 20), "host tier planning");
    Engine engine(o);
    require(engine.options().context_cache.host_capacity_bytes == plan.ram.host_context_bytes, "host size mismatch");
    const auto sample = engine.tokenize_text("A river crosses a bridge. The nearest village is on a hill. ");
    const auto make = [&](int n, int offset) {
        std::vector<TokenId> ids;
        for (int i = 0; i < n; ++i) { ids.push_back(sample[(i + offset) % sample.size()]); }
        return ids;
    };
    auto start = make(194, 0);
    const auto inside = models::mistral5::testing::snapshots_inside_calls();
    const auto first = engine.generate(engine.prepare_tokens(start), request(true, 12));
    // Its call holds the snapshot at 193 tokens and the token behind it.
    require(models::mistral5::testing::snapshots_inside_calls() == inside + 1, "the last token ran in a call of its own");
    require(!first.reused_prompt_tokens && first.generated_token_ids.size() == 12, "initial generation");
    const auto apart = engine.generate(engine.prepare_tokens(start, false), request(true, 12));
    require(apart.generated_token_ids == first.generated_token_ids, "a snapshot inside the call changed the reply");
    const auto hit = engine.generate(engine.prepare_tokens(start), request(true, 12));
    require(hit.reused_prompt_tokens == 193 && hit.generated_token_ids == first.generated_token_ids,
            "identical prompt after generated suffix");
    if (mtp) { require(hit.speculative.rounds > 0, "restored MTP did not verify"); }
    if (mtp) {
        const auto capacity = [&] { return engine.runtime_stats().hybrid_host_capacity_bytes; };
        const auto wait_until = [&](auto ready) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (!ready(capacity())) {
                require(std::chrono::steady_clock::now() < end, "prefix RAM resize timeout");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        };
        const auto initial = capacity();
        available = 1ULL << 30;
        wait_until([&](auto n) { return n && n < initial; });
        const auto reduced = capacity();
        compare(engine, start, 193);
        available = 64ULL << 30;
        wait_until([&](auto n) { return n >= initial; });
        std::printf("PASS prefix RAM %llu -> %llu -> %llu bytes\n",
                    static_cast<unsigned long long>(initial), static_cast<unsigned long long>(reduced),
                    static_cast<unsigned long long>(capacity()));
    }
    compare(engine, start, 193);
    const auto disabled = engine.generate(engine.prepare_tokens(start, false), request(true, 1));
    require(!disabled.reused_prompt_tokens, "identity disabled");

    // The same three full pages and one partial position feed two
    // continuations. Neither may change the snapshot's tail.
    auto other = start;
    other.back() = start.back() == sample.front() ? sample.back() : sample.front();
    require(other != start, "need two continuations");
    auto a = engine.submit(engine.prepare_tokens(start), request(true, 12));
    auto b = engine.submit(engine.prepare_tokens(other), request(true, 12));
    const auto x = a.wait();
    const auto y = b.wait();
    require(x.reused_prompt_tokens == 193 && y.reused_prompt_tokens == 193 &&
            x.generated_token_ids == first.generated_token_ids, "shared path or private tail");
    require(y.generated_token_ids == engine.generate(engine.prepare_tokens(other), request(false, 12)).generated_token_ids,
            "second continuation was contaminated");

    // Cancel only after admission. The restored lane's path may
    // still be shared with the other request when it is released.
    struct Sink final : OutputSink {
        void start(GenerationStart) override {}
        void progress(PromptProgress) override {}
        void timing(GenerationTimingObservation) override {}
        void publish(OutputDelta) override {}
        void tool_call(ToolCallDelta) override {}
    } sink;
    auto keep = engine.submit(engine.prepare_tokens(start), request(true, 12));
    auto stop = engine.submit(engine.prepare_tokens(other), request(true, 128), OutputConsumerMode::Streaming);
    require(stop.await_admission(), "could not admit cancellation probe");
    require(stop.wait(&sink, CancellationView([] { return true; })).finish_reason == FinishReason::Cancelled,
            "cache cancellation");
    require(keep.wait().generated_token_ids == first.generated_token_ids, "cache cancellation damaged sibling");
    compare(engine, other, 193);

    // Change the successor of a full block. Its last draft row
    // depends on that successor. Both branches must stay restorable.
    auto fork = start;
    ++fork[64];
    compare(engine, fork, 0);
    compare(engine, fork, 193);
    compare(engine, start, 193);

    // A snapshot at a page boundary leaves all Main pages full.
    // MTP deliberately chooses one earlier to own the draft tail.
    auto boundary = make(193, 1);
    compare(engine, boundary, 0);
    compare(engine, boundary, mtp ? 191 : 192);
    // Reserve all eight pages, forcing the earlier paths to Host.
    const auto pressure = engine.generate(engine.prepare_tokens(make(490, 3)), request(false, 1));
    require(!pressure.reused_prompt_tokens, "unexpected pressure reuse");
    const auto before = engine.runtime_stats();
    compare(engine, start, 193);
    const auto stats = engine.runtime_stats();
    require(stats.hybrid_host_block_restores >= before.hybrid_host_block_restores + 3 &&
            stats.hybrid_host_image_restores > before.hybrid_host_image_restores &&
            stats.memory.device.kv_used == 0, "pressure did not restore state and full pages from host");
    require(stats.hybrid_reused_tokens && stats.memory.host.prefix && stats.memory.host.prefix_used,
            "missing prefix use counters");
    // Both lanes are busy while a third request waits. Its full blocks
    // are only on the Host and must be copied before it binds.
    (void)engine.generate(engine.prepare_tokens(make(490, 3)), request(false, 1));
    const auto idle = engine.runtime_stats();
    auto left = engine.submit(engine.prepare_tokens(make(20, 7)), request(false, 100));
    auto right = engine.submit(engine.prepare_tokens(make(20, 9)), request(false, 100));
    const auto queued = engine.submit(engine.prepare_tokens(start), request(true, 12)).wait();
    (void)left.wait();
    (void)right.wait();
    const auto ahead = engine.runtime_stats();
    std::printf("prefetched %llu blocks while queued\n",
                static_cast<unsigned long long>(ahead.hybrid_prefetched_blocks - idle.hybrid_prefetched_blocks));
    require(queued.reused_prompt_tokens == 193 && queued.generated_token_ids == first.generated_token_ids,
            "prefetched prefix changed the reply");
    require(ahead.hybrid_prefetched_blocks == idle.hybrid_prefetched_blocks + 3 &&
            ahead.hybrid_host_block_restores == idle.hybrid_host_block_restores + 3, "blocks were not copied while queued");
    // The next turn repeats the generated tokens as prompt. They were
    // decoded on another route, so a cached prefix must end before them.
    auto turn = start;
    turn.insert(turn.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    const auto question = make(40, 5);
    turn.insert(turn.end(), question.begin(), question.end());
    compare(engine, turn, 193);
    std::printf("PASS prefix, MTP=%d reused %llu host used %llu bytes\n", mtp,
                static_cast<unsigned long long>(stats.hybrid_reused_tokens),
                static_cast<unsigned long long>(stats.memory.host.prefix_used));
}
// A KV format with an exact recent-key window: the image holds only
// the window rows a resume can read. The prompt is long enough for the
// window's ring to have wrapped. Restored on the GPU, then from Host.
void exercise_window(const char* file, KvCacheStorage kv, const char* name, bool mtp) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 1;
    o.max_context = 3072;
    o.prefill_chunk = 512;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(3072);
    o.kv_cache = kv;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 768ULL << 20;
    o.fast_paths = o.use_cuda_graph = false;
    if (mtp) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    Engine engine = infernix::test::start_engine(o);
    const auto sample = engine.tokenize_text("A river crosses a bridge. The nearest village is on a hill. ");
    const auto make = [&](int n, int offset) {
        std::vector<TokenId> ids;
        for (int i = 0; i < n; ++i) { ids.push_back(sample[(i + i / 97 + offset) % sample.size()]); }
        return ids;
    };
    const auto prompt = make(2402, 0);
    compare(engine, prompt, 0);
    compare(engine, prompt, 2401);
    // A longer prompt takes the whole pool, so the path moves to Host.
    (void)engine.generate(engine.prepare_tokens(make(3000, 3)), request(false, 1));
    const auto before = engine.runtime_stats();
    compare(engine, prompt, 2401);
    const auto after = engine.runtime_stats();
    require(after.hybrid_host_image_restores > before.hybrid_host_image_restores, "the image did not come from Host");
    std::printf("PASS window prefix %s, MTP=%d\n", name, mtp);
}

// A short answer-only turn can move the prompt checkpoint. When the previous
// reply included reasoning, even a short generated suffix is worth keeping.
void exercise_short_chat(const char* file) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 1;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1536ULL << 20;
    o.fast_paths = true;
    o.dense_weights = DenseWeights::Dense8;
    o.fast_path_candidates = {FastPath::FreeCacheResume};
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 3;
    Engine engine(o);
    PromptInput chat;
    chat.messages.push_back({.role = ChatRole::User, .parts = {{.text =
        "I am looking at local food options during a four day holiday in Edinburgh next June. "
        "We are travelling by train, staying in Leith and have no car. There are four adults in the group, "
        "including one who is vegetarian. Keep every answer to one short sentence. What dish should we start with?"}}});
    const auto first = engine.generate(engine.prepare(chat), request(true, 4));
    chat.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "Try vegetarian haggis with neeps and tatties."}}});
    chat.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Where should we try it?"}}});
    const auto next = engine.generate(engine.prepare(chat), request(true, 4));
    require(next.reused_prompt_tokens == first.prompt.prompt_tokens - 1, "first chat checkpoint missed");
    chat.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "Try a pub in Leith."}},
                             .reasoning_content = "The group is staying there."});
    chat.messages.push_back({.role = ChatRole::User, .parts = {{.text = "What about a dessert?"}}});
    auto prompt = engine.prepare(chat);
    std::vector<TokenId> ids(prompt.token_ids().begin(), prompt.token_ids().end());
    const auto answer = engine.generate(std::move(prompt), request(true, 24));
    require(answer.reused_prompt_tokens == next.prompt.prompt_tokens - 1, "short chat did not advance the prompt checkpoint");
    require(answer.generated_token_ids.size() == 24, "short reply incomplete");
    ids.insert(ids.end(), answer.generated_token_ids.begin(), answer.generated_token_ids.end());
    const auto replay = engine.generate(engine.prepare_tokens(ids), request(true, 2));
    require(replay.reused_prompt_tokens == ids.size() - 1, "short reply endpoint missed");
    ids[answer.prompt.prompt_tokens + 1] = ids[answer.prompt.prompt_tokens + 1] == 42 ? 43 : 42;
    require(engine.generate(engine.prepare_tokens(ids), request(true, 2)).reused_prompt_tokens <= answer.prompt.prompt_tokens + 1,
            "edited history reused a different reply");

    PromptInput user;
    user.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Suggest three ways to prepare a quick lunch with rice and beans."}}});
    const auto original = engine.generate(engine.prepare(user), request(true, 24));
    const auto retry = engine.generate(engine.prepare(user), request(true, 4));
    require(retry.reused_prompt_tokens == original.prompt.prompt_tokens - 1, "short question lost its own checkpoint");
    user.messages.front().parts.front().text = "Suggest five ways to prepare a quick lunch with rice and beans.";
    const auto different = engine.generate(engine.prepare(user), request(true, 4));
    require(different.reused_prompt_tokens < retry.reused_prompt_tokens, "edited question reused a different checkpoint");

    user.options.tool_jsons = {
        R"({"type":"function","function":{"name":"search","description":"Find a recipe","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}})"};
    auto with_tools = request(true, 24);
    with_tools.stop.include_model_defaults = true;
    with_tools.output.raw = false;
    const auto tool_prompt = engine.generate(engine.prepare(user), with_tools);
    with_tools.execution.requested_output_tokens = 2;
    const auto same = engine.generate(engine.prepare(user), with_tools);
    require(same.reused_prompt_tokens == tool_prompt.prompt.prompt_tokens - 1, "tools boundary displaced the short question");
}

// free-cache-resume: a later turn resumes at the end of the reply it
// repeats, a paused request at its own frontier, and the reproducible
// route at neither.
void exercise_replies(const char* file, bool mtp) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 2;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(576);
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1536ULL << 20;
    o.context_cache.hybrid.tool_call_hold = std::chrono::seconds(30);
    o.fast_paths = true;
    o.dense_weights = DenseWeights::Dense8;
    o.fast_path_candidates = {FastPath::FreeCacheResume};
    if (mtp) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    Engine engine(o);
    const auto sample = engine.tokenize_text("A river crosses a bridge. The nearest village is on a hill. ");
    const auto make = [&](int n, int offset) {
        std::vector<TokenId> ids;
        for (int i = 0; i < n; ++i) { ids.push_back(sample[(i + offset) % sample.size()]); }
        return ids;
    };
    // 100 tokens end past two page boundaries and not on one.
    auto turn = make(130, 0);
    const auto first = engine.generate(engine.prepare_tokens(turn), request(true, 100));
    turn.insert(turn.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    const auto question = make(30, 5);
    turn.insert(turn.end(), question.begin(), question.end());
    const auto next = engine.generate(engine.prepare_tokens(turn), request(true, 8));
    require(first.generated_token_ids.size() == 100 && next.reused_prompt_tokens == 229, "the reply's end was not reused");
    const auto again = engine.generate(engine.prepare_tokens(turn), request(true, 8));
    require(again.generated_token_ids.size() == 8 && again.reused_prompt_tokens >= 229, "second reuse of a reply");
    // A changed reply reuses only what precedes the change.
    auto edited = turn;
    edited[200] = edited[200] == sample[0] ? sample[1] : sample[0];
    require(engine.generate(engine.prepare_tokens(edited), request(true, 2)).reused_prompt_tokens < 200,
            "an edited reply was reused");
    // Two long replies share nine pages, so one pauses. It must go on
    // from its own state: the same tokens as alone, with none replayed.
    auto left = make(200, 11), right = make(200, 23);
    const auto a = engine.generate(engine.prepare_tokens(left, false), request(false, 150)).generated_token_ids;
    const auto b = engine.generate(engine.prepare_tokens(right, false), request(false, 150)).generated_token_ids;
    const auto before = engine.runtime_stats();
    auto x = engine.submit(engine.prepare_tokens(left), request(true, 150));
    auto y = engine.submit(engine.prepare_tokens(right), request(true, 150));
    require(x.wait().generated_token_ids == a && y.wait().generated_token_ids == b, "a pause changed a reply");
    const auto after = engine.runtime_stats();
    std::printf("replies, MTP=%d: %llu pauses, %llu tokens replayed\n", mtp,
                static_cast<unsigned long long>(after.preemptions - before.preemptions),
                static_cast<unsigned long long>(after.replayed_tokens - before.replayed_tokens));
    require(after.preemptions > before.preemptions, "the pool did not force a pause");
}

// Tools and system instructions end at two shared boundaries that one expert pass may reach, and the user turn behind them
// runs in calls of its own. Those choose their arithmetic by themselves: with mxfp4-bf16-short-prompt the turn is mixed, so its
// snapshot at the prompt's last token ends a call. The logits must be those of a prompt computed without any snapshot, up to
// the sums' rounding, and the next request must resume at that token.
void exercise_pairs(const char* file, bool mtp) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 2;
    o.max_context = 8192;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(16384);
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1536ULL << 20;
    o.fast_paths = true;
    o.dense_weights = DenseWeights::Dense8;
    o.fast_path_candidates = {FastPath::Mxfp4Bf16ShortPrompt};
    if (mtp) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 3;
    }
    Engine engine(o);
    const auto words = [](const char* line, int lines) {
        std::string text;
        for (int i = 0; i < lines; ++i) { text += line + std::to_string(i * 37 % 1009) + ". "; }
        return text;
    };
    PromptInput chat;
    chat.options.tool_jsons = {R"({"type":"function","function":{"name":"search","description":")" +
                               words("Searches the archive shelf numbered ", 200) +
                               R"(","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}})"};
    chat.messages.push_back({.role = ChatRole::System, .parts = {{.text = words("Keep to the rule filed under number ", 200)}}});
    chat.messages.push_back({.role = ChatRole::User, .parts = {{.text = words("The parcel weighs in kilograms ", 50) +
                                                                        "What is the capital of France?"}}});
    const auto prompt = engine.prepare(chat);
    const std::vector<TokenId> ids(prompt.token_ids().begin(), prompt.token_ids().end());
    const auto run = [&](bool reuse) {
        auto forced = request(reuse, 3);
        forced.tool_choice.constraints = ToolConstraintMode::Automatic; // the grammar of a tool turn takes no raw output
        forced.execution.constraint.steps = {{ids[2]}, {ids[3]}, {ids[4]}};
        forced.execution.constraint.capture_logits = true;
        return engine.generate(engine.prepare(chat), forced);
    };
    const auto cold = run(false), first = run(true), resumed = run(true);
    require(!cold.reused_prompt_tokens && !first.reused_prompt_tokens, "cold prompts");
    double worst = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& a = cold.constrained_draws[i].logits;
        for (const auto* other : {&first, &resumed}) {
            const auto& b = other->constrained_draws[i].logits;
            require(a.size() == b.size() && !a.empty(), "captured logits");
            double sum = 0.0;
            for (std::size_t t = 0; t < a.size(); ++t) { sum += std::pow(static_cast<double>(a[t]) - b[t], 2); }
            worst = std::max(worst, std::sqrt(sum / static_cast<double>(a.size())));
        }
    }
    std::printf("pairs, MTP=%d: %zu tokens, resumed at %u, logits within %.4f rms\n", mtp, ids.size(), resumed.reused_prompt_tokens, worst);
    require(ids.size() > 3000, "the prompt is too short for a pair");
    require(resumed.reused_prompt_tokens + 2 >= ids.size(), "the prompt's last snapshot was lost");
    // 0.42 measured: the cold prompt takes the mixed sums in every call, a pair the BF16 ones. A turn that took its pair's sums
    // gave 3.2, and the next request found no snapshot.
    require(worst < 1.0, "a snapshot behind a pair changed the prompt's state");
}

void verify_trace(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    const auto read = [&](auto& buffer) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(buffer.front()));
        require(input.good(), "truncated expert trace");
    };
    std::array<unsigned, 16> header;
    read(header);
    require(!std::memcmp(header.data(), "NRTRACE1", 8) && header[2] == 4 && header[3] > 0 &&
            header[4] == 512 && header[5] == 10 && header[6] && header[7] == 128 &&
            header[8] == 1 && header[9] == 2 && header[10] == 1 && header[12] == 128,
            "expert trace setup");
    unsigned committed = 0, verify = 0, prompt = 0;
    while (input.peek() != EOF) {
        std::array<unsigned, 8> r;
        read(r);
        require(r[0] <= 3 && r[1] <= header[7] && r[1] && r[2] == 1 && r[3] == r[1] &&
                r[7] == header[6], "trace round shape");
        std::array<int, 1> lanes;
        read(lanes);
        require(lanes[0] == 0, "trace physical lane");
        std::vector<unsigned char> live((r[1] + 3) / 4 * 4);
        read(live);
        const auto kept = static_cast<unsigned>(std::count(live.begin(), live.end(), 1));
        require(kept == r[4] && kept && kept <= r[1] && std::is_sorted(live.rbegin(), live.rend()),
                "trace accepted prefix");
        committed += kept;
        if (r[0] == 0) {
            require(r[6] == prompt && r[5] == std::min(10U, r[1]), "trace prompt frontier");
            prompt += kept;
        }
        if (r[0] == 3) {
            // A round with one draft; its promotions a bank are one for each token it took (at most four).
            require(r[1] == 2 && r[5] == std::min(4U, r[4]), "trace K1 width");
            ++verify;
        }
        std::vector<int> routes(header[3] * header[5] * r[1]);
        read(routes);
        for (std::size_t i = 0; i < routes.size(); i += 10) {
            auto begin = routes.begin() + i;
            std::sort(begin, begin + 10);
            require(*begin >= 0 && begin[9] < 512 && std::adjacent_find(begin, begin + 10) == begin + 10,
                    "expert trace must contain ten distinct IDs");
        }
    }
    require(prompt == 390 && committed == 390 + 17 && verify, "expert trace coverage");
    std::printf("PASS expert trace %u prompt, %u committed, %u verify rounds\n", prompt, committed, verify);
}

void restart(const char* file) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("infernix-m5-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(dir), "test cache directory in use");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ignored; fs::remove_all(dir, ignored); }
    } cleanup{dir};

    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 1;
    o.max_context = 512;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.prefill_chunk = 128;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.dense_weights = DenseWeights::Dense8;
    o.context_cache.host_capacity_bytes = 128ULL << 20;
    auto& saved = o.context_cache.hybrid;
    saved.persistent_file = dir / "prefix.cache";
    saved.persistent_identity = "infernix_mistral5_prefix_cache_real_test";
    o.fast_paths = o.use_cuda_graph = false;
    select_prompt_paths(o);
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 1;
    o.expert_state_path = dir / "expert.state";
    o.route_trace_path = dir / "rounds.bin";
    for (const auto& collision : {o.artifact_path, o.expert_state_path, saved.persistent_file}) {
        auto conflict = o;
        conflict.route_trace_path = collision;
        bool refused = false;
        try { (void)Engine::plan(conflict); }
        catch (const std::invalid_argument& e) {
            const std::string_view reason = e.what();
            refused = reason.find("overlaps a model part") != std::string_view::npos ||
                      reason.find("must be distinct") != std::string_view::npos;
        }
        require(refused, "trace could overwrite input or sidecar");
    }
    require(!fs::exists(o.route_trace_path) && !fs::exists(o.expert_state_path), "plan produced files");
    std::vector<TokenId> ids, expected;
    {
        Engine engine = infernix::test::start_engine(o);
        require(!engine.load_summary().prefix_cache.restored, "unexpected startup state");
        const auto sample = engine.tokenize_text("Base case for the proof by induction. ");
        for (int i = 0; i < 390; ++i) { ids.push_back(sample[i % sample.size()]); }
        const auto first = engine.generate(engine.prepare_tokens(ids), request(true, 18));
        require(first.expert_cache && first.expert_cache->hits > 0, "missing warm cache telemetry");
        expected = first.generated_token_ids;
        verify_trace(o.route_trace_path);
        engine.stop();
    }
    verify_trace(o.route_trace_path);
    o.route_trace_path.clear();
    require(fs::exists(saved.persistent_file) && fs::file_size(o.expert_state_path) > 16, "missing shutdown files");
    const std::vector<TokenId> probe(ids.begin(), ids.begin() + 128);
    std::uint64_t probe_hits = 0;
    const auto first_call_hits = [&](Engine& engine, bool seeded) {
        // A single prefill call has no earlier round from which it
        // could have landed a record. Every hit must come from startup.
        const auto result = engine.generate(engine.prepare_tokens(probe), request(false, 1));
        require(!result.reused_prompt_tokens && result.expert_cache && result.expert_cache->routed &&
                (result.expert_cache->hits != 0) == seeded, "expert seed or stale-state rejection");
        std::printf("expert first call seeded=%d, hits %llu/%llu\n", seeded,
                    static_cast<unsigned long long>(result.expert_cache->hits),
                    static_cast<unsigned long long>(result.expert_cache->routed));
        probe_hits = result.expert_cache->hits;
        return result.generated_token_ids;
    };
    std::vector<TokenId> warm_probe;
    std::uint64_t saved_hits = 0;
    {
        Engine engine = infernix::test::start_engine(o);
        const auto restored = engine.load_summary().prefix_cache;
        require(restored.restored && restored.snapshots && restored.blocks >= 6, "missing persisted path");
        warm_probe = first_call_hits(engine, true);
        saved_hits = probe_hits;
        const auto warm = engine.generate(engine.prepare_tokens(ids), request(false, 18));
        require(warm.generated_token_ids == expected && !warm.reused_prompt_tokens && warm.expert_cache &&
                warm.expert_cache->hits > 0, "warm experts changed generation");
        const auto hit = engine.generate(engine.prepare_tokens(ids), request(true, 18));
        require(hit.generated_token_ids == expected && hit.reused_prompt_tokens == 389 &&
                hit.speculative.rounds, "persisted MTP continuation");
        compare(engine, ids, 389);
        engine.stop();
    }
    // Change only the saved expert identity. An explicit off switch
    // must leave it untouched. The subsequent start must reject it.
    {
        std::fstream state(o.expert_state_path, std::ios::in | std::ios::out | std::ios::binary);
        state.seekp(16);
        state.put('!');
        state.close();
        require(state.good(), "could not mutate expert identity");
    }
    const auto stamp = fs::last_write_time(o.expert_state_path);
    o.expert_state_off = true;
    // Identical page geometry and artifact. A change of selected weights
    // invalidates both the carried hidden vector and the whole trunk.
    // So does another prompt route on the same weights.
    const auto original = o;
    if (o.fast_path_candidates.empty()) { o.dense_weights = DenseWeights::Mixed8; }
    else {
        o.fast_path_candidates.clear();
        o.fast_paths = false;
    }
    {
        Engine engine = infernix::test::start_engine(o);
        const auto rejected = engine.load_summary().prefix_cache;
        (void)first_call_hits(engine, false);
        require(rejected.attempted && !rejected.restored && !rejected.message.empty(), "weight or route mismatch accepted");
        compare(engine, ids, 0);
        std::printf("PASS prefix restart, incompatible state refused (%s)\n", rejected.message.c_str());
    }

    require(fs::last_write_time(o.expert_state_path) == stamp, "--expert-state off wrote a file");
    o.expert_state_off = false;
    // Two host images fit, four do not. Different first tokens rule
    // out borrowing a shorter common prefix or deduplicating the path.
    saved.persistent_file.clear();
    o.dense_weights = original.dense_weights;
    o.fast_paths = original.fast_paths;
    o.fast_path_candidates = original.fast_path_candidates;
    o.context_cache.host_capacity_bytes = 68ULL << 20;
    o.context_cache.ssd_directory = dir;
    o.context_cache.ssd_capacity_bytes = 512ULL << 20;
    o.context_cache.ssd_write_bytes_per_hour = ContextCacheOptions::kSsdWritesUnlimited;
    Engine engine = infernix::test::start_engine(o);
    require(first_call_hits(engine, true) == warm_probe && probe_hits < saved_hits,
            "expected a calibrated fallback after rejecting the saved identity");
    for (int i = 0; i < 4; ++i) {
        auto distinct = ids;
        distinct.front() = ids.front() + i;
        const auto fresh = engine.generate(engine.prepare_tokens(distinct), request(true, 4));
        require(!fresh.reused_prompt_tokens, "different first token hit");
    }
    const auto before = engine.runtime_stats();
    compare(engine, ids, 389);
    const auto after = engine.runtime_stats();
    std::printf("SSD images %llu written %llu read %llu promotions %llu failures %llu\n",
                static_cast<unsigned long long>(after.hybrid_ssd_image_writes),
                static_cast<unsigned long long>(after.hybrid_ssd_write_bytes),
                static_cast<unsigned long long>(after.hybrid_ssd_read_bytes),
                static_cast<unsigned long long>(after.hybrid_ssd_promotions),
                static_cast<unsigned long long>(after.hybrid_ssd_failures));
    require(after.hybrid_ssd_promotions > before.hybrid_ssd_promotions && !after.hybrid_ssd_failures &&
            after.hybrid_ssd_read_bytes && after.hybrid_ssd_write_bytes, "SSD promotion missing or failed");
}
} // namespace

int main(int argc, char** argv) {
    const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (!file || !*file) { return 77; }
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--replies") {
            exercise_short_chat(file);
            exercise_replies(file, true);
            exercise_replies(file, false);
            std::puts("PASS replies and pauses resumed from generated state");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--window") {
            for (const bool mtp : {false, true}) {
                exercise_window(file, KvCacheStorage::Q4KeyVq2Value, "k4v2", mtp);
                exercise_window(file, KvCacheStorage::Nvfp4Group16, "nvfp4", mtp);
                exercise_window(file, KvCacheStorage::Fp8KeyNvfp4Value, "k8v4", mtp);
            }
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--pairs") {
            exercise_pairs(file, false);
            exercise_pairs(file, true);
            return 0;
        }
        exercise(file, false);
        exercise(file, true);
        restart(file);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
