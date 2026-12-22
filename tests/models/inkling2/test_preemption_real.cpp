// Inkling 2's shared KV pool through the public Engine on a real artifact: requests that together outgrow the pool
// (--kv-capacity of one request's context) pause and resume, and every request's tokens equal its tokens alone in an
// Engine whose pool holds every lane (no pause). A pause publishes the lane's state at its frontier (a decode-route key
// past the prompt's full blocks), so a resume restores it or replays the rest exactly: the prompt route below the
// prompt's end, decode-route calls past it.
// 1. Greedy, plain decoding, C = 2 (two long prompts, long replies): preemptions happen, the tokens equal solo.
// 2. The same under DSpark (--spec auto with the bundled drafter) and under --kv-dtype int8.
// 3. Sampled (temperature 1, a seed each) at C = 3, and with a presence penalty (the resume rebuilds the counts).
// 4. Without the prefix cache, a paused request replays its whole ledger (replayed tokens): plain BF16, DSpark with
//    INT8 KV, and --a8-activations.
// 5. A 2,600-token prompt prefilled in 512-token chunks beside a reply: it binds with its first chunk and its later chunks
//    outgrow the pool (a pause beside or inside a prompt; a fresh request that cannot bind waits instead of pausing).
// 6. At scale: a 32,768-token pool, two 12,000-token prompts with 6,000-token replies under DSpark and INT8 KV.
// 7. The owner's launcher configuration (2026-11-25: 240,000 tokens, four lanes, INT8 KV, vision offloaded, embedding on
//    the host, DSpark with --lm-head-draft) plans and starts, and serves a request.
// 8. Two requests cancelled once one is paused (the paused one never resumes), then a third request: the Program keeps
//    no capture result after it (testing::known_captures), so neither a cancelled pause's captures nor a released
//    lane's last capture, landing after its release, stays behind.
// 9. Trees (opt-in): n-gram copies with --ngram-tree-nodes 16 (and the DFlash2 trees when the companion drafts), every
//    tree taken and every third wide copy's first draft rejected, so side paths win: a request runs its tree rounds alone
//    while the other is paused, and again once resumed (its new binding syncs the shadow lanes whole; a stale shadow
//    would show as a side path's wrong tokens). With the prefix cache, and without it (the resume replays its ledger).
// 10. A --thinking-budget-message of more tokens than one call takes of a lane (16): the budget closes, the Engine goes on,
//    and the reply beside another request is the one it gets alone.
// Reported: preemptions, snapshot restores, replays, replayed tokens and the time paused per case.
//
//   INFERNIX_INKLING2_ARTIFACT   an artifact converted with the inkling2_mini recipe (with its DSpark drafter and the
//                                vision tower)
//   INFERNIX_INKLING2_NO_OWNER_CONFIG / INFERNIX_INKLING2_NO_SCALE_CASE  skip 7 / 6
//   INFERNIX_INKLING2_ONLY_CANCEL_CASE / INFERNIX_INKLING2_ONLY_CONTROL_CASE  run 8 / 10 alone

#include "real_test_env.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/inkling2/drafter_choice.h"
#include "models/inkling2/program/test_taps.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// One configuration of the Engine pair (the reference, whose pool holds every lane, and the pressured one).
struct Setup {
    std::uint32_t context = 4096;
    bool dspark           = false;
    infernix::KvCacheStorage kv = infernix::KvCacheStorage::BFloat16;
    bool cache            = true;
    std::uint32_t chunk   = 0; // the default
    bool a8               = false;
    bool trees            = false; // n-gram copies and trees (and DFlash2 trees with the companion)
};

infernix::EngineOptions options_for(const std::filesystem::path& artifact, std::uint32_t lanes, std::uint32_t pool_tokens,
                                    const Setup& setup) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = setup.context;
    options.max_concurrency      = lanes;
    options.max_pending_requests = 16;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(pool_tokens);
    options.kv_cache             = setup.kv;
    options.prefill_chunk        = setup.chunk;
    options.a8_activations       = setup.a8;
    options.context_cache.enabled             = setup.cache;
    options.context_cache.host_capacity_bytes = setup.cache ? std::size_t{8} << 30U : 0U;
    options.speculative.backend = infernix::SpeculativeBackend::None;
    if (setup.dspark) { infernix::test::inkling2::use_drafter(options.speculative); } // DSpark or the DFlash2 companion
    options.speculative.draft_tokens      = 7;
    options.speculative.draft_tokens_auto = true;
    if (setup.trees) {
        options.speculative.ngram_draft_tokens = 15;
        options.speculative.ngram_min_match    = 4;
        options.speculative.ngram_tree_nodes   = 16;
        options.speculative.draft_tree_paths   = 3;
        if (setup.dspark && infernix::test::inkling2::dflash2_drafter()) { options.speculative.draft_tree_nodes[0] = 16; }
    }
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::cerr << "[engine " << static_cast<int>(d.level) << "] " << d.message << '\n'; }
    };
    return options;
}

infernix::RequestOptions greedy(std::uint32_t tokens) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    return options;
}

infernix::RequestOptions sampled(std::uint32_t tokens, unsigned long long seed, float presence = 0.0F) {
    infernix::RequestOptions options = greedy(tokens);
    options.execution.sampling.temperature      = 1.0F;
    options.execution.sampling.top_k            = 20;
    options.execution.sampling.top_p            = 1.0F;
    options.execution.sampling.seed             = seed;
    options.execution.sampling.presence_penalty = presence;
    return options;
}

// A prompt of `count` raw-text ids: numbered sentences whose wording depends on `variant`.
Tokens prompt(const infernix::Engine& engine, std::size_t count, int variant) {
    static const char* const subjects[] = {"lighthouse", "orchard", "compiler", "river", "archive", "observatory"};
    static const char* const verbs[]    = {"records", "guards", "measures", "translates", "repairs", "counts"};
    std::string text = "Read the notes below, then write a long, careful summary of every item in order.\n";
    for (int i = 0; text.size() < count * 12; ++i) {
        text += "Note " + std::to_string(i) + ": the " + subjects[(i + variant) % 6] + " " + verbs[(i * 7 + variant) % 6] +
                " item " + std::to_string((i * 31 + variant * 17) % 97) + " before " + std::to_string(i % 24) + ":00.\n";
    }
    Tokens ids = engine.tokenize_text(text);
    require(ids.size() >= count, "the prompt's text encodes to at least " + std::to_string(count) + " ids");
    ids.resize(count);
    return ids;
}

struct Job {
    Tokens prompt;
    infernix::RequestOptions options;
};

struct Totals {
    std::uint64_t preemptions = 0, snapshot_restores = 0, replay_restores = 0, replayed_tokens = 0, paused_ns = 0;
};

std::vector<Tokens> solo(infernix::Engine& engine, const std::vector<Job>& jobs) {
    std::vector<Tokens> out;
    for (const Job& job : jobs) {
        const auto result = engine.generate(engine.prepare_tokens(job.prompt), job.options);
        require(result.scheduling.preemptions == 0, "a solo request was paused");
        out.push_back(result.generated_token_ids);
    }
    return out;
}

Totals together(infernix::Engine& engine, const std::vector<Job>& jobs, const std::vector<Tokens>& reference,
                const std::string& label) {
    std::vector<infernix::GenerationHandle> handles;
    for (const Job& job : jobs) { handles.push_back(engine.submit(engine.prepare_tokens(job.prompt), job.options)); }
    Totals totals;
    for (std::size_t i = 0; i < handles.size(); ++i) {
        const auto result = handles[i].wait();
        const Tokens& got = result.generated_token_ids;
        std::size_t at    = 0;
        while (at < got.size() && at < reference[i].size() && got[at] == reference[i][at]) { ++at; }
        require(!got.empty() && got == reference[i], label + ", request " + std::to_string(i) + ": tokens differ at " +
                                                         std::to_string(at) + " of " + std::to_string(reference[i].size()));
        require(result.prompt.prompt_tokens == jobs[i].prompt.size(), label + ": the prompt's usage changed");
        totals.preemptions += result.scheduling.preemptions;
        totals.snapshot_restores += result.scheduling.snapshot_restores;
        totals.replay_restores += result.scheduling.replay_restores;
        totals.replayed_tokens += result.scheduling.replayed_tokens;
        totals.paused_ns += result.scheduling.paused_ns;
    }
    std::cout << label << ": " << jobs.size() << " requests' tokens equal solo; preemptions " << totals.preemptions
              << ", snapshot restores " << totals.snapshot_restores << ", replays " << totals.replay_restores
              << ", replayed tokens " << totals.replayed_tokens << ", paused " << totals.paused_ns / 1000000 << " ms\n";
    return totals;
}

// Runs `jobs` alone in an Engine whose pool holds every lane, then together in one whose pool holds one context.
Totals pressure(const std::filesystem::path& artifact, const std::vector<Job>& jobs, const std::string& label,
                const Setup& setup) {
    const auto lanes = static_cast<std::uint32_t>(jobs.size());
    std::vector<Tokens> reference;
    {
        infernix::Engine engine = infernix::test::start_engine(options_for(artifact, lanes, lanes * setup.context, setup));
        reference = solo(engine, jobs);
    }
    infernix::Engine engine = infernix::test::start_engine(options_for(artifact, lanes, setup.context, setup));
    const Totals totals = together(engine, jobs, reference, label);
    require(totals.preemptions != 0, label + ": the requests never outgrew the pool (no preemption)");
    return totals;
}

// Case 9: `pressure` with every tree taken and forced side wins; the pressured Engine must run tree rounds that a side
// path wins (the reference Engine's own rounds are left out).
void trees_under_pressure(const std::filesystem::path& artifact, const std::vector<Job>& jobs, const std::string& label,
                          Setup setup) {
    namespace testing = infernix::models::inkling2::testing;
    setup.trees       = true;
    testing::set_tree_policy(testing::TreePolicy::Always);
    testing::set_copy_everything(true, 3);
    const auto lanes = static_cast<std::uint32_t>(jobs.size());
    std::vector<Tokens> reference;
    {
        infernix::Engine engine = infernix::test::start_engine(options_for(artifact, lanes, lanes * setup.context, setup));
        reference = solo(engine, jobs);
    }
    const testing::TreeRounds before = testing::tree_rounds();
    Totals totals;
    {
        infernix::Engine engine = infernix::test::start_engine(options_for(artifact, lanes, setup.context, setup));
        totals = together(engine, jobs, reference, label);
    }
    const testing::TreeRounds after = testing::tree_rounds();
    testing::set_copy_everything(false);
    testing::set_tree_policy(testing::TreePolicy::Cost);
    std::cout << label << ": tree rounds " << after.rounds - before.rounds << ", " << after.side_wins - before.side_wins
              << " won by a side path; shadow syncs " << after.syncs - before.syncs << " ("
              << after.full_syncs - before.full_syncs << " whole)\n";
    require(totals.preemptions != 0, label + ": the requests never outgrew the pool (no preemption)");
    require(after.rounds > before.rounds, label + ": no tree round");
    require(after.side_wins > before.side_wins, label + ": no side path won (promotion not exercised)");
}

void cancelled_while_paused(const std::filesystem::path& artifact, const std::vector<Job>& jobs) {
    const Setup setup;
    infernix::Engine engine = infernix::test::start_engine(options_for(artifact, 2, setup.context, setup));
    std::atomic<bool> cancel{false};
    const infernix::CancellationView cancellation([&cancel] { return cancel.load(); });
    std::array<std::string, 2> outcomes;
    std::vector<std::thread> clients;
    for (std::size_t i = 0; i < 2; ++i) {
        auto handle = std::make_shared<infernix::GenerationHandle>(
            engine.submit(engine.prepare_tokens(jobs[i].prompt), jobs[i].options));
        clients.emplace_back([handle, i, &outcomes, cancellation] {
            try {
                const auto result = handle->wait(nullptr, cancellation);
                outcomes[i]       = std::to_string(result.generated_token_ids.size()) + " tokens, finish " +
                              std::to_string(static_cast<int>(result.finish_reason));
            } catch (const std::exception& error) { outcomes[i] = std::string("error: ") + error.what(); }
        });
    }
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    while (engine.runtime_stats().paused_requests == 0 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool paused = engine.runtime_stats().paused_requests != 0;
    cancel.store(true);
    for (std::thread& client : clients) { client.join(); }
    std::cout << "cancelled while paused: client 0 " << outcomes[0] << "; client 1 " << outcomes[1] << '\n';
    require(paused, "cancelled while paused: no request was paused");
    // A third request binds (which forgets what the cancelled pause kept) and releases.
    const auto third = engine.generate(engine.prepare_tokens(prompt(engine, 300, 12)), greedy(32));
    require(third.generated_token_ids.size() == 32, "cancelled while paused: the third request did not complete");
    const std::uint64_t kept = infernix::models::inkling2::testing::known_captures();
    std::cout << "cancelled while paused: capture results kept once idle " << kept << '\n';
    require(kept == 0, "cancelled while paused: the Program kept " + std::to_string(kept) + " capture results once idle");
}

void owner_configuration(const std::filesystem::path& artifact) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = 240000;
    options.max_concurrency      = 4;
    options.max_pending_requests = 16;
    options.kv_cache             = infernix::KvCacheStorage::Int8Group64;
    options.kv_capacity          = infernix::KvCapacityPolicy::automatic();
    options.vram_headroom_bytes  = std::uint64_t{128} << 20U;
    options.vram_past_budget     = true;
    options.embedding_host       = true;
    options.enable_vision        = true;
    options.vision_offload       = infernix::VisionOffload::On;
    options.speculative.backend_auto      = true;
    options.speculative.draft_tokens_auto = true;
    options.speculative.proposal_head     = infernix::ProposalHead::Optimized;
    // The model the host kept is freed first: Engine::plan reads the free memory as a start does.
    infernix::test::engine_host().release();
    const infernix::EnginePlan plan = infernix::Engine::plan(options);
    std::cout << "owner configuration: plan " << (plan.fits ? "fits" : "refused: " + plan.error) << ", KV pool "
              << plan.vram.kv_tokens << " tokens, " << (plan.vram.left_bytes >> 20U) << " MiB left\n";
    require(plan.fits && plan.vram.kv_tokens >= 240000, "owner configuration: the plan does not fit one 240,000-token context");
    infernix::Engine engine = infernix::test::start_engine(options);
    const auto result = engine.generate(engine.prepare_tokens(prompt(engine, 200, 9)), greedy(32));
    require(result.generated_token_ids.size() == 32, "owner configuration: the request did not complete");
    std::cout << "owner configuration: started and served a request\n";
}

void long_control(const std::filesystem::path& artifact) {
    const auto chat = [](const std::string& text) {
        infernix::PromptInput input;
        infernix::ChatMessage user;
        user.role = infernix::ChatRole::User;
        user.parts.push_back({.text = text});
        input.messages.push_back(std::move(user));
        input.options.reasoning_effort = infernix::ReasoningEffort::Low;
        return input;
    };
    infernix::EngineOptions options   = options_for(artifact, 2, 8192, {});
    options.thinking_budget_message = "I have used the time I was given for thinking about this question. I will stop here, "
                                      "take the best of what I have found so far, and write the answer for the reader now.";
    infernix::Engine engine       = infernix::test::start_engine(options);
    infernix::RequestOptions turn = greedy(160);
    turn.output.raw                = false; // a budget counts the reasoning channel
    turn.execution.thinking.budget = 6;
    const auto question = chat("Plan a three-day trip to Rome.");
    const auto alone    = engine.generate(engine.prepare(question), turn);
    std::cout << "a control of " << alone.thinking.injected_tokens << " tokens, then " << alone.generated_token_ids.size()
              << " in all\n";
    require(alone.thinking.applied && alone.thinking.injected_tokens > 2 * 16, "the long control was not injected");
    auto beside = engine.submit(engine.prepare(chat("What is 2 + 2? Answer briefly.")), greedy(120));
    auto again  = engine.submit(engine.prepare(question), turn);
    require(again.wait().generated_token_ids == alone.generated_token_ids, "a long control beside another request changed the reply");
    (void)beside.wait();
}

} // namespace

int main() {
    const char* artifact = ::infernix::test::test_env("INFERNIX_INKLING2_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "skip: set INFERNIX_INKLING2_ARTIFACT\n";
        return 77;
    }
    try {
        long_control(artifact);
        if (::infernix::test::test_env("INFERNIX_INKLING2_ONLY_CONTROL_CASE") != nullptr) {
            std::cout << "PASS (case 10 only)\n";
            return 0;
        }
        std::vector<Job> two, three, penalised, prompts, long_two;
        {
            Setup probe;
            probe.cache = false;
            infernix::Engine engine = infernix::test::start_engine(options_for(artifact, 1, probe.context, probe));
            // 1,500-token prompts and 900-token replies: two lanes hold ~4,800 positions of a 4,096-token pool.
            two   = {{prompt(engine, 1500, 0), greedy(900)}, {prompt(engine, 1500, 1), greedy(900)}};
            three = {{prompt(engine, 1100, 2), sampled(700, 7001)},
                     {prompt(engine, 1100, 3), sampled(700, 7002)},
                     {prompt(engine, 1100, 4), sampled(700, 7003)}};
            penalised = {{prompt(engine, 1500, 5), sampled(900, 7101, 0.5F)}, {prompt(engine, 1500, 6), sampled(900, 7102, 0.5F)}};
            // A reply beside a prompt prefilled in 512-token chunks: the second binds with its first chunk, and its later
            // chunks outgrow the pool beside the first request's reply (a fresh request that cannot bind waits instead).
            prompts  = {{prompt(engine, 1500, 7), greedy(900)}, {prompt(engine, 2600, 8), greedy(100)}};
            long_two = {{prompt(engine, 12000, 10), greedy(6000)}, {prompt(engine, 12000, 11), greedy(6000)}};
        }
        using KV = infernix::KvCacheStorage;
        cancelled_while_paused(artifact, two);
        if (::infernix::test::test_env("INFERNIX_INKLING2_ONLY_CANCEL_CASE") != nullptr) {
            std::cout << "PASS (case 8 only)\n";
            return 0;
        }
        pressure(artifact, two, "greedy, plain, C = 2", {});
        pressure(artifact, two, "greedy, DSpark, C = 2", {.dspark = true});
        pressure(artifact, two, "greedy, plain, --kv-dtype int8", {.kv = KV::Int8Group64});
        pressure(artifact, three, "sampled, DSpark, C = 3", {.dspark = true});
        pressure(artifact, penalised, "sampled with a presence penalty, C = 2", {});
        for (const auto& [label, setup] : std::vector<std::pair<std::string, Setup>>{
                 {"greedy, plain, no prefix cache", {.cache = false}},
                 {"greedy, DSpark, --kv-dtype int8, no prefix cache", {.dspark = true, .kv = KV::Int8Group64, .cache = false}},
                 {"greedy, plain, --a8-activations, no prefix cache", {.cache = false, .a8 = true}}}) {
            const Totals uncached = pressure(artifact, two, label, setup);
            require(uncached.replayed_tokens != 0, label + ": a resume without the prefix cache replays its ledger");
        }
        pressure(artifact, prompts, "a prompt prefilling in 512-token chunks beside a reply", {.chunk = 512});
        trees_under_pressure(artifact, two, "greedy, copies alone, n-gram trees", {});
        trees_under_pressure(artifact, two, "greedy, drafter, trees, --kv-dtype int8, no prefix cache",
                             {.dspark = true, .kv = KV::Int8Group64, .cache = false});
        if (::infernix::test::test_env("INFERNIX_INKLING2_NO_SCALE_CASE") == nullptr) {
            pressure(artifact, long_two, "at scale: 32,768-token pool, DSpark, --kv-dtype int8",
                     {.context = 32768, .dspark = true, .kv = KV::Int8Group64});
        }
        if (::infernix::test::test_env("INFERNIX_INKLING2_NO_OWNER_CONFIG") == nullptr) { owner_configuration(artifact); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
