// Qwen4 /v1/decide primitives and hybrid-cache admission on the real artifact. Skips unless
// INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact (INFERNIX_QWEN4_NGRAM: its n-gram volume, default
// <artifact>.ngram). One Engine per drafter mode serves every scenario (the model loads once per mode):
//
//   readout      A prompt's readout names its greedy first token and 15 others: the top token is the
//                one generated, no named token outscores it, and a resumed prompt reads what its cold
//                run reads (within rounding: their prefill calls differ; with expert-a4-residual or its
//                narrow form alone or --a8-activations' two A4 terms (Qwen4-35B-A3B Dense8's default), whose expert
//                arithmetic depends on an expert's column count, or
//                ggml-bf16-prefill, whose arithmetic depends on how the calls are cut and walked, within
//                those paths' measured drift, which can reorder near-tied top candidates). With
//                INFERNIX_DECIDE_DUMP=DIR the prompt ids and readout are written there for the FP64
//                oracle of the gate, which log-softmaxes the forward test's FP32 logits of the same
//                prompt rounded to BF16.
//   forced       One-token steps force their tokens; each draw reports probability 1.
//   chain        Steps {other, greedy}: the constrained greedy output equals the unconstrained one,
//                and each draw renormalizes over its step (with MTP: through draft verification).
//   cross        A step of two tokens the model does not prefer: the draw's probabilities and mass
//                equal what a readout of the same two tokens implies.
//   coalesce     (plain) Two requests submitted together share a 1,024-token prefix nothing has
//                cached: the second waits for the first's snapshot at the divergence, resumes from
//                it, and generates what an uncached run generates (same call boundaries). The first
//                ends one token past the divergence, a call no layer walk joins. And two chats with
//                one system prompt, whose end lies inside the first one's layer walk.
//   prefetch     (plain) While both lanes decode, the waiting head's Host-only blocks are copied to
//                the Device; it then resumes at its tap and generates what an uncached run does.
//
//   infernix_qwen4_decide_real_test [--mtp] [--plain]   (default: both modes)

#include "real_test_env.h"
#include "real_family.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kChunk = 512;

std::vector<infernix::TokenId> synthetic_tokens(std::size_t count, std::uint32_t seed) {
    std::vector<infernix::TokenId> tokens;
    tokens.reserve(count);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        tokens.push_back(static_cast<infernix::TokenId>(1000U + (state >> 8U) % 30000U));
    }
    return tokens;
}

std::vector<infernix::TokenId> concat(std::vector<infernix::TokenId> a, const std::vector<infernix::TokenId>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

infernix::RequestOptions greedy(std::uint32_t outputs, bool reuse) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

// `count` distinct tokens of the synthetic range, none of them in `avoid`.
std::vector<infernix::TokenId> others(std::size_t count, const std::vector<infernix::TokenId>& avoid, std::uint32_t seed) {
    std::vector<infernix::TokenId> out;
    for (const infernix::TokenId t : synthetic_tokens(4 * count + 16, seed)) {
        if (out.size() == count) { break; }
        if (std::find(avoid.begin(), avoid.end(), t) == avoid.end() && std::find(out.begin(), out.end(), t) == out.end()) {
            out.push_back(t);
        }
    }
    return out;
}

infernix::EngineOptions base_options(const char* artifact, const char* ngram, bool mtp) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.max_context          = 4096;
    // 72 pages (+ copy-on-write pages): a 3,900-token pressure prompt evicts nearly every block.
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(4608);
    options.prefill_chunk        = kChunk;
    options.kv_cache             = infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.context_cache.host_capacity_bytes = 2ULL << 30;
    if (mtp) {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    return options;
}

infernix::GenerationResult run(infernix::Engine& engine, const std::vector<infernix::TokenId>& prompt,
                             const infernix::RequestOptions& options) {
    return engine.generate(engine.prepare_tokens(prompt), options);
}

int readout(infernix::Engine& engine, bool dump, std::size_t suffix) {
    int failures = 0;
    const std::vector<infernix::TokenId> prompt = synthetic_tokens(700, 11);
    const auto cold = run(engine, prompt, greedy(1, false));
    std::vector<infernix::TokenId> named = {cold.generated_token_ids.at(0)};
    for (const infernix::TokenId t : others(15, named, 12)) { named.push_back(t); }
    infernix::RequestOptions options    = greedy(1, false);
    options.execution.readout_tokens  = named;
    const auto read                   = run(engine, prompt, options);
    failures += check(read.readout.has_value(), "readout: a readout is returned");
    if (!read.readout) { return failures; }
    const infernix::PromptReadout& r = *read.readout;
    failures += check(r.logprobs.size() == named.size(), "readout: one log-probability per named token");
    failures += check(read.generated_token_ids == cold.generated_token_ids && r.top_token == named[0],
                      "readout: the top token is the greedy first token");
    bool bounded = std::isfinite(r.top_logprob) && r.top_logprob <= 0.0F;
    for (const float lp : r.logprobs) { bounded = bounded && std::isfinite(lp) && lp <= r.top_logprob + 1e-5F; }
    failures += check(bounded, "readout: finite, at most 0, none above the top token");
    failures += check(std::fabs(r.logprobs[0] - r.top_logprob) <= 1e-4F, "readout: the top token's two readings agree");
    std::printf("        top %d logprob %.6f\n", r.top_token, static_cast<double>(r.top_logprob));
    if (dump) {
        const std::filesystem::path dir = ::infernix::test::test_env("INFERNIX_DECIDE_DUMP");
        std::ofstream ids(dir / "readout_prompt.ids");
        for (std::size_t i = 0; i < prompt.size(); ++i) { ids << (i ? "," : "") << prompt[i]; }
        std::ofstream values(dir / "readout.txt");
        values << "public " << engine.model_metadata().vocab_size << "\n";
        values << "top " << r.top_token << " " << r.top_logprob << "\n";
        for (std::size_t i = 0; i < named.size(); ++i) { values << named[i] << " " << r.logprobs[i] << "\n"; }
    }

    // A prompt resumed from the cache reads (within rounding) what its cold run reads.
    (void)run(engine, prompt, greedy(2, true)); // publishes the prompt's blocks, taps and endpoint
    const std::vector<infernix::TokenId> longer = concat(prompt, synthetic_tokens(suffix, 13));
    infernix::RequestOptions cold_longer        = greedy(1, false);
    cold_longer.execution.readout_tokens      = named;
    infernix::RequestOptions warm_longer        = cold_longer;
    warm_longer.execution.allow_prefix_reuse  = true;
    const auto a = run(engine, longer, cold_longer);
    const auto b = run(engine, longer, warm_longer);
    failures += check(b.reused_prompt_tokens > 0, "readout: the longer prompt resumes (reused " +
                                                      std::to_string(b.reused_prompt_tokens) + ")");
    double worst = 0.0;
    if (a.readout && b.readout) {
        for (std::size_t i = 0; i < named.size(); ++i) {
            worst = std::max(worst, std::fabs(static_cast<double>(a.readout->logprobs[i] - b.readout->logprobs[i])));
        }
    }
    // expert-a4-residual computes an expert of more than eight columns in a call from A4 activation terms
    // and one of at most eight (GPU narrow kernels and CPU-served misses alike) exactly, so a resumed run,
    // whose prefill calls give its experts other column counts than its cold run's, reads within the
    // path's own error rather than rounding (NVIDIA FP4-Local, 2026-10-21: up to 0.33 nats on this
    // prompt's flat distribution, bit-identical without the path; three terms 0.53 on the uncensored NVFP4 in
    // ninferpro ce18e3e23a, where that drift reordered the cold run's top two, 0.2 nats apart): there the claim is
    // the named tokens' and the top's log-probabilities within kWidthDrift, not the same top token (candidates WF-04).
    // expert-a4-residual-decode alone splits the arithmetic the other way. With both, every expert takes
    // the same two terms and the widths differ only in how the products are summed (tensor-core FP32
    // order against exact): the claim is rounding again.
    const std::vector<std::string>& paths = engine.load_summary().fast_paths;
    const auto has = [&](const char* name) { return std::find(paths.begin(), paths.end(), name) != paths.end(); };
    std::string selected;
    for (const std::string& path : paths) { selected += (selected.empty() ? "" : ",") + path; }
    std::printf("        fast paths: %s; top token cold %d, resumed %d; worst %.6f nats\n",
                selected.empty() ? "none" : selected.c_str(), a.readout ? a.readout->top_token : -1,
                b.readout ? b.readout->top_token : -1, worst);
    // ggml-bf16-prefill (a GGUF import's prefill projections and experts on BF16 tensor cores) makes a prompt's
    // arithmetic depend on how its calls are cut and walked (infernix/types.h), which a resume changes: the cold
    // 850-token prompt's chunks [0,512) and [512,850) form one 850-column MoE group (BF16 experts), while the resumed
    // run's [512,850) is a 338-column call (exact experts, below 512). On the GSQ-RCO IQ3_S import (2026-10-31) that read
    // up to 0.20 nats with the path alone and 0.47 with gdn-f16-accumulate beside it, 0 without it (the exact route,
    // each other registered path alone or all together), the top token the same in every arm. With it the claim is the
    // same bound.
    const bool narrow_terms = has("expert-a4-residual-decode");
    const bool wide_terms   = has("expert-a4-residual") || has("expert-a4-residual-3") || has("expert-a4-residual-3h2");
    // --a8-activations' routes are no fast path: Qwen4-35B-A3B Dense8's default takes them (since 2026-12-12; this test
    // asks for them nowhere else), whose prompt experts take expert-a4-residual's two A4 terms past eight columns.
    const bool width_arithmetic = narrow_terms != wide_terms || has("expert-a4-residual-3") ||
                                  has("expert-a4-residual-3h2") || has("ggml-bf16-prefill") ||
                                  engine.options().a8_activations;
    const bool same_top = a.readout && b.readout && a.readout->top_token == b.readout->top_token;
    if (width_arithmetic) {
        constexpr double kWidthDrift = 0.75; // the largest drift measured (0.53 nats), with room
        const double top_gap =
            a.readout && b.readout
                ? std::fabs(static_cast<double>(a.readout->top_logprob) - static_cast<double>(b.readout->top_logprob))
                : kWidthDrift + 1.0;
        failures += check(worst <= kWidthDrift && top_gap <= kWidthDrift,
                          "readout: resumed reads cold's named and top log-probabilities within " +
                              std::to_string(kWidthDrift) + " nats (a width-dependent path: expert-a4-residual or "
                              "its narrow form alone, --a8-activations' A4 terms, or ggml-bf16-prefill; worst " +
                              std::to_string(worst) +
                              ", top gap " + std::to_string(top_gap) + (same_top ? "" : ", the top token flipped") +
                              ")");
    } else {
        failures += check(same_top && worst <= 0.05,
                          "readout: resumed equals cold within 0.05 nats (worst " + std::to_string(worst) + ")");
    }
    return failures;
}

int forced(infernix::Engine& engine) {
    const std::vector<infernix::TokenId> prompt = synthetic_tokens(300, 21);
    const std::vector<infernix::TokenId> want   = synthetic_tokens(3, 22);
    infernix::RequestOptions options            = greedy(3, false);
    for (const infernix::TokenId t : want) { options.execution.constraint.steps.push_back({t}); }
    const auto result = run(engine, prompt, options);
    bool draws        = result.constrained_draws.size() == want.size();
    for (std::size_t i = 0; draws && i < want.size(); ++i) {
        const infernix::ConstrainedDraw& d = result.constrained_draws[i];
        draws = d.token == want[i] && d.probabilities.size() == 1 && std::fabs(d.probabilities[0] - 1.0F) <= 1e-6F &&
                d.mass > 0.0F && d.mass <= 1.0F + 1e-6F;
    }
    int failures = check(result.generated_token_ids == want, "forced: the output is the forced tokens");
    return failures + check(draws, "forced: one draw per token, probability 1, mass in (0,1]");
}

// Every step permits one set: the free greedy tokens plus others (16 in all). The constrained greedy
// output equals the free one, and each draw's largest probability is its token's.
int chain(infernix::Engine& engine, std::uint32_t steps, const char* label) {
    const std::vector<infernix::TokenId> prompt = synthetic_tokens(400, 31);
    const auto free_run                       = run(engine, prompt, greedy(steps, false));
    const std::vector<infernix::TokenId>& g     = free_run.generated_token_ids;
    std::vector<infernix::TokenId> set;
    for (const infernix::TokenId t : g) {
        if (std::find(set.begin(), set.end(), t) == set.end()) { set.push_back(t); }
    }
    for (const infernix::TokenId t : others(16 - set.size(), set, 32)) { set.push_back(t); }
    infernix::RequestOptions options = greedy(steps, false);
    for (std::uint32_t i = 0; i < steps && i < g.size(); ++i) { options.execution.constraint.steps.push_back(set); }
    const auto result = run(engine, prompt, options);
    bool draws        = result.constrained_draws.size() == g.size();
    for (std::size_t i = 0; draws && i < g.size(); ++i) {
        const infernix::ConstrainedDraw& d = result.constrained_draws[i];
        const auto at  = static_cast<std::size_t>(std::find(set.begin(), set.end(), g[i]) - set.begin());
        float sum      = 0.0F;
        for (const float p : d.probabilities) { sum += p; }
        draws = d.token == g[i] && d.probabilities.size() == set.size() && std::fabs(sum - 1.0F) <= 1e-3F &&
                std::max_element(d.probabilities.begin(), d.probabilities.end()) - d.probabilities.begin() ==
                    static_cast<std::ptrdiff_t>(at);
    }
    int failures = check(g.size() == steps && result.generated_token_ids == g,
                         std::string(label) + ": constrained greedy equals free greedy");
    for (std::size_t i = 0; i < g.size() && i < result.generated_token_ids.size(); ++i) {
        if (result.generated_token_ids[i] == g[i]) { continue; }
        // The first step the runs part at: both tokens and what the constrained draw gave each (a near tie of the
        // free run's logits, or a route whose arithmetic differs).
        const auto at = [&](infernix::TokenId t) {
            const auto p = static_cast<std::size_t>(std::find(set.begin(), set.end(), t) - set.begin());
            return i < result.constrained_draws.size() && p < result.constrained_draws[i].probabilities.size()
                       ? static_cast<double>(result.constrained_draws[i].probabilities[p])
                       : -1.0;
        };
        std::printf("        step %zu: free %d, constrained %d; the draw's probabilities %.9f and %.9f\n", i,
                    static_cast<int>(g[i]), static_cast<int>(result.generated_token_ids[i]), at(g[i]),
                    at(result.generated_token_ids[i]));
        break;
    }
    failures += check(draws, std::string(label) + ": draws renormalize over each step and name the chosen token");
    std::printf("        speculative: %llu drafted, %llu accepted\n",
                static_cast<unsigned long long>(result.speculative.drafted_tokens),
                static_cast<unsigned long long>(result.speculative.accepted_tokens));
    return failures;
}

int cross(infernix::Engine& engine) {
    const std::vector<infernix::TokenId> prompt = synthetic_tokens(500, 41);
    const auto free_run                       = run(engine, prompt, greedy(1, false));
    const std::vector<infernix::TokenId> pair   = others(2, free_run.generated_token_ids, 42);
    infernix::RequestOptions options            = greedy(1, false);
    options.execution.readout_tokens          = pair;
    options.execution.constraint.steps.push_back(pair);
    const auto result = run(engine, prompt, options);
    if (!result.readout || result.constrained_draws.size() != 1) { return check(false, "cross: a readout and one draw"); }
    const double px = std::exp(static_cast<double>(result.readout->logprobs[0]));
    const double py = std::exp(static_cast<double>(result.readout->logprobs[1]));
    const infernix::ConstrainedDraw& d = result.constrained_draws[0];
    const infernix::TokenId expect     = px > py || (px == py && pair[0] < pair[1]) ? pair[0] : pair[1];
    int failures = check(d.token == expect && result.generated_token_ids.at(0) == expect,
                         "cross: the more probable permitted token is generated");
    failures += check(std::fabs(d.probabilities[0] - px / (px + py)) <= 2e-3,
                      "cross: the draw's probabilities equal the readout's renormalized");
    failures += check(std::fabs(d.mass / (px + py) - 1.0) <= 1e-2,
                      "cross: the draw's mass equals the readout's (relative 1e-2; mass " + std::to_string(d.mass) + ")");
    return failures;
}

int coalesce(infernix::Engine& engine) {
    // The leader's prompt ends one token past the divergence. A narrower last call of two or more tokens joins
    // the streamed calls' layer walk on artifacts whose prefill walks it (IQ3_S, FP4-Local; design §30's walk
    // join), and inside a running span a sibling waits only for a snapshot the leader had planned there
    // (prefix_await_sibling; coalesce_staged below): it else prefills the shared part itself, the trade that join
    // made. A one-token last call stays its own call, so the span ends at the divergence on every artifact.
    const std::vector<infernix::TokenId> shared = synthetic_tokens(1024, 51);
    const auto first                          = concat(shared, synthetic_tokens(1, 52));
    const auto second                         = concat(shared, synthetic_tokens(40, 53));
    const auto reference                      = run(engine, second, greedy(16, false)).generated_token_ids;
    infernix::GenerationHandle leader   = engine.submit(engine.prepare_tokens(first), greedy(1, true));
    infernix::GenerationHandle follower = engine.submit(engine.prepare_tokens(second), greedy(16, true));
    const auto led      = leader.wait();
    const auto followed = follower.wait();
    int failures = check(led.reused_prompt_tokens == 0 && followed.reused_prompt_tokens == 1024,
                         "coalesce: the follower resumes at the divergence (leader " +
                             std::to_string(led.reused_prompt_tokens) + ", follower " +
                             std::to_string(followed.reused_prompt_tokens) + ")");
    return failures + check(followed.generated_token_ids == reference, "coalesce: the follower equals an uncached run");
}

// Two sub-agents that start together, each with a long task of its own: calls of hundreds of tokens walk the layers together, so the
// leader's own part joins the walk's span behind the header they share. The
// snapshot at the header's end is staged inside that span, and the follower, which comes `delay` ms later, while the walk runs, waits
// for it (IC-D343); one that comes before it began had its own tap planned in time. Only the reuse is
// checked: it computes its own part in one call where a cold run's calls lie elsewhere. (coalesce checks the tokens.)
int coalesce_staged(infernix::Engine& engine, int delay) {
    std::string header = "You keep the records of harbour number " + std::to_string(delay) + "."; // each pair its own
    for (int berth = 1; berth <= 90; ++berth) {
        header += " Berth " + std::to_string(berth) + " takes ships of up to " + std::to_string(20 + berth * 7 % 90) + " metres.";
    }
    const auto ask = [&](const char* task) {
        infernix::PromptInput input;
        for (const auto& [role, text] : {std::pair{infernix::ChatRole::System, header}, std::pair{infernix::ChatRole::User, std::string(task)}}) {
            infernix::ChatMessage message;
            message.role = role;
            message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
            input.messages.push_back(std::move(message));
        }
        return engine.prepare(std::move(input));
    };
    const auto task = [](std::string text, const char* ship, int hours) {
        for (int day = 1; day <= 220; ++day) { // more than 4,096 tokens with the header: a walk on the 8-bit experts too
            text += " On day " + std::to_string(day) + " the " + ship + " lay at berth " + std::to_string(day * hours % 90 + 1) + " for " + std::to_string(hours + day % 11) + " hours.";
        }
        return text;
    };
    infernix::PreparedPrompt first = ask(task("Which of these days broke the rules of the berths?", "grain ship", 7).c_str());
    infernix::PreparedPrompt second = ask(task("Add up the hours of every berth below.", "oil tanker", 13).c_str());
    const std::uint32_t tokens = second.summary().prompt_tokens, header_tokens = static_cast<std::uint32_t>(engine.tokenize_text(header).size());
    infernix::GenerationHandle leader = engine.submit(std::move(first), greedy(1, true));
    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    infernix::GenerationHandle follower = engine.submit(std::move(second), greedy(4, true));
    const auto led      = leader.wait();
    const auto followed = follower.wait();
    return check(led.reused_prompt_tokens < 64U && followed.reused_prompt_tokens + 64U >= header_tokens && header_tokens > 1200U && tokens > header_tokens + 1000U,
                 "coalesce: two sub-agents, " + std::to_string(delay) + " ms apart, compute their header once (the second reused " +
                     std::to_string(followed.reused_prompt_tokens) + " of " + std::to_string(tokens) + ", the header " + std::to_string(header_tokens) + ")");
}

int prefetch(infernix::Engine& engine) {
    // A 1,600-token prompt publishes flexible taps at its chunk boundaries; a prompt sharing its first
    // 1,536 tokens resumes at one of them (a chunk boundary, so its calls are the uncached run's).
    const std::vector<infernix::TokenId> base = synthetic_tokens(1600, 61);
    (void)run(engine, base, greedy(1, true));
    const auto head      = concat(std::vector<infernix::TokenId>(base.begin(), base.begin() + 1536), synthetic_tokens(40, 62));
    const auto reference = run(engine, head, greedy(8, false)).generated_token_ids;
    (void)run(engine, synthetic_tokens(3900, 63), greedy(1, false)); // evicts the Device blocks
    const infernix::RuntimeStats before = engine.runtime_stats();
    // A long request's prompt holds 52 of the 72 pages (a binding reserves the prompt plus one round,
    // and decode grows it): the head, with a lane free, waits for KV pages (its path is Host-only),
    // and its blocks are copied into what is free meanwhile.
    infernix::GenerationHandle a = engine.submit(engine.prepare_tokens(synthetic_tokens(3300, 64)), greedy(300, false));
    infernix::GenerationHandle h = engine.submit(engine.prepare_tokens(head), greedy(8, true));
    (void)a.wait();
    const auto waited                = h.wait();
    const infernix::RuntimeStats after = engine.runtime_stats();
    const auto prefetched            = after.hybrid_prefetched_blocks - before.hybrid_prefetched_blocks;
    int failures = check(prefetched > 0, "prefetch: the waiting head's blocks were prefetched (" +
                                             std::to_string(prefetched) + " blocks)");
    failures += check(waited.reused_prompt_tokens >= 1024 && waited.reused_prompt_tokens % kChunk == 0,
                      "prefetch: the head resumes at a chunk-boundary tap (" +
                          std::to_string(waited.reused_prompt_tokens) + ")");
    return failures + check(waited.generated_token_ids == reference, "prefetch: the head equals an uncached run");
}

// RX-1280: a decision's finish leaves no endpoint snapshot (ResolvedExecutionOptions::publish_endpoint), as on Qwen3.5;
// the same request asked normally does (where free-cache-resume captures endpoints at all).
int decision_endpoint(infernix::Engine& engine) {
    const auto endpoints = [&] {
        // Captures publish when their copies land: a later request's rounds collect them.
        (void)run(engine, synthetic_tokens(8, 71), greedy(1, false));
        return engine.runtime_stats().hybrid_endpoints_created;
    };
    infernix::RequestOptions asked = greedy(40, true);
    asked.execution.decision       = true;
    const std::uint64_t before     = endpoints();
    (void)run(engine, synthetic_tokens(700, 72), asked);
    const std::uint64_t decided = endpoints();
    (void)run(engine, synthetic_tokens(700, 73), greedy(40, true));
    const std::uint64_t ordinary = endpoints();
    if (ordinary == decided) {
        std::printf("        decision endpoint: the ordinary control left no endpoint (free-cache-resume off)\n");
    }
    return check(decided == before, "decision endpoint: a decision published no endpoint (" +
                                        std::to_string(decided - before) + " created)");
}

int run_mode(const char* artifact, const char* ngram, bool mtp, const std::vector<infernix::FastPath>& candidates,
             bool fast_paths, bool readout_only, std::size_t suffix) {
    std::printf("== %s%s\n", mtp ? "MTP drafter (--spec mtp, 3 drafts)" : "plain decode", fast_paths ? "" : ", fast paths off");
    infernix::EngineOptions options = base_options(artifact, ngram, mtp);
    options.fast_paths = fast_paths;
    options.fast_path_candidates.insert(options.fast_path_candidates.end(), candidates.begin(), candidates.end());
    int failures  = 0;
    bool screened = false;
    {
        infernix::Engine engine(options, infernix::test::engine_host());
        const std::vector<std::string>& paths = engine.load_summary().fast_paths;
        screened = std::find(paths.begin(), paths.end(), "screened-lm-head") != paths.end();
        failures += readout(engine, !mtp && ::infernix::test::test_env("INFERNIX_DECIDE_DUMP") != nullptr, suffix);
        if (readout_only) { return failures; }
        failures += forced(engine);
        failures += decision_endpoint(engine);
        if (!screened) { failures += chain(engine, mtp ? 12U : 6U, mtp ? "chain (MTP verify)" : "chain"); }
        failures += cross(engine);
        if (!mtp) {
            failures += coalesce(engine);
            failures += prefetch(engine);
        }
    }
    if (!mtp) {
        // Calls of the start's own width: with offloaded experts they run as walks through the layers, which kChunk is too narrow for.
        infernix::EngineOptions wide = options;
        wide.prefill_chunk           = 0;
        wide.max_context             = 16384;
        wide.kv_capacity             = infernix::KvCapacityPolicy::explicit_capacity(32768);
        infernix::Engine walking(wide, infernix::test::engine_host());
        for (const int delay : {20, 60, 120, 200}) { failures += coalesce_staged(walking, delay); }
    }
    if (screened) {
        // screened-lm-head serves greedy rows from the LM head's 2-bit screen, whose known miss mode (more than eight
        // near-best rows in one 16-row item, design §19.3.30) can leave the exact argmax out of the rescored rows; a
        // constrained row takes the exact head. The chain compares constrained greedy with free greedy, so it
        // runs on an Engine without the screen (QAD Dense8, 2026-11-18: free 15, constrained 24 at 0.387 and 0.426).
        std::printf("        chain: on an Engine without screened-lm-head\n");
        options.fast_path_exclusions.push_back(infernix::FastPath::ScreenedLmHead);
        infernix::Engine exact_head(options, infernix::test::engine_host());
        failures += chain(exact_head, mtp ? 12U : 6U, mtp ? "chain (MTP verify)" : "chain");
    }
    return failures;
}

} // namespace

INFERNIX_REAL_TEST(decide) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    bool plain = true, mtp = true, fast_paths = true, readout_only = false;
    std::size_t suffix = 150;
    // --fast-path NAME (repeatable): also run that fast path, qualified or not (the readout's resume
    // claim follows the selected expert paths). --no-fast-paths: the exact route alone (with --fast-path,
    // only the named paths). --readout-only: the readout scenario alone. --readout-suffix N: the tokens the
    // readout's longer prompt adds past its 700 (default 150).
    std::vector<infernix::FastPath> candidates;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mtp") { plain = false; }
        if (arg == "--plain") { mtp = false; }
        if (arg == "--no-fast-paths") { fast_paths = false; }
        if (arg == "--readout-only") { readout_only = true; }
        if (arg == "--readout-suffix" && i + 1 < argc) { suffix = static_cast<std::size_t>(std::stoul(argv[++i])); }
        if (arg == "--fast-path" && i + 1 < argc) {
            const auto path = infernix::parse_fast_path(argv[++i]);
            if (!path) {
                std::fprintf(stderr, "FAIL: unknown fast path %s\n", argv[i]);
                return 1;
            }
            candidates.push_back(*path);
        }
    }
    try {
        int failures = 0;
        if (plain) { failures += run_mode(artifact, ngram, false, candidates, fast_paths, readout_only, suffix); }
        if (mtp) { failures += run_mode(artifact, ngram, true, candidates, fast_paths, readout_only, suffix); }
        std::printf(failures == 0 ? "qwen4 decide checks passed\n" : "FAIL: %d checks failed\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
