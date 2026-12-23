// Inkling 2 through the public Engine on a real artifact (the Program's first slice, src/models/inkling2/program).
// The Engine without CUDA graphs, prefilling 16 columns a call and serving one request at a time, is the reference;
// every other configuration must give its tokens:
// 1. Greedy: the golden prompt of the forward test's reference dump (its first 24 ids) continues with the dump's next
//    8 ids (the forward's free-running argmax at positions 23-30, which the bit guard's logits confirm).
// 2. Graphs: the Engine with CUDA graphs gives the reference's tokens.
// 3. Request invariance: four sampled requests (temperature 1, a seed each, 24-48 tokens so lanes drop out mid-run in a
//    known order) give their solo tokens two at once (C = 2), all at once in reverse order (C = 4) and twice over at
//    once (C = 8), prompts admitted together prefilling their last units in one prompt call (prefill groups: how many
//    did is reported). 3b. Prefill groups at the default chunk: three prompts queued behind a 900-token prompt give
//    their solo tokens, and at least one prefills in another lane's prompt call (7c: the same under DSpark, with the
//    parsed reply's reasoning ban in the group).
// 4. Prefill chunk width: an Engine prefilling 7 columns a call gives the reference's tokens; on a 2,300-token prompt
//    at context 4,096, chunks of 128, 4,096 (the prompt in one call) and 100 (beside a decoding request) give the
//    greedy continuation, and chunks of 128, 100, 1,000 and 4,096 the scoring logits (19 positions across the
//    window's wrap and the chunk edges), of chunks of 16 byte for byte.
// 5. Scoring: a CausalScoring Engine's logits of the 32 golden ids (positions 0-30) equal the forward test's
//    prompt-route logits (INFERNIX_INKLING2_PROMPT_LOGITS_GUARD: scoring runs the prompt route) byte for byte.
// 6. --q8-weights (approximate 8-bit weights; refused with --reproducible) and --a16-activations (16-bit-class expert
//    activations in prompts; accepted with --reproducible, giving the same tokens with its registered expert-a4-residual-3
//    named as a candidate), both together, and --a8-activations (8-bit activations in prompt calls; refused with
//    --reproducible): under each, an eager Engine at chunks of 16
//    serving one request at a time is the reference, and graphs (alone and C = 4 in reverse order), chunks of 7, and
//    the long prompt in one 4,096-column call give its tokens.
// 7. DSpark (--spec dspark, auto and 7 drafts, graphs and eager; INFERNIX_INKLING2_NO_DSPARK skips it): speculative
//    tokens equal plain decoding's (the golden continuation, a 160-token greedy reply raw and parsed: the parsed one
//    samples under its reasoning ban, the four sampled requests alone
//    and C = 2; under --a16-activations and under --a8-activations the greedy reply equals that route's plain tokens);
//    the acceptance is reported. 7b. Rounds of several rows drafting together: the four sampled requests at C = 4 and
//    the greedy and parsed replies at C = 2 give their plain tokens (auto, auto with a skewed deal and 7 drafts), and
//    rounds of several rows drafted, auto's at unequal widths and the skewed deal's with rows verifying none and all of
//    their drafts (also under each --kv-dtype, 8; under int8 also C = 8 with 7 drafts: 64 verify columns).
// 8. --kv-dtype (the full visits' pools quantized): each format as a variant of 6 (accepted with --reproducible;
//    its reference, graphs and C = 4: chunks of 7 and the long prompt's one call run for 6's weight and activation
//    variants and prompt-pv16's, a format's long-prompt chunking is the 10,000-token pair below),
//    DSpark (auto, graphs) giving its plain tokens, and a 10,000-token prompt's greedy continuation the same in chunks
//    of 4,096 and 1,000; bf16p (lossless) gives bf16's tokens throughout, the others' agreement with BF16's is reported.
//    8a. The prefill units at long context: a 25,400-token prompt at the default chunk (units cut by the prompt attention's
//    waves, Program::wave_unit) continues as in chunks of 1,000.
//    8b. --kv-window-dtype apart from the pools' format: bf16p windows over bf16 pools and bf16 windows over bf16p pools
//    give bf16's tokens, bf16p and bf16 windows over int8 and k4v2 pools each other's (the golden continuation, C = 4,
//    a 160-token reply plain and under DSpark, the 10,000-token prompt in chunks of 4,096); int8 windows over bf16
//    pools run 6's checks (as a format) and the 10,000-token prompt in chunks of 1,000 too.
// 9. A stalled MoE call (INFERNIX_INKLING2_STALL_ONLY runs it alone): the request fails with the stall, the next one
//    gives its solo tokens.
// Reported, not judged: a chat turn's channels, a turn whose thinking budget (6) injects the control (the mixed-width
// decode after forced tokens), and how long --q8-weights' tokens agree with the BF16 weights'.
//
//   INFERNIX_INKLING2_ARTIFACT      an artifact converted with the inkling2_mini recipe
//   INFERNIX_INKLING2_REFERENCE     the reference dump's path prefix (<prefix>.bin and <prefix>.json: the golden ids)
//   INFERNIX_INKLING2_PROMPT_LOGITS_GUARD  the forward test's prompt-route logits ([32][V] FP32), for 5

#include "real_test_env.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/inkling2/program/test_taps.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kContext = 1024;
using Tokens = std::vector<infernix::TokenId>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Tokens golden_ids(const std::string& prefix) {
    std::ifstream meta(prefix + ".json");
    require(static_cast<bool>(meta), "cannot read " + prefix + ".json");
    const auto json  = nlohmann::json::parse(meta);
    const auto entry = json.at("ids");
    std::ifstream bin(prefix + ".bin", std::ios::binary);
    require(static_cast<bool>(bin), "cannot read " + prefix + ".bin");
    Tokens ids(entry.at("shape").at(0).get<std::size_t>());
    bin.seekg(entry.at("offset").get<std::streamoff>());
    bin.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
    require(static_cast<bool>(bin), "the dump's ids are truncated");
    return ids;
}

infernix::EngineOptions engine_options(const std::filesystem::path& artifact, std::uint32_t chunk, bool graphs,
                                       std::uint32_t concurrency, std::uint32_t context = kContext) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = context;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(concurrency * context);
    options.max_concurrency      = concurrency;
    options.max_pending_requests = 16;
    // The prefix cache stays on (the Engine's default): requests sharing a prompt resume from it, which must not change
    // their tokens; a small Host tier keeps the start quick.
    options.context_cache.host_capacity_bytes = std::size_t{2} << 30U;
    // INFERNIX_INKLING2_NO_PREFIX_CACHE: the cache off (its taps split prompt calls, which changes the drafter's context
    // rows and so its drafts, never the tokens: the drafts then compare with a run of the same calls).
    if (::infernix::test::test_env("INFERNIX_INKLING2_NO_PREFIX_CACHE") != nullptr) { options.context_cache.enabled = false; }
    options.prefill_chunk        = chunk;
    options.use_cuda_graph       = graphs;
    // The drafters read the whole head unless a case names the shortlist (--lm-head-draft): DSpark's default would
    // take it wherever the artifact holds its ranking, leaving the whole head untested.
    options.speculative.proposal_head = infernix::ProposalHead::Full;
    // Every diagnostic, Debug included (a failed request's cause is one).
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        std::cerr << "[engine " << static_cast<int>(d.level) << "] " << d.message << '\n';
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

// Request i: seed 1000 + i, 24 + 8 i tokens.
infernix::RequestOptions sampled(std::size_t i) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(24 + 8 * i);
    options.execution.sampling.temperature    = 1.0F;
    options.execution.sampling.top_k          = 20;
    options.execution.sampling.top_p          = 1.0F;
    options.execution.sampling.seed           = 1000 + i;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    return options;
}

infernix::PromptInput chat(const std::string& text) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.text = text});
    input.messages.push_back(std::move(user));
    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
    return input;
}

const std::vector<std::string>& texts() {
    static const std::vector<std::string> t = {
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Explain how a compiler turns source code into machine instructions.",
        "List twelve uses for a paperclip.",
        "Describe the water cycle to a ten-year-old.",
    };
    return t;
}

void require_same(const std::string& label, const Tokens& a, const Tokens& b) {
    std::size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) { ++at; }
    require(!a.empty() && a == b, label + ": tokens differ at " + std::to_string(at) + " of " + std::to_string(a.size()) +
                                      "/" + std::to_string(b.size()));
    std::cout << label << ": " << a.size() << " tokens identical\n";
}

// A long prompt: numbered sentences, the first `count` ids of their raw-text encoding.
constexpr std::size_t kLongPrompt  = 2300;
constexpr std::uint32_t kLongContext = 4096;
Tokens long_prompt(const infernix::Engine& engine, std::size_t count = kLongPrompt) {
    static const char* const adjectives[] = {"quiet", "amber", "distant", "narrow", "restless", "silver", "patient"};
    static const char* const nouns[]      = {"harbour", "ledger", "orchard", "signal", "bridge", "lantern",
                                             "archive", "valley", "engine", "garden", "compass"};
    std::string text;
    for (int i = 0; text.size() < std::max<std::size_t>(24000, count * 12); ++i) {
        text += "Item " + std::to_string(i) + ": the " + adjectives[i % 7] + " " + nouns[i % 11] + " in section " +
                std::to_string(i * 37 % 101) + " was logged at " + std::to_string(i * 13 % 60) + " minutes past " +
                std::to_string(i % 12 + 1) + ".\n";
    }
    Tokens ids = engine.tokenize_text(text);
    require(ids.size() >= count, "the long prompt's text encodes to at least " + std::to_string(count) + " ids");
    ids.resize(count);
    return ids;
}

std::size_t agree(const Tokens& a, const Tokens& b) {
    std::size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) { ++at; }
    return at;
}

// Scoring logits of the long prompt at positions inside the first chunk, across chunk edges (16, 100, 128 columns),
// the window's wrap (1023-1088), the full visits' multi-unit splits and the end.
std::vector<float> long_scores(const std::filesystem::path& artifact, std::uint32_t chunk, const Tokens& prompt,
                               const std::vector<std::uint32_t>& positions) {
    infernix::EngineOptions options = engine_options(artifact, chunk, false, 1, kLongContext);
    options.purpose                 = infernix::EnginePurpose::CausalScoring;
    infernix::Engine engine = infernix::test::start_engine(options);
    infernix::ScoreOptions score;
    score.logits_positions = positions;
    return engine.score_tokens(prompt, 1, score).logits;
}

std::vector<Tokens> alone(infernix::Engine& engine) {
    std::vector<Tokens> out;
    for (std::size_t i = 0; i < texts().size(); ++i) {
        out.push_back(engine.generate(engine.prepare(chat(texts()[i])), sampled(i)).generated_token_ids);
    }
    return out;
}

void require_alone(const std::string& label, infernix::Engine& engine, const std::vector<Tokens>& reference) {
    const auto mine = alone(engine);
    for (std::size_t i = 0; i < mine.size(); ++i) { require_same(label + ", request " + std::to_string(i), reference[i], mine[i]); }
}

// 9. A stalled MoE call (testing::force_moe_stall writes kErrorDownStalled through the MoE workspace's error word, as a
//    down CTA that waited past its bound sets it, and leaves the one-column MoE's counters as a stalled call does: that
//    CTA never counted itself, so its last-CTA reset never ran): the request holding the lane fails with the Engine's
//    recoverable error instead of committing tokens, and the Engine keeps serving: the next request (one-column decodes
//    included) gives its solo tokens.
void stalled_moe(const std::filesystem::path& artifact) {
    namespace inkling_testing = infernix::models::inkling2::testing;
    // Plain decoding: every decode call is one column, the one-column MoE (moe_single) whose counters a stall leaves.
    infernix::EngineOptions options = engine_options(artifact, 16, true, 1);
    options.speculative.backend     = infernix::SpeculativeBackend::None;
    infernix::Engine engine = infernix::test::start_engine(options);
    const Tokens solo = engine.generate(engine.prepare(chat(texts()[1])), sampled(1)).generated_token_ids;
    inkling_testing::force_moe_stall(1);
    std::string error;
    try {
        (void)engine.generate(engine.prepare(chat(texts()[0])), sampled(0));
    } catch (const std::exception& e) { error = e.what(); }
    inkling_testing::force_moe_stall(0);
    std::cout << "stalled MoE: " << (error.empty() ? std::string("the request completed") : error) << '\n';
    require(error.find("down pass waited past its bound") != std::string::npos,
            "stalled MoE: the request did not fail with the stall");
    require_same("stalled MoE: the next request", solo,
                 engine.generate(engine.prepare(chat(texts()[1])), sampled(1)).generated_token_ids);
}

} // namespace

int main() {
    const char* artifact  = ::infernix::test::test_env("INFERNIX_INKLING2_ARTIFACT");
    const char* reference = ::infernix::test::test_env("INFERNIX_INKLING2_REFERENCE");
    const char* guard     = ::infernix::test::test_env("INFERNIX_INKLING2_PROMPT_LOGITS_GUARD");
    // The default route's fast paths with bf16 pools (engine_options(artifact, 0, true, 1)), when 7 started that Engine.
    std::optional<std::vector<std::string>> plain_paths;
    if (artifact == nullptr || reference == nullptr) {
        std::cout << "skip: set INFERNIX_INKLING2_ARTIFACT and INFERNIX_INKLING2_REFERENCE\n";
        return 77;
    }
    try {
        if (::infernix::test::test_env("INFERNIX_INKLING2_STALL_ONLY") != nullptr) {
            stalled_moe(artifact);
            std::cout << "PASS (the stalled-MoE case alone)\n";
            return 0;
        }
        stalled_moe(artifact);
        const Tokens golden = golden_ids(reference);
        require(golden.size() == 32, "the dump holds 32 ids");
        const Tokens prompt(golden.begin(), golden.begin() + 24);
        const Tokens continuation(golden.begin() + 24, golden.end());
        std::vector<Tokens> reference_tokens;
        {
            // The reference: no graphs, 16 columns a prefill call, one request at a time.
            infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 16, false, 1));
            const auto first = engine.generate(engine.prepare_tokens(prompt), greedy(8));
            std::cout << "eager greedy: " << first.generated_token_ids.size() << " tokens, finish "
                      << static_cast<int>(first.finish_reason) << ", prompt " << first.prompt.prompt_tokens
                      << ", prefilled " << first.computed_prefill_tokens << ", prefill "
                      << first.timings.prefill_seconds << " s, decode " << first.timings.decode_seconds << " s\n  got     ";
            for (const auto id : first.generated_token_ids) { std::cout << ' ' << id; }
            std::cout << "\n  expected";
            for (const auto id : continuation) { std::cout << ' ' << id; }
            std::cout << '\n';
            require_same("eager: greedy continuation of the golden prompt", continuation, first.generated_token_ids);
            reference_tokens = alone(engine);
        }
        {
            infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 16, true, 8));
            require_same("graphs: greedy continuation of the golden prompt", continuation,
                         engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids);
            require_alone("graphs alone", engine, reference_tokens);
            {
                // C = 2: requests 1 and 0 at once (request 0 finishes first, its lane emptying under request 1).
                auto second = engine.submit(engine.prepare(chat(texts()[1])), sampled(1));
                auto first  = engine.submit(engine.prepare(chat(texts()[0])), sampled(0));
                require_same("C = 2, request 1", reference_tokens[1], second.wait().generated_token_ids);
                require_same("C = 2, request 0", reference_tokens[0], first.wait().generated_token_ids);
            }
            std::vector<infernix::GenerationHandle> handles;
            for (std::size_t i = texts().size(); i-- > 0;) {
                handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
            }
            for (std::size_t j = 0; j < handles.size(); ++j) {
                const std::size_t i = texts().size() - 1 - j;
                require_same("C = 4, request " + std::to_string(i), reference_tokens[i], handles[j].wait().generated_token_ids);
            }
            handles.clear();
            for (int copy = 0; copy < 2; ++copy) {
                for (std::size_t i = 0; i < texts().size(); ++i) {
                    handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                }
            }
            for (std::size_t j = 0; j < handles.size(); ++j) {
                require_same("C = 8, request " + std::to_string(j), reference_tokens[j % texts().size()],
                             handles[j].wait().generated_token_ids);
            }
            // Reported: how many of those prompts' last units joined another lane's prompt call (prefill groups: the
            // tokens above are judged; whether lanes arrive in one admission cycle is timing).
            std::cout << "prefill groups (C = 2, 4 and 8): " << engine.runtime_stats().host_work.prefill_shared_units
                      << " prefill units ran in another lane's prompt call\n";
            // Reported: a chat turn's channels, and a thinking budget's control.
            infernix::RequestOptions turn;
            turn.execution.requested_output_tokens = 64;
            turn.execution.sampling.temperature    = 0.0F;
            const auto reply = engine.generate(engine.prepare(chat("What is 2 + 2? Answer briefly.")), turn);
            std::cout << "chat turn (" << reply.generated_token_ids.size() << " tokens): reasoning "
                      << nlohmann::json(reply.reasoning).dump() << ", content " << nlohmann::json(reply.content).dump()
                      << '\n';
            turn.execution.thinking.budget = 6;
            const auto capped = engine.generate(engine.prepare(chat("Plan a three-day trip to Rome.")), turn);
            std::cout << "thinking budget 6 (" << capped.generated_token_ids.size() << " tokens): applied "
                      << capped.thinking.applied << ", model thinking tokens " << capped.thinking.model_thinking_tokens
                      << ", injected " << capped.thinking.injected_tokens << "; reasoning "
                      << nlohmann::json(capped.reasoning).dump() << ", content "
                      << nlohmann::json(capped.content.substr(0, 160)).dump() << '\n';
        }
        {
            infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 7, true, 8));
            require_alone("prefill chunks of 7", engine, reference_tokens);
        }
        {
            // 3b. Prefill groups at the default chunk: three chat prompts, prepared first and submitted right after a
            //     900-token prompt (whose unit runs while they queue), are admitted together and prefill in one prompt
            //     call. Judged: each gives its solo tokens, and at least one unit ran in another lane's call.
            infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 0, true, 4));
            const Tokens blocker = long_prompt(engine, 900);
            std::vector<decltype(engine.prepare(chat(texts()[0])))> prompts;
            for (std::size_t i = 0; i < 3; ++i) { prompts.push_back(engine.prepare(chat(texts()[i]))); }
            const std::uint64_t before = engine.runtime_stats().host_work.prefill_shared_units;
            auto first = engine.submit(engine.prepare_tokens(blocker), greedy(2));
            std::vector<infernix::GenerationHandle> handles;
            for (std::size_t i = 0; i < 3; ++i) { handles.push_back(engine.submit(std::move(prompts[i]), sampled(i))); }
            for (std::size_t i = 0; i < 3; ++i) {
                require_same("prefill group, request " + std::to_string(i), reference_tokens[i],
                             handles[i].wait().generated_token_ids);
            }
            (void)first.wait();
            const std::uint64_t shared = engine.runtime_stats().host_work.prefill_shared_units - before;
            std::cout << "prefill groups (three prompts behind a 900-token prompt): " << shared
                      << " prefill units ran in another lane's prompt call\n";
            require(shared > 0, "prefill groups: no prompt joined another lane's prompt call");
        }
        if (::infernix::test::test_env("INFERNIX_INKLING2_NO_DSPARK") == nullptr) {
            // 7. DSpark: verification keeps a draft only when it equals the target's own draw at its position, so
            // speculative output is plain decoding's, token for token (greedy and sampled, auto and fixed lengths,
            // graphs and eager); C = 2 decodes plainly while still appending the drafter's context. Reported: the
            // acceptance.
            Tokens plain_long, plain_reasoning;
            infernix::RequestOptions long_greedy = greedy(160);
            // Parsed output: while the reply's reasoning is open every column samples under its reasoning ban.
            infernix::RequestOptions reasoning = greedy(160);
            reasoning.output.raw               = false;
            {
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 0, true, 1));
                plain_paths = engine.load_summary().fast_paths;
                plain_long = engine.generate(engine.prepare(chat(texts()[1])), long_greedy).generated_token_ids;
                plain_reasoning = engine.generate(engine.prepare(chat(texts()[0])), reasoning).generated_token_ids;
            }
            for (const bool automatic : {true, false}) {
                for (const bool graphs : {true, false}) {
                    if (!graphs && automatic) { continue; }
                    infernix::EngineOptions options = engine_options(artifact, 0, graphs, 2);
                    options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                    options.speculative.draft_tokens_auto = automatic;
                    options.speculative.draft_tokens      = 7;
                    infernix::Engine engine = infernix::test::start_engine(options);
                    const std::string label = std::string("dspark (") + (automatic ? "auto" : "7 drafts") +
                                              (graphs ? ", graphs" : ", eager") + ")";
                    require_same(label + ": greedy continuation of the golden prompt", continuation,
                                 engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids);
                    const auto result = engine.generate(engine.prepare(chat(texts()[1])), long_greedy);
                    require_same(label + ": a 160-token greedy reply", plain_long, result.generated_token_ids);
                    const auto parsed = engine.generate(engine.prepare(chat(texts()[0])), reasoning);
                    require_same(label + ": a 160-token parsed greedy reply (reasoning ban)", plain_reasoning,
                                 parsed.generated_token_ids);
                    std::cout << label << ": parsed reply " << parsed.speculative.rounds << " rounds, "
                              << parsed.speculative.accepted_tokens << " of " << parsed.speculative.drafted_tokens
                              << " drafts accepted, " << parsed.speculative.fallback_steps << " plain steps\n";
                    const infernix::SpeculativeStats& s = result.speculative;
                    std::cout << label << ": " << s.rounds << " rounds, " << s.drafted_tokens << " drafted, "
                              << s.accepted_tokens << " accepted ("
                              << (s.drafted_tokens == 0 ? 0.0 : 100.0 * s.accepted_tokens / s.drafted_tokens)
                              << " %), " << s.fallback_steps << " plain steps; accepted by position";
                    for (const auto n : s.accepted_per_position) { std::cout << ' ' << n; }
                    std::cout << '\n';
                    require_alone(label, engine, reference_tokens);
                    if (graphs && automatic) {
                        auto second = engine.submit(engine.prepare(chat(texts()[1])), sampled(1));
                        auto first  = engine.submit(engine.prepare(chat(texts()[0])), sampled(0));
                        require_same(label + ", C = 2, request 1", reference_tokens[1], second.wait().generated_token_ids);
                        require_same(label + ", C = 2, request 0", reference_tokens[0], first.wait().generated_token_ids);
                    }
                }
            }
            // 7b. Rounds of several rows draft together (decode_dspark_rows): four sampled requests at once, and the
            // 160-token greedy reply beside the parsed one (its reasoning ban, a row of its own), auto, auto with the
            // skewed deal (testing::set_skewed_dealing: rows verify none and all their drafts) and 7 drafts, give their
            // plain tokens; rounds of several rows must have drafted (testing::rows_drafted_together), auto's rows at
            // unequal widths and the skewed deal's rows empty and full (testing::dealing).
            for (const int mode : {0, 1, 2}) {
                const bool automatic = mode != 2;
                const bool skewed    = mode == 1;
                infernix::EngineOptions options = engine_options(artifact, 0, true, 4);
                options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens_auto = automatic;
                options.speculative.draft_tokens      = 7;
                infernix::models::inkling2::testing::set_skewed_dealing(skewed);
                infernix::Engine engine = infernix::test::start_engine(options);
                const std::string label =
                    std::string("dspark rows (") + (skewed ? "auto, skewed deal" : automatic ? "auto" : "7 drafts") + ")";
                const std::uint64_t together = infernix::models::inkling2::testing::rows_drafted_together();
                const infernix::models::inkling2::testing::Dealing dealt = infernix::models::inkling2::testing::dealing();
                std::vector<infernix::GenerationHandle> handles;
                for (std::size_t i = 0; i < texts().size(); ++i) {
                    handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                }
                std::vector<infernix::GenerationResult> results;
                for (std::size_t i = 0; i < handles.size(); ++i) {
                    results.push_back(handles[i].wait());
                    require_same(label + ", C = 4, request " + std::to_string(i), reference_tokens[i],
                                 results.back().generated_token_ids);
                }
                for (std::size_t i = 0; i < results.size(); ++i) {
                    const infernix::SpeculativeStats& s = results[i].speculative;
                    std::cout << label << ", C = 4, request " << i << ": " << s.rounds << " rounds, " << s.accepted_tokens
                              << " of " << s.drafted_tokens << " drafts accepted, " << s.fallback_steps << " plain steps\n";
                }
                const std::uint64_t drafted_together =
                    infernix::models::inkling2::testing::rows_drafted_together() - together;
                std::cout << label << ", C = 4: " << drafted_together << " rows drafted in rounds of several rows\n";
                require(drafted_together > 0, label + ": no round of several rows drafted");
                auto reply  = engine.submit(engine.prepare(chat(texts()[1])), long_greedy);
                auto parsed = engine.submit(engine.prepare(chat(texts()[0])), reasoning);
                const auto reply_result  = reply.wait();
                const auto parsed_result = parsed.wait();
                require_same(label + ", C = 2: a 160-token greedy reply", plain_long, reply_result.generated_token_ids);
                require_same(label + ", C = 2: a 160-token parsed greedy reply (reasoning ban)", plain_reasoning,
                             parsed_result.generated_token_ids);
                std::cout << label << ", C = 2: greedy reply " << reply_result.speculative.accepted_tokens << " of "
                          << reply_result.speculative.drafted_tokens << " drafts accepted, parsed reply "
                          << parsed_result.speculative.accepted_tokens << " of "
                          << parsed_result.speculative.drafted_tokens << "\n";
                const infernix::models::inkling2::testing::Dealing after = infernix::models::inkling2::testing::dealing();
                const std::uint64_t unequal = after.unequal_rounds - dealt.unequal_rounds;
                const std::uint64_t empty   = after.empty_rows - dealt.empty_rows;
                const std::uint64_t full    = after.full_rows - dealt.full_rows;
                std::cout << label << ": " << unequal << " rounds of unequal widths, " << empty << " rows verified none of "
                          << "their drafts, " << full << " all of them\n";
                if (automatic) { require(unequal > 0, label + ": no round dealt its rows unequal widths"); }
                if (skewed) { require(empty > 0 && full > 0, label + ": no row verified none or all of its drafts"); }
                infernix::models::inkling2::testing::set_skewed_dealing(false);
                if (automatic && !skewed) {
                    // 7d. A penalised row rides (CR-C15): a 160-token greedy reply with presence and frequency penalties
                    // beside the plain greedy reply gives its tokens alone and drafts nothing, while the rounds of the two
                    // still draft (before: one penalised row made every round plain).
                    infernix::RequestOptions penalised = greedy(160);
                    penalised.execution.sampling.presence_penalty  = 0.5F;
                    penalised.execution.sampling.frequency_penalty = 0.3F;
                    const Tokens alone = engine.generate(engine.prepare(chat(texts()[2])), penalised).generated_token_ids;
                    const std::uint64_t before = infernix::models::inkling2::testing::rows_drafted_together();
                    auto rider = engine.submit(engine.prepare(chat(texts()[2])), penalised);
                    auto plain = engine.submit(engine.prepare(chat(texts()[1])), long_greedy);
                    const auto rider_result = rider.wait();
                    const auto plain_result = plain.wait();
                    require_same(label + ", C = 2: a penalised reply beside a drafting one", alone,
                                 rider_result.generated_token_ids);
                    require_same(label + ", C = 2: the reply beside a penalised one", plain_long,
                                 plain_result.generated_token_ids);
                    const std::uint64_t together = infernix::models::inkling2::testing::rows_drafted_together() - before;
                    std::cout << label << ", C = 2 with a penalised row: " << together << " rows drafted in rounds of "
                              << "several rows; the penalised row drafted " << rider_result.speculative.drafted_tokens
                              << ", the other " << plain_result.speculative.accepted_tokens << " of "
                              << plain_result.speculative.drafted_tokens << " accepted\n";
                    require(rider_result.speculative.drafted_tokens == 0, label + ": the penalised row drafted");
                    require(together > 0, label + ": a penalised row made every round of the two plain");
                }
            }
            {
                // 7c. Prefill groups under DSpark (auto, graphs): two sampled prompts and the parsed reply (sampling its
                //     first token under its reasoning ban) queued behind a 900-token prompt prefill in one prompt call
                //     (the drafter's context rows appended for every lane in it). Judged: each gives its plain tokens, and
                //     at least one unit ran in another lane's call.
                infernix::EngineOptions options = engine_options(artifact, 0, true, 4);
                options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens_auto = true;
                infernix::Engine engine = infernix::test::start_engine(options);
                const Tokens blocker = long_prompt(engine, 900);
                auto p0 = engine.prepare(chat(texts()[0])), p1 = engine.prepare(chat(texts()[1]));
                auto p2 = engine.prepare(chat(texts()[0]));
                const std::uint64_t before = engine.runtime_stats().host_work.prefill_shared_units;
                auto first  = engine.submit(engine.prepare_tokens(blocker), greedy(2));
                auto zero   = engine.submit(std::move(p0), sampled(0));
                auto one    = engine.submit(std::move(p1), sampled(1));
                auto parsed = engine.submit(std::move(p2), reasoning);
                require_same("dspark prefill group, request 0", reference_tokens[0], zero.wait().generated_token_ids);
                require_same("dspark prefill group, request 1", reference_tokens[1], one.wait().generated_token_ids);
                require_same("dspark prefill group: a 160-token parsed greedy reply (reasoning ban)", plain_reasoning,
                             parsed.wait().generated_token_ids);
                (void)first.wait();
                const std::uint64_t shared = engine.runtime_stats().host_work.prefill_shared_units - before;
                std::cout << "dspark prefill groups (three prompts behind a 900-token prompt): " << shared
                          << " prefill units ran in another lane's prompt call\n";
                require(shared > 0, "dspark prefill groups: no prompt joined another lane's prompt call");
            }
            {
                // --lm-head-draft: the drafter reads a shortlist, and verification still decides every output. On an
                // artifact without a ranking the flag is refused (INFERNIX_INKLING2_RANKED=1: the artifact must have one).
                infernix::EngineOptions options       = engine_options(artifact, 0, true, 2);
                options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens_auto = true;
                options.speculative.draft_tokens      = 7;
                options.speculative.proposal_head     = infernix::ProposalHead::Optimized;
                std::unique_ptr<infernix::Engine> shortlisted;
                try {
                    shortlisted = std::make_unique<infernix::Engine>(infernix::test::start_engine(options));
                } catch (const std::exception& error) {
                    if (::infernix::test::test_env("INFERNIX_INKLING2_RANKED") != nullptr ||
                        std::string(error.what()).find("no token ranking") == std::string::npos) {
                        throw;
                    }
                    std::cout << "--lm-head-draft: refused on an artifact without a ranking\n";
                }
                if (shortlisted) {
                    infernix::Engine& engine = *shortlisted;
                    const auto result = engine.generate(engine.prepare(chat(texts()[1])), long_greedy);
                    require_same("--lm-head-draft: a 160-token greedy reply", plain_long, result.generated_token_ids);
                    require_same("--lm-head-draft: the same request again (from the prefix cache)", plain_long,
                                 engine.generate(engine.prepare(chat(texts()[1])), long_greedy).generated_token_ids);
                    require_same("--lm-head-draft: a parsed greedy reply (reasoning ban)", plain_reasoning,
                                 engine.generate(engine.prepare(chat(texts()[0])), reasoning).generated_token_ids);
                    require_alone("--lm-head-draft", engine, reference_tokens);
                    auto second = engine.submit(engine.prepare(chat(texts()[1])), sampled(1));
                    auto first  = engine.submit(engine.prepare(chat(texts()[0])), sampled(0));
                    require_same("--lm-head-draft, C = 2, request 1", reference_tokens[1], second.wait().generated_token_ids);
                    require_same("--lm-head-draft, C = 2, request 0", reference_tokens[0], first.wait().generated_token_ids);
                    const infernix::SpeculativeStats& s = result.speculative;
                    std::cout << "--lm-head-draft: " << s.rounds << " rounds, " << s.drafted_tokens << " drafted, "
                              << s.accepted_tokens << " accepted, " << s.fallback_steps << " plain steps\n";
                }
            }
            {
                // Under --a16-activations: DSpark (auto, graphs) gives the A16 route's plain tokens (its verify calls
                // run the experts at other widths than plain decoding).
                infernix::EngineOptions plain = engine_options(artifact, 0, true, 1);
                plain.expert_a16_activations  = true;
                Tokens a16_long;
                {
                    infernix::Engine engine = infernix::test::start_engine(plain);
                    a16_long = engine.generate(engine.prepare(chat(texts()[1])), long_greedy).generated_token_ids;
                }
                infernix::EngineOptions options       = plain;
                options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens_auto = true;
                options.speculative.draft_tokens      = 7;
                infernix::Engine engine = infernix::test::start_engine(options);
                const auto result = engine.generate(engine.prepare(chat(texts()[1])), long_greedy);
                require_same("dspark (auto, graphs), a16: a 160-token greedy reply", a16_long, result.generated_token_ids);
                const infernix::SpeculativeStats& s = result.speculative;
                std::cout << "dspark (auto, graphs), a16: " << s.rounds << " rounds, " << s.drafted_tokens << " drafted, "
                          << s.accepted_tokens << " accepted, " << s.fallback_steps << " plain steps\n";
            }
            {
                // Under --a8-activations (--spec auto's drafter beside it): DSpark (auto, graphs) gives the A8 route's
                // plain tokens (its verify calls run the 16-bit decode route at other widths than plain decoding, after the 8-bit
                // prompt calls).
                infernix::EngineOptions plain = engine_options(artifact, 0, true, 1);
                plain.a8_activations          = true;
                Tokens a8_long;
                {
                    infernix::Engine engine = infernix::test::start_engine(plain);
                    a8_long = engine.generate(engine.prepare(chat(texts()[1])), long_greedy).generated_token_ids;
                }
                infernix::EngineOptions options       = plain;
                options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens_auto = true;
                options.speculative.draft_tokens      = 7;
                infernix::Engine engine = infernix::test::start_engine(options);
                const auto result = engine.generate(engine.prepare(chat(texts()[1])), long_greedy);
                require_same("dspark (auto, graphs), a8: a 160-token greedy reply", a8_long, result.generated_token_ids);
                const infernix::SpeculativeStats& s = result.speculative;
                std::cout << "dspark (auto, graphs), a8: " << s.rounds << " rounds, " << s.drafted_tokens << " drafted, "
                          << s.accepted_tokens << " accepted, " << s.fallback_steps << " plain steps\n";
            }
        }
        {
            // Wide prefill calls (128 and 100 columns: the conv rings' history snapshot, the window's staging ring,
            // attention's groups) against 16 a call, on a prompt past the window.
            Tokens prompt;
            Tokens oracle_long, oracle_request;
            {
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 16, true, 1, kLongContext));
                prompt         = long_prompt(engine);
                oracle_long    = engine.generate(engine.prepare_tokens(prompt), greedy(16)).generated_token_ids;
                oracle_request = engine.generate(engine.prepare(chat(texts()[2])), sampled(2)).generated_token_ids;
            }
            for (const std::uint32_t chunk : {128U, 4096U}) { // 4096: the whole prompt in one call
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, chunk, true, 1, kLongContext));
                require_same("prefill chunks of " + std::to_string(chunk) + ": the long prompt's greedy continuation",
                             oracle_long, engine.generate(engine.prepare_tokens(prompt), greedy(16)).generated_token_ids);
            }
            {
                // Chunks of 100 while another request decodes: its prompt and decode rounds interleave with the wide
                // prefill calls.
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 100, true, 2, kLongContext));
                auto other = engine.submit(engine.prepare(chat(texts()[2])), sampled(2));
                auto mine  = engine.submit(engine.prepare_tokens(prompt), greedy(16));
                require_same("prefill chunks of 100 beside a decoding request: the long prompt", oracle_long,
                             mine.wait().generated_token_ids);
                require_same("prefill chunks of 100 beside a decoding request: the other request", oracle_request,
                             other.wait().generated_token_ids);
            }
            const std::vector<std::uint32_t> positions = {0, 15, 16, 99, 100, 127, 128, 1022, 1023, 1024, 1087,
                                                          1088, 1151, 1200, 2047, 2048, 2200, 2297, 2298};
            const std::vector<float> oracle = long_scores(artifact, 16, prompt, positions);
            for (const std::uint32_t chunk : {128U, 100U, 1000U, 4096U}) {
                const std::vector<float> wide = long_scores(artifact, chunk, prompt, positions);
                require(wide.size() == oracle.size(), "scoring: the logits' sizes differ");
                std::size_t differ = 0;
                for (std::size_t i = 0; i < oracle.size(); ++i) {
                    differ += std::memcmp(&oracle[i], &wide[i], 4) != 0 ? 1 : 0;
                }
                require(differ == 0, "scoring the long prompt in chunks of " + std::to_string(chunk) + ": " +
                                         std::to_string(differ) + " logits differ from chunks of 16");
                std::cout << "scoring the long prompt in chunks of " << chunk << ": " << positions.size()
                          << " logits rows equal chunks of 16 byte for byte\n";
            }
        }
        for (const infernix::SpeculativeBackend backend : {infernix::SpeculativeBackend::None, infernix::SpeculativeBackend::DSpark}) {
            // 5a. screened-lm-head, registered on the default route: greedy, top-20 and nucleus requests get the whole head's tokens, and each
            // the same ones beside requests that read the whole head (the whole vocabulary, a presence penalty).
            const std::string name = std::string("screened-lm-head, ") + (backend == infernix::SpeculativeBackend::None ? "plain" : "DSpark");
            infernix::EngineOptions options       = engine_options(artifact, 0, true, 4);
            options.speculative.backend           = backend;
            options.speculative.draft_tokens_auto = backend != infernix::SpeculativeBackend::None;
            const auto draw = [](std::size_t i, const std::function<void(infernix::SamplingOverrides&)>& set) {
                infernix::RequestOptions o = sampled(i);
                o.execution.requested_output_tokens = 72;
                set(o.execution.sampling);
                return o;
            };
            const auto quiet = [&](std::size_t i) { // the requests that draw over the screen
                return i == 0   ? greedy(72)
                       : i == 1 ? draw(i, [](auto&) {})
                       : i == 2 ? draw(i, [](auto& s) { s.temperature = 0.7F, s.top_p = 0.9F; })
                                : draw(i, [](auto& s) { s.top_k = 5; });
            };
            std::vector<Tokens> whole;
            {
                infernix::EngineOptions without = options;
                without.fast_path_exclusions    = {infernix::FastPath::ScreenedLmHead};
                infernix::Engine engine         = infernix::test::start_engine(without);
                for (std::size_t i = 0; i < texts().size(); ++i) {
                    whole.push_back(engine.generate(engine.prepare(chat(texts()[i])), quiet(i)).generated_token_ids);
                }
            }
            infernix::Engine engine = infernix::test::start_engine(options);
            const std::vector<std::string> paths = engine.load_summary().fast_paths;
            require(std::find(paths.begin(), paths.end(), "screened-lm-head") != paths.end(), name + ": not selected on the default route");
            for (std::size_t i = 0; i < texts().size(); ++i) {
                require_same(name + ": request " + std::to_string(i) + " alone against the whole head", whole[i],
                             engine.generate(engine.prepare(chat(texts()[i])), quiet(i)).generated_token_ids);
            }
            for (std::size_t i = 0; i < texts().size(); ++i) {
                auto vocabulary = engine.submit(engine.prepare(chat(texts()[(i + 1) % 4])), draw(i, [](auto& s) { s.top_k = 0; }));
                auto penalised  = engine.submit(engine.prepare(chat(texts()[(i + 2) % 4])), draw(i, [](auto& s) { s.presence_penalty = 0.5F; }));
                auto beside     = engine.submit(engine.prepare(chat(texts()[(i + 3) % 4])), quiet((i + 3) % 4));
                auto own        = engine.submit(engine.prepare(chat(texts()[i])), quiet(i));
                require_same(name + ": request " + std::to_string(i) + " beside the whole head's", whole[i], own.wait().generated_token_ids);
                require_same(name + ": its neighbour", whole[(i + 3) % 4], beside.wait().generated_token_ids);
                (void)vocabulary.wait(), (void)penalised.wait();
            }
            std::cout << name << ": the whole head's tokens, alone and beside requests that read it whole\n";
        }
        {
            // 6. --q8-weights (8-bit weights: approximate) and --a16-activations (16-bit expert activations: another
            // arithmetic), each giving other tokens than the default's: the variant's own reference (no graphs, chunks of
            // 16, one request at a time) and every other configuration must agree, as above. --q8-weights is refused
            // with --reproducible; --a16-activations is not, and gives its reference's tokens there. The prefill
            // chunks of 7 and the long prompt's chunks of 4,096 run for the weight and activation variants (chunks);
            // a KV format's long-prompt chunking is the 10,000-token prompt's pair in 8 (prompt-pv16, a candidate path
            // only this variant runs, takes them too).
            const auto variant = [&](const std::string& name, const std::string& flag, bool reproducible,
                                     const std::function<void(infernix::EngineOptions&)>& set, bool chunks) {
                const auto make = [&](std::uint32_t chunk, bool graphs, std::uint32_t concurrency,
                                      std::uint32_t context = kContext) {
                    infernix::EngineOptions options = engine_options(artifact, chunk, graphs, concurrency, context);
                    set(options);
                    return options;
                };
                std::vector<Tokens> reference;
                Tokens greedy8;
                std::vector<std::string> reference_paths;
                {
                    infernix::Engine engine = infernix::test::start_engine(make(16, false, 1));
                    reference_paths = engine.load_summary().fast_paths;
                    // The host's model reuse (EngineHost): q8's weights are not the default's, so its reference loads.
                    require(name != "q8" || infernix::test::fresh_starts() || !engine.load_summary().weights_reused,
                            "q8: the reference took the default route's weights from the host");
                    greedy8 = engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids;
                    std::size_t same = 0;
                    while (same < greedy8.size() && same < continuation.size() && greedy8[same] == continuation[same]) {
                        ++same;
                    }
                    std::cout << name << ": the golden prompt's greedy continuation agrees with the default's for " << same
                              << " of 8 tokens (reported)\n";
                    reference = alone(engine);
                    for (std::size_t i = 0; i < reference.size(); ++i) {
                        std::size_t at = 0;
                        while (at < reference[i].size() && at < reference_tokens[i].size() &&
                               reference[i][at] == reference_tokens[i][at]) {
                            ++at;
                        }
                        std::cout << name << ": sampled request " << i << " agrees with the default's for " << at << " of "
                                  << reference_tokens[i].size() << " tokens (reported)\n";
                    }
                }
                bool same_weights = true; // the start before the next one loaded what that one needs
                {
                    infernix::EngineOptions strict = make(16, false, 1);
                    strict.fast_paths              = false;
                    // The variant's registered paths (prompt-int8-scores with --kv-dtype int8, expert-a4-residual-3 with
                    // --a16-activations) as candidates, so the arms compute alike: the reference Engine's (the same options).
                    if (strict.kv_cache == infernix::KvCacheStorage::Int8Group64 || strict.expert_a16_activations) {
                        for (const std::string& name : reference_paths) {
                            for (const infernix::FastPath path : infernix::kFastPaths) {
                                if (name == infernix::fast_path_name(path) &&
                                    std::find(strict.fast_path_candidates.begin(), strict.fast_path_candidates.end(), path) ==
                                        strict.fast_path_candidates.end()) {
                                    strict.fast_path_candidates.push_back(path);
                                }
                            }
                        }
                    }
                    if (reproducible) {
                        // The default route's screen of the head (screened-lm-head) belongs to the loaded weights.
                        const auto& taken = strict.fast_path_candidates;
                        same_weights      = std::find(reference_paths.begin(), reference_paths.end(), "screened-lm-head") == reference_paths.end() ||
                                       std::find(taken.begin(), taken.end(), infernix::FastPath::ScreenedLmHead) != taken.end();
                        infernix::Engine engine = infernix::test::start_engine(strict);
                        require_same(name + ", --reproducible: greedy continuation", greedy8,
                                     engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids);
                        std::cout << flag << " with --reproducible: accepted\n";
                    } else {
                        bool threw = false;
                        try {
                            infernix::Engine engine = infernix::test::start_engine(strict);
                        } catch (const std::invalid_argument& e) {
                            threw = std::string(e.what()).find(flag) != std::string::npos;
                        }
                        require(threw, flag + " was accepted on the reproducible route");
                        std::cout << flag << " with --reproducible: refused\n";
                    }
                }
                {
                    infernix::Engine engine = infernix::test::start_engine(make(16, true, 8));
                    // The same weights as the start's before it: taken from the host, not loaded again.
                    require(infernix::test::fresh_starts() || engine.load_summary().weights_reused == same_weights,
                            name + (same_weights ? ", graphs: the start loaded the weights the host kept for it again"
                                                 : ", graphs: the start took weights without the head's screen from the host"));
                    require_same(name + ", graphs: greedy continuation", greedy8,
                                 engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids);
                    require_alone(name + ", graphs alone", engine, reference);
                    std::vector<infernix::GenerationHandle> handles;
                    for (std::size_t i = texts().size(); i-- > 0;) {
                        handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                    }
                    for (std::size_t j = 0; j < handles.size(); ++j) {
                        const std::size_t i = texts().size() - 1 - j;
                        require_same(name + ", C = 4, request " + std::to_string(i), reference[i],
                                     handles[j].wait().generated_token_ids);
                    }
                }
                if (!chunks) { return; }
                {
                    infernix::Engine engine = infernix::test::start_engine(make(7, true, 8));
                    require_alone(name + ", prefill chunks of 7", engine, reference);
                }
                Tokens long_ids, long_greedy;
                {
                    infernix::Engine engine = infernix::test::start_engine(make(16, true, 1, kLongContext));
                    long_ids    = long_prompt(engine);
                    long_greedy = engine.generate(engine.prepare_tokens(long_ids), greedy(16)).generated_token_ids;
                }
                {
                    infernix::Engine engine = infernix::test::start_engine(make(4096, true, 1, kLongContext));
                    require_same(name + ", prefill chunks of 4096: the long prompt's greedy continuation", long_greedy,
                                 engine.generate(engine.prepare_tokens(long_ids), greedy(16)).generated_token_ids);
                }
            };
            variant("q8", "--q8-weights", false, [](infernix::EngineOptions& o) { o.q8_weights = true; }, true);
            variant(
                "a16", "--a16-activations", true, [](infernix::EngineOptions& o) { o.expert_a16_activations = true; }, true);
            // The prompt attention's candidate paths (--fast-path; accepted with --reproducible): INT8 scores over the INT8 KV pool, and
            // both at once.
            const auto candidate = [](std::initializer_list<infernix::FastPath> paths) {
                return [paths = std::vector<infernix::FastPath>(paths)](infernix::EngineOptions& o) {
                    o.kv_cache             = infernix::KvCacheStorage::Int8Group64;
                    o.fast_path_candidates = paths;
                };
            };
            variant("prompt-int8-scores", "--fast-path", true, candidate({infernix::FastPath::PromptInt8Scores}), false);
            variant("prompt-int8-scores + prompt-pv16", "--fast-path", true,
                    candidate({infernix::FastPath::PromptInt8Scores, infernix::FastPath::PromptPv16}),
                    true); // prompt-pv16 runs in this variant alone: its chunk widths too
            variant(
                "q8 + a16", "--q8-weights", false,
                [](infernix::EngineOptions& o) {
                    o.q8_weights             = true;
                    o.expert_a16_activations = true;
                },
                true);
            // --a8-activations (8-bit activations in prompt calls: the dense projections, the head and the NVFP4 experts;
            // implies --q8-weights): request-invariant like the others, refused with --reproducible.
            variant("a8", "--a8-activations", false, [](infernix::EngineOptions& o) { o.a8_activations = true; }, true);

            // 8. --kv-dtype: the full visits' pools in a quantized format (the sliding windows INT8, bf16p's packed),
            // deterministic and request-invariant, so accepted with --reproducible: the variant's checks above; DSpark
            // (auto, graphs) gives the format's plain tokens; a 10,000-token prompt's greedy continuation is the same in
            // chunks of 4,096 and 1,000. Reported: how long the format's tokens agree with BF16's.
            constexpr std::size_t kTenThousand    = 10000;
            constexpr std::uint32_t kTenThousandContext = 10240 + 256;
            Tokens ten_k, bf16_ten_k, bf16_long_reply;
            {
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 4096, true, 1, kTenThousandContext));
                ten_k      = long_prompt(engine, kTenThousand);
                bf16_ten_k = engine.generate(engine.prepare_tokens(ten_k), greedy(32)).generated_token_ids;
                bf16_long_reply = engine.generate(engine.prepare(chat(texts()[1])), greedy(160)).generated_token_ids;
            }
            // 8a. The prefill units at long context (Program::wave_unit: units cut by the prompt attention's waves, mostly 4,032
            // columns): a 25,400-token prompt continues as in chunks of 1,000 (every chunk gives the same bits).
            // 8c. prompt-int8-scores is registered for --kv-dtype int8 on the default route (LoadSummary::fast_paths), left out by
            // --reproducible and by --no-fast-path, and not registered for bf16 pools or with --a16-activations;
            // expert-a4-residual-3 is registered for --a16-activations alone, left out by --reproducible and by --no-fast-path.
            // The default route's bf16 and int8 selections are read from Engines of those options the test starts anyway
            // (bf16: 7's plain Engine; int8: the format loop's below).
            const auto has_path = [](const std::vector<std::string>& paths, const char* path) {
                return std::find(paths.begin(), paths.end(), path) != paths.end();
            };
            const auto has_int8_scores = [&](const std::vector<std::string>& paths) {
                return has_path(paths, "prompt-int8-scores");
            };
            {
                const auto selected = [&](const std::function<void(infernix::EngineOptions&)>& set) {
                    infernix::EngineOptions o = engine_options(artifact, 0, true, 1);
                    set(o);
                    const std::vector<std::string> paths = infernix::test::start_engine(o).load_summary().fast_paths;
                    return std::pair<bool, bool>{has_int8_scores(paths), has_path(paths, "expert-a4-residual-3")};
                };
                const std::pair<bool, bool> none{false, false};
                require(selected([](infernix::EngineOptions& o) {
                            o.kv_cache   = infernix::KvCacheStorage::Int8Group64;
                            o.fast_paths = false;
                        }) == none,
                        "--reproducible kept prompt-int8-scores");
                require(selected([](infernix::EngineOptions& o) {
                            o.kv_cache             = infernix::KvCacheStorage::Int8Group64;
                            o.fast_path_exclusions = {infernix::FastPath::PromptInt8Scores};
                        }) == none,
                        "--no-fast-path prompt-int8-scores kept it");
                require(plain_paths ? !has_int8_scores(*plain_paths) && !has_path(*plain_paths, "expert-a4-residual-3")
                                    : selected([](infernix::EngineOptions&) {}) == none,
                        "a fast path was selected with bf16 pools");
                require(selected([](infernix::EngineOptions& o) { o.expert_a16_activations = true; }) ==
                            std::pair<bool, bool>{false, true},
                        "--a16-activations does not select expert-a4-residual-3 alone");
                require(selected([](infernix::EngineOptions& o) {
                            o.expert_a16_activations = true;
                            o.fast_paths             = false;
                        }) == none,
                        "--reproducible kept expert-a4-residual-3");
                require(selected([](infernix::EngineOptions& o) {
                            o.expert_a16_activations = true;
                            o.fast_path_exclusions   = {infernix::FastPath::ExpertA4Residual3};
                        }) == none,
                        "--no-fast-path expert-a4-residual-3 kept it");
                std::cout << "expert-a4-residual-3: registered for --a16-activations alone, left out by --reproducible and "
                             "--no-fast-path\n";
            }
            {
                constexpr std::size_t kUnitsPrompt     = 25400;
                constexpr std::uint32_t kUnitsContext  = 25600 + 256;
                Tokens units_prompt, units_default;
                {
                    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 0, true, 1, kUnitsContext));
                    units_prompt  = long_prompt(engine, kUnitsPrompt);
                    units_default = engine.generate(engine.prepare_tokens(units_prompt), greedy(16)).generated_token_ids;
                }
                infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, 1000, true, 1, kUnitsContext));
                require_same("a 25,400-token prompt: the default prefill units = chunks of 1,000", units_default,
                             engine.generate(engine.prepare_tokens(units_prompt), greedy(16)).generated_token_ids);
            }
            for (const infernix::KvCacheStorage storage :
                 {infernix::KvCacheStorage::Int8Group64, infernix::KvCacheStorage::Fp8E4M3Row256,
                  infernix::KvCacheStorage::Nvfp4Group16, infernix::KvCacheStorage::Fp8KeyNvfp4Value,
                  infernix::KvCacheStorage::Q4KeyVq2Value,
                  infernix::KvCacheStorage::Bf16Packed}) {
                const std::string name = std::string("kv ") + infernix::kv_cache_cli_name(storage);
                const bool lossless    = storage == infernix::KvCacheStorage::Bf16Packed; // bf16's bits
                const auto set = [storage](infernix::EngineOptions& o) { o.kv_cache = storage; };
                variant(name, "--kv-dtype", true, set, false);
                infernix::EngineOptions plain = engine_options(artifact, 0, true, 1);
                set(plain);
                Tokens plain_reply;
                std::vector<Tokens> plain_sampled;
                {
                    infernix::Engine engine = infernix::test::start_engine(plain);
                    if (storage == infernix::KvCacheStorage::Int8Group64) {
                        require(has_int8_scores(engine.load_summary().fast_paths),
                                "prompt-int8-scores is not selected on the default route with --kv-dtype int8");
                        std::cout << "prompt-int8-scores: registered for --kv-dtype int8, left out by --reproducible and "
                                     "--no-fast-path\n";
                    }
                    plain_reply = engine.generate(engine.prepare(chat(texts()[1])), greedy(160)).generated_token_ids;
                    plain_sampled = alone(engine);
                    if (lossless) {
                        require_same(name + ": the golden continuation", continuation,
                                     engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids);
                        require_alone(name + " alone = bf16", engine, reference_tokens);
                    }
                }
                if (lossless) {
                    require_same(name + ": a 160-token greedy reply = bf16's", bf16_long_reply, plain_reply);
                } else {
                    std::cout << name << ": a 160-token greedy reply agrees with BF16's for "
                              << agree(plain_reply, bf16_long_reply) << " tokens (reported)\n";
                }
                Tokens ten_k_reply;
                for (const std::uint32_t chunk : {4096U, 1000U}) {
                    infernix::EngineOptions options = engine_options(artifact, chunk, true, 1, kTenThousandContext);
                    set(options);
                    infernix::Engine engine = infernix::test::start_engine(options);
                    const Tokens reply = engine.generate(engine.prepare_tokens(ten_k), greedy(32)).generated_token_ids;
                    if (chunk == 4096U) {
                        ten_k_reply = reply;
                        if (lossless) {
                            require_same(name + ": the 10,000-token prompt's greedy continuation = bf16's", bf16_ten_k, reply);
                        } else {
                            std::cout << name << ": the 10,000-token prompt's greedy continuation agrees with BF16's for "
                                      << agree(reply, bf16_ten_k) << " of 32 tokens (reported)\n";
                        }
                    } else {
                        require_same(name + ": the 10,000-token prompt in chunks of 1,000 = 4,096", ten_k_reply, reply);
                    }
                }
                // The format's plain Engines first, then its drafting ones: the host's model reuse (EngineHost) loads
                // the weights once for each.
                infernix::EngineOptions spec          = plain;
                spec.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                spec.speculative.draft_tokens_auto = true;
                spec.speculative.draft_tokens      = 7;
                {
                    infernix::Engine engine = infernix::test::start_engine(spec);
                    const auto result = engine.generate(engine.prepare(chat(texts()[1])), greedy(160));
                    require_same(name + ", dspark (auto, graphs): a 160-token greedy reply", plain_reply,
                                 result.generated_token_ids);
                    const infernix::SpeculativeStats& s = result.speculative;
                    std::cout << name << ", dspark (auto, graphs): " << s.rounds << " rounds, " << s.accepted_tokens
                              << " of " << s.drafted_tokens << " drafts accepted\n";
                }
                {
                    // 7b under the format: the four sampled requests at once draft in rounds of several rows and give
                    // the format's plain tokens.
                    infernix::EngineOptions rows = engine_options(artifact, 0, true, 4);
                    set(rows);
                    rows.speculative = spec.speculative;
                    infernix::Engine engine = infernix::test::start_engine(rows);
                    const std::uint64_t together = infernix::models::inkling2::testing::rows_drafted_together();
                    std::vector<infernix::GenerationHandle> handles;
                    for (std::size_t i = 0; i < texts().size(); ++i) {
                        handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                    }
                    for (std::size_t i = 0; i < handles.size(); ++i) {
                        require_same(name + ", dspark rows, C = 4, request " + std::to_string(i), plain_sampled[i],
                                     handles[i].wait().generated_token_ids);
                    }
                    require(infernix::models::inkling2::testing::rows_drafted_together() > together,
                            name + ", dspark rows: no round of several rows drafted");
                }
                if (storage == infernix::KvCacheStorage::Int8Group64) {
                    // The widest round: eight requests with 7 drafts each (8 x 8 = 64 verify columns, every sample
                    // chunk), INT8 pools (the owner's format).
                    infernix::EngineOptions rows = engine_options(artifact, 0, true, 8);
                    set(rows);
                    rows.speculative                   = spec.speculative;
                    rows.speculative.draft_tokens_auto = false;
                    infernix::Engine engine = infernix::test::start_engine(rows);
                    const std::uint64_t together = infernix::models::inkling2::testing::rows_drafted_together();
                    std::vector<infernix::GenerationHandle> handles;
                    for (int copy = 0; copy < 2; ++copy) {
                        for (std::size_t i = 0; i < texts().size(); ++i) {
                            handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                        }
                    }
                    for (std::size_t j = 0; j < handles.size(); ++j) {
                        require_same(name + ", dspark rows (7 drafts), C = 8, request " + std::to_string(j),
                                     plain_sampled[j % texts().size()], handles[j].wait().generated_token_ids);
                    }
                    std::cout << name << ", dspark rows (7 drafts), C = 8: "
                              << infernix::models::inkling2::testing::rows_drafted_together() - together
                              << " rows drafted in rounds of several rows\n";
                    require(infernix::models::inkling2::testing::rows_drafted_together() > together,
                            name + ", dspark rows (7 drafts), C = 8: no round of several rows drafted");
                }
            }

            // 8b. --kv-window-dtype: the sliding windows' format apart from the pools'. A run gives the golden prompt's
            // continuation, the four sampled requests at once in reverse order (C = 4, graphs), a 160-token greedy reply
            // plain and under DSpark (auto, graphs: the same), and the 10,000-token prompt's greedy continuation in
            // chunks of 4,096 (and of 1,000, the same, for int8 windows over bf16 pools; every pool format runs that
            // pair in 8). bf16 and bf16p windows hold the same values, so the two over one
            // pool give the same tokens: bf16's over bf16 and bf16p pools, each other's over int8 and k4v2 pools. int8
            // windows over bf16 pools (other bits) run the variant's checks (6) and a run of their own.
            struct WindowRun {
                Tokens golden;
                std::vector<Tokens> sampled;
                Tokens reply;
                Tokens ten_k;
            };
            const auto window_run = [&](infernix::KvCacheStorage pool, infernix::KvCacheStorage window,
                                        bool thousand) {
                const std::string name = std::string("kv ") + infernix::kv_cache_cli_name(pool) + " with " +
                                         infernix::kv_cache_cli_name(window) + " windows";
                const auto set = [&](infernix::EngineOptions& o) {
                    o.kv_cache        = pool;
                    o.kv_window_cache = window;
                };
                WindowRun out;
                infernix::EngineOptions plain = engine_options(artifact, 0, true, 4);
                set(plain);
                {
                    infernix::Engine engine = infernix::test::start_engine(plain);
                    out.golden = engine.generate(engine.prepare_tokens(prompt), greedy(8)).generated_token_ids;
                    std::vector<infernix::GenerationHandle> handles;
                    for (std::size_t i = texts().size(); i-- > 0;) {
                        handles.push_back(engine.submit(engine.prepare(chat(texts()[i])), sampled(i)));
                    }
                    out.sampled.resize(texts().size());
                    for (std::size_t j = 0; j < handles.size(); ++j) {
                        out.sampled[texts().size() - 1 - j] = handles[j].wait().generated_token_ids;
                    }
                    out.reply = engine.generate(engine.prepare(chat(texts()[1])), greedy(160)).generated_token_ids;
                }
                for (const std::uint32_t chunk : {4096U, 1000U}) {
                    if (chunk == 1000U && !thousand) { break; }
                    infernix::EngineOptions options = engine_options(artifact, chunk, true, 1, kTenThousandContext);
                    set(options);
                    infernix::Engine engine = infernix::test::start_engine(options);
                    const Tokens reply = engine.generate(engine.prepare_tokens(ten_k), greedy(32)).generated_token_ids;
                    if (chunk == 4096U) {
                        out.ten_k = reply;
                    } else {
                        require_same(name + ": the 10,000-token prompt in chunks of 1,000 = 4,096", out.ten_k, reply);
                    }
                }
                infernix::EngineOptions spec          = engine_options(artifact, 0, true, 1);
                set(spec);
                spec.speculative.backend           = infernix::SpeculativeBackend::DSpark;
                spec.speculative.draft_tokens_auto = true;
                spec.speculative.draft_tokens      = 7;
                {
                    infernix::Engine engine = infernix::test::start_engine(spec);
                    const auto result = engine.generate(engine.prepare(chat(texts()[1])), greedy(160));
                    require_same(name + ", dspark (auto, graphs): a 160-token greedy reply", out.reply,
                                 result.generated_token_ids);
                    std::cout << name << ", dspark (auto, graphs): " << result.speculative.accepted_tokens << " of "
                              << result.speculative.drafted_tokens << " drafts accepted\n";
                }
                return out;
            };
            const auto same_run = [&](const std::string& label, const WindowRun& a, const WindowRun& b) {
                require_same(label + ": the golden continuation", a.golden, b.golden);
                for (std::size_t i = 0; i < a.sampled.size(); ++i) {
                    require_same(label + ": C = 4, request " + std::to_string(i), a.sampled[i], b.sampled[i]);
                }
                require_same(label + ": a 160-token greedy reply", a.reply, b.reply);
                require_same(label + ": the 10,000-token prompt's greedy continuation", a.ten_k, b.ten_k);
            };
            using infernix::KvCacheStorage;
            const WindowRun bf16_run{continuation, reference_tokens, bf16_long_reply, bf16_ten_k};
            same_run("kv bf16 with bf16p windows = bf16", window_run(KvCacheStorage::BFloat16, KvCacheStorage::Bf16Packed, false),
                     bf16_run);
            same_run("kv bf16p with bf16 windows = bf16", window_run(KvCacheStorage::Bf16Packed, KvCacheStorage::BFloat16, false),
                     bf16_run);
            same_run("kv int8: bf16p windows = bf16 windows",
                     window_run(KvCacheStorage::Int8Group64, KvCacheStorage::Bf16Packed, false),
                     window_run(KvCacheStorage::Int8Group64, KvCacheStorage::BFloat16, false));
            same_run("kv k4v2: bf16p windows = bf16 windows",
                     window_run(KvCacheStorage::Q4KeyVq2Value, KvCacheStorage::Bf16Packed, false),
                     window_run(KvCacheStorage::Q4KeyVq2Value, KvCacheStorage::BFloat16, false));
            variant(
                "kv bf16 with int8 windows", "--kv-window-dtype", true,
                [](infernix::EngineOptions& o) { o.kv_window_cache = infernix::KvCacheStorage::Int8Group64; }, false);
            const WindowRun int8_windows = window_run(KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, true);
            std::cout << "kv bf16 with int8 windows: a 160-token greedy reply agrees with BF16's for "
                      << agree(int8_windows.reply, bf16_long_reply) << " tokens (reported)\n";
        }
        {
            // Engine::plan: the readings are filled, a start that fits says so with its VRAM left, and an explicit
            // configuration that cannot fit (a KV pool of eight 262,144-token contexts) is refused with an error.
            infernix::EngineOptions fits = engine_options(artifact, 16, false, 1);
            // The model the host kept is freed first: Engine::plan reads the free memory as a start does.
            infernix::test::engine_host().release();
            const infernix::EnginePlan plan = infernix::Engine::plan(fits);
            require(plan.fits && plan.error.empty() && !plan.gpu.name.empty() && plan.gpu.free_bytes != 0 &&
                        plan.ram.total_bytes != 0 && plan.vram.left_bytes != 0,
                    "plan: a start that fits is reported with its readings and VRAM left (" + plan.error + ")");
            infernix::EngineOptions too_big = fits;
            too_big.max_context             = 262144;
            too_big.max_concurrency         = 8;
            too_big.kv_capacity             = infernix::KvCapacityPolicy::explicit_capacity(8U * 262144U);
            const infernix::EnginePlan refused = infernix::Engine::plan(too_big);
            require(!refused.fits && !refused.error.empty(), "plan: eight lanes of 262,144 tokens were reported to fit");
            // --max-context auto beside that explicit pool: the start allocates the whole pool whatever the context,
            // so no context fits (a context sized against one lane's pool was reported, which the start then refused).
            infernix::EngineOptions auto_big = too_big;
            auto_big.max_context_auto        = true;
            const infernix::EnginePlan auto_refused = infernix::Engine::plan(auto_big);
            require(!auto_refused.fits && !auto_refused.max_context,
                    "plan: --max-context auto found a context beside an explicit KV pool that does not fit");
            // RX-1040: an explicit Host tier below one snapshot image and two spare slabs fits the RAM but the start's
            // prefix cache refuses it, so the plan refuses it too; the 2 GiB tier of engine_options fits.
            infernix::EngineOptions tiny_tier = fits;
            tiny_tier.context_cache.host_capacity_bytes = std::size_t{1} << 20U;
            const infernix::EnginePlan tiny_refused     = infernix::Engine::plan(tiny_tier);
            require(!tiny_refused.fits && tiny_refused.error.find("too small for the Inkling 2 prefix cache") != std::string::npos,
                    "plan: a 1 MiB Host tier was reported to fit (" + tiny_refused.error + ")");
            // RX-873: a --chat-template file that cannot be read fails the start, so the plan refuses it too.
            infernix::EngineOptions no_template = fits;
            no_template.chat_template_path      = "does-not-exist.jinja";
            const infernix::EnginePlan template_refused = infernix::Engine::plan(no_template);
            require(!template_refused.fits && template_refused.error.find("chat template") != std::string::npos,
                    "plan: a missing --chat-template file was reported to fit (" + template_refused.error + ")");
            std::cout << "plan: fits with " << (plan.vram.left_bytes >> 20U) << " MiB left; eight 262K lanes refused: "
                      << refused.error << '\n';
        }
        {
            // ScoreOptions::argmax_only (the token-ranking tool's device argmax): each position's top_k = 1 token.
            infernix::EngineOptions options = engine_options(artifact, 16, false, 1);
            options.purpose                 = infernix::EnginePurpose::CausalScoring;
            infernix::Engine engine = infernix::test::start_engine(options);
            infernix::ScoreOptions ranked, device;
            ranked.top_k       = 1;
            device.argmax_only = true;
            const Tokens by_host = engine.score_tokens(golden, 1, ranked).top_ids;
            require_same("scoring: argmax_only against top_k = 1", by_host, engine.score_tokens(golden, 1, device).top_ids);
            if (guard != nullptr) {
                infernix::ScoreOptions score;
                for (std::uint32_t p = 0; p < 31; ++p) { score.logits_positions.push_back(p); }
                const auto result = engine.score_tokens(golden, 1, score);
                std::ifstream file(guard, std::ios::binary);
                std::vector<float> want(result.logits.size());
                file.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(want.size() * 4));
                require(static_cast<bool>(file), "the guard file is shorter than 31 logits rows");
                std::size_t differ = 0;
                for (std::size_t i = 0; i < want.size(); ++i) {
                    differ += std::memcmp(&want[i], &result.logits[i], 4) != 0 ? 1 : 0;
                }
                require(differ == 0, "scoring: " + std::to_string(differ) + " logits differ from the forward test's");
                std::cout << "scoring: 31 logits rows equal the forward test's prompt route byte for byte\n";
            } else {
                std::cout << "scoring skipped: INFERNIX_INKLING2_PROMPT_LOGITS_GUARD is not set\n";
            }
            // A stalled MoE call fails the scores (the stall word is read after the window), and the next window
            // scores as before.
            namespace inkling_testing = infernix::models::inkling2::testing;
            inkling_testing::force_moe_stall(1);
            std::string error;
            try {
                (void)engine.score_tokens(golden, 1, ranked);
            } catch (const std::exception& e) { error = e.what(); }
            inkling_testing::force_moe_stall(0);
            require(error.find("down pass waited past its bound") != std::string::npos,
                    "scoring: a stalled MoE call did not fail the scores");
            require_same("scoring: after the stall", by_host, engine.score_tokens(golden, 1, ranked).top_ids);
            std::cout << "scoring: a stalled MoE call fails the scores; the next window scores as before\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
