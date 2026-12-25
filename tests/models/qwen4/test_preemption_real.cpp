// Qwen4 preemption on the real artifact (design §19.3.13). Skips unless INFERNIX_QWEN4_ARTIFACT
// names a Qwen4 artifact (INFERNIX_QWEN4_NGRAM: its n-gram volume, default <artifact>.ngram).
// INFERNIX_QWEN4_KV selects the KV storage (bf16, int8, fp8, nvfp4, k8v4, k4v2; default int8);
// INFERNIX_QWEN4_EXPERT_A4 (any value) runs NVIDIA FP4-Local's experts with 4-bit activations.
//
// Two lanes share a KV pool too small for both requests' full extents: each binds its prompt and
// grows per round, so the younger request is paused when the pool runs out and resumes once the
// older one finishes.
//
//   exact    Both requests publish to the prefix cache: the pause publishes the younger one's
//            state at its frontier and the resume restores it, so both outputs equal their solo
//            runs (greedy) and the younger request reports a snapshot restore.
//   replay   Neither request publishes (allow_prefix_reuse = false), so the paused one resumes by
//            replaying its ledger from the root without sampling. Which one is paused is the turn's:
//            the request first refused a unit owns it and pauses the other, the one whose pause
//            recomputes the fewest tokens (both replay here; resource-scheduling, "Service turns"),
//            and which lane is refused first depends on how its prefill and the other's rounds
//            interleave in time. (With the older request publishing, the younger one was expected
//            to be paused; when the younger one owned the turn the older one, whose pause recomputes
//            nothing, was paused instead, and the replay went unexercised: 2026-11-17, 5 of 5 MTP runs.)
//            The paused request's output keeps every token committed before the pause, completes at
//            full length and reports a replay restore; the tokens after the pause may differ from the
//            solo run (prefill arithmetic), which is reported. The other one equals its solo run.
//
// The DFlash2 mode (INFERNIX_QWEN4_DFLASH2 names the drafter companion) adds dflash2-pairs: the two
// residents decode in two-row DFlash2 rounds until the pause, so the exact scenario also checks that
// pair rounds and the drafter's ring across a pause and resume keep each request's solo tokens.
//
//   prompt   (plain mode) A decodes; B's long prompt binds the pool's last pages a few tokens
//            before A needs another, so B is paused inside its prompt. B publishes nothing, so it
//            resumes from the root, below the frontier the Engine had counted: it walks the prompt
//            again, reports each token once, and equals its solo run.
//
// The exact and replay scenarios hold every Host restore's copies 20 ms (testing::set_restore_delay): a paused
// request's blocks leave the Device for the other request, so its resume restores them from the Host, and a round
// that reads them without waiting for that restore would read them before they land every time, not only when the
// copy happens to lose the race (an exact resume decodes at once, with no prefill call to wait per layer).
//
//   penalties (plain mode) Chat turns thinking under a 16-token budget, greedy with presence and frequency penalties:
//            the forced thinking-close tokens count toward the penalties neither live nor in a resume's rebuilt counts
//            (only sampled tokens count, CU-03), so the paused B equals its solo run.
//
//   infernix_qwen4_preemption_real_test [--auto-pool] [--mtp] [--plain] [--dflash2] [--penalties]
//   (default: auto-pool, plain, penalties and MTP, and DFlash2 when INFERNIX_QWEN4_DFLASH2 is set)

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr std::uint32_t kPrompt  = 1024;
constexpr std::uint32_t kOutputs = 600;
// What each Host restore of the paired runs is held before its copies (testing::set_restore_delay).
constexpr std::uint32_t kRestoreDelayUs = 20'000;

// The restore delay for one scope.
struct RestoreDelay {
    RestoreDelay() { infernix::models::qwen4::testing::set_restore_delay(kRestoreDelayUs); }
    ~RestoreDelay() { infernix::models::qwen4::testing::set_restore_delay(0); }
    RestoreDelay(const RestoreDelay&)            = delete;
    RestoreDelay& operator=(const RestoreDelay&) = delete;
};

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

infernix::RequestOptions greedy(bool reuse) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = kOutputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

std::size_t common_prefix(const std::vector<infernix::TokenId>& a, const std::vector<infernix::TokenId>& b) {
    return static_cast<std::size_t>(std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), b.size())),
                                                  b.begin())
                                        .first -
                                    a.begin());
}

// The most a token after a Replay may lie below a cold prompt's best token, in nats of log-probability.
constexpr double kReplayMargin = 0.5;

enum class Mode { Plain, Mtp, DFlash2Pairs };

int run_mode(const char* artifact, const char* ngram, Mode mode, const char* drafter = nullptr) {
    const bool mtp = mode != Mode::Plain; // the drafter modes share their prompts
    std::printf("== %s\n", mode == Mode::Mtp            ? "MTP drafter (--spec mtp, 3 drafts)"
                           : mode == Mode::DFlash2Pairs ? "DFlash2 drafter (--spec dflash2, 3 drafts) with dflash2-pairs"
                                                        : "plain decode");
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    // 40 pages of 64 tokens: both prompts bind (2 x 17 pages) but both extents (2 x 26: 1,024 +
    // 600 tokens) do not, so the pool runs out about 190 tokens into the paired runs. The context is the pool's:
    // a fixed pool holds one request's whole context (RX-433).
    options.max_context          = 2560;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(2560);
    options.prefill_chunk        = 512;
    const char* kv               = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache             = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv)
                                                 : infernix::KvCacheStorage::Int8Group64;
    options.expert_a4_activations = ::infernix::test::test_env("INFERNIX_QWEN4_EXPERT_A4") != nullptr;
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.context_cache.host_capacity_bytes = 2ULL << 30;
    // Solo equality holds on the exact route (model-quality.md §6.1), where the default route's
    // q8-sliced-k and gdn-conv-fused couple a request to its round; pausing a resident is the
    // preemption path, and resuming from its published decode state is free-cache-resume.
    options.fast_paths           = false;
    options.fast_path_candidates = {infernix::FastPath::Preemption,
                                    infernix::FastPath::FreeCacheResume};
    if (mode == Mode::Mtp) {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    if (mode == Mode::DFlash2Pairs) {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
        options.fast_path_candidates.push_back(infernix::FastPath::DFlash2Pairs);
    }
    infernix::Engine engine(options, infernix::test::engine_host());
    const auto prompt_a = synthetic_tokens(kPrompt, mtp ? 11U : 1U);
    const auto prompt_b = synthetic_tokens(kPrompt, mtp ? 12U : 2U);
    int failures = 0;

    // Solo references (one resident at a time, no prefix reuse: cold call grids).
    const auto solo_a = engine.generate(engine.prepare_tokens(prompt_a), greedy(false)).generated_token_ids;
    const auto solo_b = engine.generate(engine.prepare_tokens(prompt_b), greedy(false)).generated_token_ids;
    failures += check(solo_a.size() == kOutputs && solo_b.size() == kOutputs, "solo runs generate every token");

    const RestoreDelay delay;
    // exact: both publish; B (younger) is paused and restored from its own published state.
    {
        const std::uint64_t restored = engine.runtime_stats().hybrid_host_restore_bytes;
        auto a = engine.submit(engine.prepare_tokens(prompt_a), greedy(true));
        auto b = engine.submit(engine.prepare_tokens(prompt_b), greedy(true));
        const infernix::GenerationResult ra = a.wait();
        const infernix::GenerationResult rb = b.wait();
        const std::uint64_t restores = engine.runtime_stats().hybrid_host_restore_bytes - restored;
        std::printf("  exact: %.1f MiB restored from the Host tier\n", static_cast<double>(restores) / (1 << 20));
        failures += check(restores > 0, "the resumes restore from the Host tier");
        std::printf("  exact: A preemptions %llu (snapshot restores %llu, replay restores %llu), B preemptions %llu, "
                    "snapshot restores %llu, replay restores %llu\n",
                    static_cast<unsigned long long>(ra.scheduling.preemptions),
                    static_cast<unsigned long long>(ra.scheduling.snapshot_restores),
                    static_cast<unsigned long long>(ra.scheduling.replay_restores),
                    static_cast<unsigned long long>(rb.scheduling.preemptions),
                    static_cast<unsigned long long>(rb.scheduling.snapshot_restores),
                    static_cast<unsigned long long>(rb.scheduling.replay_restores));
        failures += check(ra.scheduling.preemptions + rb.scheduling.preemptions >= 1, "the shared pool forces a pause");
        failures += check(ra.generated_token_ids == solo_a, "A equals its solo run (first difference at " +
                                                                std::to_string(common_prefix(ra.generated_token_ids, solo_a)) + ")");
        failures += check(rb.generated_token_ids == solo_b, "B equals its solo run across its pause (first difference at " +
                                                                std::to_string(common_prefix(rb.generated_token_ids, solo_b)) + ")");
        failures += check(rb.scheduling.preemptions == 0 || rb.scheduling.snapshot_restores >= 1,
                          "a paused publishing request resumes from its published state");
    }
    // replay: neither publishes, so the paused one's resume replays its ledger from the root.
    {
        auto a = engine.submit(engine.prepare_tokens(prompt_a), greedy(false));
        auto b = engine.submit(engine.prepare_tokens(prompt_b), greedy(false));
        const infernix::GenerationResult ra = a.wait();
        const infernix::GenerationResult rb = b.wait();
        std::printf("  replay: A preemptions %llu (replay restores %llu, replayed tokens %llu, tokens equal to solo %zu); "
                    "B preemptions %llu (replay restores %llu, replayed tokens %llu, tokens equal to solo %zu)\n",
                    static_cast<unsigned long long>(ra.scheduling.preemptions),
                    static_cast<unsigned long long>(ra.scheduling.replay_restores),
                    static_cast<unsigned long long>(ra.scheduling.replayed_tokens),
                    common_prefix(ra.generated_token_ids, solo_a),
                    static_cast<unsigned long long>(rb.scheduling.preemptions),
                    static_cast<unsigned long long>(rb.scheduling.replay_restores),
                    static_cast<unsigned long long>(rb.scheduling.replayed_tokens),
                    common_prefix(rb.generated_token_ids, solo_b));
        failures += check(ra.scheduling.preemptions + rb.scheduling.preemptions >= 1, "the shared pool forces a pause");
        // The tokens after a Replay: each is the model's own choice after the text before it, as a cold prompt over that text
        // reads it, to within what the two routes' rounding moves a near-tie (a Replay that rebuilt another state fails).
        const auto follows = [&](const std::string& label, const std::vector<infernix::TokenId>& prompt,
                                 const infernix::GenerationResult& result, const std::vector<infernix::TokenId>& solo) {
            if (result.scheduling.preemptions != 1) { return 0; } // the counts below are one pause's
            const auto kept = static_cast<std::size_t>(result.scheduling.replayed_tokens - kPrompt);
            int bad = check(kept > 0 && common_prefix(result.generated_token_ids, solo) >= kept,
                            label + ", paused, keeps the " + std::to_string(kept) + " tokens committed before its pause");
            double worst = 0.0;
            for (std::size_t i = kept; i < std::min<std::size_t>(kept + 12, result.generated_token_ids.size()); ++i) {
                std::vector<infernix::TokenId> forced = prompt;
                forced.insert(forced.end(), result.generated_token_ids.begin(), result.generated_token_ids.begin() + static_cast<std::ptrdiff_t>(i));
                infernix::RequestOptions options          = greedy(false);
                options.execution.requested_output_tokens = 1;
                options.execution.readout_tokens          = {result.generated_token_ids[i]};
                const infernix::GenerationResult read     = engine.generate(engine.prepare_tokens(forced), options);
                worst = std::max(worst, static_cast<double>(read.readout.value().top_logprob - read.readout->logprobs.at(0)));
            }
            std::printf("  replay: %s's 12 tokens after its pause lie at most %.4f nats below a cold prompt's best\n", label.c_str(), worst);
            return bad + check(worst <= kReplayMargin, label + ", paused, goes on as a cold prompt over its text would");
        };
        failures += follows("A", prompt_a, ra, solo_a);
        failures += follows("B", prompt_b, rb, solo_b);
        for (const auto& [label, result, solo] :
             {std::tuple<const char*, const infernix::GenerationResult&, const std::vector<infernix::TokenId>&>{"A", ra, solo_a},
              std::tuple<const char*, const infernix::GenerationResult&, const std::vector<infernix::TokenId>&>{"B", rb, solo_b}}) {
            if (result.scheduling.preemptions >= 1) {
                failures += check(result.scheduling.replay_restores >= 1 && result.scheduling.replayed_tokens >= kPrompt,
                                  std::string(label) + ", paused, resumes by replaying its ledger");
                failures += check(result.generated_token_ids.size() == kOutputs,
                                  std::string(label) + ", paused, completes every token");
            } else {
                failures += check(result.generated_token_ids == solo,
                                  std::string(label) + ", never paused, equals its solo run (first difference at " +
                                      std::to_string(common_prefix(result.generated_token_ids, solo)) + ")");
            }
        }
    }
    return failures;
}

int run_prompt_pause(const char* artifact, const char* ngram) {
    std::printf("== plain decode, B paused inside its prompt\n");
    // The pool is 62 pages of 64 tokens and the prefix cache's 2 lane pages: the 64 pages mapped at startup
    // (kKvBaseTokens), so no binding waits for the pool to grow from the expert frames (a refused growth defers a
    // fresh binding until the resident finishes). A (1,083 tokens) binds its prompt and one round: 17 pages,
    // through 1,088 positions; B (2,944 tokens) binds the other 47. A's round past 1,088 positions, about 4 tokens
    // into its decode, pauses B, the younger, a few of its 12 prefill calls in (one A round runs between calls).
    constexpr std::uint32_t kShort = 1083, kLong = 2944, kChunk = 256, kShortOutputs = 400, kLongOutputs = 32;
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.max_context          = 62U * 64U; // the pool's (RX-433); the long request's 2,976 tokens fit
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(62U * 64U);
    options.prefill_chunk        = kChunk;
    const char* kv               = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache             = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv)
                                                 : infernix::KvCacheStorage::Int8Group64;
    options.expert_a4_activations = ::infernix::test::test_env("INFERNIX_QWEN4_EXPERT_A4") != nullptr;
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.fast_paths           = false;
    options.fast_path_candidates = {infernix::FastPath::Preemption};
    infernix::Engine engine(options, infernix::test::engine_host());
    const auto prompt_a = synthetic_tokens(kShort, 21U);
    const auto prompt_b = synthetic_tokens(kLong, 22U);
    const auto request  = [](std::uint32_t outputs) {
        infernix::RequestOptions out = greedy(false);
        out.execution.requested_output_tokens = outputs;
        return out;
    };
    int failures = 0;
    const auto solo_b = engine.generate(engine.prepare_tokens(prompt_b), request(kLongOutputs)).generated_token_ids;

    // B publishes nothing, so its pause leaves no state behind and it resumes from the root.
    auto a = engine.submit(engine.prepare_tokens(prompt_a), request(kShortOutputs));
    auto b = engine.submit(engine.prepare_tokens(prompt_b), request(kLongOutputs));
    std::optional<infernix::GenerationResult> ra, rb;
    std::string error;
    try {
        ra = a.wait();
        rb = b.wait();
    } catch (const std::exception& failure) { error = failure.what(); }
    failures += check(error.empty() && ra && rb, "both requests complete" + (error.empty() ? "" : ": " + error));
    if (!rb) { return failures; }
    std::printf("  prompt: A preemptions %llu; B preemptions %llu, snapshot restores %llu, replay restores %llu, "
                "computed prefill %llu\n",
                static_cast<unsigned long long>(ra->scheduling.preemptions),
                static_cast<unsigned long long>(rb->scheduling.preemptions),
                static_cast<unsigned long long>(rb->scheduling.snapshot_restores),
                static_cast<unsigned long long>(rb->scheduling.replay_restores),
                static_cast<unsigned long long>(rb->computed_prefill_tokens));
    // When B was admitted against A: a B that waited for A's whole decode was never resident beside it.
    std::printf("  prompt: A first token %.2f s, decode %.2f s; B first token %.2f s, prompt wall %.2f s\n",
                ra->timings.first_token_seconds, ra->timings.decode_seconds, rb->timings.first_token_seconds,
                rb->timings.prompt_wall_seconds);
    failures += check(rb->scheduling.preemptions >= 1, "B is paused");
    // A pause after B's first token would resume by replaying its ledger.
    failures += check(rb->scheduling.replay_restores == 0, "B is paused inside its prompt");
    failures += check(rb->computed_prefill_tokens == kLong, "B's prompt is counted once");
    failures += check(rb->generated_token_ids == solo_b, "B equals its solo run (first difference at " +
                                                             std::to_string(common_prefix(rb->generated_token_ids, solo_b)) + ")");
    return failures;
}

// A chat turn of about kPrompt tokens that opens in thinking (a user message of synthetic words).
infernix::PreparedPrompt thinking_turn(const infernix::Engine& engine, std::uint32_t seed) {
    std::uint32_t state = seed * 2654435761U + 7U;
    std::string text    = "Summarize these words:";
    for (;;) {
        for (int i = 0; i < 40; ++i) {
            state = state * 1664525U + 1013904223U;
            text += " w" + std::to_string((state >> 8U) % 5000U);
        }
        infernix::PromptInput input;
        infernix::ChatMessage user;
        user.role = infernix::ChatRole::User;
        user.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = text, .media = {}});
        input.messages.push_back(std::move(user));
        input.options.enable_thinking = true;
        infernix::PreparedPrompt prepared = engine.prepare(std::move(input));
        if (prepared.summary().prompt_tokens >= kPrompt - 64) { return prepared; }
    }
}

// penalties  (plain mode) The exact scenario on chat turns that think under a 16-token budget, decoding greedily
//            with presence and frequency penalties: the Engine forces each turn's thinking close (forced tokens)
//            early, B is paused after them and resumes from its published state, its penalty counts rebuilt from its
//            history's sampled tokens, and B must equal its solo run, whose counts never took the forced tokens. A
//            chat prompt's publication plants taps at its message boundaries, which split its prefill calls, so the
//            solo references publish as well, on a cold cache of their own (a first Engine; the two prompts share no
//            cache block): the pair (a second Engine, also cold) then runs the same call grids.
int run_penalty_pause(const char* artifact, const char* ngram) {
    std::printf("== plain decode, penalties and forced thinking-close tokens across a pause\n");
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.max_context                       = 2560; // the pool's (RX-433)
    options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(2560);
    options.prefill_chunk                     = 512;
    const char* kv                            = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache                          = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv)
                                                              : infernix::KvCacheStorage::Int8Group64;
    options.expert_a4_activations             = ::infernix::test::test_env("INFERNIX_QWEN4_EXPERT_A4") != nullptr;
    options.max_concurrency                   = 2;
    options.max_pending_requests              = 4;
    options.context_cache.host_capacity_bytes = 2ULL << 30;
    options.fast_paths                        = false;
    options.fast_path_candidates = {infernix::FastPath::Preemption, infernix::FastPath::FreeCacheResume};
    // The forced text is common words, so whether its tokens count changes what the penalties let greedy decoding
    // pick after it (the built-in close alone did not: B's tokens were the same either way).
    options.thinking_budget_message = "The answer is the list, and the words of the list are the answer. So the answer "
                                      "is: the words, the list, and the answer.";
    const auto request = [] {
        infernix::RequestOptions out             = greedy(true);
        out.execution.sampling.presence_penalty  = 1.0F;
        out.execution.sampling.frequency_penalty = 0.5F;
        out.execution.thinking.budget            = 16;
        return out;
    };
    int failures = 0;
    infernix::GenerationResult solo_a, solo_b;
    {
        infernix::Engine engine(options, infernix::test::engine_host());
        solo_a = engine.generate(thinking_turn(engine, 31U), request());
        solo_b = engine.generate(thinking_turn(engine, 32U), request());
    }
    failures += check(solo_b.thinking.injected_tokens > 0, "the thinking budget forces B's thinking close (" +
                                                               std::to_string(solo_b.thinking.injected_tokens) + " tokens)");
    infernix::Engine engine(options, infernix::test::engine_host());
    const RestoreDelay delay;
    auto a                              = engine.submit(thinking_turn(engine, 31U), request());
    auto b                              = engine.submit(thinking_turn(engine, 32U), request());
    const infernix::GenerationResult ra = a.wait();
    const infernix::GenerationResult rb = b.wait();
    std::printf("  penalties: A preemptions %llu; B preemptions %llu (snapshot restores %llu, replay restores %llu), "
                "B forced tokens %u, B reused %u prompt tokens\n",
                static_cast<unsigned long long>(ra.scheduling.preemptions),
                static_cast<unsigned long long>(rb.scheduling.preemptions),
                static_cast<unsigned long long>(rb.scheduling.snapshot_restores),
                static_cast<unsigned long long>(rb.scheduling.replay_restores), rb.thinking.injected_tokens,
                rb.reused_prompt_tokens);
    failures += check(ra.scheduling.preemptions + rb.scheduling.preemptions >= 1, "the shared pool forces a pause");
    failures += check(rb.scheduling.preemptions == 0 || rb.scheduling.snapshot_restores >= 1,
                      "a paused B resumes from its published state");
    failures += check(ra.generated_token_ids == solo_a.generated_token_ids,
                      "A equals its solo run (first difference at " +
                          std::to_string(common_prefix(ra.generated_token_ids, solo_a.generated_token_ids)) + ")");
    failures += check(rb.generated_token_ids == solo_b.generated_token_ids,
                      "B equals its solo run across its pause (first difference at " +
                          std::to_string(common_prefix(rb.generated_token_ids, solo_b.generated_token_ids)) + ")");
    return failures;
}

// auto-pool  (resident experts: Qwen4-35B-A3B on a 32 GB card) --kv-capacity auto at 262,144 tokens and four lanes,
//            INT8 KV, the owner's 2026-12-10 launcher setting. The pool the lanes share takes the KV the free VRAM
//            holds, at least one lane's context; four whole contexts (1,048,576 tokens, 11.2 GiB) did not fit beside
//            Dense8's weights, and the start was refused while the pool asked for them. The plan must fit with a pool
//            of at least one context and report at least that context, and a start must serve four requests at once.
//            Offloaded experts keep --max-context x --max-concurrency (their pool grows into the expert cache): skip.
// A turn that is paused while it writes and then asked for again (IC-D63): it starts where it began, at the end of the reply
// before it, although the Host tier has filled meanwhile. The pause's snapshot lies inside the reply and cannot serve it.
int run_pause_keeps_start(const char* artifact, const char* ngram) {
    std::printf("== a turn paused while it writes, then asked for again\n");
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.max_context          = 2560;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(2560); // both replies do not fit (run_mode)
    options.prefill_chunk        = 512;
    options.kv_cache             = infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.fast_paths           = true;
    // Six state images, their blocks and little more. Qwen3.8-Flash-Next's take 1.7 times Qwen4-35B-A3B's: a saved cache of 88 blocks and
    // six snapshots has 739 MiB against 436.
    const bool flash_next = infernix::Engine::plan(options).architecture == "Qwen4ExpForCausalLM";
    options.context_cache.host_capacity_bytes = (flash_next ? 950ULL : 560ULL) << 20;
    infernix::Engine engine(options, infernix::test::engine_host());
    const auto ask = [&](const std::vector<infernix::TokenId>& prompt, std::uint32_t outputs) {
        infernix::RequestOptions request          = greedy(true);
        request.execution.requested_output_tokens = outputs;
        return engine.submit(engine.prepare_tokens(prompt), request);
    };
    // Two chats at their second turn, side by side: the pool pauses one of them, whichever the Engine picks.
    struct Chat {
        std::vector<infernix::TokenId> turn;
        std::uint32_t start = 0; // where its second turn begins: the state behind the first reply's last token
        infernix::GenerationResult result;
    };
    std::array<Chat, 2> chats;
    for (std::uint32_t c = 0; c < 2; ++c) {
        std::vector<infernix::TokenId>& turn   = chats[c].turn;
        turn                                   = synthetic_tokens(700, 31U + c);
        const infernix::GenerationResult first = ask(turn, 80).wait();
        turn.insert(turn.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
        chats[c].start  = static_cast<std::uint32_t>(turn.size()) - 1U;
        const auto next = synthetic_tokens(100, 33U + c);
        turn.insert(turn.end(), next.begin(), next.end());
    }
    {
        auto a = ask(chats[0].turn, kOutputs), b = ask(chats[1].turn, kOutputs);
        chats[0].result = a.wait();
        chats[1].result = b.wait();
    }
    const Chat& chat = chats[0].result.scheduling.preemptions != 0 ? chats[0] : chats[1];
    int failures     = check(chat.result.scheduling.preemptions >= 1, "the shared pool pauses a turn while it writes");
    failures += check(chat.result.reused_prompt_tokens == chat.start, "the turn began at the end of the reply before it");
    // Two short prompts, worth less than any snapshot of the chats: they take the room of what is superseded.
    for (std::uint32_t k = 0; k < 2; ++k) { (void)ask(synthetic_tokens(100, 40U + k), 2).wait(); }
    const infernix::GenerationResult again = ask(chat.turn, 8).wait();
    const std::uint64_t evictions          = engine.runtime_stats().hybrid_host_snapshot_evictions;
    std::printf("        prompt %zu, began at %u, paused %llu times, again at %u; Host snapshot evictions %llu\n", chat.turn.size(), chat.start,
                static_cast<unsigned long long>(chat.result.scheduling.preemptions), again.reused_prompt_tokens,
                static_cast<unsigned long long>(evictions));
    failures += check(evictions != 0, "the Host tier was full");
    return failures + check(again.reused_prompt_tokens == chat.start, "asked for again, it starts where it began");
}

int run_auto_pool(const char* artifact, const char* ngram) {
    std::printf("== --kv-capacity auto with resident experts: 262,144 tokens, four lanes, INT8 KV\n");
    constexpr std::uint32_t kContext = 262144;
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.max_context                       = kContext;
    options.max_concurrency                   = 4;
    options.max_pending_requests              = 8;
    options.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
    options.kv_capacity                       = infernix::KvCapacityPolicy::automatic();
    options.context_cache.host_capacity_bytes = 2ULL << 30;
    // The model the host kept is freed first: Engine::plan reads the free memory as a start does.
    infernix::test::engine_host().release();
    const infernix::EnginePlan plan = infernix::Engine::plan(options);
    if (plan.vram.expert_frames.value_or(0) != 0 || plan.vram.expert_cache_bytes.value_or(0) != 0) {
        std::printf("  skip: the experts are offloaded on this artifact and card\n");
        return 0;
    }
    std::printf("  plan %s; KV pool %u tokens; largest context %s; %llu MiB left\n",
                plan.fits ? "fits" : ("refused: " + plan.error).c_str(), plan.vram.kv_tokens,
                plan.max_context ? std::to_string(*plan.max_context).c_str() : "not computed",
                static_cast<unsigned long long>(plan.vram.left_bytes >> 20U));
    int failures = 0;
    failures += check(plan.fits, "the plan fits");
    failures += check(plan.vram.kv_tokens >= kContext, "the pool holds at least one lane's context");
    failures += check(plan.max_context >= kContext, "the plan's largest context is at least --max-context");
    if (failures != 0) { return failures; }
    failures += check(plan.vram.kv_tokens_max.has_value() && *plan.vram.kv_tokens_max > plan.vram.kv_tokens,
                      "the plan reports the most the post-capture top-up reaches");
    if (failures != 0) { return failures; }
    infernix::Engine engine = infernix::test::start_engine(options);
    // The start backs the plan's floor, then what its startup graphs left of their reserve: never less, never past
    // the plan's maximum.
    const std::uint32_t started = engine.memory_summary().kv_capacity;
    std::printf("  started with %u tokens (plan %u to %u)\n", started, plan.vram.kv_tokens, *plan.vram.kv_tokens_max);
    // The plan and the start read the free VRAM apart (another program's use moves it by a few MiB), so the range
    // holds within 1 %; the top-up itself (the logged growth) is what must be there.
    const std::uint64_t low = plan.vram.kv_tokens * 99ULL / 100ULL, high = *plan.vram.kv_tokens_max * 101ULL / 100ULL;
    failures += check(started >= low && started <= high, "the started pool is within the plan's range (1 %)");
    failures += check(started > plan.vram.kv_tokens * 1005ULL / 1000ULL, "the top-up backed pages beyond the floor");
    infernix::RequestOptions request          = greedy(false);
    request.execution.requested_output_tokens = 32;
    std::vector<infernix::GenerationHandle> handles;
    for (std::uint32_t i = 0; i < 4; ++i) {
        handles.push_back(engine.submit(engine.prepare_tokens(synthetic_tokens(kPrompt, 40U + i)), request));
    }
    for (std::size_t i = 0; i < handles.size(); ++i) {
        const infernix::GenerationResult result = handles[i].wait();
        failures += check(result.generated_token_ids.size() == 32, "request " + std::to_string(i) + " completes");
    }
    // Candidates EA-08: the topped-up pool's mapped range (its floor included) is the KV payload, in the summary the
    // CLI and the request log read as in the runtime statistics' memory view.
    const std::uint64_t payload = engine.memory_summary().kv_payload_bytes;
    const infernix::MemoryUsage::Device device = engine.runtime_stats().memory.device;
    std::printf("  KV payload %llu MiB; runtime memory KV %llu + prefix %llu MiB\n",
                static_cast<unsigned long long>(payload >> 20U), static_cast<unsigned long long>(device.kv >> 20U),
                static_cast<unsigned long long>(device.prefix >> 20U));
    failures += check(payload != 0, "the summary reports the topped-up pool's KV payload");
    failures += check(payload == device.kv + device.prefix, "the summary's payload is the runtime memory's KV and prefix");
    return failures;
}

} // namespace

INFERNIX_REAL_TEST(preemption) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram   = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    const bool has_drafter = drafter != nullptr && *drafter != '\0';
    bool plain = true, mtp = true, dflash2 = has_drafter, penalties = true, auto_pool = true;
    if (argc > 1) {
        plain = mtp = dflash2 = penalties = auto_pool = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plain") { plain = true; }
            if (arg == "--mtp") { mtp = true; }
            if (arg == "--dflash2") { dflash2 = true; }
            if (arg == "--penalties") { penalties = true; }
            if (arg == "--auto-pool") { auto_pool = true; }
        }
    }
    if (dflash2 && !has_drafter) {
        std::fprintf(stderr, "FAIL: --dflash2 needs INFERNIX_QWEN4_DFLASH2 (the DFlash2 drafter companion)\n");
        return 1;
    }
    try {
        int failures = 0;
        if (auto_pool) { failures += run_auto_pool(artifact, ngram); }
        if (plain) {
            failures += run_mode(artifact, ngram, Mode::Plain);
            failures += run_pause_keeps_start(artifact, ngram);
            failures += run_prompt_pause(artifact, ngram);
        }
        if (penalties) { failures += run_penalty_pause(artifact, ngram); }
        if (mtp) { failures += run_mode(artifact, ngram, Mode::Mtp); }
        if (dflash2) { failures += run_mode(artifact, ngram, Mode::DFlash2Pairs, drafter); }
        std::printf(failures == 0 ? "all preemption checks passed\n" : "%d preemption check(s) failed\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
