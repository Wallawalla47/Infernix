#pragma once

#include "infernix/types.h"

#include <chrono>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace infernix {

// One media item of a prepared prompt: its first token and an identity of its content, equal for equal content. Its
// placeholder ids are the same whatever the content, so two prompts with equal ids differ from an item whose identity
// differs.
struct PromptMediaItem {
    std::uint32_t first_token = 0;
    std::uint64_t content     = 0;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    // The token ids the Engine will process for this prompt (chat template applied), for
    // measurement tools that score a rendered conversation; empty for an empty prompt.
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    // The prompt's media items in prompt order; empty without media.
    [[nodiscard]] std::vector<PromptMediaItem> media_items() const;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

    // Blocks until the Engine admits this handle's request (the boundary that publishes its
    // GenerationStart) or answers it before admission, or until `until`, consuming nothing: wait() still
    // delivers every event. Whether the request settled (false: still queued at `until`). An error
    // answered before admission (a queue timeout, an orderly stop) is rethrown here as wait() would
    // rethrow it, so a streaming route can answer with a plain HTTP status before it commits a
    // response; a request settled without admission and without an error (cancelled while queued)
    // returns true, and wait() gives its answer. Valid on a stream-consumed handle only.
    bool await_admission(const CancellationView& cancellation                   = {},
                         std::chrono::steady_clock::time_point until = std::chrono::steady_clock::time_point::max());

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

// What a process keeps between the Engines it starts, so a later start skips work an earlier one did:
// Qwen3.8-Flash-Next's SSD expert tier, its page-locked RAM slots and the expert records they hold, and the CPU expert
// team's settled rates. A later start on the host neither page-locks that memory again nor reads those records from
// the artifact (in their place it reads only the records the slots do not hold), and a start of the same CPU
// configuration takes those rates instead of measuring them. Inkling 2, the Qwen3.5 family's resident models,
// Qwen4 and Nano retain the last Engine's loaded model and its device weights, which a start of the same artifact whose
// weights would be the same takes instead of reading and uploading them (Inkling 2 and Qwen3.5 bind their own --lora
// and --ablate; Qwen4 and Nano plan as if the model were not kept and take it when the plan places the experts as it
// did; LoadSummary::weights_reused); a start of other weights frees it first, so the device holds one model. Every other
// part of a start runs as without the host. Engines on one host may run one after another or side by side: each
// start takes what is idle, and an Engine gives what it took back when it ends. What the host keeps stays allocated
// until a start takes it, release() frees it or the host and every Engine that took from it are gone (Engine::plan
// and an Engine not on the host read the free memory with it allocated: release it first). The real-model tests
// start their Engines on one host per process (docs/maintainer/engine-architecture.md, EngineHost).
class EngineHost {
public:
    EngineHost();
    ~EngineHost();
    EngineHost(EngineHost&&) noexcept;
    EngineHost& operator=(EngineHost&&) noexcept;
    EngineHost(const EngineHost&)            = delete;
    EngineHost& operator=(const EngineHost&) = delete;

    // Frees what it keeps now (an Engine running on it keeps its slots and model, and gives them back when it ends).
    void release() noexcept;
    // Page-locked bytes it keeps now (none of an Engine's while it runs).
    [[nodiscard]] std::uint64_t kept_bytes() const noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;

    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    // A start that takes what `host` keeps from earlier Engines and gives its own back when it ends (EngineHost).
    Engine(EngineOptions options, EngineHost& host);
    ~Engine();

    // Sizes a start with `options` on this machine without loading the model (EnginePlan): the same
    // option checks and memory plans, on a CUDA context of options.device but with no weight read
    // into device or pinned memory and no Program. A start that would not fit returns with
    // EnginePlan::fits false and the refusing check's message; anything else a start would refuse
    // (invalid options, an unreadable artifact) throws as the constructor does.
    // `release`: memory of other processes the plan counts as free. For the whole process while the plan runs: not
    // beside an Engine of this process.
    [[nodiscard]] static EnginePlan plan(EngineOptions options, EnginePlanRelease release = {});

    // The architecture a start of `artifact` reports (LoadSummary::architecture), read from its directory alone: no
    // CUDA context, weight or plan, so a frontend can refuse options the model does not take before it loads
    // anything (RX-1144). Throws what opening the artifact throws.
    [[nodiscard]] static std::string artifact_architecture(const std::filesystem::path& artifact);

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input is retained for repeatable correctness and performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    // Artifact-tokenizer raw-text encoding. No chat template or implicit special token is added; a special token's
    // text in `text` (Qwen's <|im_end|>, Inkling 2's <|message_model|>) encodes as that token, on every model, as
    // Hugging Face's tokenizers encode by default.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;

    // Artifact-tokenizer decoding of token ids, special tokens included. A character the ids cut
    // makes this throw: what it returns is always valid UTF-8.
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;

    // The same ids joined to the artifact's bytes without that validation, for a caller that
    // handles an incomplete character itself (a window cut between two bytes of one character).
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;

    // The token ids of a text chat rendered with the artifact's chat template, whatever their number: unlike
    // prepare(), no max_context or capacity limit applies (a measurement tool cuts its windows from them).
    // Also marks the tokens the model writes (the assistant messages) apart from the prompt text.
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;

    // Returns log p(tokens[i] | tokens[0..i)) for i in [first_target,tokens.size()), and the
    // distribution outputs options requests for those positions.
    [[nodiscard]] ScoreResult score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                           ScoreOptions options = {});

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Establishes queue membership synchronously with a fixed output consumer mode. Destroying an
    // unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution. Streaming mode requires a non-null sink in wait() and
    // publishes one exact GenerationStart before output deltas; Aggregate mode requires a null
    // sink. Observation options request protocol-neutral publication facts without changing the
    // execution request.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});
    // (submit and generate take a prompt this Engine prepared: another Engine's, even of the same artifact, is
    // refused with std::invalid_argument.)

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    // Idle-time prefill of a finished turn (docs/maintainer/hybrid-prefix-cache-spec.md §7.9).
    // `conversation` is a request's text messages followed by its finished assistant reply as the
    // client will send it back (content, reasoning, tool calls), with that request's prompt options.
    // Off the caller's thread, the Engine renders it as the conversation's next request will
    // (PromptContinuationMode::NextTurnHistory) and, once it has had nothing to run for
    // HybridPrefixCacheOptions::next_turn_prefill_quiet, prefills that history into the prefix cache as an
    // internal request. A newer conversation replaces one not yet started, a submitted request drops
    // it, and a request arriving while it runs makes it stop at its next unit boundary. Outputs never
    // change: the next request reuses it only where its tokens match. No effect when the option is
    // zero, the prefix cache is off, or the Engine scores; never throws.
    void prefill_next_turn(PromptInput conversation) noexcept;

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] ModelMetadata model_metadata() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    // The device's memory now (the serving telemetry's `memory.device`): any thread, cheap enough to poll each second.
    [[nodiscard]] DeviceMemoryReading device_memory() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    // Each request the Engine holds, published with runtime_stats (the serving monitor).
    [[nodiscard]] RequestMonitor request_monitor() const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // Which instruction positions the active chat template renders; prompt preparation lowers an
    // instruction turn that arrived in an unsupported position to a role the template does render.
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const;
    // How Vision sizes an image (all zero without vision), for a caller that renders images itself.
    [[nodiscard]] VisionImageBudget vision_image_budget() const;
    [[nodiscard]] bool is_available() const;
    // True once an execution failure has ended every request: the Engine refuses new work until
    // the process starts a new one. An orderly stop() is not a failure, and neither is a score that
    // failed alone and was recovered from.
    [[nodiscard]] bool has_failed() const;

    void reset_memory_peaks() noexcept;
    // Restarts RuntimeStats::execution's maxima (counts and totals keep running), so they describe
    // what follows: a benchmark's measured runs, or serving after the startup warm-up.
    void reset_execution_maxima() noexcept;
    // Marks what the requests that follow are, in EngineOptions::route_trace_path's trace (a Phase record before the
    // next round, DR-855), so a replay can tell a benchmark's priming and warm-up traffic from its measured runs.
    // `test` names the caller's test. Call it between requests; without a route trace it records nothing.
    void mark_route_trace_phase(RouteTracePhase phase, std::uint32_t test) noexcept;

    // Begins the orderly stop without waiting for it: new work is refused, and queued and active
    // generation requests end with an Unavailable error within one unit of work. A Generation
    // Engine then saves its prefix cache file, when configured. Destruction waits for the stop.
    // Idempotent and callable from any thread.
    void stop() noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace infernix
