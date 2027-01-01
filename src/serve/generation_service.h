#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

#include "infernix/engine.h"
#include "product/media_acquire/acquire.h"
#include "serve/prefix_miss.h"
#include "serve/request.h"
#include "serve/score.h"
#include "serve/serve_options.h"
#include "serve/tool_loop_guard.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {
class KeepAwake;
}

namespace infernix::serve {

struct RequestLifetime;
struct RequestCapacity;
class CitationRegistry;
class PdfCache;

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<infernix::TokenId> generated_token_ids;
    std::vector<infernix::GeneratedToolCall> tool_calls;
    infernix::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    infernix::ThinkingBudgetStats thinking;
    std::optional<infernix::ConstraintObservation> constraint;
    infernix::FinishReason finish_reason = infernix::FinishReason::OutputLimit;
    // A hosted-tool response a limit of the server's loop ended (settled_outcome): its last generation's own finish
    // reason, finish_reason being the response's (RX-706). Unset otherwise.
    std::optional<infernix::FinishReason> model_finish_reason;
    std::optional<std::string> matched_stop_string;
    std::optional<infernix::PromptReadout> readout;
    std::vector<infernix::ConstrainedDraw> constrained_draws;
    // The Engine's measurements (infernix::GenerationResult's fields). timings counts the serve's
    // own preparation too: prepare_seconds, first_token_seconds (the request's TTFT) and
    // total_seconds include it.
    std::uint64_t engine_request_id       = 0;
    std::uint32_t computed_prefill_tokens = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t cached_block_tokens     = 0;
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    std::optional<infernix::AblationGateDecision> ablation_gate; // --dynamic-ablation on (GenerationResult)
    // The prompt positions the model computed, the prefix cache's apart: computed_prefill_tokens, or for a request the
    // gate cut its stock pass's and its cut pass's (AblationGateDecision); Replay's recomputation is not counted.
    std::uint32_t prefilled_tokens = 0;
    // It ran with the ablation sidecar's cut (docs/ablate.md): every request under --ablate, under
    // --dynamic-ablation on those the gate cut.
    bool ablated = false;
    infernix::PrefixReusePath prefix_reuse_path = infernix::PrefixReusePath::Root;
    infernix::GenerationTimings timings;
    // A response that continued after server-side tools (combine_round_outcomes): the preparation before its first
    // output, the generations' up to and including the one that emitted it (timings.prepare_seconds sums every
    // generation's). Unset for one generation, whose preparation all precedes its output (DR-885).
    std::optional<double> first_output_prepare_seconds;
    // A response that continued after server-side tools (combine_round_outcomes): the intervals between successive
    // output tokens inside its generations, each generation's tokens minus one, summed. timings.generation_wall_seconds
    // is those generations' summed walls, so the time a tool round takes between two generations is neither in the
    // wall nor an interval. Unset for one generation, whose intervals are its completion tokens minus one
    // (output_token_intervals).
    std::optional<std::uint32_t> merged_output_intervals;
    infernix::GenerationEngineTiming engine_timing;
    std::optional<infernix::GenerationFirstOutputTiming> first_output_timing;
    infernix::GenerationSchedulingStats scheduling;
    infernix::GenerationAdmissionStats admission;
    infernix::SpeculativeStats speculative;
    NgramArchiveStats ngram_archive;
    std::optional<infernix::ExpertCacheStats> expert_cache;
    // With the request JSONL: the output's token 4-grams and those that also occur in the prompt
    // (the room copy proposals from the prompt would have); unset without the log or a prompt
    // 4-gram. A hosted-tool response sums its generations' counts, each measured against its own prompt, and leaves
    // them unset when any generation of four or more tokens was unmeasured (combine_round_outcomes).
    std::string prompt_ids_sha256;
    std::optional<std::uint64_t> output_4grams;
    std::optional<std::uint64_t> output_4grams_in_prompt;
    // Why a large re-prefill missed the prefix cache (prefix_miss.h).
    std::optional<PrefixMiss> prefix_miss;
    // That explanation gave up somewhere, so prefix_miss holds less than the request would explain
    // (prefix_miss.h). The generation itself is unaffected; only a real failure shows as one.
    bool prefix_miss_diagnostic_failed = false;
};

// A transport may report an interrupted stream through a callback or is_cancelled().
// Generation still settles through Engine cancellation and returns its actual work statistics.
class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

struct StreamSink {
    std::function<void(const infernix::GenerationStart& start)> on_start;
    std::function<void(const infernix::PromptProgress& progress)> on_progress;
    std::function<void(const infernix::GenerationTimingObservation& timing)> on_timing;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    // A constrained call's next step (infernix::ToolCallDelta), after the content before it.
    std::function<void(const infernix::ToolCallDelta& delta)> on_tool_call;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// How a request's media and documents are acquired: the defaults of media acquisition, with no remote URL under
// --remote-media off. The request adds its byte budget, deadline and cancellation.
[[nodiscard]] infernix::product::media_acquire::Policy request_media_policy(const ServeOptions& options);

// Translate Engine request failures into the shared protocol-neutral HTTP error contract. A
// queue-pressure answer (429 overloaded; a 503 queue timeout, at most 1 s) carries retry_after_seconds as its
// Retry-After.
ApiError
request_error_to_api_error(const infernix::RequestError& exception,
                           std::string_view constraint_param = "structured_outputs.grammar",
                           std::span<const std::string> tool_schema_params = {},
                           std::uint32_t retry_after_seconds               = 0);

// The intervals between one generation's `tokens` successive output tokens, which its generation time spans (from
// the first token to the last): one fewer than the tokens.
[[nodiscard]] constexpr std::uint32_t token_intervals(std::uint32_t tokens) noexcept {
    return tokens > 0 ? tokens - 1 : 0;
}

// The intervals between the outcome's successive output tokens that its generation wall
// (GenerationTimings::generation_wall_seconds) spans: token_intervals of its completion tokens, or for a response
// that continued after server-side tools the sum inside its generations (GenerationOutcome::merged_output_intervals).
[[nodiscard]] std::uint32_t output_token_intervals(const GenerationOutcome& outcome) noexcept;

// The outcome's time per output token: the wall time from its first output token to its last
// (GenerationTimings::generation_wall_seconds) over the intervals between its output tokens (output_token_intervals);
// for a response that continued after server-side tools, its generations' walls over their intervals, the tool
// rounds between them in neither. None for fewer than two output tokens, or when all of them came in one commit.
[[nodiscard]] std::optional<double> time_per_output_token(const GenerationOutcome& outcome) noexcept;

// GenerationOutcome::prefilled_tokens of one generation: its computed prefill, or for a request the gate cut its stock
// pass's and its cut pass's positions.
[[nodiscard]] std::uint32_t prefilled_prompt_tokens(const infernix::GenerationResult& result) noexcept;

// GenerationOutcome::ablated of one generation: under --dynamic-ablation on its gate's decision (stock when the gate did
// not read the prompt), otherwise whether `engine` has a sidecar.
[[nodiscard]] bool ran_ablated(const infernix::GenerationResult& result, const infernix::EngineOptions& engine) noexcept;

// The sentence a context-overflow message appends for an aggregate vision overflow
// (ContextLengthDetails::vision): its counts are image tokens against the per-prompt vision budget.
// Empty for a text overflow.
[[nodiscard]] std::string vision_overflow_note(const infernix::ContextLengthDetails& details);

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    std::string constraint_param;
    std::vector<std::string> tool_schema_params;
    infernix::GenerationHandle generation;
    infernix::ResolvedSamplingParameters sampling;
    // When the server took the request (its ingress reservation, before media acquisition).
    std::chrono::steady_clock::time_point started{};
    // Service input acquisition/bookkeeping; Engine timings own prompt and constraint preparation.
    double service_prepare_seconds = 0.0;
    double acquisition_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    // Display size of each image and video the client sent, in prompt order (a PDF's page images are not among them).
    std::vector<infernix::MediaGeometry> media;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<infernix::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::shared_ptr<RequestLifetime> lifetime;
    // The prompt's token ids, for the prefix-miss record and the request log's output-overlap figure.
    std::vector<infernix::TokenId> prompt_ids;
    std::vector<infernix::PromptMediaItem> prompt_media;
    // Whether the request read and wrote the prefix cache (not --no-prefix-reuse, not the warm-up): only
    // such a request can lose reuse, so only it is compared and kept by the prefix-miss tracker.
    bool prefix_cache_participates = false;
    // With idle-time prefill (HybridPrefixCacheOptions::next_turn_prefill_quiet): the request's lowered
    // text conversation, to which run() appends the reply before handing it to
    // Engine::prefill_next_turn. Unset for requests the next turn cannot follow (media, assistant
    // continuation, readouts, token constraints, no prefix reuse).
    std::optional<infernix::PromptInput> next_turn;
    // The request's citable sources (documents.h), for the response's cite tags; null without one.
    std::shared_ptr<const CitationRegistry> citations;
    // The tool loop the cross-turn guard fired on (--tool-loop-guard; tool_loop_guard.h): repeats 0 when it did not.
    ToolLoop tool_loop;
};

// The Engine's options for serving with `options`: the one mapping a start (GenerationService) and
// --plan (infernix::Engine::plan) both use, so a plan sizes exactly the start it stands for.
[[nodiscard]] infernix::EngineOptions make_engine_options(const ServeOptions& options,
                                                          StartupObserver startup_observer      = {},
                                                          DiagnosticObserver diagnostic_observer = {});

// How many requests may hold a lifetime slot at once, preparing, waiting or running: the lanes that run them plus
// --max-pending-requests. A scoring server runs one score at a time whatever --max-concurrency says, so its slots are
// that one plus the pending ones (RX-809).
[[nodiscard]] constexpr std::size_t request_lifetime_capacity(const ServeOptions& options) noexcept {
    const std::size_t running = options.causal_scoring
                                    ? 1U
                                    : static_cast<std::size_t>(options.max_concurrency) + options.decision_lanes;
    return running + options.max_pending_requests;
}

// The media of `parts` read once, in place (GenerationBackend::resolve_media_sources): each image, video or document
// part whose source names a URL or a path is read by `read` and carries those bytes from then on (kind Bytes, its URL
// or path kept as the name). Text parts, and media whose source names nothing, are left as they are, for each
// question's own preparation to read or refuse as before.
void read_media_sources_once(
    std::vector<ContentPart>& parts,
    const std::function<std::vector<std::uint8_t>(const infernix::product::media_acquire::Source&)>& read);

// What the HTTP routes ask of generation. GenerationService answers it over the Engine; a test of
// the routes answers it with its own.
class GenerationBackend {
public:
    virtual ~GenerationBackend() = default;

    // Reads each URL and file source of `parts` once, in place: its bytes become the source (kind Bytes, its URL or
    // path kept as the name), under the preparation deadline, `is_cancelled` and one request's media budget, throwing
    // ApiException as a question's preparation would. A /v1/decide request resolves its evidence so before its
    // questions are prepared, so every question sees the same image and a later question cannot fail a read the first
    // one passed (RX-57); nothing is kept across HTTP requests. The default (a backend that acquires no media) leaves
    // the parts as they are.
    virtual void resolve_media_sources(std::vector<ContentPart>& parts, std::function<bool()> is_cancelled,
                                       std::chrono::steady_clock::time_point deadline) const {
        (void)parts;
        (void)is_cancelled;
        (void)deadline;
    }

    // Engine owns the once-normalized startup configuration. Serving diagnostics must use this
    // value instead of reinterpreting optional defaults from ServeOptions.
    [[nodiscard]] virtual const infernix::EngineOptions& engine_options() const = 0;
    [[nodiscard]] virtual infernix::LoadSummary load_summary() const = 0;
    [[nodiscard]] virtual infernix::ModelMetadata model_metadata() const = 0;
    [[nodiscard]] virtual infernix::MemorySummary memory_summary() const = 0;
    [[nodiscard]] virtual infernix::RuntimeStats runtime_stats() const = 0;
    // Requests that were taken and have not reached the Engine: their media are fetched and decoded, their prompt built.
    [[nodiscard]] virtual std::uint32_t preparing_requests() const noexcept { return 0; }
    // One reading of the device's memory and of this process's use of it (infernix::Engine::device_memory); none
    // for a backend without a device.
    [[nodiscard]] virtual infernix::DeviceMemoryReading device_memory() const { return {}; }
    // Each request the Engine holds (infernix::Engine::request_monitor, GET /monitor); none for a
    // backend without an Engine.
    [[nodiscard]] virtual infernix::RequestMonitor request_monitor() const { return {}; }
    virtual void reset_execution_maxima() noexcept = 0;
    [[nodiscard]] virtual bool is_available() const = 0;
    // An Engine-wide execution failure, as opposed to an orderly stop.
    [[nodiscard]] virtual bool has_failed() const = 0;
    [[nodiscard]] virtual infernix::ModelSamplingDefaults sampling_defaults() const = 0;
    // Artifact-tokenizer encoding of raw text, with no template or special token added.
    [[nodiscard]] virtual std::vector<infernix::TokenId>
    tokenize_text(std::string_view text) const = 0;

    [[nodiscard]] virtual PreparedRequest
    prepare(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
            infernix::GenerationObservationOptions observation = {},
            std::function<bool()> is_cancelled = {}) const = 0;
    // The next generation of an admitted request that executed a server-side tool (tool search):
    // the HTTP request still holds its ingress slot, so the continuation takes another without
    // the queue bound refusing it, and gets a fresh pending deadline.
    [[nodiscard]] virtual PreparedRequest
    prepare_continuation(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                         infernix::GenerationObservationOptions observation = {},
                         std::function<bool()> is_cancelled = {}) const = 0;
    [[nodiscard]] virtual int count_prompt_tokens(const GenerationRequest& req,
                                                  std::function<bool()> is_cancelled = {}) const = 0;
    // The server's own count while it starts (the chat template probes): no client waits for it, so unlike a client's
    // count it does not keep the PC awake.
    [[nodiscard]] virtual int probe_prompt_tokens(const GenerationRequest& req) const { return count_prompt_tokens(req); }

    // Consumes prepared.generation. A PreparedRequest is single-use.
    virtual GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                                  std::function<bool()> is_cancelled = {}) = 0;

    // A streaming route calls it before committing its response: blocks until the Engine admits the
    // request or `until` passes, so that the queue's own answers in that time (a queue timeout, an
    // orderly stop) still reach the client as a plain HTTP status, as on the non-streaming routes.
    // Whether the request settled; false: still queued, and the route commits its stream anyway
    // (kStreamAdmissionGrace), whose heartbeats keep the client while run() waits for admission. Throws
    // the ApiException run() would; a request cancelled while queued returns true, and run() gives
    // its answer.
    virtual bool admit(PreparedRequest& prepared, std::function<bool()> is_cancelled,
                       std::chrono::steady_clock::time_point until) const = 0;

    // POST /v1/score (serve/score.h): teacher-forced scoring on a causal-scoring Engine. Not pure,
    // so a backend that does not score refuses with scoring_not_enabled. `is_cancelled` (the client
    // disconnected) ends a score still waiting for its turn; one that has started runs to its end.
    [[nodiscard]] virtual ScoreOutcome score(const ScoreRequest& request, std::function<bool()> is_cancelled);

    // Begins the Engine's orderly stop: running and queued generations fail as Unavailable.
    virtual void stop() noexcept = 0;

protected:
    GenerationBackend()                                    = default;
    GenerationBackend(const GenerationBackend&)            = default;
    GenerationBackend& operator=(const GenerationBackend&) = default;
};

class GenerationService final : public GenerationBackend {
public:
    explicit GenerationService(ServeOptions options, StartupObserver startup_observer = {},
                               DiagnosticObserver diagnostic_observer = {});

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    [[nodiscard]] const infernix::EngineOptions& engine_options() const override {
        return engine_->options();
    }

    [[nodiscard]] infernix::LoadSummary load_summary() const override {
        return engine_->load_summary();
    }

    [[nodiscard]] infernix::ModelMetadata model_metadata() const override {
        return engine_->model_metadata();
    }

    [[nodiscard]] infernix::MemorySummary memory_summary() const override {
        return engine_->memory_summary();
    }

    [[nodiscard]] infernix::RuntimeStats runtime_stats() const override {
        return engine_->runtime_stats();
    }

    [[nodiscard]] infernix::DeviceMemoryReading device_memory() const override {
        return engine_->device_memory();
    }

    [[nodiscard]] infernix::RequestMonitor request_monitor() const override {
        return engine_->request_monitor();
    }

    [[nodiscard]] std::uint32_t preparing_requests() const noexcept override { return preparing_.load(std::memory_order_relaxed); }

    void reset_execution_maxima() noexcept override { engine_->reset_execution_maxima(); }

    [[nodiscard]] bool is_available() const override { return engine_->is_available(); }

    [[nodiscard]] bool has_failed() const override { return engine_->has_failed(); }

    [[nodiscard]] infernix::MediaCacheSummary media_cache_summary() const {
        return engine_->media_cache_summary();
    }

    [[nodiscard]] infernix::ModelSamplingDefaults sampling_defaults() const override {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] infernix::ChatTemplateRoleSupport chat_template_role_support() const {
        return engine_->chat_template_role_support();
    }

    [[nodiscard]] std::vector<infernix::TokenId>
    tokenize_text(std::string_view text) const override {
        return engine_->tokenize_text(text);
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          infernix::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled = {}) const override;
    [[nodiscard]] PreparedRequest
    prepare_continuation(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                         infernix::GenerationObservationOptions observation = {},
                         std::function<bool()> is_cancelled = {}) const override;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const override;
    [[nodiscard]] int probe_prompt_tokens(const GenerationRequest& req) const override;

    void resolve_media_sources(std::vector<ContentPart>& parts, std::function<bool()> is_cancelled,
                               std::chrono::steady_clock::time_point deadline) const override;

    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {}) override;

    bool admit(PreparedRequest& prepared, std::function<bool()> is_cancelled,
               std::chrono::steady_clock::time_point until) const override;

    [[nodiscard]] ScoreOutcome score(const ScoreRequest& request, std::function<bool()> is_cancelled) override;

    // Generates, so a causal-scoring Engine (ServeOptions::causal_scoring) skips it.
    void warmup();

    // Closes the score queue first, so queued scores answer the shutdown instead of being promoted to an Engine that
    // no longer accepts them (RX-461); a score already running finishes.
    // Preparations already running (media being acquired, a prompt being encoded) end as unavailable too, at their
    // next control check, rather than running on until their client leaves or their deadline (RX-1096).
    void stop() noexcept override {
        stopping_.store(true, std::memory_order_release);
        if (score_queue_) { close_score_queue(*score_queue_); }
        engine_->stop();
    }

private:
    enum class CacheParticipation : std::uint8_t {
        Disabled,
        ReadWrite,
    };

    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] PreparedRequest
    prepare_impl(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                 infernix::GenerationObservationOptions observation,
                 std::function<bool()> is_cancelled, CacheParticipation cache_participation,
                 DeadlinePolicy deadline_policy, bool admitted = false) const;
    // `keep_awake`: a client waits for this count, so it holds the PC awake as a generation does.
    [[nodiscard]] int count_impl(const GenerationRequest& req, std::function<bool()> is_cancelled, bool keep_awake) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy, bool admitted,
                             std::optional<std::chrono::steady_clock::time_point> shared_deadline = std::nullopt) const;
    // Hands a finished conversation (prepared.next_turn plus the reply) to Engine::prefill_next_turn.
    void schedule_next_turn(PreparedRequest& prepared, const GenerationOutcome& outcome) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_lifetime(const std::shared_ptr<RequestCapacity>& capacity,
                     DeadlinePolicy deadline_policy, const char* full_message,
                     bool admitted = false,
                     std::optional<std::chrono::steady_clock::time_point> shared_deadline = std::nullopt) const;

    // The Retry-After of a queue-pressure answer: the admission window (--pending-timeout-ms), at
    // least 1 s.
    [[nodiscard]] std::uint32_t queue_retry_after_seconds() const noexcept {
        return std::max<std::uint32_t>(1, (options_.pending_timeout_ms + 999U) / 1000U);
    }

    ServeOptions options_;
    std::atomic<bool> stopping_{false};
    mutable std::atomic<std::uint32_t> preparing_{0}; // preparing_requests()
    std::unique_ptr<infernix::Engine> engine_;
    // The recent contexts behind GenerationOutcome::prefix_miss.
    std::unique_ptr<PrefixMissTracker> prefix_misses_;
    std::shared_ptr<KeepAwake> keep_awake_; // ServeOptions::keep_awake; held by every request
    std::shared_ptr<RequestCapacity> request_capacity_;
    // Token counting runs the whole preparation path on handler threads, so it has its own bound:
    // a flood of counts is rejected before it can occupy the threads generation prepares on.
    std::shared_ptr<RequestCapacity> count_capacity_;
    // POST /v1/score's turn on a causal-scoring Engine, in arrival order (ScoreQueue).
    std::shared_ptr<ScoreQueue> score_queue_;
    // Recently read PDF documents (documents.h).
    std::shared_ptr<PdfCache> pdf_cache_;
};

} // namespace infernix::serve
