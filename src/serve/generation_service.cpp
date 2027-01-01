#include <charconv>
#include "serve/generation_service.h"
#include "models/digest.h"
#include "serve/joined_threads.h"

#include "serve/keep_awake.h"
#include "product/media_acquire/acquire.h"
#include "serve/documents.h"
#include "serve/output_overlap.h"
#include "serve/request_validation.h"
#include "serve/translate.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <iterator>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
    KeepAwake::Hold awake;
};

std::uint32_t output_token_intervals(const GenerationOutcome& outcome) noexcept {
    if (outcome.merged_output_intervals) { return *outcome.merged_output_intervals; }
    return token_intervals(static_cast<std::uint32_t>(std::max(0, outcome.completion_tokens)));
}

std::optional<double> time_per_output_token(const GenerationOutcome& outcome) noexcept {
    const std::uint32_t intervals = output_token_intervals(outcome);
    if (intervals == 0 || !(outcome.timings.generation_wall_seconds > 0.0)) { return std::nullopt; }
    return outcome.timings.generation_wall_seconds / static_cast<double>(intervals);
}

std::uint32_t prefilled_prompt_tokens(const infernix::GenerationResult& result) noexcept {
    if (result.ablation_gate && result.ablation_gate->cut) {
        return result.ablation_gate->stock_prefill_tokens + result.ablation_gate->cut_prefill_tokens;
    }
    return result.computed_prefill_tokens;
}

bool ran_ablated(const infernix::GenerationResult& result, const infernix::EngineOptions& engine) noexcept {
    if (result.ablation_gate) { return result.ablation_gate->cut; }
    return !engine.ablate_sidecar_path.empty() && !engine.dynamic_ablation;
}

std::string vision_overflow_note(const infernix::ContextLengthDetails& details) {
    if (!details.vision) { return {}; }
    return " (These are image and video tokens: the prompt's media together exceed the server's per-prompt vision "
           "budget of " +
           std::to_string(details.max_context) + " tokens; drop or summarize earlier images.)";
}

infernix::product::media_acquire::Policy request_media_policy(const ServeOptions& options) {
    infernix::product::media_acquire::Policy policy;
    policy.allow_remote = options.remote_media;
    return policy;
}

ApiError request_error_to_api_error(const infernix::RequestError& exception,
                                    std::string_view constraint_param,
                                    std::span<const std::string> tool_schema_params,
                                    std::uint32_t retry_after_seconds) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    const auto tool_param = [&] {
        const std::string_view pointer = exception.pointer();
        const auto split               = pointer.find('/', 1);
        std::size_t index              = 0;
        if (pointer.starts_with('/') && split != std::string_view::npos) {
            const auto number = pointer.substr(1, split - 1);
            const auto parsed =
                std::from_chars(number.data(), number.data() + number.size(), index);
            if (parsed.ec == std::errc{} && parsed.ptr == number.data() + number.size() &&
                index < tool_schema_params.size() && !tool_schema_params[index].empty() &&
                (pointer.substr(split) == "/parameters" ||
                 pointer.substr(split).starts_with("/parameters/")))
                return tool_schema_params[index] + std::string(pointer.substr(split + 11));
        }
        return "tools" + exception.pointer();
    };
    switch (exception.kind()) {
    case infernix::RequestErrorKind::InvalidToolConstraint:
        error.status = 400;
        error.code   = "invalid_tool_constraint";
        error.param  = tool_param();
        break;
    case infernix::RequestErrorKind::InvalidGrammar:
    case infernix::RequestErrorKind::InvalidChoice:
    case infernix::RequestErrorKind::InvalidRegex:
    case infernix::RequestErrorKind::ConstraintDeadEnd:
        error.status = 400;
        error.param  = constraint_param;
        error.code =
            exception.kind() == infernix::RequestErrorKind::InvalidGrammar  ? "invalid_grammar"
            : exception.kind() == infernix::RequestErrorKind::InvalidChoice ? "invalid_choice"
            : exception.kind() == infernix::RequestErrorKind::InvalidRegex  ? "invalid_regex"
                                                                          : "constraint_dead_end";
        break;
    case infernix::RequestErrorKind::InvalidJsonSchema:
    case infernix::RequestErrorKind::UnsupportedJsonSchema:
    case infernix::RequestErrorKind::UnsatisfiableJsonSchema:
        error.status = 400;
        error.param  = exception.source() == RequestErrorSource::Tools
                           ? tool_param()
                           : std::string(constraint_param) + exception.pointer();
        error.code = exception.kind() == infernix::RequestErrorKind::InvalidJsonSchema
                         ? "invalid_json_schema"
                     : exception.kind() == infernix::RequestErrorKind::UnsupportedJsonSchema
                         ? "unsupported_json_schema"
                         : "unsatisfiable_json_schema";
        break;
    case infernix::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        if (const auto& details = exception.context_length()) {
            // OpenAI's wording, which agent clients match to compact and retry. An aggregate vision
            // overflow (the prompt's images together over the per-prompt vision budget) answers in the
            // same form, so a screenshot-heavy session compacts instead of failing on every turn, and
            // says what the counts are.
            error.context_length = details;
            error.message        = "This model's maximum context length is " + std::to_string(details->max_context) +
                            " tokens. However, your messages resulted in " + (details->exact ? "" : "more than ") +
                            std::to_string(details->prompt_tokens) +
                            " tokens. Please reduce the length of the messages." + vision_overflow_note(*details);
        }
        break;
    case infernix::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        error.param.clear();
        error.status = 400;
        error.code   = "thinking_budget_capacity_insufficient";
        break;
    case infernix::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case infernix::RequestErrorKind::InvalidMedia:
        error.status = 400;
        error.code   = "invalid_media";
        break;
    case infernix::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        error.retry_after_seconds = retry_after_seconds;
        break;
    case infernix::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        // Back at once: this client has waited its whole window, and OpenAI's SDK obeys the header, so a lane that frees a
        // second later stood empty for the rest of another window. A full queue (Overloaded) keeps the window.
        error.retry_after_seconds = std::min(retry_after_seconds, 1U);
        break;
    case infernix::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case infernix::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const infernix::product::media_acquire::Error& exception,
                                    std::uint32_t retry_after_seconds = 0) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case infernix::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case infernix::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case infernix::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case infernix::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        error.retry_after_seconds = std::min(retry_after_seconds, 1U); // as the queue's own timeout above
        break;
    case infernix::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

// A media or document source's bytes, charged to the request's aggregate media budget.
std::vector<std::uint8_t> acquire_source_bytes(const infernix::product::media_acquire::Source& source,
                                               infernix::product::media_acquire::Policy policy,
                                               Clock::time_point deadline,
                                               const std::function<bool()>& is_cancelled,
                                               std::size_t& remaining_bytes, std::uint32_t retry_after_seconds) {
    if (remaining_bytes == 0) {
        throw_media_error(infernix::product::media_acquire::Error(
            infernix::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = infernix::product::media_acquire::acquire_bytes(source, policy);
    } catch (const infernix::product::media_acquire::Error& exception) {
        throw_media_error(exception, retry_after_seconds);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_media");
    }
    remaining_bytes -= source_bytes.size();
    return source_bytes;
}

infernix::OwnedMedia acquire_media(const ContentPart& part, const infernix::product::media_acquire::Policy& policy,
                                   Clock::time_point deadline,
                                   const std::function<bool()>& is_cancelled,
                                   std::size_t& remaining_bytes,
                                   std::uint32_t retry_after_seconds) {
    // A rendered PDF page is bounded by the vision budget; the PDF's own bytes were charged already.
    // So were those of an image or video resolve_documents read.
    std::size_t uncharged_budget           = infernix::kMaximumPromptMediaBytes;
    std::vector<std::uint8_t> source_bytes = acquire_source_bytes(
        part.source, policy, deadline, is_cancelled, part.derived || part.charged ? uncharged_budget : remaining_bytes,
        retry_after_seconds);
    infernix::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? infernix::MediaKind::Image : infernix::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case infernix::product::media_acquire::SourceKind::Path:
    case infernix::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case infernix::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case infernix::product::media_acquire::SourceKind::Bytes:
        // A source read once for several requests keeps its URL or path (resolve_media_sources).
        media.source_name = part.source.value.empty() ? std::string("inline-bytes") : part.source.value;
        break;
    }
    media.bytes               = std::move(source_bytes);
    media.image_resize_policy = part.image_resize_policy;
    media.image_max_long_side = part.image_max_long_side;
    return media;
}

[[noreturn]] void
throw_request_error(const infernix::RequestError& exception,
                    std::string_view constraint_param               = "structured_outputs.grammar",
                    std::span<const std::string> tool_schema_params = {},
                    std::uint32_t retry_after_seconds               = 0) {
    throw ApiException(request_error_to_api_error(exception, constraint_param, tool_schema_params,
                                                  retry_after_seconds));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled,
                               std::uint32_t retry_after_seconds) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(infernix::RequestError(RequestErrorKind::QueueTimeout,
                                                   "inference request expired during preparation"),
                            "structured_outputs.grammar", {}, retry_after_seconds);
    }
}

// What a request's remote and file sources held, by source, kept while the request may be resolved again
// (prepare_with_fitting_pages), so that each is fetched once.
using FetchedSources = std::unordered_map<const infernix::product::media_acquire::Source*, std::vector<std::uint8_t>>;

// The request's documents resolved (documents.h): their bytes charged to the media budget, PDF pages read
// under the deadline and cancellation, their images within `page_token_limit`.
DocumentResolution resolve_request_documents(const GenerationRequest& request, const infernix::Engine& engine,
                                             PdfCache& cache, const infernix::product::media_acquire::Policy& policy,
                                             Clock::time_point deadline,
                                             const std::function<bool()>& is_cancelled,
                                             std::size_t& remaining_media_bytes, std::uint32_t retry_after_seconds,
                                             std::uint64_t page_token_limit, FetchedSources& fetched) {
    if (!has_documents(request)) { return {}; }
    DocumentResolveOptions options;
    options.vision           = engine.vision_image_budget();
    options.max_context      = engine.options().max_context;
    options.page_token_limit = page_token_limit;
    // Only a request with media of its own beside its PDFs is ever resolved twice.
    const bool keep = options.vision.image_tokens != nullptr && request.media_item_count() != 0;
    options.acquire = [&, keep](const infernix::product::media_acquire::Source& source) {
        using infernix::product::media_acquire::SourceKind;
        if (!keep || (source.kind != SourceKind::Url && source.kind != SourceKind::Path)) {
            return acquire_source_bytes(source, policy, deadline, is_cancelled, remaining_media_bytes, retry_after_seconds);
        }
        if (const auto held = fetched.find(&source); held != fetched.end()) {
            remaining_media_bytes -= std::min(remaining_media_bytes, held->second.size());
            return held->second;
        }
        return fetched
            .emplace(&source, acquire_source_bytes(source, policy, deadline, is_cancelled, remaining_media_bytes,
                                                   retry_after_seconds))
            .first->second;
    };
    options.checkpoint = [&] { check_preparation_control(deadline, is_cancelled, retry_after_seconds); };
    options.cache      = &cache;
    return resolve_documents(request, options);
}

class ServiceOutputSink final : public infernix::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(infernix::GenerationStart start) override {
        deliver([&] {
            if (sink_->on_start) { sink_->on_start(start); }
        });
    }

    void progress(infernix::PromptProgress progress) override {
        deliver([&] {
            if (sink_->on_progress) { sink_->on_progress(progress); }
        });
    }

    void timing(infernix::GenerationTimingObservation timing) override {
        deliver([&] {
            if (sink_->on_timing) { sink_->on_timing(timing); }
        });
    }

    void publish(infernix::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        deliver([&] {
            if (delta.channel == infernix::OutputChannel::Reasoning) {
                if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
            } else {
                if (sink_->on_content) { sink_->on_content(delta.text); }
            }
        });
    }

    void tool_call(infernix::ToolCallDelta delta) override {
        deliver([&] {
            if (sink_->on_tool_call) { sink_->on_tool_call(delta); }
        });
    }

    [[nodiscard]] bool disconnected() const noexcept { return disconnected_; }

private:
    template <class Callback>
    void deliver(Callback&& callback) {
        if (disconnected_) { return; }
        try {
            callback();
        } catch (const ClientDisconnected&) { disconnected_ = true; }
    }

    const StreamSink* sink_ = nullptr;
    bool disconnected_      = false;
};

} // namespace

infernix::EngineOptions make_engine_options(const ServeOptions& options, StartupObserver startup_observer,
                                            DiagnosticObserver diagnostic_observer) {
    infernix::EngineOptions engine_options;
    engine_options.artifact_path            = options.artifact_path;
    engine_options.lora_path                = options.lora_path;
    engine_options.loop_adapter_path        = options.loop_adapter_path;
    engine_options.loop_passes              = options.loop_passes;
    engine_options.loop_cd_omega            = options.loop_cd_omega;
    engine_options.loop_default_passes      = options.loop_default_passes;
    engine_options.loop_prompt_split        = options.loop_prompt_split;
    engine_options.ablate_sidecar_path      = options.ablate_sidecar_path;
    engine_options.dynamic_lora_path        = options.dynamic_lora_path;
    engine_options.dynamic_ablation         = options.dynamic_ablation;
    engine_options.chat_template_path       = options.chat_template_path;
    engine_options.ngram_volume_path        = options.ngram_volume_path;
    engine_options.ngram_residency          = options.ngram_residency;
    engine_options.expert_stripe_path       = options.expert_stripe_path;
    if (options.expert_state) {
        engine_options.expert_state_path = *options.expert_state;
    } else if (product::launch_model_limits(options.artifact_architecture).allows_implicit_expert_state()) {
        engine_options.expert_state_path = options.artifact_path + ".expert-state";
    }
    engine_options.expert_state_off         = options.expert_state && options.expert_state->empty(); // --expert-state off
    engine_options.thinking_budget_message  = options.thinking_budget_message;
    engine_options.route_trace_path        = options.route_trace;
    engine_options.device                   = options.device;
    engine_options.max_context              = options.max_context;
    engine_options.max_context_auto         = options.max_context_auto;
    engine_options.rope_yarn_factor          = options.rope_yarn_factor;
    engine_options.kv_capacity              = options.kv_capacity;
    engine_options.vram_headroom_bytes      = options.vram_headroom_bytes;
    engine_options.vram_past_budget         = options.vram_past_budget;
    engine_options.gpu_step_trace           = options.gpu_step_trace;
    engine_options.gpu_awake_seconds        = options.gpu_awake_seconds;
    engine_options.expert_tail_skip         = options.expert_tail_skip;
    engine_options.expert_a4_activations    = options.expert_a4_activations;
    engine_options.expert_a16_activations   = options.expert_a16_activations;
    engine_options.a8_activations           = options.a8_activations;
    engine_options.q8_weights               = options.q8_weights;
    engine_options.dense_weights            = options.weights;
    engine_options.embedding_host           = options.embedding_host;
    engine_options.head_screens             = options.head_screens;
    engine_options.max_concurrency          = options.max_concurrency + options.decision_lanes;
    engine_options.decision_lanes           = options.decision_lanes;
    engine_options.prefill_groups           = options.prefill_groups;
    engine_options.max_pending_requests     = options.max_pending_requests;
    engine_options.pending_timeout_ms       = options.pending_timeout_ms;
    engine_options.prefill_chunk            = options.prefill_chunk;
    engine_options.original_int8_prefill_kernel = options.original_int8_prefill_kernel;
    engine_options.prefill_split_workspace_mib  = options.prefill_split_workspace_mib;
    engine_options.original_nvfp4_prefill_kernel = options.original_nvfp4_prefill_kernel;
    // The lossless route runs no fast path.
    engine_options.fast_paths                    = options.fast_paths && !options.lossless;
    engine_options.lossless                      = options.lossless;
    if (options.causal_scoring) { engine_options.purpose = infernix::EnginePurpose::CausalScoring; }
    engine_options.fast_path_candidates          = options.fast_path_candidates;
    engine_options.fast_path_exclusions          = options.fast_path_exclusions;
    engine_options.kv_cache                  = options.kv_cache;
    engine_options.kv_cache_auto             = options.kv_cache_auto;
    engine_options.kv_window_cache           = options.kv_window_cache;
    engine_options.logits_dtype              = options.logits_dtype;
    engine_options.enable_vision             = options.enable_vision;
    engine_options.vision_offload            = options.vision_offload;
    engine_options.vision_max_merged_tokens  = options.vision_max_merged_tokens;
    engine_options.use_cuda_graph            = options.use_cuda_graph;
    engine_options.speculative              = options.speculative;
    engine_options.context_cache            = options.context_cache;
    engine_options.context_cost.preset_path = options.context_cost_presets;
    engine_options.media_cache_bytes        = options.media_cache_bytes;
    engine_options.media_live_bytes         = options.media_live_bytes;
    engine_options.ram_free_bytes           = options.ram_free_bytes;
    engine_options.ram_resize               = options.ram_resize;
    engine_options.cpu_rates_saved          = options.cpu_rates_saved;
    engine_options.expert_ram_bytes         = options.expert_ram_bytes;
    engine_options.expert_ram_layout        = options.expert_ram_layout;
    engine_options.expert_csf               = options.expert_csf;
    engine_options.expert_pin_bytes         = options.expert_pin_bytes;
    engine_options.media_preprocess_threads = options.media_preprocess_threads;
    engine_options.startup_observer         = std::move(startup_observer);
    engine_options.diagnostic_observer      = std::move(diagnostic_observer);
    return engine_options;
}

GenerationService::GenerationService(ServeOptions options, StartupObserver startup_observer,
                                     DiagnosticObserver diagnostic_observer)
    : options_(std::move(options)) {
    engine_ = std::make_unique<infernix::Engine>(
        make_engine_options(options_, std::move(startup_observer), std::move(diagnostic_observer)));
    resolve_model_defaults(options_, engine_->load_summary().architecture);
    if (product::launch_model_limits(options_.artifact_architecture).server_reports_settled_options()) {
        // What the Engine settled: the context, the chunk, the cache tiers and the drafter.
        const auto& resolved = engine_->options();
        options_.max_context = resolved.max_context;
        options_.kv_capacity = resolved.kv_capacity;
        options_.prefill_chunk = resolved.prefill_chunk;
        options_.allow_prefix_reuse = resolved.context_cache.enabled;
        options_.context_cache = resolved.context_cache;
        options_.use_cuda_graph = resolved.use_cuda_graph;
        options_.speculative = resolved.speculative;
    }
    // Always kept: the `req#N done` line names a miss's kind and counts, the request JSONL carries the whole
    // record. The divergence windows are the JSONL's alone, so without it none is decoded (RX-29). The bytes, not
    // the validated text: a window starts and ends on a token, so its first and last character are usually cut, and
    // the tracker replaces those bytes itself.
    PrefixMissTracker::Detokenize windows;
    if (!options_.request_log_jsonl.empty()) {
        windows = [engine = engine_.get()](std::span<const infernix::TokenId> ids) {
            return engine->detokenize_bytes(ids);
        };
    }
    prefix_misses_ = std::make_unique<PrefixMissTracker>(std::move(windows));
    request_capacity_ = std::make_shared<RequestCapacity>(request_lifetime_capacity(options_));
    if (options_.keep_awake) { keep_awake_ = std::make_shared<KeepAwake>(std::chrono::minutes(10)); }
    count_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.decision_lanes +
        options_.max_pending_requests);
    score_queue_ = std::make_shared<ScoreQueue>();
    pdf_cache_   = std::make_shared<PdfCache>(kPdfCacheBytes);
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy, bool admitted,
                                            std::optional<Clock::time_point> shared_deadline) const {
    auto lifetime = acquire_lifetime(request_capacity_, deadline_policy, "inference request queue is full",
                                     admitted, shared_deadline);
    if (keep_awake_) { lifetime->awake = keep_awake_->hold(); }
    return lifetime;
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_lifetime(const std::shared_ptr<RequestCapacity>& capacity,
                                    DeadlinePolicy deadline_policy, const char* full_message,
                                    bool admitted, std::optional<Clock::time_point> shared_deadline) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(capacity->mutex);
        // An admitted request continuing after a server-side tool already holds a slot until its
        // response is released, so its next generation is never refused by the bound it counts in.
        if (!admitted && capacity->active >= capacity->maximum) {
            throw_request_error(infernix::RequestError(RequestErrorKind::Overloaded, full_message),
                                "structured_outputs.grammar", {}, queue_retry_after_seconds());
        }
        ++capacity->active;
    }
    try {
        Clock::time_point deadline = deadline_policy == DeadlinePolicy::UnboundedStartup
                                         ? Clock::time_point::max()
                                         : started + std::chrono::milliseconds(options_.pending_timeout_ms);
        // A decision's questions end by its one deadline (DR-665), never later than their own.
        if (shared_deadline) { deadline = std::min(deadline, *shared_deadline); }
        return std::make_shared<RequestLifetime>(capacity, started, deadline);
    } catch (...) {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           infernix::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled) const {
    return prepare_impl(request, consumer_mode, std::move(observation), std::move(is_cancelled),
                        options_.allow_prefix_reuse ? CacheParticipation::ReadWrite
                                                    : CacheParticipation::Disabled,
                        DeadlinePolicy::ClientPendingTimeout);
}

PreparedRequest GenerationService::prepare_continuation(
    const GenerationRequest& request, GenerationConsumerMode consumer_mode,
    infernix::GenerationObservationOptions observation, std::function<bool()> is_cancelled) const {
    return prepare_impl(request, consumer_mode, std::move(observation), std::move(is_cancelled),
                        options_.allow_prefix_reuse ? CacheParticipation::ReadWrite
                                                    : CacheParticipation::Disabled,
                        DeadlinePolicy::ClientPendingTimeout, /*admitted=*/true);
}

void GenerationService::resolve_media_sources(std::vector<ContentPart>& parts, std::function<bool()> is_cancelled,
                                              Clock::time_point deadline) const {
    // Without vision each question's preparation refuses the media (vision_disabled) before reading anything.
    if (!options_.enable_vision) { return; }
    std::size_t remaining_media_bytes = std::min(options_.max_request_bytes, infernix::kMaximumPromptMediaBytes);
    read_media_sources_once(parts, [&](const infernix::product::media_acquire::Source& source) {
        return acquire_source_bytes(source, request_media_policy(options_), deadline, is_cancelled, remaining_media_bytes,
                                    queue_retry_after_seconds());
    });
}

void read_media_sources_once(
    std::vector<ContentPart>& parts,
    const std::function<std::vector<std::uint8_t>(const infernix::product::media_acquire::Source&)>& read) {
    using infernix::product::media_acquire::SourceKind;
    for (ContentPart& part : parts) {
        // A text part's source is the default (an empty path): it names nothing to read.
        if (part.kind == ContentKind::Text) { continue; }
        auto& source = part.source;
        if ((source.kind != SourceKind::Url && source.kind != SourceKind::Path) || source.value.empty()) { continue; }
        source.bytes = read(source);
        source.kind  = SourceKind::Bytes;
    }
}

namespace {
// Counts one request while it is prepared, on every way out.
class PreparingScope {
public:
    explicit PreparingScope(std::atomic<std::uint32_t>& count) noexcept : count_(count) { count_.fetch_add(1, std::memory_order_relaxed); }
    ~PreparingScope() { count_.fetch_sub(1, std::memory_order_relaxed); }
    PreparingScope(const PreparingScope&)            = delete;
    PreparingScope& operator=(const PreparingScope&) = delete;

private:
    std::atomic<std::uint32_t>& count_;
};
} // namespace

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                infernix::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                CacheParticipation cache_participation,
                                                DeadlinePolicy deadline_policy,
                                                bool admitted) const {
    // Without vision, a tool result's media becomes a text note (omit_tool_result_media); the user's still fails below.
    if (!options_.enable_vision && request.media_item_count() != 0) {
        if (std::optional<GenerationRequest> noted = omit_tool_result_media(request)) {
            return prepare_impl(*noted, consumer_mode, std::move(observation), std::move(is_cancelled),
                                cache_participation, deadline_policy, admitted);
        }
    }
    // A conversation that ends in a repeated tool step (tool_loop_guard.h): the guarded request instead, which does not
    // fire again. A token constraint owns every output step, so it is left alone.
    if (options_.tool_loop_guard && request.token_constraint.empty()) {
        if (std::optional<GuardedRequest> guarded = apply_tool_loop_guard(request, options_.sampling_overrides.presence_penalty, engine_->sampling_defaults())) {
            PreparedRequest out = prepare_impl(guarded->request, consumer_mode, std::move(observation),
                                               std::move(is_cancelled), cache_participation, deadline_policy, admitted);
            out.tool_loop = guarded->loop;
            // The client's next turn carries the reply but not the note, so an idle prefill of this conversation would
            // compute a continuation no request reads (everything before the note stays in the prefix cache).
            out.next_turn.reset();
            return out;
        }
    }
    // An orderly stop (GenerationService::stop) ends this preparation too: it can no longer submit, so decoding or
    // fetching on would only hold the worker. Its end is the server's, unavailable, not the client's disconnect
    // (RX-1096).
    is_cancelled = [this, client = std::move(is_cancelled)] {
        return stopping_.load(std::memory_order_acquire) || (client && client());
    };
    PreparedRequest prepared;
    prepared.constraint_param               = request.constraint_param;
    prepared.tool_schema_params             = tool_declaration_params(request);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    infernix::RequestOptions request_options  = to_request_options(
        request, options_, semantics, cache_participation == CacheParticipation::ReadWrite);
    request_options.ngram_session = request.ngram_session;
    prepared.thinking_budget      = request_options.execution.thinking.budget;
    prepared.reasoning_effort     = semantics.requested_effort();
    prepared.preserve_thinking    = semantics.preserve_thinking;
    const bool request_has_media  = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (!request.stop_token_ids.empty()) {
        const std::uint64_t vocabulary = engine_->model_metadata().vocab_size;
        for (const infernix::TokenId id : request.stop_token_ids) {
            if (id < 0 || static_cast<std::uint64_t>(id) >= vocabulary) {
                ApiError error;
                error.status  = 400;
                error.param   = "stop_token_ids";
                error.code    = "invalid_token_id";
                error.message = "stop token id " + std::to_string(id) + " is outside the model's vocabulary of " +
                                std::to_string(vocabulary) + " tokens";
                throw ApiException(std::move(error));
            }
        }
    }
    prepared.lifetime = acquire_request_lifetime(deadline_policy, admitted, request.pending_deadline);
    const PreparingScope preparing(preparing_); // until the Engine has it, or it is refused
    prepared.started  = prepared.lifetime->started;

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes = 0;
        FetchedSources fetched;
        const auto resolve = [&](std::uint64_t page_token_limit) {
            remaining_media_bytes = std::min(options_.max_request_bytes, infernix::kMaximumPromptMediaBytes);
            return resolve_request_documents(request, *engine_, *pdf_cache_, request_media_policy(options_), prepared.lifetime->deadline, is_cancelled,
                                             remaining_media_bytes, queue_retry_after_seconds(), page_token_limit,
                                             fetched);
        };
        const auto prepare_prompt = [&](const DocumentResolution& documents) {
            prepared.citations               = documents.citations;
            const GenerationRequest& lowered = documents.request ? *documents.request : request;
            const bool lowered_has_media     = lowered.media_item_count() != 0;
            infernix::PromptInput input =
                to_prompt_input(lowered, semantics, [&](const ContentPart& part) {
                    return acquire_media(part, request_media_policy(options_), prepared.lifetime->deadline, is_cancelled,
                                         remaining_media_bytes, queue_retry_after_seconds());
                });
            prepared.acquisition_seconds =
                std::chrono::duration<double>(Clock::now() - acquisition_started).count();
            check_preparation_control(prepared.lifetime->deadline, is_cancelled,
                                      queue_retry_after_seconds());
            // Idle-time prefill of the finished turn (hybrid-prefix-cache-spec §7.9): a text chat whose
            // next request appends to it keeps its lowered conversation for run().
            const auto& cache = engine_->options().context_cache;
            if (cache_participation == CacheParticipation::ReadWrite && cache.enabled &&
                cache.hybrid.next_turn_prefill_quiet.value_or(std::chrono::milliseconds{0}).count() > 0 &&
                request.continuation == infernix::PromptContinuationMode::NewAssistantTurn &&
                !lowered_has_media && request.readout_tokens.empty() &&
                request.token_constraint.empty() && !request.ignore_eos && request.max_tokens > 0) {
                // Optional: a copy refused for memory leaves only the warming out, never the request (RX-1259).
                try {
                    prepared.next_turn = input;
                } catch (const std::bad_alloc&) { prepared.next_turn.reset(); }
            }
            const PreparationControl control{
                .deadline     = prepared.lifetime->deadline,
                .cancellation = CancellationView(is_cancelled),
            };
            infernix::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
            prepared.media                  = submitted_media(lowered, prompt.summary().media);
            return prompt;
        };
        infernix::PreparedPrompt prompt = prepare_with_fitting_pages(resolve, prepare_prompt);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled,
                                  queue_retry_after_seconds());
        const SettledThinking thinking =
            settle_thinking(request, options_, semantics, prompt.summary(), request_options.execution.thinking,
                            request_options.execution.requested_output_tokens, engine_->options().max_context);
        prepared.enable_thinking            = thinking.enabled;
        request_options.execution.thinking  = thinking.controls;
        if (thinking.output_cap) {
            request_options.execution.requested_output_tokens =
                std::min(request_options.execution.requested_output_tokens, *thinking.output_cap);
        }
        prepared.thinking_budget            = thinking.controls.budget;
        prepared.reasoning_effort           = thinking.effort;
        prepared.prompt_tokens           = static_cast<int>(prompt.summary().prompt_tokens);
        // The prompt's ids for the prefix-miss diagnosis (CF-08), which the console line reports with or
        // without the request log (RX-29), and for the request log's output-overlap figure (CF-07).
        const auto ids = prompt.token_ids();
        prepared.prompt_ids.assign(ids.begin(), ids.end());
        prepared.prompt_media = prompt.media_items();
        prepared.prefix_cache_participates = cache_participation == CacheParticipation::ReadWrite;
        prepared.preparation             = prompt.preparation_stats();
        prepared.service_prepare_seconds = std::max(
            0.0, std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count() -
                     prepared.preparation.seconds);
        if (observation.first_token) {
            observation.first_token = [callback = std::move(observation.first_token),
                                       seconds  = prepared.service_prepare_seconds](
                                          infernix::GenerationFirstTokenObservation first) {
                first.prepare_seconds += seconds;
                callback(first);
            };
        }
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? infernix::OutputConsumerMode::Streaming
                                                  : infernix::OutputConsumerMode::Aggregate,
                                              std::move(observation), prepared.lifetime->deadline);
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException& exception) {
        // A preparation cancelled by the server's stop answers as the stop does (RX-1096).
        if (stopping_.load(std::memory_order_acquire) && exception.error().code == "client_disconnected") {
            throw_request_error(infernix::RequestError(infernix::RequestErrorKind::Unavailable, "the server is stopping"),
                                request.constraint_param, prepared.tool_schema_params, queue_retry_after_seconds());
        }
        throw;
    } catch (const infernix::RequestError& exception) {
        if (stopping_.load(std::memory_order_acquire) && exception.kind() == infernix::RequestErrorKind::Cancelled) {
            throw_request_error(infernix::RequestError(infernix::RequestErrorKind::Unavailable, "the server is stopping"),
                                request.constraint_param, prepared.tool_schema_params, queue_retry_after_seconds());
        }
        throw_request_error(exception, request.constraint_param, prepared.tool_schema_params,
                            queue_retry_after_seconds());
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    return count_impl(request, std::move(is_cancelled), true);
}

int GenerationService::probe_prompt_tokens(const GenerationRequest& request) const {
    return count_impl(request, {}, false);
}

int GenerationService::count_impl(const GenerationRequest& request, std::function<bool()> is_cancelled,
                                  bool keep_awake) const {
    if (!options_.enable_vision && request.media_item_count() != 0) {
        if (std::optional<GenerationRequest> noted = omit_tool_result_media(request)) {
            return count_impl(*noted, std::move(is_cancelled), keep_awake);
        }
    }
    // The prompt Messages would run: the guard's note counts (tool_loop_guard.h).
    if (options_.tool_loop_guard && request.token_constraint.empty()) {
        if (std::optional<GuardedRequest> guarded = apply_tool_loop_guard(request, options_.sampling_overrides.presence_penalty, engine_->sampling_defaults())) {
            return count_impl(guarded->request, std::move(is_cancelled), keep_awake);
        }
    }
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const std::shared_ptr<RequestLifetime> lifetime = acquire_lifetime(
        count_capacity_, DeadlinePolicy::ClientPendingTimeout, "token count queue is full");
    if (keep_awake && keep_awake_) { lifetime->awake = keep_awake_->hold(); }
    const Clock::time_point deadline        = lifetime->deadline;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        std::size_t remaining_media_bytes = 0;
        FetchedSources fetched;
        const auto resolve = [&](std::uint64_t page_token_limit) {
            remaining_media_bytes = std::min(options_.max_request_bytes, infernix::kMaximumPromptMediaBytes);
            return resolve_request_documents(request, *engine_, *pdf_cache_, request_media_policy(options_), deadline, is_cancelled,
                                             remaining_media_bytes, queue_retry_after_seconds(), page_token_limit,
                                             fetched);
        };
        const auto count = [&](const DocumentResolution& documents) {
            infernix::PromptInput input = to_prompt_input(
                documents.request ? *documents.request : request, semantics, [&](const ContentPart& part) {
                    return acquire_media(part, request_media_policy(options_), deadline, is_cancelled, remaining_media_bytes,
                                         queue_retry_after_seconds());
                });
            check_preparation_control(deadline, is_cancelled, queue_retry_after_seconds());
            const PreparationControl control{
                .deadline     = deadline,
                .cancellation = CancellationView(is_cancelled),
            };
            return static_cast<int>(engine_->count_tokens(std::move(input), control));
        };
        // The pages as Messages would send them, so the count is that prompt's.
        const int prompt_tokens = prepare_with_fitting_pages(resolve, count);
        check_preparation_control(deadline, is_cancelled, queue_retry_after_seconds());
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const infernix::RequestError& exception) {
        throw_request_error(exception, "structured_outputs.grammar", {},
                            queue_retry_after_seconds());
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

bool GenerationService::admit(PreparedRequest& prepared, std::function<bool()> is_cancelled,
                              std::chrono::steady_clock::time_point until) const {
    infernix::CancellationView cancellation;
    if (is_cancelled) { cancellation = infernix::CancellationView(std::move(is_cancelled)); }
    try {
        return prepared.generation.await_admission(cancellation, until);
    } catch (const infernix::RequestError& exception) {
        throw_request_error(exception, prepared.constraint_param, prepared.tool_schema_params,
                            queue_retry_after_seconds());
    }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    infernix::OutputSink* public_sink = output_sink.get();
    infernix::CancellationView cancellation;
    if (is_cancelled || sink != nullptr) {
        cancellation = infernix::CancellationView(
            [external = std::move(is_cancelled), sink, observed = output_sink.get()]() {
                return (observed && observed->disconnected()) || (external && external()) ||
                       (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
            });
    }

    infernix::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const infernix::RequestError& exception) {
        throw_request_error(exception, prepared.constraint_param, prepared.tool_schema_params,
                            queue_retry_after_seconds());
    }
    GenerationOutcome outcome;
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.generated_token_ids = std::move(result.generated_token_ids);
    if (!options_.request_log_jsonl.empty()) {
        const auto& ids = prepared.prompt_ids;
        outcome.prompt_ids_sha256 = models::sha256_hex(models::sha256(
            std::span(reinterpret_cast<const std::uint8_t*>(ids.data()), ids.size() * sizeof(TokenId))));
        if (const auto overlap = output_overlap(prepared.prompt_ids, outcome.generated_token_ids)) {
            outcome.output_4grams           = overlap->total;
            outcome.output_4grams_in_prompt = overlap->found;
        }
    }
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.thinking            = result.thinking;
    outcome.constraint          = result.constraint;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);
    outcome.readout             = std::move(result.readout);
    outcome.constrained_draws   = std::move(result.constrained_draws);

    // The serve's preparation precedes the Engine's: the request's preparation, first token and
    // total include it.
    outcome.timings = result.timings;
    outcome.timings.prepare_seconds += prepared.service_prepare_seconds;
    // A request that emitted no token has no first-token time (zero, as the Engine reports it): the serve's
    // preparation alone is no time to first token (RX-1067).
    outcome.timings.first_token_seconds =
        result.timings.first_token_seconds > 0.0
            ? outcome.timings.prepare_seconds +
                  std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds)
            : 0.0;
    outcome.timings.total_seconds += prepared.service_prepare_seconds;
    outcome.engine_timing               = result.engine_timing;
    outcome.first_output_timing         = std::move(result.first_output_timing);
    outcome.scheduling                  = result.scheduling;
    outcome.admission                   = result.admission;
    outcome.engine_request_id           = result.engine_request_id;
    outcome.computed_prefill_tokens     = result.computed_prefill_tokens;
    outcome.reused_prompt_tokens        = result.reused_prompt_tokens;
    outcome.cached_block_tokens         = result.cached_block_tokens;
    outcome.cache_created_prompt_tokens = result.cache_created_prompt_tokens;
    outcome.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.speculative                 = std::move(result.speculative);
    outcome.ablation_gate               = result.ablation_gate;
    outcome.prefilled_tokens            = prefilled_prompt_tokens(result);
    outcome.ablated                     = ran_ablated(result, engine_->options());
    outcome.expert_cache                = result.expert_cache;
    outcome.ngram_archive               = result.ngram_archive;
    if (prefix_misses_ != nullptr && !prepared.prompt_ids.empty()) {
        // The optional diagnosis cannot fail this request any more than a cut window can: whatever
        // it gives up on, the finished generation and its own context stay intact.
        auto settlement = prefix_misses_->settle(outcome.engine_request_id, prepared.prompt_ids,
                                                 outcome.generated_token_ids, outcome.reused_prompt_tokens,
                                                 outcome.computed_prefill_tokens,
                                                 prepared.prefix_cache_participates, prepared.prompt_media);
        outcome.prefix_miss                   = std::move(settlement.miss);
        outcome.prefix_miss_diagnostic_failed = settlement.diagnostic_failed;
    }

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    schedule_next_turn(prepared, outcome);
    return outcome;
}

// A reply that ended on its own (a stop token or string; not cut by its limit, not cancelled) is
// followed by the conversation's next request: the Engine prefills that request's history while it
// is idle (hybrid-prefix-cache-spec §7.9). The reply is appended as the client receives it and
// sends it back: content, reasoning and tool calls (the template renders no call identifier).
void GenerationService::schedule_next_turn(PreparedRequest& prepared,
                                           const GenerationOutcome& outcome) const {
    if (!prepared.next_turn) { return; }
    infernix::PromptInput conversation = std::move(*prepared.next_turn);
    prepared.next_turn.reset();
    if (outcome.finish_reason != infernix::FinishReason::StopToken &&
        outcome.finish_reason != infernix::FinishReason::StopString) {
        return;
    }
    // The pass runs stock: a conversation that the gate has selected resumes from its own states and would never read this one's.
    if (outcome.ablation_gate && outcome.ablated) { return; }
    try {
        infernix::ChatMessage reply;
        reply.role = ChatRole::Assistant;
        if (!outcome.text.empty()) {
            reply.parts.push_back(infernix::MessagePart{
                .kind = infernix::MessagePartKind::Text, .text = outcome.text, .media = {}});
        }
        reply.reasoning_content = outcome.reasoning;
        reply.tool_calls.reserve(outcome.tool_calls.size());
        for (std::size_t i = 0; i < outcome.tool_calls.size(); ++i) {
            reply.tool_calls.push_back(infernix::ToolCall{.id             = "call_" + std::to_string(i),
                                                          .name           = outcome.tool_calls[i].name,
                                                          .arguments_json = outcome.tool_calls[i].arguments_json});
        }
        conversation.messages.push_back(std::move(reply));
    } catch (...) { return; }
    engine_->prefill_next_turn(std::move(conversation));
}

ScoreOutcome GenerationBackend::score(const ScoreRequest&, std::function<bool()>) {
    throw ApiException(ApiError{.status  = 501,
                                .type    = "not_supported",
                                .message = "this server does not score: start infernix-serve with --causal-scoring",
                                .code    = "scoring_not_enabled"});
}

ScoreOutcome GenerationService::score(const ScoreRequest& request, std::function<bool()> is_cancelled) {
    if (engine_->options().purpose != infernix::EnginePurpose::CausalScoring) {
        return GenerationBackend::score(request, std::move(is_cancelled));
    }
    // Admission as a generation's: at most --max-pending-requests wait beside the one scoring, each until
    // --pending-timeout-ms.
    const std::shared_ptr<RequestLifetime> lifetime =
        acquire_request_lifetime(DeadlinePolicy::ClientPendingTimeout, false);
    ScoreOutcome outcome;
    outcome.chat_template_applied = request.apply_chat_template;
    outcome.top_k                 = request.top_k;
    std::vector<infernix::TokenId> tokens;
    bool prompt_thinking = false;
    // Preparation honours the client's disconnect and the pending deadline as a generation's does: checked before the
    // work, after the prompt (which also ends before the continuation starts) and after the continuation, never inside
    // one tokenization. The turn's own check (wait_for_score_turn) follows; its FIFO starts there, at ready time.
    const auto check_control = [&] {
        check_preparation_control(lifetime->deadline, is_cancelled, queue_retry_after_seconds());
    };
    try {
        check_control();
        if (request.apply_chat_template) {
            // The prompt /v1/chat/completions would prefill for the same turns, generation prompt
            // included: the same semantics, translation and Engine::prepare.
            // The turns as chat would send them: a conversation ending in a repeated tool step gets the guard's note and
            // thinking there, so the same history scores the same prompt (docs/serving.md, Teacher-forced scoring).
            std::optional<GuardedRequest> guarded;
            if (options_.tool_loop_guard && request.chat.token_constraint.empty()) {
                guarded = apply_tool_loop_guard(request.chat, options_.sampling_overrides.presence_penalty, engine_->sampling_defaults());
            }
            const GenerationRequest& chat_turns = guarded ? guarded->request : request.chat;
            const ResolvedPromptSemantics semantics = resolve_prompt_semantics(chat_turns, options_);
            outcome.enable_thinking                 = semantics.enable_thinking;
            // --dynamic-ablation's form, as the frontend renders it: off for effort none, or thinking off without one.
            prompt_thinking = semantics.reasoning_effort ? *semantics.reasoning_effort != infernix::ReasoningEffort::None
                                                         : semantics.enable_thinking != false;
            infernix::PromptInput input = to_prompt_input(chat_turns, semantics, [](const ContentPart&) -> infernix::OwnedMedia {
                throw std::invalid_argument("scoring takes text only");
            });
            const PreparationControl control{
                .deadline     = lifetime->deadline,
                .cancellation = CancellationView(is_cancelled),
            };
            const infernix::PreparedPrompt prepared = engine_->prepare(std::move(input), control);
            tokens.assign(prepared.token_ids().begin(), prepared.token_ids().end());
        } else {
            tokens = engine_->tokenize_text(request.prompt);
        }
        check_control();
    } catch (const ApiException&) { throw; } catch (const infernix::RequestError& exception) {
        throw_request_error(exception, "structured_outputs.grammar", {}, queue_retry_after_seconds());
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    if (tokens.empty()) { bad_request("the prompt encodes to no tokens", "prompt", "empty_prompt"); }
    outcome.prompt_tokens                       = static_cast<std::uint32_t>(tokens.size());
    // A prompt that fills the window leaves no room for any continuation: refused before that is read.
    if (tokens.size() >= engine_->options().max_context && !request.continuation.empty()) {
        bad_request("the prompt alone is " + std::to_string(tokens.size()) + " tokens, which leaves a continuation no room in the scoring window of " +
                        std::to_string(engine_->options().max_context),
                    "continuation", "context_length_exceeded");
    }
    const std::vector<infernix::TokenId> scored = engine_->tokenize_text(request.continuation);
    check_control();
    if (scored.empty()) {
        bad_request("the continuation encodes to no tokens", "continuation", "continuation_required");
    }
    tokens.insert(tokens.end(), scored.begin(), scored.end());
    if (tokens.size() > engine_->options().max_context) {
        bad_request("prompt and continuation are " + std::to_string(tokens.size()) +
                        " tokens, past the scoring window of " +
                        std::to_string(engine_->options().max_context),
                    "continuation", "context_length_exceeded");
    }
    infernix::ScoreOptions score_options;
    score_options.top_k                = request.top_k;
    score_options.prompt_hidden_states = request.hidden_states;
    score_options.hidden_states_at_last_user_end = request.hidden_states_at_last_user_end;
    score_options.prompt_templated     = request.apply_chat_template; // --dynamic-ablation reads a templated prompt
    score_options.prompt_thinking      = prompt_thinking;
    score_options.shared_prompt        = true; // several continuations of one prompt come as one request each
    infernix::ScoreResult result;
    {
        // The scoring Engine's turn, in arrival order (ScoreQueue): a request whose client disconnects, or that is
        // still waiting at its deadline, leaves the queue; one that has started scoring runs to its end.
        ScoreQueue& queue = *score_queue_;
        const ScoreAdmission admission = wait_for_score_turn(queue, lifetime->deadline, is_cancelled);
        if (admission == ScoreAdmission::Cancelled) {
            throw ApiException(ApiError{.status  = 499,
                                        .type    = "request_cancelled",
                                        .message = "client disconnected while the score waited for its turn",
                                        .code    = "client_disconnected"});
        }
        if (admission == ScoreAdmission::Closed) {
            throw_request_error(infernix::RequestError(RequestErrorKind::Unavailable, "the server is stopping"),
                                "structured_outputs.grammar", {}, queue_retry_after_seconds());
        }
        if (admission == ScoreAdmission::Expired) {
            throw_request_error(infernix::RequestError(RequestErrorKind::QueueTimeout,
                                                       "the score waited past --pending-timeout-ms for its turn"),
                                "structured_outputs.grammar", {}, queue_retry_after_seconds());
        }
        struct Turn {
            ScoreQueue& queue;
            ~Turn() { finish_score_turn(queue); }
        } turn{queue};
        try {
            result = engine_->score_tokens(std::move(tokens), outcome.prompt_tokens, score_options);
        } catch (const std::invalid_argument& exception) {
            bad_request(exception.what(), {}, "invalid_score_request");
        } catch (const infernix::EngineStopping&) {
            // A stop between this ticket's admission and the Engine's acceptance: the Engine refuses the call with
            // its typed stopping error, which is the shutdown, not a server fault (any other failure stays one).
            throw_request_error(infernix::RequestError(RequestErrorKind::Unavailable, "the server is stopping"),
                                "structured_outputs.grammar", {}, queue_retry_after_seconds());
        }
    }
    const auto text = [this](infernix::TokenId id) {
        return engine_->detokenize_bytes(std::span<const infernix::TokenId>(&id, 1));
    };
    // The Engine's flat arrays are the outcome; each distinct token the response names is detokenized once, here after
    // the GPU turn (candidates RX-308).
    if (result.logprobs.size() != scored.size() || result.top_ids.size() != scored.size() * request.top_k ||
        result.top_logprobs.size() != result.top_ids.size()) {
        throw std::logic_error("the scoring Engine returned arrays that do not match the continuation");
    }
    outcome.target_ids   = scored;
    outcome.logprobs     = std::move(result.logprobs);
    outcome.top_ids      = std::move(result.top_ids);
    outcome.top_logprobs = std::move(result.top_logprobs);
    const auto name = [&](infernix::TokenId id) {
        if (!outcome.texts.contains(id)) { outcome.texts.set(id, text(id)); }
    };
    for (const infernix::TokenId id : outcome.target_ids) { name(id); }
    for (const infernix::TokenId id : outcome.top_ids) { name(id); }
    outcome.hidden_states       = std::move(result.hidden_states);
    outcome.hidden_state_layers = result.hidden_state_layers;
    outcome.ablation_gate       = result.ablation_gate;
    return outcome;
}

void GenerationService::warmup() {
    if (engine_->options().purpose == infernix::EnginePurpose::CausalScoring) { return; }
    const auto generate = [this](int max_tokens, bool ignore_eos) {
        GenerationRequest request;
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens = max_tokens;
        request.ignore_eos = ignore_eos;
        PreparedRequest prepared =
            prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {},
                         CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
        run(prepared, nullptr);
    };
    generate(4, false);
    // Before READY, max-concurrency requests at the server's default sampling, of staggered lengths
    // (32 + 16 i tokens, end of sequence ignored), so the decode rounds pass every batch size from 1 to
    // the maximum and back, each for several rounds: a Program's decode, verification and draft graphs
    // run eagerly once and are captured on the next round, so a fresh server's first requests replay
    // them instead. The widths are those the default draft policy picks; requests use no prefix cache.
    // Candidates §7.6 D14: Dense8, the slower of the first two concurrent requests' TTFT 0.535 -> 0.389 s
    // (three servers each), startup about 1 s longer (2026-10-28).
    const std::uint32_t rows = std::max<std::uint32_t>(1, options_.max_concurrency);
    std::vector<std::exception_ptr> errors(rows);
    // Every started request thread is joined before this returns or throws: a launch that fails (no thread left)
    // reaches the startup log as an error instead of ending the process (RX-455).
    auto body = [&](std::uint32_t i) {
        try {
            generate(32 + 16 * static_cast<int>(i), true);
        } catch (...) {
            errors[i] = std::current_exception();
        }
    };
    run_joined(rows, body);
    for (const auto& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
}

} // namespace infernix::serve
