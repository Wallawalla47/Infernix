#include "serve/http_server.h"

#include "core/scoped_threads.h"
#include "serve/decide.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/request_events.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

RequestJson error_answer(const std::string& code, const std::string& message) {
    RequestJson answer;
    answer["type"]    = "error";
    answer["code"]    = code;
    answer["message"] = message;
    return answer;
}

GenerationRequest question_request(const DecideRequest& request, const DecideQuestion& question,
                                   std::span<const DecideLabel> labels, std::string_view evidence,
                                   const std::optional<DecideSchedule>& schedule) {
    GenerationRequest generation;
    generation.messages        = decide_messages(request, question, labels, evidence);
    generation.enable_thinking = false;
    // The decision is read, and a primitive generated, where the answer starts: on a model that writes its own reply
    // header (Inkling 2) the prompt ends with it.
    generation.open_answer = true;
    // Queued first, on a decision lane when one is reserved (--decision-lanes).
    generation.decision = true;
    // Greedy and penalty-free: penalties would push a repeated digit away from the answer.
    generation.sampling.temperature       = 0.0;
    generation.sampling.presence_penalty  = 0.0;
    generation.sampling.frequency_penalty = 0.0;
    // Only the declared tokens may end the run; the checkpoint's EOS is never among them.
    generation.ignore_eos = true;
    if (schedule) {
        generation.token_constraint = schedule->constraint;
        generation.max_tokens = static_cast<int>(schedule->constraint.steps.size());
        if (schedule->terminator >= 0) { generation.stop_token_ids = {schedule->terminator}; }
        return generation;
    }
    // A readout is taken before the one staged token is chosen.
    generation.max_tokens = 1;
    generation.readout_tokens.reserve(question.options.size());
    for (std::size_t i = 0; i < question.options.size(); ++i) {
        generation.readout_tokens.push_back(labels[i].token);
    }
    return generation;
}

ApiError internal_error(std::string message, std::string code) {
    return ApiError{.status  = 500,
                    .type    = "internal_error",
                    .message = std::move(message),
                    .code    = std::move(code)};
}

} // namespace

void HttpServer::handle_decide(const httplib::Request& req, httplib::Response& res) {
    // The decision's --pending-timeout-ms window (DR-665): its evidence reads and its first question share
    // it instead of each taking a fresh one; a later question's window starts when it is submitted (RX-731).
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    DecideRequest request;
    std::vector<std::optional<DecideSchedule>> schedules;
    try {
        require_generation();
        request = parse_decide_request(parse_json_body(req), decide_labels_.size());
        if (!request.model.empty()) {
            request.model = resolve_openai_model(request.model, public_model_id_, options_.any_model_name);
        }
        const DecideEncoder encode = [this](std::string_view text) {
            return service_->tokenize_text(text);
        };
        for (const DecideQuestion& question : request.questions) {
            schedules.push_back(decide_generates(question.kind)
                                    ? std::optional(decide_schedule(question, encode))
                                    : std::nullopt);
        }
        // One evidence snapshot for the decision (RX-57): each URL and file part is read once here, and every
        // question's request carries those bytes. A failed read fails the decision, not one question.
        if (request.has_parts()) {
            service_->resolve_media_sources(request.parts, [&req] { return client_disconnected(req); }, deadline);
        }
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }

    struct QuestionRun {
        std::vector<infernix::MediaGeometry> media;
        std::optional<PreparedRequest> prepared;
        std::shared_ptr<RequestLifecycle> lifecycle;
        std::optional<RequestJson> answer;
        std::optional<ApiError> error;
        int prompt_tokens             = 0;
        int output_tokens             = 0;
        std::uint32_t computed_tokens = 0;
        std::uint32_t cached_tokens   = 0;
    };
    const auto disconnected = [&req] { return client_disconnected(req); };
    std::vector<QuestionRun> runs(request.questions.size());
    const std::string evidence = decide_evidence(request);

    // A question's request holds the evidence, pictures included: it is built when its turn comes and ends here.
    const auto prepare = [&](std::size_t q, std::chrono::steady_clock::time_point pending) {
        QuestionRun& run           = runs[q];
        const std::uint64_t req_id = ++request_seq_;
        GenerationRequest generation;
        const RequestLogMetadata metadata{
            .http_request_id        = res.get_header_value("x-request-id"),
            .model                  = public_model_id_,
            .stream                 = false,
            .output_tokens_explicit = true,
            .label                  = request_label(req),
            .client_request_id      = client_header_id(req, "x-request-id"),
            .session_id             = client_header_id(req, "x-session-id"),
            .proxy_id               = client_header_id(req, "x-infernix-proxy-id"),
        };
        try {
            generation                  = question_request(request, request.questions[q], decide_labels_, evidence, schedules[q]);
            generation.pending_deadline = pending;
            run.prepared.emplace(service_->prepare(
                generation, GenerationConsumerMode::Aggregate,
                infernix::GenerationObservationOptions{.phase_timings = true,
                                                       .first_token   = first_token_observer(),
                                                       .progress      = progress_observer(req_id)},
                disconnected));
            run.media = run.prepared->media;
            run.lifecycle = begin_request(make_request_log_context(
                req_id, "decide", generation, metadata, *run.prepared));
        } catch (const ApiException& exception) {
            run.prepared.reset(); // a throw after prepare (the log record's start): finish must not run it
            record_request_rejected(make_request_rejection_log_context(
                req_id, "decide", generation, metadata, exception.error()));
            run.error = exception.error();
        } catch (const std::exception& exception) {
            run.prepared.reset(); // as above: no lifecycle to report its outcome to
            ApiError error = internal_error(exception.what(), "internal_error");
            record_request_rejected(make_request_rejection_log_context(
                req_id, "decide", generation, metadata, error));
            run.error = std::move(error);
        }
    };
    const auto finish = [&](QuestionRun& run, const DecideQuestion& question,
                            const std::optional<DecideSchedule>& schedule) {
        if (!run.prepared) { return; }
        try {
            GenerationOutcome outcome = service_->run(*run.prepared, nullptr, disconnected);
            run.lifecycle->done(outcome);
            run.prompt_tokens   = outcome.prompt_tokens;
            // A readout's one staged token is never returned; a generated run is the answer.
            run.output_tokens   = schedule ? outcome.completion_tokens : 0;
            run.computed_tokens = outcome.computed_prefill_tokens;
            run.cached_tokens   = outcome.reused_prompt_tokens;
            if (outcome.finish_reason == infernix::FinishReason::Cancelled) {
                run.error = ApiError{.status  = 499,
                                     .type    = "cancelled",
                                     .message = "the decision was cancelled",
                                     .code    = "cancelled"};
            } else if (schedule) {
                if (outcome.constrained_draws.size() != outcome.generated_token_ids.size()) {
                    run.error =
                        internal_error("the engine returned an incomplete trace", "no_trace");
                } else {
                    run.answer = decide_generated_answer(question, *schedule,
                                                         outcome.constrained_draws, run.media);
                }
            } else if (!outcome.readout ||
                       outcome.readout->logprobs.size() != question.options.size()) {
                run.error = internal_error("the engine returned no readout", "no_readout");
            } else {
                run.answer = decide_answer(question, outcome.readout->logprobs);
            }
            // The generation completed, but its answer could not be read from it: the request's record says so
            // beside the completed generation, as a response that failed to render is recorded elsewhere.
            const bool typed_error = run.answer && run.answer->value("type", std::string()) == "error";
            if (run.error || typed_error) {
                const std::string message = run.error ? run.error->message : run.answer->value("message", std::string());
                if (outcome.finish_reason != infernix::FinishReason::Cancelled) {
                    run.lifecycle->response_failure(
                        make_internal_request_failure(RequestFailurePhase::ResponseRender, message));
                }
            }
        } catch (const ApiException& exception) {
            run.lifecycle->failure(make_generation_request_failure(exception.error()));
            run.error = exception.error();
        } catch (const std::exception& exception) {
            run.lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
            run.error = internal_error(exception.what(), "internal_error");
        }
        run.prepared.reset();
    };

    // Questions `begin` to `end - 1` are submitted together. This server held them back while earlier ones ran, not the Engine's queue
    // (RX-731): their pending window starts now, so waiting for a sibling's execution never spends it.
    const auto submit = [&](std::size_t begin, std::size_t end) {
        const auto pending = std::chrono::steady_clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
        for (std::size_t q = begin; q < end; ++q) { prepare(q, pending); }
    };

    // The first question runs alone so that its prompt state is cached before its siblings
    // submit: every later question over the same state then reuses the evidence prefix. The rest take the Engine's lanes, a waiting
    // question as soon as one is free: a generated answer can be many times longer than its siblings'.
    std::size_t lanes = std::max<std::size_t>(1, service_->engine_options().max_concurrency);
    prepare(0, deadline);
    finish(runs.front(), request.questions.front(), schedules.front());
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::size_t> submitted; // whose answers no thread awaits yet
    std::size_t running = 0;
    bool closed         = false;
    ScopedThreads waiting([&] {
        {
            const std::lock_guard lock(mutex);
            closed = true;
        }
        changed.notify_all();
    });
    if (lanes > 1 && runs.size() - 1 > lanes) {
        waiting.reserve(lanes);
        const auto answer = [&] {
            for (;;) {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return closed || !submitted.empty(); });
                if (submitted.empty()) { return; }
                const std::size_t q = submitted.front();
                submitted.pop_front();
                lock.unlock();
                finish(runs[q], request.questions[q], schedules[q]);
                lock.lock();
                --running;
                lock.unlock();
                changed.notify_all();
            }
        };
        while (waiting.size() < lanes && waiting.try_start(answer) == nullptr) {}
    }
    if (waiting.empty()) { // they all fit, they run one by one, or no thread could start
        for (std::size_t begin = 1; begin < runs.size() && !disconnected(); begin += lanes) {
            const std::size_t end = std::min(runs.size(), begin + lanes);
            submit(begin, end);
            for (std::size_t q = begin; q < end; ++q) { finish(runs[q], request.questions[q], schedules[q]); }
        }
    } else {
        lanes = waiting.size();
        for (std::size_t next = 1; next < runs.size();) {
            std::size_t free = 0;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return running < lanes; });
                // Questions read at one position end in the same prompt call, and the Engine computes what stands in its queue
                // together: the lanes of such a group are given out together again, not one by one as its answers come in.
                changed.wait_for(lock, std::chrono::milliseconds(2), [&] { return running == 0; });
                free = lanes - running;
            }
            if (disconnected()) { break; }
            const std::size_t end = std::min(runs.size(), next + free);
            submit(next, end);
            {
                const std::lock_guard lock(mutex);
                running += end - next;
                for (; next < end; ++next) { submitted.push_back(next); }
            }
            changed.notify_all();
        }
        waiting.join();
    }

    RequestJson answers         = RequestJson::object();
    std::uint64_t input_tokens  = 0;
    std::uint64_t output_tokens = 0;
    std::uint64_t computed      = 0;
    std::uint64_t cached        = 0;
    std::optional<ApiError> first_error;
    bool any_answer             = false;
    for (std::size_t q = 0; q < runs.size(); ++q) {
        QuestionRun& run      = runs[q];
        const std::string& id = request.questions[q].id;
        input_tokens += static_cast<std::uint64_t>(std::max(0, run.prompt_tokens));
        output_tokens += static_cast<std::uint64_t>(std::max(0, run.output_tokens));
        computed += run.computed_tokens;
        cached += run.cached_tokens;
        if (run.answer) {
            // A typed error answer (a run that did not validate) stays that question's answer, as before: only a
            // question that threw makes the request fail as a whole.
            any_answer = true;
            answers[id] = std::move(*run.answer);
        } else if (run.error) {
            answers[id] = error_answer(run.error->code.empty() ? run.error->type : run.error->code,
                                       run.error->message);
            if (!first_error) { first_error = *run.error; }
        } else {
            answers[id] = error_answer("cancelled", "the client disconnected first");
        }
    }
    if (!any_answer && first_error) {
        // Nothing was answered: the request failed as a whole, with the first question's cause.
        write_openai_error(res, *first_error);
        return;
    }
    RequestJson body;
    body["model"]                            = public_model_id_;
    body["answers"]                          = std::move(answers);
    body["usage"]["input_tokens"]            = input_tokens;
    body["usage"]["output_tokens"]           = output_tokens;
    body["usage"]["cached_input_tokens"]     = cached;
    body["usage"]["computed_prefill_tokens"] = computed;
    res.set_content(body.dump(-1, ' ', false, RequestJson::error_handler_t::replace),
                    "application/json");
}

} // namespace infernix::serve
