#include "real_family.h"
#include "models/qwen3_5/proposal_head.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "runtime/contract/execution.h"
#include "scope_exit.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kPromptTokens    = 192;
constexpr std::uint32_t kOutputTokens    = 256;
constexpr std::uint32_t kCapacity        = 512;
const infernix::GenerationObservationOptions kObservations{
    .phase_timings = true, .live_timings = true, .prompt_progress = true};

enum class CancelStage {
    None,
    Paused,
    Replay,
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Runs `body` (which must not throw) on a thread of its own and waits for it at most `limit`: a client that is never
// answered ends the process with a message instead of hanging the test.
template <class Body>
void run_bounded(std::chrono::seconds limit, const char* what, Body body) {
    auto done   = std::make_shared<std::promise<void>>();
    auto future = done->get_future();
    std::thread([done, body = std::move(body)]() mutable {
        body();
        done->set_value();
    }).detach();
    if (future.wait_for(limit) != std::future_status::ready) {
        std::cerr << "real Engine preemption test failed: " << what << " was not answered within " << limit.count()
                  << " s\n";
        std::cerr.flush();
        std::_Exit(1);
    }
}

std::string_view setting(const char* name, std::string_view fallback) {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

infernix::SpeculativeBackend backend(std::string_view name) {
    if (name == "none") { return infernix::SpeculativeBackend::None; }
    if (name == "mtp") { return infernix::SpeculativeBackend::Mtp; }
    if (name == "dflash") { return infernix::SpeculativeBackend::DFlash; }
    if (name == "dflash2") { return infernix::SpeculativeBackend::DFlash2; }
    throw std::invalid_argument("INFERNIX_TEST_BACKEND must be none, mtp, dflash or dflash2");
}

std::string grammar_prefix() {
    std::string prefix;
    for (char c = 'a'; c <= 'z'; ++c) prefix.append(17 + c - 'a', c);
    return prefix;
}

infernix::RequestOptions request(std::uint32_t outputs, bool prefix_cache = false) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    // The prompts share no block, so the cache serves only each request's own snapshots.
    options.execution.allow_prefix_reuse      = prefix_cache;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    if (setting("INFERNIX_TEST_CONSTRAINT", "none") != "none") {
        std::string source = "root ::= ";
        for (char c = 'a'; c <= 'z'; ++c) {
            source += "\"" + std::string(1, c) + "\"{" + std::to_string(17 + c - 'a') + "} ";
        }
        if (setting("INFERNIX_TEST_CONSTRAINT", "none") == "json_schema") {
            std::string pattern = "^";
            for (char c = 'a'; c <= 'z'; ++c)
                pattern += std::string(1, c) + "{" + std::to_string(17 + c - 'a') + "}";
            pattern += "z{65536}$";
            options.constraint = infernix::OutputConstraint::json_schema(
                nlohmann::json{{"type", "string"}, {"pattern", pattern}}.dump());
        } else {
            require(setting("INFERNIX_TEST_CONSTRAINT", "none") == "grammar",
                    "unknown test constraint");
            options.constraint = infernix::OutputConstraint::grammar(source + "\"z\"{65536}");
        }
        options.stop.include_model_defaults = true;
        options.output.raw                  = false;
    }
    return options;
}

infernix::EngineOptions engine_options(const std::filesystem::path& artifact,
                                     infernix::SpeculativeBackend selected,
                                     bool prefix_cache = false) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = kCapacity;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(kCapacity);
    options.prefill_chunk        = 128;
    options.max_concurrency      = 2;
    options.max_pending_requests = 2;
    // Pausing a request for KV pages is the preemption fast path; the exact route would hold each
    // request's whole extent instead, so the second would wait for the first to finish.
    options.fast_path_candidates = {infernix::FastPath::Preemption};
    options.speculative.backend  = selected;
    if (selected != infernix::SpeculativeBackend::None) {
        options.speculative.draft_tokens  = 3;
        options.speculative.proposal_head = infernix::test::available_proposal_head(artifact);
    }
    // History is deliberately disabled: the cases exercise only the requests' own recovery. With
    // the cache that recovery resumes from a snapshot of the request's own prompt: a 64-token
    // ladder taps the 192-token prompts at 128, the prefill chunk boundary, and the Host tier keeps
    // the paused lane's blocks while the other request evicts their Device copies.
    options.context_cache.enabled = prefix_cache;
    if (prefix_cache) {
        options.context_cache.host_capacity_bytes       = std::size_t{1} << 30U;
        options.context_cache.hybrid.tap_ladder_tokens  = 64;
        options.context_cache.hybrid.tap_min_gap_tokens = 64;
    }
    return options;
}

struct Timeline {
    void start(std::size_t row) {
        std::lock_guard lock(mutex);
        started[row] = ++ordinal;
    }

    void output(std::size_t row, bool terminal) {
        std::lock_guard lock(mutex);
        if (first_output[row] == 0) { first_output[row] = ++ordinal; }
        if (terminal && finished[row] == 0) { finished[row] = ++ordinal; }
    }

    void complete(std::size_t row) {
        std::lock_guard lock(mutex);
        if (finished[row] == 0) { finished[row] = ++ordinal; }
    }

    void validate() const {
        const auto first_finish = std::min(finished[0], finished[1]);
        require(first_finish != 0, "a streaming request never reached its terminal boundary");
        for (std::size_t row = 0; row < 2; ++row) {
            require(started[row] != 0 && first_output[row] > started[row] &&
                        first_output[row] < first_finish,
                    "fixture did not observe both starts and first outputs before a terminal");
        }
    }

    std::mutex mutex;
    std::uint64_t ordinal = 0;
    std::array<std::uint64_t, 2> started{};
    std::array<std::uint64_t, 2> first_output{};
    std::array<std::uint64_t, 2> finished{};
};

class ObservationSink final : public infernix::OutputSink {
public:
    ObservationSink(Timeline& timeline, std::size_t row, std::function<void()> on_start = {})
        : timeline_(timeline), row_(row), on_start_(std::move(on_start)) {}

    void start(infernix::GenerationStart start) override {
        require(++starts_ == 1, "resume published GenerationStart more than once");
        require(start.prompt.prompt_tokens == kPromptTokens && start.reused_prompt_tokens == 0,
                "initial admission reported an unexpected prompt or history hit");
        timeline_.start(row_);
        if (on_start_) { on_start_(); }
    }

    void progress(infernix::PromptProgress progress) override {
        require(starts_ == 1 && !timing_seen_ && progress.total_prompt_tokens == kPromptTokens &&
                    progress.reused_prompt_tokens == 0 &&
                    progress.processed_prompt_tokens >= processed_ &&
                    progress.processed_prompt_tokens <= kPromptTokens &&
                    progress.elapsed_ns >= progress_elapsed_ns_,
                "pause/replay repeated or regressed initial prompt progress");
        processed_           = progress.processed_prompt_tokens;
        progress_elapsed_ns_ = progress.elapsed_ns;
    }

    void timing(infernix::GenerationTimingObservation timing) override {
        require(starts_ == 1 && processed_ == kPromptTokens &&
                    timing.generated_tokens > last_timing_.generated_tokens &&
                    timing.generated_tokens <= kOutputTokens &&
                    (!timing_seen_ ||
                     (timing.prompt_elapsed_ns == last_timing_.prompt_elapsed_ns &&
                      timing.generation_elapsed_ns >= last_timing_.generation_elapsed_ns)),
                "pause/replay duplicated output accounting or reset request timing");
        timing_seen_ = true;
        last_timing_ = timing;
        timeline_.output(row_, timing.generated_tokens == kOutputTokens);
    }

    void tool_call(infernix::ToolCallDelta) override {}

    void publish(infernix::OutputDelta delta) override {
        require(timing_seen_, "output delta preceded its committed-token observation");
        (delta.channel == infernix::OutputChannel::Reasoning ? reasoning_ : content_) += delta.text;
    }

    [[nodiscard]] std::uint32_t committed_tokens() const noexcept {
        return last_timing_.generated_tokens;
    }

    void validate(const infernix::GenerationResult& result, infernix::SpeculativeBackend selected,
                  bool cancelled = false) const {
        require(starts_ == 1 && timing_seen_ && processed_ == kPromptTokens &&
                    last_timing_.generated_tokens == result.generated_token_ids.size(),
                "stream did not publish one complete request lifetime");
        require(result.prompt.prompt_tokens == kPromptTokens &&
                    (cancelled ? result.generated_token_ids.size() > 1 &&
                                     result.generated_token_ids.size() < kOutputTokens &&
                                     result.finish_reason == infernix::FinishReason::Cancelled
                               : result.generated_token_ids.size() == kOutputTokens &&
                                     result.finish_reason == infernix::FinishReason::OutputLimit),
                "resumed request did not honor its original output budget");
        // Compare only the two publication views of this request, never different math paths.
        if (setting("INFERNIX_TEST_CONSTRAINT", "none") != "none") {
            const auto expected =
                (setting("INFERNIX_TEST_CONSTRAINT", "none") == "json_schema" ? std::string("\"")
                                                                            : std::string{}) +
                grammar_prefix();
            require(!content_.empty() && reasoning_.empty() &&
                        (content_.size() <= expected.size()
                             ? expected.starts_with(content_)
                             : content_.starts_with(expected) &&
                                   content_.find_first_not_of('z', expected.size()) ==
                                       std::string::npos),
                    "recovery or cancellation changed the grammar position");
        }
        require(content_ == result.content && reasoning_ == result.reasoning,
                "stream and terminal response disagree after recovery");
        require(result.reused_prompt_tokens == 0 &&
                    result.prefix_reuse_path == infernix::PrefixReusePath::Root,
                "self recovery was incorrectly reported as an initial history hit");
        require(result.speculative.backend == selected &&
                    (selected == infernix::SpeculativeBackend::None ||
                     (result.speculative.enabled && result.speculative.draft_window == 3 &&
                      result.speculative.rounds + result.speculative.fallback_steps != 0)),
                "request did not execute the selected backend");
        require(
            result.timings.first_token_seconds > 0.0 && result.timings.prefill_seconds > 0.0 &&
                result.timings.decode_seconds > 0.0 && result.timings.prompt_wall_seconds > 0.0 &&
                result.timings.generation_wall_seconds > 0.0 &&
                result.engine_timing.prefill_units > 0 && result.engine_timing.decode_rounds > 0,
            "request lost accumulated prefill/decode timings or work when it stopped");
        require((!content_.empty() || !reasoning_.empty()) && result.first_output_timing,
                "nonempty streamed output has no first-output snapshot");
        const auto& first           = *result.first_output_timing;
        constexpr double epsilon    = 1.0e-9;
        const double engine_elapsed = result.timings.total_seconds - result.timings.prepare_seconds;
        const double partitioned = first.engine.queue_wait_seconds + first.initial_binding_seconds +
                                   static_cast<double>(first.scheduling.paused_ns) * 1.0e-9;
        require(first.elapsed_seconds > 0.0 && first.elapsed_seconds < engine_elapsed + epsilon &&
                    partitioned <= first.elapsed_seconds + epsilon,
                "first-output wall-time boundaries overlap or exceed the completed lifetime");
        require(first.computed_prefill_tokens <= result.computed_prefill_tokens &&
                    first.computed_prefill_tokens == kPromptTokens &&
                    first.prefill.gpu_seconds > 0.0,
                "first-output snapshot omitted completed initial prefill or GPU work");
        require(first.engine.decode_rounds < result.engine_timing.decode_rounds &&
                    first.engine.program_submit_exposed_seconds <=
                        result.engine_timing.program_submit_exposed_seconds + epsilon &&
                    first.engine.device_wait_exposed_seconds <=
                        result.engine_timing.device_wait_exposed_seconds + epsilon,
                "continued decoding rewrote the frozen first-output work counters");
        require(first.scheduling.preemptions == 0 && first.scheduling.replay_restores == 0 &&
                    first.scheduling.snapshot_restores == 0 &&
                    first.scheduling.replayed_tokens == 0,
                "post-output pressure recovery leaked into the first-output snapshot");
    }

private:
    Timeline& timeline_;
    std::size_t row_;
    std::function<void()> on_start_;
    unsigned starts_                   = 0;
    bool timing_seen_                  = false;
    std::uint32_t processed_           = 0;
    std::uint64_t progress_elapsed_ns_ = 0;
    infernix::GenerationTimingObservation last_timing_;
    std::string content_;
    std::string reasoning_;
};

void settled(const infernix::RuntimeStats& stats, bool prefix_cache = false) {
    require(stats.running_requests == 0 && stats.waiting_requests == 0 &&
                stats.paused_requests == 0 && stats.replaying_requests == 0 &&
                stats.prefilling_requests == 0 && stats.decode_ready_requests == 0 &&
                stats.materializing_requests == 0 && stats.terminal_pending_requests == 0,
            "completed recovery left live scheduling membership");
    // The prefix cache keeps finished contexts on the Device as cache.
    require(prefix_cache ||
                (stats.device_state_occupied_slots == 0 && stats.device_main_kv_occupied_pages == 0 &&
                 stats.device_backend_kv_occupied_pages == 0),
            "completed recovery retained physical resources with history disabled");
}

// An orderly stop while a request is paused (audit 2026-11-18 F-4): the Engine answers every client, the paused one
// included, before the Program's shutdown cleanup (an attached prefix cache file's save, seconds for a large Host
// tier). The cleanup hook waits up to 5 s for both clients' answers: a paused client answered only after the cleanup
// cannot have its answer while the hook holds the worker.
std::atomic<int> g_clients_answered{0};
std::atomic<int> g_answered_at_cleanup{-1};

void record_answered_at_cleanup() {
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (g_clients_answered.load() < 2 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    g_answered_at_cleanup.store(g_clients_answered.load());
}

// RX-135: a fresh request whose queue deadline passes after the worker's expiry sweep and before its binding fails with
// QueueTimeout rather than binding. The binding hook holds the worker past the deadline once; an in-time request then
// runs.
std::atomic<bool> g_hold_binding{false};

void hold_past_deadline() {
    if (g_hold_binding.exchange(false)) { std::this_thread::sleep_for(std::chrono::milliseconds(900)); }
}

void late_binding(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected) {
    auto options               = engine_options(artifact, selected);
    options.pending_timeout_ms = 500;
    infernix::Engine engine    = infernix::test::start_engine(options);
    infernix::runtime::testing::fresh_binding_hook().store(&hold_past_deadline);
    const infernix::test::ScopeExit clear([] { infernix::runtime::testing::fresh_binding_hook().store(nullptr); });
    const auto submit = [&] {
        std::vector<infernix::TokenId> tokens(kPromptTokens, 198);
        return engine.submit(engine.prepare_tokens(std::move(tokens)), request(4), infernix::OutputConsumerMode::Aggregate);
    };
    g_hold_binding = true;
    bool timed_out = false;
    try {
        (void)submit().wait();
    } catch (const infernix::RequestError& error) {
        timed_out = error.kind() == infernix::RequestErrorKind::QueueTimeout;
    }
    require(!g_hold_binding.load(), "the binding hook was not reached");
    require(timed_out, "a request whose queue deadline passed before its binding was bound");
    const auto result = submit().wait();
    require(!result.generated_token_ids.empty(), "an in-time request did not run after the timed-out one");
    std::cout << "late binding: timed out before its binding; the next request ran\n";
}

struct StartRecorder final : infernix::OutputSink {
    bool started = false;
    void start(infernix::GenerationStart) override { started = true; }
    void progress(infernix::PromptProgress) override {}
    void timing(infernix::GenerationTimingObservation) override {}
    void publish(infernix::OutputDelta) override {}
    void tool_call(infernix::ToolCallDelta) override {}
};

// RX-310: the late deadline branch answers its request with the prepared QueueTimeout error however its completion
// fails. The binding hook arms one failure of the completion that answers a request (EngineFaultSite::CompleteError)
// and holds the worker past the deadline: the client must still get one QueueTimeout answer, never a GenerationStart,
// within a bound, and the Engine must be released (nothing held) and serve the next request.
std::atomic<bool> g_hold_binding_faulted{false};

void hold_past_deadline_with_fault() {
    if (g_hold_binding_faulted.exchange(false)) {
        infernix::runtime::testing::request_engine_fault(infernix::runtime::testing::EngineFaultSite::CompleteError);
        std::this_thread::sleep_for(std::chrono::milliseconds(900));
    }
}

void late_binding_fault(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected) {
    auto options               = engine_options(artifact, selected);
    options.pending_timeout_ms = 500;
    infernix::Engine engine    = infernix::test::start_engine(options);
    infernix::runtime::testing::fresh_binding_hook().store(&hold_past_deadline_with_fault);
    const infernix::test::ScopeExit clear([] {
        infernix::runtime::testing::fresh_binding_hook().store(nullptr);
        infernix::runtime::testing::request_engine_fault(infernix::runtime::testing::EngineFaultSite::None);
    });
    const auto prompt = [&] {
        std::vector<infernix::TokenId> tokens(kPromptTokens, 198);
        return engine.prepare_tokens(std::move(tokens));
    };
    StartRecorder recorder;
    g_hold_binding_faulted = true;
    auto handle            = engine.submit(prompt(), request(4), infernix::OutputConsumerMode::Streaming);
    bool timed_out         = false;
    bool answered_other    = false;
    run_bounded(std::chrono::seconds(60), "the late-timeout request's waiter", [&] {
        try {
            (void)handle.wait(&recorder, infernix::CancellationView{});
            answered_other = true;
        } catch (const infernix::RequestError& error) {
            timed_out = error.kind() == infernix::RequestErrorKind::QueueTimeout;
        } catch (...) { answered_other = true; }
    });
    require(!g_hold_binding_faulted.load(), "the binding hook was not reached");
    require(infernix::runtime::testing::engine_fault_site().load() ==
                infernix::runtime::testing::EngineFaultSite::None,
            "the completion fault was not reached");
    require(timed_out && !answered_other, "a late timeout whose completion failed was not the QueueTimeout answer");
    require(!recorder.started, "a request that timed out before its binding published a GenerationStart");
    (void)engine.memory_summary();
    settled(engine.runtime_stats());
    const auto next = engine.submit(prompt(), request(4)).wait();
    require(!next.generated_token_ids.empty(), "no request ran after the late timeout whose completion failed");
    require(engine.is_available() && !engine.has_failed(), "a failed completion of a late timeout failed the Engine");
    std::cout << "late binding with a failing completion: one QueueTimeout answer; the next request ran\n";
}

// RX-293: a fresh request its client cancels after the worker's sweep and before its binding leaves the queue without
// binding: no reservation and no GenerationStart. The binding hook cancels it once (the client's cancellation view)
// and holds the worker until the client has marked it; an ordinary request then runs.
std::atomic<bool> g_cancel_at_binding{false};
std::atomic<bool> g_client_cancelled{false};

void cancel_at_binding() {
    if (g_cancel_at_binding.exchange(false)) {
        g_client_cancelled = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
}

void late_cancel(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected) {
    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, selected));
    infernix::runtime::testing::fresh_binding_hook().store(&cancel_at_binding);
    const infernix::test::ScopeExit clear([] { infernix::runtime::testing::fresh_binding_hook().store(nullptr); });
    const auto prompt = [&] {
        std::vector<infernix::TokenId> tokens(kPromptTokens, 198);
        return engine.prepare_tokens(std::move(tokens));
    };
    g_client_cancelled = false;
    g_cancel_at_binding = true;
    StartRecorder recorder;
    auto handle = engine.submit(prompt(), request(4), infernix::OutputConsumerMode::Streaming);
    const auto result =
        handle.wait(&recorder, infernix::CancellationView([] { return g_client_cancelled.load(); }));
    require(!g_cancel_at_binding.load(), "the binding hook was not reached");
    require(result.finish_reason == infernix::FinishReason::Cancelled, "a request cancelled before its binding did not end cancelled");
    require(!recorder.started, "a request cancelled before its binding was bound and published its GenerationStart");
    const auto next = engine.submit(prompt(), request(4)).wait();
    require(!next.generated_token_ids.empty(), "a request did not run after the cancelled one");
    std::cout << "late cancel: cancelled before its binding without a GenerationStart; the next request ran\n";
}

void shutdown_paused(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected) {
    std::cout << "shutdown with a paused request\n";
    auto engine = std::make_unique<infernix::Engine>(infernix::test::start_engine(engine_options(artifact, selected)));
    // As in exercise(): both prompts fit together, their growth does not, so one request is paused.
    std::vector<infernix::TokenId> first_prompt(kPromptTokens, 198), second_prompt(kPromptTokens, 198);
    first_prompt.front()  = 1000;
    second_prompt.front() = 1001;
    g_clients_answered.store(0);
    g_answered_at_cleanup.store(-1);
    std::vector<std::thread> clients;
    std::string outcomes[2];
    const auto started = std::chrono::steady_clock::now();
    const auto since   = [&] {
        return std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()) + " s";
    };
    for (std::size_t row = 0; row < 2; ++row) {
        auto* prompt = row == 0 ? &first_prompt : &second_prompt;
        auto handle  = std::make_shared<infernix::GenerationHandle>(
            engine->submit(engine->prepare_tokens(std::move(*prompt)), request(kOutputTokens)));
        clients.emplace_back([handle, row, &outcomes, &since] {
            try {
                const infernix::GenerationResult result = handle->wait();
                outcomes[row] = "completed " + std::to_string(result.generated_token_ids.size()) + " tokens, " +
                                std::to_string(result.scheduling.preemptions) + " pauses";
            } catch (const std::exception& error) { outcomes[row] = std::string("error: ") + error.what(); }
            outcomes[row] += " at " + since();
            ++g_clients_answered;
        });
    }
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (engine->runtime_stats().paused_requests == 0 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool paused = engine->runtime_stats().paused_requests != 0;
    std::cout << "stop at " << since() << " (paused requests published: " << paused << ")\n";
    // The handles keep the Engine alive (destroying it would wait for both requests to finish): stop() ends them
    // within one unit and runs the cleanup, whose hook returns once both clients have their answers (or after 5 s).
    infernix::runtime::testing::shutdown_cleanup_hook().store(&record_answered_at_cleanup);
    {
        const infernix::test::ScopeExit clear([] { infernix::runtime::testing::shutdown_cleanup_hook().store(nullptr); });
        engine->stop();
        for (std::thread& client : clients) { client.join(); }
        engine.reset();
    }
    std::cout << "client 0: " << outcomes[0] << "\nclient 1: " << outcomes[1] << '\n';
    require(paused, "no request was paused before the stop");
    const std::string answered = "an orderly stop answered " + std::to_string(g_answered_at_cleanup.load()) +
                                 " of 2 clients before its shutdown cleanup (-1: the cleanup never ran)";
    std::cout << answered << '\n';
    require(g_answered_at_cleanup.load() == 2, answered.c_str());
}

void exercise(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected,
              std::string_view backend_name, CancelStage cancel_stage = CancelStage::None,
              bool prefix_cache = false, std::uint32_t observation_faults = 0) {
    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, selected, prefix_cache));
    const infernix::test::ScopeExit disarm([] {
        infernix::runtime::testing::request_engine_fault(infernix::runtime::testing::EngineFaultSite::None);
    });
    const auto memory = engine.memory_summary();
    require(memory.max_context == kCapacity && memory.kv_capacity == kCapacity,
            "Engine changed the fixed pressure workload's context capacity");
    require(prefix_cache || engine.runtime_stats().hybrid_host_capacity_bytes == 0,
            "Engine reserved Host context memory without a prefix cache");
    const auto before = engine.runtime_stats();
    std::array<unsigned, 2> first_token_counts{};
    std::array<infernix::GenerationObservationOptions, 2> observations{kObservations, kObservations};
    for (std::size_t i = 0; i < observations.size(); ++i) {
        observations[i].first_token = [&, i](const infernix::GenerationFirstTokenObservation& first) {
            require(first.elapsed_since_submit_seconds > 0.0 && first.prepare_seconds >= 0.0,
                    "first-token observation has invalid time boundaries");
            ++first_token_counts[i];
        };
    }

    // Main KV pages hold 64 tokens. Both 192-token prompts fit together in six of eight pages;
    // both can begin decoding, but their continued growth cannot remain resident together.
    // Each 448-token complete request fits alone, including the K=3 speculative unit.
    std::vector<infernix::TokenId> first_prompt(kPromptTokens, 198);
    std::vector<infernix::TokenId> second_prompt(kPromptTokens, 198);
    first_prompt.front()  = 1000;
    second_prompt.front() = 1001;
    auto first_prepared   = engine.prepare_tokens(std::move(first_prompt));
    auto second_prepared  = engine.prepare_tokens(std::move(second_prompt));

    // The second request's own lifecycle from its scheduling observations (delivered on its consumer
    // thread, which also checks its cancellation): a service turn may pause either request.
    enum class Lifecycle { Running, Paused, Restored };
    std::atomic<Lifecycle> second_state{Lifecycle::Running};
    observations[1].scheduling = [&](const infernix::GenerationSchedulingObservation& event) {
        using infernix::GenerationSchedulingTransition;
        if (event.transition == GenerationSchedulingTransition::Paused) { second_state = Lifecycle::Paused; }
        if (event.transition == GenerationSchedulingTransition::Restored) { second_state = Lifecycle::Restored; }
        if (event.transition == GenerationSchedulingTransition::ReplayComplete ||
            event.transition == GenerationSchedulingTransition::RecoveryComplete) {
            second_state = Lifecycle::Running;
        }
    };

    Timeline timeline;
    std::mutex handoff_mutex;
    std::condition_variable handoff;
    std::optional<infernix::GenerationHandle> second_handle;
    bool first_finished = false;
    std::exception_ptr first_error;
    std::optional<infernix::GenerationResult> first_result;
    ObservationSink first_sink(timeline, 0, [&] {
        // OutputSink runs in wait()'s consumer thread. This gate submits already prepared input
        // at the observed first admission without holding up the Engine or a model callback.
        auto handle = engine.submit(std::move(second_prepared), request(kOutputTokens, prefix_cache),
                                    infernix::OutputConsumerMode::Streaming, observations[1]);
        {
            std::lock_guard lock(handoff_mutex);
            second_handle.emplace(std::move(handle));
        }
        handoff.notify_one();
    });
    ObservationSink second_sink(timeline, 1);
    auto first_handle = engine.submit(std::move(first_prepared), request(kOutputTokens, prefix_cache),
                                      infernix::OutputConsumerMode::Streaming, observations[0]);
    std::jthread first_consumer([&] {
        try {
            first_result = first_handle.wait(&first_sink);
            timeline.complete(0);
        } catch (...) { first_error = std::current_exception(); }
        {
            std::lock_guard lock(handoff_mutex);
            first_finished = true;
        }
        handoff.notify_one();
    });

    infernix::GenerationHandle second;
    {
        std::unique_lock lock(handoff_mutex);
        handoff.wait(lock, [&] { return second_handle.has_value() || first_finished; });
        if (second_handle) { second = std::move(*second_handle); }
    }
    if (!second) {
        first_consumer.join();
        if (first_error) { std::rethrow_exception(first_error); }
        throw std::runtime_error("first admission never submitted the second request");
    }
    bool cancellation_requested = false;
    infernix::RuntimeStats cancellation_observed;
    std::uint32_t committed_at_cancellation = 0;
    const infernix::CancellationView cancellation([&] {
        if (cancellation_requested) { return true; }
        if (cancel_stage == CancelStage::None) { return false; }
        const auto stats    = engine.runtime_stats();
        const bool observed = cancel_stage == CancelStage::Paused
                                  ? second_state == Lifecycle::Paused && stats.paused_requests == 1
                                  : second_state == Lifecycle::Restored && stats.replaying_requests != 0 &&
                                        stats.replayed_tokens != 0;
        if (!observed) { return false; }
        // Only the second request is observed (a turn can pause either; one restores at a time, so a
        // replaying request while the second is restored is the second). CancellationView is checked
        // by the consumer, including while its stream is idle; it observes actual Engine state
        // without delaying a model callback or guessing a sleep.
        cancellation_observed     = stats;
        committed_at_cancellation = second_sink.committed_tokens();
        cancellation_requested    = true;
        // The request's Terminal scheduling observation (it was preempted) fails this many times in a row: the
        // cancellation's completion and then its error fallback (RX-310, RX-317).
        if (observation_faults != 0) {
            infernix::runtime::testing::request_engine_fault(
                infernix::runtime::testing::EngineFaultSite::SchedulingObservation, observation_faults);
        }
        return true;
    });
    if (observation_faults != 0) {
        require(cancel_stage != CancelStage::None, "observation faults need a cancellation stage");
        std::exception_ptr second_error;
        std::optional<infernix::GenerationResult> answered;
        run_bounded(std::chrono::seconds(120), "the cancelled request's waiter", [&] {
            try {
                answered = second.wait(&second_sink, cancellation);
            } catch (...) { second_error = std::current_exception(); }
        });
        run_bounded(std::chrono::seconds(120), "the other request's waiter", [&] { first_consumer.join(); });
        require(cancellation_requested, "the cancellation fixture did not reach the requested state");
        require(infernix::runtime::testing::engine_fault_site().load() ==
                    infernix::runtime::testing::EngineFaultSite::None,
                "the observation faults were not all reached");
        // One answer: a result or an error, never both and never neither.
        require(answered.has_value() != (second_error != nullptr), "the cancelled client was not answered exactly once");
        const bool failed = engine.has_failed();
        if (answered) {
            require(answered->finish_reason == infernix::FinishReason::Cancelled, "the cancelled request ended otherwise");
        } else {
            try {
                std::rethrow_exception(second_error);
            } catch (const std::bad_alloc&) { // the terminal observation's own failure
            } catch (const infernix::RequestError& error) {
                require(failed && error.kind() == infernix::RequestErrorKind::Unavailable,
                        "the cancelled request failed with an unexpected request error");
            } catch (...) { throw std::runtime_error("the cancelled request failed with an unexpected exception"); }
        }
        if (first_error) {
            require(failed, "the other request failed although the Engine kept serving");
        } else {
            require(first_result.has_value(), "the other request returned no result");
        }
        if (cancel_stage == CancelStage::Paused) {
            // A paused request is answered by the detached completion whatever its observation does: the Engine serves on.
            require(!failed && engine.is_available(), "a failed terminal observation of a paused cancellation failed the Engine");
        }
        if (!failed) {
            (void)engine.memory_summary();
            settled(engine.runtime_stats(), prefix_cache);
            const auto probe = engine.generate(engine.prepare_tokens({198, 1002, 198}), request(4, prefix_cache));
            require(probe.generated_token_ids.size() == 4, "no request ran after the failed terminal observation");
            (void)engine.memory_summary();
            settled(engine.runtime_stats(), prefix_cache);
        } else {
            // Fatal cleanup answered every client; the Engine now refuses work.
            bool refused = false;
            try {
                (void)engine.submit(engine.prepare_tokens({198, 1002, 198}), request(4, prefix_cache));
            } catch (const infernix::RequestError& error) {
                refused = error.kind() == infernix::RequestErrorKind::Unavailable;
            }
            require(refused, "a failed Engine accepted a request");
        }
        std::cout << "observation faults=" << observation_faults << " stage="
                  << (cancel_stage == CancelStage::Paused ? "paused" : "replay") << " answered="
                  << (answered ? "result" : "error") << " engine_failed=" << failed << '\n';
        engine.stop();
        return;
    }
    const auto second_result = second.wait(&second_sink, cancellation);
    timeline.complete(1);
    first_consumer.join();
    if (first_error) { std::rethrow_exception(first_error); }
    require(first_result.has_value(), "first request did not return a result");
    timeline.validate();
    first_sink.validate(*first_result, selected);
    if (cancel_stage != CancelStage::None) {
        require(cancellation_requested,
                "cancellation fixture did not observe the requested paused/replaying state");
    }
    second_sink.validate(second_result, selected, cancel_stage != CancelStage::None);
    require(first_result->engine_request_id != second_result.engine_request_id,
            "concurrent requests lost their independent identity");

    // The memory summary waits for the completed worker boundary (it takes the execution lock), so
    // the counters published there are inspected; wait() may return as soon as the terminal
    // response is available, before the worker publishes them.
    (void)engine.memory_summary();
    const auto after            = engine.runtime_stats();
    settled(after, prefix_cache);
    require(first_token_counts[0] == 1 && first_token_counts[1] == 1,
            "recovery or cancellation duplicated/lost first-token observations");
    require(after.prompt_tokens - before.prompt_tokens == 2 * kPromptTokens &&
                after.generated_tokens - before.generated_tokens ==
                    first_result->generated_token_ids.size() +
                        second_result.generated_token_ids.size(),
            "metrics duplicated recovered inputs or omitted first generated tokens");
    require(after.speculative_rounds - before.speculative_rounds ==
                    first_result->speculative.rounds + second_result.speculative.rounds &&
                after.speculative_draft_tokens - before.speculative_draft_tokens ==
                    first_result->speculative.drafted_tokens +
                        second_result.speculative.drafted_tokens &&
                after.speculative_accepted_tokens - before.speculative_accepted_tokens ==
                    first_result->speculative.accepted_tokens +
                        second_result.speculative.accepted_tokens,
            "live speculative counters disagree with settled work across recovery");
    require(after.decode_row_rounds - before.decode_row_rounds >
                after.decode_rounds - before.decode_rounds,
            "fixture never executed a real two-request decode batch");
    require(after.computed_prefill_tokens - before.computed_prefill_tokens == 2 * kPromptTokens &&
                after.committed_decode_tokens - before.committed_decode_tokens ==
                    first_result->generated_token_ids.size() +
                        second_result.generated_token_ids.size() - 2,
            "replay was charged to initial prefill or delivered decode tokens");

    infernix::GenerationSchedulingStats totals;
    for (const auto* result :
         std::array<const infernix::GenerationResult*, 2>{&*first_result, &second_result}) {
        totals.preemptions += result->scheduling.preemptions;
        totals.replay_restores += result->scheduling.replay_restores;
        totals.snapshot_restores += result->scheduling.snapshot_restores;
        totals.replayed_tokens += result->scheduling.replayed_tokens;
        totals.paused_ns += result->scheduling.paused_ns;
    }
    const char* label = cancel_stage == CancelStage::Paused   ? "cancel-paused"
                        : cancel_stage == CancelStage::Replay ? "cancel-replay"
                        : prefix_cache                        ? "cache-replay"
                                                              : "replay";
    std::cout << label << " backend=" << backend_name << " preemptions=" << totals.preemptions
              << " snapshot_restores=" << totals.snapshot_restores
              << " replay_restores=" << totals.replay_restores
              << " replayed_tokens=" << totals.replayed_tokens << " paused_ns=" << totals.paused_ns
              << " first(preemptions=" << first_result->scheduling.preemptions
              << " replay_restores=" << first_result->scheduling.replay_restores
              << " replayed=" << first_result->scheduling.replayed_tokens << ")"
              << " second(preemptions=" << second_result.scheduling.preemptions
              << " replay_restores=" << second_result.scheduling.replay_restores
              << " replayed=" << second_result.scheduling.replayed_tokens << ")"
              << " cache_reused=" << after.hybrid_reused_tokens - before.hybrid_reused_tokens;
    if (cancel_stage != CancelStage::None) {
        std::cout << " observed_paused=" << cancellation_observed.paused_requests
                  << " observed_replaying=" << cancellation_observed.replaying_requests
                  << " observed_replayed_tokens=" << cancellation_observed.replayed_tokens
                  << " published_at_cancel=" << committed_at_cancellation
                  << " returned_tokens=" << second_result.generated_token_ids.size();
    }
    std::cout << '\n';
    require(totals.preemptions != 0, "growth pressure never preempted a request");
    require(after.preemptions - before.preemptions == totals.preemptions &&
                after.snapshot_restores - before.snapshot_restores == totals.snapshot_restores &&
                after.replay_restores - before.replay_restores == totals.replay_restores &&
                after.replayed_tokens - before.replayed_tokens == totals.replayed_tokens,
            "request and Engine scheduling counters disagree");
    if (cancel_stage != CancelStage::None) {
        require(second_result.scheduling.preemptions != 0 && second_result.scheduling.paused_ns != 0,
                "cancellation did not reach the requested pressure state");
        // The consumer may still have committed events queued when it observes paused state.
        // validate() checks the complete drained stream against the terminal result as well.
        require(second_result.generated_token_ids.size() >= committed_at_cancellation,
                "cancellation discarded tokens already committed to the stream");
        require(second_result.scheduling.snapshot_restores == 0,
                "cancellation unexpectedly used a physical snapshot");
        if (cancel_stage == CancelStage::Paused) {
            require(second_result.scheduling.replay_restores == 0 &&
                        second_result.scheduling.replayed_tokens == 0,
                    "paused cancellation unexpectedly resumed execution");
        } else {
            // The Engine's count at cancellation may include the first request's Replay (a turn can
            // pause it too).
            require(second_result.scheduling.replayed_tokens + first_result->scheduling.replayed_tokens >=
                            cancellation_observed.replayed_tokens &&
                        second_result.scheduling.replayed_tokens != 0,
                    "replay cancellation lost work performed before cancellation");
        }
    } else if (prefix_cache) {
        // Each pause published the lane's state at its frontier (a pause snapshot, past the prompt
        // while generating), and its resume bound from it over the ledger: nothing replayed. An MTP
        // lane bridges its drafter from the snapshot's continuation hidden.
        require(totals.snapshot_restores == totals.preemptions && totals.replay_restores == 0 &&
                    totals.replayed_tokens == 0,
                "a resume did not bind from its own pause snapshot");
        require(after.hybrid_reused_tokens - before.hybrid_reused_tokens >=
                    std::uint64_t{kPromptTokens + 1} * totals.preemptions,
                "a resume did not bind past its prompt");
    } else {
        require(totals.snapshot_restores == 0 && totals.replay_restores != 0 &&
                    totals.replayed_tokens > kPromptTokens,
                "replay did not rebuild prompt and already published output without a snapshot");
        require(totals.replay_restores == totals.preemptions,
                "growth pressure did not restore every affected request");
    }

    const auto probe = engine.generate(engine.prepare_tokens({198, 1002, 198}), request(4, prefix_cache));
    require(probe.generated_token_ids.size() == 4 &&
                probe.finish_reason == infernix::FinishReason::OutputLimit,
            "request after recovery could not reuse the released execution resources");
    (void)engine.memory_summary(); // the worker boundary, as above
    settled(engine.runtime_stats(), prefix_cache);
    require(engine.is_available(), "Engine became unavailable after recovery");
    // Recovered pressure is not an Engine failure (infernix-serve would exit with status 2), and
    // neither is an orderly stop.
    require(!engine.has_failed(), "recovered resource pressure was reported as an Engine failure");
    engine.stop();
    require(!engine.is_available() && !engine.has_failed(),
            "an orderly stop was reported as an Engine failure");
}

// NW-01, the shape of NInfer #434's fairness test (a754fcf3): two long generations that cannot stay
// resident together. Bounded service turns (resource-scheduling §5.2) must give both repeated
// service — at least two recoveries each, every one with new committed output — before either ends
// (with one-second turns set by the test seam: the product's 30-second turn, QN-01, lets a generation this
// short finish within its turn, by design);
// a short request submitted while one is paused keeps its queue deadline (fresh admission waits under
// pressure); the cancelled cohort settles with no membership or physical state left.
constexpr std::uint32_t kFairnessCapacity = 2048;

// The tokens a request gives after it was paused and replayed from its ledger: those of its run alone, or, where a prompt's
// kernels round differently from decode's, those its committed tokens give as a prompt (resource-scheduling-and-context-cache.md
// section 5.3). The prompts are text: a constant prompt's reply survives a wrong state.
void replay_tokens(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected) {
    infernix::EngineOptions options = engine_options(artifact, selected);
    options.fast_paths              = false; // with the preemption candidate of engine_options
    infernix::Engine engine         = infernix::test::start_engine(options);
    const auto prompt = [&](const char* theme) {
        std::string text = std::string("Write a careful essay about ") + theme + ". Notes:\n";
        for (int i = 1; i <= 12; ++i) {
            text += std::to_string(i) + ". Point " + std::to_string(i) + " about " + theme + " deserves its own paragraph, with an example.\n";
        }
        std::vector<infernix::TokenId> ids = engine.tokenize_text(text);
        require(ids.size() >= kPromptTokens, "the replayed prompts are too short");
        ids.resize(kPromptTokens);
        return ids;
    };
    const std::array<std::vector<infernix::TokenId>, 2> prompts{prompt("tidal power stations"), prompt("the history of glass")};
    std::array<std::vector<infernix::TokenId>, 2> alone;
    for (std::size_t i = 0; i < 2; ++i) {
        alone[i] = engine.generate(engine.prepare_tokens(prompts[i]), request(kOutputTokens)).generated_token_ids;
        require(alone[i].size() == kOutputTokens, "a request alone stopped early");
    }
    auto first  = engine.submit(engine.prepare_tokens(prompts[0]), request(kOutputTokens));
    auto second = engine.submit(engine.prepare_tokens(prompts[1]), request(kOutputTokens));
    const std::array<infernix::GenerationResult, 2> together{first.wait(), second.wait()};
    std::uint64_t replays = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& got = together[i].generated_token_ids;
        const auto at   = std::mismatch(got.begin(), got.end(), alone[i].begin(), alone[i].end()).first - got.begin();
        replays += together[i].scheduling.replay_restores;
        std::cout << "replay-tokens: request " << i << " paused " << together[i].scheduling.preemptions << " times, replayed "
                  << together[i].scheduling.replayed_tokens << " tokens, equals its run alone for " << at << " of " << alone[i].size() << '\n';
        if (got == alone[i]) { continue; }
        // On some artifacts the kernels of a prompt round differently from decode's (the 27B's official NVFP4 file), and a Replay
        // computes the reply's tokens as a prompt: the reason why the exact route leaves the preemption fast path out. The state is
        // then that of the same tokens given as a prompt, and with it every later token.
        const std::size_t kept = together[i].scheduling.replayed_tokens - kPromptTokens;
        require(together[i].scheduling.preemptions == 1 && kept < got.size() && static_cast<std::size_t>(at) >= kept,
                "a request replayed after its pause lost tokens it had committed");
        std::vector<infernix::TokenId> ids = prompts[i];
        ids.insert(ids.end(), got.begin(), got.begin() + static_cast<std::ptrdiff_t>(kept));
        const auto cold = engine.generate(engine.prepare_tokens(ids), request(static_cast<std::uint32_t>(got.size() - kept))).generated_token_ids;
        std::cout << "replay-tokens: request " << i << " goes on as its first " << ids.size() << " tokens do as a prompt: "
                  << (std::equal(cold.begin(), cold.end(), got.begin() + static_cast<std::ptrdiff_t>(kept), got.end()) ? "yes" : "no") << '\n';
        require(std::equal(cold.begin(), cold.end(), got.begin() + static_cast<std::ptrdiff_t>(kept), got.end()),
                "a request replayed after its pause differs from its run alone and from its tokens as a prompt");
    }
    require(replays > 0, "no request was paused and replayed: the case tests nothing");
}

void fairness(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected,
              std::string_view backend_name, bool prefix_cache) {
    using Clock  = std::chrono::steady_clock;
    // The turn mechanics within the test's time: one-second turns (runtime::testing::service_quantum_ns).
    infernix::runtime::testing::service_quantum_ns().store(1'000'000'000ULL);
    struct ResetTurn {
        ~ResetTurn() { infernix::runtime::testing::service_quantum_ns().store(0); }
    } reset_turn;
    auto options = engine_options(artifact, selected, prefix_cache);
    // One context of KV for two: each request fits alone, together they pass it at about half.
    options.max_context = kFairnessCapacity;
    options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(kFairnessCapacity);
    infernix::Engine engine = infernix::test::start_engine(options);
    const std::uint32_t outputs = kFairnessCapacity - kPromptTokens - 1;
    std::array<infernix::GenerationHandle, 2> handles;
    std::array<std::optional<infernix::GenerationResult>, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<unsigned, 2> recoveries{};
    std::array<std::uint64_t, 2> last_progress{};
    std::atomic<bool> stop{false};
    std::atomic<bool> ended_early{false};
    std::atomic<bool> stale_recovery{false};
    std::mutex mutex;
    // The deadline bounds a regression too: the behaviour under test is starvation.
    const auto deadline = Clock::now() + std::chrono::seconds(180);
    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<infernix::TokenId> tokens(kPromptTokens, 198);
        tokens.front() = static_cast<infernix::TokenId>(1000 + row);
        infernix::GenerationObservationOptions observation;
        observation.scheduling = [&, row](const infernix::GenerationSchedulingObservation& event) {
            if (event.transition != infernix::GenerationSchedulingTransition::RecoveryComplete) { return; }
            std::lock_guard lock(mutex);
            if (event.request_decode_tokens <= last_progress[row]) { stale_recovery = true; }
            last_progress[row] = event.request_decode_tokens;
            ++recoveries[row];
            if (recoveries[0] >= 2 && recoveries[1] >= 2) { stop = true; }
        };
        handles[row] = engine.submit(engine.prepare_tokens(std::move(tokens)), request(outputs, prefix_cache),
                                     infernix::OutputConsumerMode::Aggregate, observation);
    }
    std::array<std::jthread, 2> consumers;
    for (std::size_t row = 0; row < 2; ++row) {
        consumers[row] = std::jthread([&, row] {
            try {
                results[row] = handles[row].wait(
                    nullptr, infernix::CancellationView([&] { return stop.load() || Clock::now() >= deadline; }));
                if (!stop.load()) { ended_early = true; }
            } catch (...) { errors[row] = std::current_exception(); }
        });
    }
    bool saw_pause     = false;
    bool queue_timeout = false;
    while (Clock::now() < deadline && !stop.load()) {
        if (engine.runtime_stats().paused_requests != 0) {
            saw_pause  = true;
            auto probe = engine.submit(engine.prepare_tokens({198, 1002, 198}), request(1, prefix_cache),
                                       infernix::OutputConsumerMode::Aggregate, {},
                                       Clock::now() + std::chrono::milliseconds(100));
            try {
                (void)probe.wait();
            } catch (const infernix::RequestError& error) {
                queue_timeout = error.kind() == infernix::RequestErrorKind::QueueTimeout;
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    for (auto& consumer : consumers) { consumer.join(); }
    for (const auto& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
    std::cout << (prefix_cache ? "cache-fairness" : "fairness") << " backend=" << backend_name
              << " recoveries=" << recoveries[0] << ',' << recoveries[1];
    (void)engine.memory_summary(); // the completed worker boundary (it takes the execution lock)
    const auto after = engine.runtime_stats();
    std::cout << " preemptions=" << after.preemptions << " replayed_tokens=" << after.replayed_tokens
              << " generated=" << (results[0] ? results[0]->generated_token_ids.size() : 0) << ','
              << (results[1] ? results[1]->generated_token_ids.size() : 0) << '\n';
    require(saw_pause && queue_timeout, "a fresh request bypassed paused work or lost its queue deadline");
    require(!stale_recovery, "a recovery completed without new committed output");
    require(!ended_early.load() && recoveries[0] >= 2 && recoveries[1] >= 2,
            "an admitted request waited for its peer to finish instead of receiving service");
    for (const auto& result : results) {
        require(result && result->finish_reason == infernix::FinishReason::Cancelled &&
                    !result->generated_token_ids.empty() && result->generated_token_ids.size() < outputs,
                "fair service did not preserve cancellation and the output budget");
    }
    settled(after, prefix_cache);
    const auto probe = engine.generate(engine.prepare_tokens({198, 1003, 198}), request(2, prefix_cache));
    require(probe.generated_token_ids.size() == 2 && engine.is_available() && !engine.has_failed(),
            "pressure recovery did not reopen admission");
}

// Two greedy conversations whose contexts do not fit the KV pool together (each fits alone), run turn
// by turn side by side with the prefix cache on (2026-11-14: two agent conversations on the 27B paused
// each other every service turn and replayed 12.8M tokens). Each turn sends back the previous prompt
// and its output with a short new message. Criteria, fixed before measuring:
// - pressure engaged: the turns paused each other at least once;
// - every later turn resumes from at least its previous turn's whole context (prompt and output) less
//   one block: neither the pauses nor the other conversation cost it its cached history;
// - Replay recomputes no more than one prefill chunk per pause on a backend whose pause publishes the
//   lane's state at its frontier (none, MTP); a DFlash2 prefill pause whose ring YE-01 left incomplete
//   replays from its deepest snapshot, so it is reported, not bounded.
void conversations(const std::filesystem::path& artifact, infernix::SpeculativeBackend selected,
                   std::string_view backend_name) {
    constexpr std::uint32_t kPool      = 4096;
    constexpr std::uint32_t kSystem    = 1024;
    constexpr std::uint32_t kFirstUser = 256;
    constexpr std::uint32_t kNextUser  = 64;
    constexpr std::uint32_t kReply     = 384;
    constexpr std::uint32_t kTurns     = 3;
    auto options        = engine_options(artifact, selected, true);
    options.max_context = kPool;
    options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(kPool);
    // The service turns' own pacing; the 64-token ladder of engine_options would tap every block.
    options.context_cache.hybrid.tap_ladder_tokens  = {};
    options.context_cache.hybrid.tap_min_gap_tokens = {};
    infernix::Engine engine = infernix::test::start_engine(options);
    const auto before = engine.runtime_stats();

    std::array<std::vector<infernix::TokenId>, 2> history;
    for (std::size_t row = 0; row < 2; ++row) {
        history[row].resize(kSystem + kFirstUser);
        for (std::size_t at = 0; at < history[row].size(); ++at) {
            history[row][at] = static_cast<infernix::TokenId>(1000 + 50 * row + (at * 7919U) % 40000U);
        }
    }
    std::array<std::uint32_t, 2> previous_context{};
    std::uint64_t worst_shortfall = 0;
    for (std::uint32_t turn = 0; turn < kTurns; ++turn) {
        std::array<infernix::GenerationHandle, 2> handles;
        for (std::size_t row = 0; row < 2; ++row) {
            if (turn != 0) {
                for (std::uint32_t at = 0; at < kNextUser; ++at) {
                    history[row].push_back(static_cast<infernix::TokenId>(2000 + 97 * turn + 13 * row + at));
                }
            }
            handles[row] = engine.submit(engine.prepare_tokens(history[row]), request(kReply, true),
                                         infernix::OutputConsumerMode::Aggregate);
        }
        for (std::size_t row = 0; row < 2; ++row) {
            const infernix::GenerationResult result = handles[row].wait();
            require(result.generated_token_ids.size() == kReply, "a conversation turn ended early");
            std::cout << "conversations backend=" << backend_name << " turn=" << turn << " row=" << row
                      << " prompt=" << history[row].size() << " reused=" << result.reused_prompt_tokens
                      << " computed=" << result.computed_prefill_tokens
                      << " preemptions=" << result.scheduling.preemptions
                      << " snapshot_restores=" << result.scheduling.snapshot_restores
                      << " replay_restores=" << result.scheduling.replay_restores
                      << " replayed=" << result.scheduling.replayed_tokens << '\n';
            if (turn != 0) {
                const std::uint32_t floor = previous_context[row] - 63U;
                if (result.reused_prompt_tokens < floor) {
                    worst_shortfall = std::max<std::uint64_t>(worst_shortfall, floor - result.reused_prompt_tokens);
                }
            }
            history[row].insert(history[row].end(), result.generated_token_ids.begin(),
                                result.generated_token_ids.end());
            previous_context[row] = static_cast<std::uint32_t>(history[row].size());
        }
    }
    (void)engine.memory_summary(); // the completed worker boundary
    const auto after                 = engine.runtime_stats();
    const std::uint64_t preemptions  = after.preemptions - before.preemptions;
    const std::uint64_t replayed     = after.replayed_tokens - before.replayed_tokens;
    const std::uint64_t direct       = after.snapshot_restores - before.snapshot_restores;
    const std::uint64_t replay_count = after.replay_restores - before.replay_restores;
    std::cout << "conversations backend=" << backend_name << " preemptions=" << preemptions
              << " snapshot_restores=" << direct << " replay_restores=" << replay_count
              << " replayed_tokens=" << replayed << " worst_reuse_shortfall=" << worst_shortfall << '\n';
    require(preemptions != 0, "the two conversations never paused each other: the pool did not press");
    require(worst_shortfall == 0, "a later turn lost its previous turn's cached context");
    if (selected != infernix::SpeculativeBackend::DFlash2) {
        require(replayed <= preemptions * options.prefill_chunk, "Replay recomputed more than a chunk per pause");
    }
    settled(after, true);
}

} // namespace

INFERNIX_REAL_TEST(preemption) {
    const auto configured_artifact = setting("INFERNIX_TEST_ARTIFACT", "");
    if (configured_artifact.empty()) {
        std::cout << "skip: INFERNIX_TEST_ARTIFACT is not set\n";
        return 77;
    }
    const std::filesystem::path artifact(configured_artifact);
    try {
        require(std::filesystem::is_regular_file(artifact),
                "INFERNIX_TEST_ARTIFACT is not a regular file");
        const auto backend_name = setting("INFERNIX_TEST_BACKEND", "none");
        const auto selected     = backend(backend_name);
        const auto scenario     = setting("INFERNIX_PREEMPTION_REAL_SCENARIO", "all");
        require(scenario == "all" || scenario == "replay" || scenario == "cancel-paused" ||
                    scenario == "cancel-replay" || scenario == "cache-replay" || scenario == "fairness" ||
                    scenario == "cache-fairness" || scenario == "conversations" || scenario == "shutdown-paused" ||
                    scenario == "late-binding" || scenario == "late-cancel" || scenario == "cancel-paused-faults" ||
                    scenario == "cancel-replay-faults" || scenario == "late-binding-fault" || scenario == "replay-tokens",
                "INFERNIX_PREEMPTION_REAL_SCENARIO must be all, replay, cancel-paused, "
                "cancel-replay, cache-replay, fairness, cache-fairness, conversations, shutdown-paused, late-binding or replay-tokens");
        if ((scenario == "all" && setting("INFERNIX_TEST_CONSTRAINT", "none") == "none") || scenario == "replay-tokens") {
            replay_tokens(artifact, selected);
        }
        if (scenario == "all" || scenario == "shutdown-paused") { shutdown_paused(artifact, selected); }
        if (scenario == "all" || scenario == "late-binding") { late_binding(artifact, selected); }
        if (scenario == "all" || scenario == "late-cancel") { late_cancel(artifact, selected); }
        if (scenario == "all" || scenario == "late-binding-fault") { late_binding_fault(artifact, selected); }
        // RX-310 / RX-317: the Terminal scheduling observation of a cancelled, preempted request fails once and twice
        // in a row (the second failure meets the error fallback).
        for (const std::uint32_t faults : {1U, 2U}) {
            if (scenario == "all" || scenario == "cancel-paused-faults") {
                exercise(artifact, selected, backend_name, CancelStage::Paused, false, faults);
            }
            if (scenario == "all" || scenario == "cancel-replay-faults") {
                exercise(artifact, selected, backend_name, CancelStage::Replay, false, faults);
            }
        }
        if (scenario == "all" || scenario == "replay") { exercise(artifact, selected, backend_name); }
        if (scenario == "all" || scenario == "cancel-paused") {
            exercise(artifact, selected, backend_name, CancelStage::Paused);
        }
        if (scenario == "all" || scenario == "cancel-replay") {
            exercise(artifact, selected, backend_name, CancelStage::Replay);
        }
        // Constrained requests pause like any other; the cache case runs without a constraint.
        if ((scenario == "all" && setting("INFERNIX_TEST_CONSTRAINT", "none") == "none") ||
            scenario == "cache-replay") {
            exercise(artifact, selected, backend_name, CancelStage::None, true);
        }
        if (scenario == "all" || scenario == "fairness") { fairness(artifact, selected, backend_name, false); }
        if ((scenario == "all" && setting("INFERNIX_TEST_CONSTRAINT", "none") == "none") ||
            scenario == "cache-fairness") {
            fairness(artifact, selected, backend_name, true);
        }
        if ((scenario == "all" && setting("INFERNIX_TEST_CONSTRAINT", "none") == "none") ||
            scenario == "conversations") {
            conversations(artifact, selected, backend_name);
        }
    } catch (const std::exception& error) {
        std::cerr << "real Engine preemption test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
