#pragma once

#include "core/nvtx.h"
#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "runtime/contract/execution.h"
#include "runtime/engine/generation_budget.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::runtime {

enum class RequestEngineHostPhase : std::uint8_t {
    Boundary,
    CommitOutput,
    Maintenance,
};

struct RequestHostTiming {
    std::uint64_t queue_wait_ns                   = 0;
    std::uint64_t engine_boundary_exposed_ns      = 0;
    std::uint64_t program_submit_exposed_ns       = 0;
    std::uint64_t program_post_exposed_ns         = 0;
    std::uint64_t engine_commit_output_exposed_ns = 0;
    std::uint64_t engine_maintenance_exposed_ns   = 0;
    std::uint64_t device_wait_exposed_ns          = 0;
    std::uint64_t constraint_draft_wait_exposed_ns = 0;
    std::uint64_t decode_host_exposed_ns          = 0;
    std::uint64_t decode_device_wait_exposed_ns   = 0;
    std::uint64_t prefill_units                   = 0;
    std::uint64_t decode_rounds                   = 0;
    std::uint64_t control_units                   = 0;

    void expose_engine(RequestEngineHostPhase phase, std::uint64_t elapsed_ns,
                       bool decode_member) noexcept {
        switch (phase) {
        case RequestEngineHostPhase::Boundary:
            engine_boundary_exposed_ns += elapsed_ns;
            break;
        case RequestEngineHostPhase::CommitOutput:
            engine_commit_output_exposed_ns += elapsed_ns;
            break;
        case RequestEngineHostPhase::Maintenance:
            engine_maintenance_exposed_ns += elapsed_ns;
            break;
        }
        if (decode_member) { decode_host_exposed_ns += elapsed_ns; }
    }

    void expose_program(ExecutionTiming timing, bool decode_member) noexcept {
        program_submit_exposed_ns += timing.submit_host_ns;
        program_post_exposed_ns += timing.post_host_ns;
        device_wait_exposed_ns += timing.device_wait_ns;
        constraint_draft_wait_exposed_ns += timing.constraint_draft_wait_ns;
        if (decode_member) {
            decode_host_exposed_ns += timing.host_ns();
            decode_device_wait_exposed_ns += timing.device_wait_ns;
        }
    }

    [[nodiscard]] GenerationEngineTiming public_snapshot() const noexcept {
        constexpr double kNanosecondsToSeconds = 1.0e-9;
        return GenerationEngineTiming{
            .queue_wait_seconds = static_cast<double>(queue_wait_ns) * kNanosecondsToSeconds,
            .engine_boundary_exposed_seconds =
                static_cast<double>(engine_boundary_exposed_ns) * kNanosecondsToSeconds,
            .program_submit_exposed_seconds =
                static_cast<double>(program_submit_exposed_ns) * kNanosecondsToSeconds,
            .program_post_exposed_seconds =
                static_cast<double>(program_post_exposed_ns) * kNanosecondsToSeconds,
            .engine_commit_output_exposed_seconds =
                static_cast<double>(engine_commit_output_exposed_ns) * kNanosecondsToSeconds,
            .engine_maintenance_exposed_seconds =
                static_cast<double>(engine_maintenance_exposed_ns) * kNanosecondsToSeconds,
            .device_wait_exposed_seconds =
                static_cast<double>(device_wait_exposed_ns) * kNanosecondsToSeconds,
            .constraint_draft_wait_exposed_seconds =
                static_cast<double>(constraint_draft_wait_exposed_ns) * kNanosecondsToSeconds,
            .decode_host_exposed_seconds =
                static_cast<double>(decode_host_exposed_ns) * kNanosecondsToSeconds,
            .decode_device_wait_exposed_seconds =
                static_cast<double>(decode_device_wait_exposed_ns) * kNanosecondsToSeconds,
            .prefill_units = prefill_units,
            .decode_rounds = decode_rounds,
            .control_units = control_units,
        };
    }
};

enum class EngineRequestState : std::uint8_t {
    Waiting,
    Materializing,
    Prefill,
    Replay,
    Pausing,
    Paused,
    DecodeReady,
    ControlReady,
    ModelFinished,
};

template <class ModelContract>
struct RequestRecord {
    using Clock          = std::chrono::steady_clock;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;
    using OutputSession  = typename ModelContract::OutputSession;
    using BasePlan       = typename ModelContract::RequestBasePlan;
    using SequenceHandle = typename ModelContract::SequenceHandle;
    using ResumeState    = typename ModelContract::ResumeState;
    using StreamEvent = std::variant<GenerationTimingObservation, GenerationFirstTokenObservation,
                                     OutputDelta, ToolCallDelta,
                                     std::unique_ptr<GenerationSchedulingObservation>>;

    RequestRecord(std::uint64_t request_identity, std::uint64_t publication_sequence,
                  PreparedPrompt input, OutputSession output_session, PromptSummary summary,
                  double frontend_seconds, ResolvedRequestOptions request_options,
                  OutputConsumerMode output_consumer, GenerationObservationOptions observation,
                  Clock::time_point limit, Clock::time_point submit_time)
        : generation_range(nvtx::Name::Generate, nvtx::Category::Runtime, request_identity),
          id(request_identity), publication_order(publication_sequence), prompt(std::move(input)),
          output(std::move(output_session)), prompt_summary(std::move(summary)),
          prepare_seconds(frontend_seconds), options(std::move(request_options)),
          consumer_mode(output_consumer), observation(std::move(observation)), deadline(limit),
          submitted(submit_time) {}

    RequestRecord(const RequestRecord&)            = delete;
    RequestRecord& operator=(const RequestRecord&) = delete;

    [[nodiscard]] bool is_prefilling() const noexcept {
        return model_state == EngineRequestState::Prefill;
    }

    [[nodiscard]] bool is_replaying() const noexcept {
        return model_state == EngineRequestState::Replay;
    }

    // The prompt tokens this request still prefills (Scheduler::next_prefill orders by it).
    [[nodiscard]] std::uint32_t prefill_remaining_tokens() const noexcept {
        if (!admitted_begin) { return 0; }
        const std::uint32_t suffix =
            admitted_begin->prompt_tokens - std::min(admitted_begin->prompt_tokens, admitted_begin->reused_prompt_tokens);
        return suffix > computed_prompt_tokens ? suffix - computed_prompt_tokens : 0;
    }

    [[nodiscard]] bool is_materializing() const noexcept {
        return model_state == EngineRequestState::Materializing;
    }

    [[nodiscard]] bool is_decode_ready() const noexcept {
        return model_state == EngineRequestState::DecodeReady;
    }

    [[nodiscard]] bool is_control_ready() const noexcept {
        return model_state == EngineRequestState::ControlReady;
    }

    [[nodiscard]] bool is_model_finished() const noexcept {
        return model_state == EngineRequestState::ModelFinished;
    }

    // A decision request (ExecutionOptions::decision): queued first, may take a decision lane,
    // prefills first and is the last preemption victim (resource-scheduling §5.4).
    [[nodiscard]] bool is_decision() const noexcept { return options.decision; }

    // The process range follows Request ownership across submit, worker, and consumer threads.
    nvtx::ScopedAsyncRange generation_range;
    const std::uint64_t id;
    const std::uint64_t publication_order;
    PreparedPrompt prompt;
    std::unique_ptr<typename ModelContract::NgramArchive::Request> ngram_archive;
    OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    ResolvedRequestOptions options;
    const OutputConsumerMode consumer_mode;
    const GenerationObservationOptions observation;
    Clock::time_point deadline;
    Clock::time_point submitted;
    std::optional<Clock::time_point> admitted_at;
    std::optional<Clock::time_point> first_token;
    std::optional<Clock::time_point> last_token;
    // The longest wall time between two successive output commits after the first (observed wall timings only);
    // unset until a second commit.
    std::optional<Clock::duration> max_output_gap;
    // The last committed unit that advanced the request: prompt tokens prefilled, history replayed,
    // or output or forced control tokens committed (the monitor's last progress).
    std::optional<Clock::time_point> last_progress;
    bool queue_wait_recorded = false;
    std::optional<GenerationBudget> budget;
    std::optional<BeginSummary> admitted_begin;
    std::optional<BeginSummary> begin;
    // The prompt prefix the prefix cache held as full blocks at the first admission (diagnostics:
    // GenerationResult::cached_block_tokens).
    std::uint32_t cached_block_tokens = 0;
    std::vector<TokenId> generated;
    std::string content;
    std::string reasoning;
    std::optional<LaneId> lane;
    std::optional<SequenceHandle> sequence;
    std::atomic<bool> cancelled{false};
    // The Engine's own idle-time prefill of a finished turn (hybrid-prefix-cache-spec §7.9): no
    // consumer, no outstanding capacity, and cancelled as soon as a real request needs the Engine.
    bool background = false;
    bool after_tool_call = false; // such a pass over a turn that ended in a tool call: what it leaves is held (§9.7)
    EngineRequestState model_state = EngineRequestState::Waiting;
    std::optional<FinishReason> terminal_reason;
    // Completed (its final event sent) beside an open context transaction while the Program still holds its
    // lane: that sequence, which completion no longer names in `sequence`. The Engine releases it and the slot
    // once the transaction ends (settle_terminal_requests).
    std::optional<SequenceHandle> held_sequence;

    std::optional<BasePlan> base_plan;
    std::optional<ResumeState> suspended;
    EngineRequestState resume_phase    = EngineRequestState::Prefill;
    std::uint32_t admission_bypasses   = 0;
    std::uint64_t admission_generation = 0;
    bool admission_observed            = false;
    GenerationAdmissionStats admission;
    std::optional<Clock::time_point> source_wait_started;
    // The last admission trace line logged for it (EngineCore::trace_admission).
    std::string admission_trace;
    bool recovery_pending                  = false;
    // --dynamic-ablation on Qwen3.8-27B (PrefillProgress::ablation_restart): the gate cut its prompt; the Engine pauses
    // its lane (no preemption) once no context transaction is open, and its resume restarts the prompt with the cut. A test
    // pauses a prompt the same way (testing::prompt_pause_tokens); its resume goes on with it.
    bool ablation_pause_due                = false;
    std::uint64_t committed_decode_tokens  = 0;
    GenerationRecoveryRoute recovery_route = GenerationRecoveryRoute::None;
    std::uint64_t preemption_count         = 0;
    std::uint64_t replay_restores          = 0;
    std::uint64_t snapshot_restores        = 0;
    std::uint64_t replayed_tokens          = 0;
    // When a resume's replay began: replayed_tokens then, and the prefix its binding reused. A replay that
    // recomputes nothing resumed from a snapshot at the paused frontier (a snapshot restore), or, with nothing
    // reused, from a request paused before its first prefill chunk (no restore at all).
    std::uint64_t replayed_tokens_at_restore = 0;
    std::uint32_t restore_reused_tokens      = 0;
    std::uint64_t paused_ns                = 0;
    std::optional<Clock::time_point> paused_at;
    std::uint32_t computed_prompt_tokens = 0;
    // The prompt positions its prefill units have computed, never decreasing: a rewound or cut pass's positions
    // count where computed_prompt_tokens takes them back. Other lanes' prefill ageing is charged from it
    // (candidates EA-07).
    std::uint64_t prefill_work_tokens = 0;
    // The generated count once its result took `generated` (complete_success): what the request monitor shows for
    // a finishing request until its lane leaves the monitor (candidates EA-13).
    std::optional<std::size_t> final_output_tokens;
    // The prompt frontier the stream's PromptProgress last carried (Engine thread). Cumulative: a rewound prompt
    // (--dynamic-ablation's cut pass) holds it until the new pass passes it.
    std::uint32_t published_prompt_frontier = 0;
    GenerationTimings generation_timings;
    RequestHostTiming host_timing;
    std::uint64_t initial_binding_ns = 0;
    GenerationWorkTiming prefill_work;
    GenerationWorkTiming replay_work;
    std::optional<GenerationFirstOutputTiming> first_output_timing;
    SpeculativeStats speculative_stats;
    std::optional<ExpertCacheStats> expert_cache;
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    std::optional<PromptReadout> readout;
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<AblationGateDecision> ablation_gate; // --dynamic-ablation (the Program's finish or abort)

    std::mutex mutex;
    std::condition_variable cv;
    std::optional<GenerationStart> stream_start;
    Clock::time_point stream_start_at{}; // when stream_start was published (EngineCore::await_request_admission)
    std::optional<PromptProgress> stream_progress;
    // GenerationObservationOptions::progress: the newest position not yet delivered (coalesced).
    std::optional<GenerationProgressObservation> live_progress;
    std::vector<StreamEvent> events;
    GenerationResult result;
    std::exception_ptr error;
    bool response_done     = false;
    bool consumer_released = false;
    bool capacity_released = false;
};

} // namespace infernix::runtime
