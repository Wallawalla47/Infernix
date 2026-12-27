#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/plan_exceeded.h"
#include "runtime/contract/request.h"
#include "runtime/contract/timing.h"
#include <atomic>
#include <compare>
#include <cstdint>
#include <new>
#include <span>
#include <stdexcept>
#include <string>

namespace infernix::runtime {

// A unit of execution failed in a way that leaves the engine usable (an expert record that could
// not be read, a host service that stopped answering): the engine fails the requests the unit
// served, as for a recoverable logic error, and keeps serving.
class RecoverableExecutionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Why a Program recovers (Program::recover_after_failure).
enum class RecoveryCause : std::uint8_t {
    // A unit failed for a reason of its own (an unreadable expert record, a workspace too small, no progress): what earlier
    // units did stands.
    Unit,
    // The GPU ran out of memory (DeviceMemoryExhausted). Work enqueued before it may never have run, which only a wait can
    // report, and an operation may have stopped half way. So nothing a Program holds beside its weights is trusted: the
    // prefix cache is emptied, and the expert cache and the drafter's pool are filled again.
    MemoryShortage,
};

// One request's own output cannot continue (its grammar refused a committed token). A commit
// releases that row like a cancellation and fails only its request; anywhere else it is handled as
// a RecoverableExecutionError.
class RequestOutputError : public RecoverableExecutionError {
public:
    using RecoverableExecutionError::RecoverableExecutionError;
};

// Inside a catch: rethrows the exception in flight with `context` before its message. The kinds the Engine
// recovers from (DeviceMemoryExhausted, ArenaExhausted, PlanExceeded, RecoverableExecutionError) keep their kind, so a layer's
// context never turns a recoverable failure into a fatal one; any other std::exception becomes a std::runtime_error.
[[noreturn]] inline void rethrow_with_context(const std::string& context) {
    try {
        throw;
    } catch (const DeviceMemoryExhausted& error) {
        throw DeviceMemoryExhausted(context + error.what());
    } catch (const ArenaExhausted& error) {
        throw ArenaExhausted(error, context.c_str());
    } catch (const PlanExceeded& error) {
        throw PlanExceeded(context + error.what());
    } catch (const RecoverableExecutionError& error) {
        throw RecoverableExecutionError(context + error.what());
    } catch (const std::exception& error) {
        throw std::runtime_error(context + error.what());
    }
}

// Why one row of a pending batch cannot commit: the Engine fails that row's request alone (the
// commit releases it as CommitDisposition::FailedReleased) and commits the other rows.
enum class PendingRowFailure : std::uint8_t {
    None,
    // The row's emitted tokens reach a position where its grammar admits no token.
    ConstraintDeadEnd,
    // The round's sampler found no finite logit to select from (ops::SamplingConfig::nonfinite):
    // the row's tokens are placeholders. The Program withdraws the prefix-cache entries the
    // request published (hybrid-prefix-cache-spec §7.8): its state may be non-finite too.
    NonFiniteLogits,
    // The packed BF16 KV storage (--kv-dtype bf16p) met a K or V row of the request with no
    // packed form (more values outside its exponent window than the row's record holds): its KV
    // is not the bf16 storage's, so its tokens are not either. The Program withdraws what the
    // request published, as for NonFiniteLogits.
    UnpackableKv,
};

namespace testing {
// Fault injection for engine-level tests: the `rows`-th later row a Program checks for a failure (one
// per row of a sampled round, the prompt's first token included; process-wide) reports non-finite
// logits, as a NaN reaching the sampler would. 0 disarms.
inline std::atomic<std::uint32_t>& nonfinite_fault_rows() noexcept {
    static std::atomic<std::uint32_t> rows{0};
    return rows;
}
inline void set_nonfinite_fault(std::uint32_t rows) noexcept { nonfinite_fault_rows().store(rows); }
// Consumes one row check; true on the armed one.
[[nodiscard]] inline bool take_nonfinite_fault() noexcept {
    std::uint32_t left = nonfinite_fault_rows().load(std::memory_order_relaxed);
    while (left != 0) {
        if (nonfinite_fault_rows().compare_exchange_weak(left, left - 1)) { return left == 1; }
    }
    return false;
}

// Fault injection for engine-level tests of --kv-dtype bf16p: the next prompt call that leaves a prompt incomplete
// reports a row with no packed form, as its append would. One shot, process-wide.
inline std::atomic<bool>& unpackable_prompt_fault() noexcept {
    static std::atomic<bool> armed{false};
    return armed;
}
inline void request_unpackable_prompt_fault() noexcept { unpackable_prompt_fault().store(true); }
[[nodiscard]] inline bool take_unpackable_prompt_fault() noexcept {
    return unpackable_prompt_fault().load(std::memory_order_relaxed) && unpackable_prompt_fault().exchange(false);
}

// Stall injection for the Engine's no-progress watch (candidates ZK-02): while held, the worker admits and
// binds requests but executes no unit (control, decode, prefill, Replay), as an Engine whose units wait on
// something that never comes. Process-wide.
inline std::atomic<bool>& units_held() noexcept {
    static std::atomic<bool> held{false};
    return held;
}
inline void hold_units(bool held) noexcept { units_held().store(held); }
// The output tokens Mistral 5's and Muse's Programs have added to a penalised lane's counts from the host (committed
// drafts, resumes' rebuilds), for the test that forced control is never among them. Process-wide.
inline std::atomic<std::uint64_t>& penalty_counted() noexcept {
    static std::atomic<std::uint64_t> tokens{0};
    return tokens;
}
// The prefill units that completed a prompt although the Program had said they would not (Program::prefill_may_complete): with a
// slow grammar the Engine's thread would have waited in them. 0 in every test. Process-wide.
inline std::atomic<std::uint64_t>& unforeseen_prompt_ends() noexcept {
    static std::atomic<std::uint64_t> units{0};
    return units;
}
// Pauses the next request whose prompt has run this many tokens and is not complete, once, as a prompt the ablation gate cuts
// is paused: nothing is short, and it is restored at once. Pressure reaches that state only by timing. 0: off. Read after
// each prompt call that leaves a prompt incomplete. Process-wide.
inline std::atomic<std::uint32_t>& prompt_pause_tokens() noexcept {
    static std::atomic<std::uint32_t> tokens{0};
    return tokens;
}
[[nodiscard]] inline bool take_prompt_pause(std::uint64_t computed) noexcept {
    std::uint32_t at = prompt_pause_tokens().load(std::memory_order_relaxed);
    return at != 0 && computed >= at && prompt_pause_tokens().compare_exchange_strong(at, 0);
}
// A pressure turn's service in nanoseconds instead of Scheduler::service_quantum_ns (30 s), for engine-level tests
// of the turn mechanics (rotation, recovery, the queue deadline under pressure) within a test's time; 0 keeps the
// built-in turn. Read at every turn check. Process-wide.
inline std::atomic<std::uint64_t>& service_quantum_ns() noexcept {
    static std::atomic<std::uint64_t> ns{0};
    return ns;
}
// The no-progress watch's warning and heal bounds in milliseconds (EngineCore::kNoProgressWarning,
// kNoProgressRecovery); 0 keeps the built-in bound. Read on every check. Process-wide.
inline std::atomic<std::uint32_t>& no_progress_warning_ms() noexcept {
    static std::atomic<std::uint32_t> ms{0};
    return ms;
}
inline std::atomic<std::uint32_t>& no_progress_recovery_ms() noexcept {
    static std::atomic<std::uint32_t> ms{0};
    return ms;
}
inline void set_no_progress_bounds(std::uint32_t warning_ms, std::uint32_t recovery_ms) noexcept {
    no_progress_warning_ms().store(warning_ms);
    no_progress_recovery_ms().store(recovery_ms);
}

// Out-of-memory injection for the Engine's recovery (fix sweep FS-01): the worker takes the request at its
// first iteration with a request queued or resident and arms its own thread
// (infernix::testing::arm_memory_exhausted_here), so the `after`-th later CUDA_CHECK of the work it runs throws
// DeviceMemoryExhausted; idle iterations before the request arrives do not count. 0 disarms at once. Process-wide.
inline constexpr std::uint64_t kMemoryFaultDisarm = ~std::uint64_t{0};
inline std::atomic<std::uint64_t>& memory_fault_request() noexcept {
    static std::atomic<std::uint64_t> request{0};
    return request;
}
inline std::atomic<::infernix::testing::MemoryFault>& memory_fault_kind() noexcept {
    static std::atomic<::infernix::testing::MemoryFault> kind{::infernix::testing::MemoryFault::After};
    return kind;
}
inline void request_memory_fault(std::uint64_t after, ::infernix::testing::MemoryFault kind = ::infernix::testing::MemoryFault::After) noexcept {
    memory_fault_kind().store(kind);
    // A disarm reaches the worker's countdown at its next CUDA_CHECK, not only at its next iteration: an iteration
    // already running when the swept request returned could admit the next request and fail it with what is left.
    if (after == 0) { ::infernix::testing::disarm_memory_exhausted_everywhere(); }
    memory_fault_request().store(after == 0 ? kMemoryFaultDisarm : after);
}
// Workspace overflow injection, as request_memory_fault: the worker arms its own thread at the same point
// (infernix::testing::arm_arena_exhausted_here), so the `after`-th later DeviceArena allocation of the work it runs
// throws ArenaExhausted. 0 disarms at once. Process-wide.
inline std::atomic<std::uint64_t>& arena_fault_request() noexcept {
    static std::atomic<std::uint64_t> request{0};
    return request;
}
inline void request_arena_fault(std::uint64_t after) noexcept {
    if (after == 0) { ::infernix::testing::disarm_arena_exhausted_everywhere(); }
    arena_fault_request().store(after == 0 ? kMemoryFaultDisarm : after);
}
// The same for a unit that outgrows its plan (infernix::testing::arm_plan_exceeded_here): the `after`-th later within_plan the
// worker asks answers false, so its site throws PlanExceeded. 0 disarms at once. Process-wide.
inline std::atomic<std::uint64_t>& plan_fault_request() noexcept {
    static std::atomic<std::uint64_t> request{0};
    return request;
}
inline void request_plan_fault(std::uint64_t after) noexcept {
    if (after == 0) { ::infernix::testing::disarm_plan_exceeded_everywhere(); }
    plan_fault_request().store(after == 0 ? kMemoryFaultDisarm : after);
}
// A device failure inside the Program's finish or abort call (a request's release): the Engine arms its thread just
// before the next such call, so the `after`-th CUDA_CHECK of that call throws DeviceMemoryExhausted, and disarms after
// it. One shot; 0: off.
inline std::atomic<std::uint64_t>& finish_fault_request() noexcept {
    static std::atomic<std::uint64_t> request{0};
    return request;
}
inline std::atomic<std::uint64_t>& abort_fault_request() noexcept {
    static std::atomic<std::uint64_t> request{0};
    return request;
}
inline void request_finish_fault(std::uint64_t after) noexcept { finish_fault_request().store(after); }
inline void request_abort_fault(std::uint64_t after) noexcept { abort_fault_request().store(after); }
// Called on the worker as an orderly stop enters the Program's shutdown cleanup (an attached prefix cache file's save),
// for a test of what was answered before it. Null: none. Process-wide.
inline std::atomic<void (*)()>& shutdown_cleanup_hook() noexcept {
    static std::atomic<void (*)()> hook{nullptr};
    return hook;
}
// Called on the worker just before a fresh request's binding is attempted (after the cycle's expiry sweep), for a test
// of a deadline that passes in between. Null: none. Process-wide.
inline std::atomic<void (*)()>& fresh_binding_hook() noexcept {
    static std::atomic<void (*)()> hook{nullptr};
    return hook;
}
// Called on the worker right after a completing request's runtime statistics are published and before its client is
// woken (EngineCore::complete_success), for a test that reads the request monitor in that window. Null: none.
inline std::atomic<void (*)()>& completion_publication_hook() noexcept {
    static std::atomic<void (*)()> hook{nullptr};
    return hook;
}
// A host allocation failure at one worker site, for the Engine's recovery from it (candidates EA-06, EA-11, EA-12):
// the next time the worker reaches the armed site it throws std::bad_alloc, once. Process-wide.
enum class EngineFaultSite : std::uint32_t {
    None              = 0,
    ExpirySweep       = 1, // the queue expiry sweep's owner list (EngineCore::expire_pending_requests)
    IdlePassStart     = 2, // the idle-time pass's request (EngineCore::start_next_turn_locked)
    ProgressStateText = 3, // the no-progress watch's description of the held requests (describe_progress_state)
    SchedulingObservation = 4, // a request's Terminal scheduling observation (EngineCore::observe_scheduling)
    CompleteError         = 5, // the start of EngineCore::complete_error (the completion that answers a failed request)
    CancelledTerminalPreview = 6, // a cancelled lane's terminal preview (runtime::preview_cancelled_terminal)
};
inline std::atomic<EngineFaultSite>& engine_fault_site() noexcept {
    static std::atomic<EngineFaultSite> site{EngineFaultSite::None};
    return site;
}
// How many consecutive arrivals at the armed site throw (1: once).
inline std::atomic<std::uint32_t>& engine_fault_remaining() noexcept {
    static std::atomic<std::uint32_t> remaining{0};
    return remaining;
}
inline void request_engine_fault(EngineFaultSite site, std::uint32_t arrivals = 1) noexcept {
    engine_fault_remaining().store(arrivals);
    engine_fault_site().store(site);
}
// Throws std::bad_alloc if `site` is armed, disarming it after its last arrival.
inline void engine_fault_point(EngineFaultSite site) {
    if (engine_fault_site().load(std::memory_order_relaxed) == EngineFaultSite::None) [[likely]] { return; }
    if (engine_fault_site().load() != site) { return; }
    if (engine_fault_remaining().fetch_sub(1) <= 1) {
        EngineFaultSite expected = site;
        engine_fault_site().compare_exchange_strong(expected, EngineFaultSite::None);
    }
    throw std::bad_alloc();
}
} // namespace testing

// The positions of a row that fill() can mask: its committed one and those behind fewer drafts than this. Their flags are bits of a word.
inline constexpr std::uint32_t kMaskedNodes = 64;

// Borrowed for one synchronous Program call. Engine maps compact rows to request-owned matchers.
class TokenMaskProvider {
public:
    virtual ~TokenMaskProvider()                                           = default;
    [[nodiscard]] virtual bool constrained(std::size_t row) const noexcept = 0;
    [[nodiscard]] virtual ReasoningBan reasoning_ban(std::size_t /*row*/) const noexcept { return {}; }
    // Fills row `row`'s masks at its committed position and after each draft. Even dead/unreachable positions receive
    // a safe nonempty mask; a dead end fails a row only if verification reaches that position. `held` (empty, or one
    // entry a position): what the caller's slot of each position holds, a model's fixed mask (an address the output
    // names; null: anything else). A position whose mask is the one its slot holds is not written; on return `held`
    // names what every slot holds once the written positions are uploaded. `parents` (empty: one line, each draft after the
    // one before): draft i leads from position parents[i] <= i to position i + 1, a tree whose positions have the masks of
    // their own paths.
    [[nodiscard]] virtual MaskFill fill(std::size_t row, std::span<const TokenId> drafts, std::span<const std::uint8_t> parents,
                                        std::span<std::uint32_t> words, std::span<const std::uint32_t*> held) = 0;
    virtual void uploaded(std::size_t row, std::size_t bytes) noexcept       = 0;
};

struct LaneId {
    std::uint32_t value = 0;

    [[nodiscard]] friend constexpr bool operator==(LaneId, LaneId) noexcept  = default;
    [[nodiscard]] friend constexpr auto operator<=>(LaneId, LaneId) noexcept = default;
};

enum class ConsumeStatus : std::uint8_t {
    Consumed,
    InvariantMismatch,
};

enum class CommitDisposition : std::uint8_t {
    Active,
    Finishable,
    CancelledReleased,
    FailedReleased,
};

// The product Engine only needs statistics for rows whose sequence is released by commit.
// Direct diagnostic callers may temporarily request cumulative snapshots for every row.
enum class CommitObservation : std::uint8_t {
    ReleasedRowsOnly,
    AllRows,
};

struct CommitDecision {
    std::uint32_t accepted_tokens = 0;
    bool terminal                 = false;
    bool cancelled                = false;
    bool failed                   = false;
    // Copied unchanged from the corresponding OutputDecision; still relative to this row's
    // accepted span.
    std::optional<std::uint32_t> prefix_execution_split_after;
};

struct BeginSummary {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::Root;

    [[nodiscard]] friend constexpr bool operator==(BeginSummary, BeginSummary) noexcept = default;
};

struct GeneratedRound {
    std::span<const TokenId> tokens;
};

struct BatchedGeneratedRound {
    std::span<const TokenId> tokens;
    std::span<const std::int32_t> row_counts;
    std::uint32_t row_stride = 1;
    ExecutionTiming timing;
};

struct PrefillStepResult {
    BeginSummary summary;
    GeneratedRound round;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    ExecutionTiming timing;
    // Set on the completing step of a request that named readout tokens.
    std::optional<PromptReadout> readout;
};

struct RoundBudget {
    std::uint32_t generated_tokens_remaining = 0;
};

} // namespace infernix::runtime
