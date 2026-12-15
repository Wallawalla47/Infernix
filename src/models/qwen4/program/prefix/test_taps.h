#pragma once

// Test seams of Qwen3.8-Flash-Next's prefix cache:
// - an exact boundary tap at a chosen position, so a test can make a later request resume there
//   (infernix_qwen4_resume_width_real_test: the reproducible route's bits against a cold prefill for resumes off
//   the chunk grid). Without free cache resume the tap moves to the 16-token grid at or before it;
// - a delay before every Host restore's copies, so a consumer that does not wait for a restore reads its destinations
//   before they land every time rather than now and then (infernix_qwen4_preemption_real_test: a resume without
//   replay decodes from a restored state).

#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::qwen4::testing {

// Every prefill planned after the call (until it is reset with nullopt) taps at `position` when it lies inside the
// planned suffix. For tests only.
void set_forced_tap(std::optional<std::uint32_t> position) noexcept;
[[nodiscard]] std::optional<std::uint32_t> forced_tap() noexcept;

// Every Host restore submitted after the call (until it is reset with 0) holds its copy stream `microseconds` before
// its first copy. For tests only.
void set_restore_delay(std::uint32_t microseconds) noexcept;
[[nodiscard]] std::uint32_t restore_delay() noexcept;

// The next activation that stages a Host restore fails once its batch is open and staged, as a device error in a
// restore copy would (infernix_qwen4_prefix_cache_real_test: the batch is aborted, and later restores and the
// shutdown save work). take_restore_fault reads and clears the request. For tests only.
void set_restore_fault() noexcept;
[[nodiscard]] bool take_restore_fault() noexcept;

// The next --dynamic-ablation restart (ProgramImpl::ablation_restart) runs out of device memory once its source is
// pinned, before its pages are taken (infernix_qwen4_dynamic_ablation_real_test: the request fails retryably and
// nothing stays pinned). take_ablation_restart_fault reads and clears the request. For tests only.
void set_ablation_restart_fault() noexcept;
[[nodiscard]] bool take_ablation_restart_fault() noexcept;

// The `nth` result vector reserved by the next causal score (1: log-probabilities, 2: top ids, 3: top log-probabilities,
// 4: candidates' log-probabilities) fails with std::bad_alloc, before the lane is bound
// (infernix_qwen4_score_real_test: the error is delivered once and the Engine scores on). 0: off.
// take_score_reserve_fault is the Program's: it counts one reserve and reports whether this one fails. For tests only.
void set_score_reserve_fault(std::uint32_t nth) noexcept;
[[nodiscard]] bool take_score_reserve_fault() noexcept;

// Whole drains of the prefix cache's transfer and restore streams (PrefixCache::drain) since the process started: a
// test reads the count around an operation that must not wait for every transfer. count_drain is the cache's.
// Blocks whose Host write started when a tap was taken (continuous write-through), not at their lane's release,
// since the process started. count_tap_block_writes is the Program's.
void count_tap_block_writes(std::uint64_t blocks) noexcept;
[[nodiscard]] std::uint64_t tap_block_writes() noexcept;

void count_drain() noexcept;
[[nodiscard]] std::uint64_t drains() noexcept;

// The capture results a Program's prefix cache kept after its latest lane release (prefix_release): what the slots
// keep for their next admission, however many requests came before (the prefix cache test's growth case).
void record_known_captures(std::uint64_t count) noexcept;
[[nodiscard]] std::uint64_t known_captures() noexcept;

// For `hold` after the call (zero: none), a binding's context transaction whose own work is done is reported
// unfinished: the binding spans more Engine cycles, as a Vision encode lent its window does (a layer group a cycle).
// And the finishes completed beside an open transaction (finish_held) since the process started; count_held_finish
// is the Program's (infernix_qwen4_finish_beside_binding_real_test). For tests only.
void set_binding_hold(std::chrono::milliseconds hold) noexcept;
[[nodiscard]] bool binding_held() noexcept;
void count_held_finish() noexcept;
[[nodiscard]] std::uint64_t held_finishes() noexcept;

// The wide workspace scopes (ProgramImpl::WideWork, a prefill call wider than the static arena): where each was
// entered, the columns it was entered with, the widest call it ran (a layer walk's MoE runs over a group of chunks),
// the bytes the arena was given, the bytes the forward's own allocation plan gives it (0 while none is computed) and
// the arena's peak. Recorded while record_wide_scopes(true) (which clears what was recorded); note_wide_scope is the
// Program's. For tests only.
enum class WideSite : std::uint8_t {
    Call,     // one forward call (ProgramImpl::run)
    WalkSpan, // a layer walk's span setup: each chunk's embedding and first layer
    WalkStep, // a layer walk's step over its next layers
    PairCall, // a prompt's narrow head and opener tail as one call (run_split)
};
struct WideScope {
    WideSite site          = WideSite::Call;
    std::int32_t columns   = 0;
    std::int32_t inner     = 0;
    std::uint64_t given    = 0;
    std::uint64_t planned  = 0;
    std::uint64_t peak     = 0;
};
void record_wide_scopes(bool enabled);
[[nodiscard]] std::vector<WideScope> wide_scopes();
void note_wide_scope(const WideScope& scope);

// The staging slots of the last Program started, and whether its experts are all in RAM or VRAM (no record read from
// the artifact on use: every expert in RAM, or the exclusive layout's tier). A start short of RAM reads the rest from
// the artifact and keeps 64 slots by design (infernix_qwen4_fork_route_real_test skips such a start). note_staging
// is the Program's (a test may clear it with 0 slots). For tests only.
void note_staging(std::int32_t slots, bool full_tier) noexcept;
[[nodiscard]] std::int32_t staging_slots() noexcept;
[[nodiscard]] bool staging_full_tier() noexcept;

// The next KV pool growth (grow_kv) reads `bytes` more spare memory than there is, and the device refuses the chunk it
// maps there, as under WDDM at 85 MiB free with nothing running (2026-11-28: an idle Engine refused a request that fit,
// HTTP 503 in the agentic replay); 0: off. take_phantom_kv_spare is the growth's (it reads and clears the request). And
// the growths that went on from the expert frames after a refused chunk since the process started; count_kv_growth_retry
// is the Program's (infernix_qwen4_kv_growth_refusal_real_test). For tests only.
void set_phantom_kv_spare(std::uint64_t bytes) noexcept;
[[nodiscard]] std::uint64_t take_phantom_kv_spare() noexcept;
void count_kv_growth_retry() noexcept;
[[nodiscard]] std::uint64_t kv_growth_retries() noexcept;

} // namespace infernix::models::qwen4::testing
