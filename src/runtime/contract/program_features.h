#pragma once

// The features a model family's Program may leave out, and each family's word on every one: its RuntimeTypes declare
// kFeatures, `kBuilt` or `absent("why")`. The Engine branches on the declaration, and ProgramFeatureCheck compares it with
// the Program's members at compile time. So a member whose signature drifts, a feature a new family forgot and one it
// built and did not declare all fail to compile, where a `requires` at the point of use would leave the feature off.
//
// What every family has is in EngineProgramContract (program.h) instead.

#include "infernix/types/score.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"

#include <concepts>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace infernix::runtime {

struct Feature {
    bool built = false;
    std::string_view absent_because;
};
inline constexpr Feature kBuilt{.built = true};
[[nodiscard]] consteval Feature absent(std::string_view reason) { return {.built = false, .absent_because = reason}; }

struct ProgramFeatures {
    // Rows of different groups never share a round (round_group: a loop adapter's depth).
    Feature round_groups;
    // A finished request reports at once while a context transaction holds its lane (can_finish_held, finish_held,
    // release_finished): for bindings that span Engine cycles.
    Feature held_finish;
    // A media encode inside start_binding stops once its request is cancelled (observe_binding_cancellation).
    Feature binding_cancellation;
    // A prompt the ablation gate cuts is paused and bound again by the cut's cache keys (PrefillProgress::ablation_restart);
    // without it the Program rewinds the prompt in place.
    Feature ablation_rebind;
    // A scoring window learns which one follows it, and keeps their shared beginning (expect_score).
    Feature score_lookahead;
    // A tap refused for room is taken at a later call (taps_retried counts them).
    Feature tap_retries;
    // The prefix cache keeps snapshots in Device slots, with the counters of their refusals and evictions.
    Feature device_snapshots;
    // Cached blocks that only the Host holds are copied to spare Device pages for a request still in the queue
    // (hybrid_prefetch, hybrid_prefetch_room).
    Feature queue_prefetch;
};

namespace detail {
// The declaration agrees with the members, and an absent feature has its reason.
[[nodiscard]] consteval bool agrees(Feature feature, bool detected) {
    return feature.built == detected && feature.built == feature.absent_because.empty();
}
// The prefix cache's Device slot counters, one by one: all of them or none.
template <class Stats>
inline constexpr int kDeviceSlotCounters =
    int{requires(Stats& s) { s.free_device_snapshot_slots; }} + int{requires(Stats& s) { s.taps_skipped_no_slot; }} +
    int{requires(Stats& s) { s.endpoints_skipped; }} + int{requires(Stats& s) { s.host_image_write_refusals; }} +
    int{requires(Stats& s) { s.host_block_write_refusals; }} + int{requires(Stats& s) { s.device_slot_evictions; }} +
    int{requires(Stats& s) { s.device_slot_refusals; }} + int{requires(Stats& s) { s.host_write_copies; }} +
    int{requires(Stats& s) { s.host_restore_copies; }};
} // namespace detail

template <class Types>
struct ProgramFeatureCheck {
    using Program = typename Types::Program;
    using Handle  = typename Types::SequenceHandle;
    using Prompt  = typename Types::PreparedPrompt;
    using Base    = typename Types::RequestBasePlan;
    using Stats   = decltype(std::declval<const Program&>().hybrid_stats());

    static constexpr const ProgramFeatures& kDeclared = Types::kFeatures;

    static_assert(detail::agrees(kDeclared.round_groups, requires(const Program& p, Handle h) {
                      { p.round_group(h) } -> std::same_as<std::uint32_t>;
                  }), "kFeatures.round_groups and Program::round_group disagree");
    static_assert(detail::agrees(kDeclared.held_finish, requires(Program& p, Handle h) {
                      { p.can_finish_held(h) } -> std::same_as<bool>;
                      p.finish_held(h);
                      p.release_finished(h);
                  }), "kFeatures.held_finish and Program::finish_held disagree");
    static_assert(detail::agrees(kDeclared.binding_cancellation, requires(Program& p) {
                      p.observe_binding_cancellation(CancellationFlagView{});
                  }), "kFeatures.binding_cancellation and Program::observe_binding_cancellation disagree");
    static_assert(detail::agrees(kDeclared.ablation_rebind, requires(typename Types::PrefillProgress& progress) {
                      { progress.ablation_restart } -> std::convertible_to<bool>;
                  }), "kFeatures.ablation_rebind and PrefillProgress::ablation_restart disagree");
    static_assert(detail::agrees(kDeclared.score_lookahead, requires(Program& p, const Prompt& prompt, const ScoreOptions& options) {
                      p.expect_score(prompt, std::uint32_t{1}, options, &prompt, std::uint32_t{1}, &options);
                  }), "kFeatures.score_lookahead and Program::expect_score disagree");
    static_assert(detail::agrees(kDeclared.tap_retries, requires(Stats& stats) { stats.taps_retried; }),
                  "kFeatures.tap_retries and the prefix cache's taps_retried disagree");
    static_assert(detail::kDeviceSlotCounters<Stats> == 0 || detail::kDeviceSlotCounters<Stats> == 9,
                  "the prefix cache has some of the Device slot counters: they would silently read 0");
    static_assert(detail::agrees(kDeclared.device_snapshots, detail::kDeviceSlotCounters<Stats> == 9),
                  "kFeatures.device_snapshots and the prefix cache's Device slot counters disagree");
    static_assert(detail::agrees(kDeclared.queue_prefetch, requires(Program& p, const Base& base) {
                      { p.hybrid_prefetch(base, true) } -> std::same_as<std::optional<std::uint32_t>>;
                      { p.hybrid_prefetch_room() } -> std::same_as<std::uint32_t>;
                  }), "kFeatures.queue_prefetch and Program::hybrid_prefetch disagree");
    static constexpr bool value = true;
};

} // namespace infernix::runtime
