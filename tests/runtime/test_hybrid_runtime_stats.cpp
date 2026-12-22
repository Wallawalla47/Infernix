// The hybrid prefix cache's counters reach RuntimeStats from every family's cache that keeps them: Qwen3.8-Flash-Next
// retries a tap the Host tier refused for room (hybrid-prefix-cache-spec §7.4), so its taps_retried is published
// although its cache keeps none of Qwen3.5's Device-slot counters (those stay 0). One gate on
// `device_slot_refusals` for the whole group published Flash-Next's retried taps as 0.
#include "models/qwen4/program/program.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"

#include <iostream>

namespace {

struct StubProgram {
    infernix::models::qwen4::HybridPrefixCacheStats stats;
    [[nodiscard]] infernix::models::qwen4::HybridPrefixCacheStats hybrid_stats() const { return stats; }
};

struct StubModel {
    using Program         = StubProgram;
    using RequestBasePlan = int;
    using SourceCandidate = int;
    using ResumeState     = int;
    // Flash-Next's cache: retried taps, and no Device snapshot slots.
    static constexpr infernix::runtime::ProgramFeatures kFeatures{.tap_retries = infernix::runtime::kBuilt};
};

// A program that records the prefetch calls it is given and copies nothing (room stays 4).
struct PrefetchProgram {
    struct Call {
        int base;
        bool spare_only;
    };
    std::vector<Call> calls;
    [[nodiscard]] bool has_context_transaction() const { return false; }
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const { return 4; }
    std::optional<std::uint32_t> hybrid_prefetch(int base, bool spare_only) {
        calls.push_back({base, spare_only});
        return 0U;
    }
};

struct PrefetchModel {
    using Program         = PrefetchProgram;
    using RequestBasePlan = int;
    using SourceCandidate = int;
    using ResumeState     = int;
};

// DR-953: a waiting request that was tried for spare room only, then became the queue head, is tried again with the
// head's broader eligibility although the room did not change.
bool promoted_target_retries() {
    PrefetchProgram program;
    infernix::runtime::HybridResourceManager<PrefetchModel> manager;
    const int first = 1, second = 2;
    using Target    = infernix::runtime::HybridResourceManager<PrefetchModel>::PrefetchTarget;
    const std::vector<Target> both{{.id = 1, .base = &first, .position = 0}, {.id = 2, .base = &second, .position = 1}};
    manager.prefetch_waiting(program, both);
    if (program.calls.size() != 2 || program.calls[1].base != 2 || !program.calls[1].spare_only) { return false; }
    const std::vector<Target> promoted{{.id = 2, .base = &second, .position = 0}}; // the head left: the second is the head now
    manager.prefetch_waiting(program, promoted);
    return program.calls.size() == 3 && program.calls[2].base == 2 && !program.calls[2].spare_only;
}

// RX-997: a planned waiter behind an UNPLANNED queue head (the targets list omits the head) keeps its place: it prefetches
// from spare room only and does not take the head's eviction privilege.
bool planned_waiter_behind_unplanned_head_stays_spare_only() {
    PrefetchProgram program;
    infernix::runtime::HybridResourceManager<PrefetchModel> manager;
    const int second = 2;
    using Target     = infernix::runtime::HybridResourceManager<PrefetchModel>::PrefetchTarget;
    const std::vector<Target> behind{{.id = 2, .base = &second, .position = 1}};
    manager.prefetch_waiting(program, behind);
    return program.calls.size() == 1 && program.calls[0].base == 2 && program.calls[0].spare_only;
}

} // namespace

int main() {
    if (!promoted_target_retries()) {
        std::cerr << "FAIL: a request promoted to the queue head was not tried again for prefetch\n";
        return 1;
    }
    if (!planned_waiter_behind_unplanned_head_stays_spare_only()) {
        std::cerr << "FAIL: a planned waiter behind an unplanned queue head took the head's prefetch privilege\n";
        return 1;
    }
    StubProgram program;
    program.stats.taps_created = 5;
    program.stats.taps_skipped = 3;
    program.stats.taps_retried = 2;
    infernix::RuntimeStats out;
    infernix::runtime::HybridResourceManager<StubModel>{}.populate_runtime_stats(program, out);
    const bool ok = out.hybrid_taps_created == 5 && out.hybrid_taps_skipped == 3 && out.hybrid_taps_retried == 2 &&
                    out.hybrid_device_slot_refusals == 0 && out.hybrid_taps_skipped_no_slot == 0;
    if (!ok) {
        std::cerr << "FAIL: Flash-Next's retried taps did not reach RuntimeStats (taps_retried "
                  << out.hybrid_taps_retried << ")\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
