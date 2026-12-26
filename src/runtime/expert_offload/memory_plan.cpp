#include "runtime/expert_offload/memory_plan.h"

#include "core/gpu_steps.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace infernix::runtime::expert_offload {
namespace {

std::uint64_t with_lock_overhead(std::uint64_t pinned, double fraction) {
    return pinned + static_cast<std::uint64_t>(std::ceil(static_cast<double>(pinned) * fraction));
}

std::uint64_t saturating_sub(std::uint64_t a, std::uint64_t b) { return a > b ? a - b : 0; }

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(kLedgerGiB); }

// min(F - headroom, B - 64 MiB) and whether the budget's bound applied: the room size_expert_frames, growth_room and
// VramControl share before their fixed allocations, pool and reserve.
struct Room {
    std::int64_t bytes  = 0;
    bool budget_limited = false;
};

Room room_before_reserve(const VramSnapshot& snapshot, std::uint64_t headroom) noexcept {
    const auto s = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    Room out{s(snapshot.device_free) - s(headroom), false};
    if (snapshot.has_budget) {
        const std::int64_t budget = s(snapshot.local_budget) - s(snapshot.local_usage) - s(kVramBudgetMarginBytes);
        if (budget < out.bytes) { out = Room{budget, true}; }
    }
    return out;
}

} // namespace

std::int64_t vram_room(const VramSnapshot& snapshot, std::uint64_t headroom) noexcept {
    return room_before_reserve(snapshot, headroom).bytes;
}

HostMemoryLedger plan_host_memory(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand) {
    HostMemoryLedger out;
    out.snapshot = snapshot;
    out.demand   = demand;
    const std::uint64_t pinned_other =
        with_lock_overhead(demand.other_pinned + demand.later_pinned + demand.prefix_cache, demand.lock_overhead);
    out.planned   = pinned_other + demand.pageable + demand.load_staging + demand.process_growth;
    out.full_need = with_lock_overhead(demand.expert_banks, demand.lock_overhead) + demand.full_margin;
    // Physical memory: the reserve and everything planned come first.
    std::uint64_t room = saturating_sub(snapshot.available_physical, demand.reserve + out.planned);
    // Commit: every pin and the process's growth are committed too, and the reserve must survive.
    const std::uint64_t commit_room = saturating_sub(snapshot.available_commit, demand.reserve + out.planned);
    if (commit_room < room) {
        room               = commit_room;
        out.commit_limited = true;
    }
    out.expert_ram = std::min(room, out.full_need);
    if (demand.expert_cap) {
        out.cap_too_large = *demand.expert_cap > room && *demand.expert_cap < out.full_need;
        if (*demand.expert_cap < out.expert_ram) {
            out.expert_ram = *demand.expert_cap;
            out.capped     = true;
        }
    }
    // Page-locking: the other pins come first; the experts pin what is left of the room, and the
    // rest of their RAM stays pageable (resident records the CPU serves).
    std::uint64_t pin_left =
        demand.pin_room ? saturating_sub(*demand.pin_room, pinned_other) : std::numeric_limits<std::uint64_t>::max();
    if (demand.expert_pin_cap && *demand.expert_pin_cap < pin_left) {
        pin_left       = *demand.expert_pin_cap;
        out.pin_capped = true;
    }
    const bool banks_pin = with_lock_overhead(demand.expert_banks, demand.lock_overhead) <= pin_left;
    out.placement = out.expert_ram >= out.full_need && banks_pin ? ExpertPlacement::Full : ExpertPlacement::Tier;
    out.expert_pinned   = std::min(out.expert_ram, pin_left);
    out.expert_pageable = out.expert_ram - out.expert_pinned;
    out.pin_limited     = out.placement == ExpertPlacement::Tier && out.expert_pageable > 0;
    out.pin_capped      = out.pin_capped && out.pin_limited;
    if (out.placement == ExpertPlacement::Full || out.capped) { out.commit_limited = false; }
    return out;
}

ExclusiveTier plan_exclusive_tier(std::uint64_t keys, std::uint64_t frames, std::uint64_t loan_frames,
                                  std::uint64_t kv_frames, double seed_share) {
    ExclusiveTier out;
    const std::uint64_t shadows = loan_frames + frames / 16 + kv_frames;
    if (frames == 0 || shadows >= frames || keys == 0) { return out; }
    const auto share = static_cast<std::uint64_t>(std::clamp(seed_share, 0.0, 1.0) * static_cast<double>(frames));
    out.shadows      = shadows;
    out.seeded       = std::min(frames - shadows, share);
    out.slots        = std::min(keys, keys - std::min(keys, out.seeded) + shadows);
    return out;
}

std::optional<std::uint64_t> pin_room(const VramSnapshot& snapshot) {
    if (snapshot.shared_system == 0) { return std::nullopt; }
    return saturating_sub(snapshot.shared_system, snapshot.nonlocal_usage + kPageLockMarginBytes);
}

std::string HostMemoryLedger::describe() const {
    char pins[96] = "pin room unlimited";
    if (demand.pin_room) { std::snprintf(pins, sizeof(pins), "pin room %.2f", gib(*demand.pin_room)); }
    char line[768];
    std::snprintf(line, sizeof(line),
                  "RAM ledger: available %.2f GiB of %.2f (commit %.2f); %s; reserve %.2f; other pins %.2f; later "
                  "pins %.2f; prefix cache %.2f; caches %.2f; staging %.2f; growth %.2f -> experts %.2f GiB of %.2f "
                  "needed (banks %.2f + margin %.2f; pinned %.2f, resident %.2f)%s%s%s; %s",
                  gib(snapshot.available_physical), gib(snapshot.total_physical), gib(snapshot.available_commit), pins,
                  gib(demand.reserve), gib(demand.other_pinned), gib(demand.later_pinned), gib(demand.prefix_cache),
                  gib(demand.pageable), gib(demand.load_staging), gib(demand.process_growth), gib(expert_ram),
                  gib(full_need), gib(demand.expert_banks), gib(demand.full_margin), gib(expert_pinned),
                  gib(expert_pageable), commit_limited ? ", limited by the page file" : "",
                  !capped ? "" : demand.exclusive_cap ? ", the exclusive layout's share" : ", capped by --expert-ram-mib",
                  pin_capped ? ", pinned share capped by --expert-pin-mib" : pin_limited ? ", pinned share limited by the pin room" : "",
                  placement == ExpertPlacement::Full ? "full mode (every expert in RAM)"
                                                     : "SSD tier (experts not in RAM are read from the artifact)");
    return line;
}

std::string HostMemoryLedger::summary() const {
    char line[480];
    if (placement == ExpertPlacement::Full) {
        std::snprintf(line, sizeof(line), "RAM: %.1f of %.1f GiB free; every expert fits in RAM (%.1f GiB)",
                      gib(snapshot.available_physical), gib(snapshot.total_physical), gib(demand.expert_banks));
        return line;
    }
    char split[200] = "";
    if (pin_limited) {
        std::snprintf(split, sizeof(split), "; %s, so %.1f GiB are page-locked for the GPU and %.1f GiB kept in RAM for the CPU",
                      pin_capped ? "--expert-pin-mib limits page-locking"
                                 : "Windows lets the GPU page-lock only part of RAM",
                      gib(expert_pinned), gib(expert_pageable));
    }
    if (expert_ram >= full_need) {
        std::snprintf(line, sizeof(line), "RAM: %.1f of %.1f GiB free; every expert fits in RAM (%.1f GiB)%s",
                      gib(snapshot.available_physical), gib(snapshot.total_physical), gib(demand.expert_banks), split);
    } else if (capped && demand.exclusive_cap) {
        std::snprintf(line, sizeof(line),
                      "RAM: %.1f of %.1f GiB free; %.1f GiB for the experts VRAM does not hold (%.1f GiB would keep a copy of "
                      "every one: --expert-ram-layout full)%s",
                      gib(snapshot.available_physical), gib(snapshot.total_physical), gib(expert_ram), gib(full_need), split);
    } else {
        // Against what every expert needs in RAM (full_need: the records and the full mode's margin): the records
        // alone can fit while the margin does not ("63.5 of the experts' 63.3 GiB fit in RAM, the rest are read from
        // the model files", 2026-11-20).
        std::snprintf(line, sizeof(line),
                      "RAM: %.1f of %.1f GiB free; %.1f GiB for the experts%s, short of the %.1f GiB that keeps every "
                      "one in RAM (%.1f of records, a %.1f GiB margin and the page-locking overhead)%s: the experts not "
                      "in RAM are read from the model files on demand (slower)",
                      gib(snapshot.available_physical), gib(snapshot.total_physical), gib(expert_ram),
                      capped ? " (--expert-ram-mib)" : "", gib(full_need), gib(demand.expert_banks),
                      gib(demand.full_margin), split);
    }
    return line;
}

std::uint64_t display_headroom(DisplayState display, bool elastic, std::optional<std::uint64_t> requested) {
    if (requested) { return *requested; }
    if (display == DisplayState::Headless) { return 256 * kLedgerMiB; }
    return (elastic ? 512 : 1024) * kLedgerMiB;
}

std::uint64_t graph_executable_bytes(std::uint32_t traced) noexcept { return 4 * kLedgerMiB * gpu_steps::graph_memory_share(traced); }

std::uint64_t internal_reserve(std::uint32_t graphs, std::uint64_t graph_bytes, bool elastic) {
    // An elastic pool reserves 128 MiB (candidates §22 VM-04, adopted 2026-10-27): the rule a fixed pool keeps,
    // max(256, 128 + 4 per graph) MiB, left 210-240 MiB unspent on Dense8 and the 122B (logged), and the fixed
    // 128 MiB measured faster: Dense8 MTP decode +8.0 / +3.4 / +2.4 % and the 122B one-request decode +1.0-1.7 %
    // with the other VRAM defaults (2026-10-27 window, same ids). An elastic pool shrinks by chunks while free
    // memory is under half the headroom, so executables instantiated past its reserve take frames back; a fixed
    // pool cannot, so it keeps room for every executable it may instantiate.
    constexpr std::uint64_t kElasticReserveMiB = 128;
    if (elastic) { return kElasticReserveMiB * kLedgerMiB; }
    return std::max(256 * kLedgerMiB, 128 * kLedgerMiB + graph_bytes * graphs);
}

VramSizing size_expert_frames(const VramSnapshot& snapshot, const VramDemand& demand) {
    VramSizing out;
    out.snapshot = snapshot;
    out.demand   = demand;
    out.headroom = display_headroom(snapshot.display, demand.elastic, demand.headroom);
    out.reserve  = internal_reserve(demand.graphs, demand.graph_bytes, demand.elastic);
    const Room room    = room_before_reserve(snapshot, out.headroom);
    out.budget_limited = room.budget_limited;
    out.frame_bytes    = room.bytes - static_cast<std::int64_t>(demand.fixed) - static_cast<std::int64_t>(out.reserve);
    if (out.frame_bytes > 0 && demand.frame_bytes > 0) {
        const std::uint64_t frames = static_cast<std::uint64_t>(out.frame_bytes) / demand.frame_bytes;
        out.frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(frames, demand.max_frames));
    }
    return out;
}

std::vector<std::uint32_t> frame_pool_layers(std::span<const std::uint64_t> strides) {
    std::map<std::uint64_t, std::uint32_t> layers_of; // stride -> its layers, as ExpertResidency groups them
    for (const std::uint64_t stride : strides) { ++layers_of[stride]; }
    std::vector<std::uint32_t> out;
    out.reserve(layers_of.size());
    for (const auto& [stride, layers] : layers_of) { out.push_back(layers); }
    return out;
}

std::vector<std::uint32_t> split_pool_frames(std::uint32_t frames, std::span<const std::uint32_t> pool_layers,
                                             std::span<const std::uint32_t> limits) {
    if (pool_layers.size() != limits.size()) { throw std::invalid_argument("expert pools: one limit per pool"); }
    std::vector<std::uint32_t> out(pool_layers.size());
    if (pool_layers.size() == 1) {
        out[0] = std::min(frames, limits[0]);
        return out;
    }
    // Every layer the same count: frames / layers average frames (the pools' bytes then sum to about frames x the
    // average frame).
    std::uint64_t layers = 0;
    for (const std::uint32_t n : pool_layers) { layers += n; }
    const std::uint64_t per_layer = layers != 0 ? frames / layers : 0;
    for (std::size_t p = 0; p < pool_layers.size(); ++p) {
        out[p] = static_cast<std::uint32_t>(std::min<std::uint64_t>(per_layer * pool_layers[p], limits[p]));
    }
    return out;
}

std::uint32_t backed_pool_frames(std::uint32_t frames, std::span<const std::uint32_t> pool_layers, std::uint32_t experts) {
    std::vector<std::uint32_t> limits(pool_layers.size());
    for (std::size_t p = 0; p < pool_layers.size(); ++p) { limits[p] = pool_layers[p] * experts - 1; }
    std::uint64_t backed = 0;
    for (const std::uint32_t n : split_pool_frames(frames, pool_layers, limits)) { backed += n; }
    return static_cast<std::uint32_t>(backed);
}

std::uint32_t pool_slack_frames(std::size_t pools, std::uint64_t chunk_bytes, std::uint64_t frame_bytes) noexcept {
    if (pools == 0 || frame_bytes == 0) { return 0; }
    return static_cast<std::uint32_t>(pools * chunk_bytes / frame_bytes);
}

std::uint64_t lend_capacity_bytes(std::span<const LendPoolShape> pools) noexcept {
    std::uint64_t best = 0;
    for (const LendPoolShape& pool : pools) {
        best = std::max(best, static_cast<std::uint64_t>(pool.frames - pool.frames / 4) * pool.pitch);
    }
    return best;
}

LendCapacity lend_capacity(std::span<const std::uint64_t> strides, std::uint32_t experts, std::uint32_t frames) {
    std::map<std::uint64_t, std::uint32_t> layers_of; // pitch -> its layers, as ExpertResidency groups them
    for (const std::uint64_t stride : strides) { ++layers_of[stride]; }
    const auto layers = static_cast<std::uint32_t>(strides.size());
    LendCapacity best;
    for (const auto& [pitch, count] : layers_of) {
        const std::uint32_t limit    = count * experts - 1;
        const std::uint32_t split    = layers_of.size() == 1 ? std::min(frames, limit) : std::min(frames / layers * count, limit);
        const std::uint64_t lendable = split - split / 4;
        if (lendable * pitch > best.frames * best.pitch) { best = {lendable, pitch}; }
    }
    return best;
}

VramSnapshot nominal_snapshot(VramSnapshot s, std::optional<std::uint64_t> in_use_before_load) noexcept {
    if (!in_use_before_load) { return s; }
    const std::uint64_t used = *in_use_before_load;
    s.device_free = used >= kNominalInUseBytes ? s.device_free + (used - kNominalInUseBytes)
                                               : s.device_free - std::min<std::uint64_t>(s.device_free, kNominalInUseBytes - used);
    s.has_budget    = false;
    s.display       = DisplayState::Attached;
    s.physical_used = 0;
    s.physical_free = 0;
    return s;
}

std::int64_t growth_room(const VramSnapshot& snapshot, const GrowthLimit& limit) noexcept {
    return room_before_reserve(snapshot, limit.headroom).bytes - static_cast<std::int64_t>(limit.reserve);
}

std::string short_of_room_line(std::uint32_t frames, std::uint32_t planned) {
    return "free VRAM went while the expert cache grew (another program holds memory, or Windows lowered the budget as "
           "the card filled): the expert cache starts with " + std::to_string(frames) + " of " + std::to_string(planned) +
           " frames";
}

VramControl::VramControl(const VramDemand& demand, std::uint64_t chunk_bytes, std::uint64_t usage,
                         std::uint64_t pool_bytes, double grow_delay_seconds)
    : demand_(demand), chunk_(chunk_bytes), usage_at_sizing_(usage), pool_at_sizing_(pool_bytes),
      grow_delay_(grow_delay_seconds) {
    demand_.elastic = true;
    demand_.fixed   = 0;
    if (chunk_ == 0 || demand_.frame_bytes == 0) { throw std::invalid_argument("VRAM control: empty chunks or frames"); }
}

std::uint64_t VramControl::headroom(DisplayState display) const {
    return display_headroom(display, true, demand_.headroom);
}

std::uint64_t VramControl::reserve_left(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const std::uint64_t total = internal_reserve(demand_.graphs, demand_.graph_bytes, true);
    if (!snapshot.has_budget) { return total; }
    // This process's growth since sizing that is not the pool's (the budget usage counts CUDA).
    const auto grown = static_cast<std::int64_t>(snapshot.local_usage) - static_cast<std::int64_t>(usage_at_sizing_) -
                       (static_cast<std::int64_t>(pool_bytes) - static_cast<std::int64_t>(pool_at_sizing_));
    const std::uint64_t used = grown > 0 ? static_cast<std::uint64_t>(grown) : 0;
    return used >= total ? 0 : total - used;
}

GrowthLimit VramControl::growth_limit(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    return GrowthLimit{headroom(snapshot.display), reserve_left(snapshot, pool_bytes)};
}

std::int64_t VramControl::frame_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    return growth_room(snapshot, growth_limit(snapshot, pool_bytes)) + static_cast<std::int64_t>(pool_bytes);
}

std::int64_t VramControl::offered_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const std::int64_t bytes = frame_bytes(snapshot, pool_bytes);
    if (spill_mark_ >= 0 && bytes < spill_mark_ + 2 * static_cast<std::int64_t>(chunk_)) {
        return std::min(bytes, static_cast<std::int64_t>(pool_bytes));
    }
    return bytes;
}

std::uint64_t VramControl::bytes_of(std::uint32_t frames) const {
    return bytes_for_frames_ ? bytes_for_frames_(frames) : std::uint64_t{frames} * demand_.frame_bytes;
}

std::uint32_t VramControl::frames_within(std::uint64_t bytes) const {
    if (!bytes_for_frames_) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(bytes / demand_.frame_bytes, demand_.max_frames));
    }
    // bytes_for_frames is non-decreasing: the largest count within `bytes`.
    std::uint32_t lo = 0, hi = demand_.max_frames;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo + 1) / 2;
        if (bytes_for_frames_(mid) <= bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

void VramControl::note_spill(const VramSnapshot& at, std::uint64_t pool_bytes) {
    spill_mark_ = std::max<std::int64_t>(0, frame_bytes(at, pool_bytes));
}

std::uint32_t VramControl::target(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const std::int64_t bytes = offered_bytes(snapshot, pool_bytes);
    if (bytes <= 0) { return 0; }
    // Whole chunks: the pool maps and releases in chunks.
    const std::uint64_t chunks = static_cast<std::uint64_t>(bytes) / chunk_;
    return frames_within(chunks * chunk_);
}

VramControl::Decision VramControl::decide(const VramSnapshot& snapshot, std::uint64_t pool_bytes, std::uint32_t frames,
                                          double now_seconds, bool idle) {
    Decision out;
    out.frames = frames;
    const std::uint64_t headroom_bytes = headroom(snapshot.display);
    out.pressure = snapshot.device_free < headroom_bytes / 2 ||
                   (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
    const std::int64_t bytes = frame_bytes(snapshot, pool_bytes);
    if (spill_mark_ >= 0 && bytes >= spill_mark_ + 2 * static_cast<std::int64_t>(chunk_)) { spill_mark_ = -1; }
    if (out.pressure) {
        grow_since_ = -1.0;
        // One chunk below the target, so the next reading does not shrink again.
        const std::int64_t chunks = bytes > 0 ? bytes / static_cast<std::int64_t>(chunk_) - 1 : 0;
        const std::uint64_t keep  = chunks > 0 ? static_cast<std::uint64_t>(chunks) * chunk_ : 0;
        const std::uint32_t shrunk = frames_within(keep);
        if (shrunk < frames) {
            out.frames = shrunk;
            out.shrink = true;
        }
        return out;
    }
    // The frames the pool's mapped bytes hold evenly: `frames` itself when they are even; after a grow that stopped
    // part way the pools hold uneven shares and the count over- or under-states the bytes (GitHub #92: 11,415 frames
    // in 17,792 MiB, 19,060 MiB at the average frame). Without exact sizing, `frames` as before.
    const std::uint32_t held = bytes_for_frames_ ? frames_within(pool_bytes) : frames;
    const std::uint32_t goal = target(snapshot, pool_bytes);
    if (goal <= held || bytes_of(goal) < pool_bytes + 2 * chunk_) {
        grow_since_ = -1.0;
        return out;
    }
    if (grow_since_ < 0.0) { grow_since_ = now_seconds; }
    if (now_seconds - grow_since_ < grow_delay_) { return out; }
    // During rounds at most four chunks' worth of frames a boundary, counted on the frames the pool holds: a pool whose
    // layers hold uneven shares maps fewer bytes than frames x frame_bytes, so a cap on its bytes divided by the average
    // frame never rose above `frames` and the pool never grew until the engine went idle (GitHub #92).
    std::uint64_t grown = goal;
    if (!idle) {
        grown = std::min<std::uint64_t>(grown, std::uint64_t{held} + std::max<std::uint64_t>(1, 4 * chunk_ / demand_.frame_bytes));
    }
    // An uneven pool's even count can sit at or below `frames`: the resize then evens the pools at more bytes, so a
    // grow is flagged by `grow`, not by a larger count.
    out.frames = static_cast<std::uint32_t>(grown);
    // The timer keeps running until the pool reaches the target, so the engine's boundaries and the
    // monitor's readings see the same decision.
    out.grow = true;
    return out;
}

std::string VramSizing::describe() const {
    const auto mib = [](std::uint64_t bytes) { return static_cast<unsigned long long>(bytes / kLedgerMiB); };
    const char* display = snapshot.display == DisplayState::Headless   ? "no display"
                          : snapshot.display == DisplayState::Attached ? "display attached"
                                                                       : "display unknown (treated as attached)";
    char budget[96] = "";
    if (snapshot.has_budget) {
        std::snprintf(budget, sizeof(budget), "; OS budget %llu MiB, used %llu", mib(snapshot.local_budget),
                      mib(snapshot.local_usage));
    }
    char physical[96] = "";
    if (snapshot.physical_used != 0 || snapshot.physical_free != 0) {
        std::snprintf(physical, sizeof(physical), "; every process uses %llu MiB, %llu free (NVML)",
                      mib(snapshot.physical_used), mib(snapshot.physical_free));
    }
    char line[640];
    std::snprintf(line, sizeof(line),
                  "VRAM sizing: free %llu of %llu MiB; %s%s%s; to allocate %llu; reserve %llu (%u graphs); headroom "
                  "%llu (%s) -> expert frames %u (%.2f GiB)%s%s",
                  mib(snapshot.device_free), mib(snapshot.device_total), display, budget, physical, mib(demand.fixed),
                  mib(reserve), demand.graphs, mib(headroom), demand.headroom ? "set" : "auto", frames,
                  gib(static_cast<std::uint64_t>(frames) * demand.frame_bytes),
                  budget_limited ? ", limited by the OS budget" : "",
                  frame_bytes < 0 ? "; the fixed allocations do not fit" : "");
    return line;
}

} // namespace infernix::runtime::expert_offload
