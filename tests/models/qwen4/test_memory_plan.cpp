// The Qwen3.8-Flash-Next startup memory plans (design §19.3.7). RT1, the RAM ledger: the experts
// take what the reserve and every planned allocation leave, full mode needs the banks plus the
// margin, the commit limit and the OS's pin bound limit the experts like physical memory, and the
// reserve is applied once. RT7, the VRAM sizing: the display headroom by display state, the OS budget without
// stacking the headroom on it, the graph reserve, fixed allocations that do not fit, the frame
// clamp, and the spill test with noisy free-memory readings. RT9, the runtime law of the elastic
// pool: shrink on low free memory or an exceeded budget, hysteresis, the grow delay and per-boundary
// cap, display hot-plug, and the reserve spent by Infernix's own later allocations. The exclusive RAM
// layout's tier for one record size (the Qwen3.5-122B-A10B's, plan_exclusive_tier): the shadows cover the
// loan, a sixteenth of the frames and the KV growth, the seeds never take the frames they cover, and RAM holds
// every other expert.

#include "core/gpu_steps.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/expert_offload/ram_monitor.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <functional>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace infernix;
using namespace infernix::runtime::expert_offload;

namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

// This machine's model: 64,801 MiB of banks, the 1.18 GiB embedding.
HostMemoryDemand flash_next() {
    HostMemoryDemand d;
    d.reserve      = 2 * kGiB;
    d.expert_banks = 64'801 * kMiB;
    d.other_pinned = 1'212'825'600; // 248,320 x 2,560 BF16
    d.later_pinned = 256 * kMiB;
    d.pageable     = 160 * kMiB;
    d.load_staging = 264 * kMiB;
    return d;
}

HostMemorySnapshot snapshot(std::uint64_t available, std::uint64_t commit) {
    HostMemorySnapshot s;
    s.total_physical     = 96 * kGiB;
    s.available_physical = available;
    s.available_commit   = commit;
    return s;
}

std::uint64_t need_for_full(const HostMemoryDemand& d) {
    const HostMemoryLedger probe = plan_host_memory(snapshot(0, 0), d);
    return d.reserve + probe.planned + probe.full_need;
}

void test_full_mode_boundary() {
    const HostMemoryDemand d = flash_next();
    const std::uint64_t need = need_for_full(d);
    const HostMemoryLedger at = plan_host_memory(snapshot(need, 200 * kGiB), d);
    require(at.placement == ExpertPlacement::Full && at.expert_ram == at.full_need,
            "exactly enough RAM gives full mode with every expert");
    const HostMemoryLedger below = plan_host_memory(snapshot(need - 1, 200 * kGiB), d);
    require(below.placement == ExpertPlacement::Tier && below.expert_ram == at.full_need - 1 && !below.commit_limited,
            "one byte less leaves the experts one byte short of full mode");
    // The margin and the lock overhead are part of the need.
    require(at.full_need > d.expert_banks + d.full_margin, "the banks' lock overhead is counted");
    require(at.full_need - d.full_margin - d.expert_banks ==
                (d.expert_banks * 25 + 9'999) / 10'000,
            "lock overhead is 0.25 % of the banks, rounded up");
    // Today's machine: 95.8 GiB with ~78 GiB available holds every expert at the 2 GiB default,
    // but not at the old 8 GiB reserve plus the margin.
    require(plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), d).placement == ExpertPlacement::Full,
            "78 GiB available runs in full mode");
    HostMemoryDemand old = d;
    old.reserve          = 12 * kGiB;
    require(plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), old).placement == ExpertPlacement::Tier,
            "a 12 GiB reserve does not fit beside every expert");
}

void test_reserve_applied_once() {
    HostMemoryDemand d = flash_next();
    const std::uint64_t available = 50 * kGiB;
    const HostMemoryLedger a      = plan_host_memory(snapshot(available, 200 * kGiB), d);
    d.reserve += 3 * kGiB;
    const HostMemoryLedger b = plan_host_memory(snapshot(available, 200 * kGiB), d);
    require(a.expert_ram - b.expert_ram == 3 * kGiB, "raising the reserve by 3 GiB takes 3 GiB from the experts");
    require(a.expert_ram == available - flash_next().reserve - a.planned, "the experts take exactly what is left");
}

void test_planned_terms() {
    HostMemoryDemand d = flash_next();
    const HostMemoryLedger base = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    d.later_pinned += kGiB;
    const HostMemoryLedger more_pins = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(base.expert_ram - more_pins.expert_ram == kGiB + (kGiB * 25 + 9'999) / 10'000,
            "a later pin costs its bytes plus its lock overhead");
    d = flash_next();
    d.prefix_cache += kGiB;
    const HostMemoryLedger prefix_tier = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(prefix_tier.expert_ram == more_pins.expert_ram, "the prefix cache's Host tier is a pin like any other");
    d                   = flash_next();
    d.pageable += kGiB;
    const HostMemoryLedger more_cache = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(base.expert_ram - more_cache.expert_ram == kGiB, "a pageable cache costs its bytes, no lock overhead");
}

void test_commit_limit() {
    const HostMemoryDemand d = flash_next();
    const std::uint64_t need = need_for_full(d);
    // Plenty of physical memory, a small page file.
    const HostMemoryLedger small_commit = plan_host_memory(snapshot(need + 10 * kGiB, need - 5 * kGiB), d);
    require(small_commit.placement == ExpertPlacement::Tier && small_commit.commit_limited &&
                small_commit.expert_ram + 5 * kGiB == small_commit.full_need,
            "the commit limit bounds the experts and is reported");
    const HostMemoryLedger enough = plan_host_memory(snapshot(need + 10 * kGiB, need + kGiB), d);
    require(enough.placement == ExpertPlacement::Full && !enough.commit_limited, "enough commit leaves full mode");
}

void test_starved_and_describe() {
    const HostMemoryDemand d     = flash_next();
    const HostMemoryLedger empty = plan_host_memory(snapshot(kGiB, kGiB), d);
    require(empty.expert_ram == 0 && empty.placement == ExpertPlacement::Tier, "no room leaves no expert RAM");
    const std::string line = plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), d).describe();
    require(line.find("RAM ledger: available 78.00 GiB") == 0 && line.find("reserve 2.00") != std::string::npos &&
                line.find("full mode") != std::string::npos,
            "the ledger line names the inputs and the outcome: " + line);
    require(empty.describe().find("SSD tier") != std::string::npos, "a short ledger names the SSD tier");
}

// --expert-ram-mib: a cap below what the ledger leaves selects the SSD tier with exactly the cap; a
// cap at or above the full need changes nothing; a cap the ledger cannot give is flagged.
void test_expert_cap() {
    HostMemoryDemand d       = flash_next();
    const std::uint64_t need = need_for_full(d);
    d.expert_cap             = 32 * kGiB;
    const HostMemoryLedger capped = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(capped.placement == ExpertPlacement::Tier && capped.expert_ram == 32 * kGiB && capped.capped &&
                !capped.cap_too_large && capped.describe().find("capped by --expert-ram-mib") != std::string::npos &&
                capped.summary().find("read from the model files") != std::string::npos,
            "a 32 GiB cap on a full-mode machine gives the SSD tier with 32 GiB");
    // The exclusive layout's own cap: nobody passed --expert-ram-mib, and no expert is read from the model files.
    d.exclusive_cap = true;
    const HostMemoryLedger shared = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(shared.expert_ram == 32 * kGiB && shared.summary().find("the experts VRAM does not hold") != std::string::npos &&
                shared.summary().find("--expert-ram-mib") == std::string::npos &&
                shared.summary().find("model files") == std::string::npos &&
                shared.describe().find("--expert-ram-mib") == std::string::npos,
            "the exclusive layout's share is named as such: " + shared.summary());
    d.exclusive_cap = false;
    d.expert_cap = 100 * kGiB;
    const HostMemoryLedger above = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(above.placement == ExpertPlacement::Full && !above.capped && !above.cap_too_large,
            "a cap above the full need leaves full mode");
    d.expert_cap = 40 * kGiB;
    const HostMemoryLedger short_room = plan_host_memory(snapshot(30 * kGiB, 200 * kGiB), d);
    require(short_room.cap_too_large && short_room.placement == ExpertPlacement::Tier,
            "a cap larger than the ledger leaves is flagged");
}

// The automatic Host tier beside the exclusive layout's own cap (runtime::plan_auto_host_tier). The cap is tested
// before the tier exists and the tier takes at least 1 GiB: with less than that left beside the cap, the plan with
// the tier flags the cap (which a start reported as a refused --expert-ram-mib), so the layout must give way there
// and nowhere else. Free RAM just above the band, inside it and below it (the cap not fitting at all).
void test_auto_tier_beside_cap() {
    HostMemoryDemand d        = flash_next();
    d.expert_cap              = 32 * kGiB;
    const std::uint64_t fixed = d.reserve + plan_host_memory(snapshot(0, 0), d).planned; // without a tier
    const auto with_tier      = [&](std::uint64_t available, std::uint64_t tier) {
        HostMemoryDemand planned = d;
        planned.prefix_cache     = tier;
        return plan_host_memory(snapshot(available, 200 * kGiB), planned);
    };

    // 3 GiB beside the cap: the tier takes them less its lock overhead, in 256 MiB steps, and the cap holds.
    const std::uint64_t above       = fixed + 32 * kGiB + 3 * kGiB;
    const runtime::AutoHostTier roomy = runtime::plan_auto_host_tier(snapshot(above, 200 * kGiB), d);
    require(roomy.keeps_cap && roomy.bytes == 2816 * kMiB,
            "3 GiB beside the cap give a 2,816 MiB tier and keep the cap");
    require(!with_tier(above, roomy.bytes).cap_too_large, "the plan with that tier holds the cap");

    // 512 MiB beside the cap: the cap fits alone, the 1 GiB least tier does not fit beside it.
    const std::uint64_t inside = fixed + 32 * kGiB + 512 * kMiB;
    require(!with_tier(inside, 0).cap_too_large, "inside the band the cap fits before the tier");
    require(with_tier(inside, runtime::kMinAutoHostContextBytes).cap_too_large,
            "inside the band the least tier no longer leaves the cap its room");
    const runtime::AutoHostTier band = runtime::plan_auto_host_tier(snapshot(inside, 200 * kGiB), d);
    require(!band.keeps_cap && band.bytes == runtime::kMinAutoHostContextBytes,
            "inside the band the layout gives way and the tier is the least one");
    HostMemoryDemand plain = d;
    plain.expert_cap.reset();
    plain.prefix_cache = band.bytes;
    const HostMemoryLedger fallback = plan_host_memory(snapshot(inside, 200 * kGiB), plain);
    require(!fallback.cap_too_large && fallback.placement == ExpertPlacement::Tier && fallback.expert_ram > 31 * kGiB,
            "the fallback plan starts: the SSD tier with what the Host tier leaves");

    // Below the band the cap does not fit even alone: the same fallback.
    const runtime::AutoHostTier below =
        runtime::plan_auto_host_tier(snapshot(fixed + 32 * kGiB - 512 * kMiB, 200 * kGiB), d);
    require(!below.keeps_cap && below.bytes == runtime::kMinAutoHostContextBytes,
            "below the band the layout gives way");

    // The edge: exactly the least tier with its lock overhead beside the cap keeps it.
    const std::uint64_t edge = fixed + 32 * kGiB + kGiB + 64 * kMiB;
    require(runtime::plan_auto_host_tier(snapshot(edge, 200 * kGiB), d).keeps_cap, "just above the band the cap stays");

    // Without a cap there is nothing to give way.
    require(runtime::plan_auto_host_tier(snapshot(inside, 200 * kGiB), plain).keeps_cap,
            "a plan without a cap keeps none");
}

// A fixed prefix cache is set aside before the experts: where it is why they do not all fit, the start names the largest one that
// keeps them in RAM (IC-204), and nowhere else.
void test_fixed_prefix_cache_beside_experts() {
    HostMemoryDemand d       = flash_next();
    d.expert_cap.reset();
    d.expert_pin_cap.reset();
    d.pin_room.reset();
    d.prefix_cache           = 0;
    const std::uint64_t need = d.reserve + plan_host_memory(snapshot(0, 0), d).planned + plan_host_memory(snapshot(0, 0), d).full_need;
    const auto largest       = [&](std::uint64_t available, std::uint64_t tier) {
        HostMemoryDemand fixed = d;
        fixed.prefix_cache     = tier;
        return runtime::host_context_beside_experts(snapshot(available, 300 * kGiB), fixed);
    };
    const auto placed = [&](std::uint64_t available, std::uint64_t tier) {
        HostMemoryDemand fixed = d;
        fixed.prefix_cache     = tier;
        return plan_host_memory(snapshot(available, 300 * kGiB), fixed).placement;
    };
    // 20 GiB beside the experts, 30 asked: the answer keeps them, 256 MiB more would not.
    const auto fits = largest(need + 20 * kGiB, 30 * kGiB);
    require(placed(need + 20 * kGiB, 30 * kGiB) == ExpertPlacement::Tier && fits.has_value(), "a prefix cache that displaces experts was not named");
    require(placed(need + 20 * kGiB, *fits) == ExpertPlacement::Full && placed(need + 20 * kGiB, *fits + 256 * kMiB) == ExpertPlacement::Tier,
            "the size named is not the largest that keeps every expert");
    require(!largest(need + 20 * kGiB, 10 * kGiB), "a prefix cache with room beside the experts was named");
    require(!largest(need - 5 * kGiB, 30 * kGiB) && !largest(need + 512 * kMiB, 30 * kGiB) && !largest(need + 20 * kGiB, 0),
            "a prefix cache was blamed where the experts do not fit without it, or beside the least one");
    // The room Windows leaves for page-locking counts as RAM does.
    d.pin_room        = d.expert_banks + d.other_pinned + d.later_pinned + 12 * kGiB;
    const auto pinned = largest(need + 40 * kGiB, 30 * kGiB);
    require(pinned && *pinned < 12 * kGiB && placed(need + 40 * kGiB, *pinned) == ExpertPlacement::Full, "the page-lock room was left out");
}

// RX-457: the automatic Host tier beside weights that stay in VRAM and pin RAM (Inkling 2's vision tower offload). The
// weights' pins are charged once: a plan reads RAM before the load and charges them; a start reads it after, where the
// available RAM, the commit left and the process's page-lock use already hold them, so charging them again took the
// weights from the tier twice. The same machine before and after the load must size the same tier (to a 256 MiB
// step: the lock overhead of the charged pins is not in a reading), bound by RAM, by the commit limit or by the
// page-lock room, and the double-charged demand must be visibly smaller (a test that cannot tell them apart is void).
void test_resident_weights_host_tier() {
    EngineOptions options;
    options.ram_free_bytes = 2 * kGiB;
    const auto tier_of = [&](std::uint64_t pinned, bool loaded, std::uint64_t available, std::uint64_t commit,
                             std::uint64_t shared_system) {
        VramSnapshot vram;
        vram.shared_system  = shared_system;
        // This process's page-lock use: the weights' pins once they are taken.
        vram.nonlocal_usage = loaded ? pinned : 0;
        const HostMemoryDemand demand = runtime::resident_weights_ram_demand(options, pinned, loaded, vram);
        const std::uint64_t reading   = loaded ? available - pinned : available; // RAM the pins have already taken
        const std::uint64_t committed = loaded ? commit - pinned : commit;
        return runtime::auto_host_context_bytes(plan_host_memory(snapshot(reading, committed), demand));
    };
    const auto charged_twice = [&](std::uint64_t pinned, std::uint64_t available, std::uint64_t commit,
                                   std::uint64_t shared_system) {
        VramSnapshot vram;
        vram.shared_system  = shared_system;
        vram.nonlocal_usage = pinned;
        const HostMemoryDemand demand = runtime::expert_ram_demand(options, {.other_pinned = pinned}, 0, vram);
        return runtime::auto_host_context_bytes(plan_host_memory(snapshot(available - pinned, commit - pinned), demand));
    };
    const auto near = [](std::uint64_t a, std::uint64_t b) { return (a > b ? a - b : b - a) <= 256 * kMiB; };
    constexpr std::uint64_t kWeights = 2 * kGiB;

    // (available RAM, commit left, shared system memory, name): physical-bound, commit-bound, pin-room-bound.
    struct Bound {
        std::uint64_t available, commit, shared;
        const char* name;
    };
    for (const Bound& bound : {Bound{40 * kGiB, 200 * kGiB, 0, "physical RAM"},
                               Bound{100 * kGiB, 30 * kGiB, 0, "the commit limit"},
                               Bound{100 * kGiB, 200 * kGiB, 16 * kGiB, "the page-lock room"}}) {
        const std::uint64_t plan  = tier_of(kWeights, false, bound.available, bound.commit, bound.shared);
        const std::uint64_t start = tier_of(kWeights, true, bound.available, bound.commit, bound.shared);
        require(near(plan, start), std::string("a start after the load sizes the plan's tier when bound by ") +
                                       bound.name + ": plan " + std::to_string(plan >> 20) + " MiB, start " +
                                       std::to_string(start >> 20) + " MiB");
        const std::uint64_t twice = charged_twice(kWeights, bound.available, bound.commit, bound.shared);
        require(plan >= twice + kWeights - 256 * kMiB && start > twice,
                std::string("charging the weights again must shrink the tier by about their size when bound by ") +
                    bound.name + ": once " + std::to_string(start >> 20) + " MiB, twice " + std::to_string(twice >> 20) +
                    " MiB");
    }
    // No pinned weights: nothing to charge, either way.
    require(tier_of(0, false, 40 * kGiB, 200 * kGiB, 0) == tier_of(0, true, 40 * kGiB, 200 * kGiB, 0),
            "zero pinned weights change the tier");
}

// The page-locking limit (Windows: the GPU's shared system memory): the other pins draw on it first,
// the experts pin what is left, and the rest of their RAM stays unpinned; it never shrinks the RAM
// the experts get. Without a known limit nothing changes.
void test_pin_room() {
    HostMemoryDemand d       = flash_next();
    d.prefix_cache           = 4 * kGiB;
    const std::uint64_t need = need_for_full(d);
    const HostMemoryLedger unlimited = plan_host_memory(snapshot(need, 200 * kGiB), d);
    require(unlimited.placement == ExpertPlacement::Full && !unlimited.pin_limited && unlimited.expert_pageable == 0,
            "no pin limit: full mode as before");
    // Half a GiB short of the full need: the records alone would fit (the margin does not), so the summary names the
    // full need instead of more of the records fitting than there are ("63.5 of the experts' 63.3 GiB", 2026-11-20).
    const HostMemoryLedger margin_short = plan_host_memory(snapshot(need - kGiB / 2, 200 * kGiB), d);
    require(margin_short.placement == ExpertPlacement::Tier && margin_short.expert_ram >= d.expert_banks &&
                margin_short.summary().find("short of the") != std::string::npos &&
                margin_short.summary().find("of the experts'") == std::string::npos,
            "a RAM plan past the records but short of the margin names the full need: " + margin_short.summary());
    // A 96 GB machine whose limit is half of RAM (47.9 GiB, 1 GiB margin): every expert fits in RAM
    // but not in the pin room, so the SSD tier holds all of them, part unpinned.
    const std::uint64_t pins = plan_host_memory(snapshot(need, 200 * kGiB), d).planned; // unchanged by the room
    d.pin_room = 47 * kGiB;
    const HostMemoryLedger half = plan_host_memory(snapshot(need, 200 * kGiB), d);
    const std::uint64_t other =
        d.other_pinned + d.later_pinned + d.prefix_cache +
        ((d.other_pinned + d.later_pinned + d.prefix_cache) * 25 + 9'999) / 10'000;
    require(half.placement == ExpertPlacement::Tier && half.pin_limited && !half.pin_capped &&
                half.expert_ram == unlimited.expert_ram && half.expert_pinned == 47 * kGiB - other &&
                half.expert_pinned + half.expert_pageable == half.expert_ram && half.planned == pins,
            "a pin room below the banks splits the full need into pinned and unpinned RAM");
    require(half.summary().find("every expert fits in RAM") != std::string::npos &&
                half.summary().find("page-locked for the GPU") != std::string::npos,
            "the summary names the split: " + half.summary());
    require(half.describe().find("pin room 47.00") != std::string::npos &&
                half.describe().find("limited by the pin room") != std::string::npos,
            "the ledger line names the pin room: " + half.describe());
    // The 64 GB machine of the report: 52.7 GiB available, a limit of half of RAM. The RAM the
    // experts get does not change; the pinned part is what the room leaves.
    HostMemoryDemand small = d;
    small.pin_room         = 31 * kGiB;
    HostMemoryDemand open  = small;
    open.pin_room.reset();
    const HostMemoryLedger report = plan_host_memory(snapshot(52 * kGiB + 700 * kMiB, 60 * kGiB), small);
    const HostMemoryLedger before = plan_host_memory(snapshot(52 * kGiB + 700 * kMiB, 60 * kGiB), open);
    require(report.placement == ExpertPlacement::Tier && report.expert_ram == before.expert_ram &&
                report.expert_pinned == 31 * kGiB - other && report.expert_pageable == report.expert_ram - report.expert_pinned,
            "a small pin room moves expert RAM from pinned to unpinned, never from RAM to the SSD");
    // A room the other pins take whole leaves no pinned expert RAM (the tier then refuses to start).
    small.pin_room = 2 * kGiB;
    require(plan_host_memory(snapshot(52 * kGiB, 60 * kGiB), small).expert_pinned == 0,
            "the other pins come first");
    // A RAM-bound tier inside the room is not pin limited.
    small.pin_room = 60 * kGiB;
    const HostMemoryLedger ram_bound = plan_host_memory(snapshot(40 * kGiB, 60 * kGiB), small);
    require(ram_bound.placement == ExpertPlacement::Tier && !ram_bound.pin_limited && ram_bound.expert_pageable == 0,
            "a tier bounded by RAM pins all of its expert RAM");
    // --expert-pin-mib caps the pinned part below the room, and says so.
    HostMemoryDemand capped = flash_next();
    capped.expert_pin_cap   = 20 * kGiB;
    const HostMemoryLedger pin_cap = plan_host_memory(snapshot(need_for_full(capped), 200 * kGiB), capped);
    require(pin_cap.placement == ExpertPlacement::Tier && pin_cap.pin_capped && pin_cap.expert_pinned == 20 * kGiB &&
                pin_cap.summary().find("--expert-pin-mib") != std::string::npos,
            "--expert-pin-mib caps the pinned part");
    // The room from a VRAM snapshot: shared size less usage less the margin; unknown without DXGI.
    VramSnapshot vram;
    require(!pin_room(vram).has_value(), "no shared size: no pin limit");
    vram.shared_system  = 48 * kGiB;
    vram.nonlocal_usage = 3 * kGiB;
    require(pin_room(vram) == 48 * kGiB - 3 * kGiB - kPageLockMarginBytes, "pin room = shared - usage - margin");
}

// ---------------------------------------------------------------- RT7

constexpr std::uint64_t kRecord = 2'764'800; // one nvfp4_expert_rg16_v1 record of this model

VramSnapshot card(std::uint64_t free, DisplayState display) {
    VramSnapshot s;
    s.device_free  = free;
    s.device_total = 32'607 * kMiB;
    s.display      = display;
    s.outputs      = display == DisplayState::Attached ? 1 : display == DisplayState::Headless ? 0 : -1;
    return s;
}

VramDemand demand(std::uint64_t fixed, std::uint32_t graphs) {
    VramDemand d;
    d.graphs      = graphs;
    d.fixed       = fixed;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    return d;
}

// Last: the trace stays on for the process.
void test_step_trace_reserve() {
    const std::uint64_t without = internal_reserve(40, VramDemand{}.graph_bytes, false);
    gpu_steps::enable();
    require(internal_reserve(40, VramDemand{}.graph_bytes, false) > without,
            "--gpu-step-trace: a fixed pool keeps room for the graphs' notes");
}

void test_display_headroom() {
    require(display_headroom(DisplayState::Headless, false, std::nullopt) == 256 * kMiB, "headless: 256 MiB");
    require(display_headroom(DisplayState::Attached, false, std::nullopt) == 1024 * kMiB,
            "a display with a fixed pool: 1 GiB");
    require(display_headroom(DisplayState::Attached, true, std::nullopt) == 512 * kMiB,
            "a display with an elastic pool: 512 MiB");
    require(display_headroom(DisplayState::Unknown, false, std::nullopt) == 1024 * kMiB,
            "an unknown display counts as attached");
    require(display_headroom(DisplayState::Attached, false, 0) == 0 &&
                display_headroom(DisplayState::Headless, false, 3 * kGiB) == 3 * kGiB,
            "a requested headroom wins in every state");
}

void test_internal_reserve() {
    require(internal_reserve(1, graph_executable_bytes(), false) == 256 * kMiB, "a fixed pool, few graphs: the 256 MiB floor");
    require(internal_reserve(40, graph_executable_bytes(), false) == 128 * kMiB + 160 * kMiB,
            "a fixed pool reserves for every graph");
    require(internal_reserve(1, graph_executable_bytes(), true) == 128 * kMiB &&
                internal_reserve(320, graph_executable_bytes(), true) == 128 * kMiB,
            "an elastic pool reserves 128 MiB at any graph count (its shrinks absorb the executables)");
}

void test_sizing() {
    // Headless, no OS budget: frames take free - fixed - headroom - reserve.
    const std::uint64_t free  = 28 * kGiB;
    const std::uint64_t fixed = 3 * kGiB;
    const VramSizing headless = size_expert_frames(card(free, DisplayState::Headless), demand(fixed, 20));
    const std::int64_t expect = static_cast<std::int64_t>(free - fixed - 256 * kMiB - 256 * kMiB);
    require(headless.frame_bytes == expect && headless.frames == static_cast<std::uint32_t>(expect / kRecord) &&
                !headless.budget_limited,
            "headless sizing");
    const VramSizing attached = size_expert_frames(card(free, DisplayState::Attached), demand(fixed, 20));
    require(attached.frame_bytes == expect - static_cast<std::int64_t>(768 * kMiB),
            "a display takes 768 MiB more with a fixed pool");
    // An elastic pool reserves 128 MiB however many executables the Program may instantiate; a fixed
    // pool reserves for every one.
    VramDemand many = demand(fixed, 320);
    many.elastic    = true;
    require(size_expert_frames(card(free, DisplayState::Headless), many).reserve == 128 * kMiB,
            "an elastic pool: 128 MiB");
    many.elastic = false;
    require(size_expert_frames(card(free, DisplayState::Headless), many).reserve == 128 * kMiB + 320 * 4 * kMiB,
            "a fixed pool: the reserve covers every executable");

    // An OS budget below free memory bounds the frames with its 64 MiB margin only: the display
    // headroom is not stacked on top of it.
    VramSnapshot budgeted = card(free, DisplayState::Attached);
    budgeted.has_budget   = true;
    budgeted.local_budget = 26 * kGiB;
    budgeted.local_usage  = 0;
    const VramSizing low  = size_expert_frames(budgeted, demand(fixed, 20));
    require(low.budget_limited &&
                low.frame_bytes == static_cast<std::int64_t>(26 * kGiB - fixed - 64 * kMiB - 256 * kMiB),
            "the budget's bound: B - fixed - 64 MiB - reserve");
    budgeted.local_budget = 30 * kGiB; // above F - headroom: the free-memory bound applies
    const VramSizing high = size_expert_frames(budgeted, demand(fixed, 20));
    require(!high.budget_limited && high.frame_bytes == attached.frame_bytes, "a roomy budget changes nothing");
    budgeted.local_budget = 27 * kGiB;
    budgeted.local_usage  = 2 * kGiB; // usage counts against the budget
    require(size_expert_frames(budgeted, demand(fixed, 20)).frame_bytes ==
                static_cast<std::int64_t>(25 * kGiB - fixed - 64 * kMiB - 256 * kMiB),
            "the budget's bound subtracts this process's usage");

    // The fixed allocations do not fit: negative bytes, no frames, and the line says so.
    const VramSizing over = size_expert_frames(card(2 * kGiB, DisplayState::Headless), demand(fixed, 20));
    require(over.frame_bytes < 0 && over.frames == 0, "an overflow leaves no frames");
    require(over.describe().find("the fixed allocations do not fit") != std::string::npos,
            "an overflow is named: " + over.describe());

    // Every expert fits: the frames stop at max_frames.
    VramDemand all = demand(0, 1);
    all.max_frames = 100;
    require(size_expert_frames(card(free, DisplayState::Headless), all).frames == 100, "frames clamp to max_frames");

    VramDemand set   = demand(fixed, 20);
    set.headroom     = 0;
    const auto line  = size_expert_frames(card(free, DisplayState::Attached), set).describe();
    require(line.find("headroom 0 (set)") != std::string::npos && line.find("display attached") != std::string::npos,
            "the sizing line names the headroom's source and the display: " + line);
}

// Free device memory per query, and optionally this process's shared system memory use (a source
// with an adapter: Windows, WSL2) in step with it.
class ScriptedSource final : public VramBudgetSource {
public:
    explicit ScriptedSource(std::deque<std::uint64_t> readings, std::deque<std::uint64_t> nonlocal = {})
        : readings_(std::move(readings)), nonlocal_(std::move(nonlocal)) {}
    VramSnapshot query() override {
        VramSnapshot s;
        s.device_free = readings_.front();
        if (readings_.size() > 1) { readings_.pop_front(); }
        if (!nonlocal_.empty()) {
            s.shared_system  = 76 * kGiB;
            s.nonlocal_usage = nonlocal_.front();
            if (nonlocal_.size() > 1) { nonlocal_.pop_front(); }
        }
        return s;
    }

private:
    std::deque<std::uint64_t> readings_;
    std::deque<std::uint64_t> nonlocal_;
};

// Whole snapshots per query, as a Windows source reads them: free memory is the OS budget less this
// process's LOCAL use, beside its shared-system (NON_LOCAL) use.
class SnapshotSource final : public VramBudgetSource {
public:
    explicit SnapshotSource(std::deque<VramSnapshot> readings) : readings_(std::move(readings)) {}
    VramSnapshot query() override {
        VramSnapshot s = readings_.front();
        if (readings_.size() > 1) { readings_.pop_front(); }
        return s;
    }

private:
    std::deque<VramSnapshot> readings_;
};

VramSnapshot windows_reading(std::uint64_t budget, std::uint64_t local, std::uint64_t nonlocal,
                             std::uint64_t physical_free = 0) {
    VramSnapshot s;
    s.has_budget      = true;
    s.has_local_usage = true;
    s.local_budget    = budget;
    s.local_usage     = local;
    s.device_free     = budget > local ? budget - local : 0;
    s.shared_system   = 76 * kGiB;
    s.nonlocal_usage  = nonlocal;
    s.physical_free   = physical_free;
    return s;
}

// SpillGuard::end(bytes), a device-only step (the expert frames' chunks, the KV room probe): where the source reads
// this process's LOCAL use, a spill is that use's rise short of the step.
void test_device_step_spill() {
    const std::uint64_t n = 64 * kMiB, budget = 30 * kGiB, local = 20 * kGiB, nonlocal = 900 * kMiB;
    {
        // Issue #68's shape: the OS raised the budget during the step, so free memory did not drop at all, but the
        // chunk is in device memory (LOCAL use rose by it). The free-memory drop read the whole chunk as spilled.
        const auto before = windows_reading(budget, local, nonlocal);
        const auto after  = windows_reading(budget + n, local + n, nonlocal);
        require(after.device_free == before.device_free, "the scripted budget rise hides the chunk from free memory");
        require(spill_shortfall(before.device_free, after.device_free, n) == n, "the free drop reads a spill");
        SnapshotSource source({before, after, after});
        SpillGuard guard(source);
        guard.begin();
        require(guard.end(n) == 0, "a budget the OS raised during the step is not a spill");
    }
    {
        // A real sysmem fallback: LOCAL use flat, NON_LOCAL use up by the chunk.
        SnapshotSource source({windows_reading(budget, local, nonlocal), windows_reading(budget, local, nonlocal + n),
                               windows_reading(budget, local, nonlocal + n)});
        SpillGuard guard(source);
        guard.begin();
        require(guard.end(n) == n, "a chunk placed in system memory is a spill");
        // Half of an earlier allocation of this process evicted to make room for the chunk: also a spill.
        SnapshotSource evicted({windows_reading(budget, local, nonlocal),
                                windows_reading(budget, local + n - 48 * kMiB, nonlocal + 48 * kMiB),
                                windows_reading(budget, local + n - 48 * kMiB, nonlocal + 48 * kMiB)});
        SpillGuard by_eviction(evicted);
        by_eviction.begin();
        require(by_eviction.end(n) == 48 * kMiB, "this process's memory moved to system memory by the step is a spill");
    }
    {
        // Past the OS budget the free figure clamps at 0, so a resident chunk's free drop reads short (RTX 5090,
        // 2026-11-19: 10 of 494 pieces); LOCAL use rose by it.
        SnapshotSource clamped({windows_reading(budget, budget + 40 * kMiB, nonlocal),
                                windows_reading(budget, budget + 40 * kMiB + n, nonlocal)});
        SpillGuard past(clamped);
        past.begin();
        require(past.end(n) == 0, "a resident chunk past the budget is not a spill");
        // Another thread page-locked 1 GiB during the step while the chunk went to device memory.
        SnapshotSource pinned({windows_reading(budget, local, nonlocal), windows_reading(budget, local + n, nonlocal + kGiB),
                               windows_reading(budget, local + n, nonlocal + kGiB)});
        SpillGuard by_pins(pinned);
        by_pins.begin();
        require(by_pins.end(n) == 0, "a page-lock beside a resident step is not a spill");
    }
    {
        // A spill on the first reading only is re-read.
        SnapshotSource transient({windows_reading(budget, local, nonlocal), windows_reading(budget, local, nonlocal + n),
                                  windows_reading(budget, local + n, nonlocal)});
        SpillGuard guard(transient);
        guard.begin();
        require(guard.end(n) == 0, "a second reading clears a transient spill");
    }
    {
        // LOCAL use readable without the shared-system reading (a WSL2 adapter without it): the same rule.
        auto before = windows_reading(budget, local, nonlocal);
        auto after  = windows_reading(budget + n, local, nonlocal);
        before.shared_system = after.shared_system = 0;
        SnapshotSource source({before, after, after});
        SpillGuard guard(source);
        guard.begin();
        require(guard.end(n) == n, "LOCAL use short of the step is a spill without the shared-system reading");
    }
    {
        // The readings name every figure the source has, and where free memory comes from.
        auto before = windows_reading(budget, local, nonlocal, 2775 * kMiB);
        auto after  = windows_reading(budget + n, local + n, nonlocal, 2711 * kMiB);
        before.free_from_budget = after.free_from_budget = true;
        SnapshotSource source({before, after});
        SpillGuard guard(source);
        guard.begin();
        (void)guard.end(n);
        require(guard.readings(n) ==
                    "free device memory 10240 MiB before and 10240 MiB after 64 MiB of allocations (the OS budget less "
                    "this process's use); OS budget 30720 MiB before and 30784 MiB after; this process's device memory "
                    "use 20480 MiB before and 20544 MiB after; this process's shared system memory use 900 MiB before "
                    "and 900 MiB after; free over every process 2775 MiB before and 2711 MiB after (NVML)",
                "the readings: " + guard.readings(n));
    }
}

void test_spill() {
    const std::uint64_t n = 1 * kGiB;
    require(spill_shortfall(10 * kGiB, 9 * kGiB, n) == 0, "a resident step");
    require(spill_shortfall(10 * kGiB, 9 * kGiB + 30 * kMiB, n) == 0, "a shortfall within the tolerance");
    require(spill_shortfall(10 * kGiB, 10 * kGiB - 512 * kMiB, n) == 512 * kMiB, "half the step spilled");
    require(spill_shortfall(10 * kGiB, 10 * kGiB + kMiB, n) == n, "free memory rose: all of it missing");
    require(spill_shortfall(10 * kGiB, 8 * kGiB, n) == 0, "another program allocated meanwhile: no spill");

    // A transient high reading is re-read before a spill is reported.
    ScriptedSource noisy({10 * kGiB, 10 * kGiB, 9 * kGiB});
    SpillGuard guard(noisy);
    guard.begin();
    require(guard.end(n) == 0, "a second reading clears a transient shortfall");
    ScriptedSource spilled({10 * kGiB, 10 * kGiB - 100 * kMiB, 10 * kGiB - 100 * kMiB});
    SpillGuard confirm(spilled);
    confirm.begin();
    require(confirm.end(n) == n - 100 * kMiB, "a confirmed shortfall is reported");
    require(confirm.readings(n) ==
                "free device memory 10240 MiB before and 10140 MiB after 1024 MiB of allocations (cudaMemGetInfo)",
            "the failure names the free-memory readings it compared");
    // Where the source reads this process's shared system memory use (Windows, WSL2), the readings
    // carry it: a real sysmem fallback raises it, a misread free-memory figure does not.
    ScriptedSource shared({10 * kGiB, 10 * kGiB - 100 * kMiB, 10 * kGiB - 100 * kMiB},
                          {200 * kMiB, 1124 * kMiB, 1124 * kMiB});
    SpillGuard fallback(shared);
    fallback.begin();
    require(fallback.end(n) == n - 100 * kMiB, "a shortfall with shared-memory readings is reported");
    require(fallback.readings(n) == "free device memory 10240 MiB before and 10140 MiB after 1024 MiB of allocations "
                                    "(cudaMemGetInfo); this process's shared system memory use 200 MiB before and "
                                    "1124 MiB after",
            "the failure names the shared system memory readings where the source has them");

    // A caller that names what it page-locked is judged by this process's shared system memory use where the
    // source reads it, so other programs' device memory does not decide.
    require(spill_rise(200 * kMiB, 200 * kMiB, n, 0) == 0, "no rise: resident");
    require(spill_rise(200 * kMiB, 200 * kMiB + 512 * kMiB, n, 0) == 512 * kMiB, "half the step in shared memory");
    require(spill_rise(200 * kMiB, 200 * kMiB + 512 * kMiB, n, 500 * kMiB) == 0, "the rise is the step's own pins");
    require(spill_rise(200 * kMiB, 200 * kMiB + 3 * kGiB, n, 0) == n, "at most the step's bytes");
    require(spill_rise(900 * kMiB, 200 * kMiB, n, 0) == 0, "pins released during the step");
    {
        // CU-01: graph memory is this process's own usage where the source reads it, the free-memory drop otherwise;
        // a spill is the rise of its shared system memory use, only where checked.
        VramSnapshot before, after;
        before.device_free = 10 * kGiB;
        after.device_free  = 9 * kGiB; // another program took 1 GiB during the step
        before.has_local_usage = after.has_local_usage = true;
        before.local_usage = 2 * kGiB;
        after.local_usage  = 2 * kGiB + 64 * kMiB;
        require(graph_memory(before, after, true).bytes == 64 * kMiB, "graph memory counted another program's allocation");
        before.has_local_usage = false;
        require(graph_memory(before, after, true).bytes == kGiB, "graph memory without local usage is the free drop");
        before.shared_system = after.shared_system = 76 * kGiB;
        before.nonlocal_usage = 200 * kMiB;
        after.nonlocal_usage  = 200 * kMiB + 256 * kMiB;
        require(graph_memory(before, after, true).spilled == 256 * kMiB, "a spilled executable was not counted");
        require(graph_memory(before, after, false).spilled == 0, "an unchecked step reported a spill");
        after.nonlocal_usage = 200 * kMiB + 16 * kMiB;
        require(graph_memory(before, after, true).spilled == 0, "a rise within the tolerance counted as a spill");
    }
    {
        // Another program freed 1 GiB during the step: free memory did not move, nothing spilled.
        ScriptedSource freed({10 * kGiB, 10 * kGiB, 10 * kGiB}, {200 * kMiB, 200 * kMiB, 200 * kMiB});
        SpillGuard by_free(freed);
        by_free.begin();
        require(by_free.end(n) == n, "the free-memory form cannot tell a peer's free from a spill");
        ScriptedSource again({10 * kGiB, 10 * kGiB, 10 * kGiB}, {200 * kMiB, 200 * kMiB, 200 * kMiB});
        SpillGuard by_use(again);
        by_use.begin();
        require(by_use.end(n, 0) == 0, "a peer freeing device memory during the step is not a spill");
    }
    {
        // A real spill of 600 MiB while another program took 600 MiB: the free drop looks whole.
        ScriptedSource hidden({10 * kGiB, 9 * kGiB, 9 * kGiB}, {200 * kMiB, 800 * kMiB, 800 * kMiB});
        SpillGuard by_use(hidden);
        by_use.begin();
        require(by_use.end(n, 0) == 600 * kMiB, "a spill a peer's allocation hides from free memory is reported");
        // The same rise with a compensating free elsewhere, and with 590 MiB of it the step's own pins.
        ScriptedSource compensated({10 * kGiB, 10 * kGiB + 400 * kMiB}, {200 * kMiB, 800 * kMiB});
        SpillGuard with_free(compensated);
        with_free.begin();
        require(with_free.end(n, 0) == 600 * kMiB, "a spill is reported whatever a peer freed meanwhile");
        ScriptedSource pinned({10 * kGiB, 9 * kGiB}, {200 * kMiB, 800 * kMiB});
        SpillGuard with_pins(pinned);
        with_pins.begin();
        require(with_pins.end(n, 590 * kMiB) == 0, "memory the step page-locked is not a spill");
    }
    {
        // No shared-memory reading (native Linux): the free-memory drop decides, re-read once.
        ScriptedSource plain({10 * kGiB, 10 * kGiB, 9 * kGiB});
        SpillGuard by_free(plain);
        by_free.begin();
        require(by_free.end(n, 0) == 0, "without the reading a second free-memory reading clears a transient");
    }
    test_device_step_spill();

    // The test seam replaces the sources opened afterwards.
    infernix::testing::set_vram_budget_source([] { return card(5 * kGiB, DisplayState::Headless); });
    const VramSnapshot faked = open_vram_budget_source(0)->query();
    infernix::testing::set_vram_budget_source({});
    require(faked.device_free == 5 * kGiB && faked.display == DisplayState::Headless, "the seam's source answers");
}

// ---------------------------------------------------------------- RT9

constexpr std::uint64_t kChunk = 64 * kMiB;

// A card where this process has `pool` bytes of frames and `other` bytes of everything else, the OS
// budget is 31,419 MiB and free memory is budget - usage (as RM0a measured on the RTX 5090).
VramSnapshot wddm(std::uint64_t pool, std::uint64_t other, DisplayState display = DisplayState::Headless,
                  std::uint64_t budget = 31'419 * kMiB) {
    VramSnapshot s;
    s.device_total = 32'579 * kMiB;
    s.has_budget   = true;
    s.local_budget = budget;
    s.local_usage  = pool + other;
    s.device_free  = budget > s.local_usage ? budget - s.local_usage : 0;
    s.display      = display;
    s.outputs      = display == DisplayState::Attached ? 1 : 0;
    return s;
}

std::uint32_t frames_in(std::uint64_t bytes) { return static_cast<std::uint32_t>(bytes / kRecord); }

void test_control_law() {
    VramDemand d;
    d.graphs      = 20;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    const std::uint64_t other = 6 * kGiB; // dense weights, KV, workspace, staging, context
    // Sizing left headroom (256) + reserve (128, an elastic pool's) free, on the chunk grid.
    const std::uint64_t pool = (31'419 * kMiB - other - 384 * kMiB) / kChunk * kChunk;
    VramControl control(d, kChunk, pool + other, pool);
    const std::uint32_t frames = frames_in(pool);
    double t = 0.0;

    auto steady = control.decide(wddm(pool, other), pool, frames, t, true);
    require(!steady.shrink && !steady.grow && steady.frames == frames, "the sized pool is stable when idle");

    // Another program takes 2 GiB: this process's budget falls by it, free memory to 0.
    const std::uint64_t squeezed_budget = 31'419 * kMiB - 2 * kGiB;
    auto shrink = control.decide(wddm(pool, other, DisplayState::Headless, squeezed_budget), pool, frames, t += 1, false);
    require(shrink.shrink && shrink.pressure && shrink.frames < frames, "low free memory shrinks at once");
    const std::uint64_t new_pool = (static_cast<std::uint64_t>(shrink.frames) * kRecord + kChunk - 1) / kChunk * kChunk;
    // After the shrink the same pressure no longer holds and the pool is stable.
    const VramSnapshot after = wddm(new_pool, other, DisplayState::Headless, squeezed_budget);
    auto settled             = control.decide(after, new_pool, shrink.frames, t += 1, false);
    require(!settled.shrink && !settled.pressure && settled.frames == shrink.frames,
            "one chunk below the target: the next reading does not shrink again");
    require(after.device_free >= control.headroom(DisplayState::Headless), "the shrink restores the headroom");

    // The other program exits: room for the startup pool again. No growth before the delay.
    VramSnapshot freed = wddm(new_pool, other);
    for (double step = 0; step < 29.5; step += 1.0) {
        const auto wait = control.decide(freed, new_pool, shrink.frames, t + step, false);
        require(!wait.grow && wait.frames == shrink.frames, "no growth before 30 s");
    }
    const auto grow = control.decide(freed, new_pool, shrink.frames, t + 30.0, false);
    require(grow.grow && grow.frames == shrink.frames + frames_in(4 * kChunk),
            "during rounds the pool grows by at most four chunks' worth of frames per boundary");
    // A pool whose layers hold uneven shares maps fewer bytes than its frames at the average frame (GitHub #92: 11,415
    // frames in 17,792 MiB against 19,060 MiB): growth during rounds still adds four chunks' frames.
    {
        VramControl uneven(d, kChunk, pool + other, pool);
        const std::uint64_t mapped = (static_cast<std::uint64_t>(shrink.frames) * kRecord * 93 / 100) / kChunk * kChunk;
        const VramSnapshot room    = wddm(mapped, other);
        (void)uneven.decide(room, mapped, shrink.frames, 0.0, false); // starts the delay
        const auto busy = uneven.decide(room, mapped, shrink.frames, 30.0, false);
        require(busy.grow && busy.frames == shrink.frames + frames_in(4 * kChunk),
                "an unevenly mapped pool grows during rounds");
    }
    const auto idle_grow = control.decide(freed, new_pool, shrink.frames, t + 30.5, true);
    require(idle_grow.grow && idle_grow.frames >= frames - frames_in(kChunk) && idle_grow.frames <= frames,
            "an idle engine grows to the target at once");

    // Hysteresis: one chunk of room never grows the pool.
    VramControl tight(d, kChunk, pool + other, pool);
    const VramSnapshot one_chunk = wddm(pool - kChunk, other);
    for (double step = 0; step < 120; step += 10) {
        require(!tight.decide(one_chunk, pool - kChunk, frames_in(pool - kChunk), step, true).grow,
                "a target one chunk above the pool does not grow it");
    }

    // A display appears and the desktop takes 400 MiB: the headroom rises from 256 to 512 MiB
    // (elastic) and the remaining ~170 MiB free is below half of it.
    VramControl plugged(d, kChunk, pool + other, pool);
    const VramSnapshot display = wddm(pool, other, DisplayState::Attached, 31'419 * kMiB - 400 * kMiB);
    require(plugged.headroom(DisplayState::Attached) == 512 * kMiB, "elastic headroom with a display");
    require(plugged.decide(display, pool, frames, 0.0, false).shrink, "a display appearing shrinks the pool");

    // Infernix's own later allocations (graph executables, 64 MiB) spend the reserve, not the frames:
    // the target falls by what remains of the reserve's use, and growth never eats into it.
    VramControl reserve(d, kChunk, pool + other, pool);
    const VramSnapshot graphs = wddm(pool, other + 64 * kMiB);
    require(reserve.reserve_left(graphs, pool) == 128 * kMiB - 64 * kMiB, "graph memory spends the reserve");
    require(reserve.target(graphs, pool) <= frames, "an idle start never grows into the internal reserve");
    require(!reserve.decide(graphs, pool, frames, 100.0, true).shrink, "spending the reserve is not pressure");

    // The OS budget falls below this process's usage: shrink even with free memory reported.
    VramSnapshot trimmed = wddm(pool, other);
    trimmed.local_budget = pool + other - kGiB;
    trimmed.device_free  = kGiB;
    require(control.decide(trimmed, pool, frames, 200.0, false).shrink, "an exceeded budget shrinks the pool");
}

// GitHub #92, points 2 and 3: the law sized in the pools' exact bytes, and the hold after a spilled grow.
void test_control_law_sizing_and_spill() {
    VramDemand d;
    d.graphs      = 20;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    const std::uint64_t other = 6 * kGiB;
    const std::uint64_t pool  = (31'419 * kMiB - other - 384 * kMiB) / kChunk * kChunk;
    const std::uint32_t frames = frames_in(pool);
    // One pool: `n` frames occupy whole chunks.
    const auto exact = [](std::uint32_t n) { return (std::uint64_t{n} * kRecord + kChunk - 1) / kChunk * kChunk; };

    // Point 3: a pool whose layers hold uneven shares maps 7 % fewer bytes than its frames at the average frame. The
    // room covers the sized pool again, so its target is about `frames`: counted in frames that is no growth, and the
    // pool stayed 7 % short of the room for good.
    const std::uint64_t mapped = (static_cast<std::uint64_t>(frames) * kRecord * 93 / 100) / kChunk * kChunk;
    const VramSnapshot room    = wddm(mapped, other);
    {
        VramControl average(d, kChunk, pool + other, pool);
        (void)average.decide(room, mapped, frames, 0.0, true);
        require(!average.decide(room, mapped, frames, 31.0, true).grow,
                "the average-frame law grows an uneven pool: this case does not show point 3");
    }
    {
        VramControl sized(d, kChunk, pool + other, pool);
        sized.set_frame_sizing(exact);
        const std::uint32_t goal = sized.target(room, mapped);
        require(exact(goal) >= mapped + 2 * kChunk, "the room is two chunks above the uneven pool");
        (void)sized.decide(room, mapped, frames, 0.0, true); // starts the delay
        const auto grown = sized.decide(room, mapped, frames, 31.0, true);
        require(grown.grow && grown.frames == goal, "sized in bytes, an idle engine grows an uneven pool to the room");
        require(exact(grown.frames) <= pool, "the grown pool fits the room the readings give");
        // An even pool at its target: no growth.
        require(!sized.decide(wddm(exact(goal), other), exact(goal), goal, 62.0, true).grow,
                "an even pool at its target grows again");
    }

    // Point 2: a spilled grow holds the target at the pool's bytes until the room rises two chunks above the reading
    // the grow was decided against; neither decide nor the KV pool's spare (target) sees the held room.
    {
        const std::uint64_t small  = pool - 16 * kChunk;
        const std::uint32_t at     = frames_in(small);
        const VramSnapshot reading = wddm(small, other);
        VramControl held(d, kChunk, pool + other, pool);
        held.set_frame_sizing(exact);
        (void)held.decide(reading, small, at, 0.0, true);
        require(held.decide(reading, small, at, 31.0, true).grow, "the room grows the pool");
        held.note_spill(reading, small); // the grow's chunk read as placed in system memory and went back
        require(held.spill_held(), "a spill holds growth");
        require(held.target(reading, small) <= at, "while held the target stays at the pool's frames");
        for (double t = 32.0; t < 120.0; t += 5.0) {
            require(!held.decide(reading, small, at, t, true).grow, "a held spill offers the same growth again");
        }
        // One chunk more room (another program freed 64 MiB): still held.
        require(!held.decide(wddm(small, other - kChunk), small, at, 130.0, true).grow, "one chunk more room ends the hold");
        require(held.spill_held(), "one chunk more room ends the hold");
        // Two chunks more: the hold ends and the delay starts again.
        const VramSnapshot freed = wddm(small, other - 2 * kChunk);
        (void)held.decide(freed, small, at, 140.0, true);
        require(!held.spill_held(), "two chunks more room keeps the hold");
        require(held.decide(freed, small, at, 171.0, true).grow, "after the hold the room grows the pool");
    }
}

// RT7/RT9, issue #68: a grow maps a chunk only while growth_room, the sizing's own room, covers it. Under WDDM the
// budget and free memory do not see another process's memory: with a 3 GiB holder in another process the sizing
// planned as on an empty card, Windows lowered the budget as the card filled, and the grow mapped past it until a
// chunk read as placed in system memory (RTX 5090, 2026-11-17).
void test_growth_room() {
    const auto bytes          = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    const std::uint64_t fixed = 3 * kGiB;
    // growth_room is size_expert_frames' room with nothing left to allocate, under every bound.
    std::vector<VramSnapshot> cases{card(28 * kGiB, DisplayState::Headless), card(28 * kGiB, DisplayState::Attached)};
    VramSnapshot budgeted = card(28 * kGiB, DisplayState::Attached);
    budgeted.has_budget   = true;
    budgeted.local_budget = 26 * kGiB; // below free memory: the budget's bound
    cases.push_back(budgeted);
    budgeted.local_budget = 30 * kGiB; // above it: free memory's bound
    cases.push_back(budgeted);
    VramSnapshot past     = wddm(8 * kGiB, 0, DisplayState::Headless, 32'059 * kMiB); // --vram-past-budget's widened budget
    past.budget_allowance = 640 * kMiB;
    cases.push_back(past);
    for (const VramSnapshot& s : cases) {
        const VramSizing sizing = size_expert_frames(s, demand(fixed, 20));
        require(growth_room(s, GrowthLimit{sizing.headroom, sizing.reserve}) - bytes(fixed) == sizing.frame_bytes,
                "growth_room is the sizing's room: " + sizing.describe());
    }

    // A startup grow on the card the sizing read maps every chunk of the plan.
    const std::uint64_t other = 6 * kGiB;
    VramDemand elastic        = demand(0, 20);
    elastic.elastic           = true;
    const VramSizing sized    = size_expert_frames(wddm(0, other), elastic);
    const GrowthLimit limit{sized.headroom, sized.reserve};
    const std::uint64_t planned = static_cast<std::uint64_t>(sized.frame_bytes) / kChunk * kChunk;
    const auto grow = [&](const std::function<std::uint64_t(std::uint64_t)>& budget_at) {
        std::uint64_t pool = 0;
        while (pool < planned &&
               growth_room(wddm(pool, other, DisplayState::Headless, budget_at(pool)), limit) >= bytes(kChunk)) {
            pool += kChunk;
        }
        return pool;
    };
    require(grow([](std::uint64_t) { return 31'419 * kMiB; }) == planned, "an unchanged card takes the whole plan");
    // Another process holds 3 GiB the budget does not see; Windows cuts the budget by it once the card fills.
    const std::uint64_t held = 3 * kGiB;
    const auto cut_budget    = [&](std::uint64_t pool) {
        return pool + other + held > 31'419 * kMiB ? 31'419 * kMiB - held : 31'419 * kMiB;
    };
    const std::uint64_t stopped = grow(cut_budget);
    require(stopped < planned && stopped + other <= 31'419 * kMiB - held + kChunk,
            "the grow stops where the budget fell, within the chunk that crossed it");
    require(planned + other > 31'419 * kMiB - held + 2 * kGiB,
            "without the live bound the plan maps over 2 GiB past the cut budget");

    // The elastic controller's target is the same bound: growth_room's room plus the pool, on the chunk grid.
    VramControl control(elastic, kChunk, other, 0);
    const std::uint64_t pool   = 10 * kGiB;
    const VramSnapshot now     = wddm(pool, other);
    const std::uint64_t target = static_cast<std::uint64_t>(growth_room(now, control.growth_limit(now, pool)) + bytes(pool));
    require(control.target(now, pool) == static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                             target / kChunk * kChunk / kRecord, elastic.max_frames)),
            "the controller's target is growth_room's");

    // NVML's figures are for the lines only: they size nothing, the nominal launch drops them, the line names them.
    VramSnapshot measured  = card(28 * kGiB, DisplayState::Headless);
    measured.physical_used = 4'129 * kMiB;
    measured.physical_free = 28'058 * kMiB;
    require(size_expert_frames(measured, demand(fixed, 20)).frame_bytes ==
                size_expert_frames(card(28 * kGiB, DisplayState::Headless), demand(fixed, 20)).frame_bytes,
            "NVML's figures do not size the frames");
    const VramSnapshot nominal = nominal_snapshot(measured, 758 * kMiB);
    require(nominal.physical_used == 0 && nominal.physical_free == 0, "the nominal launch carries no NVML figures");
    const std::string line = size_expert_frames(measured, demand(fixed, 20)).describe();
    require(line.find("every process uses 4129 MiB, 28058 free (NVML)") != std::string::npos,
            "the sizing line names NVML's figures: " + line);
    require(size_expert_frames(card(28 * kGiB, DisplayState::Headless), demand(fixed, 20)).describe().find("NVML") ==
                std::string::npos,
            "without NVML's figures the line names none");
    require(short_of_room_line(7'912, 9'108).find("starts with 7912 of 9108 frames") != std::string::npos,
            "the stop's line names the frames");
}

void test_exclusive_tier() {
    // The 122B: 48 x 256 experts, 4,993 frames, a ring of 2 x 256 + 1 and a 304-frame wide workspace, 57 frames of
    // KV growth.
    constexpr std::uint64_t keys = 48 * 256, frames = 4'993, loan = 2 * 256 + 1 + 304, kv = 57;
    const ExclusiveTier half = plan_exclusive_tier(keys, frames, loan, kv, 0.5);
    require(half.shadows == loan + frames / 16 + kv, "the shadows cover the loan, a sixteenth of the frames and the KV");
    require(half.seeded == frames / 2, "half the frames seeded");
    require(half.slots == keys - half.seeded + half.shadows, "RAM holds every key but the seeds, and the shadows");
    const ExclusiveTier rest = plan_exclusive_tier(keys, frames, loan, kv, 1.0);
    require(rest.seeded == frames - rest.shadows, "the seeds never take the frames the shadows cover");
    require(rest.slots == keys - rest.seeded + rest.shadows && rest.slots < half.slots, "more seeds, fewer slots");
    require(plan_exclusive_tier(keys, 1'000, 900, 100, 0.5).slots == 0, "shadows taking every frame: no exclusive tier");
    require(plan_exclusive_tier(keys, 0, loan, kv, 0.5).slots == 0, "no frames: no exclusive tier");
    // More frames than keys need: the slots never exceed the keys.
    const ExclusiveTier ample = plan_exclusive_tier(1'000, 100'000, 10, 0, 0.0);
    require(ample.seeded == 0 && ample.slots == 1'000, "no seeds: RAM holds every key, never more");
}

} // namespace

// What the prefill-chunk fits read (Flash-Next's start; the offloaded Qwen3.5's Engine plan, candidates RF-04 (c)):
// the reproducible route's nominal launch, and the lend capacity of a cache not built yet, split among the
// pools of its strides as resize splits it.
void test_nominal_and_lend() {
    VramSnapshot s;
    s.device_free  = 20 * kGiB;
    s.device_total = 32 * kGiB;
    s.has_budget   = true;
    s.display      = DisplayState::Headless;
    require(nominal_snapshot(s, std::nullopt).device_free == s.device_free && nominal_snapshot(s, std::nullopt).has_budget,
            "without a reading the snapshot stands");
    const VramSnapshot busier = nominal_snapshot(s, 5 * kGiB);
    require(busier.device_free == 22 * kGiB && !busier.has_budget && busier.display == DisplayState::Attached,
            "5 GiB in use before loading: sized as if 3 GiB, an attached display and no OS budget");
    require(nominal_snapshot(s, 1 * kGiB).device_free == 18 * kGiB, "1 GiB in use: 2 GiB less free than measured");
    VramSnapshot tight = s;
    tight.device_free  = 1 * kGiB;
    require(nominal_snapshot(tight, 0).device_free == 0, "the nominal free memory stops at zero");

    const std::vector<std::uint64_t> one(48, 10 * kMiB);
    const auto lend = lend_capacity(one, 256, 1000);
    require(lend.frames == 750 && lend.pitch == 10 * kMiB, "one pool lends what it keeps above a quarter");
    require(lend_capacity(one, 256, 1000000).frames == (48 * 256 - 1) - (48 * 256 - 1) / 4,
            "a pool lends at most what its limit keeps above a quarter");
    require(lend.lends(749 * 10 * kMiB) && !lend.lends(749 * 10 * kMiB + 1) && !lend.lends(750 * 10 * kMiB),
            "a run lends with a frame to spare");
    std::vector<std::uint64_t> two(40, 4 * kMiB);
    two.insert(two.end(), 8, 9 * kMiB);
    // 4,800 frames over 48 layers: 4,000 for the 40 layers of 4 MiB (lending 12,000 MiB), 800 for the 8 of 9 MiB
    // (5,400 MiB).
    const auto split = lend_capacity(two, 256, 4800);
    require(split.frames == 3000 && split.pitch == 4 * kMiB, "two pools: the one that lends the most bytes");
    require(!LendCapacity{}.lends(1), "an empty cache lends nothing");

    // RX-348: a built cache's quote is the largest nominal capacity of any pool (frames above the quarter each keeps,
    // at its pitch), so it does not depend on which pool the leases now out leave the longest free run in.
    const std::vector<LendPoolShape> pools{{100, 8}, {100, 4}, {40, 12}};
    require(lend_capacity_bytes(pools) == 75 * 8, "two pools: the quote is the largest pool's nominal bytes (600)");
    const std::vector<LendPoolShape> narrow{{100, 4}, {40, 24}}; // the largest pool (100 frames, pitch 8) absent
    require(lend_capacity_bytes(narrow) == 30 * 24, "a smaller pool's nominal bytes when it is the largest (720)");
    require(lend_capacity_bytes(std::vector<LendPoolShape>{}) == 0, "no pools, no quote");
    require(lend_capacity_bytes(std::vector<LendPoolShape>{{3, 8}}) == 24, "a pool of three frames keeps none of them back");
}

// The RAM tiers' resize law (--ram-resize auto) for the reserve R (--ram-free-mib): below the pressure point
// max(R / 2, 2 GiB) a release in whole steps up to the relieve point max(R, pressure point + a step), capped by what
// the tiers can give; growth only after more than the growth floor (the relieve point plus a step) has held for 10 s
// since the last release, by what stays above it, its pieces then due one after another; between the two nothing (the
// band that keeps ordinary swings from cycling the tiers); nothing due when the tiers have no room, which is measured
// again every 30 s under pressure.
void test_ram_control() {
    using infernix::runtime::expert_offload::RamControl;
    RamControl control(8 * kGiB);
    require(control.pressure_point() == 4 * kGiB && control.relieve_point() == 8 * kGiB &&
                control.growth_floor() == 9 * kGiB,
            "R = 8 GiB: release below 4 GiB back to 8 GiB, grow above 9 GiB");
    control.set_room(10 * kGiB, 0);
    require(control.observe(3 * kGiB + kGiB / 2, 0.0) && control.decide(3 * kGiB + kGiB / 2, 0.0).release == 5 * kGiB &&
                control.decide(3 * kGiB + kGiB / 2, 0.0).grow == 0,
            "3.5 GiB available: release 5 GiB (whole steps to 8 GiB free)");
    require(control.decide(4 * kGiB - 1, 0.0).release == 5 * kGiB, "just under the pressure point: 4 GiB and a byte, five steps");
    require(!control.observe(4 * kGiB, 1.0) && control.decide(4 * kGiB, 1.0).release == 0, "at the pressure point: nothing");
    require(!control.observe(6 * kGiB, 1.5) && control.decide(6 * kGiB, 1.5).release == 0,
            "inside the band (below the reserve, above the pressure point): no release");
    control.set_room(kGiB, 0);
    require(control.decide(kGiB / 2, 2.0).release == kGiB, "the release stops at what the tiers can give");
    control.set_room(0, 0);
    control.checked(3.0);
    require(!control.observe(kGiB / 2, 3.0) && !control.observe(kGiB / 2, 32.0) &&
                control.decide(kGiB / 2, 33.0).release == 0,
            "no room: nothing due under pressure");
    require(control.observe(kGiB / 2, 33.0), "no room under pressure: the tiers are asked again after 30 s");
    require(!control.observe(5 * kGiB, 100.0), "no pressure, no room: nothing to ask");

    control.resized(100.0, true);
    control.set_room(0, 6 * kGiB);
    require(!control.observe(12 * kGiB, 100.0) && !control.observe(12 * kGiB, 105.0),
            "growth waits while the threshold has not held for 10 s");
    require(control.observe(12 * kGiB, 110.5) && control.decide(12 * kGiB, 110.5).grow == 3 * kGiB,
            "12 GiB available after 10 s: grow by what stays above the growth floor (3 GiB)");
    require(!control.observe(8 * kGiB + kGiB / 2, 111.0), "a dip below the growth floor restarts the hold");
    require(!control.observe(12 * kGiB, 113.0) && !control.observe(12 * kGiB, 120.0) &&
                control.observe(12 * kGiB, 123.5),
            "the hold restarts from the dip");
    control.resized(124.0, true);
    require(!control.observe(12 * kGiB, 130.0) && control.observe(12 * kGiB, 134.5), "a release restarts the hold");
    control.resized(135.0, false);
    require(control.observe(11 * kGiB, 135.0) && control.decide(11 * kGiB, 135.0).grow == 2 * kGiB,
            "a growth piece does not: the next is due at once");
    control.set_room(0, kGiB);
    require(control.decide(12 * kGiB, 135.0).grow == kGiB, "growth stops at the startup size");

    // A 4 GiB reserve: the pressure point is its half, 2 GiB.
    RamControl four(4 * kGiB);
    four.set_room(8 * kGiB, 0);
    require(four.pressure_point() == 2 * kGiB && four.relieve_point() == 4 * kGiB && four.growth_floor() == 5 * kGiB &&
                four.decide(kGiB + kGiB / 2, 0.0).release == 3 * kGiB && four.decide(3 * kGiB, 0.0).release == 0,
            "R = 4 GiB: release below 2 GiB (1.5: 3 GiB, back to 4.5), none at 3");

    // A reserve under 4 GiB: the pressure point stays at 2 GiB (Windows stalls near 1 GiB), a release brings at least
    // 3 GiB back and growth leaves 4 GiB.
    RamControl small(2 * kGiB);
    small.set_room(0, 8 * kGiB);
    require(small.pressure_point() == 2 * kGiB && small.relieve_point() == 3 * kGiB && small.growth_floor() == 4 * kGiB,
            "R = 2 GiB: release below 2 GiB back to 3 GiB, grow above 4 GiB");
    require(!small.observe(4 * kGiB, 0.0) && !small.observe(4 * kGiB, 20.0), "4 GiB available: nothing to grow into");
    require(!small.observe(6 * kGiB + kGiB / 2, 21.0) && small.observe(6 * kGiB + kGiB / 2, 31.0) &&
                small.decide(6 * kGiB + kGiB / 2, 31.0).grow == 2 * kGiB,
            "6.5 GiB for 10 s: grow 2 GiB, leaving 4.5");

    // A large reserve: the band scales with it.
    const RamControl large(16 * kGiB);
    require(large.pressure_point() == 8 * kGiB && large.relieve_point() == 16 * kGiB && large.growth_floor() == 17 * kGiB,
            "R = 16 GiB: release below 8 GiB back to 16 GiB, grow above 17 GiB");

    // The law reads the lesser of available physical memory and available commit: a system out of commit (a small
    // page file) is under pressure while physical memory still looks free, and growth takes no commit it lacks.
    HostMemorySnapshot reading = snapshot(20 * kGiB, 3 * kGiB);
    require(resize_available(reading) == 3 * kGiB, "commit below physical: the law reads the commit");
    control.set_room(10 * kGiB, 6 * kGiB);
    require(control.decide(resize_available(reading), 200.0).release == 5 * kGiB,
            "20 GiB physical but 3 GiB of commit: a release back to the reserve");
    reading = snapshot(6 * kGiB, 40 * kGiB);
    require(resize_available(reading) == 6 * kGiB && control.decide(resize_available(reading), 200.0).release == 0,
            "physical below commit: the physical reading, in the band");

    // A growth that was due and took nothing (the OS page-locks no more) doubles the wait before the next attempt, up
    // to kGrowHoldMaximumSeconds; a growth that takes memory, or a release, returns it to 10 s.
    RamControl refused(8 * kGiB);
    refused.set_room(0, 4 * kGiB);
    (void)refused.observe(12 * kGiB, 0.0);
    require(refused.observe(12 * kGiB, 10.5), "the first growth is due after 10 s");
    refused.resized(11.0, true, true);
    require(refused.grow_hold_seconds() == 20.0 && !refused.observe(12 * kGiB, 22.0) && refused.observe(12 * kGiB, 31.5),
            "a refused growth is tried again after 20 s, not 10");
    refused.resized(32.0, true, true);
    require(refused.grow_hold_seconds() == 40.0 && !refused.observe(12 * kGiB, 62.0) && refused.observe(12 * kGiB, 72.5),
            "a second refusal: 40 s");
    for (int i = 0; i < 12; ++i) { refused.resized(100.0, true, true); }
    require(refused.grow_hold_seconds() == RamControl::kGrowHoldMaximumSeconds, "the wait stops doubling at its maximum");
    refused.resized(1000.0, false);
    require(refused.grow_hold_seconds() == RamControl::kGrowHoldSeconds && refused.observe(12 * kGiB, 1000.0),
            "a growth that took memory: the next piece at once, and 10 s after a later hold");
    refused.resized(1001.0, true, true);
    refused.resized(1002.0, true);
    require(refused.grow_hold_seconds() == RamControl::kGrowHoldSeconds, "a release returns the wait to 10 s");

    // Less than twice the pressure point available: the monitor reads ten times as often.
    require(control.near_pressure(8 * kGiB - 1) && !control.near_pressure(8 * kGiB),
            "R = 8 GiB: near the pressure point below 8 GiB available");
}

// RX-352: a failed host-memory reading (or a throwing waker) neither ends the process nor the monitor: the last good
// reading stands, the monitor keeps reading and recovers on the next good one, and stopping still joins promptly.
void test_ram_monitor_reader_failure() {
    std::atomic<std::uint64_t> available{20 * kGiB};
    std::atomic<bool> fail{false};
    std::atomic<int> reads{0}, failures{0};
    const auto wait_for = [](const auto& done) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!done() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        return done();
    };
    const auto begin = std::chrono::steady_clock::now();
    {
        RamMonitor monitor(8 * kGiB, -1,
                           [&]() -> std::uint64_t {
                               ++reads;
                               if (fail.load()) {
                                   ++failures;
                                   throw std::runtime_error("GlobalMemoryStatusEx failed");
                               }
                               return available.load();
                           },
                           std::chrono::milliseconds(2));
        monitor.set_room(10 * kGiB, 0);
        std::atomic<int> wakes{0};
        monitor.set_waker([&] {
            ++wakes;
            throw std::runtime_error("waker failed"); // a failed notification stays inside the monitor too
        });
        require(wait_for([&] { return reads.load() >= 2; }) && monitor.available() == 20 * kGiB,
                "reader failure: a good reading is held");
        fail = true;
        available = 3 * kGiB; // what a later good reading will show
        require(wait_for([&] { return failures.load() >= 3; }), "reader failure: the monitor keeps reading after a failure");
        require(monitor.available() == 20 * kGiB && !monitor.due(),
                "reader failure: the last good reading stands, no resize is made due from a missing one");
        require(monitor.measure() == 20 * kGiB && monitor.decide(10 * kGiB, 0).release == 0,
                "reader failure: the engine thread's reading holds the last good one too");
        fail = false;
        require(wait_for([&] { return monitor.available() == 3 * kGiB && monitor.due() && wakes.load() > 0; }),
                "reader failure: the monitor recovers on the next good reading and a throwing waker does not stop it");
    }
    require(std::chrono::steady_clock::now() - begin < std::chrono::seconds(3), "reader failure: stopping joins promptly");
}

// RX-500, DR-655: one high reading followed only by failed ones is not a sustained headroom, so no growth becomes due
// once the hold has passed; the hold restarts with the next fresh reading above the growth floor.
void test_ram_growth_needs_fresh_readings() {
    RamControl control(8 * kGiB);
    control.set_room(0, 4 * kGiB);
    (void)control.observe(20 * kGiB, 0.0);
    control.unavailable(); // every later reading failed
    require(control.decide(20 * kGiB, 11.0).grow == 0, "a failed reading restarts the growth hold");
    (void)control.observe(20 * kGiB, 12.0);
    require(control.decide(20 * kGiB, 21.0).grow == 0 && control.decide(20 * kGiB, 22.5).grow != 0,
            "growth is due once fresh readings stay above the floor for the hold");

    std::atomic<int> reads{0};
    std::atomic<bool> fail{false};
    RamMonitor monitor(8 * kGiB, -1,
                       [&]() -> std::uint64_t {
                           ++reads;
                           if (fail.load()) { throw std::runtime_error("refused"); }
                           return 20 * kGiB;
                       },
                       std::chrono::milliseconds(1));
    monitor.set_room(0, 4 * kGiB);
    fail = true;
    require(monitor.decide(0, 4 * kGiB).grow == 0 && !monitor.resized(false, 0, 4 * kGiB),
            "a failed reading starts no growth and asks for no further piece");
}

// DR-059, RX-529-style ordering: a reading delayed on the monitor thread must not overwrite the newer reading the
// engine thread took meanwhile.
void test_ram_monitor_readings_publish_in_order() {
    std::atomic<int> calls{0};
    std::atomic<bool> blocked{false}, release{false};
    RamMonitor monitor(8 * kGiB, -1,
                       [&]() -> std::uint64_t {
                           const int call = ++calls;
                           if (call == 2) { // the monitor thread's first reading: delayed, and stale by the time it ends
                               blocked = true;
                               while (!release.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
                               return 20 * kGiB;
                           }
                           return call == 1 ? 20 * kGiB : 3 * kGiB;
                       },
                       std::chrono::milliseconds(60000));
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!blocked.load() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    require(blocked.load(), "ordering: the monitor thread's reading is in flight");
    std::future<std::uint64_t> engine = std::async(std::launch::async, [&] { return monitor.measure(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    release = true;
    require(engine.get() == 3 * kGiB, "ordering: the engine thread's reading is the newer one");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    require(monitor.available() == 3 * kGiB, "ordering: the delayed older reading does not overwrite the newer one");
}

// The monitor wakes the engine when a reading finds a resize due, which due() reports until decide() takes it, and
// every period while a resize is in flight (set_busy), within the band too; its worker runs jobs one at a time in the
// order posted, a job's exception lands in its future, and the destructor runs what is still queued.
void test_ram_monitor() {
    std::atomic<std::uint64_t> available{20 * kGiB};
    std::atomic<int> wakes{0};
    const auto wait_for = [](const auto& done) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!done() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        return done();
    };
    {
        std::atomic<int> reads{0};
        RamMonitor monitor(8 * kGiB, -1,
                           [&] {
                               const std::uint64_t value = available.load();
                               ++reads;
                               return value;
                           },
                           std::chrono::milliseconds(2));
        // Waits until three more readings have begun: a tick reads, observes, then waits before the next read, so by
        // then the second of them saw the value stored before the call, and every tick that read an older value has
        // finished observing it (a fixed sleep let a tick that read the old value, then lost the CPU on a loaded
        // machine, set a resize due after the test's decide).
        const auto settled = [&] {
            const int from = reads.load();
            return wait_for([&] { return reads.load() >= from + 3; });
        };
        monitor.set_room(10 * kGiB, 0);
        monitor.set_waker([&] { ++wakes; });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        require(wakes.load() == 0 && !monitor.due(), "monitor: plenty available, no wake");
        available = 3 * kGiB;
        require(wait_for([&] { return wakes.load() > 0; }) && monitor.due(), "monitor: under the pressure point it wakes");
        require(monitor.decide(10 * kGiB, 0).release == 5 * kGiB, "monitor: the due release");
        // The band: once no tick still holds the old reading, decide takes what is due and nothing sets it again.
        available = 6 * kGiB;
        require(settled(), "monitor: it reads the new value");
        require(monitor.decide(10 * kGiB, 0).release == 0, "monitor: nothing due in the band");
        require(settled() && !monitor.due(), "monitor: decide takes the due resize, and the band sets nothing");
        const int before = wakes.load();
        monitor.set_busy(true);
        require(wait_for([&] { return wakes.load() >= before + 3; }) && !monitor.due(),
                "monitor: a resize in flight wakes it every period, nothing due");
        monitor.set_busy(false);
        // The period: the configured one with plenty available, a tenth (at least 1 ms) under twice the pressure point.
        require(monitor.poll_period(20 * kGiB) == std::chrono::milliseconds(2) &&
                    monitor.poll_period(7 * kGiB) == std::chrono::milliseconds(1),
                "monitor: readings come sooner near the pressure point");

        std::vector<int> order;
        std::future<void> first  = monitor.worker().post([&] { order.push_back(1); });
        std::future<int> second  = monitor.worker().post([&] { order.push_back(2); return 7; });
        std::future<void> failed = monitor.worker().post([] { throw std::runtime_error("refused"); });
        require(second.get() == 7, "worker: a job's result");
        bool threw = false;
        try {
            failed.get();
        } catch (const std::runtime_error&) { threw = true; }
        first.get();
        require(threw && order == std::vector<int>{1, 2}, "worker: jobs run in order, an exception lands in its future");
    }
    std::atomic<int> ran{0};
    {
        HostMemoryWorker worker;
        for (int i = 0; i < 16; ++i) {
            (void)worker.post([&ran] {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                ++ran;
            });
        }
    }
    require(ran.load() == 16, "worker: the destructor runs the queued jobs (a queued release does not leak)");

    // Clearing the waker ends its use: once set_waker returns, neither the monitor's thread nor its worker is inside
    // the old waker or calls it again (an Engine clears it before it destroys what the waker locks). The waker here
    // reads a flag that is lowered right after the reset, as the Engine's members go away right after theirs.
    for (int round = 0; round < 200; ++round) {
        std::atomic<bool> alive{true};
        std::atomic<int> late{0};
        RamMonitor monitor(8 * kGiB, -1, [] { return 3 * kGiB; }, std::chrono::milliseconds(1));
        monitor.set_room(10 * kGiB, 0);
        monitor.set_busy(true); // a wake every reading
        monitor.set_waker([&] {
            if (!alive.load()) { ++late; }
            std::this_thread::yield();
            if (!alive.load()) { ++late; }
        });
        for (int job = 0; job < 4; ++job) { (void)monitor.worker().post([] {}); } // the worker wakes after each
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        monitor.set_waker({});
        alive = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        require(late.load() == 0, "monitor: the waker ran after it was cleared");
    }

    // WSL2's kernels name Microsoft: the engine warns there that its RAM readings are the VM's.
    require(kernel_release_is_wsl("5.15.167.4-microsoft-standard-WSL2") && kernel_release_is_wsl("4.4.0-19041-Microsoft") &&
                !kernel_release_is_wsl("6.8.0-45-generic") && !kernel_release_is_wsl(""),
            "the WSL kernel release test");
    // Its card is the Windows host's, whose scheduler resets it after two seconds as on Windows.
#ifdef _WIN32
    require(gpu_under_wddm(), "the card is WDDM's on Windows");
#else
    require(gpu_under_wddm() == host_is_wsl(), "the card is WDDM's under WSL2 and nowhere else on Linux");
#endif

    // RX-498: a finite limit on a nested cgroup holds under an unlimited root; the tightest level wins.
    {
        require(cgroup_v2_path("12:pids:/x\n0::/system.slice/infernix.service\n") ==
                    std::optional<std::string>("/system.slice/infernix.service") &&
                    !cgroup_v2_path("12:pids:/x\n").has_value(),
                "the cgroup v2 path of /proc/self/cgroup");
        const std::filesystem::path mount =
            std::filesystem::temp_directory_path() / ("infernix_cgroup_" + std::to_string(std::random_device{}()));
        const auto write = [&](const std::filesystem::path& relative, const char* max, const char* current) {
            std::filesystem::create_directories(mount / relative);
            std::ofstream(mount / relative / "memory.max") << max << '\n';
            std::ofstream(mount / relative / "memory.current") << current << '\n';
        };
        write("", "max", "999999999");
        write("system.slice", "max", "500");
        write("system.slice/infernix.service", "4000", "1000");
        require(cgroup_memory_headroom(mount.string(), "/system.slice/infernix.service") == std::optional<std::uint64_t>(3000),
                "a nested cgroup's finite limit under an unlimited root was not applied");
        write("system.slice", "2000", "1500");
        require(cgroup_memory_headroom(mount.string(), "/system.slice/infernix.service") == std::optional<std::uint64_t>(500),
                "a tighter ancestor's headroom was not applied");
        require(!cgroup_memory_headroom(mount.string(), "/").has_value(), "an unlimited root gave a headroom");
        // A model downloaded in the container: its pages are charged to the cgroup until the limit makes the kernel drop
        // them, so they are room, but for those not yet written. tmpfs, shared and mlocked memory stays in use: it is in
        // "file", "shmem" and "unevictable", not on the two file lists.
        const auto headroom_with = [&](const char* text) {
            std::ofstream(mount / "system.slice" / "infernix.service" / "memory.stat") << text;
            return cgroup_memory_headroom(mount.string(), "/system.slice/infernix.service");
        };
        write("system.slice", "max", "110000");
        write("system.slice/infernix.service", "110000", "76000");
        const auto downloaded = headroom_with("anon 3000\nfile 72000\nshmem 2000\nfile_mapped 900\nfile_dirty 400\n"
                                              "file_writeback 100\ninactive_anon 1500\nactive_anon 3500\ninactive_file 60000\n"
                                              "active_file 9000\nunevictable 1000\nworkingset_refault_file 7\n");
        require(downloaded == std::optional<std::uint64_t>(110000 - (76000 - (69000 - 500))),
                "the file cache the kernel would drop was counted as memory in use");
        require(headroom_with("inactive_file 300\nactive_file 100\nfile_dirty 500\n") == std::optional<std::uint64_t>(34000),
                "files not yet written were counted as room");
        require(headroom_with("inactive_file 90000\nactive_file 0\n") == std::optional<std::uint64_t>(110000),
                "more cache than the cgroup is charged for gave more room than its limit");
        std::filesystem::remove_all(mount);
    }
}

int main() {
    try {
        test_nominal_and_lend();
        test_ram_control();
        test_ram_monitor();
        test_ram_monitor_reader_failure();
        test_ram_growth_needs_fresh_readings();
        test_ram_monitor_readings_publish_in_order();
        test_full_mode_boundary();
        test_reserve_applied_once();
        test_planned_terms();
        test_commit_limit();
        test_starved_and_describe();
        test_expert_cap();
        test_auto_tier_beside_cap();
        test_fixed_prefix_cache_beside_experts();
        test_resident_weights_host_tier();
        test_pin_room();
        test_display_headroom();
        test_internal_reserve();
        test_sizing();
        test_spill();
        test_control_law();
        test_control_law_sizing_and_spill();
        test_growth_room();
        test_exclusive_tier();
        test_step_trace_reserve();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("qwen4 memory plan checks passed\n");
    return 0;
}
