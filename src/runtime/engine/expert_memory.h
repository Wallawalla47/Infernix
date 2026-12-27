#pragma once

// The startup memory plans of an Engine whose artifact offloads its routed experts (Qwen3.8-Flash-Next,
// docs/maintainer/qwen3_8-flash-next-design.md §19.3.7; Qwen3.5-122B-A10B, docs/maintainer/
// qwen3_5-122b-offload-design.md §11), around the shared component's ledger functions
// (runtime/expert_offload/memory_plan.h): the RAM ledger before anything is pinned or read, which
// places the experts in RAM or in the SSD tier, and the VRAM check before the weights are read.

#include "core/vram_budget.h"
#include "infernix/types/diagnostics.h"
#include "infernix/types/options.h"
#include "runtime/expert_offload/memory_plan.h"

#include <cstdint>
#include <optional>
#include <string>

namespace infernix::runtime {

// Planning allowance for the Program's pinned and mapped buffers (I/O staging, sampling, the CPU
// expert service's mapped records); the measured total is well below it.
inline constexpr std::uint64_t kProgramPinnedAllowance = 256ULL << 20;
// The materializer's upload slots and direct-read bounce buffer during the load.
inline constexpr std::uint64_t kLoadStagingBytes = 4ULL * (64ULL << 20) + (8ULL << 20);
// Below this many expert frames most routed experts miss the VRAM cache and decode slows down
// markedly (Flash-Next design §19.2).
inline constexpr std::uint32_t kFewExpertFrames = 2048;

// What the artifact's load plan pins: the routed banks and everything else (the token embedding,
// an offloaded vision tower); and whether the routed experts are kept in RAM (offloaded), the only
// case the full layout's margin covers.
struct ExpertPinnedTerms {
    std::uint64_t expert_banks = 0;
    std::uint64_t other_pinned = 0;
    bool experts_in_ram        = false;
};

// The RAM ledger's demand for these options: the reserve (--ram-free-mib), the load plan's pins,
// the Program's allowance, the prefix cache's pinned Host tier (`prefix_cache_bytes`), the load
// staging, the frontend's pageable caches (frontend_cache_bytes), the full layout's margin when the
// experts are kept in RAM, --expert-ram-mib, --expert-pin-mib and what Windows still lets the process
// page-lock for the device. The caller adds a family's own terms (Qwen4's n-gram row cache) before
// planning.
[[nodiscard]] expert_offload::HostMemoryDemand expert_ram_demand(const EngineOptions& options,
                                                                 const ExpertPinnedTerms& pinned,
                                                                 std::uint64_t prefix_cache_bytes,
                                                                 const VramSnapshot& vram);

// The RAM ledger's demand of a model whose weights stay resident in VRAM and pin `pinned_bytes` of RAM (a family's
// automatic Host tier is sized beside it): expert_ram_demand without routed experts or a tier. `weights_pinned`: the
// pins are already taken (a start after the load, or a Model the host kept), so the snapshots the ledger reads count
// them: the RAM available is already short of them and the process's page-lock use (VramSnapshot::nonlocal_usage)
// already holds them, and charging them again as `other_pinned` would shrink the tier by the weights a second time.
// A plan before the load (`weights_pinned` false) reads snapshots without them, so they are charged once, here.
[[nodiscard]] expert_offload::HostMemoryDemand resident_weights_ram_demand(const EngineOptions& options,
                                                                           std::uint64_t pinned_bytes,
                                                                           bool weights_pinned,
                                                                           const VramSnapshot& vram);

struct ExpertRamPlan {
    expert_offload::HostMemoryDemand demand;
    expert_offload::HostMemoryLedger ledger;
    // The SSD tier (ExpertPlacement::Tier): the banks stay in the artifact (LoadOptions::stream_experts).
    bool tier = false;
    // The tier's RAM for the Program's OffloadOptions (zero without the tier): pinned record slots
    // less their lock overhead, resident unpinned records, and the pinned bytes later allocations need.
    std::uint64_t expert_ram_bytes      = 0;
    std::uint64_t expert_unpinned_bytes = 0;
    std::uint64_t later_pinned_bytes    = 0;
};

// Physical RAM a ledger leaves beyond its reserve and everything it planned, the experts included.
[[nodiscard]] std::uint64_t ledger_left_bytes(const expert_offload::HostMemoryLedger& ledger) noexcept;

// The frontend's pageable caches, which grow to their caps after planning (a RAM plan's HostMemoryDemand::pageable
// counts them): the grammar cache, the n-gram archive, and with vision the decoded-media cache and its live items.
[[nodiscard]] std::uint64_t frontend_cache_bytes(const EngineOptions& options) noexcept;

// What the process may still page-lock once a ledger's pins are in place (its other and later pins, its prefix
// cache and its experts' pinned part, with their lock overhead); empty where the snapshot sets no limit.
[[nodiscard]] std::optional<std::uint64_t> ledger_pin_left_bytes(const expert_offload::HostMemoryLedger& ledger) noexcept;

// --host-context-mib auto (the default): the prefix cache's Host tier takes all the RAM a plan made without it leaves
// beyond its reserve (--ram-free-mib, the only headroom: the plan counts the experts, the n-gram table, every other
// pin, the pageable caches' caps and the process's growth), within what may still be page-locked, less the tier's
// lock overhead, in 256 MiB steps and at least kMinAutoHostContextBytes (Qwen3.8-Flash-Next keeps its snapshots
// there, so it always has a tier). --ram-resize auto gives part of it back while other programs need the RAM.
// (Until 2026-11-12 Qwen3.8-Flash-Next took min(8 GiB, 0.4 x left) after Strata v0.2.6, a second margin on top of
// --ram-free-mib, and the Qwen3.5 Programs a fixed 8 GiB.)
inline constexpr std::uint64_t kMinAutoHostContextBytes = 1ULL << 30;
[[nodiscard]] std::uint64_t auto_host_context_bytes(const expert_offload::HostMemoryLedger& ledger) noexcept;
// With --ram-resize auto, the most an automatic Host tier may grow to after the start (it page-locks `startup` then,
// and grows once RAM stays free, RamControl): auto_host_context_bytes for `demand` (planned without the tier, as at
// the start) as if the RAM other programs hold now were free, so the experts keep their place ahead of it, still
// within what the process may page-lock; never below `startup`. The tier's index is sized for it (a few bytes per
// slab); no RAM is taken until a growth.
[[nodiscard]] std::uint64_t auto_host_context_ceiling_bytes(HostMemorySnapshot snapshot,
                                                            const expert_offload::HostMemoryDemand& demand,
                                                            std::uint64_t startup) noexcept;

// --host-context-mib auto beside the plan `demand` (expert_ram_demand's and the family's terms, without the tier): the
// tier's size (auto_host_context_bytes) and, with --ram-resize auto, its growth room (auto_host_context_ceiling_bytes;
// 0 when it has none). `report`: a start's Info line naming the size and the bound that set it, with the ledger at
// Debug (a plan does not report).
struct HostTierSize {
    std::uint64_t bytes   = 0;
    std::uint64_t ceiling = 0;
};
[[nodiscard]] HostTierSize auto_host_tier(const EngineOptions& options, const HostMemorySnapshot& snapshot,
                                          const expert_offload::HostMemoryDemand& demand, bool report);

// The automatic Host tier of a plan whose expert share is capped by the plan itself (Qwen3.8-Flash-Next's exclusive
// RAM layout, HostMemoryDemand::expert_cap set by the instance, not by --expert-ram-mib). The cap is tested before
// the tier exists, and the tier takes at least kMinAutoHostContextBytes however little the cap leaves: where the cap
// fitted with less than that to spare, the plan with the tier no longer holds the cap (cap_too_large), which a start
// reported as a refused --expert-ram-mib. The layout is the plan's own choice, so there it gives way: `keeps_cap`
// false, and `bytes` the tier of the plan without the cap (the plain SSD tier, whose experts take what the tier
// leaves). `demand.prefix_cache` is ignored; a demand without a cap keeps none.
struct AutoHostTier {
    std::uint64_t bytes = 0;
    bool keeps_cap      = true;
};
[[nodiscard]] AutoHostTier plan_auto_host_tier(const HostMemorySnapshot& snapshot,
                                               expert_offload::HostMemoryDemand demand) noexcept;

// The largest prefix cache in RAM that leaves every expert there (auto_host_context_bytes), where the one `demand` names is why
// they do not all fit; empty where they do, or would not without it either.
[[nodiscard]] std::optional<std::uint64_t> host_context_beside_experts(const HostMemorySnapshot& snapshot,
                                                                       expert_offload::HostMemoryDemand demand) noexcept;
// A Warning where host_context_beside_experts names one: a fixed --host-context-mib is set aside before the experts (auto takes
// what they leave). For a start whose RAM is to hold every expert (not the exclusive layout) and whose size is the user's.
void warn_host_context_displaces_experts(const EngineOptions& options, const HostMemorySnapshot& snapshot,
                                         const expert_offload::HostMemoryDemand& demand);

// Plans `demand` against `snapshot`, reports the ledger (an Info summary, Debug details) and refuses
// an --expert-ram-mib the ledger cannot give (std::runtime_error, expert_ram_refusal's message).
// `always_tier`: the banks load as the SSD tier's even where every expert fits in RAM, the ledger's
// share being the tier's budget (an engine that sizes the exclusive RAM layout at start, ExpertOffload).
// A start then calls reserve_expert_working_set; a plan (Engine::plan) does not.
[[nodiscard]] ExpertRamPlan plan_expert_ram(const EngineOptions& options, const expert_offload::HostMemoryDemand& demand,
                                            const HostMemorySnapshot& snapshot, bool always_tier = false);

// The refusal of an --expert-ram-mib that `ledger` cannot give (HostMemoryLedger::cap_too_large);
// empty otherwise.
[[nodiscard]] std::string expert_ram_refusal(const EngineOptions& options, const expert_offload::HostMemoryLedger& ledger);

// A small reserve trims other programs' working sets: asks Windows to keep the process's pageable
// growth (demand.process_growth) resident (a Warning when it will not).
void reserve_expert_working_set(const EngineOptions& options, const expert_offload::HostMemoryDemand& demand);

// The VRAM check before the weights are read: `fixed` (the dense weights and the Program's fixed
// allocations) and the graph reserve for `graphs` executables must leave the expert cache room for
// at least one frame of `frame_bytes`. `elastic`: the expert cache's pool is elastic (an offloaded start on a
// VMM-capable device with the VRAM monitor on), so the graph reserve and the display headroom are an elastic pool's,
// as the Program sizes its frames (expert_frame_demand). size_expert_vram returns the sizing and, when they do not,
// the refusal naming `model` and `contributors`; check_expert_vram throws it (std::runtime_error)
// and warns of fewer than kFewExpertFrames frames.
struct ExpertVramCheck {
    expert_offload::VramSizing sizing;
    std::string refusal; // empty: it fits
};
[[nodiscard]] ExpertVramCheck size_expert_vram(const EngineOptions& options, const std::string& model,
                                               const VramSnapshot& before, std::uint64_t fixed, std::uint32_t graphs,
                                               std::uint64_t frame_bytes, std::uint32_t max_frames, bool elastic,
                                               const std::string& contributors);
[[nodiscard]] expert_offload::VramSizing check_expert_vram(const EngineOptions& options, const std::string& model,
                                                           const VramSnapshot& before, std::uint64_t fixed,
                                                           std::uint32_t graphs, std::uint64_t frame_bytes,
                                                           std::uint32_t max_frames, bool elastic,
                                                           const std::string& contributors);

// An Engine diagnostic, or stderr (Info and above) without an observer.
void report_engine(const EngineOptions& options, DiagnosticLevel level, const std::string& text);
// A start's KernelImagesLoad, finished: how long the kernel images took beside the weight read (nothing when 0).
void report_kernel_images(const EngineOptions& options, double seconds);
void report_diagnostic(const DiagnosticObserver& observer, DiagnosticLevel level, const std::string& text);

} // namespace infernix::runtime
