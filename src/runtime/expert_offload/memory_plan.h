#pragma once

// The startup memory plans of an artifact with offloaded experts (Qwen3.8-Flash-Next,
// docs/maintainer/qwen3_8-flash-next-design.md §19.3.7; Qwen3.5-122B-A10B, docs/maintainer/
// qwen3_5-122b-offload-design.md §11). Host RAM: what the experts may take once a reserve stays
// free for the system and every other allocation the engine will make is planned; one reserve
// covers every pinned allocation.
// Device memory: what the expert frames may take once the fixed allocations, a reserve for
// Infernix's own later allocations and a headroom for the display and other programs are left.

#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "infernix/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::runtime::expert_offload {

inline constexpr std::uint64_t kLedgerGiB = 1ULL << 30;

struct HostMemoryDemand {
    // Physical memory left free for the OS and other programs (--ram-free-mib).
    std::uint64_t reserve = kDefaultRamFreeBytes;
    // Pinned expert banks (all layers).
    std::uint64_t expert_banks = 0;
    // The model's other pinned weights (the token embedding).
    std::uint64_t other_pinned = 0;
    // Pinned and mapped allocations made after the model loads (the Program's buffers).
    std::uint64_t later_pinned = 0;
    // The prefix cache's pinned Host tier (--host-context-mib), pinned when the Program starts.
    std::uint64_t prefix_cache = 0;
    // Large pageable allocations made after planning (the n-gram row cache).
    std::uint64_t pageable = 0;
    // Transient load staging (bounce and upload slots), freed when the load ends.
    std::uint64_t load_staging = 0;
    // The process's pageable growth after planning.
    std::uint64_t process_growth = kLedgerGiB;
    // Page-frame and lock bookkeeping, as a fraction of every pinned byte.
    double lock_overhead = 0.0025;
    // Full mode needs this much beyond the banks, so the system is not run at the reserve's edge.
    std::uint64_t full_margin = kLedgerGiB;
    // --expert-ram-mib: at most this much RAM for the experts (less than full mode needs selects the
    // SSD tier even when more is free). Empty: what the ledger leaves.
    std::optional<std::uint64_t> expert_cap;
    // What this process may still page-lock for the device (pin_room()); empty: no limit beyond
    // RAM. Every pinned allocation draws on it; experts past it are kept resident in pageable RAM
    // for the CPU (the SSD tier's resident records).
    std::optional<std::uint64_t> pin_room;
    // --expert-pin-mib: at most this much of the experts' RAM page-locked (less than the banks
    // selects the SSD tier, the rest resident). Empty: what the pin room leaves.
    std::optional<std::uint64_t> expert_pin_cap;
};

// Page-locking fails just below the adapter's shared system memory (VramSnapshot::shared_system), and the driver's
// own allocations fail a little before that (RTX 5090, shared 76.61 GiB, 2026-12-11: with 75.88 GiB page-locked
// every call worked; at 75.94 GiB creating a stream failed, at 76.00 GiB page-locking was refused, and a refusal
// left the CUDA context unusable). The ledger keeps this much below the shared size.
inline constexpr std::uint64_t kPinRoomMarginBytes = 1ULL << 30;
// What this process may still page-lock: the adapter's shared system memory less what is in use and
// the margin (Windows WDDM, and WSL2 through DXCore); empty where the snapshot does not know the
// shared size (native Linux).
[[nodiscard]] std::optional<std::uint64_t> pin_room(const VramSnapshot& snapshot);

enum class ExpertPlacement : std::uint8_t {
    Full, // every expert bank pinned in RAM
    Tier, // the SSD tier: RAM holds part of the experts; the rest is read from the artifact
};

struct HostMemoryLedger {
    HostMemorySnapshot snapshot;
    HostMemoryDemand demand;
    // Everything but the experts: other and later pins with their lock overhead, pageable caches,
    // staging and growth.
    std::uint64_t planned = 0;
    // What the experts may take (including the pinned part's lock overhead), never more than full
    // mode needs.
    std::uint64_t expert_ram = 0;
    // Full mode's need: the banks with their lock overhead plus the margin.
    std::uint64_t full_need = 0;
    // The SSD tier's split of expert_ram: page-locked slots the device reads (with their lock
    // overhead), and resident pageable records only the CPU reads (beyond the pin room).
    std::uint64_t expert_pinned   = 0;
    std::uint64_t expert_pageable = 0;
    // The pin room or --expert-pin-mib (pin_capped), not RAM, kept the experts from full mode:
    // expert_pageable is the part that could not be pinned.
    bool pin_limited = false;
    bool pin_capped  = false;
    // The commit limit, not physical memory, bounded expert_ram (a small page file).
    bool commit_limited = false;
    // expert_cap bounded expert_ram; the cap asked for more than the ledger leaves (an error).
    bool capped        = false;
    bool cap_too_large = false;
    ExpertPlacement placement = ExpertPlacement::Tier;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
    // One plain line for the console: free RAM and where the experts go (describe() has every term).
    [[nodiscard]] std::string summary() const;
};

[[nodiscard]] HostMemoryLedger plan_host_memory(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand);

// The exclusive RAM layout's tier for an engine whose experts share one record size (ExpertOffload;
// Qwen3.5-122B-A10B design §11.3; Qwen3.8-Flash-Next's Program sizes its own, with its layer walk's stream
// slots and record-size pools): the warm start seeds `seeded` frames and RAM holds every other expert plus
// `shadows`, RAM copies of VRAM experts for what VRAM gives back without a promotion: a prefill's loan of
// `loan_frames`, the copies decode's swaps hold at that moment (a sixteenth of the frames, as Flash-Next
// measured) and the elastic KV's growth of `kv_frames`. The seeds never take the frames the shadows cover, so
// a first loan finds them free.
struct ExclusiveTier {
    std::uint64_t seeded  = 0; // frames the warm start fills at most
    std::uint64_t shadows = 0; // the shadow floor (HostExpertTier::Options::shadow_floor)
    std::uint64_t slots   = 0; // expert slots: every key but the seeds, and the shadows (0: no exclusive tier)
};
// `seed_share`: the share of the frames the warm start would fill without the shadows' bound. Empty when the
// shadows take every frame (the layout would keep nothing out of RAM).
[[nodiscard]] ExclusiveTier plan_exclusive_tier(std::uint64_t keys, std::uint64_t frames, std::uint64_t loan_frames,
                                                std::uint64_t kv_frames, double seed_share);

// ---------------------------------------------------------------- device memory

inline constexpr std::uint64_t kLedgerMiB = 1ULL << 20;
// The margin kept below the OS budget (Windows WDDM). The display headroom applies to device free
// memory only, so a budget below free memory is not stacked on it.
inline constexpr std::uint64_t kVramBudgetMarginBytes = 64 * kLedgerMiB;
// Device memory one CUDA graph executable may take once instantiated (graphs are captured lazily,
// after sizing).
inline constexpr std::uint64_t kGraphExecutableBytes = 4 * kLedgerMiB;

struct VramDemand {
    // --vram-headroom-mib; empty selects it from the display state.
    std::optional<std::uint64_t> headroom;
    // The frame pool shrinks at runtime when the display or another program needs memory. Without
    // that nothing absorbs their growth, so the automatic headroom and the graph reserve are larger.
    bool elastic = false;
    // CUDA graph executables the Program may instantiate after sizing, and what each may take: a fixed
    // pool reserves for all of them (internal_reserve); an elastic one shrinks for them instead.
    std::uint32_t graphs      = 0;
    std::uint64_t graph_bytes = kGraphExecutableBytes;
    // Device allocations still to be made besides the frames (taken from free memory and budget).
    std::uint64_t fixed = 0;
    // One expert frame, and the most frames the residency uses.
    std::uint64_t frame_bytes = 0;
    std::uint32_t max_frames  = 0;
};

struct VramSizing {
    VramSnapshot snapshot;
    VramDemand demand;
    std::uint64_t headroom = 0; // left free for the display and other programs
    std::uint64_t reserve  = 0; // for Infernix's own allocations after sizing (graph executables)
    // What the frames may take; negative when the fixed allocations alone do not fit.
    std::int64_t frame_bytes = 0;
    bool budget_limited      = false; // the OS budget, not free memory, bounded frame_bytes
    std::uint32_t frames     = 0;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
};

// CUDA graph executables a Program instantiates at most: one decode graph per batch size, and with
// speculation a verification graph per batch size and width, and the MTP drafter's catch-up (per
// batch size and width) and draft graphs (per batch size and step), twice with sampled drafts
// (sampled-mtp-drafts: rounds with a sampled row replay a sampling draft graph), or the DFlash2
// drafter's proposal (per batch size) and context catch-up (per batch size and width) graphs.
[[nodiscard]] std::uint32_t graph_bound(std::uint32_t lanes, std::uint32_t max_width, std::uint32_t mtp_draft_tokens,
                                        bool sampled_drafts = false, std::uint32_t dflash2_draft_tokens = 0);
// The headroom left for the display and other programs: the requested one, else 256 MiB without a
// display and, with one (or when unknown), 512 MiB for an elastic pool or 1 GiB for a fixed one.
[[nodiscard]] std::uint64_t display_headroom(DisplayState display, bool elastic, std::optional<std::uint64_t> requested);
// The reserve for Infernix's own allocations after sizing (graph executables, the driver's): 128 MiB
// for an elastic pool, whose shrinks absorb the rest; max(256 MiB, 128 MiB + one allowance per graph)
// for a fixed one.
[[nodiscard]] std::uint64_t internal_reserve(std::uint32_t graphs, std::uint64_t graph_bytes, bool elastic);
// The device memory a reading leaves above `headroom`: min(F - headroom, B - 64 MiB) with F the free device memory
// and B the OS budget less this process's usage (no budget: F's bound alone), as size_expert_frames counts it.
[[nodiscard]] std::int64_t vram_room(const VramSnapshot& snapshot, std::uint64_t headroom) noexcept;
// frame_bytes = min(F - fixed - headroom, B - fixed - 64 MiB) - reserve, with F the device free
// memory and B the OS budget less this process's usage (no budget: F's bound alone); frames =
// clamp(frame_bytes / frame size, 0, max_frames).
[[nodiscard]] VramSizing size_expert_frames(const VramSnapshot& snapshot, const VramDemand& demand);
// What a grow of the expert frames must still leave free: the sizing's headroom and its reserve for Infernix's
// later allocations (the startup sizing's, or VramControl::growth_limit's).
struct GrowthLimit {
    std::uint64_t headroom = 0;
    std::uint64_t reserve  = 0;
};
// The bytes a grow may still map at `snapshot`: size_expert_frames' room with nothing left to allocate,
// min(F - headroom, B - 64 MiB) - reserve. ExpertResidency::resize maps a chunk only while this covers it, so memory
// that went since sizing stops a grow cleanly. Under WDDM F and B need not see another process's memory: with a
// 3 GiB holder in another process the sizing planned as on an empty card, Windows lowered the budget as the card
// filled, and the grow mapped past it until a chunk read as placed in system memory (RTX 5090, 2026-11-17, #68).
[[nodiscard]] std::int64_t growth_room(const VramSnapshot& snapshot, const GrowthLimit& limit) noexcept;
// The startup line for a grow growth_room stopped at `frames` of the `planned`.
[[nodiscard]] std::string short_of_room_line(std::uint32_t frames, std::uint32_t planned);
// The expert cache's pools for these per-layer record strides: one per distinct stride, in increasing stride order,
// each its layer count (the layers of one stride share a pool, ExpertResidency), so an NVFP4 or block-FP8 artifact has
// one.
[[nodiscard]] std::vector<std::uint32_t> frame_pool_layers(std::span<const std::uint64_t> strides);
// The frames each pool backs of `frames` (ExpertResidency::resize): one pool takes them all, up to its limit; several
// give every layer the same count, frames / layers, each up to its limit, so frames mod layers stay unbacked (IQ3_S
// Flash-Next, three pools over 48 layers: 12,710 sized frames back 12,672). `limits`: each pool's most frames.
[[nodiscard]] std::vector<std::uint32_t> split_pool_frames(std::uint32_t frames, std::span<const std::uint32_t> pool_layers,
                                                           std::span<const std::uint32_t> limits);
// The frames a start's expert cache backs of `frames` (split_pool_frames' sum, each pool's limit its layers x `experts`
// less one, as ExpertResidency sets it), which Engine::plan reports.
[[nodiscard]] std::uint32_t backed_pool_frames(std::uint32_t frames, std::span<const std::uint32_t> pool_layers,
                                               std::uint32_t experts);
// The frames a start keeps off size_expert_frames' count before it backs them: every pool maps whole
// chunks of `chunk_bytes`, so one chunk per pool, in frames of `frame_bytes` (ExpertResidency::frame_bytes,
// the average frame). Engine::plan takes the same off its frames. (Without the first pool's chunk the last
// chunk's rounding came out of the headroom: 47 MiB of FP4-Local's 128, 2026-11-13.)
[[nodiscard]] std::uint32_t pool_slack_frames(std::size_t pools, std::uint64_t chunk_bytes,
                                              std::uint64_t frame_bytes) noexcept;
// What an expert cache lends one run (a prefill pass's workspace): the most frames one pool lends with no
// lease out (above the quarter each keeps), and that pool's pitch (ExpertResidency::lend_capacity).
struct LendCapacity {
    std::uint64_t frames = 0, pitch = 0;
    // Whether one run lends `bytes` with a frame to spare.
    [[nodiscard]] bool lends(std::uint64_t bytes) const noexcept { return pitch != 0 && (bytes + pitch - 1) / pitch < frames; }
};
// The same for a cache not built yet of `frames` frames, over the pools these per-layer record strides form
// with `experts` experts a layer, split among them as ExpertResidency::resize splits them (a pool's arena
// taken to hold its limit): the Engine's prefill-chunk fit for the offloaded Qwen3.5, at start and in
// Engine::plan.
[[nodiscard]] LendCapacity lend_capacity(std::span<const std::uint64_t> strides, std::uint32_t experts,
                                         std::uint32_t frames);
// The reproducible route fits its prefill chunk to the frames a launch would size with kNominalInUseBytes
// in use before loading, an attached display's headroom and no OS budget below free memory: a function of
// the GPU, the options and the artifact, not of what other programs held at launch (Flash-Next and the
// offloaded Qwen3.5 alike). Without the launch's figure the snapshot stands. NVML's device-wide figures are
// cleared: they describe this launch's GPU.
inline constexpr std::uint64_t kNominalInUseBytes = 3ULL << 30;
[[nodiscard]] VramSnapshot nominal_snapshot(VramSnapshot snapshot, std::optional<std::uint64_t> in_use_before_load) noexcept;

// The runtime law of an elastic frame pool (design §19.3.7): from the latest snapshot, the pool's
// size and the time, the frame count it should have. Pure and single-threaded; the Program guards
// it. The reserve is spent only by Infernix's own allocations after sizing (graph executables): with
// an OS budget, the growth of this process's usage other than the pool's.
class VramControl {
public:
    // `demand` as sized at startup (elastic); `usage` and `pool_bytes` at that moment.
    VramControl(const VramDemand& demand, std::uint64_t chunk_bytes, std::uint64_t usage, std::uint64_t pool_bytes,
                double grow_delay_seconds = 30.0);

    struct Decision {
        std::uint32_t frames = 0; // the frame count to resize to when `shrink` or `grow` (a grow may keep the count:
                                  // an unevenly mapped pool evened at more bytes)
        bool shrink          = false;
        bool grow            = false;
        bool pressure        = false; // free memory below half the headroom, or the budget exceeded
    };
    // Shrinks at once when free memory falls below half the headroom or this process is over its
    // OS budget, to one chunk below the sizing function's target; grows toward the target once it
    // has stayed two chunks above the pool for the grow delay, by at most four chunks a boundary
    // while rounds run and all at once when `idle`.
    [[nodiscard]] Decision decide(const VramSnapshot& snapshot, std::uint64_t pool_bytes, std::uint32_t frames,
                                  double now_seconds, bool idle);
    // The frame count the sizing function gives now (no hysteresis).
    [[nodiscard]] std::uint32_t target(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    [[nodiscard]] std::uint64_t headroom(DisplayState display) const;
    [[nodiscard]] std::uint64_t reserve_left(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    // What a grow toward the target must still leave (its headroom, the reserve left): the target's own bound,
    // so a grow stopped by memory that went meanwhile does not leave a target the next boundary grows toward.
    [[nodiscard]] GrowthLimit growth_limit(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    // A fixed allocation grew (positive) or shrank by `bytes` since sizing (the elastic KV pool, design
    // §19.3.11): it is not the reserve's use.
    void account_fixed(std::int64_t bytes) noexcept {
        usage_at_sizing_ = static_cast<std::uint64_t>(static_cast<std::int64_t>(usage_at_sizing_) + bytes);
    }
    // The bytes the pools occupy holding `frames` frames (ExpertResidency::bytes_for_frames). Set, the law sizes and
    // compares in those bytes: the target is the most frames whose pools fit the room, and the frames the pool holds
    // count as the most frames its mapped bytes hold evenly, so an unevenly mapped pool's target no longer stops short
    // of the room by its unevenness (GitHub #92, point 3). Unset: frames x the demand's average frame.
    void set_frame_sizing(std::function<std::uint64_t(std::uint32_t)> bytes_for_frames) {
        bytes_for_frames_ = std::move(bytes_for_frames);
    }
    // A grow decided against `at` (the pool then `pool_bytes`) placed a chunk in system memory and gave it back. Until
    // the room the readings give rises two chunks above that reading's, the target holds at the pool's bytes: decide
    // offers no growth and nothing reads it as spare for the elastic KV pool (GitHub #92: without it the engine mapped,
    // spilled and gave back a chunk at every boundary, 269 spills in 50 s beside a VRAM holder).
    void note_spill(const VramSnapshot& at, std::uint64_t pool_bytes);
    // Whether a spill holds growth now (note_spill), for the tests.
    [[nodiscard]] bool spill_held() const noexcept { return spill_mark_ >= 0; }

private:
    [[nodiscard]] std::int64_t frame_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    // frame_bytes less a spill's hold: no more than the pool's bytes while the room stays under the mark.
    [[nodiscard]] std::int64_t offered_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    // The bytes `frames` frames occupy, and its inverse: the most frames (<= max_frames) within `bytes`.
    [[nodiscard]] std::uint64_t bytes_of(std::uint32_t frames) const;
    [[nodiscard]] std::uint32_t frames_within(std::uint64_t bytes) const;

    VramDemand demand_;
    std::uint64_t chunk_;
    std::uint64_t usage_at_sizing_;
    std::uint64_t pool_at_sizing_;
    double grow_delay_;
    double grow_since_ = -1.0; // when the target first stood two chunks above the pool; < 0: not now
    std::function<std::uint64_t(std::uint32_t)> bytes_for_frames_;
    std::int64_t spill_mark_ = -1; // frame_bytes at the last spilled grow (note_spill); < 0: no hold
};

} // namespace infernix::runtime::expert_offload
