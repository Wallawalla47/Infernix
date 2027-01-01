#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/engine/model_instance.h"

#include "artifact/safetensors_writer.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

using infernix::EngineOptions;
using infernix::runtime::normalize_engine_options;

} // namespace

int main() {
    int failures = 0;

    // The prefix cache derives every tuning value from the rest of the configuration. With the
    // default (automatic) Host tier at concurrency 2 and a 2048-token chunk: one Device snapshot slot
    // (snapshots restore from the Host tier, and further slots would be KV capacity), 8 taps, ladder max(4096, 2 * 2048) = 4096 and minimum gap
    // max(1024, 2048) = 2048. The snapshot slots are the extra Device StateImages. The size stays
    // unset here: construct_model sizes it once the model's RAM is planned.
    {
        EngineOptions options;
        options.max_concurrency                  = 2;
        options.prefill_chunk                    = 2048;
        const EngineOptions normalized           = normalize_engine_options(options);
        const infernix::ContextCacheOptions& out = normalized.context_cache;
        failures +=
            check(!out.host_capacity_bytes &&
                      out.hybrid.device_snapshot_slots == 1U && out.hybrid.max_new_taps == 8U &&
                      out.hybrid.tap_ladder_tokens == 4096U &&
                      out.hybrid.tap_min_gap_tokens == 2048U,
                  "prefix cache defaults did not derive from concurrency, chunk and Host tier");
    }

    // Without a Host tier Device slots are the only snapshot storage: two spare slots and a
    // two-tap budget. A large chunk coarsens the ladder: max(4096, 2 * 8192) and max(1024, 8192).
    {
        EngineOptions options;
        options.max_concurrency                   = 8;
        options.prefill_chunk                     = 8192;
        options.context_cache.host_capacity_bytes = 0;
        const infernix::ContextCacheOptions out   = normalize_engine_options(options).context_cache;
        failures +=
            check(out.host_capacity_bytes == 0U && out.hybrid.device_snapshot_slots == 10U &&
                      out.hybrid.max_new_taps == 2U && out.hybrid.tap_ladder_tokens == 16384U &&
                      out.hybrid.tap_min_gap_tokens == 8192U,
                  "Device-only prefix cache defaults are wrong");
        // Decision lanes hold no conversation (a decision publishes no endpoint): they add no slot.
        options.decision_lanes = 2;
        failures += check(normalize_engine_options(options).context_cache.hybrid.device_snapshot_slots == 8U,
                          "decision lanes changed the Device-only snapshot slots");
    }
    // RX-1229: a relative prefix cache file is resolved when the Engine starts, so a later change of directory moves
    // neither its save nor its kept SSD file.
    {
        EngineOptions options;
        options.context_cache.hybrid.persistent_file = "relative.cache";
        failures += check(normalize_engine_options(options).context_cache.hybrid.persistent_file ==
                              (std::filesystem::current_path() / "relative.cache").lexically_normal(),
                          "a relative prefix cache file was not resolved at startup");
    }

    // Explicit overrides are kept verbatim.
    {
        EngineOptions options;
        options.max_concurrency                            = 4;
        options.context_cache.hybrid.device_snapshot_slots = 12;
        options.context_cache.hybrid.max_new_taps          = 3;
        options.context_cache.hybrid.tap_ladder_tokens     = 8192;
        options.context_cache.hybrid.tap_min_gap_tokens    = 512;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.hybrid.device_snapshot_slots == 12U &&
                              out.hybrid.max_new_taps == 3U &&
                              out.hybrid.tap_ladder_tokens == 8192U &&
                              out.hybrid.tap_min_gap_tokens == 512U,
                          "explicit prefix cache overrides were not preserved");
    }

    // A disabled cache keeps no snapshot slots and no Host tier, and refuses capacities for them.
    {
        EngineOptions options;
        options.context_cache.enabled           = false;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.host_capacity_bytes == 0U && out.hybrid.device_snapshot_slots == 0U,
                          "a disabled prefix cache kept snapshot or Host capacity");
    }
    for (int variant = 0; variant < 2; ++variant) {
        EngineOptions options;
        options.context_cache.enabled = false;
        if (variant == 0) { options.context_cache.host_capacity_bytes = 1ULL << 30; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 2; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a disabled prefix cache accepted a capacity");
    }

    // The SSD tier (hybrid-prefix-cache-spec §5.7) is off by default; it needs its directory, an
    // enabled cache and a Host tier, on every architecture.
    {
        EngineOptions options;
        failures += check(normalize_engine_options(options).context_cache.ssd_capacity_bytes == 0U,
                          "the SSD tier is on by default");
        for (const auto architecture : {infernix::models::Architecture::Qwen3_5, infernix::models::Architecture::Qwen4}) {
            EngineOptions on;
            on.context_cache.ssd_capacity_bytes = 16ULL << 30U;
            on.context_cache.ssd_directory      = std::filesystem::temp_directory_path();
            const infernix::ContextCacheOptions out = normalize_engine_options(on, architecture).context_cache;
            failures += check(out.ssd_capacity_bytes == (16ULL << 30U) && out.ssd_directory.is_absolute(),
                              "the SSD tier was not kept");
            failures += check(out.ssd_write_bytes_per_hour == infernix::ContextCacheOptions::kDefaultSsdWriteBytesPerHour,
                              "the SSD tier's write budget did not default to 8 GiB an hour");
        }
        for (int variant = 0; variant < 4; ++variant) {
            EngineOptions bad;
            bad.context_cache.ssd_capacity_bytes = 16ULL << 30U;
            bad.context_cache.ssd_directory      = std::filesystem::temp_directory_path();
            if (variant == 0) { bad.context_cache.ssd_directory.clear(); }
            if (variant == 1) { bad.context_cache.host_capacity_bytes = 0; }
            if (variant == 2) { bad.context_cache.enabled = false; }
            if (variant == 3) { bad.context_cache.ssd_directory /= "infernix-missing-directory-for-test"; }
            bool rejected = false;
            try {
                (void)normalize_engine_options(bad);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an unusable SSD tier was accepted");
        }
    }

    // Out-of-range tuning is rejected.
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        if (variant == 0) { options.context_cache.hybrid.device_snapshot_slots = 0; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 65; }
        if (variant == 2) { options.context_cache.hybrid.tap_min_gap_tokens = 16; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "prefix cache normalization accepted an invalid capacity");
    }

    // The Host budget buys whole slabs; it must hold one snapshot (image slabs + tail slab) plus
    // one block. A 2 MiB slab and a 7-slab image need 9 slabs = 18 MiB; 0 disables the tier.
    {
        infernix::models::qwen3_5::detail::HybridHostLayout layout;
        layout.slab_bytes  = 2ULL << 20;
        layout.image_slabs = 7;
        using infernix::models::qwen3_5::detail::hybrid_host_slabs;
        failures += check(hybrid_host_slabs(layout, 0) == 0, "a zero Host budget must disable");
        failures += check(hybrid_host_slabs(layout, 18ULL << 20) == 9U,
                          "the minimum Host budget did not buy exactly one snapshot and a block");
        failures += check(hybrid_host_slabs(layout, (21ULL << 20) - 1U) == 10U,
                          "a Host budget must buy whole slabs");
        bool rejected = false;
        try {
            (void)hybrid_host_slabs(layout, (18ULL << 20) - 1U);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a Host budget below one snapshot was accepted");
    }

    // Qwen3.8-Flash-Next resolves its own defaults: an automatic Host tier (left unset for its RAM plan),
    // no Device snapshot slots (its snapshots are Host-born), the common tap budget; Qwen3.5 keeps C + 1
    // slots beside its automatic Host tier.
    {
        EngineOptions options;
        options.max_concurrency = 2;
        const infernix::ContextCacheOptions qwen4 =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4).context_cache;
        failures += check(!qwen4.host_capacity_bytes &&
                              qwen4.hybrid.device_snapshot_slots == 0U && qwen4.hybrid.max_new_taps == 8U,
                          "Qwen3.8-Flash-Next prefix cache defaults are wrong");
        const infernix::ContextCacheOptions qwen35 = normalize_engine_options(options).context_cache;
        failures += check(!qwen35.host_capacity_bytes && qwen35.hybrid.device_snapshot_slots == 1U,
                          "Qwen3.5 prefix cache defaults changed");
        // With offloaded experts the same: one Device slot beside the Host tier (the frames the others would
        // take; candidates §22 VM-03), and the per-lane rule without a Host tier.
        const infernix::ContextCacheOptions offloaded =
            normalize_engine_options(options, infernix::models::Architecture::Qwen3_5, true).context_cache;
        failures += check(offloaded.hybrid.device_snapshot_slots == 1U,
                          "offloaded Qwen3.5 with a Host tier: one Device snapshot slot");
        EngineOptions no_tier                          = options;
        no_tier.context_cache.host_capacity_bytes      = 0;
        const infernix::ContextCacheOptions device_only =
            normalize_engine_options(no_tier, infernix::models::Architecture::Qwen3_5, true).context_cache;
        failures += check(device_only.hybrid.device_snapshot_slots == 4U,
                          "offloaded Qwen3.5 without a Host tier: C + 2 Device snapshot slots");
        // An explicit size is kept by every model.
        EngineOptions sized                     = options;
        sized.context_cache.host_capacity_bytes = 7500ULL << 20;
        failures += check(normalize_engine_options(sized, infernix::models::Architecture::Qwen4)
                                      .context_cache.host_capacity_bytes == (7500ULL << 20) &&
                              normalize_engine_options(sized).context_cache.host_capacity_bytes == (7500ULL << 20),
                          "an explicit Host tier size must be kept");
        // The automatic size (expert_memory.h): all the RAM the plan leaves beyond --ram-free-mib, the only headroom,
        // within the commit limit and the page-lock room, less its lock overhead, in 256 MiB steps, at least 1 GiB.
        {
            using infernix::runtime::auto_host_context_bytes;
            using infernix::runtime::ledger_left_bytes;
            namespace eo = infernix::runtime::expert_offload;
            constexpr std::uint64_t kMiB = 1ULL << 20, kGiB = 1ULL << 30;
            // A machine like the owner's at FP4-Local's start (2026-11-12): 83.3 GiB free, a 4 GiB reserve, every
            // one of 63.3 GiB of experts in RAM; the old rule (0.4 of what is left, up to 8 GiB) gave 4.5 GiB.
            infernix::HostMemorySnapshot snapshot{.total_physical     = 96 * kGiB,
                                                  .available_physical = 83 * kGiB + 300 * kMiB,
                                                  .available_commit   = 250 * kGiB};
            eo::HostMemoryDemand demand;
            demand.reserve      = 4 * kGiB;
            demand.expert_banks = 63 * kGiB + 300 * kMiB;
            demand.other_pinned = 1400 * kMiB;
            demand.later_pinned = 256 * kMiB;
            demand.pageable     = 512 * kMiB;
            demand.load_staging = 264 * kMiB;
            const eo::HostMemoryLedger full = eo::plan_host_memory(snapshot, demand);
            const std::uint64_t left        = ledger_left_bytes(full);
            const std::uint64_t tier        = auto_host_context_bytes(full);
            failures += check(left > 10 * kGiB && tier <= left && left - tier < 512 * kMiB && tier % (256 * kMiB) == 0,
                              "an automatic Host tier takes the RAM left down to --ram-free-mib");
            eo::HostMemoryDemand with_tier = demand;
            with_tier.prefix_cache         = tier;
            const eo::HostMemoryLedger planned = eo::plan_host_memory(snapshot, with_tier);
            failures += check(planned.placement == eo::ExpertPlacement::Full && planned.expert_ram == full.expert_ram,
                              "an automatic Host tier must not take the experts' RAM");
            // The page-lock room: the experts pin first; the tier takes what is left of the room.
            eo::HostMemoryDemand locked = demand;
            locked.pin_room             = 70 * kGiB;
            const eo::HostMemoryLedger pinned_ledger = eo::plan_host_memory(snapshot, locked);
            const auto pin_left                      = infernix::runtime::ledger_pin_left_bytes(pinned_ledger);
            const std::uint64_t pin_tier             = auto_host_context_bytes(pinned_ledger);
            failures += check(pin_left && *pin_left < left && pin_tier <= *pin_left && *pin_left - pin_tier < 512 * kMiB,
                              "an automatic Host tier stays within the page-lock room");
            // A small page file: the commit limit binds before physical memory.
            infernix::HostMemorySnapshot committed = snapshot;
            committed.available_commit = full.demand.reserve + full.planned + full.expert_ram + 3 * kGiB;
            const std::uint64_t commit_tier = auto_host_context_bytes(eo::plan_host_memory(committed, demand));
            failures += check(commit_tier <= 3 * kGiB && commit_tier >= 2 * kGiB + 512 * kMiB,
                              "an automatic Host tier stays within the commit limit");
            // Nothing left: the 1 GiB floor (Qwen3.8-Flash-Next keeps its snapshots there).
            infernix::HostMemorySnapshot small = snapshot;
            small.available_physical           = 60 * kGiB;
            failures += check(auto_host_context_bytes(eo::plan_host_memory(small, demand)) == kGiB,
                              "an automatic Host tier has a 1 GiB floor");
            // Its growth limit (--ram-resize auto): the size the start would have planned with the RAM other programs
            // hold free (the experts still first), within the page-lock room; never below the startup size.
            {
                using infernix::runtime::auto_host_context_ceiling_bytes;
                // 30 GiB held by others: 96 total, 60 available, 6 resident in this process.
                infernix::HostMemorySnapshot busy = small;
                busy.process_resident             = 6 * kGiB;
                const std::uint64_t startup = auto_host_context_bytes(eo::plan_host_memory(busy, demand));
                infernix::HostMemorySnapshot freed = busy;
                freed.available_physical += 30 * kGiB;
                freed.available_commit += 30 * kGiB;
                const std::uint64_t as_if = auto_host_context_bytes(eo::plan_host_memory(freed, demand));
                const std::uint64_t grown = auto_host_context_ceiling_bytes(busy, demand, startup);
                failures += check(startup == kGiB && as_if > 10 * kGiB && grown == as_if,
                                  "an automatic Host tier may grow into the RAM other programs hold");
                failures += check(eo::plan_host_memory(freed, demand).placement == eo::ExpertPlacement::Full,
                                  "the growth limit leaves the experts their RAM");
                failures += check(auto_host_context_ceiling_bytes(busy, locked, startup) <= *pin_left,
                                  "the growth limit stays within the page-lock room");
                // Nothing held by others (all of it this process's or free): no growth past the start.
                infernix::HostMemorySnapshot alone = busy;
                alone.process_resident             = 36 * kGiB;
                failures += check(auto_host_context_ceiling_bytes(alone, demand, startup) == startup,
                                  "with no RAM held by others the startup size is the most");
                failures += check(auto_host_context_ceiling_bytes(busy, demand, 40 * kGiB) == 40 * kGiB,
                                  "the growth limit is never below the startup size");
            }
            // The frontend's caches the plan counts: the grammar cache, and with vision the media caches.
            EngineOptions frontend;
            failures += check(infernix::runtime::frontend_cache_bytes(frontend) == frontend.grammar_cache_bytes,
                              "without vision the plan counts the grammar cache");
            frontend.enable_vision = true;
            failures += check(infernix::runtime::frontend_cache_bytes(frontend) ==
                                  frontend.grammar_cache_bytes + frontend.media_cache_bytes + frontend.media_live_bytes,
                              "with vision the plan also counts the media caches");
        }
        // The prefill chunk defaults per model: a Qwen4 artifact's is decided at its start by its experts'
        // residency (16,384 offloaded, 4,096 resident; construct_qwen4), so normalization leaves it 0, and its
        // ladder keeps the 4,096-token chunk's spacing (max(4096, 2 * 4096) and max(1024, 4096)); 1,024 for Qwen3.5
        // (ladder max(4096, 2 * 1024), gap max(1024, 1024)).
        const EngineOptions qwen4_options =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4);
        failures += check(qwen4_options.prefill_chunk == 0U && qwen4.hybrid.tap_ladder_tokens == 8192U &&
                              qwen4.hybrid.tap_min_gap_tokens == 4096U,
                          "Qwen3.8-Flash-Next prefill chunk or ladder defaults are wrong");
        failures += check(normalize_engine_options(options).prefill_chunk == 1024U &&
                              qwen35.hybrid.tap_ladder_tokens == 4096U &&
                              qwen35.hybrid.tap_min_gap_tokens == 1024U,
                          "Qwen3.5 prefill chunk or ladder defaults changed");
        // Tool-call holds: on by default, explicit values (zero turns them off) kept, and a disabled
        // cache has none.
        failures += check(qwen35.hybrid.tool_call_hold == infernix::kDefaultToolCallHold &&
                              qwen4.hybrid.tool_call_hold == infernix::kDefaultToolCallHold,
                          "tool-call hold defaults are wrong");
        EngineOptions off = options;
        off.context_cache.hybrid.tool_call_hold = std::chrono::milliseconds{0};
        failures += check(normalize_engine_options(off).context_cache.hybrid.tool_call_hold ==
                              std::chrono::milliseconds{0},
                          "an explicit zero tool-call hold was not kept");
        EngineOptions disabled;
        disabled.context_cache.enabled = false;
        failures += check(normalize_engine_options(disabled).context_cache.hybrid.tool_call_hold ==
                              std::chrono::milliseconds{0},
                          "a disabled prefix cache kept a tool-call hold");
        // Next-turn prefill (hybrid-prefix-cache-spec §7.9): on by default for Qwen3.5, off for Qwen3.8-Flash-Next
        // (and refused on its reproducible route), an explicit zero kept, none without a cache, and a value
        // outside [0, 1 h] refused.
        failures += check(qwen35.hybrid.next_turn_prefill_quiet == infernix::kDefaultNextTurnPrefillQuiet &&
                              qwen4.hybrid.next_turn_prefill_quiet == std::chrono::milliseconds{0},
                          "next-turn prefill defaults are wrong");
        {
            EngineOptions flash_next                                = options;
            flash_next.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{150};
            failures += check(normalize_engine_options(flash_next, infernix::models::Architecture::Qwen4)
                                      .context_cache.hybrid.next_turn_prefill_quiet == std::chrono::milliseconds{150},
                              "Qwen3.8-Flash-Next's explicit next-turn quiet period was not kept");
            flash_next.fast_paths = false;
            bool refused          = false;
            try {
                (void)normalize_engine_options(flash_next, infernix::models::Architecture::Qwen4);
            } catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "Qwen3.8-Flash-Next's reproducible route accepted the next-turn prefill");
        }
        EngineOptions quiet_off                              = options;
        quiet_off.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
        failures += check(normalize_engine_options(quiet_off).context_cache.hybrid.next_turn_prefill_quiet ==
                              std::chrono::milliseconds{0},
                          "an explicit zero next-turn quiet period was not kept");
        failures += check(normalize_engine_options(disabled).context_cache.hybrid.next_turn_prefill_quiet ==
                              std::chrono::milliseconds{0},
                          "a disabled prefix cache kept the next-turn prefill");
        for (int variant = 0; variant < 3; ++variant) {
            EngineOptions bad = options;
            bad.context_cache.hybrid.next_turn_prefill_quiet =
                std::chrono::milliseconds(variant == 0 ? -1 : variant == 1 ? 3'600'001 : 150);
            if (variant == 2) {
                bad                       = EngineOptions{};
                bad.context_cache.enabled = false;
                bad.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{150};
            }
            bool rejected = false;
            try {
                (void)normalize_engine_options(bad);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an unservable next-turn quiet period was accepted");
        }
    }
    // --draft-tokens auto takes the model's most MTP drafts unless given a ceiling (Qwen3.8-Flash-Next 7,
    // Qwen3.5 5); the block drafters take it too (Qwen3.8-Flash-Next's DFlash2 7, the Qwen3.5 planner
    // resolves its blocks). adaptive-mtp and adaptive-dflash are auto's policy, so a fixed length
    // refuses them, and auto without a drafter is refused.
    {
        EngineOptions options;
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens_auto = true;
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen4)
                                      .speculative.draft_tokens == 7U &&
                              normalize_engine_options(options).speculative.draft_tokens == 5U,
                          "--draft-tokens auto did not resolve to the model's most drafts");
        options.speculative.draft_tokens = 3;
        failures += check(normalize_engine_options(options).speculative.draft_tokens == 3U,
                          "an automatic draft length lost its ceiling");
        EngineOptions fixed               = options;
        fixed.speculative.draft_tokens_auto = false;
        fixed.fast_path_candidates        = {infernix::FastPath::AdaptiveMtp};
        bool rejected = false;
        try {
            (void)normalize_engine_options(fixed);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "adaptive-mtp was accepted with a fixed draft length");
        fixed.speculative.backend   = infernix::SpeculativeBackend::DFlash2;
        fixed.fast_path_candidates  = {infernix::FastPath::AdaptiveDFlash};
        rejected = false;
        try {
            (void)normalize_engine_options(fixed);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "adaptive-dflash was accepted with a fixed draft length");
        EngineOptions dflash                  = options;
        dflash.speculative.backend            = infernix::SpeculativeBackend::DFlash2;
        dflash.speculative.draft_tokens       = 0;
        failures += check(normalize_engine_options(dflash).speculative.draft_tokens == 0U &&
                              normalize_engine_options(dflash, infernix::models::Architecture::Qwen4)
                                      .speculative.draft_tokens == 7U,
                          "--draft-tokens auto with DFlash2 did not leave Qwen3.5's block to the planner "
                          "or take Qwen3.8-Flash-Next's 7");
        EngineOptions none          = options;
        none.speculative.backend    = infernix::SpeculativeBackend::None;
        rejected = false;
        try {
            (void)normalize_engine_options(none);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--draft-tokens auto was accepted without a drafter");
    }
    // --expert-tail-skip skips offloaded experts: Qwen3.8-Flash-Next only.
    {
        EngineOptions options;
        options.expert_tail_skip = 7;
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-tail-skip was accepted on Qwen3.5");
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen4).expert_tail_skip == 7U,
                          "--expert-tail-skip did not reach Qwen3.8-Flash-Next");
        options.fast_paths = false;
        rejected           = false;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-tail-skip was accepted on the exact route");
    }
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        options.context_cache.hybrid.tool_call_hold = std::chrono::seconds(variant == 0 ? -1 : 30);
        if (variant == 2) { options.context_cache.enabled = false; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected == (variant != 1), "a tool-call hold was misjudged");
    }
    // Lossy Host state makes a resume depend on eviction, so the exact route refuses it.
    for (const auto precision :
         {infernix::HybridHostStatePrecision::Fp32, infernix::HybridHostStatePrecision::Fp24,
          infernix::HybridHostStatePrecision::Bf16}) {
        for (const bool fast_paths : {true, false}) {
            EngineOptions options;
            options.context_cache.hybrid.host_state_precision = precision;
            options.fast_paths                                = fast_paths;
            bool rejected = false;
            try {
                (void)normalize_engine_options(options);
            } catch (const std::invalid_argument&) { rejected = true; }
            const bool lossy = precision != infernix::HybridHostStatePrecision::Fp32;
            failures += check(rejected == (lossy && !fast_paths),
                              "the exact route misjudged a Host state precision");
        }
    }
    // Qwen3.8-Flash-Next refuses what its binding cannot serve: no Host tier, Device snapshot
    // slots and a packed Host state.
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        if (variant == 0) { options.context_cache.host_capacity_bytes = 0; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 1; }
        if (variant == 2) {
            options.context_cache.hybrid.host_state_precision = infernix::HybridHostStatePrecision::Fp24;
        }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "Qwen3.8-Flash-Next normalization accepted an unservable cache");
    }
    {
        EngineOptions options;
        options.context_cache.enabled = false;
        bool accepted = true;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "Qwen3.8-Flash-Next refused a disabled context cache");
    }

    // The same normalization owns the speculative draft-confidence cut (--spec-min-p): Qwen3.8-Flash-Next's
    // MTP and DFlash2 rounds and Qwen3.5's MTP rounds have it, so every other combination is refused, not
    // ignored.
    for (int variant = 0; variant < 7; ++variant) {
        EngineOptions options;
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_min_p  = variant == 3 ? 1.5F : 0.25F;
        auto architecture                = infernix::models::Architecture::Qwen4;
        if (variant == 1 || variant == 5) { architecture = infernix::models::Architecture::Qwen3_5; }
        if (variant == 2) { options.speculative.backend = infernix::SpeculativeBackend::DFlash; }
        if (variant == 4) { options.speculative.draft_min_p = 0.0F; }
        if (variant == 5 || variant == 6) { options.speculative.backend = infernix::SpeculativeBackend::DFlash2; }
        bool rejected = false;
        try {
            const EngineOptions out = normalize_engine_options(options, architecture);
            failures += check(out.speculative.draft_min_p == options.speculative.draft_min_p,
                              "normalization changed --spec-min-p");
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected == (variant == 2 || variant == 3 || variant == 5),
                          "--spec-min-p was misjudged for its model, backend or range");
    }
    // --vram-headroom-mib with an explicit KV capacity: refused for Qwen3.5 (the headroom is what
    // automatic KV leaves), accepted with offloaded experts (what the expert cache leaves).
    {
        EngineOptions options;
        options.artifact_path       = "model.infernix";
        options.kv_capacity         = infernix::KvCapacityPolicy::explicit_capacity(8192);
        options.vram_headroom_bytes = std::size_t{1} << 30;
        bool rejected               = false;
        try {
            infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen3_5);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--vram-headroom-mib with an explicit KV capacity was accepted on Qwen3.5");
        rejected = false;
        try {
            infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen3_5, true);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(!rejected, "--vram-headroom-mib was refused with offloaded experts");
    }
    // A saved prefix cache belongs to the sidecar as it does to the artifact: adding --ablate, or changing the sidecar
    // file, changes the fingerprint, so KV saved without the cut (or with another) is never reused under it.
    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix_ablate_fingerprint_test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        EngineOptions options;
        options.artifact_path = "model.infernix";
        const cudaDeviceProp device{};
        const std::string plain = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
        const auto path = dir / "cut.safetensors";
        options.ablate_sidecar_path = path;
        const auto write = [&](double alpha) {
            infernix::test::safetensors_writer::write(path, {{"direction", "F32", {1, 8}, {1,0,0,0,0,0,0,0}}},
                [&](nlohmann::json& header) {
                    nlohmann::json config = {{"generation", {{"source", "test"}}}, {"alpha_per_layer", {{"1", alpha}}}};
                    header["__metadata__"] = {{"format", "ablate-direction-v3"}, {"config", config.dump()}};
                });
        };
        const auto fingerprint = [&](const auto& binding) {
            return infernix::runtime::hybrid_cache_fingerprint(options, "sig", device, infernix::runtime::ablation_identity(&binding));
        };
        write(1.0);
        const auto first = infernix::models::bind_ablate(path, 4, 8);
        const auto cut = fingerprint(first);
        const auto stamp = std::filesystem::last_write_time(path);
        const auto size = std::filesystem::file_size(path);
        write(2.0);
        std::filesystem::last_write_time(path, stamp);
        const auto second = infernix::models::bind_ablate(path, 4, 8);
        const auto recut = fingerprint(second);
        failures += check(size == std::filesystem::file_size(path) && cut == fingerprint(first),
                          "prefix identity did not follow the already loaded operands");
        failures += check(plain != cut, "--ablate left the saved prefix cache's fingerprint unchanged");
        failures += check(cut != recut, "a changed sidecar file left the saved prefix cache's fingerprint unchanged");
        failures += check(cut.find("cut.safetensors") != std::string::npos, "the fingerprint does not name the sidecar file");
        // --dynamic-ablation keeps cut state under the cut's keys where an always-on cut keeps it under the plain keys:
        // a cache saved always-on is not one under the gate, nor the reverse.
        options.dynamic_ablation  = true;
        const std::string dynamic = fingerprint(second);
        failures += check(dynamic != recut, "--dynamic-ablation left the saved prefix cache's fingerprint unchanged");
        std::filesystem::remove_all(dir);
    }
    // A saved prefix cache names an adapter's configuration by content (candidates RX-404): an edit that keeps the file's
    // size and time (alpha 8 -> 4, a different scale on every module) is another adapter, in the folder and weights-file
    // forms of --lora and for --loop-adapter; an untouched adapter keeps its fingerprint.
    {
        namespace fs                  = std::filesystem;
        const fs::path dir            = fs::temp_directory_path() / "infernix_adapter_fingerprint_test";
        fs::remove_all(dir);
        fs::create_directories(dir / "lora");
        fs::create_directories(dir / "loop");
        std::ofstream(dir / "lora" / "adapter_model.safetensors", std::ios::binary) << std::string(64, '\0');
        std::ofstream(dir / "loop" / "ckpt_x.safetensors", std::ios::binary) << std::string(64, '\0');
        const auto write_config = [](const fs::path& file, const std::string& body, fs::file_time_type when) {
            std::ofstream(file, std::ios::binary | std::ios::trunc) << body;
            fs::last_write_time(file, when);
        };
        EngineOptions options;
        options.artifact_path = "model.infernix";
        const cudaDeviceProp device{};
        const fs::file_time_type kept = fs::last_write_time(dir / "lora" / "adapter_model.safetensors");
        const auto fingerprint        = [&] { return infernix::runtime::hybrid_cache_fingerprint(options, "sig", device); };
        for (const bool folder : {true, false}) {
            options = EngineOptions{};
            options.artifact_path = "model.infernix";
            options.lora_path     = folder ? dir / "lora" : dir / "lora" / "adapter_model.safetensors";
            const fs::path config = dir / "lora" / "adapter_config.json";
            const std::string form = folder ? " (folder)" : " (weights file)";
            write_config(config, "{\"lora_alpha\": 8}", kept);
            const std::string alpha8 = fingerprint();
            write_config(config, "{\"lora_alpha\": 4}", kept);
            const std::string alpha4 = fingerprint();
            write_config(config, "{\"lora_alpha\": 8}", kept);
            failures += check(alpha8 != alpha4, ("a same-size, same-time --lora configuration edit kept the fingerprint" + form).c_str());
            failures += check(alpha8 == fingerprint(), ("an unchanged --lora adapter changed the fingerprint" + form).c_str());
        }
        options = EngineOptions{};
        options.artifact_path     = "model.infernix";
        options.loop_adapter_path = dir / "loop";
        const fs::path loop_config = dir / "loop" / "ckpt_x.json";
        write_config(loop_config, "{\"lora_alpha\": 8}", kept);
        const std::string loop8 = fingerprint();
        write_config(loop_config, "{\"lora_alpha\": 4}", kept);
        failures += check(loop8 != fingerprint(), "a same-size, same-time loop adapter configuration edit kept the fingerprint");
        fs::remove_all(dir);
    }
    // RX-1262: a caller that names no build still binds its cache to one (the running executable); a named build is
    // taken as given.
    {
        EngineOptions options;
        options.artifact_path = "model.infernix";
        const cudaDeviceProp device{};
        const std::string unnamed = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
        failures += check(unnamed.find(";build=;") == std::string::npos && unnamed.find(";build=exe=") != std::string::npos,
                          "a cache with no caller identity was bound to no build");
        options.context_cache.hybrid.persistent_identity = "serve-build-1";
        const std::string named = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
        failures += check(named.find(";build=serve-build-1;") != std::string::npos,
                          "a caller's build identity was not taken as given");
    }
    // RX-1310: an original prompt-attention kernel names its own cache where it runs (its KV format), and nowhere else.
    {
        EngineOptions options;
        options.artifact_path = "model.infernix";
        const cudaDeviceProp device{};
        const auto fingerprint = [&] { return infernix::runtime::hybrid_cache_fingerprint(options, "sig", device); };
        for (const auto [kv, nvfp4] : {std::pair{infernix::KvCacheStorage::Nvfp4Group16, true}, std::pair{infernix::KvCacheStorage::Int8Group64, false}}) {
            options.kv_cache                      = kv;
            options.original_nvfp4_prefill_kernel = false;
            options.original_int8_prefill_kernel  = false;
            const std::string fast                = fingerprint();
            (nvfp4 ? options.original_nvfp4_prefill_kernel : options.original_int8_prefill_kernel) = true;
            failures += check(fingerprint() != fast, "an original prefill kernel kept the fast kernel's prefix-cache fingerprint");
        }
        options.kv_cache                      = infernix::KvCacheStorage::BFloat16;
        options.original_nvfp4_prefill_kernel = false;
        const std::string bf16                = fingerprint();
        options.original_nvfp4_prefill_kernel = true;
        failures += check(fingerprint() == bf16, "an inert original-kernel flag changed the BF16-KV fingerprint");
        // RX-1332: prefill groups off names its own cache on the fast route, and not on the exact route.
        options.original_nvfp4_prefill_kernel = false;
        options.prefill_groups                = false;
        failures += check(fingerprint() != bf16, "prefill groups off kept the grouped cache's fingerprint");
        options.fast_paths     = false;
        options.prefill_groups = true;
        const std::string exact = fingerprint();
        options.prefill_groups  = false;
        failures += check(fingerprint() == exact, "prefill groups off changed the exact route's fingerprint");
    }
    // Neighbouring YaRN factors rotate long-context rows differently (candidates RX-90: 107 of 4,096 rows at 1.25 and
    // the next float), so a cache saved under one is not the other's; the same factor names the same file.
    {
        EngineOptions options;
        options.artifact_path = "model.infernix";
        const cudaDeviceProp device{};
        for (const float factor : {1.0F, 1.25F, 2.0F, 3.0F}) {
            options.rope_yarn_factor  = factor;
            const std::string at      = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
            options.rope_yarn_factor  = std::nextafter(factor, 4.0F);
            const std::string next    = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
            options.rope_yarn_factor  = factor;
            const std::string again   = infernix::runtime::hybrid_cache_fingerprint(options, "sig", device);
            failures += check(at != next, ("YaRN factor " + std::to_string(factor) +
                                           " and the next float share a saved prefix cache's fingerprint")
                                              .c_str());
            failures += check(at == again, "one YaRN factor gave two fingerprints");
        }
    }
    // --no-cuda-graph: Qwen3.8-Flash-Next's Program reads no use_cuda_graph, so its generation start refuses the flag
    // instead of ignoring it; its lossless route (eager already), a scoring start (no rounds) and Qwen3.5 accept it.
    {
        EngineOptions options;
        options.artifact_path  = "model.infernix";
        options.use_cuda_graph = false;
        const auto refused = [&](const EngineOptions& o, infernix::models::Architecture architecture, bool offloaded) {
            try {
                infernix::runtime::validate_engine_options(o, architecture, offloaded);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find("--no-cuda-graph") != std::string::npos;
            }
            return false;
        };
        failures += check(refused(options, infernix::models::Architecture::Qwen4, true),
                          "--no-cuda-graph was accepted on a Qwen3.8-Flash-Next generation start, which ignores it");
        failures += check(!refused(options, infernix::models::Architecture::Qwen3_5, false) &&
                              !refused(options, infernix::models::Architecture::Qwen3_5Moe, true),
                          "--no-cuda-graph was refused on a Qwen3.5-family start, which honours it");
        EngineOptions lossless = options;
        lossless.lossless      = true;
        lossless.fast_paths    = false;
        EngineOptions scoring  = options;
        scoring.purpose        = infernix::EnginePurpose::CausalScoring;
        failures += check(!refused(lossless, infernix::models::Architecture::Qwen4, true) &&
                              !refused(scoring, infernix::models::Architecture::Qwen4, true),
                          "--no-cuda-graph was refused on Qwen3.8-Flash-Next's lossless route or a scoring start");
    }
    // --ablate: every architecture takes it (Qwen3.5, Qwen3.5-MoE, Qwen3.8-Flash-Next).
    {
        EngineOptions options;
        options.artifact_path       = "model.infernix";
        options.ablate_sidecar_path = "sidecar.json";
        for (const auto architecture : {infernix::models::Architecture::Qwen3_5, infernix::models::Architecture::Qwen3_5Moe,
                                        infernix::models::Architecture::Qwen4}) {
            bool rejected = false;
            try {
                infernix::runtime::validate_engine_options(options, architecture,
                                                           architecture == infernix::models::Architecture::Qwen4);
            } catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find("--ablate") != std::string::npos;
            }
            failures += check(!rejected, "--ablate was refused for an architecture that takes it");
        }
        // The lossless route is refused before anything loads, not when the forward is built.
        options.lossless = true;
        bool rejected    = false;
        try {
            infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen4, true);
        } catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find("--lossless") != std::string::npos;
        }
        failures += check(rejected, "--ablate with --lossless was not refused at validation");
        // --dynamic-ablation: Inkling 2's, the Qwen4 family's and the dense Qwen3.5 Program's (Qwen3.8-27B) gate their
        // lanes; Qwen3.5 MoE refuses it, the dense Program refuses it with a loop adapter, and every family without
        // --ablate.
        options.lossless         = false;
        options.dynamic_ablation = true;
        const auto dynamic_refused = [&](const EngineOptions& o, infernix::models::Architecture architecture) {
            try {
                infernix::runtime::validate_engine_options(o, architecture,
                                                           architecture == infernix::models::Architecture::Qwen4);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find("--dynamic-ablation") != std::string::npos;
            }
            return false;
        };
        failures += check(dynamic_refused(options, infernix::models::Architecture::Qwen3_5Moe),
                          "--dynamic-ablation was not refused by name on a model that does not gate");
        failures += check(!dynamic_refused(options, infernix::models::Architecture::Qwen3_5),
                          "--dynamic-ablation with --ablate was refused on the dense Qwen3.5 Program");
        EngineOptions looped     = options;
        looped.loop_adapter_path = "loop.safetensors";
        failures += check(dynamic_refused(looped, infernix::models::Architecture::Qwen3_5),
                          "--dynamic-ablation with --loop-adapter was not refused on the dense Qwen3.5 Program");
        failures += check(!dynamic_refused(options, infernix::models::Architecture::Qwen4),
                          "--dynamic-ablation with --ablate was refused on the Qwen4 family");
        EngineOptions bare = options;
        bare.ablate_sidecar_path.clear();
        failures += check(dynamic_refused(bare, infernix::models::Architecture::Qwen4),
                          "--dynamic-ablation without --ablate was not refused by name");
    }
    // --draft-tokens auto on a Qwen3.5 artifact with offloaded experts: MTP keeps its drafter (its gated
    // drafts beat plain decode there), DFlash2 decodes without one (no policy beat plain decode); a fixed
    // length keeps its drafter.
    {
        EngineOptions options;
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens_auto = true;
        const EngineOptions mtp = normalize_engine_options(options, infernix::models::Architecture::Qwen3_5, true);
        failures += check(mtp.speculative.backend == infernix::SpeculativeBackend::Mtp && mtp.speculative.draft_tokens_auto,
                          "--draft-tokens auto lost the MTP drafter with offloaded experts");
        options.speculative.backend = infernix::SpeculativeBackend::DFlash2;
        const EngineOptions block = normalize_engine_options(options, infernix::models::Architecture::Qwen3_5, true);
        failures += check(block.speculative.backend == infernix::SpeculativeBackend::None &&
                              !block.speculative.draft_tokens_auto && block.speculative.draft_tokens == 0,
                          "--draft-tokens auto kept the DFlash2 drafter with offloaded experts");
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens_auto = false;
        options.speculative.draft_tokens      = 1;
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen3_5, true)
                                  .speculative.backend == infernix::SpeculativeBackend::Mtp,
                          "a fixed draft length lost its drafter with offloaded experts");
    }
    // --spec auto: the Engine picks the drafter from the artifact (Qwen3.8-Flash-Next: DFlash2 with a
    // --draft-model, else MTP; the Qwen3.5 family's measured order) before normalization, which refuses
    // an unresolved auto; without a drafter it decodes plain and drops every drafter setting.
    {
        using infernix::SpeculativeBackend;
        using infernix::models::Architecture;
        using infernix::runtime::resolve_auto_speculative_backend;
        const infernix::models::qwen3_5::BundledDrafters mtp_dflash2{.mtp = true, .dflash2 = true};
        EngineOptions options;
        options.speculative.backend_auto      = true;
        options.speculative.draft_tokens_auto = true;
        options.speculative.proposal_head     = infernix::ProposalHead::Optimized;
        const auto resolved = [&](EngineOptions in, Architecture architecture, bool offloaded,
                                  const infernix::models::qwen3_5::BundledDrafters& drafters,
                                  const std::vector<std::filesystem::path>& companions = {}) {
            resolve_auto_speculative_backend(in, architecture, offloaded, drafters, companions);
            return in;
        };
        EngineOptions flash_next_dflash2           = options;
        flash_next_dflash2.speculative.draft_model = "drafter.infernix";
        const EngineOptions with_drafter           = resolved(flash_next_dflash2, Architecture::Qwen4, false, {.mtp = true});
        const EngineOptions without_drafter        = resolved(options, Architecture::Qwen4, false, {.mtp = true});
        failures += check(with_drafter.speculative.backend == SpeculativeBackend::DFlash2 &&
                              !with_drafter.speculative.backend_auto &&
                              without_drafter.speculative.backend == SpeculativeBackend::Mtp &&
                              without_drafter.speculative.draft_tokens_auto &&
                              without_drafter.speculative.proposal_head == infernix::ProposalHead::Optimized,
                          "--spec auto on Qwen3.8-Flash-Next did not take DFlash2 with --draft-model, else MTP");
        // A companion found alone beside the artifact is taken; several, none and the lossless route fall back.
        const EngineOptions beside = resolved(options, Architecture::Qwen4, false, {.mtp = true}, {"dir/drafter.infernix"});
        failures += check(beside.speculative.backend == SpeculativeBackend::DFlash2 &&
                              beside.speculative.draft_model == std::filesystem::path("dir/drafter.infernix"),
                          "--spec auto did not take the DFlash2 companion beside the artifact");
        const EngineOptions two = resolved(options, Architecture::Qwen4, false, {.mtp = true}, {"a.infernix", "b.infernix"});
        failures += check(two.speculative.backend == SpeculativeBackend::Mtp && two.speculative.draft_model.empty(),
                          "--spec auto chose between two DFlash2 companions instead of falling back to MTP");
        const EngineOptions no_mtp = resolved(options, Architecture::Qwen4, false, {});
        failures += check(no_mtp.speculative.backend == SpeculativeBackend::None && !no_mtp.speculative.draft_tokens_auto,
                          "--spec auto without a companion or an MTP drafter did not decode plain");
        EngineOptions lossless = flash_next_dflash2;
        lossless.lossless      = true;
        const EngineOptions exact = resolved(lossless, Architecture::Qwen4, false, {.mtp = true});
        failures += check(exact.speculative.backend == SpeculativeBackend::None && exact.speculative.draft_model.empty() &&
                              resolved(lossless, Architecture::Qwen3_5, false, mtp_dflash2).speculative.backend ==
                                  SpeculativeBackend::None,
                          "--spec auto speculated on the lossless route");
        failures += check(resolved(options, Architecture::Qwen3_5, false, mtp_dflash2).speculative.backend ==
                                  SpeculativeBackend::DFlash2 &&
                              resolved(options, Architecture::Qwen3_5, true, mtp_dflash2).speculative.backend ==
                                  SpeculativeBackend::Mtp,
                          "--spec auto on a Qwen3.5 artifact did not take its measured drafter");
        EngineOptions trees                    = options;
        trees.speculative.draft_tree_auto      = true;
        trees.speculative.ngram_draft_tokens_auto = true;
        const EngineOptions plain = resolved(trees, Architecture::Qwen3_5, false, {});
        failures += check(plain.speculative.backend == SpeculativeBackend::None && !plain.speculative.backend_auto &&
                              !plain.speculative.draft_tokens_auto &&
                              plain.speculative.proposal_head == infernix::ProposalHead::Full &&
                              !plain.speculative.draft_tree_auto && !plain.speculative.ngram_draft_tokens_auto,
                          "--spec auto without a drafter kept drafter settings");
        failures += check(normalize_engine_options(plain).speculative.backend == SpeculativeBackend::None &&
                              normalize_engine_options(resolved(options, Architecture::Qwen3_5, false, mtp_dflash2))
                                      .speculative.backend == SpeculativeBackend::DFlash2,
                          "a resolved --spec auto did not normalize");
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an unresolved --spec auto was normalized");
        for (const bool fixed : {true, false}) {
            EngineOptions bad = options;
            if (fixed) {
                bad.speculative.draft_tokens_auto = false;
                bad.speculative.draft_tokens      = 3;
            } else {
                bad.speculative.draft_min_p = 0.5F;
            }
            rejected = false;
            try {
                (void)resolved(bad, Architecture::Qwen3_5, false, mtp_dflash2);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, fixed ? "--spec auto was resolved with a fixed draft length"
                                              : "--spec auto was resolved with --spec-min-p");
        }
        EngineOptions scoring = options;
        scoring.purpose       = infernix::EnginePurpose::CausalScoring;
        failures += check(normalize_engine_options(resolved(scoring, Architecture::Qwen3_5, false, mtp_dflash2))
                                  .speculative.backend == SpeculativeBackend::None,
                          "causal scoring did not drop --spec auto");
    }

    // ProposalHead::Auto (the default) resolves to the head measured fastest for the drafter the start runs: the
    // proposal head where the artifact carries one, the screened full head under DFlash2 on a 5,120-wide FP8 or NVFP4
    // head, the full head on the offloaded-expert Qwen3.5 artifacts, without a drafter and for scoring; an explicit
    // choice stays.
    {
        using infernix::ProposalHead;
        using infernix::SpeculativeBackend;
        using infernix::models::Architecture;
        using infernix::runtime::ArtifactHeads;
        const auto head = [](SpeculativeBackend backend, Architecture architecture, bool offloaded,
                             const ArtifactHeads& heads, ProposalHead asked = ProposalHead::Auto,
                             infernix::EnginePurpose purpose = infernix::EnginePurpose::Generation) {
            EngineOptions options;
            options.purpose                    = purpose;
            options.speculative.backend        = backend;
            options.speculative.draft_tokens   = backend == SpeculativeBackend::None ? 0U : 3U;
            options.speculative.proposal_head  = asked;
            if (architecture == Architecture::Qwen4 && backend == SpeculativeBackend::DFlash2) {
                options.speculative.draft_model = "drafter.infernix";
            }
            return normalize_engine_options(options, architecture, offloaded, heads).speculative.proposal_head;
        };
        const ArtifactHeads proposal{.proposal = true, .proposal_indexed = true};
        const ArtifactHeads screened{.proposal = true, .proposal_indexed = true, .screened_target = true};
        const ArtifactHeads flash_next{.proposal = true, .proposal_indexed = true, .flash_next = true};
        failures += check(EngineOptions{}.speculative.proposal_head == ProposalHead::Auto,
                          "the drafting head is not chosen automatically by default");
        failures += check(head(SpeculativeBackend::DFlash2, Architecture::Qwen3_5, false, screened) == ProposalHead::Full &&
                              head(SpeculativeBackend::DFlash2, Architecture::Qwen3_5, false, proposal) ==
                                  ProposalHead::Optimized &&
                              head(SpeculativeBackend::Mtp, Architecture::Qwen3_5, false, screened) ==
                                  ProposalHead::Optimized &&
                              head(SpeculativeBackend::DFlash, Architecture::Qwen3_5, false, proposal) ==
                                  ProposalHead::Optimized,
                          "Qwen3.5: the screened 27B head under DFlash2, else the proposal head");
        failures += check(head(SpeculativeBackend::Mtp, Architecture::Qwen3_5, true, proposal) == ProposalHead::Full,
                          "an offloaded-expert Qwen3.5 artifact drafted from the proposal head");
        failures += check(head(SpeculativeBackend::DFlash2, Architecture::Qwen4, false, proposal) ==
                                  ProposalHead::Optimized &&
                              head(SpeculativeBackend::Mtp, Architecture::Qwen4, false, proposal) ==
                                  ProposalHead::Optimized &&
                              head(SpeculativeBackend::DFlash2, Architecture::Qwen4, false,
                                   ArtifactHeads{.proposal = true}) == ProposalHead::Full,
                          "Qwen4: the indexed proposal head under MTP and DFlash2");
        failures += check(head(SpeculativeBackend::DFlash2, Architecture::Qwen4, false, flash_next) == ProposalHead::Full &&
                              head(SpeculativeBackend::Mtp, Architecture::Qwen4, false, flash_next) ==
                                  ProposalHead::Optimized,
                          "Qwen4 with offloaded experts (Flash-Next): the full head under DFlash2, the proposal head "
                          "under MTP");
        failures += check(head(SpeculativeBackend::DFlash2, Architecture::Qwen3_5, false, {}) == ProposalHead::Full &&
                              head(SpeculativeBackend::None, Architecture::Qwen3_5, false, proposal) ==
                                  ProposalHead::Full &&
                              head(SpeculativeBackend::None, Architecture::Qwen3_5, false, proposal, ProposalHead::Auto,
                                   infernix::EnginePurpose::CausalScoring) == ProposalHead::Full,
                          "the proposal head without one in the artifact, without a drafter or for scoring");
        failures += check(head(SpeculativeBackend::DFlash2, Architecture::Qwen3_5, false, proposal, ProposalHead::Full) ==
                                  ProposalHead::Full &&
                              head(SpeculativeBackend::DFlash2, Architecture::Qwen3_5, false, screened,
                                   ProposalHead::Optimized) == ProposalHead::Optimized,
                          "an explicit drafting head was replaced");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
