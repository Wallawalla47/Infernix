#pragma once

#include "infernix/types.h"
#include "runtime/contract/resources.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace infernix::runtime {

enum class ReclaimProgress : std::uint8_t { Blocked, Changed, Transferring };

// Engine-side driver of the prefix cache (docs/maintainer/hybrid-prefix-cache-spec.md §8).
// Retention policy lives in the Program's prefix index: sources are quotes of its block tree and
// reclamation evicts its cached Device blocks. A pause publishes the lane's state at its frontier;
// the paused request resumes from the deepest state the tree then holds on its ledger (that
// snapshot, while it is cached), by Replay past it.
template <class Model>
class HybridResourceManager {
public:
    using Program = typename Model::Program;
    using Base    = typename Model::RequestBasePlan;
    using Source  = typename Model::SourceCandidate;
    using Resume  = typename Model::ResumeState;

    // The tree's quotes in preference order (its chosen path, then a root start; a root start
    // alone without a prefix cache). A paused request (`resume`) is quoted over its ledger, never
    // past its paused frontier. Empty while a prefilling sibling is about to publish the snapshot
    // this request should resume from.
    [[nodiscard]] std::vector<Source> candidates(Program& program, const Base& base, const Resume* resume) {
        return program.hybrid_sources(base, resume);
    }

    [[nodiscard]] ReclaimProgress reclaim(Program& program, ContextResourceUsage shortage) {
        if (program.has_context_transaction()) { return ReclaimProgress::Transferring; }
        return program.hybrid_reclaim(shortage) ? ReclaimProgress::Changed
                                                : ReclaimProgress::Blocked;
    }

    // A queued request waiting to bind.
    struct PrefetchTarget {
        std::uint64_t id = 0;
        const Base* base = nullptr;
        // The request's place among the queue's live (not cancelled) waiters, before those no admission pass has
        // planned yet are skipped: 0 is the FIFO head, the only target that may displace held cache blocks. A
        // planned waiter behind an unplanned head is not the head (RX-997).
        std::size_t position = 0;
    };

    // The queued requests' Host-only blocks are copied into spare Device cache while they wait
    // (hybrid-prefix-cache-spec §6.6), in `targets` order: the FIFO head first, and a later one only from room
    // no waiting request's blocks hold. One batch is in flight at a time, so the first target with blocks
    // left to copy takes it. Matching a long prompt walks its path, so a target is tried again only after
    // progress on its last attempt or with more room.
    void prefetch_waiting(Program& program, std::span<const PrefetchTarget> targets) {
        if (program.has_context_transaction()) { return; }
        std::erase_if(prefetch_, [&](const PrefetchState& state) {
            return std::none_of(targets.begin(), targets.end(),
                                [&](const PrefetchTarget& target) { return target.id == state.id; });
        });
        prefetch_retry_ = false;
        for (std::size_t rank = 0; rank < targets.size(); ++rank) {
            const PrefetchTarget& target = targets[rank];
            auto state = std::find_if(prefetch_.begin(), prefetch_.end(),
                                      [&](const PrefetchState& entry) { return entry.id == target.id; });
            if (state == prefetch_.end()) {
                prefetch_.push_back(PrefetchState{.id = target.id});
                state = std::prev(prefetch_.end());
            } else if (!state->retry && state->spare_only == (target.position != 0) && program.hybrid_prefetch_room() <= state->room) {
                // (A target promoted to the head is tried again: the head's eligibility is broader than a later
                // one's, so the same room can serve it now, DR-953.)
                continue;
            }
            state->spare_only = target.position != 0;
            const std::optional<std::uint32_t> started =
                program.hybrid_prefetch(*target.base, target.position != 0);
            // A prefetch still in flight, or one that copied blocks, may leave more to copy.
            state->retry = !started || *started != 0;
            state->room  = program.hybrid_prefetch_room();
            if (state->retry) {
                prefetch_retry_ = true;
                break;
            }
        }
    }

    // Whether the last pass left more to copy (a batch in flight, or one that copied blocks): the Engine then
    // asks again each cycle, so a request that waits through long decodes has its whole Host-only path copied,
    // not one batch per admission event. One flag read a cycle otherwise.
    [[nodiscard]] bool prefetch_continues() const noexcept { return prefetch_retry_; }

    void populate_runtime_stats(Program& program, RuntimeStats& out) const noexcept {
        const auto hybrid              = program.hybrid_stats();
        out.hybrid_cached_blocks       = hybrid.device_resident_blocks;
        out.hybrid_evictable_blocks    = hybrid.device_evictable_blocks;
        out.hybrid_tree_blocks         = hybrid.nodes;
        out.hybrid_snapshots           = hybrid.snapshots;
        out.hybrid_host_capacity_bytes = hybrid.host_slab_bytes * hybrid.host_slabs;
        out.hybrid_host_used_bytes =
            hybrid.host_slab_bytes * (hybrid.host_slabs - hybrid.host_free_slabs);
        out.hybrid_snapshot_hits           = hybrid.snapshot_hits;
        out.hybrid_reused_tokens           = hybrid.reused_tokens;
        out.hybrid_blocks_inserted         = hybrid.blocks_inserted;
        out.hybrid_blocks_reattached       = hybrid.blocks_reattached;
        out.hybrid_blocks_duplicate        = hybrid.blocks_duplicate;
        out.hybrid_taps_created            = hybrid.taps_created;
        out.hybrid_taps_skipped            = hybrid.taps_skipped;
        out.hybrid_endpoints_created       = hybrid.endpoints_created;
        // Publication refusals and retries: each counter from a cache that keeps it (Qwen3.5's all of them; Flash-Next's
        // taps_retried), 0 from the others. One gate for the group published Flash-Next's retried taps as 0.
        if constexpr (requires { hybrid.taps_skipped_no_slot; }) {
            out.hybrid_taps_skipped_no_slot = hybrid.taps_skipped_no_slot;
        }
        if constexpr (requires { hybrid.taps_retried; }) { out.hybrid_taps_retried = hybrid.taps_retried; }
        if constexpr (requires { hybrid.endpoints_skipped; }) { out.hybrid_endpoints_skipped = hybrid.endpoints_skipped; }
        if constexpr (requires { hybrid.host_image_write_refusals; }) {
            out.hybrid_host_image_write_refusals = hybrid.host_image_write_refusals;
        }
        if constexpr (requires { hybrid.host_block_write_refusals; }) {
            out.hybrid_host_block_write_refusals = hybrid.host_block_write_refusals;
        }
        if constexpr (requires { hybrid.device_slot_evictions; }) {
            out.hybrid_device_slot_evictions = hybrid.device_slot_evictions;
        }
        if constexpr (requires { hybrid.device_slot_refusals; }) {
            out.hybrid_device_slot_refusals = hybrid.device_slot_refusals;
        }
        if constexpr (requires { hybrid.free_device_snapshot_slots; }) {
            out.hybrid_free_device_snapshot_slots = hybrid.free_device_snapshot_slots;
        }
        if constexpr (requires { hybrid.host_write_copies; }) { out.hybrid_host_write_copies = hybrid.host_write_copies; }
        if constexpr (requires { hybrid.host_restore_copies; }) {
            out.hybrid_host_restore_copies = hybrid.host_restore_copies;
        }
        out.hybrid_host_image_writes       = hybrid.host_image_writes;
        out.hybrid_host_block_writes       = hybrid.host_block_writes;
        out.hybrid_host_image_restores     = hybrid.host_image_restores;
        out.hybrid_host_block_restores     = hybrid.host_block_restores;
        out.hybrid_prefetched_blocks       = hybrid.prefetched_blocks;
        out.hybrid_host_write_bytes        = hybrid.host_write_bytes;
        out.hybrid_host_restore_bytes      = hybrid.host_restore_bytes;
        out.hybrid_evicted_blocks          = hybrid.evicted_blocks;
        out.hybrid_host_snapshot_evictions = hybrid.host_snapshot_evictions;
        out.hybrid_host_dead_reclaims      = hybrid.host_dead_reclaims;
        out.hybrid_unbacked_node_losses    = hybrid.unbacked_node_losses;
        out.hybrid_held_snapshots          = hybrid.held_snapshots;
        out.hybrid_held_device_evictions   = hybrid.held_device_evictions;
        out.hybrid_held_snapshot_losses    = hybrid.held_snapshot_losses;
        out.hybrid_held_host_refusals      = hybrid.held_host_refusals;
        out.hybrid_host_move_refusals      = hybrid.host_move_refusals;
        out.hybrid_tool_call_holds         = hybrid.tool_call_holds;
        const auto& ssd                     = hybrid.ssd;
        out.hybrid_ssd_capacity_bytes       = ssd.capacity_bytes;
        out.hybrid_ssd_used_bytes           = ssd.used_bytes;
        out.hybrid_ssd_only_snapshots       = ssd.ssd_only_snapshots;
        out.hybrid_ssd_write_bytes          = ssd.write_bytes;
        out.hybrid_ssd_read_bytes           = ssd.read_bytes;
        out.hybrid_ssd_image_writes         = ssd.image_writes;
        out.hybrid_ssd_block_writes         = ssd.block_writes;
        out.hybrid_ssd_host_image_demotions = ssd.host_image_demotions;
        out.hybrid_ssd_host_block_demotions = ssd.host_block_demotions;
        out.hybrid_ssd_promotions           = ssd.promotions;
        out.hybrid_ssd_promotion_room_waits = ssd.promotion_room_waits;
        out.hybrid_ssd_snapshot_evictions   = ssd.snapshot_evictions;
        out.hybrid_ssd_failures             = ssd.write_failures + ssd.read_failures;
        out.hybrid_ssd_read_bytes_per_second = ssd.read_bytes_per_second;
        out.hybrid_ssd_budget_bytes_per_hour  = ssd.budget_bytes_per_hour;
        out.hybrid_ssd_budget_available_bytes = ssd.budget_available_bytes;
        out.hybrid_ssd_declined_snapshots     = ssd.declined_snapshots;
        out.hybrid_ssd_packed_images          = ssd.packed_images;
        out.hybrid_ssd_packed_saved_bytes     = ssd.packed_saved_bytes;
        out.hybrid_ssd_policy_nanoseconds     = ssd.policy_nanoseconds;
        for (std::size_t kind = 0; kind < ssd.by_kind.size(); ++kind) {
            const auto& from = ssd.by_kind[kind];
            auto& to         = out.hybrid_ssd_by_kind[kind];
            to.writes            = from.writes;
            to.written_bytes     = from.written_slabs * ssd.slab_bytes;
            to.reads             = from.reads;
            to.first_reads       = from.first_reads;
            to.superseded_unread = from.superseded_unread;
            to.dropped_unread    = from.dropped_unread;
            to.host_losses       = from.host_losses;
        }
    }

    // Holds the sources of the requests waiting for admission, in admission order
    // (hybrid-prefix-cache-spec §9.6). `ids` names `queue`'s requests and `resumes` their paused
    // states (null for a fresh request); matching walks every queued prompt's path, so the holds
    // are recomputed only when the queue or the tree's snapshots changed.
    void hold_queue(Program& program, std::span<const std::uint64_t> ids,
                    std::span<const Base* const> queue, std::span<const Resume* const> resumes) {
        const std::uint64_t epoch = program.hybrid_cache_epoch();
        if (hold_valid_ && epoch == hold_epoch_ && !program.hybrid_holds_stale() &&
            std::equal(ids.begin(), ids.end(), hold_ids_.begin(), hold_ids_.end())) {
            return;
        }
        program.hybrid_hold_queue(queue, resumes);
        hold_ids_.assign(ids.begin(), ids.end());
        hold_epoch_ = epoch;
        hold_valid_ = true;
    }

    // A tool-call hold (HybridPrefixCacheOptions::tool_call_hold): the request finished last
    // ended with a tool call, so its client returns with the next turn within the tool's run time.
    void hold_continuation(Program& program, std::chrono::steady_clock::time_point deadline) {
        program.hybrid_hold_continuation(deadline);
    }

private:
    // The last prefetch attempt for each current target: whether to try again and the room it left.
    struct PrefetchState {
        std::uint64_t id   = 0;
        bool retry         = false;
        bool spare_only    = false; // the attempt took spare room only (a target behind the head)
        std::uint32_t room = 0;
    };
    std::vector<PrefetchState> prefetch_;
    bool prefetch_retry_ = false;
    // The queue and snapshot epoch the current holds were computed for.
    std::vector<std::uint64_t> hold_ids_;
    std::uint64_t hold_epoch_ = 0;
    bool hold_valid_          = false;
};

} // namespace infernix::runtime
