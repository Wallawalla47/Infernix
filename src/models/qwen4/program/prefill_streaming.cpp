// Prefill expert streaming (design §19.3.8 F2, F3): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

bool ProgramImpl::stream_chunk(std::int32_t width, std::size_t walk_bytes, std::size_t walk_wide) {
    // A loop adapter streams nothing: the stream plans each stored layer once a chunk, and a loop visits the core's
    // layers once a pass (the walk does not run with a loop either).
    if (!expert_stream_ || (walk_bytes == 0 && width < stream_min_columns()) || residency_->frames() == 0 || c_.loops()) {
        return false;
    }
    if (!stream_lease_.valid()) {
        const std::int32_t* table = residency_->host_table();
        const std::uint32_t E     = c_.moe.experts;
        std::uint32_t most        = 0;
        for (std::uint32_t l = 0; l < c_.stored_layers(); ++l) {
            std::uint32_t absent = 0;
            for (std::uint32_t e = 0; e < E; ++e) { absent += table[static_cast<std::size_t>(l) * E + e] < 0 ? 1U : 0U; }
            most = std::max(most, absent);
        }
        // Three leases, each one contiguous run of one pool's frames (the pool with the most room
        // when it is taken): the wide arena whenever the plan has one (a prompt with a streamed
        // call runs wide calls), a walk's area when it fits, then the ring, whose slots hold the
        // largest record (plan_.record_stride) with one more slot's room for the slot tables.
        // The frames a lease takes evict experts of its pool's layers only: each layer's half
        // widens by the most any lease takes per layer of its pool.
        const std::uint64_t slot     = plan_.record_stride;
        const cudaStream_t writers[] = {expert_stream_->stream()};
        const auto per_layer         = [&](const ExpertResidency::FrameLease& lease) {
            const std::uint32_t layers = std::max(1U, residency_->lease_layers(lease));
            return (lease.count + layers - 1) / layers;
        };
        // The leases taken here go back on every way out but the last: one left loaned would keep the KV pool
        // from growing into the cache (leases_returnable) and the cache from resizing.
        ExpertResidency::LeaseHold wide, walk;
        if (const std::size_t wide_bytes = std::max(pending_wide_bytes(width), walk_wide); wide_bytes > 0) {
            if (wide_bytes + residency_->lend_pitch() > residency_->lendable_bytes()) { return false; }
            wide = ExpertResidency::LeaseHold(*residency_, residency_->lend(wide_bytes, device_.stream, writers),
                                              device_.stream);
        }
        if (walk_bytes > 0 && walk_bytes + 2 * (kStreamHalfMin + 1) * slot <= residency_->lendable_bytes()) {
            walk = ExpertResidency::LeaseHold(*residency_, residency_->lend(walk_bytes, device_.stream, writers),
                                              device_.stream);
        }
        const std::uint32_t widened = std::min(E, most + std::max(per_layer(wide.get()), per_layer(walk.get())));
        // The ring as wide as the room left allows (at most 2 * half + 1 slots).
        const auto room_slots    = static_cast<std::uint32_t>(residency_->lendable_bytes() / slot);
        std::uint32_t half = std::min(widened, room_slots > 1 ? (room_slots - 1) / 2 : 0U);
        // With every expert in RAM (no SSD tier), a gated call of at most 4,096 columns copies far fewer experts a
        // layer than the blind stream's half, which the lease's frames take from the expert cache: it takes a quarter
        // of that half below 2,048 columns and half of it up to 4,096, so the cache keeps those frames' experts.
        // RTX 5090, INT8 KV, a resumed turn, ABBA with four samples a width, prefill against the full half
        // (2026-11-24): Dense8 600-2,000 tokens 0.917-0.975x, 2,200-4,000 0.969-0.983x; FP4-Local 0.923-0.978x and
        // 0.958-0.978x; IQ3_S 600 1.023x (sample range 0.91-1.15), 1,000-4,000 0.950-0.981x; 5,000 level everywhere.
        // A quarter at 2,500 lost 8 % on FP4-Local and a half past 4,096 lost 4 % there (the run that chose the
        // widths), so wider calls keep the whole half. Dense8 with 32 GiB of expert RAM showed no gain (1.005x
        // summed, 0.977-1.018x a width within a wide spread), so an SSD tier keeps the whole half too.
        if (!tier_ && walk_bytes == 0 && split_policy_ && options_.prefill_cpu_split &&
            width <= std::min(split_columns(), ops::offloaded_moe::kMaxCpuCallColumns) && half >= kStreamHalfMin) {
            half = std::max<std::uint32_t>(kStreamHalfMin, width < 2048 ? half / 4 : half / 2);
        }
        if (half < kStreamHalfMin) {
            walk.give_back();
            wide.give_back();
            return false;
        }
        stream_lease_      = residency_->lend((2ULL * half + 1) * slot, device_.stream, writers);
        stream_wide_lease_ = wide.release();
        stream_walk_lease_ = walk.release();
        stream_ring_bytes_ = stream_lease_.memory.bytes;
        stream_wide_bytes_ = stream_wide_lease_.memory.bytes;
        stream_walk_bytes_ = stream_walk_lease_.memory.bytes;
        stream_at_lease_   = expert_stream_->stats();
        split_at_lease_    = forward_->split_stats();
        prefetched_at_lease_ = walk_prefetched_chunks_;
    }
    return true;
}

std::size_t ProgramImpl::pending_wide_bytes(std::int32_t width) const {
    if (wide_work_ == 0) { return wide_work_; }
    const auto need = [&](std::uint32_t columns) -> std::size_t {
        if (columns <= static_cast<std::uint32_t>(plan_.static_columns)) { return 0; }
        const std::size_t bytes = wide_need(static_cast<std::int32_t>(columns));
        return planner_ ? bytes : std::min(wide_work_, bytes);
    };
    std::size_t most = need(static_cast<std::uint32_t>(std::max(width, 0)));
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        const Lane& lane = lanes_[i];
        if (lane.phase != Phase::Prefill) { continue; }
        // A call in flight has advanced next_call; its end is where the next call starts.
        std::uint32_t from = lane.next_call > 0 ? lane.calls[lane.next_call - 1] : lane.state_tokens;
        for (std::size_t k = lane.next_call; k < lane.calls.size(); ++k) {
            most = std::max(most, need(lane.calls[k] - from));
            // The pair call's chunks as pair_ready takes them (free cache resume only): a head and a tail of two or
            // more tokens each.
            const std::uint32_t tail = k + 2 == lane.calls.size() ? lane.calls[k + 1] - lane.calls[k] : 0;
            if (planner_ && options_.free_cache_resume && tail >= 2 && tail <= static_cast<std::uint32_t>(kPairTailColumns) &&
                lane.calls[k] - from >= 2 &&
                lane.calls[k + 1] - from > static_cast<std::uint32_t>(plan_.static_columns)) {
                most = std::max(most, planned_pair(static_cast<std::int32_t>(lane.calls[k] - from),
                                                   static_cast<std::int32_t>(lane.calls[k + 1] - lane.calls[k])) +
                                          kWideSlack);
            }
            from = lane.calls[k];
        }
    }
    return most;
}

} // namespace infernix::models::qwen4::detail
