#include "models/inkling2/program/program_impl.h"
#include "core/plan_exceeded.h"

namespace infernix::models::inkling2::detail {

void ProgramImpl::reserve_pages(std::uint32_t lane, std::uint32_t pages) {
    LaneKv& kv = kv_lanes_[lane];
    if (kv.reservation.valid() || kv.mapped != 0) { throw std::logic_error("Inkling 2: the lane holds KV pages"); }
    if (pages == 0) {
        kv.reservation = pool_->make_empty_reservation();
        return;
    }
    if (!within_plan(make_room(pages))) { throw PlanExceeded("Inkling 2: the KV pool cannot hold the lane's pages"); }
    std::optional<DeviceKVPageReservation> reserved = pool_->reserve(pages);
    if (!reserved) { throw PlanExceeded("Inkling 2: the KV pool cannot hold the lane's pages"); }
    kv.reservation = std::move(*reserved);
}

bool ProgramImpl::grow_lane(std::uint32_t lane, std::uint64_t end, std::uint32_t& missing, bool reclaim) {
    LaneKv& kv               = kv_lanes_[lane];
    const std::uint32_t need = pages_through(end);
    const std::uint32_t have = kv.mapped + (kv.reservation.valid() ? kv.reservation.pages() : 0U);
    if (need <= have) { return true; }
    const std::uint32_t more = need - have;
    if (reclaim && pool_->available_pages() < more) { (void)make_room(more); }
    if (pool_->available_pages() < more) {
        missing = more - pool_->available_pages();
        return false;
    }
    if (!kv.reservation.valid()) {
        std::optional<DeviceKVPageReservation> reserved = pool_->reserve(more);
        if (!reserved) { throw std::logic_error("Inkling 2: the KV pool refused free pages"); }
        kv.reservation = std::move(*reserved);
    } else {
        pool_->resize_reservation(kv.reservation, kv.reservation.pages() + more);
    }
    return true;
}

runtime::ResourceReservation ProgramImpl::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    runtime::ResourceReservation out;
    const bool reclaim = mode == runtime::ReserveMode::Reclaim;
    for (const ExecutionUnit& unit : units) {
        const std::uint32_t index = lane_of(unit.sequence);
        const Lane& lane          = lanes_[index];
        const std::uint64_t pending = lane.tokens.size();
        std::uint64_t end           = lane.processed;
        switch (unit.kind) {
        case ExecutionUnitKind::Prefill:
            end = std::min<std::uint64_t>(lane.prompt_tokens, std::uint64_t{lane.processed} + o_.prefill_chunk);
            break;
        case ExecutionUnitKind::Replay:
            end = lane.replay_target;
            break;
        case ExecutionUnitKind::Decode:
            end = std::max<std::uint64_t>(pending, std::uint64_t{lane.processed} + round_positions());
            break;
        case ExecutionUnitKind::Control:
            end = std::max<std::uint64_t>(pending + unit.tokens, std::uint64_t{lane.processed} + round_positions());
            break;
        case ExecutionUnitKind::Normalize: continue;
        }
        std::uint32_t missing = 0;
        if (!grow_lane(index, end, missing, reclaim)) {
            out.shortage.main_kv_pages = std::max(1U, missing);
            return out;
        }
    }
    out.reserved = true;
    return out;
}

void ProgramImpl::map_lane_pages(std::uint32_t lane, std::int32_t end) {
    LaneKv& kv      = kv_lanes_[lane];
    const auto need = static_cast<std::uint32_t>((end + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit);
    if (need <= kv.mapped) { return; }
    // A page past the reservation would leave the row naming the scratch page: the unit reserved too little.
    if (!within_plan(need <= lane_pages() && kv.reservation.valid() && need - kv.mapped <= kv.reservation.pages())) {
        throw PlanExceeded("Inkling 2: a call writes past its lane's reserved pages");
    }
    std::vector<DeviceKVPageHandle> fresh;
    fresh.reserve(need - kv.mapped);
    for (std::uint32_t p = kv.mapped; p < need; ++p) {
        kv.pages[p] = pool_->materialize_one(kv.reservation);
        fresh.push_back(kv.pages[p].handle());
    }
    tables_->publish(kv_rows_[lane].handle(), kv.mapped, std::span<const DeviceKVPageHandle>(fresh), device_.stream);
    kv.mapped = need;
}

void ProgramImpl::release_pages(std::uint32_t lane) noexcept {
    if (lane >= kv_lanes_.size()) { return; }
    LaneKv& kv = kv_lanes_[lane];
    // Every page it holds, also those whose publication failed before `mapped` counted them (IC-D313).
    for (std::uint32_t p = static_cast<std::uint32_t>(kv.pages.size()); p > kv.mapped; --p) {
        if (kv.pages[p - 1U].valid()) { kv.mapped = p; }
    }
    if (prefix_) {
        try {
            prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(kv.pages).first(kv.mapped));
        } catch (...) {}
    }
    // The row names the scratch page again before its pages go: no later write through it (a draft's block rows,
    // a stale entry) can reach a page another lane or the cache holds.
    if (kv.mapped != 0) {
        try {
            tables_->publish_repeated(kv_rows_[lane].handle(), scratch_.handle(), kv.mapped, device_.stream);
        } catch (...) {}
    }
    for (std::uint32_t p = 0; p < kv.mapped; ++p) { (void)kv.pages[p].release(); }
    kv.mapped = 0;
    kv.reservation.release();
}

} // namespace infernix::models::inkling2::detail
