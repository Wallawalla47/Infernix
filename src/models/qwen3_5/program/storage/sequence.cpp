#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace infernix::models::qwen3_5::detail {

KVHistory::~KVHistory() {
    if (!owner) { return; }
    if (backend && !owner->backend_kv_addresses->release_after_deactivate(*backend)) {
        std::terminate();
    }
    if (!owner->text_kv_addresses->release_after_deactivate(text)) { std::terminate(); }
}

PhysicalUsageSnapshot ProgramImpl::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    if (state_store) {
        out.occupied.state_slots = state_store->device_occupied();
        out.capacity.state_slots = state_store->device_capacity();
    }
    if (text_kv_pages) {
        const auto& pool           = text_kv_pages->physical_pool();
        out.occupied.main_kv_pages = pool.allocated_pages() + pool.reserved_pages();
        out.capacity.main_kv_pages = pool.capacity_pages();
    }
    if (backend_kv_pages) {
        const auto& pool              = backend_kv_pages->physical_pool();
        out.occupied.backend_kv_pages = pool.allocated_pages() + pool.reserved_pages();
        out.capacity.backend_kv_pages = pool.capacity_pages();
    }
    return out;
}

SequenceHandle ProgramImpl::sequence_handle(std::uint32_t lane) const noexcept {
    return ContractAccess::make_sequence(this, runtime::LaneId{lane}, lane_epochs[lane]);
}

bool ProgramImpl::valid_sequence(SequenceHandle handle) const noexcept {
    const auto lane = ContractAccess::lane(handle).value;
    return ContractAccess::owner(handle) == this && lane < max_concurrency &&
           ContractAccess::epoch(handle) == lane_epochs[lane] &&
           requests[lane].lifecycle != Lifecycle::Empty;
}

bool ProgramImpl::recovery_pending(SequenceHandle handle) const noexcept {
    return valid_sequence(handle) &&
           requests[ContractAccess::lane(handle).value].recovery.has_value();
}

bool ProgramImpl::valid_pending(const PendingBatch& pending) const noexcept {
    if (!pending_transaction_ || ContractAccess::owner(pending) != this ||
        ContractAccess::transaction(pending) != pending_transaction_->id ||
        pending.row_count() != pending_transaction_->size) {
        return false;
    }
    const auto rows = ContractAccess::rows(pending);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!valid_sequence(rows[i]) ||
            ContractAccess::lane(rows[i]).value != pending_transaction_->lanes[i] ||
            ContractAccess::epoch(rows[i]) != pending_transaction_->epochs[i]) {
            return false;
        }
    }
    return true;
}

void ProgramImpl::invalidate_lane(std::uint32_t lane) noexcept {
    if (++lane_epochs[lane] == 0) { ++lane_epochs[lane]; }
}

SequenceState& ProgramImpl::active_sequence(std::uint32_t lane) {
    if (lane >= max_concurrency || requests[lane].lifecycle == Lifecycle::Empty) {
        throw std::logic_error("execution lane is empty");
    }
    return sequences[lane];
}

const SequenceState& ProgramImpl::active_sequence(std::uint32_t lane) const {
    if (lane >= max_concurrency || requests[lane].lifecycle == Lifecycle::Empty) {
        throw std::logic_error("execution lane is empty");
    }
    return sequences[lane];
}

StateImageSelectors ProgramImpl::state_selectors(const SequenceState& sequence) const {
    return {state_store->physical_slot(sequence.state.read),
            state_store->physical_slot(sequence.state.write)};
}

void ProgramImpl::refresh_state_views(SequenceState& sequence) {
    sequence.tail_hidden =
        state_images->continuation_hidden_slot(state_store->physical_slot(sequence.state.read));
}

void ProgramImpl::release_sequence_state(SequenceState& sequence) noexcept {
    try {
        if (state_store->valid(sequence.state.write) &&
            !state_store->release(sequence.state.write)) {
            std::terminate();
        }
        sequence.state       = {};
        sequence.tail_hidden = {};
    } catch (...) { std::terminate(); }
}

void ProgramImpl::release_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    if (sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend)) {
        backend_kv_addresses->deactivate(*sequence.kv->backend);
    }
    if (text_kv_addresses->active(sequence.kv->text)) {
        text_kv_addresses->deactivate(sequence.kv->text);
    }
    sequence.kv.reset();
}

void ProgramImpl::clear_lane(SequenceState& sequence, RequestControl& request) noexcept {
    // The caller settles real GPU readers before reaching this destruction boundary.
    const auto lane = sequence.lane;
    hybrid_release_lane(lane);
    // Offloaded experts: a prompt cleared while it prefilled returns the stream's leases unless
    // another lane still prefills over them. A cancelled replay holds the same leases (RX-993).
    if (offload && (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Replaying) &&
        !other_lane_prefilling(lane)) {
        try {
            offload->return_stream(device.stream);
        } catch (...) {}
    }
    request.prefill.reset();
    release_sequence_kv(sequence);
    release_sequence_state(sequence);
    sequence      = {};
    sequence.lane = lane;
    request       = {};
    invalidate_lane(lane);
    // Elastic text KV: the pool's free top goes back to the expert frames (elastic_kv.cpp).
    if (kv_elastic) {
        kv_elastic->busy();
        try {
            shrink_kv(false);
        } catch (...) {}
    }
}

void ProgramImpl::clear_execution_failure_lanes(std::span<const std::uint32_t> lanes) noexcept {
    for (const auto lane : lanes) {
        if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
    }
}

PagedKVCache* ProgramImpl::backend_kv_cache() noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    return dflash && dflash->full ? &*dflash->full : nullptr;
}

const PagedKVCache* ProgramImpl::backend_kv_cache() const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    return dflash && dflash->full ? &*dflash->full : nullptr;
}

std::uint32_t ProgramImpl::backend_kv_valid(const SequenceState& state) const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return state.mtp_kv_valid; }
    return speculative_backend == SpeculativeBackend::DFlash ? state.dflash_context_frontier : 0;
}

void ProgramImpl::ensure_sequence_kv_mapped(SequenceState& state, std::uint32_t main,
                                            std::uint32_t backend) {
    text_kv_addresses->ensure_mapped_to_tokens(state.kv->text, main, device.stream);
    if (state.kv->backend) {
        backend_kv_addresses->ensure_mapped_to_tokens(*state.kv->backend, backend, device.stream);
    }
}

void ProgramImpl::commit_sequence_kv(SequenceState& state, std::uint32_t main,
                                     std::uint32_t backend) {
    text_kv_addresses->commit_frontier(state.kv->text, main);
    if (state.kv->backend) { backend_kv_addresses->commit_frontier(*state.kv->backend, backend); }
    if (hybrid_) { hybrid_publish_blocks(state); }
}

void ProgramImpl::trim_sequence_kv(SequenceState& state, std::uint32_t main,
                                   std::uint32_t backend) {
    text_kv_addresses->destructive_truncate(state.kv->text, main);
    if (state.kv->backend) {
        backend_kv_addresses->destructive_truncate(*state.kv->backend, backend);
    }
}

PagedKVCacheView ProgramImpl::text_kv_view(const SequenceState& state) const {
    return decoder->text_kv.execution_view(text_kv_addresses->execution_row(state.kv->text));
}

PagedKVCacheView ProgramImpl::mtp_kv_view(const SequenceState& state) const {
    return speculative_backend == SpeculativeBackend::Mtp
               ? decoder->mtp_cache()->execution_view(
                     backend_kv_addresses->execution_row(*state.kv->backend))
               : PagedKVCacheView{};
}

namespace {

// The packed BF16 flags of a sequence's text and backend execution rows (null where none is bound).
std::array<std::int32_t*, 2> unpackable_flags_of(const SequenceState& state, const PagedKVCache& text,
                                                 const KVAddressSpaceStore& text_addresses, const PagedKVCache* backend,
                                                 const KVAddressSpaceStore* backend_addresses) noexcept {
    std::array<std::int32_t*, 2> flags{};
    if (!state.kv) { return flags; }
    if (const std::int32_t row = text_addresses.bound_row(state.kv->text); row >= 0) { flags[0] = text.unpackable(row); }
    if (backend != nullptr && backend_addresses != nullptr && state.kv->backend) {
        if (const std::int32_t row = backend_addresses->bound_row(*state.kv->backend); row >= 0) {
            flags[1] = backend->unpackable(row);
        }
    }
    return flags;
}

} // namespace

void ProgramImpl::clear_unpackable(const SequenceState& state) const noexcept {
    for (std::int32_t* flag : unpackable_flags_of(state, decoder->text_kv, *text_kv_addresses, backend_kv_cache(),
                                                  backend_kv_addresses.get())) {
        if (flag != nullptr) { *flag = 0; }
    }
}

bool ProgramImpl::take_unpackable(const SequenceState& state) const noexcept {
    bool set = false;
    for (std::int32_t* flag : unpackable_flags_of(state, decoder->text_kv, *text_kv_addresses, backend_kv_cache(),
                                                  backend_kv_addresses.get())) {
        if (flag != nullptr) { set = std::exchange(*flag, 0) != 0 || set; }
    }
    return set;
}

bool ProgramImpl::withdraw_unpackable(const SequenceState& state) noexcept {
    const bool set = take_unpackable(state);
    if (!hybrid_ || state.lane >= max_concurrency) { return set; }
    HybridLaneState& lane = hybrid_lanes_[state.lane];
    lane.withdraw         = lane.withdraw || set;
    return lane.withdraw;
}

void ProgramImpl::set_device_i32(Tensor& tensor, std::int32_t value) {
    CUDA_CHECK(
        cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice, device.stream));
}

void ProgramImpl::ordered_reset(SequenceState& state) {
    refresh_state_views(state);
    state.text_kv_valid = state.mtp_kv_valid = state.dflash_context_frontier = state.dflash_ring_from = 0;
    work.reset();
}

} // namespace infernix::models::qwen3_5::detail
