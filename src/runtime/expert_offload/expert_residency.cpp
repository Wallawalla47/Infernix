#include "runtime/expert_offload/expert_residency.h"

#include "runtime/expert_offload/host_expert_tier.h"

#include "core/block_copy.h"
#include "core/copy_batch.h"
#include "core/nvtx.h"
#include "core/pinned_upload.h"
#include "core/temporary_switches.h"
#include "ops/offloaded_sparse_moe/csf_expand.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace infernix::runtime::expert_offload {
namespace {

using expert_cache::CacheController;
using expert_cache::ResidencyEntry;
using expert_cache::ResidencyState;
using Command = CacheController::Command;

// Frames kept free for one round's promotions while its victims' frames retire. None: the
// Program calls after_round only on a quiescent compute stream, and its on_quiescent frees every
// retired frame and drains the queue before the next round, so slack frames would never hold an
// expert (they cost 512 frames at 9,443). An asynchronous agent that overlaps rounds needs them.
std::uint32_t slack_frames(std::uint32_t) { return 0; }

bool absent_write(const Command& command) {
    return command.kind == Command::Kind::kWriteEntry && ResidencyEntry::decode(command.word).state != ResidencyState::kReady;
}

} // namespace

std::uint8_t* ExpertResidency::Pool::base() const noexcept {
    return static_cast<std::uint8_t*>(arena ? arena->base() : memory.p);
}

std::uint64_t ExpertResidency::table_bytes(const ExpertLayout& layout, std::int32_t max_columns) noexcept {
    const std::uint64_t keys    = static_cast<std::uint64_t>(layout.layers) * layout.experts;
    const std::uint64_t landing = 2ULL * layout.layers * landing_stride(layout); // table + landed log
    return (keys + landing) * sizeof(std::int32_t) + route_bytes(layout, max_columns);
}

std::uint64_t ExpertResidency::route_bytes(const ExpertLayout& layout, std::int32_t max_columns) noexcept {
    return static_cast<std::uint64_t>(layout.top_k) * static_cast<std::uint64_t>(max_columns) * layout.layers *
           sizeof(std::int32_t);
}

std::uint32_t ExpertResidency::max_frames(const ExpertLayout& layout) noexcept {
    return layout.layers * layout.experts - 1;
}

std::uint64_t ExpertResidency::average_frame_bytes(std::span<const std::uint64_t> strides) noexcept {
    if (strides.empty()) { return 0; }
    std::uint64_t sum = 0;
    for (const std::uint64_t s : strides) { sum += s; }
    return (sum + strides.size() - 1) / strides.size();
}

ExpertResidency::ExpertResidency(const ExpertLayout& layout, std::vector<const std::uint8_t*> banks,
                                 std::uint64_t record_stride, std::int32_t max_columns, int device,
                                 std::vector<std::uint64_t> host_strides, VramPolicy policy)
    : layout_(layout), banks_(std::move(banks)), host_strides_(std::move(host_strides)), stride_(record_stride) {
    experts_ = layout.experts;
    layers_  = layout.layers;
    top_k_   = layout.top_k;
    if (layout.prefill_landing_slots > experts_) {
        throw std::invalid_argument("expert residency: too many prefill landing slots");
    }
    if (banks_.size() != layers_) { throw std::invalid_argument("expert residency: one bank per layer"); }
    // A batched copy from a host address works on some PCs and faults on others (issue #120), so all refuse it.
    if (std::any_of(banks_.begin(), banks_.end(), [](const std::uint8_t* bank) { return bank && mapped_elsewhere(bank); })) {
        throw std::invalid_argument("expert residency: a bank is given at its host address, not the device's");
    }
    if (stride_ == 0) { throw std::invalid_argument("expert residency: empty records"); }
    if (host_strides_.empty()) { host_strides_.assign(layers_, stride_); }
    if (host_strides_.size() != layers_ ||
        std::any_of(host_strides_.begin(), host_strides_.end(), [&](std::uint64_t s) { return s == 0 || s > stride_; })) {
        throw std::invalid_argument("expert residency: every bank's records must fit the largest stride");
    }
    frame_bytes_ = average_frame_bytes(host_strides_);
    const std::size_t keys = static_cast<std::size_t>(layers_) * experts_;
    // One pool per record stride, in increasing stride order.
    std::map<std::uint64_t, std::vector<std::uint32_t>> by_stride;
    for (std::uint32_t l = 0; l < layers_; ++l) { by_stride[host_strides_[l]].push_back(l); }
    pool_of_layer_.assign(layers_, 0);
    std::size_t free_bytes = 0, total_bytes = 0;
    const bool vmm = VmmArena::supported(device);
    if (vmm) { CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes)); }
    for (auto& [pitch, layers] : by_stride) {
        Pool pool;
        pool.pitch  = pitch;
        pool.layers = layers;
        for (const std::uint32_t l : layers) { pool_of_layer_[l] = static_cast<std::uint32_t>(pools_.size()); }
        pool.limit = static_cast<std::uint32_t>(layers.size()) * experts_ - 1;
        if (vmm) {
            // Address space for the whole card: growth never needs a new range.
            pool.arena = std::make_unique<VmmArena>(device, total_bytes, kChunkBytes);
            pool.limit = static_cast<std::uint32_t>(std::min<std::uint64_t>(pool.limit, pool.arena->reserved_bytes() / pitch));
        }
        pool.controller = make_controller(pool);
        pools_.push_back(std::move(pool));
    }
    table_device_ = DeviceBuffer(keys * sizeof(std::int32_t));
    table_host_   = PinnedHostBuffer(keys * sizeof(std::int32_t));
    std::fill_n(static_cast<std::int32_t*>(table_host_.data()), keys, -1);
    table_device_.copy_from_host(table_host_.data(), keys * sizeof(std::int32_t));
    route_stride_ = static_cast<std::size_t>(top_k_) * static_cast<std::size_t>(max_columns);
    route_device_ = DeviceBuffer(route_stride_ * layers_ * sizeof(std::int32_t));
    route_host_   = PinnedHostBuffer(route_stride_ * layers_ * sizeof(std::int32_t));
    const std::size_t landing_bytes = static_cast<std::size_t>(layers_) * landing_stride(layout_) * sizeof(std::int32_t);
    landing_host_   = PinnedHostBuffer(landing_bytes);
    landed_host_    = PinnedHostBuffer(landing_bytes);
    std::memset(landing_host_.data(), 0xFF, landing_bytes);
    std::memset(landed_host_.data(), 0xFF, landing_bytes);
    landing_device_ = DeviceBuffer(landing_bytes);
    landed_device_  = DeviceBuffer(landing_bytes);
    landing_device_.copy_from_host(landing_host_.data(), landing_bytes);
    landed_device_.copy_from_host(landed_host_.data(), landing_bytes);
    seen_.assign(experts_, 0);
    group_.reserve(experts_);
    routed_by_layer_.assign(layers_, 0);
    hits_by_layer_.assign(layers_, 0);
    freeze_after_ = temporary_switches::integer("INFERNIX_TMP_REPLAY_BENCH", -1, -1, std::int64_t{1} << 40);
    if (policy == VramPolicy::Adaptive) {
        Adaptive a;
        a.cap = a.swaps;
        a.count.assign(static_cast<std::size_t>(layers_) * experts_, 0.0F);
        a.done.assign(static_cast<std::size_t>(layers_) * experts_, 0);
        adaptive_ = std::move(a);
    }
    if (const auto per_layer = temporary_switches::integer("INFERNIX_TMP_ROUTE_PROTECT", 0, 0, 64); per_layer > 0) {
        predictor_ = std::make_unique<expert_cache::RoutePredictor>(layers_, experts_, top_k_,
                                                                    static_cast<std::uint32_t>(per_layer));
    }
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&table_ready_, cudaEventDisableTiming));
    } catch (...) {
        if (table_ready_) { (void)cudaEventDestroy(table_ready_); }
        if (copy_stream_) { (void)cudaStreamDestroy(copy_stream_); }
        throw;
    }
    table_dirty_ = false;
}

std::unique_ptr<CacheController> ExpertResidency::make_controller(const Pool& pool) const {
    // The pool ticks once per call of its layers: its halving period is their share.
    const auto period = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1, static_cast<std::uint64_t>(kLfruHalvingPeriod) * pool.layers.size() / layers_));
    return std::make_unique<CacheController>(layers_ * experts_, 0, slack_frames(0), 1, pool.limit, period);
}

ExpertResidency::ExpertResidency(Resident, const ExpertLayout& layout) : layout_(layout), resident_(true) {
    experts_ = layout.experts;
    layers_  = layout.layers;
    top_k_   = layout.top_k;
    const std::size_t keys = static_cast<std::size_t>(layers_) * experts_;
    table_device_ = DeviceBuffer(keys * sizeof(std::int32_t));
    table_host_   = PinnedHostBuffer(keys * sizeof(std::int32_t));
    std::fill_n(static_cast<std::int32_t*>(table_host_.data()), keys, -1);
    table_device_.copy_from_host(table_host_.data(), keys * sizeof(std::int32_t));
    routed_by_layer_.assign(layers_, 0);
    hits_by_layer_.assign(layers_, 0);
    table_dirty_ = false;
}

ExpertResidency::~ExpertResidency() {
    if (copy_stream_ != nullptr) { (void)cudaStreamSynchronize(copy_stream_); }
    if (expand_stream_ != nullptr) {
        (void)cudaStreamSynchronize(expand_stream_);
        (void)cudaStreamDestroy(expand_stream_);
    }
    if (copied_ != nullptr) { (void)cudaEventDestroy(copied_); }
    if (d2h_stream_ != nullptr) {
        (void)cudaStreamSynchronize(d2h_stream_);
        for (auto& demotion : demotions_) {
            if (demotion.done != nullptr) { (void)cudaEventDestroy(demotion.done); }
        }
        (void)cudaStreamDestroy(d2h_stream_);
    }
    for (auto& batch : in_flight_) { (void)cudaEventDestroy(batch.done); }
    for (auto event : spare_events_) { (void)cudaEventDestroy(event); }
    for (auto event : bounced_) {
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }
    if (table_ready_ != nullptr) { (void)cudaEventDestroy(table_ready_); }
    if (copy_stream_ != nullptr) { (void)cudaStreamDestroy(copy_stream_); }
}

void ExpertResidency::set_csf(std::vector<ops::offloaded_moe::csf::BankTables> tables,
                              const ops::offloaded_moe::ExpertShape& shape) {
    if (resident_ || tables.size() != layers_ || !in_flight_.empty() || stats_.promotions != 0 || tier_ != nullptr ||
        !ops::offloaded_moe::registered_shape(shape)) {
        throw std::logic_error("expert residency: CSF banks are set once, in full mode, before any promotion");
    }
    csf_tables_ = std::move(tables);
    start_expansions(shape);
}

void ExpertResidency::start_expansions(const ops::offloaded_moe::ExpertShape& shape) {
    csf_shape_ = shape;
    csf_words_ = static_cast<std::uint32_t>(ops::offloaded_moe::csf::Geometry::of(shape).table_words());
    if (expand_stream_ == nullptr) {
        // The lowest priority: a promotion's expansion yields SMs to the rounds' kernels.
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&expand_stream_, cudaStreamNonBlocking, least));
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
    }
}

void ExpertResidency::sync_copies() {
    release_loads();
    CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    if (expand_stream_ != nullptr) { CUDA_CHECK(cudaStreamSynchronize(expand_stream_)); }
}

const std::uint8_t* ExpertResidency::frame_base(std::uint32_t layer) const noexcept {
    return pools_[pool_of_layer_[layer]].base();
}

std::uint64_t ExpertResidency::frame_pitch(std::uint32_t layer) const noexcept {
    return pools_[pool_of_layer_[layer]].pitch;
}

std::uint32_t ExpertResidency::frames() const noexcept {
    std::uint32_t n = 0;
    for (const auto& pool : pools_) { n += pool.frames; }
    return n;
}

std::uint32_t ExpertResidency::frame_limit() const noexcept {
    std::uint64_t n = 0;
    for (const auto& pool : pools_) { n += pool.limit; }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(n, max_frames(layout_)));
}

std::uint64_t ExpertResidency::pool_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& pool : pools_) { bytes += pool.arena ? pool.arena->mapped_bytes() : pool.memory.bytes; }
    return bytes;
}

std::uint64_t ExpertResidency::bytes_for_frames(std::uint32_t frames) const {
    const auto targets  = split_frames(std::min(frames, frame_limit()));
    std::uint64_t bytes = 0;
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        const std::uint64_t need = std::uint64_t{targets[p]} * pools_[p].pitch;
        const std::uint64_t unit = pools_[p].arena ? pools_[p].arena->chunk_bytes() : 1;
        bytes += (need + unit - 1) / unit * unit;
    }
    return bytes;
}

std::vector<std::uint32_t> ExpertResidency::split_frames(std::uint32_t frames) const {
    std::vector<std::uint32_t> layers(pools_.size()), limits(pools_.size());
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        layers[p] = static_cast<std::uint32_t>(pools_[p].layers.size());
        limits[p] = pools_[p].limit;
    }
    return split_pool_frames(frames, layers, limits);
}

ExpertResidency::Resize ExpertResidency::resize(std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram,
                                                std::optional<GrowthLimit> limit) {
    if (resident_) { throw std::logic_error("expert residency: resident banks have no frames to size"); }
    Resize out;
    for (const auto& pool : pools_) {
        if (pool.controller->loaned_frames() != 0) {
            out.frames = this->frames(); // a lease holds frames: the next boundary after its return resizes
            out.lent   = true;
            return out;
        }
    }
    require_whole();
    const Changing changing(*this);
    frames = std::min(frames, frame_limit());
    finish_demotions(compute, true); // held frames return before frames move or go
    sync_copies();
    publish_landed();
    release_reservations();
    load_commands_.clear();
    const auto targets = split_frames(frames);
    // Shrinks first, so their chunks are released before any pool grows.
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        if (targets[p] < pools_[p].frames) { resize_pool(pools_[p], targets[p], compute, vram, limit, out); }
    }
    if (elastic()) {
        grow_pools(targets, compute, vram, limit, out);
    } else {
        for (std::size_t p = 0; p < pools_.size(); ++p) {
            if (targets[p] > pools_[p].frames && !out.refused && out.spilled == 0 && !out.short_of_room) {
                resize_pool(pools_[p], targets[p], compute, vram, limit, out);
            }
        }
    }
    if (table_dirty_) { upload_table(compute); }
    issue_loads(compute);
    sync_queue_pins(); // a shrink may drop queued experts
    out.frames = this->frames();
    return out;
}

ExpertResidency::Shrink ExpertResidency::shrink_bytes(std::uint64_t bytes, cudaStream_t compute, VramBudgetSource& vram) {
    Shrink out;
    if (resident_) { return out; }
    out.frames = frames();
    for (const auto& pool : pools_) {
        if (pool.controller->loaned_frames() != 0) {
            out.lent = true; // a lease holds frames: the next boundary after its return resizes
            return out;
        }
    }
    if (bytes == 0 || !elastic()) { return out; } // without VMM a pool keeps its one allocation
    require_whole();
    const Changing changing(*this);
    finish_demotions(compute, true); // held frames return before frames go
    sync_copies();
    publish_landed();
    release_reservations();
    load_commands_.clear();
    const std::uint64_t before = pool_bytes();
    std::uint32_t target       = frames();
    Resize unused;
    // Each pass gives the shortfall's frames at the average frame; the pools unmap whole chunks, so a pass can free
    // nothing yet. Every pass lowers the target, so the loop ends at the shortfall covered or no frames left.
    while (target != 0) {
        const std::uint64_t now = pool_bytes();
        const std::uint64_t freed = before > now ? before - now : 0;
        if (freed >= bytes) { break; }
        const std::uint64_t step = std::max<std::uint64_t>(1, (bytes - freed + frame_bytes_ - 1) / frame_bytes_);
        target = step >= target ? 0U : target - static_cast<std::uint32_t>(step);
        const auto targets = split_frames(target);
        for (std::size_t p = 0; p < pools_.size(); ++p) {
            if (targets[p] < pools_[p].frames) { resize_pool(pools_[p], targets[p], compute, vram, std::nullopt, unused); }
        }
    }
    if (table_dirty_) { upload_table(compute); }
    issue_loads(compute);
    sync_queue_pins(); // a shrink may drop queued experts
    const std::uint64_t after = pool_bytes();
    out.freed  = before > after ? before - after : 0;
    out.frames = frames();
    return out;
}

void ExpertResidency::resize_pool(Pool& pool, std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram,
                                  const std::optional<GrowthLimit>& limit, Resize& out) {
    auto& commands = pool.commands;
    commands.clear();
    SpillGuard guard(vram);
    // The bytes the reading guard.begin() just took leaves a grow (growth_room); without a limit, no bound.
    const auto room = [&]() -> std::int64_t {
        return limit ? growth_room(guard.before(), *limit) : std::numeric_limits<std::int64_t>::max();
    };
    if (!pool.arena) {
        // One allocation of the first size, no larger than the room free memory leaves now; frames the driver
        // placed in system memory are given back once and the pool starts smaller.
        if (pool.frames == 0 && frames > 0) {
            for (int attempt = 0;; ++attempt) {
                guard.begin();
                if (const std::int64_t left = room(); left < static_cast<std::int64_t>(frames) * static_cast<std::int64_t>(pool.pitch)) {
                    frames = left > 0 ? static_cast<std::uint32_t>(left / static_cast<std::int64_t>(pool.pitch)) : 0U;
                    out.short_of_room = true;
                    if (frames == 0) { break; }
                }
                pool.memory = DeviceBuffer(static_cast<std::size_t>(frames) * pool.pitch);
                pool.memory.fill(0);
                const std::uint64_t spilled = guard.end(pool.memory.bytes);
                if (spilled == 0) { break; }
                out.spilled        = spilled;
                out.spill_readings = guard.readings(pool.memory.bytes);
                pool.memory = DeviceBuffer{};
                const std::uint64_t drop = (spilled + kChunkBytes + pool.pitch - 1) / pool.pitch;
                frames = attempt == 0 && frames > drop ? frames - static_cast<std::uint32_t>(drop) : 0U;
                if (frames == 0) { break; }
            }
            pool.controller->resize(frames, commands);
            take_loads(commands);
            pool.frames = frames;
        }
        return;
    }
    if (frames < pool.frames) {
        // With the SSD tier, experts that keep a RAM copy leave first (report_evictions demotes nothing; as lend).
        pool.controller->resize(frames, commands, tier_ != nullptr ? &admissible_ : nullptr);
        report_evictions(commands);
        apply_moves(pool, compute);
        if (table_dirty_) { upload_table(compute); }
        // The moves and the table must be complete before the top chunks lose their memory.
        CUDA_CHECK(cudaStreamSynchronize(compute));
        const std::size_t keep = static_cast<std::size_t>(frames) * pool.pitch;
        while (pool.arena->mapped_bytes() >= keep + pool.arena->chunk_bytes()) { pool.arena->unmap_chunk(); }
        pool.frames = frames;
    }
}

void ExpertResidency::grow_pools(const std::vector<std::uint32_t>& targets, cudaStream_t compute,
                                 VramBudgetSource& vram, const std::optional<GrowthLimit>& limit, Resize& out) {
    SpillGuard guard(vram);
    // The bytes the reading guard.begin() just took leaves a grow (growth_room); without a limit, no bound.
    const auto room = [&]() -> std::int64_t {
        return limit ? growth_room(guard.before(), *limit) : std::numeric_limits<std::int64_t>::max();
    };
    // Maps one chunk of `pool`; false (out.* says why) when the grow must stop: the device has no more memory for any
    // pool.
    const auto map_one = [&](Pool& pool) -> bool {
        guard.begin();
        if (room() < static_cast<std::int64_t>(pool.arena->chunk_bytes())) {
            out.short_of_room = true; // free memory went since sizing: stop before the chunk, not after it
            return false;
        }
        if (!pool.arena->map_chunk()) {
            out.refused = true;
            return false;
        }
        // Touch the chunk so its memory is resident before free memory is read again.
        CUDA_CHECK(cudaMemsetAsync(pool.base() + pool.arena->mapped_bytes() - pool.arena->chunk_bytes(), 0,
                                   pool.arena->chunk_bytes(), compute));
        CUDA_CHECK(cudaStreamSynchronize(compute));
        if (const std::uint64_t spilled = guard.end(pool.arena->chunk_bytes()); spilled != 0) {
            out.spill_readings = guard.readings(pool.arena->chunk_bytes());
            pool.arena->unmap_chunk();
            out.spilled = spilled;
            return false;
        }
        return true;
    };
    const auto stopped = [&] { return out.refused || out.spilled != 0 || out.short_of_room; };
    // The pools rise together through even levels (frames a layer, as split_frames gives them), each level at most one
    // chunk above the last for the widest pool, so a stop leaves every pool at the last level's share (a pool
    // within one chunk past it), and a pool above a level (an earlier uneven grow) waits until the levels reach it.
    std::uint64_t widest = 0, level = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        const std::uint64_t layers = pools_[p].layers.size();
        widest = std::max(widest, pools_[p].pitch * layers);
        if (targets[p] > pools_[p].frames && layers != 0) { level = std::min(level, pools_[p].frames / layers); }
    }
    if (level != std::numeric_limits<std::uint64_t>::max()) {
        const std::uint64_t step = std::max<std::uint64_t>(1, kChunkBytes / std::max<std::uint64_t>(1, widest));
        for (bool below = true; below;) {
            level += step;
            below = false;
            for (std::size_t p = 0; p < pools_.size() && !stopped(); ++p) {
                Pool& pool = pools_[p];
                const std::uint64_t share = std::min<std::uint64_t>(level * pool.layers.size(), targets[p]);
                below = below || share < targets[p];
                while (pool.arena->mapped_bytes() < share * pool.pitch && map_one(pool)) {}
            }
            if (stopped()) { break; }
        }
    }
    // Each pool takes the frames its chunks back, up to its share of the level reached: a stop keeps them even (a pool's
    // chunk slack past its share waits for a later level, as the frames that fit in no level did before).
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        Pool& pool               = pools_[p];
        const std::uint64_t cap  = level == std::numeric_limits<std::uint64_t>::max()
                                       ? targets[p]
                                       : std::min<std::uint64_t>(targets[p], level * pool.layers.size());
        const auto backed = static_cast<std::uint32_t>(std::min<std::uint64_t>(cap, pool.arena->mapped_bytes() / pool.pitch));
        if (backed > pool.frames) {
            pool.commands.clear();
            pool.controller->resize(backed, pool.commands);
            pool.frames = backed;
            take_loads(pool.commands);
        }
    }
}

void ExpertResidency::attach_tier(HostExpertTier* tier, bool exclusive) {
    if (tier_ != nullptr || tier == nullptr || round_ != 0 || resident_) { throw std::logic_error("expert residency: tier attached twice or late"); }
    tier_      = tier;
    exclusive_ = exclusive;
    const std::size_t keys = static_cast<std::size_t>(layers_) * experts_;
    records_device_        = DeviceBuffer(keys * sizeof(const std::uint8_t*));
    records_host_          = PinnedHostBuffer(keys * sizeof(const std::uint8_t*));
    auto* records          = static_cast<const std::uint8_t**>(records_host_.data());
    // A CSF tier's compressed slots are published tagged (csf::kTag); its promotions expand them in their frames.
    for (std::size_t k = 0; k < keys; ++k) { records[k] = tier_->record_tagged(static_cast<std::uint32_t>(k)); }
    records_device_.copy_from_host(records_host_.data(), keys * sizeof(const std::uint8_t*));
    tier_->take_dirty(dirty_);
    dirty_.clear();
    if (tier_->csf()) { start_expansions(*tier_->csf()); }
    queue_pinned_.assign(keys, 0);
    queue_mark_.assign(keys, 0);
    copies_in_flight_.assign(keys, 0);
    admissible_ = [this](std::uint32_t key) { return tier_->host_record(key) != nullptr; };
    evictable_  = [this](std::uint32_t key) { return tier_->controller().allow_evict(key); };
    demoting_.assign(keys, 0);
    // No slack frames for the refills' held frames: 64 of them helped neither model (Dense8 0.981 against 0.985
    // without, IQ3_S's adaptive tier 81.2 against 84.8 % hits; x_ab14); the Restore read class lands refills within a
    // round instead. Also measured and removed (x_ab15, x_ab17): a shadow frontier (the next K VRAM victims' records
    // read ahead; flat at K = 96 and 256) and Basalt's fixed lend region (a loan taking the lending pool's top quarter
    // in place; IQ3_S 0.97x, 600-970 demand SSD reads a request, Dense8 unresolved).
    // The D2H stream: its own stream, but this GPU has one copy engine (asyncEngineCount 1), so its copies run in
    // FIFO order with the promotions' (design review 2026-10-27: promotions started 3 ms late behind demotions).
    CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
    if (tier_->bounce_slots() > 0) {
        for (auto& event : bounced_) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    }
}

void ExpertResidency::demote_or_drop(Pool& pool, const std::vector<Command>& commands, std::int32_t* table) {
    auto& host = tier_->controller();
    // A demotion reads the evicted expert's record from the artifact into its slot (the tier's agent, on the drive's
    // own link, Restore priority) instead of copying the frame back over the GPU's; with no refill id free it copies
    // the frame (D2H). This GPU has one copy engine (asyncEngineCount 1): D2H demotions ran ahead of the round's
    // promotions and delayed them 3 ms, and the staging kernels' host reads ran 12 % slower beside them (Dense8
    // exclusive layout 0.958x with D2H against 0.987x with refills, x_ab11/x_ab15; SM stores into the host mapping
    // were slower still, 0.82-0.86x). The frame is held until the read lands, as a D2H demotion's is: retired at
    // once (x_ab10), an expert routed again before its read landed was SSD-only (566-656 demand reads a request).
    for (const auto& command : commands) {
        if (command.kind != Command::Kind::kWriteEntry ||
            ResidencyEntry::decode(command.word).state != ResidencyState::kAbsent) {
            continue;
        }
        const std::uint32_t key = command.key, frame = command.frame;
        // Only a published frame (its load completed) can be copied out; an unpublished one's load
        // read a host copy that is still pinned (T3).
        const bool published = table[key] == static_cast<std::int32_t>(frame);
        std::uint32_t slot   = 0;
        const expert_cache::VramEviction eviction = host.vram_evicted(key, published, slot);
        if (eviction != expert_cache::VramEviction::kDemote) { continue; }
        pool.controller->hold(frame); // T4: the frame stays readable in the table until the record lands
        demoting_[key] = 1;
        ++stats_.demotions;
        // A refill that would land later than kRefillBudget behind those in flight (at the rate the startup fill read
        // the artifact) copies the frame instead: a slow drive's refills held their frames and the promotions waited.
        // With the artifact read at 800 MB/s (INFERNIX_TMP_SSD_MBPS), refills only: Dense8 16K MTP 3 236.8 tok/s, IQ3_S
        // struct 451.3; with the budget 243.4 and 463.1, the fast drive's speed (2026-10-29, one run each). Since shadows
        // leave RAM most-used first (HostTier::victim_value), demotions are few enough that the copies cost nothing
        // measurable on the fast drive either (IQ3_S struct 465.8 with 996 of 2,268 copied, 462.3 with none).
        if (tier_->refill_within(kRefillBudget)) {
            if (const std::uint32_t id = tier_->refill(key, slot); id != HostExpertTier::kNoRefill) {
                demotions_.push_back({key, frame, slot, nullptr, id});
                continue;
            }
        }
        ++stats_.d2h_demotions;
        tier_->mark_expanded(slot); // the frame's expanded record
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint8_t*>(tier_->slot_bytes(slot)),
                                   pool.base() + static_cast<std::size_t>(frame) * pool.pitch, pool.pitch,
                                   cudaMemcpyDeviceToHost, d2h_stream_));
        cudaEvent_t done = nullptr;
        if (!spare_events_.empty()) {
            done = spare_events_.back();
            spare_events_.pop_back();
        } else {
            CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(done, d2h_stream_));
        demotions_.push_back({key, frame, slot, done});
    }
}

void ExpertResidency::finish_demotions(cudaStream_t compute, bool wait) {
    if (tier_ == nullptr || demotions_.empty()) { return; }
    if (wait) {
        CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
        // A refill holding a frame lands too (a lent victim's, frameless, may stay in flight).
        for (const auto& d : demotions_) {
            while (d.refill != HostExpertTier::kNoRefill && d.frame != kNoFrame && tier_->refill_state(d.refill) == 0) {
                std::this_thread::yield();
            }
        }
    }
    auto* table    = static_cast<std::int32_t*>(table_host_.data());
    auto& host     = tier_->controller();
    bool fell_back = false;
    std::vector<Command> released;
    load_commands_.clear();
    for (auto it = demotions_.begin(); it != demotions_.end();) {
        if (it->refill != HostExpertTier::kNoRefill) {
            const std::uint32_t state = tier_->refill_state(it->refill);
            if (state == 0) {
                ++it;
                continue;
            }
            tier_->refill_release(std::exchange(it->refill, HostExpertTier::kNoRefill));
            if (state == 2) {
                // The read failed: a held frame is copied back over the link instead. Without one (a lent victim's
                // refill) the slot is freed: the key keeps no host copy.
                if (it->frame == kNoFrame) {
                    host.demotion_failed(it->key, it->slot);
                    ++stats_.refill_fallbacks;
                    it = demotions_.erase(it);
                    continue;
                }
                Pool& held = pool_of(it->key);
                tier_->mark_expanded(it->slot); // the frame's expanded record
                CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint8_t*>(tier_->slot_bytes(it->slot)),
                                           held.base() + static_cast<std::size_t>(it->frame) * held.pitch, held.pitch,
                                           cudaMemcpyDeviceToHost, d2h_stream_));
                if (!spare_events_.empty()) {
                    it->done = spare_events_.back();
                    spare_events_.pop_back();
                } else {
                    CUDA_CHECK(cudaEventCreateWithFlags(&it->done, cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventRecord(it->done, d2h_stream_));
                ++stats_.refill_fallbacks;
                fell_back = true;
                ++it;
                continue;
            }
        } else {
            const cudaError_t status = event_state(it->done);
            if (status == cudaErrorNotReady) {
                ++it;
                continue;
            }
            CUDA_CHECK(status);
            spare_events_.push_back(it->done);
        }
        Pool& pool = pool_of(it->key);
        // T7: the record is in RAM (a shadow if the key is back in VRAM). Unless the key was loaded into VRAM again
        // meanwhile, the table stops naming the frame (the slot's pointer is published with this boundary's upload).
        const bool in_vram = pool.controller->entry(it->key).state == ResidencyState::kReady;
        host.demotion_completed(it->key, it->slot, in_vram);
        if (it->frame != kNoFrame) {
            if (table[it->key] == static_cast<std::int32_t>(it->frame)) {
                table[it->key] = -1;
                table_dirty_   = true;
            }
            demoting_[it->key] = 0;
            // Its own list: from after_round, pool.commands still holds the round's evictions (w_build9 cleared them,
            // and the table kept naming reused frames).
            released.clear();
            pool.controller->release_held(it->frame, released);
            take_loads(released);
        }
        it = demotions_.erase(it);
    }
    if (table_dirty_) { upload_table(compute); }
    issue_loads(compute);
    sync_queue_pins();
    if (wait && fell_back) { finish_demotions(compute, true); } // the fallback copies return their frames too
}

const std::uint8_t* const* ExpertResidency::record_table(std::uint32_t layer) const noexcept {
    if (tier_ == nullptr) { return nullptr; }
    return static_cast<const std::uint8_t* const*>(records_device_.p) + static_cast<std::size_t>(layer) * experts_;
}

void ExpertResidency::report_evictions(const std::vector<Command>& commands) {
    if (tier_ == nullptr) { return; }
    const auto victim = [](const Command& command) {
        return command.kind == Command::Kind::kWriteEntry &&
               ResidencyEntry::decode(command.word).state == ResidencyState::kAbsent;
    };
    auto& host = tier_->controller();
    // A victim without a host copy is refilled from the artifact into a demotion slot (the frame is lent, so it cannot
    // be copied back) instead of becoming SSD-only. The victims that keep a copy go first, so the slots the refills
    // take come from other experts' shadows, not theirs. IQ3_S's exclusive layout lost ~720 loan victims a request
    // without it and read them back from the SSD while decoding (~1,240 reads, ~27 ms each, 2026-10-27 x_ab9).
    for (const auto& command : commands) {
        if (!victim(command)) { continue; }
        if (host.slot_of(command.key) < 0 && !host.held(command.key)) { continue; } // the refill pass below
        std::uint32_t slot = 0;
        const bool kept = host.vram_evicted(command.key, false, slot) == expert_cache::VramEviction::kKeptInRam;
        ++(kept ? stats_.loan_victims_kept : stats_.loan_victims_lost);
    }
    for (const auto& command : commands) {
        if (!victim(command) || host.slot_of(command.key) >= 0 || host.held(command.key)) { continue; }
        std::uint32_t slot = 0;
        if (host.demotion_slots() == 0) { host.replenish_demotion_list(); }
        // "Published" lets the tier choose a demotion slot (T4); with no refill id left it drops the key (T5).
        const bool can_refill = tier_->refill_available();
        const expert_cache::VramEviction eviction = host.vram_evicted(command.key, can_refill, slot);
        if (eviction != expert_cache::VramEviction::kDemote) {
            ++stats_.loan_victims_lost;
            continue;
        }
        const std::uint32_t id = tier_->refill(command.key, slot);
        if (id == HostExpertTier::kNoRefill) { throw std::runtime_error("SSD expert tier: its read agent has stopped"); }
        demotions_.push_back({command.key, kNoFrame, slot, nullptr, id});
        ++stats_.loan_victims_kept;
    }
}

void ExpertResidency::sync_queue_pins() {
    if (tier_ == nullptr) { return; }
    auto& host = tier_->controller();
    for (const auto& pool : pools_) {
        for (const std::uint32_t key : pool.controller->queued_keys()) { queue_mark_[key] = 1; }
    }
    for (const std::uint32_t key : queue_pinned_keys_) { // dropped from the queue without a load (T9)
        if (queue_pinned_[key] != 0 && queue_mark_[key] == 0) {
            host.unqueued(key);
            queue_pinned_[key] = 0;
        }
    }
    queue_pinned_keys_.clear();
    for (const auto& pool : pools_) {
        for (const std::uint32_t key : pool.controller->queued_keys()) {
            queue_mark_[key] = 0;
            if (queue_pinned_[key] == 0) { // T8
                host.queued(key);
                queue_pinned_[key] = 1;
            }
            queue_pinned_keys_.push_back(key);
        }
    }
}

double ExpertResidency::score(std::uint32_t layer, std::uint32_t expert) const {
    const std::uint32_t key = layer * experts_ + expert;
    return pool_of(key).controller->policy().score(key);
}

const std::int32_t* ExpertResidency::table(std::uint32_t layer) const noexcept {
    return static_cast<const std::int32_t*>(table_device_.p) + static_cast<std::size_t>(layer) * experts_;
}

void ExpertResidency::upload_table(cudaStream_t compute) {
    // SM-read, not a copy engine: the table must not wait behind this round's promotion copies.
    upload_pinned(table_device_.p, table_host_.data(), table_device_.bytes, compute);
    if (tier_ != nullptr) { tier_->set_in_vram({host_table(), static_cast<std::size_t>(layers_) * experts_}); }
    table_dirty_ = false;
}

void ExpertResidency::upload_records(cudaStream_t compute) {
    if (tier_ == nullptr) { return; }
    dirty_.clear();
    tier_->take_dirty(dirty_);
    if (dirty_.empty()) { return; }
    auto* records = static_cast<const std::uint8_t**>(records_host_.data());
    for (const std::uint32_t key : dirty_) { records[key] = tier_->record_tagged(key); }
    upload_pinned(records_device_.p, records_host_.data(), records_device_.bytes, compute);
}

void ExpertResidency::tier_step(cudaStream_t compute) {
    if (tier_ == nullptr || resident_) { return; }
    require_whole();
    const Changing changing(*this);
    tier_->end_round();
    tier_->begin_round(0);
    upload_records(compute);
}

void ExpertResidency::abandon_round() noexcept {
    if (tier_ == nullptr || resident_) { return; }
    tier_->end_round();
    try {
        tier_->release_stream_pins();
        tier_->return_stream();
    } catch (...) {} // a slot still in use: the next round's boundary takes it back
}

void ExpertResidency::freeze(cudaStream_t compute) {
    // Every issued load lands and is published, so the frozen table is the policy's, not the
    // copies' timing.
    for (const auto& batch : in_flight_) { CUDA_CHECK(cudaEventSynchronize(batch.done)); }
    publish_landed();
    if (table_dirty_) { upload_table(compute); }
    frozen_ = true;
}

void ExpertResidency::before_round(cudaStream_t compute, bool landing, bool walking, std::uint32_t stream_slots) {
    if (resident_) { return; }
    const nvtx::ScopedRange range(nvtx::Name::ResidencyBeforeRound, nvtx::Category::Moe);
    require_whole();
    const Changing changing(*this);
    release_loads();
    decode_round_ = landing;
    if (!frozen_ && freeze_after_ >= 0 && round_ >= static_cast<std::uint64_t>(freeze_after_)) { freeze(compute); }
    // Frozen (INFERNIX_TMP_REPLAY_BENCH): no landing frames, so no staged miss is adopted.
    if (frozen_) { landing = false; }
    publish_landed();
    if (tier_ != nullptr) {
        finish_demotions(compute, false);
        // The last chunk's (or layer walk span's) streamed records have been copied: their pins
        // end here, before this boundary picks victims. A walk's step boundaries (tier_step) and
        // other lanes' rounds between them keep them, since its span's later layers still copy
        // from the records it planned. The span's lent stream slots come back too (the stream gave
        // every one back at the span's end), and a new span borrows its own.
        if (!walking) {
            tier_->release_stream_pins();
            tier_->return_stream();
            if (stream_slots > 0) { (void)tier_->lend_stream(stream_slots); }
        }
        // The tier's boundary (landings admitted, RAM victims evicted) and the host pointers it
        // changed, uploaded before this round's kernels: a victim's slot is rewritten only during
        // this round, which no longer reads it. Decode and verification boundaries allow 32
        // demotions (none inside a walk's span); prefill chunk boundaries any number.
        {
            const nvtx::ScopedRange tier_range(nvtx::Name::TierBeginRound, nvtx::Category::Moe);
            tier_->begin_round(walking   ? 0
                               : landing ? tier_->controller().config().decode_demotions
                                         : std::numeric_limits<std::uint32_t>::max());
        }
        upload_records(compute);
    }
    release_reservations(); // a discarded round's
    std::uint32_t per_layer = 0;
    const auto stride = landing_stride(layout_);
    const auto limit = !landing ? layout_.prefill_landing_slots : layout_.decode_lands ? kLandingSlots : 0U;
    if (!frozen_ && limit && frames() > 0) {
        // The same count for every layer: what the scarcest pool allows.
        std::uint32_t want = limit;
        for (const auto& pool : pools_) {
            want = std::min<std::uint32_t>(want, pool.controller->free_frames() / static_cast<std::uint32_t>(pool.layers.size()));
        }
        if (want > 0) {
            std::vector<std::vector<std::uint32_t>> got(pools_.size());
            per_layer = want;
            for (std::size_t p = 0; p < pools_.size(); ++p) {
                const auto n = static_cast<std::uint32_t>(pools_[p].layers.size());
                pools_[p].controller->reserve_free(want * n, got[p]);
                per_layer = std::min<std::uint32_t>(per_layer, static_cast<std::uint32_t>(got[p].size()) / n);
            }
            reserved_.assign(static_cast<std::size_t>(per_layer) * layers_, 0);
            for (std::size_t p = 0; p < pools_.size(); ++p) {
                std::size_t next = 0;
                for (const std::uint32_t layer : pools_[p].layers) {
                    for (std::uint32_t n = 0; n < per_layer; ++n) { reserved_[layer * per_layer + n] = got[p][next++]; }
                }
                for (; next < got[p].size(); ++next) { pools_[p].controller->release(got[p][next]); }
            }
        }
    }
    landing_per_layer_ = per_layer;
    const std::size_t landing_bytes = static_cast<std::size_t>(layers_) * stride * sizeof(std::int32_t);
    if (per_layer > 0 || landing_uploaded_) {
        auto* table = static_cast<std::int32_t*>(landing_host_.data());
        std::fill_n(table, static_cast<std::size_t>(layers_) * stride, -1);
        for (std::uint32_t layer = 0; layer < layers_; ++layer) {
            for (std::uint32_t n = 0; n < per_layer; ++n) {
                table[layer * stride + n] = static_cast<std::int32_t>(reserved_[layer * per_layer + n]);
            }
        }
        upload_pinned(landing_device_.p, landing_host_.data(), landing_bytes, compute);
        landing_uploaded_ = per_layer > 0;
    }
    if (per_layer > 0) { CUDA_CHECK(cudaMemsetAsync(landed_device_.p, 0xFF, landing_bytes, compute)); }
    if (table_dirty_) { upload_table(compute); }
}

void ExpertResidency::release_reservations() {
    for (std::uint32_t layer = 0; layer < layers_ && landing_per_layer_ > 0; ++layer) {
        for (std::uint32_t n = 0; n < landing_per_layer_; ++n) {
            pools_[pool_of_layer_[layer]].controller->release(reserved_[layer * landing_per_layer_ + n]);
        }
    }
    reserved_.clear();
    landing_per_layer_ = 0;
}

void ExpertResidency::publish_promotions() {
    if (resident_) { return; }
    require_whole();
    const Changing changing(*this);
    sync_copies();
    publish_landed();
}

void ExpertResidency::publish_landed() {
    auto* table = static_cast<std::int32_t*>(table_host_.data());
    // Room for every event that may retire below, so no batch is published and then, on a failed recycle, published
    // again (DR-202).
    spare_events_.reserve(spare_events_.size() + in_flight_.size());
    for (auto it = in_flight_.begin(); it != in_flight_.end();) {
        const cudaError_t status = event_state(it->done);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }
        CUDA_CHECK(status);
        for (const auto& load : it->loads) {
            // Publish only the load the policy still wants: the same key, frame and serial (a key
            // evicted and re-admitted into this frame meanwhile has a newer copy in flight).
            const bool published = pool_of(load.key).controller->complete_load(load.key, load.frame, load.serial);
            if (published) {
                table[load.key] = static_cast<std::int32_t>(load.frame);
                table_dirty_    = true;
            }
            // T2: the last copy of the key releases its slot's H2D pin (a shadow when published).
            if (tier_ != nullptr && --copies_in_flight_[load.key] == 0) {
                tier_->controller().promotion_completed(load.key, published);
            }
        }
        spare_events_.push_back(it->done);
        it = in_flight_.erase(it);
    }
}

bool ExpertResidency::loads_landed() const {
    if (in_flight_.empty()) { return true; }
    const cudaError_t status = event_state(in_flight_.back().done); // one stream copies them in order
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return true;
}

void ExpertResidency::enqueue_route_download(cudaStream_t compute, std::int32_t columns) {
    if (resident_) { return; }
    const std::size_t used = static_cast<std::size_t>(top_k_) * static_cast<std::size_t>(columns);
    if (used > route_stride_) { throw std::logic_error("expert residency: round exceeds the route log"); }
    // Only the round's columns of each layer's log.
    const std::size_t pitch = route_stride_ * sizeof(std::int32_t);
    const std::size_t row   = used * sizeof(std::int32_t);
    // A short round's by the SMs: the one copy engine may hold the promotions of the call before it (0.94 GB, 37 ms at x8,
    // behind a prompt's last wide call), and the round's end would wait for them all.
    constexpr std::size_t kStoredBytes = std::size_t{1} << 20;
    if (row * layers_ <= kStoredBytes) {
        store_pinned_rows(route_host_.data(), route_device_.p, pitch, row, layers_, compute);
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(route_host_.data(), pitch, route_device_.p, pitch, row, layers_, cudaMemcpyDeviceToHost, compute));
    }
    if (landing_per_layer_ > 0) {
        const PinnedResult landed{landed_host_.data(), landed_device_.p,
                                  static_cast<std::size_t>(layers_) * landing_stride(layout_) * sizeof(std::int32_t)};
        store_pinned_group({&landed, 1}, compute);
    }
}

void ExpertResidency::after_round(cudaStream_t compute, std::int32_t columns, std::size_t per_layer_budget,
                                  std::span<const std::uint8_t> live, std::span<const std::int32_t> lanes, bool hold) {
    if (resident_) { return; }
    const RoundPart part{.columns = columns, .budget = per_layer_budget};
    hold_loads_ = hold && tier_ == nullptr; // the SSD tier counts its queue pins at this boundary
    finish_round(compute, {&part, 1}, live, lanes);
    hold_loads_ = false;
}

void ExpertResidency::after_parts(cudaStream_t compute, std::span<const RoundPart> parts) {
    if (resident_) { return; }
    if (parts.size() < 2 || landing_per_layer_ > 0 ||
        std::any_of(parts.begin(), parts.end(), [](const RoundPart& p) { return p.columns <= 0; })) {
        throw std::invalid_argument(
            "expert residency: a round of several calls has two or more parts of columns, without landing frames");
    }
    finish_round(compute, parts, {}, {});
}

void ExpertResidency::finish_round(cudaStream_t compute, std::span<const RoundPart> parts,
                                   std::span<const std::uint8_t> live, std::span<const std::int32_t> lanes) {
    const nvtx::ScopedRange range(nvtx::Name::ResidencyAfterRound, nvtx::Category::Moe);
    require_whole();
    const Changing changing(*this);
    release_loads();
    auto* table = static_cast<std::int32_t*>(table_host_.data());
    for (auto& pool : pools_) { pool.commands.clear(); }
    if (tier_ != nullptr) { tier_->end_round(); }
    // Each part is a round of its own, as after its own call; the boundary's evictions and loads below follow all.
    std::int32_t first = 0;
    for (const RoundPart& part : parts) {
        route_round(first, part.columns, part.budget, live,
                    parts.size() > 1 ? std::span<const std::int32_t>(&part.lane, 1) : lanes);
        first += part.columns;
    }
    reserved_.clear();
    landing_per_layer_ = 0;
    if (frozen_ || frames() == 0) { return; }
    // Demotions that landed during the round free their held frames for this boundary's loads (the round's hits
    // were counted above against the table it ran with).
    if (tier_ != nullptr) { finish_demotions(compute, false); }
    load_commands_.clear();
    for (auto& pool : pools_) {
        if (pool.frames == 0) { continue; }
        if (tier_ != nullptr) { demote_or_drop(pool, pool.commands, table); } // before on_quiescent frees the victims' frames
        pool.controller->on_quiescent(pool.commands);
        // Evictions take effect on the compute stream before the next round; promotions copy on
        // the copy stream once that table is in place. A demoted expert stays readable in its held frame.
        for (const auto& command : pool.commands) {
            if (absent_write(command) && table[command.key] >= 0 && (tier_ == nullptr || demoting_[command.key] == 0)) {
                table[command.key] = -1;
                table_dirty_       = true;
            }
        }
        take_loads(pool.commands);
    }
    if (table_dirty_) { upload_table(compute); }
    issue_loads(compute);
    sync_queue_pins();
}

void ExpertResidency::route_round(std::int32_t first_column, std::int32_t columns, std::size_t per_layer_budget,
                                  std::span<const std::uint8_t> live, std::span<const std::int32_t> lanes) {
    const auto* routes = static_cast<const std::int32_t*>(route_host_.data()) +
                         static_cast<std::size_t>(top_k_) * static_cast<std::size_t>(first_column);
    auto* table        = static_cast<std::int32_t*>(table_host_.data());
    const std::size_t used = static_cast<std::size_t>(top_k_) * static_cast<std::size_t>(columns);
    // Staging runs before verification and cancellation resolve. A
    // landed miss may belong only to uncommitted columns. Preserve
    // a record used by both a rejected and an accepted column.
    const bool filtered = landing_per_layer_ && std::find(live.begin(), live.end(), 0) != live.end();
    ++round_;
    if (predictor_) { predictor_->observe(routes, route_stride_, columns, lanes, live); }
    if (tier_ != nullptr) { uses_.clear(); }
    const bool fills = decode_round_ && !layout_.decode_lands && !frozen_ && loads_landed();
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        Pool& pool = pools_[pool_of_layer_[layer]];
        group_.clear();
        const std::int32_t* ids = routes + static_cast<std::size_t>(layer) * route_stride_;
        for (std::size_t i = 0; i < used; ++i) {
            if (!live.empty() && live[i / top_k_] == 0) { continue; }
            const auto expert = static_cast<std::uint32_t>(ids[i]);
            if (expert >= experts_ || seen_[expert]) { continue; }
            seen_[expert] = 1;
            group_.push_back(layer * experts_ + expert);
        }
        if (tier_ != nullptr) { uses_.insert(uses_.end(), group_.begin(), group_.end()); }
        for (const auto key : group_) {
            seen_[key - layer * experts_] = 0;
            ++stats_.routed;
            ++routed_by_layer_[layer];
            if (table[key] >= 0) {
                ++stats_.hits;
                ++hits_by_layer_[layer];
            }
        }
        if (decode_round_) {
            stats_.decode_routed += group_.size();
            for (const auto key : group_) { stats_.decode_hits += table[key] >= 0 ? 1U : 0U; }
        }
        if (frozen_) { continue; } // counted, never admitted, evicted or landed
        // The layer's landed experts become resident in their frames; the rest of its reserved
        // frames return to the pool. With the adaptive tier the LFRU only counts.
        std::size_t budget = adaptive_ ? 0 : per_layer_budget;
        if (fills && !adaptive_ && pool.controller->policy().resident_count() < pool.controller->policy().capacity()) {
            budget = std::max(budget, kFillPerLayer);
        }
        if (landing_per_layer_ > 0) {
            const auto* landed = static_cast<const std::int32_t*>(landed_host_.data()) + layer * landing_stride(layout_);
            std::size_t adopted = 0;
            for (std::uint32_t n = 0; n < landing_per_layer_; ++n) {
                const std::uint32_t frame = reserved_[layer * landing_per_layer_ + n];
                const std::int32_t expert = landed[n];
                const std::uint32_t key   = layer * experts_ + static_cast<std::uint32_t>(expert);
                const bool used_landing = expert >= 0 && static_cast<std::uint32_t>(expert) < experts_ &&
                    (!filtered || std::find(group_.begin(), group_.end(), key) != group_.end());
                if (used_landing && pool.controller->adopt(key, frame, group_, round_, pool.commands)) {
                    table[key]   = static_cast<std::int32_t>(frame);
                    table_dirty_ = true;
                    ++adopted;
                } else {
                    // A CPU-served miss may also start a background
                    // promotion. A later round can stage the same key
                    // while its original copy is still unpublished.
                    if (used_landing && pool.controller->entry(key).state != ResidencyState::kAbsent) {
                        ++stats_.duplicate_landings;
                    }
                    pool.controller->release(frame);
                }
            }
            stats_.landed += adopted;
            budget = budget > adopted ? budget - adopted : 0;
        }
        const expert_cache::LfruPolicy::Guard guard = [this, layer] { return predictor_->predict(layer); };
        pool.controller->on_route(group_, round_, pool.commands, budget, tier_ != nullptr ? &admissible_ : nullptr,
                                  tier_ != nullptr ? &evictable_ : nullptr, predictor_ ? &guard : nullptr);
    }
    if (frozen_) { return; }
    if (adaptive_) {
        // A decode or verification round's live routes weigh 1; a prefill chunk's min(T, 16) / T (the replay's).
        std::size_t live_columns = static_cast<std::size_t>(columns);
        if (!live.empty()) { live_columns = static_cast<std::size_t>(std::count(live.begin(), live.end(), std::uint8_t{1})); }
        const float weight = decode_round_ || live_columns <= 16
                                 ? 1.0F
                                 : 16.0F / static_cast<float>(live_columns);
        adaptive_round(routes, used, live, weight);
    }
    if (tier_ != nullptr) {
        // The tier's clock advances with the round's live columns (at most 16 per prefill chunk).
        std::size_t live_columns = static_cast<std::size_t>(columns);
        if (!live.empty()) { live_columns = static_cast<std::size_t>(std::count(live.begin(), live.end(), std::uint8_t{1})); }
        const nvtx::ScopedRange uses_range(nvtx::Name::TierUses, nvtx::Category::Moe);
        tier_->record_uses(static_cast<double>(std::min<std::size_t>(live_columns, 16)), uses_, 1.0);
    }
}

void ExpertResidency::adaptive_round(const std::int32_t* routes, std::size_t used, std::span<const std::uint8_t> live,
                                     float weight) {
    Adaptive& a = *adaptive_;
    for (float& c : a.count) { c *= a.decay; }
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        const std::int32_t* ids = routes + static_cast<std::size_t>(layer) * route_stride_;
        for (std::size_t i = 0; i < used; ++i) {
            if (!live.empty() && live[i / top_k_] == 0) { continue; }
            const auto expert = static_cast<std::uint32_t>(ids[i]);
            if (expert < experts_) { a.count[static_cast<std::size_t>(layer) * experts_ + expert] += weight; }
        }
    }
    const auto by_count_desc = [&a](std::uint32_t x, std::uint32_t y) {
        return a.count[x] != a.count[y] ? a.count[x] > a.count[y] : x < y;
    };
    // A victim's cost is its count. Adding a demotion's cost for the exclusive layout's victims without a RAM copy
    // made the shadows (the experts just promoted) the victims: IQ3_S struct 28,470 promotions a request against
    // 9,621, decode 270 against 361 tok/s (2026-10-28).
    const auto by_count_asc = [&a](std::uint32_t x, std::uint32_t y) {
        return a.count[x] != a.count[y] ? a.count[x] < a.count[y] : x < y;
    };
    // Per frame pool: its candidates of every layer best first, paired with its residents of every layer least
    // counted first while they lead by the margin, so a layer that routes more takes frames from one that routes
    // fewer (Basalt 557d442; the frames of one pool hold records of one stride, so the swaps stay in place).
    // Against pairs within each layer (candidates BG-01, IQ3_S exclusive, 3 ABBA pairs, 2026-10-30): struct decode
    // 493.9 -> 499.4 tok/s (+1.1 %, every pair; hits 96.6 -> 96.9 %, CPU-served misses 54,988 -> 50,948), 16K
    // 273.6 -> 273.4 (flat); same ids.
    a.pairs.clear();
    a.ranked.clear();
    std::size_t candidates = 0;
    for (std::uint32_t pool_index = 0; pool_index < pools_.size(); ++pool_index) {
        if (pools_[pool_index].frames == 0) { continue; }
        a.candidates.clear();
        const expert_cache::LfruPolicy& policy = pools_[pool_index].controller->policy();
        for (std::uint32_t layer = 0; layer < layers_; ++layer) {
            if (pool_of_layer_[layer] != pool_index) { continue; }
            const std::uint32_t first = layer * experts_;
            for (std::uint32_t k = first; k < first + experts_; ++k) {
                if (a.count[k] >= a.floor && !policy.resident(k) && (tier_ == nullptr || admissible_(k))) { // tier: a host copy
                    a.candidates.push_back(k);
                }
            }
        }
        if (a.candidates.empty()) { continue; }
        const std::span<const std::uint32_t> residents = policy.residents();
        a.residents.assign(residents.begin(), residents.end());
        candidates += a.candidates.size();
        std::sort(a.candidates.begin(), a.candidates.end(), by_count_desc);
        a.ranked.insert(a.ranked.end(), a.candidates.begin(), a.candidates.end());
        const std::size_t n = std::min(a.candidates.size(), a.residents.size());
        std::partial_sort(a.residents.begin(), a.residents.begin() + static_cast<std::ptrdiff_t>(n), a.residents.end(),
                          by_count_asc);
        for (std::size_t i = 0; i < n; ++i) {
            const float gain = a.count[a.candidates[i]] - a.count[a.residents[i]];
            if (gain < a.margin) { break; }
            a.pairs.push_back({gain, a.candidates[i], a.residents[i]});
        }
    }
    const std::uint32_t cap = a.cap;
    a.cap                   = candidates >= 2ULL * a.swaps ? 4 * a.swaps : a.swaps;
    std::uint32_t done      = 0;
    a.touched.clear();
    // Free room first: the best candidates of any layer, while their pool's policy has room.
    std::sort(a.ranked.begin(), a.ranked.end(), by_count_desc);
    for (const std::uint32_t k : a.ranked) {
        if (done >= cap) { break; }
        Pool& pool = pool_of(k);
        const expert_cache::LfruPolicy& policy = pool.controller->policy();
        if (policy.resident_count() >= policy.capacity()) { continue; }
        if (pool.controller->exchange(k, std::nullopt, round_, pool.commands)) {
            a.done[k] = 1;
            a.touched.push_back(k);
            ++done;
        }
    }
    // Then the swaps, the largest gain first.
    std::sort(a.pairs.begin(), a.pairs.end(), [](const Adaptive::Pair& x, const Adaptive::Pair& y) {
        return x.gain != y.gain ? x.gain > y.gain : (x.in != y.in ? x.in < y.in : x.out < y.out);
    });
    for (const Adaptive::Pair& pair : a.pairs) {
        if (done >= cap) { break; }
        Pool& pool = pool_of(pair.in);
        const expert_cache::LfruPolicy& policy = pool.controller->policy();
        if (a.done[pair.in] != 0 || !policy.resident(pair.out) || policy.resident(pair.in)) { continue; }
        // The SSD tier's eviction gate: its demotion allowance, which only victims without a host copy need. A refused
        // one leaves the pairs behind it, whose victims may have a copy (until 28 December 2026 it ended the sweep).
        if (tier_ != nullptr && !evictable_(pair.out)) { continue; }
        if (pool.controller->exchange(pair.in, pair.out, round_, pool.commands)) {
            a.done[pair.in] = 1;
            a.touched.push_back(pair.in);
            ++done;
        }
    }
    for (const std::uint32_t k : a.touched) { a.done[k] = 0; }
}

void ExpertResidency::seed_prompt(std::span<const std::uint32_t> uses, double scale) {
    if (resident_) { return; }
    if (uses.size() != static_cast<std::size_t>(layers_) * experts_) {
        throw std::invalid_argument("expert residency: prompt uses have another key count");
    }
    if (!(scale > 0.0) || frozen_) { return; }
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        group_.clear();
        amounts_.clear();
        for (std::uint32_t expert = 0; expert < experts_; ++expert) {
            const std::uint32_t key = layer * experts_ + expert;
            if (uses[key] == 0) { continue; }
            group_.push_back(key);
            amounts_.push_back(scale * static_cast<double>(uses[key]));
        }
        if (group_.empty()) { continue; }
        pools_[pool_of_layer_[layer]].controller->credit(group_, amounts_);
    }
}

ExpertResidency::SavedState ExpertResidency::saved_state() const {
    SavedState out;
    const std::size_t keys = static_cast<std::size_t>(layers_) * experts_;
    out.counts.resize(keys);
    // Halved counts are fractions below ~2 kLfruHalvingPeriod; the file keeps them rounded.
    for (std::uint32_t key = 0; key < keys; ++key) {
        out.counts[key] = static_cast<std::uint32_t>(std::lround(pool_of(key).controller->policy().count(key)));
    }
    // Every pool's residents by score, a pool's age (its own ticks) scaled to layer calls of every
    // layer so scores compare across pools (warm_start loads each pool's keys in this order).
    std::vector<std::pair<double, std::uint32_t>> ranked;
    for (const auto& pool : pools_) {
        const auto& policy = pool.controller->policy();
        const double scale = static_cast<double>(layers_) / static_cast<double>(pool.layers.size());
        for (const std::uint32_t key : policy.residents()) {
            const double count = policy.count(key), score = policy.score(key);
            const double age   = score > 0.0 ? count / score - 1.0 : 0.0;
            ranked.emplace_back(score > 0.0 ? count / (age * scale + 1.0) : 0.0, key);
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    out.ranked.reserve(ranked.size());
    for (const auto& [score, key] : ranked) { out.ranked.push_back(key); }
    return out;
}

std::uint32_t ExpertResidency::warm_start(const SavedState& state, std::uint32_t count_cap, std::uint32_t max_keys,
                                          cudaStream_t compute) {
    const std::uint32_t total = frames();
    if (total == 0) { return 0; }
    if (!state.counts.empty() && state.counts.size() != static_cast<std::size_t>(layers_) * experts_) {
        throw std::invalid_argument("expert residency: the saved state has another key count");
    }
    std::vector<std::uint32_t> counts(state.counts);
    for (auto& count : counts) { count = std::min(count, count_cap); }
    // Each pool loads its own keys, best first, up to its share of max_keys (with a tier: only keys
    // the warm pre-fill put in RAM).
    std::vector<std::vector<std::uint32_t>> keys(pools_.size());
    for (const std::uint32_t key : state.ranked) {
        if (key >= static_cast<std::uint32_t>(layers_) * experts_) { continue; }
        if (tier_ != nullptr && tier_->record(key) == nullptr) { continue; }
        keys[pool_of_layer_[key / experts_]].push_back(key);
    }
    load_commands_.clear();
    std::uint32_t loaded = 0;
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        Pool& pool = pools_[p];
        if (pool.frames == 0) { continue; }
        const auto share = static_cast<std::uint32_t>(static_cast<std::uint64_t>(max_keys) * pool.frames / total);
        const std::span<const std::uint32_t> ranked(keys[p].data(), std::min<std::size_t>(keys[p].size(), share));
        pool.commands.clear();
        loaded += pool.controller->seed(ranked, counts, pool.commands);
        take_loads(pool.commands);
    }
    issue_loads(compute);
    stats_.promotions -= loaded; // issue_loads counted them; they are seeds, not promotions
    stats_.seeded += loaded;
    sync_copies();
    publish_landed();
    if (table_dirty_) { upload_table(compute); }
    return loaded;
}

// ---- after a GPU memory shortage -----------------------------------------------------------------------

void ExpertResidency::report_half_changed() {
    throw DeviceMemoryExhausted("out of device memory: an earlier shortage left the expert cache half changed");
}

void ExpertResidency::forget_loans() noexcept {
    if (resident_) { return; }
    ++generation_;
    half_changed_ = true; // until rebuild(): a lane's release must start nothing here
}

void ExpertResidency::reset(cudaStream_t compute) {
    load_commands_.clear();
    hold_loads_ = held_ = false;
    reserved_.clear();
    landing_per_layer_ = 0;
    landing_uploaded_  = true; // the next round writes the landing table whatever it reserves
    decode_round_      = false;
    for (Batch& batch : in_flight_) { spare_events_.push_back(batch.done); }
    in_flight_.clear();
    bounce_pending_[0] = bounce_pending_[1] = false;
    if (tier_ != nullptr) {
        auto& host               = tier_->controller();
        const std::uint32_t keys = layers_ * experts_;
        // What VRAM took or was to take from RAM: the pins of the loads and of the queue go, and a copy of an expert that
        // VRAM held too is its only one now.
        for (std::uint32_t key = 0; key < keys; ++key) {
            if (std::exchange(copies_in_flight_[key], std::uint16_t{0}) != 0) { host.promotion_completed(key, false); }
            if (std::exchange(queue_pinned_[key], std::uint8_t{0}) != 0) { host.unqueued(key); }
            queue_mark_[key] = 0;
            demoting_[key]   = 0;
            if (const std::int32_t slot = host.slot_of(key);
                slot >= 0 && host.state(static_cast<std::uint32_t>(slot)) == expert_cache::SlotState::kShadow) {
                std::uint32_t unused = 0;
                (void)host.vram_evicted(key, false, unused);
            }
        }
        queue_pinned_keys_.clear();
        // The demotions under way: a record read from the artifact counts once it is there, a frame's copy never does.
        for (const auto& demotion : demotions_) {
            bool landed = false;
            if (demotion.refill != HostExpertTier::kNoRefill) {
                while (tier_->refill_state(demotion.refill) == 0) { std::this_thread::yield(); }
                landed = tier_->refill_state(demotion.refill) == 1;
                tier_->refill_release(demotion.refill);
            }
            if (landed) {
                host.demotion_completed(demotion.key, demotion.slot, false);
            } else {
                host.demotion_failed(demotion.key, demotion.slot);
            }
            if (demotion.done != nullptr) { spare_events_.push_back(demotion.done); }
        }
        demotions_.clear();
        // One whose copy was refused before it was listed.
        for (std::uint32_t slot = 0; slot < host.config().slots; ++slot) {
            if ((host.pins(slot) & expert_cache::kPinD2H) != 0) { host.demotion_failed(host.key(slot), slot); }
        }
    }
    for (Pool& pool : pools_) {
        // A resize that stopped half way can have unmapped chunks the count still names.
        if (pool.arena) {
            pool.frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(pool.frames, pool.arena->mapped_bytes() / pool.pitch));
        }
        pool.controller = make_controller(pool);
        pool.commands.clear();
        pool.controller->resize(pool.frames, pool.commands);
        pool.commands.clear();
    }
    stats_.lent_frames = 0;
    lend_broken_       = false;
    frozen_            = false;
    std::fill_n(static_cast<std::int32_t*>(table_host_.data()), static_cast<std::size_t>(layers_) * experts_, -1);
    upload_table(compute);
    if (tier_ != nullptr) {
        dirty_.clear();
        tier_->take_dirty(dirty_);
        dirty_.clear();
        auto* records = static_cast<const std::uint8_t**>(records_host_.data());
        for (std::uint32_t key = 0; key < layers_ * experts_; ++key) { records[key] = tier_->record_tagged(key); }
        upload_pinned(records_device_.p, records_host_.data(), records_device_.bytes, compute);
    }
    CUDA_CHECK(cudaStreamSynchronize(compute));
    half_changed_ = false;
}

bool ExpertResidency::rebuild(cudaStream_t compute) noexcept {
    if (resident_) { return true; }
    // A second shortage while the caller's is not over: what it left is reset as well, this time without loads.
    try {
        if (!settle_after_memory_exhausted()) { return false; }
        const SavedState ranking = saved_state();
        for (const bool warm : {true, false}) {
            try {
                reset(compute);
                if (warm) {
                    const Changing changing(*this);
                    (void)warm_start(ranking, std::numeric_limits<std::uint32_t>::max(), frames(), compute);
                }
                return true;
            } catch (const DeviceMemoryExhausted&) {
                if (!warm || !settle_after_memory_exhausted()) { return false; }
            }
        }
        return false;
    } catch (...) { return false; }
}

std::uint32_t ExpertResidency::pool_lendable(const Pool& pool) const noexcept {
    // A quarter of the frames is never lent, and a lease is one contiguous run: after a lease in the
    // middle of the pool the next one fits only the longest piece left (FP8 SSD tier, 16,384-token
    // prefill: the wide arena, walk area and ring leases once failed "no run of frames to lend").
    const std::uint32_t lent = pool.controller->loaned_frames(), floor = pool.frames / 4;
    const std::uint32_t total = pool.frames > lent + floor ? pool.frames - lent - floor : 0;
    return std::min(total, pool.controller->longest_unloaned_run());
}

std::size_t ExpertResidency::lend_pool() const noexcept {
    std::size_t best = 0;
    std::uint64_t best_bytes = 0;
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(pool_lendable(pools_[p])) * pools_[p].pitch;
        if (bytes > best_bytes) {
            best       = p;
            best_bytes = bytes;
        }
    }
    return best;
}

std::uint64_t ExpertResidency::lendable_bytes() const noexcept {
    if (pools_.empty()) { return 0; } // resident: nothing to lend
    const Pool& pool = pools_[lend_pool()];
    return static_cast<std::uint64_t>(pool_lendable(pool)) * pool.pitch;
}

std::uint64_t ExpertResidency::lend_pitch() const noexcept { return pools_.empty() ? 0 : pools_[lend_pool()].pitch; }

std::uint64_t ExpertResidency::lend_capacity_bytes() const noexcept {
    if (pools_.empty()) { return 0; }
    // Over every pool, not the one lend_pool now ranks first by its free run: a lease in the largest pool must not
    // lower the quote of what fits once it is returned. One pool's shape at a time, so this noexcept quote allocates
    // nothing (a vector of the shapes could fail under memory pressure and end the process; RX-1154).
    std::uint64_t best = 0;
    for (const Pool& pool : pools_) {
        const LendPoolShape shape{pool.frames, pool.pitch};
        best = std::max(best, expert_offload::lend_capacity_bytes(std::span<const LendPoolShape>(&shape, 1)));
    }
    return best;
}

ExpertResidency::LendCapacity ExpertResidency::lend_capacity(std::uint32_t frames) const {
    const auto split = split_frames(frames);
    LendCapacity best;
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        const std::uint64_t lendable = split[p] - split[p] / 4;
        if (lendable * pools_[p].pitch > best.frames * best.pitch) { best = {lendable, pools_[p].pitch}; }
    }
    return best;
}

std::uint32_t ExpertResidency::lend_layers() const noexcept {
    return pools_.empty() ? 0U : static_cast<std::uint32_t>(pools_[lend_pool()].layers.size());
}

std::uint32_t ExpertResidency::apply_moves(Pool& pool, cudaStream_t compute) {
    auto* table = static_cast<std::int32_t*>(table_host_.data());
    move_to_.clear();
    move_from_.clear();
    for (const auto& command : pool.commands) {
        if (command.kind == Command::Kind::kRelocate) {
            move_to_.push_back(command.frame);
            move_from_.push_back(command.source);
            table[command.key] = static_cast<std::int32_t>(command.frame);
            table_dirty_       = true;
        } else if (absent_write(command) && table[command.key] >= 0) {
            table[command.key] = -1;
            table_dirty_       = true;
        }
    }
    // On `compute`, after every round already enqueued that reads a source frame. One launch: a
    // cudaMemcpyAsync per frame held the host ~10 ms for the ~1,300 moves of an 8K prompt's lease.
    const auto moves = static_cast<std::uint32_t>(move_to_.size());
    copy_device_blocks(pool.base(), pool.pitch, move_to_.data(), move_from_.data(), moves, compute);
    return moves;
}

ExpertResidency::FrameLease ExpertResidency::lend(std::uint64_t bytes, cudaStream_t compute,
                                                  std::span<const cudaStream_t> writers) {
    if (pools_.empty()) { throw std::logic_error("expert residency: no frames to lend"); }
    require_whole();
    if (lend_broken_) { throw std::runtime_error("expert residency: an earlier frame loan failed and could not be recovered"); }
    const std::size_t p = lend_pool();
    Pool& pool          = pools_[p];
    const auto count    = static_cast<std::uint32_t>((bytes + pool.pitch - 1) / pool.pitch);
    if (count == 0 || count > pool_lendable(pool)) { throw std::logic_error("expert residency: cannot lend that many bytes"); }
    {
        const Changing changing(*this);
        finish_demotions(compute, true); // a held frame must not be lent
        // The run's experts move by device copies, which need every promotion landed and published.
        sync_copies();
        publish_landed();
        release_reservations();
    }
    const std::vector<std::uint8_t> busy(pool.frames, 0);
    const std::optional<std::uint32_t> first = pool.controller->choose_run(count, busy);
    if (!first) { throw std::logic_error("expert residency: no run of frames to lend"); }
    pool.commands.clear();
    // With the SSD tier the loan takes experts that keep a RAM copy first: report_evictions demotes
    // nothing, so a victim without one would be read from the SSD when next used, and give_back
    // reloads only victims with a copy. In the exclusive layout (RAM holds the experts VRAM does not,
    // plus shadows) a prefill's loan is a quarter of the frames, which the shadows cover. The lowest scores
    // whatever their copies decoded IQ3_S 0.978x (worst pair 0.764x; 2026-10-27, x_iq3_64g).
    if (tier_ != nullptr) { stats_.shadows_at_loan = tier_->controller().shadow_count(); }
    const expert_cache::LfruPolicy::Admissible* first_victims = tier_ != nullptr ? &admissible_ : nullptr;
    stats_.lend_evictions += pool.controller->lend(*first, count, pool.commands, first_victims);
    // The controller has marked the run lent: it is accounted for now (lent_frames), and the steps below either
    // complete or return it (run_lend_steps), so a throw never leaves loaned frames without an owner.
    FrameLease lease{static_cast<std::uint32_t>(p), *first, count,
                     DeviceSpan{pool.base() + static_cast<std::size_t>(*first) * pool.pitch,
                                static_cast<std::size_t>(count) * pool.pitch},
                     generation_};
    stats_.lent_frames += count;
    bool settled = false;
    expert_cache::LendSteps steps;
    steps.report = [&] { report_evictions(pool.commands); };
    steps.pins   = [&] { sync_queue_pins(); };
    steps.settle = [&] {
        const std::uint32_t moved = apply_moves(pool, compute);
        if (!settled) { stats_.lend_relocations += moved; }
        settled = true;
        if (table_dirty_) { upload_table(compute); }
        // The refills of victims without a RAM copy can take the slots of other experts in RAM (report_evictions). A
        // loan may come after this round's boundary uploaded where each record lies, so the round's kernels need the
        // records as they lie now: an entry left behind names a slot that a refill is writing.
        upload_records(compute);
    };
    // The run's new user writes it only after the moves have read it, and after every round already
    // on `compute` that reads its evicted experts (a run of victims and free frames moves nothing,
    // so the fence does not depend on the moves).
    steps.fence = [&] {
        if (writers.empty()) { return; }
        CUDA_CHECK(cudaEventRecord(table_ready_, compute));
        for (const cudaStream_t writer : writers) { CUDA_CHECK(cudaStreamWaitEvent(writer, table_ready_, 0)); }
    };
    steps.give_back = [&] { give_back(lease, compute); };
    bool unrecoverable = false;
    try {
        expert_cache::run_lend_steps(steps, unrecoverable);
    } catch (const DeviceMemoryExhausted&) {
        half_changed_ = half_changed_ || unrecoverable; // a rebuild puts it right
        throw;
    } catch (const std::exception& error) {
        if (!unrecoverable) { throw; }
        // The run's frames and the device table could not be restored: not an error a request recovery can repair
        // (RecoverableExecutionError), so the Engine stops (RX-350), and any later loan is refused.
        lend_broken_ = true;
        throw std::runtime_error(std::string("expert residency: a frame loan failed and could not be undone: ") +
                                 error.what());
    } catch (...) {
        lend_broken_ = lend_broken_ || unrecoverable;
        throw;
    }
    return lease;
}

ExpertResidency::FrameLease ExpertResidency::split(FrameLease& lease, std::uint64_t head_bytes) const {
    if (!lease.valid()) { return {}; }
    const std::uint64_t pitch = pools_[lease.pool].pitch;
    const auto head           = static_cast<std::uint32_t>((head_bytes + pitch - 1) / pitch);
    if (head >= lease.count) { return {}; }
    FrameLease tail{lease.pool, lease.first + head, lease.count - head,
                    DeviceSpan{static_cast<std::byte*>(lease.memory.data) + static_cast<std::size_t>(head) * pitch,
                               static_cast<std::size_t>(lease.count - head) * pitch},
                    lease.generation};
    lease.count        = head;
    lease.memory.bytes = static_cast<std::size_t>(head) * pitch;
    return tail;
}

void ExpertResidency::give_back(FrameLease& lease, cudaStream_t compute) {
    if (!lease.valid()) { return; }
    if (lease.generation != generation_) { // the cache was rebuilt since: the frames are its own again
        lease = {};
        return;
    }
    require_whole();
    const Changing changing(*this);
    release_loads();
    Pool& pool = pools_[lease.pool];
    pool.commands.clear();
    // Decode rounds reserve landing frames for every layer from the scarcest pool (before_round). With
    // every expert in RAM, when the returned run lets them, the frames stay free and decode's misses
    // land in them (NVFP4 Dense8, one pool: MTP 4 at 4K + 512 154.8 tok/s against 137.5 with the
    // refill, plain equal to the refill-free route, 2026-10-17); when another pool has none to spare
    // (a GGUF import's record sizes), landing reserves nothing and the loans' victims reload instead
    // (IQ3_S: MTP 185.4 against 162.2, plain 129.0 against 115.7). The SSD tier reloads only victims
    // with a RAM copy (`admissible_`) and still lands (FP8: 44.0-44.2 tok/s against 39.6-43.5 without).
    std::uint32_t landing = kLandingSlots;
    for (std::size_t p = 0; p < pools_.size(); ++p) {
        const std::uint32_t free = pools_[p].controller->free_frames() + (p == lease.pool ? lease.count : 0U);
        landing = std::min<std::uint32_t>(landing, free / static_cast<std::uint32_t>(pools_[p].layers.size()));
    }
    // In the exclusive layout frames that can take landings stay free for them as without the tier: every lent
    // victim with a RAM copy keeps it there, and the refill left Dense8 no landings (0 a request against ~1,000 with
    // every expert in RAM; decode 0.892x with it, 0.920x without, 2026-10-27). Nor does a loan's victims' reload pay where decode lands nothing:
    // its rounds fill the room themselves (kFillPerLayer).
    pool.controller->give_back(lease.first, lease.count, pool.commands,
                               (layout_.decode_lands && landing == 0) || (tier_ != nullptr && !exclusive_),
                               tier_ != nullptr ? &admissible_ : nullptr);
    stats_.lent_frames -= lease.count;
    lease = {};
    load_commands_.clear();
    take_loads(pool.commands);
    issue_loads(compute); // queued experts load into the run once `compute` reaches here
    sync_queue_pins();
}

void ExpertResidency::take_loads(std::vector<Command>& commands) {
    for (const auto& command : commands) {
        if (command.kind == Command::Kind::kCopy) { load_commands_.push_back(command); }
    }
}

void ExpertResidency::issue_loads(cudaStream_t compute) {
    if (load_commands_.empty()) { return; }
    CUDA_CHECK(cudaEventRecord(table_ready_, compute));
    if (hold_loads_) {
        held_ = true;
        return;
    }
    start_loads();
}

void ExpertResidency::release_loads() {
    if (std::exchange(held_, false)) {
        const Changing changing(*this);
        start_loads();
    }
}

void ExpertResidency::start_loads() {
    std::vector<Batch::Load> loads;
    for (const auto& command : load_commands_) { loads.push_back({command.key, command.frame, command.serial}); }
    load_commands_.clear();
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, table_ready_, 0));
    // A prefill promotes thousands of records (~1.2 s of link at x8): batched copies keep the host
    // free, and an event per group publishes the group's experts as soon as it lands.
    CopyBatch copies(copy_stream_);
    // Unpinned records (the SSD tier past the page-locking limit): copied from pageable memory the
    // driver would stage synchronously at ~13 GB/s while holding this thread (RTX 5090, x8), so
    // they go through the tier's pinned bounce slots instead: the copy threads fill one half while
    // the link drains the other, and the DMA runs at the link rate (~50 GB/s at 5.0 x16).
    struct Bounced {
        std::uint8_t* frame;
        const std::uint8_t* record; // unpinned
        std::uint64_t bytes;        // the layer bank's record stride
    };
    std::vector<Bounced> bounced;
    std::vector<std::pair<std::uint8_t*, const std::uint8_t*>> fill;
    const auto drain_bounced = [&] {
        if (bounced.empty()) { return; }
        copies.flush(); // stream order with the pending pinned copies
        const std::uint32_t half = tier_->bounce_slots() / 2;
        for (std::size_t at = 0; at < bounced.size(); at += half) {
            const std::size_t n = std::min<std::size_t>(half, bounced.size() - at);
            const std::uint32_t h = bounce_half_;
            if (bounce_pending_[h]) { CUDA_CHECK(cudaEventSynchronize(bounced_[h])); } // its last DMA read it
            fill.clear();
            for (std::size_t i = 0; i < n; ++i) { fill.emplace_back(tier_->bounce_slot(h * half + static_cast<std::uint32_t>(i)), bounced[at + i].record); }
            tier_->copy_records(fill);
            CopyBatch from_bounce(copy_stream_);
            for (std::size_t i = 0; i < n; ++i) { from_bounce.add(bounced[at + i].frame, fill[i].first, bounced[at + i].bytes); }
            from_bounce.flush();
            CUDA_CHECK(cudaEventRecord(bounced_[h], copy_stream_));
            bounce_pending_[h] = true;
            bounce_half_       = h ^ 1U;
        }
        stats_.unpinned_promotions += bounced.size();
        bounced.clear();
    };
    static_assert(kLoadsPerEvent <= static_cast<std::size_t>(ops::offloaded_moe::csf::kMaxInPlaceJobs));
    ops::offloaded_moe::csf::InPlaceJobs expansions; // a batch's CSF records, expanded in their frames
    // The frames (pool << 32 | frame) of in-flight batches that expand CSF records, and the newest such batch's event.
    const auto frame_id = [&](const Batch::Load& load) {
        return static_cast<std::uint64_t>(pool_of_layer_[load.key / experts_]) << 32U | load.frame;
    };
    std::unordered_set<std::uint64_t> expanding;
    cudaEvent_t newest_expanding = nullptr;
    for (const Batch& old : in_flight_) {
        if (!old.expands) { continue; }
        for (const auto& load : old.loads) { expanding.insert(frame_id(load)); }
        newest_expanding = old.done;
    }
    for (std::size_t first = 0; first < loads.size(); first += kLoadsPerEvent) {
        Batch batch;
        batch.loads.assign(loads.begin() + static_cast<std::ptrdiff_t>(first),
                           loads.begin() + static_cast<std::ptrdiff_t>(std::min(loads.size(), first + kLoadsPerEvent)));
        expansions.count = 0;
        // A frame whose earlier copy is still being expanded (its key evicted and re-admitted meanwhile) takes this
        // copy only after that expansion, which would otherwise overwrite it: the copies then wait for the newest
        // expanding batch (expansions run in order). Rare, so the copy engine normally never waits.
        if (newest_expanding != nullptr) {
            const bool conflict = std::any_of(batch.loads.begin(), batch.loads.end(),
                                              [&](const Batch::Load& load) { return expanding.contains(frame_id(load)); });
            if (conflict) {
                copies.flush();
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, newest_expanding, 0));
            }
        }
        for (const auto& load : batch.loads) {
            const std::uint32_t layer  = load.key / experts_;
            const std::uint32_t expert = load.key % experts_;
            const Pool& pool           = pools_[pool_of_layer_[layer]];
            const std::uint8_t* source;
            if (tier_ != nullptr) {
                // T1: the RAM slot is pinned until the copy completes (admission required a host copy,
                // and the Queue pin kept it since). An unpinned record never moves.
                source = tier_->record(load.key);
                if (source == nullptr) {
                    source = tier_->unpinned_record(load.key);
                    if (source == nullptr) { throw std::logic_error("expert residency: a promotion lost its host copy"); }
                }
                auto& host = tier_->controller();
                if (copies_in_flight_[load.key]++ == 0) {
                    if (queue_pinned_[load.key] == 0) { host.queued(load.key); }
                    host.promotion_issued(load.key); // Queue -> H2D
                } else if (queue_pinned_[load.key] != 0) {
                    host.unqueued(load.key); // an earlier copy of the key still holds the H2D pin
                }
                queue_pinned_[load.key] = 0;
            } else {
                // Streamed banks have no contiguous base address.
                source = banks_[layer] + static_cast<std::size_t>(expert) * host_strides_[layer];
            }
            // The bank's own record: its stride, the pool's pitch.
            auto* destination = pool.base() + static_cast<std::size_t>(load.frame) * pool.pitch;
            if (tier_ != nullptr && source == tier_->unpinned_record(load.key)) {
                bounced.push_back({destination, source, host_strides_[layer]});
                continue;
            }
            // A frame written by a pending bounced copy and then by this one keeps stream order.
            for (const auto& b : bounced) {
                if (b.frame == destination) {
                    drain_bounced();
                    break;
                }
            }
            // A CSF record (full mode: the bank's own; the tier: a compressed slot, its table in the slot's tail, which
            // the H2D pin keeps until the batch's expansion is done): its compressed bytes, expanded in the frame below.
            const ops::offloaded_moe::csf::BankTables* csf = csf_tables_.empty() || !csf_tables_[layer] ? nullptr
                                                                                                           : &csf_tables_[layer];
            if (csf != nullptr) {
                const std::size_t at = static_cast<std::size_t>(expert) * csf_words_;
                copies.add(destination, source, csf->host[at + csf_words_ - 1]);
                expansions.job[expansions.count++] = {destination, csf->device + at};
                continue;
            }
            if (const std::uint32_t* table = tier_ != nullptr ? tier_->record_csf(load.key) : nullptr; table != nullptr) {
                copies.add(destination, source, table[csf_words_ - 1]);
                expansions.job[expansions.count++] = {destination, table};
                ++stats_.csf_promotions;
                continue;
            }
            copies.add(destination, source, host_strides_[layer]);
        }
        drain_bounced();
        copies.flush();
        stats_.promotions += batch.loads.size();
        if (spare_events_.empty()) {
            cudaEvent_t event = nullptr;
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            spare_events_.push_back(event);
        }
        batch.done = spare_events_.back();
        spare_events_.pop_back();
        if (expansions.count > 0) {
            CUDA_CHECK(cudaEventRecord(copied_, copy_stream_));
            CUDA_CHECK(cudaStreamWaitEvent(expand_stream_, copied_, 0));
            ops::offloaded_moe::csf::expand_in_place(csf_shape_, expansions, expand_stream_);
            CUDA_CHECK(cudaEventRecord(batch.done, expand_stream_)); // after the copies too
            batch.expands = true;
            for (const auto& load : batch.loads) { expanding.insert(frame_id(load)); }
            newest_expanding = batch.done;
        } else {
            CUDA_CHECK(cudaEventRecord(batch.done, copy_stream_));
        }
        in_flight_.push_back(std::move(batch));
    }
}

} // namespace infernix::runtime::expert_offload
