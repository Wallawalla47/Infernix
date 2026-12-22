#include "models/qwen3_5/program/prefix/hybrid_cache.h"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/qwen3_5/program/prefix/test_seams.h"
#include "runtime/engine/context_cache/online_cost.h"
#include "runtime/prefix_cache/prefix_holds.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace infernix::models::qwen3_5::testing {
namespace {

std::atomic<std::uint32_t> restore_delay_us{0};
std::atomic<std::uint64_t> transfer_wait_count{0};
std::atomic<std::uint64_t> binding_vision_encode_count{0};
std::atomic<bool> text_pass_recording{false};
std::atomic<bool> pair_windows_on{true};
std::mutex text_pass_mutex;
std::vector<TextPass> recorded_text_passes;

} // namespace

void record_text_passes(bool enabled) {
    const std::lock_guard lock(text_pass_mutex);
    if (enabled) { recorded_text_passes.clear(); }
    text_pass_recording.store(enabled);
}

std::vector<TextPass> text_passes() {
    const std::lock_guard lock(text_pass_mutex);
    return recorded_text_passes;
}

void note_text_pass(std::uint32_t base, std::int32_t rope_delta) {
    if (!text_pass_recording.load(std::memory_order_relaxed)) { return; }
    const std::lock_guard lock(text_pass_mutex);
    recorded_text_passes.push_back(TextPass{.base = base, .rope_delta = rope_delta});
}

void set_pair_windows(bool enabled) noexcept { pair_windows_on.store(enabled); }

bool pair_windows() noexcept { return pair_windows_on.load(std::memory_order_relaxed); }

void set_restore_delay(std::uint32_t microseconds) noexcept { restore_delay_us.store(microseconds); }

std::uint32_t restore_delay() noexcept { return restore_delay_us.load(); }

std::uint64_t transfer_waits() noexcept { return transfer_wait_count.load(); }

void count_transfer_wait() noexcept { transfer_wait_count.fetch_add(1, std::memory_order_relaxed); }

std::uint64_t binding_vision_encodes() noexcept { return binding_vision_encode_count.load(); }

void count_binding_vision_encode() noexcept { binding_vision_encode_count.fetch_add(1, std::memory_order_relaxed); }

} // namespace infernix::models::qwen3_5::testing

namespace infernix::models::qwen3_5::detail {

using runtime::prefix_cache::CacheCostModel;
using runtime::prefix_cache::CopyState;
using runtime::prefix_cache::InsertResult;
using runtime::prefix_cache::kNoId;
using runtime::prefix_cache::NodePin;
using runtime::prefix_cache::NodeRef;
using runtime::prefix_cache::NodeView;
using runtime::prefix_cache::PrefixIndexConfig;
using runtime::prefix_cache::SnapshotPin;
using runtime::prefix_cache::SnapshotRef;
using runtime::prefix_cache::SnapshotView;
using runtime::prefix_cache::TapPlannerConfig;

namespace {

constexpr auto kFullPage = static_cast<std::uint32_t>(kPagedKVPageSize);
// The Host slab pool's page-locked chunk, also its resize step under RAM pressure (HostSlabStore::kChunkBytes).
constexpr std::size_t kHostChunkBytes = runtime::prefix_cache::HostSlabStore::kChunkBytes;

std::span<const std::byte* const> const_records(const std::vector<std::byte*>& records) noexcept {
    return {reinterpret_cast<const std::byte* const*>(records.data()), records.size()};
}

} // namespace

HybridPrefixCache::HybridPrefixCache(const PrefixIndexConfig& config, TapPlannerConfig taps,
                                     LogicalKVPageStore& text_pages,
                                     LogicalKVPageStore* backend_pages, StateImageStore& states,
                                     qwen3_5::StateImageDevicePool& state_pool,
                                     const HybridHostLayout& host, std::uint32_t locked_slabs,
                                     std::vector<HybridRestoreLayer> layers,
                                     StartupPhaseScope* pin_progress,
                                     const std::filesystem::path& ssd_directory, std::uint64_t ssd_write_bytes_per_hour,
                                     const std::filesystem::path& ssd_kept_file)
    : config_(config), taps_(taps), text_pages_(&text_pages), backend_pages_(backend_pages),
      states_(&states), state_pool_(&state_pool), host_layout_(host), images_(config.max_snapshots),
      layers_(std::move(layers)) {
    if (host.backend.has_value() != (backend_pages != nullptr)) {
        throw std::invalid_argument("hybrid Host layout does not match the backend KV pool");
    }
    const auto attention_layers   = static_cast<std::size_t>(std::count_if(
        layers_.begin(), layers_.end(), [](const HybridRestoreLayer& l) { return l.attention; }));
    const std::size_t text_planes = text_pages.physical_pool().plane_count();
    if (layers_.empty() || attention_layers == 0 || text_planes % attention_layers != 0) {
        throw std::invalid_argument("hybrid restore layers do not match the text KV planes");
    }
    planes_per_attention_layer_ = text_planes / attention_layers;
    for (const HybridRestoreLayer& layer : layers_) {
        if ((layer.attention && layer.index >= attention_layers) ||
            (!layer.attention && layer.index >= state_pool.linear().layer_count())) {
            throw std::invalid_argument("hybrid restore layer index is out of range");
        }
    }
    if (config.host_slabs != 0) {
        if (!config.host_blocks || host.slab_bytes == 0 || config.image_slabs != host.image_slabs) {
            throw std::invalid_argument("hybrid Host tier configuration is inconsistent");
        }
        std::function<void(std::uint64_t, std::uint64_t)> progress;
        if (pin_progress != nullptr) {
            progress = [pin_progress](std::uint64_t pinned, std::uint64_t total) { pin_progress->progress(pinned, total); };
        }
        store_ = runtime::prefix_cache::HostSlabStore(host.slab_bytes, config.host_slabs, locked_slabs, kHostChunkBytes,
                                                      "hybrid prefix cache Host tier", progress);
        // A release keeps one chunk and at least two images' slabs.
        const std::uint32_t per_chunk = store_.slabs_per_chunk();
        store_.set_floor_chunks(std::max(1U, (2U * host.image_slabs + per_chunk - 1U) / per_chunk));
        CUDA_CHECK(cudaStreamCreateWithFlags(&restore_stream_, cudaStreamNonBlocking));
    }
    // The destructor does not run when the rest of the construction throws (the SSD tier opens a file, the index
    // allocates): the members unwind by themselves, the restore stream is returned here.
    try {
        if (config.ssd_slabs != 0) {
            // Its slabs are Host slabs byte for byte, so a transfer is a plain copy (§5.7).
            ssd_ = std::make_unique<runtime::prefix_cache::SsdTier>(
                ssd_directory, config.ssd_slabs, host.slab_bytes, [this](std::uint32_t id) { return slab(id); },
                ssd_write_bytes_per_hour, /*codec=*/true, ssd_kept_file);
        }
        blocks_.reserve(config.max_nodes);
        index_.emplace(config_, *this);
        if (config.host_slabs != 0) { store_.limit_index(*index_); } // only the locked slabs serve until a growth
    } catch (...) {
        // The SSD tier's threads stop before the stream goes (none has issued a transfer yet).
        ssd_.reset();
        if (restore_stream_ != nullptr) { (void)cudaStreamDestroy(restore_stream_); }
        throw;
    }
}

bool HybridPrefixCache::poll_ssd() {
    service_ssd();
    return std::exchange(ssd_landed_, false);
}

void HybridPrefixCache::service_ssd() {
    if (!ssd_) { return; }
    // Landed Host writes first: a just-finished request's snapshots are written back before the next
    // request's prefill can displace them.
    poll();
    ssd_landed_ |= ssd_->poll(*index_);
}

runtime::prefix_cache::SsdTier::Promotion HybridPrefixCache::promote(SnapshotRef snapshot) {
    if (!ssd_) { return runtime::prefix_cache::SsdTier::Promotion::Ready; }
    return ssd_->promote(*index_, snapshot);
}

HybridPrefixCache::~HybridPrefixCache() {
    // Stores referenced by the cache may already be gone; only CUDA objects are released here.
    if (restore_stream_ != nullptr) {
        (void)cudaStreamSynchronize(restore_stream_);
        (void)cudaStreamDestroy(restore_stream_);
    }
    for (PendingWrite& write : pending_) {
        if (write.done != nullptr) {
            (void)cudaEventSynchronize(write.done);
            (void)cudaEventDestroy(write.done);
        }
    }
    recycle_events(restore_);
    for (RestoreBatch& batch : landing_) { recycle_events(batch); }
    for (cudaEvent_t event : spare_events_) { (void)cudaEventDestroy(event); }
    if (timed_begin_ != nullptr) { (void)cudaEventDestroy(timed_begin_); }
    if (timed_end_ != nullptr) { (void)cudaEventDestroy(timed_end_); }
}

void HybridPrefixCache::set_cost(const CacheCostModel& cost) {
    config_.cost = cost;
    // The link this cache measured on its own restores stands in for the compiled coefficient.
    if (h2d_measured_ > 0.0) { config_.cost.h2d_bytes_per_second = h2d_measured_; }
    index_->set_cost(config_.cost);
    // The SSD read rate is this drive's measurement, not the Engine's calibration.
    if (ssd_ && ssd_->counters().read_bytes_per_second > 0.0) {
        index_->set_ssd_rate(ssd_->counters().read_bytes_per_second);
    }
}

// ---- ids and references ------------------------------------------------------------------------

std::uint32_t HybridPrefixCache::allocate_block_id(HybridBlockPages pages) {
    if (!free_blocks_.empty()) {
        const std::uint32_t id = free_blocks_.back();
        free_blocks_.pop_back();
        blocks_[id] = pages;
        return id;
    }
    if (blocks_.size() >= kNoId - 1U) { throw std::overflow_error("hybrid block ids exhausted"); }
    // Every id can go back to free_blocks_ without allocating: release_device_block is noexcept, and runs where host
    // memory may be short (a withdrawal or eviction, RX-1062).
    if (free_blocks_.capacity() < blocks_.size() + 1U) {
        free_blocks_.reserve(std::max<std::size_t>(2 * free_blocks_.capacity(), blocks_.size() + 1U));
    }
    blocks_.emplace_back(pages);
    return static_cast<std::uint32_t>(blocks_.size() - 1U);
}

void HybridPrefixCache::free_block_id(std::uint32_t id) noexcept {
    blocks_[id].reset();
    free_blocks_.push_back(id);
}

const HybridBlockPages& HybridPrefixCache::block(std::uint32_t device_id) const {
    if (device_id >= blocks_.size() || !blocks_[device_id]) {
        throw std::logic_error("hybrid block id is not registered");
    }
    return *blocks_[device_id];
}

void HybridPrefixCache::retain(const HybridBlockPages& pages, std::uint32_t text_columns,
                               std::uint32_t backend_columns) {
    const auto check = [&](LogicalKVPageStore& store, LogicalKVPageHandle page,
                           std::uint32_t columns) {
        if (!store.can_retain_reference(page, false) || !store.device_resident(page) ||
            store.committed_columns(page) < columns) {
            throw std::logic_error("hybrid cache page is not retainable");
        }
    };
    check(*text_pages_, pages.text, text_columns);
    if (pages.backend.has_value() != (backend_pages_ != nullptr)) {
        throw std::logic_error("hybrid block does not match the KV pools");
    }
    if (pages.backend) { check(*backend_pages_, *pages.backend, backend_columns); }
    const auto retain_one = [&](LogicalKVPageStore& store, LogicalKVPageHandle page,
                                std::uint32_t columns) {
        // A committed full page (or a finishing sequence's tail) receives no further writes.
        // Clearing the writer flag lets later readers pin it as an immutable source.
        if (store.writer_references(page) != 0) { store.set_writer(page, false); }
        store.retain_reference(page, false);
        if (columns != 0) { store.protect_coverage(page, columns); }
    };
    retain_one(*text_pages_, pages.text, text_columns);
    if (pages.backend) { retain_one(*backend_pages_, *pages.backend, backend_columns); }
}

void HybridPrefixCache::release(const HybridBlockPages& pages) noexcept {
    if (!text_pages_->release_reference(pages.text, false)) { std::terminate(); }
    if (pages.backend &&
        (backend_pages_ == nullptr || !backend_pages_->release_reference(*pages.backend, false))) {
        std::terminate();
    }
}

void HybridPrefixCache::adopt_destination(const HybridBlockPages& pages, std::uint32_t columns) {
    if (pages.backend.has_value() != (backend_pages_ != nullptr)) {
        throw std::logic_error("hybrid restore destination does not match the KV pools");
    }
    text_pages_->publish_transfer_destination(pages.text, false);
    text_pages_->protect_coverage(pages.text, columns);
    if (pages.backend) {
        backend_pages_->publish_transfer_destination(*pages.backend, false);
        backend_pages_->protect_coverage(*pages.backend, columns);
    }
}

// ---- blocks ------------------------------------------------------------------------------------

InsertResult HybridPrefixCache::insert_block(NodeRef parent, std::uint64_t lookup_hash,
                                             std::span<const TokenId> tokens, std::uint64_t extra,
                                             HybridBlockPages pages) {
    // A new node, a host-only node and a node whose unpinned Device copy the caller's page replaces
    // adopt it; a Device copy another sequence maps (or a transfer reads) leaves it private.
    const std::optional<NodeRef> existing = index_->find_child(parent, lookup_hash, tokens, extra);
    const bool adopts = !existing || index_->node(*existing).device == CopyState::Absent ||
                        (index_->node(*existing).device == CopyState::Resident && index_->node(*existing).pins == 0);
    const std::uint32_t id = allocate_block_id(pages);
    if (adopts) {
        try {
            retain(pages, kFullPage, kFullPage);
        } catch (...) {
            free_block_id(id);
            throw;
        }
    }
    InsertResult result;
    try {
        result = index_->insert_block(parent, lookup_hash, tokens, extra, id, true);
    } catch (...) {
        if (adopts) { release(pages); }
        free_block_id(id);
        throw;
    }
    if (!result.device_attached) {
        if (adopts) { release(pages); }
        free_block_id(id);
        ++counters_.blocks_duplicate;
    } else if (result.inserted) {
        ++counters_.blocks_inserted;
    } else {
        if (result.replaced_device_id != kNoId) {
            // Not an eviction: the block keeps its Device copy, now on the caller's page.
            release(*blocks_[result.replaced_device_id]);
            free_block_id(result.replaced_device_id);
        }
        ++counters_.blocks_reattached;
    }
    return result;
}

std::uint32_t HybridPrefixCache::register_tail(HybridBlockPages pages, std::uint32_t text_columns,
                                               std::uint32_t backend_columns) {
    const std::uint32_t id = allocate_block_id(pages);
    try {
        retain(pages, text_columns, backend_columns);
    } catch (...) {
        free_block_id(id);
        throw;
    }
    return id;
}

std::uint32_t HybridPrefixCache::register_tail_copy(HybridBlockPages pages, std::uint32_t columns) {
    adopt_destination(pages, columns);
    try {
        return allocate_block_id(pages);
    } catch (...) {
        release(pages);
        throw;
    }
}

// ---- snapshot images ---------------------------------------------------------------------------

void HybridPrefixCache::attach_image(SnapshotRef snapshot, StateImageHandle image) {
    if (!index_->valid(snapshot) || snapshot.index >= images_.size() ||
        images_[snapshot.index].valid()) {
        throw std::logic_error("hybrid snapshot image binding is invalid");
    }
    images_[snapshot.index] = image;
}

StateImageHandle HybridPrefixCache::image(SnapshotRef snapshot) const {
    if (!index_->valid(snapshot) || !images_[snapshot.index].valid()) {
        throw std::logic_error("hybrid snapshot has no Device StateImage");
    }
    return images_[snapshot.index];
}

// ---- transfers ---------------------------------------------------------------------------------

void HybridPrefixCache::add_copies(PageCopies& copies, const HybridBlockPages& pages,
                                   std::uint32_t slab_id) {
    std::byte* record         = slab(slab_id);
    const std::uint32_t chunk = store_.chunk_of(slab_id);
    copies.text_pages.push_back(text_pages_->physical(pages.text));
    copies.text_records.push_back(record);
    copies.text_groups.push_back(chunk);
    if (pages.backend) {
        copies.backend_pages.push_back(backend_pages_->physical(*pages.backend));
        copies.backend_records.push_back(record + host_layout_.backend_offset);
        copies.backend_groups.push_back(chunk);
    }
}

std::uint32_t HybridPrefixCache::enqueue_to_host(const PageCopies& copies, cudaStream_t stream) const {
    std::uint32_t issued = 0;
    if (!copies.text_pages.empty()) {
        issued += text_pages_->physical_pool().copy_to_host_records(
            copies.text_pages, copies.text_records, copies.text_groups, host_layout_.text, stream);
    }
    if (!copies.backend_pages.empty()) {
        issued += backend_pages_->physical_pool().copy_to_host_records(
            copies.backend_pages, copies.backend_records, copies.backend_groups,
            *host_layout_.backend, stream);
    }
    return issued;
}

std::uint32_t HybridPrefixCache::enqueue_from_host(const PageCopies& copies, cudaStream_t stream) const {
    std::uint32_t issued = 0;
    if (!copies.text_pages.empty()) {
        issued += text_pages_->physical_pool().copy_from_host_records(const_records(copies.text_records),
                                                                      copies.text_groups, copies.text_pages,
                                                                      host_layout_.text, stream);
    }
    if (!copies.backend_pages.empty()) {
        issued += backend_pages_->physical_pool().copy_from_host_records(
            const_records(copies.backend_records), copies.backend_groups, copies.backend_pages,
            *host_layout_.backend, stream);
    }
    return issued;
}

cudaEvent_t HybridPrefixCache::take_event() {
    if (!spare_events_.empty()) {
        cudaEvent_t event = spare_events_.back();
        spare_events_.pop_back();
        return event;
    }
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

void HybridPrefixCache::order_after(cudaStream_t producer, cudaStream_t consumer) {
    cudaEvent_t ready = take_event();
    try {
        CUDA_CHECK(cudaEventRecord(ready, producer));
        CUDA_CHECK(cudaStreamWaitEvent(consumer, ready, 0));
    } catch (...) {
        spare_events_.push_back(ready);
        throw;
    }
    // The wait captured the recorded work; the event may be re-recorded.
    spare_events_.push_back(ready);
}

// ---- Host write-through ------------------------------------------------------------------------

bool HybridPrefixCache::start_snapshot_host_write(SnapshotRef snapshot, cudaStream_t producer,
                                                  cudaStream_t transfer, std::optional<double> claim) {
    if (!host_tier() || !index_->valid(snapshot) || !images_[snapshot.index].valid()) {
        return false;
    }
    {
        const SnapshotView view = index_->snapshot(snapshot);
        if (view.host != CopyState::Absent || view.device_slot == kNoId ||
            (view.tail_len != 0 && view.tail_device_copy != CopyState::Resident)) {
            return false;
        }
    }
    // Declared before the try: on a failure the catch below settles the copies and aborts the fill first.
    SnapshotPin pin(*index_, snapshot);
    if (!index_->begin_snapshot_host_fill(snapshot, claim)) {
        // It stays Device-only: its slot is then its last copy (spec §9.2).
        ++counters_.host_image_write_refusals;
        return false;
    }
    try {
        const SnapshotView view = index_->snapshot(snapshot);
        std::vector<std::byte*> segments;
        segments.reserve(host_layout_.image_slabs);
        for (std::uint32_t i = 0; i < host_layout_.image_slabs; ++i) {
            segments.push_back(slab(view.host_slabs[i]));
        }
        order_after(producer, transfer);
        std::uint32_t copies = state_pool_->copy_to_host_segments(states_->physical_slot(images_[snapshot.index]),
                                                                  view.frontier, segments, host_layout_.slab_bytes,
                                                                  transfer);
        std::uint64_t bytes = host_layout_.image_bytes;
        if (view.tail_len != 0) {
            write_scratch_.clear();
            add_copies(write_scratch_, block(view.tail_device),
                       view.host_slabs[host_layout_.image_slabs]);
            copies += enqueue_to_host(write_scratch_, transfer);
            bytes += host_layout_.block_payload_bytes;
        }
        counters_.host_write_copies += copies;
        PendingWrite write;
        write.snapshot = snapshot;
        write.done     = take_event();
        pending_.push_back(std::move(write));
        CUDA_CHECK(cudaEventRecord(pending_.back().done, transfer));
        ++counters_.host_image_writes;
        counters_.host_write_bytes += bytes;
    } catch (...) {
        // Copies may be in flight into the slabs; they return to the index only once idle.
        (void)cudaStreamSynchronize(transfer);
        if (!pending_.empty() && pending_.back().snapshot == snapshot) {
            if (pending_.back().done != nullptr) { spare_events_.push_back(pending_.back().done); }
            pending_.pop_back();
        }
        index_->abort_snapshot_host_fill(snapshot);
        throw;
    }
    (void)pin.release(); // the pending write's: publish_write unpins it
    return true;
}

void HybridPrefixCache::start_block_host_writes(std::span<const NodeRef> nodes,
                                                cudaStream_t producer, cudaStream_t transfer) {
    if (!host_tier()) { return; }
    PendingWrite write;
    write_scratch_.clear();
    const auto abort_batch = [&]() noexcept {
        for (const NodeRef node : write.nodes) {
            index_->abort_host_fill(node);
            index_->unpin_node(node);
        }
        write.nodes.clear();
    };
    try {
        // A node pinned and filling is in write.nodes before anything else can throw (abort_batch undoes those):
        // the push cannot allocate, and the pin's hold gives it back when begin_host_fill fails or refuses.
        write.nodes.reserve(nodes.size());
        for (const NodeRef node : nodes) {
            const NodeView view = index_->node(node);
            if (view.device != CopyState::Resident || view.host != CopyState::Absent) { continue; }
            // No snapshot at or below the block: no resume can pass through it (a request that reaches it
            // again recomputes it from a snapshot above), so a Host copy would only take a slab and link time
            // until the dead-KV sweep (a prefill cancelled past its last tap, a generation that left no endpoint).
            if (view.live_snapshots_below == 0) { continue; }
            NodePin pin(*index_, node);
            const std::optional<std::uint32_t> slab_id = index_->begin_host_fill(node); // may evict, and allocate
            if (!slab_id) {
                // Nothing on the Host tier that a block write may take (retained images stay, and one image's room
                // stays free): the block stays Device-only; retry at a later release.
                ++counters_.host_block_write_refusals;
                break;
            }
            write.nodes.push_back(pin.release());
            add_copies(write_scratch_, block(view.device_id), *slab_id);
        }
    } catch (...) {
        abort_batch();
        throw;
    }
    if (write.nodes.empty()) { return; }
    try {
        order_after(producer, transfer);
        counters_.host_write_copies += enqueue_to_host(write_scratch_, transfer);
        write.done = take_event();
        CUDA_CHECK(cudaEventRecord(write.done, transfer));
    } catch (...) {
        (void)cudaStreamSynchronize(transfer);
        if (write.done != nullptr) { spare_events_.push_back(write.done); }
        abort_batch();
        throw;
    }
    counters_.host_block_writes += write.nodes.size();
    counters_.host_write_bytes += write.nodes.size() * host_layout_.block_payload_bytes;
    pending_.push_back(std::move(write));
}

void HybridPrefixCache::publish_write(PendingWrite& write) {
    // Deepest first: a block joins the Device LRU as its pin goes, and deeper blocks are evicted before shallower
    // ones (as release_path orders a lane's).
    for (auto node = write.nodes.rbegin(); node != write.nodes.rend(); ++node) {
        index_->complete_host_fill(*node);
        index_->unpin_node(*node);
    }
    if (write.snapshot) {
        index_->complete_snapshot_host_fill(*write.snapshot);
        index_->unpin_snapshot(*write.snapshot);
    }
    spare_events_.push_back(write.done);
    write.done = nullptr;
}

void HybridPrefixCache::poll() {
    // Every write shares the transfer stream and every restore the restore stream, so each list
    // completes in submission order.
    while (!pending_.empty()) {
        const cudaError_t status = cudaEventQuery(pending_.front().done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        publish_write(pending_.front());
        pending_.pop_front();
    }
    while (!landing_.empty()) {
        const cudaError_t status = cudaEventQuery(landing_.front().layers.back());
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        finish_landing(landing_.front());
        landing_.pop_front();
    }
    // SSD transfers land on their own threads; the index learns of them here (§5.7). New write-backs
    // start only from poll_ssd, between rounds.
    if (ssd_) { ssd_->settle(*index_); }
}

void HybridPrefixCache::drain() {
    while (!pending_.empty()) {
        CUDA_CHECK(cudaEventSynchronize(pending_.front().done));
        publish_write(pending_.front());
        pending_.pop_front();
    }
    while (!landing_.empty()) {
        CUDA_CHECK(cudaEventSynchronize(landing_.front().layers.back()));
        finish_landing(landing_.front());
        landing_.pop_front();
    }
}

bool HybridPrefixCache::settle_oldest_transfer() {
    // A Host write's blocks become evictable as it lands, and so do a prefetch's; a lane's restore lands blocks
    // the lane maps, which waiting cannot make evictable. So the oldest write is waited for, or without one the
    // oldest prefetch (the restore stream runs in order: batches submitted before it land with it).
    // A pending write may hold a snapshot's tail page as well as blocks (its image write pins the tail, which the
    // index's transfer-held block count does not name), so any pending write is waited for: without that a pause's
    // one-page tail copy found no room beside its lane's own write and published no resume point.
    if (!pending_.empty()) {
        CUDA_CHECK(cudaEventSynchronize(pending_.front().done));
    } else if (index_->device_transfer_held_blocks() == 0) {
        return false;
    } else {
        const auto prefetch = std::find_if(landing_.begin(), landing_.end(),
                                           [](const RestoreBatch& batch) { return batch.prefetch; });
        if (prefetch == landing_.end()) { return false; }
        CUDA_CHECK(cudaEventSynchronize(prefetch->layers.back()));
    }
    testing::count_transfer_wait();
    poll();
    return true;
}

// ---- Host restores -----------------------------------------------------------------------------

void HybridPrefixCache::open_restore(cudaStream_t producer) {
    if (!host_tier() || restore_.open) {
        throw std::logic_error("hybrid restore cannot be opened");
    }
    order_after(producer, restore_stream_);
    // A test's delay (testing::set_restore_delay): a host function holds the restore stream, and nothing else.
    if (const std::uint32_t delay = testing::restore_delay(); delay != 0) {
        CUDA_CHECK(cudaLaunchHostFunc(
            restore_stream_,
            [](void* microseconds) {
                std::this_thread::sleep_for(std::chrono::microseconds(reinterpret_cast<std::uintptr_t>(microseconds)));
            },
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(delay))));
    }
    restore_.open = true;
}

void HybridPrefixCache::restore_block(NodeRef node, HybridBlockPages destination) {
    if (!restore_.open || restore_.submitted) {
        throw std::logic_error("hybrid restore is not open");
    }
    const NodeView view = index_->node(node);
    if (view.device != CopyState::Absent || view.host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source block is not host-only");
    }
    adopt_destination(destination, kFullPage);
    // From the adoption the destination is the cache's: every failure below returns it, and a Filling node is in
    // restore_.nodes (abort_restore aborts those) before anything else can throw.
    std::uint32_t id = 0;
    try {
        id = allocate_block_id(destination);
    } catch (...) {
        release(destination);
        throw;
    }
    try {
        runtime::prefix_cache::reserve_for_push(restore_.nodes);
        index_->begin_device_fill(node, id);
    } catch (...) {
        release(destination);
        free_block_id(id);
        throw;
    }
    restore_.nodes.push_back(node); // reserved
    add_copies(restore_.copies, destination, view.host_slab);
}

void HybridPrefixCache::restore_tail(SnapshotRef snapshot, HybridBlockPages destination) {
    if (!restore_.open || restore_.submitted || restore_.tail) {
        throw std::logic_error("hybrid restore is not open");
    }
    const SnapshotView view = index_->snapshot(snapshot);
    if (view.tail_len == 0 || view.tail_device_copy != CopyState::Absent ||
        view.host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source tail is not host-only");
    }
    adopt_destination(destination, view.tail_len);
    std::uint32_t id = 0;
    try {
        id = allocate_block_id(destination);
    } catch (...) {
        release(destination);
        throw;
    }
    try {
        index_->begin_tail_device_fill(snapshot, id);
    } catch (...) {
        release(destination);
        free_block_id(id);
        throw;
    }
    restore_.tail = snapshot;
    add_copies(restore_.tail_copies, destination, view.host_slabs[host_layout_.image_slabs]);
}

void HybridPrefixCache::restore_image(SnapshotRef snapshot, std::int32_t device_slot) {
    if (!restore_.open || restore_.submitted || restore_.image) {
        throw std::logic_error("hybrid restore is not open");
    }
    if (index_->snapshot(snapshot).host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source image is not on the Host tier");
    }
    if (restore_.tail && *restore_.tail != snapshot) {
        throw std::logic_error("hybrid restore mixes two snapshots");
    }
    restore_.image      = snapshot;
    restore_.image_slot = device_slot;
}

void HybridPrefixCache::submit_restore() {
    if (!restore_.open || restore_.submitted) {
        throw std::logic_error("hybrid restore is not open");
    }
    std::vector<const std::byte*> segments;
    std::uint32_t frontier = 0; // the restored image's
    if (restore_.image) {
        const SnapshotView view = index_->snapshot(*restore_.image);
        frontier                = view.frontier;
        segments.reserve(host_layout_.image_slabs);
        for (std::uint32_t i = 0; i < host_layout_.image_slabs; ++i) {
            segments.push_back(slab(view.host_slabs[i]));
        }
    }
    const auto record = [&]() {
        cudaEvent_t event = take_event();
        try {
            CUDA_CHECK(cudaEventRecord(event, restore_stream_));
        } catch (...) {
            spare_events_.push_back(event);
            throw;
        }
        return event;
    };
    // Prelude: what activation reads (the snapshot tail), what a pass reads outside the layer
    // stack (backend KV, the continuation hidden, DFlash local state and MTP's KV window).
    // One batch at a time measures the link: a timed event before its first copy and one after its last, on the
    // restore stream, so the interval is the copies' own (runtime/engine/context_cache/online_cost.h).
    const std::uint64_t batch_bytes =
        (restore_.nodes.size() + (restore_.tail ? 1U : 0U)) * host_layout_.block_payload_bytes +
        (restore_.image ? host_layout_.image_bytes : 0U);
    const bool timed = timed_ticket_ == 0 && batch_bytes >= runtime::kH2dSampleMinimumBytes;
    if (timed) {
        if (timed_begin_ == nullptr) { CUDA_CHECK(cudaEventCreate(&timed_begin_)); }
        if (timed_end_ == nullptr) { CUDA_CHECK(cudaEventCreate(&timed_end_)); }
        CUDA_CHECK(cudaEventRecord(timed_begin_, restore_stream_));
    }
    std::uint64_t copies = enqueue_from_host(restore_.tail_copies, restore_stream_);
    if (!restore_.copies.backend_pages.empty()) {
        copies += backend_pages_->physical_pool().copy_from_host_records(
            const_records(restore_.copies.backend_records), restore_.copies.backend_groups,
            restore_.copies.backend_pages, *host_layout_.backend, restore_stream_);
    }
    if (restore_.image) {
        copies += state_pool_->copy_from_host_segments(
            segments, host_layout_.slab_bytes, restore_.image_slot, frontier,
            qwen3_5::StateImagePart{.kind = qwen3_5::StateImagePart::Kind::Rest}, restore_stream_);
    }
    const auto restore_window = [&](std::uint32_t layer) {
        copies += state_pool_->copy_from_host_segments(
            segments, host_layout_.slab_bytes, restore_.image_slot, frontier,
            qwen3_5::StateImagePart{.kind = qwen3_5::StateImagePart::Kind::KvWindow, .layer = layer},
            restore_stream_);
    };
    const std::uint32_t windows = restore_.image ? state_pool_->kv_window_layer_count() : 0U;
    const auto text_layers      = static_cast<std::uint32_t>(text_pages_->physical_pool().plane_count() /
                                                        planes_per_attention_layer_);
    for (std::uint32_t layer = text_layers; layer < windows; ++layer) { restore_window(layer); }
    restore_.prelude = record();
    // Then each layer's own state, in forward order, so a pass can start on the first layers
    // while later ones are still arriving.
    restore_.layers.reserve(layers_.size());
    for (const HybridRestoreLayer& layer : layers_) {
        if (layer.attention) {
            if (!restore_.copies.text_pages.empty()) {
                const std::size_t begin = layer.index * planes_per_attention_layer_;
                copies += text_pages_->physical_pool().copy_from_host_records(
                    const_records(restore_.copies.text_records), restore_.copies.text_groups,
                    restore_.copies.text_pages, host_layout_.text, begin,
                    begin + planes_per_attention_layer_, restore_stream_);
            }
            if (layer.index < windows) { restore_window(layer.index); }
        } else if (restore_.image) {
            copies += state_pool_->copy_from_host_segments(
                segments, host_layout_.slab_bytes, restore_.image_slot, frontier,
                qwen3_5::StateImagePart{.kind  = qwen3_5::StateImagePart::Kind::LinearLayer,
                                        .layer = layer.index},
                restore_stream_);
        }
        // Before the last layer's event, so the interval is complete whenever the batch has landed.
        if (timed && &layer == &layers_.back()) { CUDA_CHECK(cudaEventRecord(timed_end_, restore_stream_)); }
        restore_.layers.push_back(record());
    }
    restore_.submitted = true;
    restore_.ticket    = next_ticket_++;
    if (timed) {
        timed_ticket_ = restore_.ticket;
        timed_bytes_  = batch_bytes;
    }
    counters_.host_restore_copies += copies;
    counters_.host_block_restores += restore_.nodes.size();
    counters_.host_tail_restores += restore_.tail ? 1U : 0U;
    counters_.host_image_restores += restore_.image ? 1U : 0U;
    counters_.host_restore_bytes +=
        (restore_.nodes.size() + (restore_.tail ? 1U : 0U)) * host_layout_.block_payload_bytes +
        (restore_.image ? host_layout_.image_bytes : 0U);
}

std::uint64_t HybridPrefixCache::land_restore(cudaStream_t consumer) {
    if (!restore_.submitted) { throw std::logic_error("hybrid restore was not submitted"); }
    CUDA_CHECK(cudaStreamWaitEvent(consumer, restore_.prelude, 0));
    // The admission's own pins end at activation; the copies' sources and destinations stay
    // pinned by the batch until it lands. Held until the batch is listed: a batch that cannot be (its
    // deque block) stays the open restore, which abort_restore returns, and that knows no pins.
    std::vector<NodePin> pins;
    pins.reserve(restore_.nodes.size());
    for (const NodeRef node : restore_.nodes) { pins.emplace_back(*index_, node); }
    const std::optional<SnapshotRef> source = restore_.tail ? restore_.tail : restore_.image;
    SnapshotPin snapshot_pin;
    if (source) { snapshot_pin = SnapshotPin(*index_, *source); }
    const std::uint64_t ticket = restore_.ticket;
    landing_.push_back(std::move(restore_)); // a deque: unchanged when its new block cannot be allocated
    landing_.back().pinned_snapshot = source;
    for (NodePin& pin : pins) { (void)pin.release(); }
    (void)snapshot_pin.release();
    restore_ = RestoreBatch{};
    return ticket;
}

void HybridPrefixCache::detach_prefetch() {
    if (!restore_.submitted || restore_.image || restore_.tail) {
        throw std::logic_error("hybrid prefetch is not a submitted batch of blocks");
    }
    std::vector<NodePin> pins; // as land_restore's
    pins.reserve(restore_.nodes.size());
    for (const NodeRef node : restore_.nodes) { pins.emplace_back(*index_, node); }
    landing_.push_back(std::move(restore_));
    landing_.back().prefetch = true;
    for (NodePin& pin : pins) { (void)pin.release(); }
    counters_.prefetched_blocks += landing_.back().nodes.size();
    restore_ = RestoreBatch{};
}

bool HybridPrefixCache::prefetch_landing() const noexcept {
    return std::any_of(landing_.begin(), landing_.end(),
                       [](const RestoreBatch& batch) { return batch.prefetch; });
}

void HybridPrefixCache::settle_prefetch() {
    // One restore stream completes batches in submission order: the last prefetch batch's final
    // event covers every batch submitted before it.
    for (auto batch = landing_.rbegin(); batch != landing_.rend(); ++batch) {
        if (batch->prefetch) {
            CUDA_CHECK(cudaEventSynchronize(batch->layers.back()));
            break;
        }
    }
    poll();
}

std::span<const cudaEvent_t>
HybridPrefixCache::restore_layer_events(std::uint64_t ticket) const noexcept {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket == ticket) { return batch.layers; }
    }
    return {};
}

void HybridPrefixCache::order_after_restore(std::uint64_t ticket, cudaStream_t consumer) const {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket == ticket) {
            CUDA_CHECK(cudaStreamWaitEvent(consumer, batch.layers.back(), 0));
            return;
        }
    }
}

void HybridPrefixCache::finish_landing(RestoreBatch& batch) {
    for (const NodeRef node : batch.nodes) {
        index_->complete_device_fill(node);
        index_->unpin_node(node);
    }
    if (batch.tail) { index_->complete_tail_device_fill(*batch.tail); }
    if (batch.pinned_snapshot) { index_->unpin_snapshot(*batch.pinned_snapshot); }
    if (batch.ticket == timed_ticket_ && timed_ticket_ != 0) {
        timed_ticket_ = 0;
        float milliseconds = 0.0F;
        // An interval that cannot be read is no sample.
        if (cudaEventElapsedTime(&milliseconds, timed_begin_, timed_end_) == cudaSuccess) {
            observe_h2d_rate(runtime::blend_h2d_rate(h2d_measured_, timed_bytes_,
                                                     static_cast<double>(milliseconds) * 1.0e-3));
        }
    }
    recycle_events(batch);
}

void HybridPrefixCache::observe_h2d_rate(double bytes_per_second) {
    if (!(bytes_per_second > 0.0)) { return; }
    const double applied = config_.cost.h2d_bytes_per_second;
    h2d_measured_        = bytes_per_second;
    // The index revalues its snapshots with a new model, so it gets one only when the rate moved by 5 % or more.
    if (std::abs(bytes_per_second - applied) < 0.05 * applied) { return; }
    config_.cost.h2d_bytes_per_second = bytes_per_second;
    index_->set_cost(config_.cost);
}

void HybridPrefixCache::recycle_events(RestoreBatch& batch) noexcept {
    try {
        if (batch.prelude != nullptr) { spare_events_.push_back(batch.prelude); }
        spare_events_.insert(spare_events_.end(), batch.layers.begin(), batch.layers.end());
    } catch (...) {
        // Out of memory while recycling: release the events instead.
        if (batch.prelude != nullptr) { (void)cudaEventDestroy(batch.prelude); }
        for (cudaEvent_t event : batch.layers) { (void)cudaEventDestroy(event); }
    }
    batch.prelude = nullptr;
    batch.layers.clear();
}

void HybridPrefixCache::abort_restore() noexcept {
    if (!restore_.open) { return; }
    if (restore_stream_ != nullptr) { (void)cudaStreamSynchronize(restore_stream_); }
    if (restore_.submitted && restore_.ticket == timed_ticket_) { timed_ticket_ = 0; } // no link sample from it
    // The destinations go back through release_device_block, which counts evictions: these are none.
    const std::uint64_t evicted = counters_.evicted_blocks;
    try {
        for (const NodeRef node : restore_.nodes) {
            if (index_->valid(node) && index_->node(node).device == CopyState::Filling) {
                index_->abort_device_fill(node);
            }
        }
        if (restore_.tail && index_->valid(*restore_.tail) &&
            index_->snapshot(*restore_.tail).tail_device_copy == CopyState::Filling) {
            index_->abort_tail_device_fill(*restore_.tail);
        }
    } catch (...) { std::terminate(); }
    counters_.evicted_blocks = evicted;
    reset_restore();
}

void HybridPrefixCache::reset_restore() noexcept {
    recycle_events(restore_);
    restore_ = RestoreBatch{};
}

// ---- recovery ----------------------------------------------------------------------------------

void HybridPrefixCache::clear() noexcept {
    // Engine-wide recovery: wait for every copy touching cache memory, then release every
    // reference so the stores end empty of cache ownership.
    if (restore_stream_ != nullptr) { (void)cudaStreamSynchronize(restore_stream_); }
    for (PendingWrite& write : pending_) {
        if (write.done != nullptr) {
            (void)cudaEventSynchronize(write.done);
            spare_events_.push_back(write.done);
        }
    }
    pending_.clear();
    // The index is rebuilt below, so landing batches only return their events, and SSD transfers
    // are waited for and forgotten (the new index holds no SSD slab).
    for (RestoreBatch& batch : landing_) { recycle_events(batch); }
    landing_.clear();
    timed_ticket_ = 0;
    reset_restore();
    if (ssd_) { ssd_->abandon(); }
    // A resize's copies land first; the new index gets the slabs the Host tier holds now, not its startup size.
    store_.abandon();
    for (std::optional<HybridBlockPages>& pages : blocks_) {
        if (!pages) { continue; }
        (void)text_pages_->release_reference(pages->text, false);
        if (pages->backend && backend_pages_ != nullptr) {
            (void)backend_pages_->release_reference(*pages->backend, false);
        }
        pages.reset();
    }
    blocks_.clear();
    free_blocks_.clear();
    for (StateImageHandle& image : images_) {
        if (image.valid() && states_->valid(image)) { (void)states_->release(image); }
        image = {};
    }
    config_.first_generation = index_->next_generation();
    index_.reset();
    try {
        index_.emplace(config_, *this);
        store_.limit_index(*index_);
    } catch (...) { std::terminate(); }
}

// ---- Host tier resize ------------------------------------------------------------------------------

std::uint64_t HybridPrefixCache::begin_host_release(std::uint64_t bytes, HostMemoryWorker& worker) {
    if (!host_tier()) { return 0; }
    poll(); // landed writes publish first: their entries can move rather than hold the cut
    return store_.begin_release(*index_, bytes, worker);
}

runtime::prefix_cache::HostSlabStore::Progress HybridPrefixCache::step_host_resize(HostMemoryWorker& worker) {
    if (!store_.resizing()) { return {}; }
    poll();
    // A restore batch (an admission's, or a prefetch) reads Host slabs from the addresses it was staged with: a move
    // commits only once none is staged or landing. Writes target filling slabs, which never move.
    return store_.step(*index_, !restore_.open && !restore_.submitted && landing_.empty(), worker);
}

// ---- PrefixIndexBackend ------------------------------------------------------------------------

void HybridPrefixCache::release_device_block(std::uint32_t device_id) noexcept {
    if (device_id >= blocks_.size() || !blocks_[device_id]) { std::terminate(); }
    release(*blocks_[device_id]);
    free_block_id(device_id);
    ++counters_.evicted_blocks;
}

void HybridPrefixCache::release_snapshot(SnapshotRef snapshot) noexcept {
    if (snapshot.index >= images_.size()) { std::terminate(); }
    StateImageHandle& image = images_[snapshot.index];
    if (image.valid()) {
        if (!states_->release(image)) { std::terminate(); }
        image = {};
    }
}

void HybridPrefixCache::drop_snapshot_device_image(SnapshotRef snapshot) noexcept {
    // The snapshot survives on its Host slabs; its Device StateImage is released outright.
    release_snapshot(snapshot);
}

} // namespace infernix::models::qwen3_5::detail
