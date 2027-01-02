#include "runtime/prefix_cache/paged_cache.h"

#include "core/range_batch.h"

#include "core/device.h"
#include "runtime/prefix_cache/transfer_ticket.h"
#include "runtime/prefix_cache/prefix_holds.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::runtime::paged_prefix {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::size_t kHostChunkBytes = pc::HostSlabStore::kChunkBytes;
constexpr std::size_t kSlabAlignment  = 4096;

std::size_t align_slab(std::size_t bytes) { return (bytes + kSlabAlignment - 1U) / kSlabAlignment * kSlabAlignment; }

} // namespace

PrefixHostLayout plan_prefix_host_layout(const KVPageGeometry& pages, std::size_t image_bytes, std::uint64_t host_bytes) {
    PrefixHostLayout out;
    out.page        = plan_host_kv_page_layout(pages);
    out.slab_bytes  = align_slab(out.page.page_stride);
    out.image_bytes = image_bytes;
    out.image_slabs = static_cast<std::uint32_t>((image_bytes + out.slab_bytes - 1U) / out.slab_bytes);
    const std::uint64_t slabs = host_bytes / out.slab_bytes;
    if (slabs > pc::kNoId / 4U) { throw std::invalid_argument("paged prefix cache: the Host tier is too large"); }
    out.slabs           = static_cast<std::uint32_t>(slabs);
    out.slabs_per_chunk = static_cast<std::uint32_t>(std::max<std::size_t>(1U, kHostChunkBytes / out.slab_bytes));
    return out;
}

void validate_prefix_tiers(const PrefixHostLayout& layout, std::uint64_t host_bytes, std::uint64_t ssd_bytes,
                           std::string_view model_name) {
    // The slabs page-locked at the start; the rest of layout.slabs is growth room (--ram-resize auto).
    const auto locked = static_cast<std::uint32_t>(std::min<std::uint64_t>(host_bytes / std::max<std::size_t>(layout.slab_bytes, 1U),
                                                                           layout.slabs));
    const auto label = std::string(model_name) + " prefix cache";
    if (locked == 0) {
        // Host-born snapshots are the only snapshot source: without a Host tier there is no cache.
        throw std::invalid_argument("the " + label + " needs a Host tier (--host-context-mib)");
    }
    if (locked < layout.image_slabs + 2U) {
        const std::uint64_t mib =
            (static_cast<std::uint64_t>(layout.image_slabs + 2U) * layout.slab_bytes + (1U << 20U) - 1U) >> 20U;
        throw std::invalid_argument("--host-context-mib is too small for the " + label + ": one snapshot needs " +
                                    std::to_string(mib) + " MiB");
    }
    // The SSD tier holds whole Host slabs (hybrid-prefix-cache-spec §5.7).
    const std::uint64_t ssd_slabs = ssd_bytes / layout.slab_bytes;
    if (ssd_bytes != 0 && ssd_slabs < layout.image_slabs + 2U) {
        throw std::invalid_argument("--ssd-context-gib is too small for the " + label + ": one snapshot needs " +
                                    std::to_string(((layout.image_slabs + 2ULL) * layout.slab_bytes + (1ULL << 30U) - 1U) >> 30U) +
                                    " GiB");
    }
    if (ssd_slabs > pc::kNoId / 4U) { throw std::invalid_argument("paged prefix cache: the SSD tier is too large"); }
}

PrefixCache::PrefixCache(const PrefixCacheConfig& config, DeviceKVPagePool& pool, const LaneImages& lanes,
                         std::uint64_t host_bytes, cudaStream_t compute)
    : file_magic_(config.file_magic), taps_(config.taps), pool_(&pool), lanes_(lanes),
      host_(plan_prefix_host_layout(pool.geometry(), lanes.image_bytes(), std::max(host_bytes, config.host_ceiling_bytes))),
      compute_(compute) {
    validate_prefix_tiers(host_, host_bytes, config.ssd_bytes, config.model_name);
    const auto locked = static_cast<std::uint32_t>(host_bytes / host_.slab_bytes);
    const auto ssd_slabs = config.ssd_bytes / host_.slab_bytes;
    stage_                      = lanes_.windows.empty() ? config.capture_stage : nullptr;
    pc::PrefixIndexConfig index = config.index;
    index.max_nodes             = config.kv_pages + host_.slabs + static_cast<std::uint32_t>(ssd_slabs) + 1U;
    index.max_snapshots         = (host_.slabs + static_cast<std::uint32_t>(ssd_slabs)) / host_.image_slabs + 1U;
    index.host_slabs            = host_.slabs;
    index.ssd_slabs             = static_cast<std::uint32_t>(ssd_slabs);
    index.image_slabs           = host_.image_slabs;
    index.device_snapshot_slots = 0;
    index.block_bytes           = host_.page.page_stride;
    index.image_bytes           = host_.image_bytes;
    index.host_blocks           = true;
    store_ = pc::HostSlabStore(host_.slab_bytes, host_.slabs, locked, kHostChunkBytes, "paged prefix cache Host tier");
    store_.set_floor_chunks((host_.image_slabs + 2U + host_.slabs_per_chunk - 1U) / host_.slabs_per_chunk);
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&restore_stream_, cudaStreamNonBlocking));
        if (index.ssd_slabs != 0) {
            // Its slabs are Host slabs byte for byte (page records and image segments), images packed where that saves
            // slabs.
            ssd_ = std::make_unique<pc::SsdTier>(config.ssd_directory, index.ssd_slabs, host_.slab_bytes,
                                                 [this](std::uint32_t id) { return slab(id); },
                                                 config.ssd_write_bytes_per_hour, /*codec=*/true, config.ssd_kept_file);
        }
        blocks_.reserve(index.max_nodes);
        index_.emplace(index, *this);
        store_.limit_index(*index_); // only the locked slabs serve until a growth links more
    } catch (...) {
        ssd_.reset(); // its threads end before the slabs they would read
        index_.reset();
        for (cudaStream_t stream : {transfer_, restore_stream_}) {
            if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
        }
        throw;
    }
}

PrefixCache::~PrefixCache() {
    for (cudaStream_t stream : {transfer_, restore_stream_}) {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
    }
    for (PendingCapture& c : captures_) {
        for (const cudaEvent_t event : {c.read, c.tail, c.done}) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
    }
    for (PendingWrite& w : writes_) {
        if (w.done != nullptr) { (void)cudaEventDestroy(w.done); }
    }
    if (restore_.done != nullptr) { (void)cudaEventDestroy(restore_.done); }
    for (RestoreBatch& batch : landing_) {
        if (batch.done != nullptr) { (void)cudaEventDestroy(batch.done); }
    }
    for (cudaEvent_t e : spare_events_) { (void)cudaEventDestroy(e); }
    index_.reset();
}

// ---- ids, events, slabs ----------------------------------------------------------------------------

std::uint32_t PrefixCache::allocate_block_id(DeviceKVPageLease&& lease) {
    if (!free_blocks_.empty()) {
        const std::uint32_t id = free_blocks_.back();
        free_blocks_.pop_back();
        blocks_[id].emplace(std::move(lease));
        return id;
    }
    if (blocks_.size() >= pc::kNoId - 1U) { throw std::overflow_error("paged prefix cache block ids exhausted"); }
    // Every id can go back to free_blocks_ without allocating: release_device_block is noexcept, and runs where host
    // memory may be short (a withdrawal or eviction, RX-1062).
    if (free_blocks_.capacity() < blocks_.size() + 1U) {
        free_blocks_.reserve(std::max<std::size_t>(2 * free_blocks_.capacity(), blocks_.size() + 1U));
    }
    blocks_.emplace_back(std::move(lease));
    return static_cast<std::uint32_t>(blocks_.size() - 1U);
}

DeviceKVPageHandle PrefixCache::page(std::uint32_t device_id) const {
    if (device_id >= blocks_.size() || !blocks_[device_id]) {
        throw std::logic_error("paged prefix cache block id is not registered");
    }
    return blocks_[device_id]->handle();
}

cudaEvent_t PrefixCache::take_event() {
    if (!spare_events_.empty()) {
        cudaEvent_t event = spare_events_.back();
        spare_events_.pop_back();
        return event;
    }
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

void PrefixCache::recycle(cudaEvent_t event) noexcept {
    if (!event) { return; }
    try {
        spare_events_.push_back(event);
    } catch (...) {
        // Reuse is optional, including while unwinding a failed capture.
        (void)cudaEventDestroy(event);
    }
}

std::size_t PrefixCache::copy_image(std::uint32_t lane, std::span<const std::uint32_t> slabs, std::uint32_t frontier, bool to_host,
                                    cudaStream_t stream, ImagePath path) const {
    // The image is its parts back to back over the slabs: a range's bytes go to (or come from) the slabs that hold
    // it, a run of consecutive slabs at consecutive addresses (one chunk) in one copy.
    std::vector<DeviceRangeCopy> staged; // LaneToStage: one launch for all of them
    // Where the image's byte `at` lies on the Host, and how many follow it at consecutive addresses, `wanted` at most.
    const auto host_run = [&](std::size_t at, std::size_t wanted) {
        const std::size_t first  = at / host_.slab_bytes;
        const std::size_t within = at % host_.slab_bytes;
        std::size_t run          = 1;
        // Slabs of one chunk only: each chunk is its own page-locked registration, and a copy across two aborts.
        while (run * host_.slab_bytes - within < wanted && first + run < slabs.size() &&
               slab_group(slabs[first + run]) == slab_group(slabs[first]) &&
               slab(slabs[first + run]) == slab(slabs[first]) + run * host_.slab_bytes) {
            ++run;
        }
        return std::pair{slab(slabs[first]) + within, std::min(run * host_.slab_bytes - within, wanted)};
    };
    const auto copy = [&](std::byte* device, std::size_t image_at, std::size_t bytes_of) {
        if (path == ImagePath::LaneToStage) {
            staged.push_back({stage_ + image_at, device, bytes_of});
            return;
        }
        if (path == ImagePath::StageToHost) { device = stage_ + image_at; }
        for (std::size_t done = 0; done < bytes_of;) {
            const auto [host, bytes] = host_run(image_at + done, bytes_of - done);
            if (to_host) {
                CUDA_CHECK(cudaMemcpyAsync(host, device + done, bytes, cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(device + done, host, bytes, cudaMemcpyHostToDevice, stream));
            }
            done += bytes;
        }
    };
    // The first `take` bytes of `rows` parts alike, `pitch` apart on the device as in the image. A copy call holds the host
    // about 7.5 us, and the parts of an image may be over a hundred (Muse Glimmer's rings, one a layer and plane).
    const auto copy_rows = [&](std::byte* device, std::size_t image_at, std::size_t take, std::size_t pitch, std::size_t rows) {
        if (path == ImagePath::StageToHost) { device = stage_ + image_at; }
        for (std::size_t row = 0; row < rows;) {
            const std::size_t at     = image_at + row * pitch;
            const auto [host, bytes] = host_run(at, (rows - row - 1) * pitch + take);
            if (path == ImagePath::LaneToStage || bytes < pitch + take) { // one row, which may lie across two runs of slabs
                copy(device + row * pitch, at, take);
                ++row;
                continue;
            }
            const std::size_t count = (bytes - take) / pitch + 1;
            if (to_host) {
                CUDA_CHECK(cudaMemcpy2DAsync(host, pitch, device + row * pitch, pitch, take, count, cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(device + row * pitch, pitch, host, pitch, take, count, cudaMemcpyHostToDevice, stream));
            }
            row += count;
        }
    };
    const auto live = [&](const LaneImagePart& part) {
        if (part.position_bytes == 0) { return part.bytes; }
        // In whole vectors, which one launch copies (copy_device_ranges).
        return std::min(part.bytes, (std::size_t{frontier} * part.position_bytes + 15U) / 16U * 16U);
    };
    std::size_t needed = 0;
    for (const LaneImagePart& part : lanes_.parts) { needed += live(part); }
    for (const PagedKVWindowView& window : lanes_.windows) { needed += kv_window_image_bytes(window.tags.ne[2]); }
    // Each part alone is a copy of its own: whole images go where little would be left out.
    constexpr std::size_t kWorthParting = 16ULL << 20U;
    const bool whole                    = host_.image_bytes - std::min<std::size_t>(needed, host_.image_bytes) < kWorthParting;
    const auto on_device = [&](const LaneImagePart& part) { return part.device + static_cast<std::size_t>(lane) * part.lane_stride; };
    const auto taken     = [&](const LaneImagePart& part) { return whole ? part.bytes : live(part); };
    std::size_t image_at = 0, copied = 0;
    for (std::size_t p = 0; p < lanes_.parts.size();) {
        const LaneImagePart& part = lanes_.parts[p];
        std::byte* const at       = on_device(part);
        const std::size_t take    = taken(part);
        // The parts from here on that lie side by side, as all do in the staging area: whole ones of any size, or cut ones of the same.
        std::size_t bytes = part.bytes, rows = 1;
        for (; p + rows < lanes_.parts.size(); ++rows) {
            const LaneImagePart& next = lanes_.parts[p + rows];
            const bool alike          = take == part.bytes ? taken(next) == next.bytes : next.bytes == part.bytes && taken(next) == take;
            if (!alike || (path != ImagePath::StageToHost && on_device(next) != at + bytes)) { break; }
            bytes += next.bytes;
        }
        if (take == part.bytes) {
            copy(at, image_at, bytes);
            copied += bytes;
        } else {
            copy_rows(at, image_at, take, part.bytes, rows);
            copied += rows * take;
        }
        image_at += bytes;
        p += rows;
    }
    if (!staged.empty()) { copy_device_ranges(staged, stream); }
    if (!lanes_.windows.empty()) {
        std::vector<KVWindowHostImage> windows;
        windows.reserve(lanes_.windows.size());
        for (const PagedKVWindowView& window : lanes_.windows) {
            windows.push_back({.row = kv_window_row(window, static_cast<std::int32_t>(lane)), .offset = image_at});
            const std::size_t window_bytes = kv_window_image_bytes(window.tags.ne[2]);
            image_at += window_bytes;
            copied += window_bytes;
        }
        std::vector<std::byte*> segments;
        segments.reserve(slabs.size());
        for (const std::uint32_t id : slabs) { segments.push_back(slab(id)); }
        if (to_host) {
            copy_kv_windows_to_host(windows, frontier, segments, host_.slab_bytes, stream);
        } else {
            copy_kv_windows_from_host(windows, frontier, segments, host_.slab_bytes, stream);
        }
    }
    return copied;
}

// ---- blocks --------------------------------------------------------------------------------------

pc::InsertResult PrefixCache::insert_block(pc::NodeRef parent, std::uint64_t lookup_hash, std::span<const TokenId> tokens,
                                           std::uint64_t extra, DeviceKVPageLease& lease) {
    if (!lease.valid()) { throw std::invalid_argument("paged prefix cache: a block needs its page"); }
    const std::uint32_t id = allocate_block_id(std::move(lease));
    pc::InsertResult result;
    try {
        result = index_->insert_block(parent, lookup_hash, tokens, extra, id, /*attach=*/true);
    } catch (...) {
        lease = std::move(*blocks_[id]);
        blocks_[id].reset();
        free_blocks_.push_back(id);
        throw;
    }
    if (!result.device_attached) {
        // The index kept an existing copy: the page stays the caller's private page.
        lease = std::move(*blocks_[id]);
        blocks_[id].reset();
        free_blocks_.push_back(id);
        ++counters_.blocks_duplicate;
    } else {
        // The replaced Device copy is unmapped and unread (the index replaces only unpinned ones).
        if (result.replaced_device_id != pc::kNoId) { release_device_block(result.replaced_device_id); }
        ++(result.inserted ? counters_.blocks_inserted : counters_.blocks_reattached);
    }
    return result;
}

// ---- captures and write-through ------------------------------------------------------------------

bool PrefixCache::capture(std::uint32_t lane, Capture&& capture, std::span<const pc::NodeRef> path, cudaStream_t producer) {
    if (quarantined_) { throw std::runtime_error("prefix cache: unsettled transfer"); }
    const bool tail = !capture.tail.empty();
    if (tail != capture.tail_page.has_value() || capture.tail.size() >= pc::kBlockTokens) {
        throw std::invalid_argument("paged prefix cache: a capture's tail does not match its page");
    }
    if (ssd_) {
        // The image, its tail and the path's blocks with no Host copy yet (write_blocks below): an image several times
        // a prompt's blocks leaves the Host tier room for few snapshots, and the blocks would displace the last one.
        std::uint64_t blocks = 0;
        for (const pc::NodeRef node : path) {
            blocks += index_->valid(node) && index_->node(node).host == pc::CopyState::Absent ? 1U : 0U;
        }
        make_lossless_room(host_.image_slabs + (tail ? 1U : 0U) + blocks);
    }
    auto reserved = index_->reserve_host_image(tail, capture.claim);
    if (!reserved && capture.keeps_source && index_->valid(*capture.supersedes)) {
        // The next turn needs this snapshot, a repeated one the source: the source's room before none at all.
        const pc::SnapshotRef source = *capture.supersedes;
        capture.source_superseded    = index_->supersede(source);
        reserved                     = index_->reserve_host_image(tail, capture.claim);
        if (!reserved && std::exchange(capture.source_superseded, false) && index_->valid(source)) { index_->unsupersede(source); }
    }
    if (!reserved) {
        ++counters_.taps_skipped;
        return false;
    }
    const std::optional<pc::SnapshotRef> gave_way = capture.source_superseded ? capture.supersedes : std::nullopt;
    pc::HostImageHold image(*index_, std::move(*reserved));
    // The anchor must outlive the copy: the capturing lane may release its path before it lands.
    pc::NodeRetention anchor;
    if (capture.anchor.valid()) { anchor = pc::NodeRetention(*index_, capture.anchor); }
    PendingCapture pending{.capture = std::move(capture), .image = {}, .lane = lane, .page = {}};
    cudaEvent_t start   = nullptr;
    std::size_t written = 0;
    // The staging area serves one capture at a time. A landed one no longer holds it, though it stays in captures_ until the next
    // poll, which comes with the next request: a prompt's would otherwise keep its reply's out.
    const bool staged = stage_ != nullptr && std::none_of(captures_.begin(), captures_.end(), [](const PendingCapture& c) {
        return c.read != nullptr && cudaEventQuery(c.done) != cudaSuccess;
    });
    try {
        const std::span<const std::uint32_t> slabs(image.get().slabs);
        if (staged) {
            (void)copy_image(lane, slabs.first(host_.image_slabs), pending.capture.frontier, /*to_host=*/true, producer,
                             ImagePath::LaneToStage);
        }
        start = take_event();
        CUDA_CHECK(cudaEventRecord(start, producer));
        CUDA_CHECK(cudaStreamWaitEvent(transfer_, start, 0));
        recycle(std::exchange(start, nullptr));
        if (tail) {
            const std::uint32_t t                = slabs.back();
            std::byte* const records[1]          = {slab(t)};
            const std::uint32_t groups[1]        = {slab_group(t)};
            const DeviceKVPageHandle pages[1]    = {*pending.capture.tail_page};
            (void)pool_->copy_to_host_records(pages, records, groups, host_.page, transfer_);
            if (!staged) {
                pending.tail = take_event();
                CUDA_CHECK(cudaEventRecord(pending.tail, transfer_));
            }
        }
        if (staged) {
            pending.read = take_event();
            CUDA_CHECK(cudaEventRecord(pending.read, tail ? transfer_ : producer)); // without a tail the lane has been read here
        }
        written = copy_image(lane, slabs.first(host_.image_slabs), pending.capture.frontier, /*to_host=*/true, transfer_,
                             staged ? ImagePath::StageToHost : ImagePath::Direct);
        pending.done = take_event();
        CUDA_CHECK(cudaEventRecord(pending.done, transfer_));
        captures_.push_back(std::move(pending));
    } catch (...) {
        (void)cudaStreamSynchronize(producer);
        (void)cudaStreamSynchronize(transfer_);
        if (start != nullptr) { recycle(start); }
        for (const cudaEvent_t event : {pending.read, pending.tail, pending.done}) { recycle(event); }
        if (gave_way && index_->valid(*gave_way)) { index_->unsupersede(*gave_way); }
        throw;
    }
    captures_.back().image = image.release(); // poll publishes it
    (void)anchor.release();                   // poll unretains it
    counters_.host_write_bytes += written + (tail ? host_.page.page_stride : 0U);
    ++counters_.host_image_writes;
    write_blocks(path, producer);
    return true;
}

std::span<const cudaEvent_t> PrefixCache::capture_events(std::uint64_t id) const noexcept {
    for (const PendingCapture& c : captures_) {
        if (c.capture.id == id) { return {&c.reusable(), 1}; }
    }
    return {};
}

void PrefixCache::order_page_reuse(std::span<const DeviceKVPageLease> pages) const {
    for (const PendingCapture& c : captures_) {
        if (!c.capture.tail_page) { continue; }
        const bool reads = std::any_of(pages.begin(), pages.end(), [&](const DeviceKVPageLease& page) {
            return page.valid() && page.handle() == *c.capture.tail_page;
        });
        if (reads) { CUDA_CHECK(cudaStreamWaitEvent(compute_, c.tail != nullptr ? c.tail : c.reusable(), 0)); }
    }
}

void PrefixCache::order_lane_reuse(std::uint32_t lane) const {
    for (const PendingCapture& c : captures_) {
        // A staged image was copied on the compute stream itself.
        if (c.lane == lane && c.read == nullptr) { CUDA_CHECK(cudaStreamWaitEvent(compute_, c.done, 0)); }
    }
}

void PrefixCache::hold_tail(std::uint64_t id, DeviceKVPageLease&& page) noexcept {
    for (PendingCapture& c : captures_) {
        if (c.capture.id == id) { c.page = std::move(page); }
    }
    // One nothing holds goes back to the pool here: its copy has landed.
    const DeviceKVPageLease landed = std::move(page);
}

void PrefixCache::write_blocks(std::span<const pc::NodeRef> nodes, cudaStream_t producer) {
    if (quarantined_) { throw std::runtime_error("prefix cache: unsettled transfer"); }
    std::vector<pc::NodeRef> written;
    std::vector<DeviceKVPageHandle> pages;
    std::vector<std::byte*> records;
    std::vector<std::uint32_t> groups;
    const auto abort_batch = [&]() noexcept {
        for (const pc::NodeRef node : written) {
            index_->abort_host_fill(node);
            index_->unpin_node(node);
        }
        written.clear();
    };
    try {
        written.reserve(nodes.size());
        pages.reserve(nodes.size());
        records.reserve(nodes.size());
        groups.reserve(nodes.size());
        for (const pc::NodeRef node : nodes) {
            if (!index_->valid(node)) { continue; }
            const pc::NodeView view = index_->node(node);
            if (view.device != pc::CopyState::Resident || view.host != pc::CopyState::Absent) { continue; }
            pc::NodePin pin(*index_, node);
            const auto slab_id = index_->begin_host_fill(node);
            if (!slab_id) { break; } // the Host tier cannot free a slab for anything worth less
            written.push_back(pin.release());
            pages.push_back(page(view.device_id));
            records.push_back(slab(*slab_id));
            groups.push_back(slab_group(*slab_id));
        }
        if (!written.empty()) { pc::reserve_transfer(writes_, pc::TransferKind::Write); }
    } catch (...) {
        abort_batch();
        throw;
    }
    if (written.empty()) { return; }
    cudaEvent_t start = nullptr, done = nullptr;
    try {
        done = take_event();
        start = take_event();
        CUDA_CHECK(cudaEventRecord(start, producer));
        CUDA_CHECK(cudaStreamWaitEvent(transfer_, start, 0));
        recycle(std::exchange(start, nullptr));
        (void)pool_->copy_to_host_records(pages, records, groups, host_.page, transfer_);
        CUDA_CHECK(cudaEventRecord(done, transfer_));
    } catch (...) {
        const bool settled = pc::settle_failed_transfer(transfer_);
        if (start != nullptr) { recycle(start); }
        if (!settled) {
            quarantined_ = true;
            writes_.back().nodes.swap(written);
            writes_.back().done = done;
            throw;
        }
        writes_.pop_back();
        if (done != nullptr) { recycle(done); }
        abort_batch();
        throw;
    }
    counters_.host_block_writes += written.size();
    counters_.host_write_bytes += written.size() * host_.page.page_stride;
    writes_.back().nodes.swap(written);
    writes_.back().done = done;
}

void PrefixCache::poll() {
    if (quarantined_) { throw std::runtime_error("prefix cache: unsettled transfer"); }
    while (!captures_.empty()) {
        PendingCapture& c        = captures_.front();
        const cudaError_t status = event_state(c.done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        CaptureResult result{index_->publish_host_snapshot(c.capture.anchor, c.capture.frontier, c.capture.tail,
                                                           std::nullopt, std::move(c.image), c.capture.kind)};
        if (result.created) { ++counters_.taps_created; }
        // Only a published snapshot replaces the source: a publication that made none leaves the source its lineage's
        // resume point.
        if (c.capture.source_superseded) {
            if (result.snapshot.valid()) {
                result.superseded = c.capture.supersedes;
            } else if (index_->valid(*c.capture.supersedes)) {
                index_->unsupersede(*c.capture.supersedes);
            }
        } else if (c.capture.supersedes && result.snapshot.valid() && index_->valid(*c.capture.supersedes) &&
                   *c.capture.supersedes != result.snapshot) {
            if (c.capture.keeps_source) {
                index_->keep_behind(result.snapshot, *c.capture.supersedes, c.capture.kind != pc::SnapshotKind::Endpoint);
            } else {
                // The endpoint of a turn that paused while it wrote: the turn's start passes from the pause's snapshot to it.
                const pc::SnapshotRef start = c.capture.kind == pc::SnapshotKind::Endpoint
                                                  ? index_->kept_source(*c.capture.supersedes)
                                                  : pc::SnapshotRef{};
                if (index_->supersede(*c.capture.supersedes, c.capture.continuation)) { result.superseded = c.capture.supersedes; }
                if (start.valid()) { index_->keep_behind(result.snapshot, start); }
            }
        }
        if (result.created && c.capture.turn_start && index_->valid(*c.capture.turn_start)) {
            index_->keep_behind(result.snapshot, *c.capture.turn_start);
        }
        if (c.capture.anchor.valid()) { index_->unretain_node(c.capture.anchor); }
        if (!c.forgotten) { published_[c.capture.id] = result; }
        for (const cudaEvent_t event : {c.read, c.tail, c.done}) { recycle(event); }
        captures_.pop_front(); // a held tail page goes back to the pool
    }
    while (!writes_.empty()) {
        PendingWrite& w          = writes_.front();
        const cudaError_t status = event_state(w.done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        // Deepest first: each joins the Device LRU as its pin drops, so deeper blocks are evicted first.
        for (auto node = w.nodes.rbegin(); node != w.nodes.rend(); ++node) {
            index_->complete_host_fill(*node);
            index_->unpin_node(*node);
        }
        recycle(w.done);
        writes_.pop_front();
    }
    while (!landing_.empty()) {
        RestoreBatch& batch      = landing_.front();
        const cudaError_t status = event_state(batch.done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        finish_restore(batch);
        landing_.pop_front();
    }
    // SSD transfers land on their own threads; the index learns of them here (write-backs start from poll_ssd).
    if (ssd_) { ssd_->settle(*index_); }
}

bool PrefixCache::poll_ssd() {
    service_ssd();
    return std::exchange(ssd_landed_, false);
}

void PrefixCache::service_ssd() {
    if (!ssd_) { return; }
    // Landed captures and writes first: a just-finished request's snapshots are written back before the next request's
    // prefill can displace them.
    poll();
    ssd_landed_ |= ssd_->poll(*index_);
}

void PrefixCache::make_lossless_room(std::uint64_t slabs) {
    if (index_->host_lossless_slabs() >= slabs) { return; }
    // The captures and block writes in flight first: the last request's snapshot is published, and its path on the
    // Host, only once they land, and write-back takes nothing before (requests back to back gave it no poll between).
    CUDA_CHECK(cudaStreamSynchronize(transfer_));
    // Each pass returns or lands a transfer, and a snapshot is written once, so the loop ends.
    while (index_->host_lossless_slabs() < slabs) {
        service_ssd();
        if (index_->host_lossless_slabs() >= slabs || !ssd_->busy()) { return; }
        ssd_->drain(*index_);
    }
}

pc::SsdTier::Promotion PrefixCache::promote(pc::SnapshotRef snapshot) {
    if (!ssd_) { return pc::SsdTier::Promotion::Ready; }
    // The captures and block writes in flight land first and write-back starts for what they publish: a promotion that
    // finds no Host room waits for a write in flight (Pending), and with none would start at the root (Unavailable)
    // although the last request's snapshot, published moments ago, could be written back to make the room.
    CUDA_CHECK(cudaStreamSynchronize(transfer_));
    service_ssd();
    return ssd_->promote(*index_, snapshot);
}

void PrefixCache::drain() {
    CUDA_CHECK(cudaStreamSynchronize(transfer_));
    CUDA_CHECK(cudaStreamSynchronize(restore_stream_));
    poll();
}

bool PrefixCache::settle_oldest_transfer() {
    if (!writes_.empty()) {
        CUDA_CHECK(cudaEventSynchronize(writes_.front().done));
    } else if (!captures_.empty()) {
        CUDA_CHECK(cudaEventSynchronize(captures_.front().done));
    } else if (!landing_.empty() && index_->device_transfer_held_blocks() != 0) {
        CUDA_CHECK(cudaEventSynchronize(landing_.front().done));
    } else {
        return false;
    }
    poll();
    return true;
}

bool PrefixCache::await_extended_capture(std::span<const pc::NodeRef> path, std::span<const TokenId> tokens) {
    const PendingCapture* last = nullptr;
    for (const PendingCapture& c : captures_) {
        if (tokens.size() <= c.capture.frontier) { continue; }
        const std::uint32_t k = c.capture.frontier / pc::kBlockTokens;
        if (k > 0 && (path.size() < k || path[k - 1] != c.capture.anchor)) { continue; }
        if (!std::equal(c.capture.tail.begin(), c.capture.tail.end(),
                        tokens.begin() + static_cast<std::ptrdiff_t>(k) * pc::kBlockTokens)) {
            continue;
        }
        last = &c;
    }
    if (last == nullptr) { return false; }
    CUDA_CHECK(cudaEventSynchronize(last->done));
    poll();
    return true;
}

std::optional<PrefixCache::CaptureResult> PrefixCache::capture_result(std::uint64_t id) const {
    const auto found = published_.find(id);
    if (found == published_.end()) { return std::nullopt; }
    return found->second;
}

std::optional<pc::SnapshotRef> PrefixCache::turn_start(std::uint64_t id, std::uint32_t prompt) const {
    const auto found = published_.find(id);
    if (found == published_.end() || !index_->valid(found->second.snapshot)) { return std::nullopt; }
    if (index_->config().host_slabs < kImagesForOneATurn * (host_.image_slabs + 1U)) { return std::nullopt; }
    // A boundary serves other conversations, and a snapshot of the history serves edits of it.
    const pc::SnapshotView view = index_->snapshot(found->second.snapshot);
    if (view.kind != pc::SnapshotKind::Tap || view.frontier + pc::kMinimumTapSeparation < prompt) { return std::nullopt; }
    return found->second.snapshot;
}

void PrefixCache::forget_capture(std::uint64_t id) noexcept {
    published_.erase(id);
    for (PendingCapture& c : captures_) {
        if (c.capture.id == id) { c.forgotten = true; }
    }
}

// ---- restores --------------------------------------------------------------------------------------

void PrefixCache::open_restore(cudaStream_t producer) {
    if (quarantined_) { throw std::runtime_error("prefix cache: unsettled transfer"); }
    if (restore_.open) { throw std::logic_error("paged prefix cache: a restore is already open"); }
    cudaEvent_t start = take_event();
    try {
        CUDA_CHECK(cudaEventRecord(start, producer));
        CUDA_CHECK(cudaStreamWaitEvent(restore_stream_, start, 0));
    } catch (...) {
        recycle(start);
        throw;
    }
    recycle(start);
    // Open only now: a caller ends the restore it opened, and none was when a call above failed (IC-D274).
    restore_        = RestoreBatch{};
    restore_.open   = true;
    restore_.ticket = RestoreTicket{next_ticket_++};
}

void PrefixCache::restore_block(pc::NodeRef node, DeviceKVPageLease&& destination) {
    if (!restore_.open) { throw std::logic_error("paged prefix cache: no restore is open"); }
    const pc::NodeView view = index_->node(node);
    if (view.host != pc::CopyState::Resident || view.device != pc::CopyState::Absent) {
        throw std::logic_error("paged prefix cache: a restored block is not Host-only");
    }
    pc::reserve_for_push(restore_.pins);
    pc::reserve_for_push(restore_.nodes);
    pc::reserve_for_push(restore_.pages);
    const DeviceKVPageHandle handle = destination.handle();
    const std::uint32_t id          = allocate_block_id(std::move(destination));
    index_->begin_device_fill(node, id);
    restore_.nodes.push_back(node);
    index_->pin_node(node); // until the batch lands
    restore_.pins.push_back(node);
    restore_.pages.push_back(PageCopy{handle, slab(view.host_slab), slab_group(view.host_slab)});
    ++counters_.host_block_restores;
}

void PrefixCache::restore_tail_page(pc::SnapshotRef snapshot, DeviceKVPageHandle destination) {
    if (!restore_.open) { throw std::logic_error("paged prefix cache: no restore is open"); }
    const pc::SnapshotView view = index_->snapshot(snapshot);
    if (view.host != pc::CopyState::Resident || view.tail_len == 0) {
        throw std::logic_error("paged prefix cache: a restored tail has no Host copy");
    }
    pc::reserve_for_push(restore_.snapshot_pins);
    pc::reserve_for_push(restore_.pages);
    index_->pin_snapshot(snapshot);
    restore_.snapshot_pins.push_back(snapshot);
    const std::uint32_t tail_slab = view.host_slabs.back();
    restore_.pages.push_back(PageCopy{destination, slab(tail_slab), slab_group(tail_slab)});
    ++counters_.host_tail_restores;
}

void PrefixCache::restore_image(pc::SnapshotRef snapshot, std::uint32_t lane) {
    if (!restore_.open || restore_.image) { throw std::logic_error("paged prefix cache: an image restore is not open"); }
    const pc::SnapshotView view = index_->snapshot(snapshot);
    if (view.host != pc::CopyState::Resident) { throw std::logic_error("paged prefix cache: a restored image is not on the Host"); }
    pc::reserve_for_push(restore_.snapshot_pins);
    index_->pin_snapshot(snapshot);
    restore_.snapshot_pins.push_back(snapshot);
    restore_.image      = snapshot;
    restore_.image_lane = lane;
    ++counters_.host_image_restores;
}

RestoreTicket PrefixCache::submit_restore() {
    if (!restore_.open) { throw std::logic_error("paged prefix cache: no restore is open"); }
    pc::LandingSlot slot(landing_);
    restore_.done = take_event();
    if (!restore_.pages.empty()) {
        std::vector<const std::byte*> records;
        std::vector<std::uint32_t> groups;
        std::vector<DeviceKVPageHandle> pages;
        records.reserve(restore_.pages.size());
        groups.reserve(restore_.pages.size());
        pages.reserve(restore_.pages.size());
        for (const PageCopy& c : restore_.pages) {
            records.push_back(c.record);
            groups.push_back(c.group);
            pages.push_back(c.page);
        }
        (void)pool_->copy_from_host_records(records, groups, pages, host_.page, restore_stream_);
    }
    std::size_t image_bytes = 0;
    if (restore_.image) {
        const pc::SnapshotView view = index_->snapshot(*restore_.image);
        image_bytes = copy_image(restore_.image_lane, view.host_slabs.first(host_.image_slabs), view.frontier, /*to_host=*/false, restore_stream_);
    }
    CUDA_CHECK(cudaEventRecord(restore_.done, restore_stream_));
    counters_.host_restore_bytes +=
        restore_.pages.size() * host_.page.page_stride + image_bytes;
    const RestoreTicket ticket = restore_.ticket;
    slot.publish(restore_);
    return ticket;
}

void PrefixCache::order_after_restore(RestoreTicket ticket, cudaStream_t consumer) const {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket.id == ticket.id) { CUDA_CHECK(cudaStreamWaitEvent(consumer, batch.done, 0)); }
    }
}

void PrefixCache::finish_restore(RestoreBatch& batch) noexcept {
    for (const pc::NodeRef node : batch.nodes) { index_->complete_device_fill(node); }
    for (const pc::NodeRef node : batch.pins) { index_->unpin_node(node); }
    for (const pc::SnapshotRef snapshot : batch.snapshot_pins) { index_->unpin_snapshot(snapshot); }
    recycle(std::exchange(batch.done, nullptr));
}

void PrefixCache::abort_restore() noexcept {
    if (!restore_.open || quarantined_) { return; }
    for (const pc::NodeRef node : restore_.nodes) { index_->abort_device_fill(node); }
    for (const pc::NodeRef node : restore_.pins) { index_->unpin_node(node); }
    for (const pc::SnapshotRef snapshot : restore_.snapshot_pins) { index_->unpin_snapshot(snapshot); }
    recycle(std::exchange(restore_.done, nullptr));
    restore_ = RestoreBatch{};
}

void PrefixCache::fail_restore() noexcept {
    if (!restore_.open || quarantined_) { return; }
    if (!pc::settle_failed_transfer(restore_stream_)) {
        // Tail destinations are borrowed from a lane. Its teardown must not
        // make them available while this queue can still write them.
        quarantined_ = true;
        for (const auto& copy : restore_.pages) { pool_->quarantine(copy.page); }
        return;
    }
    abort_restore();
}

std::uint32_t PrefixCache::prefetch(std::span<const pc::NodeRef> path, std::uint32_t limit, bool unheld_only) {
    if (restore_.open || prefetch_landing()) { throw std::logic_error("paged prefix cache: a restore is in progress"); }
    const auto host_only = [&](pc::NodeRef node) {
        const pc::NodeView view = index_->node(node);
        return view.device == pc::CopyState::Absent && view.host == pc::CopyState::Resident;
    };
    std::vector<pc::NodeRef> nodes;
    for (const pc::NodeRef node : path) {
        if (nodes.size() == limit) { break; }
        if (host_only(node)) { nodes.push_back(node); }
    }
    if (nodes.empty()) { return 0; }
    const pc::PathPin pinned(*index_, path); // making room must not take the path's own copies
    const auto wanted = static_cast<std::uint32_t>(nodes.size());
    while (pool_->available_pages() < wanted &&
           (unheld_only ? index_->evict_unheld_backed_device_blocks(1) : index_->evict_backed_device_blocks(1)) != 0) {}
    nodes.resize(std::min(wanted, pool_->available_pages()));
    if (nodes.empty()) { return 0; }
    const auto count = static_cast<std::uint32_t>(nodes.size());
    auto reservation = pool_->reserve(count);
    if (!reservation) { return 0; }
    std::vector<DeviceKVPageLease> pages;
    pages.reserve(count);
    pool_->materialize(*reservation, count, pages);
    open_restore(compute_);
    try {
        for (std::uint32_t i = 0; i < count; ++i) { restore_block(nodes[i], std::move(pages[i])); }
        prefetch_ticket_ = submit_restore().id;
    } catch (...) {
        fail_restore();
        throw;
    }
    counters_.prefetched_blocks += count;
    return count;
}

bool PrefixCache::prefetch_landing() const noexcept {
    return prefetch_ticket_ != 0 && std::any_of(landing_.begin(), landing_.end(), [&](const RestoreBatch& batch) {
               return batch.ticket.id == prefetch_ticket_;
           });
}

void PrefixCache::await_prefetch() {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket.id == prefetch_ticket_) {
            CUDA_CHECK(cudaEventSynchronize(batch.done));
            break;
        }
    }
    poll();
}

std::uint32_t PrefixCache::prefetch_room() const noexcept {
    return pool_->available_pages() + index_->device_backed_evictable_blocks();
}

void PrefixCache::clear() noexcept {
    fail_restore();
    if (quarantined_) { return; }
    try {
        drain();
    } catch (...) {}
    for (RestoreBatch& batch : landing_) { recycle(std::exchange(batch.done, nullptr)); }
    landing_.clear();
    for (PendingCapture& c : captures_) {
        for (const cudaEvent_t event : {c.read, c.tail, c.done}) { recycle(event); }
    }
    for (PendingWrite& w : writes_) { recycle(std::exchange(w.done, nullptr)); }
    captures_.clear();
    writes_.clear();
    published_.clear();
    if (ssd_) { ssd_->abandon(); } // the new index holds no SSD slab: transfers are waited for and forgotten
    store_.abandon();
    pc::PrefixIndexConfig config = index_->config();
    config.first_generation      = index_->next_generation();
    index_.reset();
    blocks_.clear();
    free_blocks_.clear();
    index_.emplace(config, *this);
    store_.limit_index(*index_);
}

// ---- Host tier resize ----------------------------------------------------------------------------------

std::uint64_t PrefixCache::begin_host_release(std::uint64_t bytes, HostMemoryWorker& worker) {
    poll(); // landed writes and captures publish first: their entries can move rather than hold the cut
    return store_.begin_release(*index_, bytes, worker);
}

pc::HostSlabStore::Progress PrefixCache::step_host_resize(HostMemoryWorker& worker) {
    if (!store_.resizing()) { return {}; }
    poll(); // retires the restores that have landed
    // A restore batch reads Host slabs from the addresses it was staged with: a move commits only once none is open or
    // landing. Captures and writes target reserved or filling slabs, which never move.
    return store_.step(*index_, !restore_.open && landing_.empty(), worker);
}

// ---- persistence ----------------------------------------------------------------------------------------

namespace {

template <class T>
void append(std::vector<std::byte>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

} // namespace

pc::PersistBinding PrefixCache::persist_binding() {
    // The geometry a file must match byte for byte: the slab and page record, and the image's parts.
    pc::PersistBinding binding;
    binding.magic = file_magic_;
    append(binding.geometry, static_cast<std::uint64_t>(host_.slab_bytes));
    append(binding.geometry, static_cast<std::uint64_t>(host_.image_bytes));
    append(binding.geometry, static_cast<std::uint64_t>(host_.page.page_stride));
    append(binding.geometry, static_cast<std::uint32_t>(host_.image_slabs));
    append(binding.geometry, static_cast<std::uint32_t>(lanes_.parts.size()));
    for (const LaneImagePart& part : lanes_.parts) { append(binding.geometry, static_cast<std::uint64_t>(part.bytes)); }
    for (const PagedKVWindowView& window : lanes_.windows) {
        append(binding.geometry, static_cast<std::uint64_t>(kv_window_image_bytes(window.tags.ne[2])));
    }
    binding.slab_bytes  = host_.slab_bytes;
    binding.image_slabs = host_.image_slabs;
    binding.host_slabs  = index_->host_slab_limit();
    binding.slab        = [this](std::uint32_t id) { return slab(id); };
    binding.ssd         = ssd_ && ssd_->kept() ? ssd_.get() : nullptr;
    return binding;
}

pc::PersistResult PrefixCache::save(const std::filesystem::path& path, std::string_view fingerprint,
                                    const CancellationView& abandoned, std::vector<std::byte> extra) {
    if (!captures_.empty() || !writes_.empty() || restore_.open || !landing_.empty()) {
        throw std::logic_error("paged prefix cache save requires idle transfers");
    }
    // A kept SSD tier's copies are named by the file: every transfer lands before (the file then makes them durable).
    if (ssd_ && ssd_->kept()) { ssd_->drain(*index_); }
    pc::PersistBinding binding = persist_binding();
    binding.extra              = std::move(extra);
    return pc::save_prefix_cache(*index_, binding, path, fingerprint, abandoned);
}

pc::PersistResult PrefixCache::load(const std::filesystem::path& path, std::string_view fingerprint,
                                    const StartupObserver& observer,
                                    std::function<void(std::span<const std::byte>)> take_extra) {
    if (index_->stats().nodes != 0 || index_->stats().snapshots != 0) {
        throw std::logic_error("paged prefix cache load requires an empty cache");
    }
    pc::PersistBinding binding = persist_binding();
    binding.take_extra         = std::move(take_extra);
    pc::PersistResult out = pc::load_prefix_cache(*index_, binding, path, fingerprint, observer);
    // Partially restored entries may hold unread slab bytes, and a restore that failed before its first entry may
    // have left slabs or SSD claims held: rebuild the index whatever was counted.
    if (!out.ok) { clear(); }
    return out;
}

// ---- PrefixIndexBackend ------------------------------------------------------------------------------

void PrefixCache::release_device_block(std::uint32_t device_id) noexcept {
    if (device_id >= blocks_.size() || !blocks_[device_id]) { std::terminate(); }
    // A published block was its lane's partial page when a tap captured it, and the tap may still be copying it.
    try {
        order_page_reuse(std::span<const DeviceKVPageLease>(&*blocks_[device_id], 1));
    } catch (...) { // the streams could not be ordered: the host waits for the copies, or the page's next owner writes into them
        (void)cudaDeviceSynchronize();
        (void)cudaGetLastError();
    }
    blocks_[device_id].reset(); // the lease returns its page to the pool
    free_blocks_.push_back(device_id);
}

} // namespace infernix::runtime::paged_prefix
