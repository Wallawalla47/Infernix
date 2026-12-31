#include "artifact/materializer.h"

#include "artifact/framing.h"
#include "artifact/reader.h"
#include "core/host_memory.h"
#include "core/scoped_threads.h"
#include "core/startup.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace infernix::artifact {
namespace {

constexpr std::size_t kSlotBytes        = 64ULL * 1024 * 1024;
constexpr std::size_t kMaximumSlotCount = 4;

constexpr std::size_t kBounceBytes = 8ULL * 1024 * 1024;

struct DirectBounce {
    alignas(kPayloadAlignment) std::array<std::byte, kBounceBytes> bytes;
};

// Copies file bytes [file_offset, file_offset + out.size()) of one artifact file into `out`
// through unbuffered reads of whole pages into the bounce buffer.
void read_bounced(const Reader& reader, std::size_t file, std::uint64_t file_offset,
                  std::span<std::byte> out, DirectBounce& bounce) {
    const auto end = file_offset + out.size();
    auto page      = file_offset / kPayloadAlignment * kPayloadAlignment;
    while (page < end) {
        const auto request = static_cast<std::size_t>(std::min<std::uint64_t>(
            kBounceBytes, align_up(end - page, kPayloadAlignment, "bounce bytes")));
        const auto received = reader.read_direct(file, page, {bounce.bytes.data(), request});
        const auto from     = std::max(page, file_offset);
        const auto to       = std::min(page + request, end);
        if (page + received < to) {
            throw ArtifactError("direct read ended before the pinned payload");
        }
        std::memcpy(out.data() + (from - file_offset), bounce.bytes.data() + (from - page),
                    static_cast<std::size_t>(to - from));
        page += request;
    }
}

// Reads a logical payload range into pinned memory with unbuffered I/O only, so tens of GiB of
// expert banks never pass through (and inflate) the OS file cache. Whole pages whose
// destination shares the file's page phase (the binder places pinned objects so) are read
// straight into the destination; partial pages and any out-of-phase segment go through the
// bounce buffer.
void read_pinned(const Reader& reader, std::uint64_t offset, std::span<std::byte> destination,
                 DirectBounce& bounce) {
    for (const auto& segment : reader.segments(offset, destination.size())) {
        auto out = destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                       static_cast<std::size_t>(segment.bytes));
        auto file_offset = segment.file_offset;
        if ((reinterpret_cast<std::uintptr_t>(out.data()) - file_offset) % kPayloadAlignment) {
            read_bounced(reader, segment.file_index, file_offset, out, bounce);
            continue;
        }
        const auto head = std::min<std::size_t>(
            out.size(), (kPayloadAlignment - file_offset % kPayloadAlignment) % kPayloadAlignment);
        if (head) {
            read_bounced(reader, segment.file_index, file_offset, out.first(head), bounce);
            out = out.subspan(head);
            file_offset += head;
        }
        const auto whole = out.size() / kPayloadAlignment * kPayloadAlignment;
        if (whole) {
            if (reader.read_direct(segment.file_index, file_offset, out.first(whole)) != whole) {
                throw ArtifactError("direct read ended before the pinned payload");
            }
            out = out.subspan(whole);
            file_offset += whole;
        }
        if (!out.empty()) { read_bounced(reader, segment.file_index, file_offset, out, bounce); }
    }
}

// Zeroes the pinned block's pages ahead of its reads (RegisteredHostBuffer::prefault): workers take
// 64 MiB chunks in address order and a read waits until every chunk under its range is done, so no
// prefault write lands on bytes already read, and the OS's page zeroing runs beside the disk.
class Prefault {
public:
    Prefault(const RegisteredHostBuffer& block, unsigned workers)
        : block_(block), chunks_((block.size() + kChunk - 1) / kChunk), done_(chunks_) {
        // A worker that fails to start stops and joins the ones started (ScopedThreads), while the state they read
        // lives.
        threads_.reserve(workers);
        for (unsigned w = 0; w < workers; ++w) {
            threads_.start([this] {
                for (std::size_t c = next_.fetch_add(1); c < chunks_ && !stop_.load(); c = next_.fetch_add(1)) {
                    block_.prefault(c * kChunk, (c + 1) * kChunk);
                    done_[c].store(true, std::memory_order_release);
                }
            });
        }
    }
    ~Prefault() { threads_.join(); }
    Prefault(const Prefault&)            = delete;
    Prefault& operator=(const Prefault&) = delete;

    // Returns once the bytes [0, end) of the block are prefaulted.
    void wait(std::uint64_t end) {
        const std::size_t need = std::min<std::size_t>(chunks_, static_cast<std::size_t>((end + kChunk - 1) / kChunk));
        while (ready_ < need) {
            if (done_[ready_].load(std::memory_order_acquire)) {
                ++ready_;
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    static constexpr std::size_t kChunk = std::size_t{64} << 20;
    const RegisteredHostBuffer& block_;
    std::size_t chunks_;
    std::vector<std::atomic<bool>> done_;
    std::atomic<std::size_t> next_{0};
    std::atomic<bool> stop_{false};
    std::size_t ready_ = 0; // chunks [0, ready_) are done (the reader's view)
    ScopedThreads threads_{[this] { stop_.store(true); }}; // last: destroyed first
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string(operation) + ": " + cudaGetErrorName(status) + ": " +
                            cudaGetErrorString(status));
    }
}

// A staging slot for direct reads, which need a kPayloadAlignment-aligned destination. A pinned
// allocation is not always page-aligned (the runtime may place a small one inside an earlier
// allocation's pages), so the slot over-allocates by one alignment unit and reads into `data`
// (NInfer Neroued/ninfer#372).
class Slot {
public:
    explicit Slot(std::size_t bytes) : buffer(bytes + kPayloadAlignment) {
        const auto base = reinterpret_cast<std::uintptr_t>(buffer.data());
        data = reinterpret_cast<std::byte*>((base + kPayloadAlignment - 1) / kPayloadAlignment * kPayloadAlignment);
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                   "create weight staging completion event");
    }

    ~Slot() {
        if (pending) { (void)cudaEventSynchronize(event); }
        if (event) { (void)cudaEventDestroy(event); }
    }

    void wait() {
        if (pending) {
            check_cuda(cudaEventSynchronize(event), "wait for weight staging transfer");
            pending = false;
        }
    }

    PinnedHostBuffer buffer;
    std::byte* data   = nullptr; // kPayloadAlignment-aligned, `bytes` long, inside buffer
    cudaEvent_t event = nullptr;
    bool pending      = false;
};

// Also covers failure between a queued copy and its event record. Destruct before slots.
struct TransferCompletion {
    cudaStream_t stream;
    bool pending = true;

    ~TransferCompletion() {
        if (pending) { (void)cudaStreamSynchronize(stream); }
    }

    void finish() {
        check_cuda(cudaStreamSynchronize(stream), "complete weight upload");
        pending = false;
    }
};

struct CopyRange {
    std::size_t file       = 0;
    std::uint64_t begin    = 0;
    std::uint64_t end      = 0;
    std::byte* destination = nullptr;
};

struct ReadSpan {
    std::size_t file    = 0;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

// The positive FP32 matrix coefficient word at divisor_offset: an nvfp4 divisor, or a dense nvfp4_mul
// matrix's multiplier (nvfp4_rg16_v1 or BlockScale); 0 for every other object.
float read_divisor(const Reader& reader, ObjectHandle handle, const WeightGeometry& geometry,
                   std::span<const std::byte> host, MaterializationStats& stats) {
    if (geometry.format != QType::NVFP4 && geometry.layout != QuantLayout::Rg16 &&
        !(geometry.format == QType::NVFP4_MUL && geometry.layout == QuantLayout::BlockScaleK16M128x4)) {
        return 0.0F;
    }
    std::array<std::byte, 4> word{};
    if (!host.empty()) {
        std::copy_n(host.data() + geometry.divisor_offset, word.size(), word.data());
    } else {
        const auto& object = reader.directory().tensor(handle);
        reader.read_into(checked_add(object.offset, geometry.divisor_offset, "weight divisor"),
                         word);
        stats.read_bytes = checked_add(stats.read_bytes, word.size(), "read bytes");
    }
    const auto value = std::bit_cast<float>(read_u32_le(word.data()));
    if (!std::isfinite(value) || value <= 0) {
        throw ArtifactError(reader.directory().tensor(handle).id +
                            ": invalid NVFP4 weight divisor or multiplier");
    }
    return value;
}

// A parent of `geometry` at `data`: an nvfp4 parent keeps its divisor, a dense nvfp4_mul parent its
// multiplier (one word, read by read_divisor).
WeightParent weight_parent(const WeightGeometry& geometry, const std::byte* data, float coefficient,
                           const std::byte* device = nullptr) {
    WeightParent parent{geometry, data, 0.0F, device};
    if (geometry.format == QType::NVFP4_MUL) {
        parent.weight_multiplier = coefficient;
    } else {
        parent.weight_scale_divisor = coefficient;
    }
    return parent;
}

} // namespace

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle) const {
    if (!has_device(handle)) { throw ArtifactError("object has no device weight backing"); }
    return *objects_[handle.index].device;
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].host) {
        throw ArtifactError("object has no Host weight backing");
    }
    return *objects_[handle.index].host;
}

const WeightParent& MaterializedArtifact::pinned_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].pinned) {
        throw ArtifactError("object has no pinned weight backing");
    }
    return *objects_[handle.index].pinned;
}

const WeightParent& MaterializedArtifact::streamed_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].streamed) {
        throw ArtifactError("object is not streamed");
    }
    return *objects_[handle.index].streamed;
}

bool StreamSource::contains(ObjectHandle object) const noexcept {
    return object.index < objects_.size() && objects_[object.index].has_value();
}

std::uint64_t StreamSource::object_bytes(ObjectHandle object) const {
    if (!contains(object)) { throw ArtifactError("object is not streamed"); }
    return objects_[object.index]->bytes;
}

std::vector<FileSegment> StreamSource::segments(ObjectHandle object, std::uint64_t offset, std::uint64_t bytes) const {
    if (!contains(object)) { throw ArtifactError("object is not streamed"); }
    const Object& o = *objects_[object.index];
    if (offset > o.bytes || bytes > o.bytes - offset) { throw ArtifactError("streamed range exceeds its object"); }
    std::vector<FileSegment> out;
    const std::uint64_t end = offset + bytes;
    for (const auto& s : o.segments) {
        const std::uint64_t lo = std::max(offset, s.at), hi = std::min(end, s.at + s.bytes);
        if (lo >= hi) { continue; }
        out.push_back({s.file, s.offset + (lo - s.at), lo - offset, hi - lo});
    }
    return out;
}

std::span<const std::byte> MaterializedArtifact::pinned_bytes_range() const {
    if (!pinned_) { return {}; }
    return std::span<const std::byte>(pinned_->data(), pinned_->size());
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].host_data.empty()) {
        throw ArtifactError("object has no retained Host bytes");
    }
    return objects_[handle.index].host_data;
}

bool MaterializedArtifact::has_device(ObjectHandle handle) const noexcept {
    return handle.index < objects_.size() && objects_[handle.index].device.has_value();
}

void MaterializedArtifact::begin(const Reader& reader, const MaterializationPlan& plan) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    objects_.resize(plan.object_count);
    stats_.file_bytes            = reader.file_bytes();
    stats_.read_bytes            = plan.prior_read_bytes;
    stats_.owned_value_bytes     = plan.owned_value_bytes;
    stats_.device_capacity_bytes = plan.device_capacity_bytes;
    stats_.device_object_count   = plan.device_objects.size() + plan.transient_objects.size();
    stats_.host_object_count     = plan.host_objects.size();
    stats_.pinned_object_count   = plan.pinned_objects.size();
    if (plan.device_capacity_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("device backing exceeds size_t");
    }
}

// Streamed objects: their files and segments only; nothing is read.
void MaterializedArtifact::locate_streamed(const Reader& reader, const MaterializationPlan& plan) {
    if (plan.streamed_objects.empty()) { return; }
    auto& source = stream_source_;
    source.objects_.resize(plan.object_count);
    std::vector<std::int32_t> file_of(reader.directory().files.size(), -1);
    for (const auto handle : plan.streamed_objects) {
        const auto& object   = reader.directory().object(handle);
        const auto& geometry = reader.geometry(handle);
        if (geometry.bytes != object_bytes(object)) { throw ArtifactError("streamed object size differs"); }
        StreamSource::Object streamed;
        streamed.bytes = geometry.bytes;
        for (const auto& segment : reader.segments(object_offset(object), geometry.bytes)) {
            auto& index = file_of.at(segment.file_index);
            if (index < 0) {
                index = static_cast<std::int32_t>(source.files_.size());
                source.files_.push_back(reader.file_path(segment.file_index));
                source.identities_.push_back(reader.identity(segment.file_index));
            }
            streamed.segments.push_back({static_cast<std::uint32_t>(index), segment.file_offset,
                                         segment.destination_offset, segment.bytes});
        }
        source.objects_[handle.index] = std::move(streamed);
        objects_.at(handle.index).streamed = WeightParent{geometry, nullptr};
    }
}

void MaterializedArtifact::bind_host_objects(const Reader& reader, std::vector<HostPlacement>& placements) {
    for (auto& placement : placements) {
        reader.validate_object(placement.object);
        auto& storage = objects_.at(placement.object.index);
        if (!storage.host_data.empty()) { throw ArtifactError("duplicate Host placement"); }
        const auto& object = reader.directory().object(placement.object);
        if (placement.data.empty()) {
            placement.data = reader.read_object(placement.object);
            stats_.read_bytes = checked_add(stats_.read_bytes, placement.data.size(), "Host read bytes");
        }
        if (placement.data.size() != object_bytes(object)) {
            throw ArtifactError("Host placement size differs from object");
        }
        storage.host_data = std::move(placement.data);
        stats_.retained_host_bytes =
            checked_add(stats_.retained_host_bytes, storage.host_data.size(), "retained bytes");
        if (std::holds_alternative<TensorObject>(object)) {
            const auto& geometry = reader.geometry(placement.object);
            const auto divisor   = read_divisor(reader, placement.object, geometry, storage.host_data, stats_);
            storage.host         = weight_parent(geometry, storage.host_data.data(), divisor);
        }
    }
}

std::string pinned_shortfall(const MaterializationPlan& plan, std::uint64_t available_bytes) {
    // Nothing pinned at all: no check. Pins that come only later (a packed embedding's pinned block, with SSD-backed
    // banks and no pinned weights) are checked as much as the load's own (RX-1097).
    if (plan.pinned_capacity_bytes == 0 && plan.later_pinned_bytes == 0) { return {}; }
    // Pinned pages cannot be paged out: refuse a lock that would push the rest of the system
    // into the page file.
    if (plan.host_reserve_bytes <= available_bytes &&
        plan.pinned_capacity_bytes <= available_bytes - plan.host_reserve_bytes &&
        plan.later_pinned_bytes <= available_bytes - plan.host_reserve_bytes - plan.pinned_capacity_bytes) { return {}; }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    char message[320];
    std::snprintf(message, sizeof(message),
                  "pinned weights need %.2f GiB, later pins %.2f GiB and a %.2f GiB reserve "
                  "(--ram-free-mib), but only %.2f GiB of physical Host memory is available",
                  static_cast<double>(plan.pinned_capacity_bytes) / gib,
                  static_cast<double>(plan.later_pinned_bytes) / gib,
                  static_cast<double>(plan.host_reserve_bytes) / gib,
                  static_cast<double>(available_bytes) / gib);
    return message;
}

MaterializedArtifact materialize_geometry(const Reader& reader, MaterializationPlan&& plan) {
    MaterializedArtifact out;
    out.begin(reader, plan);
    out.locate_streamed(reader, plan);
    out.bind_host_objects(reader, plan.host_objects);
    if (plan.pinned_capacity_bytes) {
        out.geometry_pinned_ =
            std::make_unique<AddressReservation>(static_cast<std::size_t>(plan.pinned_capacity_bytes));
    }
    for (const auto& placement : plan.pinned_objects) {
        reader.validate_object(placement.object);
        auto& storage = out.objects_.at(placement.object.index);
        if (storage.pinned || !out.geometry_pinned_ ||
            placement.bytes != object_bytes(reader.directory().object(placement.object))) {
            throw ArtifactError("invalid or duplicate pinned placement");
        }
        const auto geometry = reader.geometry(placement.object);
        const auto divisor  = read_divisor(reader, placement.object, geometry, {}, out.stats_);
        std::byte* at       = out.geometry_pinned_->data() + placement.offset;
        storage.pinned      = weight_parent(geometry, at, divisor, at);
    }
    const auto bind_device = [&](const std::vector<DevicePlacement>& placements, std::uint64_t capacity,
                                 std::unique_ptr<AddressReservation>& reservation) {
        if (capacity) { reservation = std::make_unique<AddressReservation>(static_cast<std::size_t>(capacity)); }
        for (const auto& placement : placements) {
            const auto& geometry = reader.geometry(placement.object);
            auto& object         = out.objects_.at(placement.object.index);
            if (object.device || !reservation || geometry.bytes != placement.bytes ||
                placement.offset + placement.bytes > capacity) {
                throw ArtifactError("invalid or duplicate device placement");
            }
            const auto divisor =
                object.host ? (geometry.format == QType::NVFP4_MUL ? object.host->weight_multiplier
                                                                    : object.host->weight_scale_divisor)
                            : read_divisor(reader, placement.object, geometry, {}, out.stats_);
            std::byte* at = reservation->data() + placement.offset;
            object.device = weight_parent(geometry, at, divisor, at);
        }
    };
    bind_device(plan.device_objects, plan.device_capacity_bytes, out.geometry_device_);
    bind_device(plan.transient_objects, plan.transient_capacity_bytes, out.geometry_transient_);
    for (const auto& placement : plan.transient_objects) { out.transient_objects_.push_back(placement.object); }
    return out;
}

void MaterializedArtifact::release_transient() {
    for (const auto handle : transient_objects_) { objects_.at(handle.index).device.reset(); }
    transient_objects_.clear();
    transient_.reset();
    geometry_transient_.reset();
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 DeviceContext& device, const StartupObserver* startup_observer,
                                 std::unique_ptr<EvictableWeightPool> eviction_pool) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    const StartupObserver no_observer;
    const auto& observer = startup_observer ? *startup_observer : no_observer;
    std::uint64_t total  = 0;
    for (const auto* placements : {&plan.device_objects, &plan.transient_objects}) {
        for (const auto& placement : *placements) {
            total = checked_add(total, placement.bytes, "device payload bytes");
        }
    }
    // Progress counts the pinned reads (Qwen3.8-Flash-Next's 63 GiB of experts) as well as the
    // device upload, so the phase's rate and ETA describe the whole load.
    std::uint64_t pinned_total = 0;
    for (const auto& placement : plan.pinned_objects) {
        pinned_total = checked_add(pinned_total, placement.bytes, "pinned payload bytes");
    }
    const std::uint64_t load_total = checked_add(total, pinned_total, "loaded payload bytes");
    std::uint64_t pinned_done      = 0;
    StartupPhaseScope phase(observer, StartupPhase::WeightsMaterialize, StartupProgressUnit::Bytes,
                            load_total);
    MaterializedArtifact out;
    out.begin(reader, plan);
    out.locate_streamed(reader, plan);
    std::byte* device_base = nullptr;
    if (eviction_pool) {
        // Overlay mode: the weights arena is the pool's VMM home mapping, so the
        // evictable tail can be remapped out from under the device pointers.
        const auto arena = eviction_pool->arena();
        if (arena.bytes < plan.device_capacity_bytes) {
            throw ArtifactError("evictable pool arena is smaller than the materialization plan");
        }
        device_base = static_cast<std::byte*>(arena.data);
        out.eviction_pool_ = std::move(eviction_pool);
    } else if (plan.device_capacity_bytes) {
        out.arena_ =
            std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.device_capacity_bytes));
        device_base = static_cast<std::byte*>(out.arena_->base());
    }
    if (plan.transient_capacity_bytes) {
        out.transient_ = std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.transient_capacity_bytes));
    }
    if (plan.pinned_capacity_bytes || plan.later_pinned_bytes) {
        // Checked against memory available now, not the caller's earlier snapshot, so other
        // programs' growth since then is seen.
        if (std::string shortfall = pinned_shortfall(plan, host_memory_snapshot().available_physical); !shortfall.empty()) {
            throw ArtifactError(shortfall);
        }
    }
    if (plan.pinned_capacity_bytes) {
        out.pinned_ =
            std::make_unique<RegisteredHostBuffer>(static_cast<std::size_t>(plan.pinned_capacity_bytes));
    }
    // Its pages are zeroed by these workers while the reads fill it, and pinned once full.
    std::optional<Prefault> prefault;
    if (out.pinned_) { prefault.emplace(*out.pinned_, cpu_share(4, 1, 8)); }
    const auto bounce =
        plan.pinned_objects.empty() ? nullptr : std::make_unique<DirectBounce>();
    out.bind_host_objects(reader, plan.host_objects);
    for (const auto& placement : plan.pinned_objects) {
        reader.validate_object(placement.object);
        auto& storage = out.objects_.at(placement.object.index);
        if (storage.pinned) { throw ArtifactError("duplicate pinned placement"); }
        if (!out.pinned_) { throw ArtifactError("pinned placement without a pinned block"); }
        const auto& object = reader.directory().object(placement.object);
        if (placement.bytes != object_bytes(object)) {
            throw ArtifactError("pinned placement size differs from object");
        }
        // Read straight into the pinned block: large pinned objects (expert banks) must never be
        // staged through a second Host copy or the file cache.
        const std::span<std::byte> data(out.pinned_->data() + placement.offset,
                                        static_cast<std::size_t>(placement.bytes));
        prefault->wait(placement.offset + placement.bytes);
        read_pinned(reader, object_offset(object), data, *bounce);
        out.stats_.read_bytes =
            checked_add(out.stats_.read_bytes, data.size(), "pinned read bytes");
        const auto geometry = reader.geometry(placement.object);
        const auto divisor = read_divisor(reader, placement.object, geometry, data, out.stats_);
        storage.pinned = weight_parent(geometry, out.pinned_->data() + placement.offset, divisor);
        out.stats_.pinned_bytes = checked_add(out.stats_.pinned_bytes, placement.bytes,
                                              "pinned bytes");
        pinned_done = checked_add(pinned_done, placement.bytes, "pinned progress");
        phase.progress(pinned_done, load_total);
    }
    if (out.pinned_) {
        prefault.reset(); // every worker done before the block is locked
        // In slices at object boundaries when the driver refuses the whole block (candidates SS-02).
        std::vector<std::size_t> boundaries;
        boundaries.reserve(plan.pinned_objects.size());
        for (const auto& placement : plan.pinned_objects) {
            boundaries.push_back(static_cast<std::size_t>(placement.offset));
        }
        std::sort(boundaries.begin(), boundaries.end());
        try {
            out.pinned_->pin(boundaries);
        } catch (const std::runtime_error& error) {
            throw ArtifactError(std::string("the pinned weights could not be page-locked (") + error.what() +
                                "); with offloaded experts a smaller --expert-ram-mib pins fewer of them");
        }
        for (const auto& placement : plan.pinned_objects) {
            out.objects_.at(placement.object.index).pinned->device =
                out.pinned_->device_at(static_cast<std::size_t>(placement.offset));
        }
    }
    std::vector<CopyRange> ranges;
    for (const auto& placement : plan.transient_objects) { out.transient_objects_.push_back(placement.object); }
    for (std::size_t i = 0; i < plan.device_objects.size() + plan.transient_objects.size(); ++i) {
        const bool transient  = i >= plan.device_objects.size();
        const auto& placement = transient ? plan.transient_objects[i - plan.device_objects.size()]
                                          : plan.device_objects[i];
        DeviceArena* arena    = transient ? out.transient_.get() : out.arena_.get();
        const auto& geometry = reader.geometry(placement.object);
        auto& object         = out.objects_.at(placement.object.index);
        if (object.device || (!transient && !device_base) || geometry.bytes != placement.bytes) {
            throw ArtifactError("invalid or duplicate device placement");
        }
        std::byte* storage_data;
        if (arena != nullptr) {
            auto storage = arena->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                              static_cast<std::size_t>(placement.alignment));
            const auto offset = static_cast<std::uint64_t>(
                static_cast<std::byte*>(storage.data) - static_cast<std::byte*>(arena->base()));
            if (offset != placement.offset) {
                throw ArtifactError("device offset differs from materialization plan");
            }
            storage_data = static_cast<std::byte*>(storage.data);
        } else {
            // Pool-backed: the plan packed offsets into the pool's home arena directly.
            storage_data = device_base + placement.offset;
        }
        const auto divisor =
            object.host ? (geometry.format == QType::NVFP4_MUL ? object.host->weight_multiplier
                                                                : object.host->weight_scale_divisor)
                        : read_divisor(reader, placement.object, geometry, {}, out.stats_);
        object.device = weight_parent(geometry, storage_data, divisor, storage_data);
        const auto& descriptor = reader.directory().tensor(placement.object);
        for (const auto& segment : reader.segments(descriptor.offset, descriptor.bytes)) {
            ranges.push_back({segment.file_index, segment.file_offset,
                              checked_add(segment.file_offset, segment.bytes, "copy range"),
                              storage_data + segment.destination_offset});
        }
    }
    if (ranges.empty()) {
        phase.complete(pinned_done, load_total);
        return out;
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });
    std::vector<ReadSpan> spans;
    std::uint64_t aligned_bytes = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        if (i && ranges[i - 1].file == range.file && ranges[i - 1].end > range.begin) {
            throw ArtifactError("device source ranges overlap");
        }
        const auto begin = range.begin / kPayloadAlignment * kPayloadAlignment;
        if (spans.empty() || spans.back().file != range.file ||
            begin > align_up(spans.back().end, kPayloadAlignment, "direct range")) {
            spans.push_back({range.file, begin, range.end});
        } else {
            spans.back().end = std::max(spans.back().end, range.end);
        }
    }
    for (const auto& span : spans) {
        aligned_bytes = checked_add(
            aligned_bytes, align_up(span.end - span.begin, kPayloadAlignment, "direct range bytes"),
            "direct bytes");
    }
    const auto slot_bytes =
        static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_bytes));
    const auto slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_bytes - 1) / slot_bytes));
    std::vector<std::unique_ptr<Slot>> slots;
    out.stats_.peak_staging_bytes = slot_bytes * slot_count;
    StartupPhaseScope pin_phase(observer, StartupPhase::WeightsStagingPin,
                                StartupProgressUnit::Bytes, out.stats_.peak_staging_bytes);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes));
        pin_phase.progress((i + 1) * slot_bytes, out.stats_.peak_staging_bytes);
    }
    pin_phase.complete(out.stats_.peak_staging_bytes, out.stats_.peak_staging_bytes);
    TransferCompletion completion{device.transfer_stream};
    std::size_t next_slot  = 0;
    std::size_t next_range = 0;
    std::uint64_t copied   = 0;
    const auto start       = std::chrono::steady_clock::now();
    for (const auto& span : spans) {
        for (auto source = span.begin; source < span.end; source += slot_bytes) {
            auto& slot = *slots[next_slot++ % slot_count];
            slot.wait();
            const auto remaining = span.end - source;
            const auto request   = static_cast<std::size_t>(std::min<std::uint64_t>(
                slot_bytes, align_up(remaining, kPayloadAlignment, "direct block bytes")));
            const auto received  = reader.read_direct(
                span.file, source, {slot.data, request});
            if (received < std::min<std::uint64_t>(request, remaining)) {
                throw ArtifactError("direct read ended before the required payload");
            }
            out.stats_.read_bytes = checked_add(out.stats_.read_bytes, received, "read bytes");
            const auto chunk_end  = checked_add(source, received, "read block end");
            while (next_range < ranges.size() && ranges[next_range].file == span.file &&
                   ranges[next_range].begin < chunk_end) {
                const auto& range = ranges[next_range];
                const auto begin  = std::max(source, range.begin);
                const auto end    = std::min(chunk_end, range.end);
                if (begin < end) {
                    check_cuda(cudaMemcpyAsync(range.destination + (begin - range.begin),
                                               slot.data +
                                                   (begin - source),
                                               static_cast<std::size_t>(end - begin),
                                               cudaMemcpyHostToDevice, device.transfer_stream),
                               "upload weight bytes");
                    copied = checked_add(copied, end - begin, "copied bytes");
                }
                if (range.end > chunk_end) { break; }
                ++next_range;
            }
            check_cuda(cudaEventRecord(slot.event, device.transfer_stream),
                       "record weight staging completion");
            slot.pending = true;
            phase.progress(pinned_done + copied, load_total);
        }
    }
    for (const auto& slot : slots) { slot->wait(); }
    completion.finish();
    if (copied != total || next_range != ranges.size()) {
        throw ArtifactError("incomplete device upload");
    }
    out.stats_.h2d_bytes = copied;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    slots.clear();
    phase.complete(pinned_done + copied, load_total);
    return out;
}

} // namespace infernix::artifact
