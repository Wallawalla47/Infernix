#include "runtime/expert_offload/elastic_kv.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::runtime::expert_offload {
namespace {

// The region's chunks that pages [0, pages) of every page-major plane need (a plane's page is its
// outermost dimension, so its first pages are a prefix of its storage).
std::vector<std::uint8_t> chunks_for(const DeviceKVPagePoolLayout& layout, std::size_t region_bytes, std::uint32_t pages) {
    constexpr std::size_t chunk = ElasticKv::kChunkBytes;
    std::vector<std::uint8_t> need((region_bytes + chunk - 1) / chunk, 0);
    const auto total = static_cast<std::size_t>(layout.spec.page_group_count);
    for (const auto& plane : layout.planes) {
        const std::size_t bytes = plane.storage.region.bytes / total * pages;
        if (bytes == 0) { continue; }
        const std::size_t first = plane.storage.region.offset / chunk;
        const std::size_t last  = (plane.storage.region.offset + bytes - 1) / chunk;
        for (std::size_t c = first; c <= last; ++c) { need[c] = 1; }
    }
    return need;
}

} // namespace

std::uint64_t ElasticKv::backed_bytes(const DeviceKVPagePoolLayout& layout, std::size_t region_bytes, std::uint32_t pages) {
    const auto need = chunks_for(layout, region_bytes, pages);
    return static_cast<std::uint64_t>(std::count(need.begin(), need.end(), std::uint8_t{1})) * kChunkBytes;
}

ElasticKv::ElasticKv(int device, DeviceKVPagePoolLayout layout, std::size_t region_bytes, std::uint32_t base_pages,
                     cudaStream_t stream, Report report)
    : layout_(std::move(layout)), region_bytes_(region_bytes), base_pages_(base_pages),
      range_(device, region_bytes, kChunkBytes), report_(std::move(report)) {
    if (!map(base_pages_, stream)) {
        throw std::runtime_error("the text KV's first " + std::to_string(base_pages_) +
                                 " pages do not fit in device memory");
    }
    busy();
}

bool ElasticKv::map(std::uint32_t pages, cudaStream_t stream) {
    const auto need = chunks_for(layout_, region_bytes_, pages);
    for (std::size_t c = 0; c < need.size(); ++c) {
        if (need[c] == 0 || range_.mapped(c)) { continue; }
        if (!range_.map(c)) { return false; }
        // Nothing reads a page before it is written, but a zeroed chunk keeps stray reads finite.
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(range_.base()) + c * kChunkBytes, 0, kChunkBytes, stream));
    }
    return true;
}

bool ElasticKv::grow(DeviceKVPagePool& pool, std::uint32_t need, ElasticFrames& frames, cudaStream_t stream,
                     const std::function<void()>& synchronize, const std::function<void()>& return_leases) {
    if (pool.available_pages() >= need) { return true; }
    const std::uint32_t backed  = pool.backed_pages();
    const std::uint32_t missing = need - pool.available_pages();
    const std::uint32_t target =
        std::min(pool.capacity_pages(), (backed + missing + kGrowPages - 1U) / kGrowPages * kGrowPages);
    if (target - backed < missing) { return false; }
    const auto chunks = chunks_for(layout_, region_bytes_, target);
    std::uint64_t added = 0;
    for (std::size_t c = 0; c < chunks.size(); ++c) { added += chunks[c] != 0 && !range_.mapped(c) ? kChunkBytes : 0; }
    const std::uint32_t before = frames.frames();
    synchronize(); // the frames given up may hold experts an in-flight call reads
    if (added != 0 && !frames.take(added, stream)) {
        // A prompt's stream ring or wide workspace holds frames until its last call. Between calls they
        // can go back: its next call lends again from the smaller cache (or stages its experts).
        if (!return_leases) { return false; }
        return_leases();
        if (!frames.take(added, stream)) { return false; }
    }
    const std::uint64_t mapped_before = mapped_bytes();
    if (!map(target, stream)) {
        // The chunks mapped before the failure stay with the region (the next growth uses them); the
        // frames get back only what was not mapped.
        const std::uint64_t kept = mapped_bytes() - mapped_before;
        if (added > kept) { frames.give(added - kept, stream); }
        return false;
    }
    pool.set_backed_pages(target);
    grown_.store(true);
    busy();
    report_("KV pool grew to " + std::to_string(target) + " pages (" + std::to_string(mapped_bytes() >> 20) +
                " MiB); expert cache " + std::to_string(before) + " -> " + std::to_string(frames.frames()) + " frames",
            DiagnosticLevel::Debug);
    return true;
}

void ElasticKv::shrink(DeviceKVPagePool& pool, ElasticFrames& frames, cudaStream_t stream,
                       const std::function<void()>& synchronize, prefix_cache::PrefixCacheIndex* evict) {
    if (pool.backed_pages() <= base_pages_) { return; }
    if (evict != nullptr) {
        // The idle cache's device blocks that have host copies go first (a later match restores them),
        // so an ended conversation gives its memory back to the frames.
        for (std::uint32_t budget = pool.backed_pages() - base_pages_;
             budget != 0 && !pool.can_back(base_pages_) && evict->evict_backed_device_blocks(1) != 0; --budget) {}
    }
    // Down in growth steps, the last one to the base (a pool grown to a capacity off the step grid
    // stops above the base otherwise).
    std::uint32_t target = pool.backed_pages();
    while (target > base_pages_) {
        const std::uint32_t next = std::max(base_pages_, target - std::min(target, kGrowPages));
        if (!pool.can_back(next)) { break; }
        target = next;
    }
    if (target == pool.backed_pages()) { return; }
    const std::uint32_t before = frames.frames();
    synchronize();
    const std::uint64_t mapped = mapped_bytes();
    pool.set_backed_pages(target);
    const auto need = chunks_for(layout_, region_bytes_, target);
    for (std::size_t c = 0; c < need.size(); ++c) {
        if (need[c] == 0 && range_.mapped(c)) { range_.unmap(c); }
    }
    grown_.store(target > base_pages_);
    frames.give(mapped - mapped_bytes(), stream);
    report_("KV pool shrank to " + std::to_string(target) + " pages; expert cache " + std::to_string(before) + " -> " +
                std::to_string(frames.frames()) + " frames",
            DiagnosticLevel::Debug);
}

bool ElasticKv::idle_due() const noexcept {
    const auto idle = Clock::now().time_since_epoch().count() - busy_ticks_.load();
    return grown_.load() && idle >= std::chrono::duration_cast<Clock::duration>(kIdleShrink).count();
}

} // namespace infernix::runtime::expert_offload
