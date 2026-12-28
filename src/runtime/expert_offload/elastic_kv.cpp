#include "runtime/expert_offload/elastic_kv.h"

#include "core/device.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::runtime::expert_offload {

std::vector<std::uint8_t> kv_chunks(const DeviceKVPagePoolLayout& layout, std::size_t region_bytes, std::uint32_t pages,
                                    LayoutRegion fixed) {
    std::vector<std::uint8_t> need((region_bytes + kKvChunkBytes - 1) / kKvChunkBytes, 0);
    const auto mark = [&](std::size_t offset, std::size_t bytes) {
        if (bytes == 0) { return; }
        for (std::size_t c = offset / kKvChunkBytes; c <= (offset + bytes - 1) / kKvChunkBytes; ++c) { need[c] = 1; }
    };
    const auto total = static_cast<std::size_t>(layout.spec.page_group_count);
    for (const auto& plane : layout.planes) { mark(plane.storage.region.offset, plane.storage.region.bytes / total * pages); }
    mark(fixed.offset, fixed.bytes);
    return need;
}

std::uint64_t kv_chunk_bytes(std::span<const std::uint8_t> chunks) noexcept {
    return static_cast<std::uint64_t>(std::count(chunks.begin(), chunks.end(), std::uint8_t{1})) * kKvChunkBytes;
}

bool map_kv_chunks(VmmRange& range, std::span<const std::uint8_t> need, cudaStream_t stream, KvMapping mapping) {
    // Thousands of serial driver unmaps can hold up shutdown under CPU contention on Windows.
    // Keep each allocation bounded and retry down to the original 2 MiB unit under pressure.
    constexpr std::size_t kMaxRun = (128ULL << 20) / kKvChunkBytes;
    for (std::size_t c = 0; c < need.size();) {
        if (need[c] == 0 || range.mapped(c)) {
            ++c;
            continue;
        }
        std::size_t count = 1;
        if (mapping == KvMapping::FixedFloor) {
            while (count < kMaxRun && c + count < need.size() && need[c + count] && !range.mapped(c + count)) {
                ++count;
            }
        }
        while (count > 1 && !range.map_run(c, count)) { count /= 2; }
        if (count == 1 && !range.map(c)) { return false; }
        // Nothing reads a page before it is written, but a zeroed chunk keeps stray reads finite.
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(range.base()) + c * kKvChunkBytes, 0,
                                   count * kKvChunkBytes, stream));
        c += count;
    }
    return true;
}

ElasticKv::ElasticKv(int device, DeviceKVPagePoolLayout layout, std::size_t region_bytes, std::uint32_t base_pages,
                     cudaStream_t stream, Report report, LayoutRegion fixed)
    : layout_(std::move(layout)), region_bytes_(region_bytes), fixed_(fixed), base_pages_(base_pages),
      range_(device, region_bytes, kKvChunkBytes), report_(std::move(report)) {
    if (!map(base_pages_, stream)) {
        throw std::runtime_error("the text KV's first " + std::to_string(base_pages_) +
                                 " pages do not fit in device memory");
    }
    busy();
}

bool ElasticKv::map(std::uint32_t pages, cudaStream_t stream) { return map_kv_chunks(range_, chunks(pages), stream); }

bool ElasticKv::grow(DeviceKVPagePool& pool, std::uint32_t need, ElasticFrames& frames, cudaStream_t stream,
                     const std::function<void()>& synchronize, const std::function<void()>& return_leases) {
    const std::uint32_t capacity = pool.capacity_pages();
    if (pool.available_pages() >= need) { return true; }
    if (capacity - pool.backed_pages() < need - pool.available_pages()) {
        report_("KV pool growth refused (its capacity): " + std::to_string(need) + " pages needed, " +
                    std::to_string(pool.available_pages()) + " free of " + std::to_string(pool.backed_pages()) +
                    " backed (capacity " + std::to_string(capacity) + ")",
                DiagnosticLevel::Debug);
        return false;
    }
    // The round-up can cross physical chunks the minimum does not, and an affordable request was refused for them
    // (RX-1195): only a refused first attempt costs the second.
    const auto attempt = [&] {
        const std::uint32_t minimum = pool.backed_pages() + (need - pool.available_pages());
        const std::uint32_t rounded = std::min(capacity, (minimum + kGrowPages - 1U) / kGrowPages * kGrowPages);
        return grow_to(pool, need, rounded, frames, stream, synchronize) ||
               (minimum < rounded && grow_to(pool, need, minimum, frames, stream, synchronize));
    };
    if (attempt()) { return true; }
    if (!return_leases) { return false; }
    // A prompt's stream ring or wide workspace holds frames until its last call. Between calls they can go back: its
    // next call lends again from the smaller cache (or stages its experts).
    return_leases();
    return attempt();
}

bool ElasticKv::grow_to(DeviceKVPagePool& pool, std::uint32_t need, std::uint32_t target, ElasticFrames& frames,
                        cudaStream_t stream, const std::function<void()>& synchronize) {
    const auto wanted = chunks(target);
    // The chunks the target needs that are not mapped yet: a failed growth's can sit in some planes while another
    // still lacks one, so the difference of the two totals is not that amount.
    std::uint64_t added = 0;
    for (std::size_t c = 0; c < wanted.size(); ++c) { added += wanted[c] != 0 && !range_.mapped(c) ? kKvChunkBytes : 0; }
    const std::uint32_t before        = frames.frames();
    const std::uint64_t mapped_before = mapped_bytes();
    const auto began = std::chrono::steady_clock::now();
    synchronize(); // the frames given up may hold experts an in-flight call reads
    const auto idle = std::chrono::steady_clock::now();
    // Chunks a growth mapped and did not use, however it ended: the next shrink unmaps them.
    struct Stray {
        ElasticKv& owner;
        std::uint64_t before;
        bool grown = false;
        ~Stray() {
            if (!grown && owner.mapped_bytes() != before) { owner.stray_.store(true); }
        }
    } stray{*this, mapped_before};
    stray.grown = frames.fund(
        added, [&] { return map_kv_chunks(range_, wanted, stream); }, [&] { return mapped_bytes(); }, stream,
        [&](const char* why, const std::string& detail, bool retry) {
            report_(std::string(retry ? "KV pool growth retried from the expert cache (" : "KV pool growth refused (") + why +
                        "): " + std::to_string(need) + " pages needed, " + std::to_string(pool.available_pages()) +
                        " free of " + std::to_string(pool.backed_pages()) + " backed (target " + std::to_string(target) +
                        ", capacity " + std::to_string(pool.capacity_pages()) + "); " + detail,
                    DiagnosticLevel::Debug);
        });
    if (!stray.grown) { return false; }
    pool.set_backed_pages(target);
    grown_.store(true);
    busy();
    // Hundreds of driver calls: a request waits for them before its prompt begins (candidates IC-252).
    const auto ms = [](std::chrono::steady_clock::duration time) { return std::chrono::duration<double, std::milli>(time).count(); };
    char took[96];
    std::snprintf(took, sizeof(took), "%.1f ms for %u MiB, behind %.1f ms for the device", ms(std::chrono::steady_clock::now() - idle),
                  static_cast<unsigned>(added >> 20), ms(idle - began));
    report_("KV pool grew to " + std::to_string(target) + " pages (" + std::to_string(mapped_bytes() >> 20) +
                " MiB); expert cache " + std::to_string(before) + " -> " + std::to_string(frames.frames()) + " frames; " + took,
            DiagnosticLevel::Debug);
    return true;
}

void ElasticKv::drop_idle(DeviceKVPagePool& pool, const IdleCache& cache) const {
    std::uint32_t dropped = 0;
    if (!cache.page_of) {
        for (std::uint32_t budget = pool.backed_pages() - base_pages_;
             budget != 0 && !pool.can_back(base_pages_) && cache.index.evict_backed_device_blocks(1) != 0; --budget) {
            ++dropped;
        }
    } else {
        // Only the cached blocks on the pages the shrink would release (RX-1360): the lowest step the growth grid
        // reaches where every allocated page above it is such a copy. The least recently used copies instead released
        // nothing while one newer copy sat on a high page, and the older ones were lost for it.
        std::vector<std::uint32_t> steps; // from the backed pages down to the base
        for (std::uint32_t step = pool.backed_pages(); step > base_pages_;) {
            step = std::max(base_pages_, step - std::min(step, kGrowPages));
            steps.push_back(step);
        }
        for (auto step = steps.rbegin(); step != steps.rend(); ++step) { // the lowest first
            if (pool.can_back(*step)) { break; }
            const std::uint32_t above = pool.allocated_pages_from(*step);
            if (above == cache.index.device_backed_evictable_blocks_above(*step, cache.page_of) &&
                pool.allocated_pages() - above + pool.reserved_pages() <= *step) {
                dropped = cache.index.evict_backed_device_blocks_above(*step, cache.page_of);
                break;
            }
        }
    }
    report_("idle KV shrink: " + std::to_string(dropped) + " cached blocks with Host copies released; " +
                std::to_string(pool.allocated_pages()) + " of " + std::to_string(pool.backed_pages()) +
                " backed pages in use, " + std::to_string(cache.index.device_evictable_blocks()) +
                " of them cached blocks without Host copies",
            DiagnosticLevel::Debug);
}

void ElasticKv::shrink(DeviceKVPagePool& pool, ElasticFrames& frames, cudaStream_t stream,
                       const std::function<void()>& synchronize, bool idle, const IdleCache* cache) {
    const bool stray = stray_.load();
    if (pool.backed_pages() <= base_pages_ && !stray) { return; }
    if (idle && cache != nullptr && pool.backed_pages() > base_pages_) { drop_idle(pool, *cache); }
    // Down in growth steps, the last one to the base (a pool grown to a capacity off the step grid
    // stops above the base otherwise).
    std::uint32_t target = pool.backed_pages();
    while (target > base_pages_) {
        const std::uint32_t next = std::max(base_pages_, target - std::min(target, kGrowPages));
        if (!pool.can_back(next)) { break; }
        target = next;
    }
    if (!idle) { target = std::min(pool.backed_pages(), target + kGrowPages); }
    if (target == pool.backed_pages() && !stray) { return; }
    const std::uint32_t before = frames.frames();
    synchronize();
    frames.reclaim(
        [&] {
            const std::uint64_t mapped = mapped_bytes();
            pool.set_backed_pages(target);
            const auto need = chunks(target);
            for (std::size_t c = 0; c < need.size(); ++c) {
                if (need[c] == 0 && range_.mapped(c)) { range_.unmap(c); }
            }
            return mapped - mapped_bytes();
        },
        stream);
    grown_.store(target > base_pages_);
    stray_.store(false);
    report_("KV pool shrank to " + std::to_string(target) + " pages; expert cache " + std::to_string(before) + " -> " +
                std::to_string(frames.frames()) + " frames",
            DiagnosticLevel::Debug);
}

bool ElasticKv::idle_due() const noexcept {
    const auto idle = Clock::now().time_since_epoch().count() - busy_ticks_.load();
    return (grown_.load() || stray_.load()) && idle >= std::chrono::duration_cast<Clock::duration>(kIdleShrink).count();
}

} // namespace infernix::runtime::expert_offload
