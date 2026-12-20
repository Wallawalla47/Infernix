#pragma once

// Elastic KV of a Program with offloaded experts (Qwen3.5-122B design §11.1; Qwen3.8-Flash-Next
// design §19.3.11): the KV page planes live in a reserved virtual region whose pages
// [0, base_pages) are backed at startup. A request that needs more pages than are free first gets
// what the prefix cache can evict (the Program's part), then the region grows by memory taken from the
// expert frames, and an idle engine gives it back. Without it the whole --max-context x
// --max-concurrency KV would hold VRAM the expert cache could use. The pool's capacity never changes.

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/vmm_arena.h"
#include "infernix/types.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace infernix::runtime::expert_offload {

class ElasticKv {
public:
    static constexpr std::size_t kChunkBytes  = 2ULL << 20; // mapping unit
    static constexpr std::uint32_t kGrowPages = 64;         // growth unit (4,096 tokens)
    static constexpr std::chrono::seconds kIdleShrink{60};
    using Report = std::function<void(const std::string&, DiagnosticLevel)>;

    // Device bytes pages [0, pages) of `layout` take in whole chunks of a region of `region_bytes`.
    [[nodiscard]] static std::uint64_t backed_bytes(const DeviceKVPagePoolLayout& layout, std::size_t region_bytes,
                                                    std::uint32_t pages);

    // Reserves the region and maps its base (zeroed on `stream`); throws when the base does not fit. `layout`'s
    // planes are placed in the region. The caller limits its pool with set_backed_pages(base_pages).
    ElasticKv(int device, DeviceKVPagePoolLayout layout, std::size_t region_bytes, std::uint32_t base_pages,
              cudaStream_t stream, Report report);

    [[nodiscard]] DeviceSpan span() const noexcept { return {range_.base(), region_bytes_}; }
    [[nodiscard]] std::uint32_t base_pages() const noexcept { return base_pages_; }
    [[nodiscard]] std::uint64_t mapped_bytes() const noexcept { return range_.mapped_bytes(); }
    [[nodiscard]] std::uint64_t reserved_bytes() const noexcept { return range_.reserved_bytes(); }

    // Maps (and zeroes) the region's chunks pages [0, pages) need; false when the device has none.
    [[nodiscard]] bool map(std::uint32_t pages, cudaStream_t stream);
    // Raises the pool's backed pages so `need` pages are free, taking the memory from `frames`. `synchronize` ends the
    // device work that may read the frames given up; `return_leases` (optional) gives back frames a prompt borrowed,
    // tried once when they stand in the way. Between calls only.
    [[nodiscard]] bool grow(DeviceKVPagePool& pool, std::uint32_t need, ElasticFrames& frames, cudaStream_t stream,
                            const std::function<void()>& synchronize, const std::function<void()>& return_leases = {});
    // Lowers the backed pages to the free top (not below the base) and returns the memory to the frames. With `evict`
    // (its transfers polled by the caller) the cache's idle device blocks that have host copies go first; a later
    // match restores them.
    void shrink(DeviceKVPagePool& pool, ElasticFrames& frames, cudaStream_t stream,
                const std::function<void()>& synchronize, prefix_cache::PrefixCacheIndex* evict);

    // The last binding, growth, release or idle shrink. The frames' monitor thread reads idle_due to wake an idle
    // engine for the evicting shrink.
    void busy() noexcept { busy_ticks_.store(Clock::now().time_since_epoch().count()); }
    [[nodiscard]] bool idle_due() const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    DeviceKVPagePoolLayout layout_;
    std::size_t region_bytes_;
    std::uint32_t base_pages_;
    VmmRange range_;
    Report report_;
    std::atomic<std::int64_t> busy_ticks_{0};
    std::atomic<bool> grown_{false}; // the pool backs more than its base
};

} // namespace infernix::runtime::expert_offload
