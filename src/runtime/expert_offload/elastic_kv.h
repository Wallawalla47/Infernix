#pragma once

// Elastic KV of a Program with offloaded experts (Qwen3.5-122B design §11.1; Qwen3.8-Flash-Next
// design §19.3.11): the KV page planes live in a reserved virtual region whose pages
// [0, base_pages) are backed at startup. A request that needs more pages than are free first gets
// what the prefix cache can evict (the Program's part), then the region grows by memory taken from the
// expert frames, and an idle engine gives it back. Without it the whole --max-context x
// --max-concurrency KV would hold VRAM the expert cache could use. The pool's capacity never changes.

#include "core/arena.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/vmm_arena.h"
#include "infernix/types/diagnostics.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace infernix::runtime::expert_offload {

// The mapping unit of a KV region, and its chunks that pages [0, pages) of every page-major plane need (a plane's page
// is its outermost dimension, so its first pages are a prefix of its storage), with the part of the region that is
// always mapped (`fixed`: block tables that live in it).
inline constexpr std::size_t kKvChunkBytes = 2ULL << 20;
[[nodiscard]] std::vector<std::uint8_t> kv_chunks(const DeviceKVPagePoolLayout& layout, std::size_t region_bytes,
                                                  std::uint32_t pages, LayoutRegion fixed = {});
[[nodiscard]] std::uint64_t kv_chunk_bytes(std::span<const std::uint8_t> chunks) noexcept;
// Only the fixed floor can combine adjacent chunks. Elastic growth and a speculative top-up
// must be able to release any new chunk independently.
enum class KvMapping { Individual, FixedFloor };
// Maps (and zeroes) the chunks `need` names that `range` lacks; false when the device has no memory for one.
[[nodiscard]] bool map_kv_chunks(VmmRange& range, std::span<const std::uint8_t> need, cudaStream_t stream,
                                 KvMapping mapping = KvMapping::Individual);

class ElasticKv {
public:
    static constexpr std::uint32_t kGrowPages = 64; // growth unit (4,096 tokens)
    static constexpr std::chrono::seconds kIdleShrink{60};
    using Report = std::function<void(const std::string&, DiagnosticLevel)>;

    // The prefix cache whose idle device blocks an idle shrink may drop (its transfers polled by the caller: a landing
    // Host write pins its blocks). `page_of` maps a block's device id to its physical page; without it the least
    // recently used go first.
    struct IdleCache {
        prefix_cache::PrefixCacheIndex& index;
        prefix_cache::PrefixCacheIndex::PageOf page_of;
    };

    // Reserves the region and maps its base (zeroed on `stream`); throws when the base does not fit. `layout`'s
    // planes are placed in the region, and `fixed` is always mapped. The caller limits its pool with
    // set_backed_pages(base_pages).
    ElasticKv(int device, DeviceKVPagePoolLayout layout, std::size_t region_bytes, std::uint32_t base_pages,
              cudaStream_t stream, Report report, LayoutRegion fixed = {});

    [[nodiscard]] DeviceSpan span() const noexcept { return {range_.base(), region_bytes_}; }
    [[nodiscard]] std::uint32_t base_pages() const noexcept { return base_pages_; }
    [[nodiscard]] std::uint64_t mapped_bytes() const noexcept { return range_.mapped_bytes(); }
    [[nodiscard]] std::uint64_t reserved_bytes() const noexcept { return range_.reserved_bytes(); }

    // Maps (and zeroes) the region's chunks pages [0, pages) need; false when the device has none.
    [[nodiscard]] bool map(std::uint32_t pages, cudaStream_t stream);
    // Raises the pool's backed pages so `need` pages are free, the memory from `frames` (ElasticFrames::fund): to the
    // next growth unit, or where that does not fit to the fewest pages the request needs. `synchronize` ends the device
    // work that may read the frames given up; `return_leases` (optional) gives back frames a prompt borrowed, tried once
    // when the growth is refused. Between calls only.
    [[nodiscard]] bool grow(DeviceKVPagePool& pool, std::uint32_t need, ElasticFrames& frames, cudaStream_t stream,
                            const std::function<void()>& synchronize, const std::function<void()>& return_leases = {});
    // Lowers the backed pages to the free top (not below the base) and returns the memory to the frames. A release's
    // shrink keeps one growth unit above what is in use: the conversation's next turn takes those pages again at once,
    // and giving them back meant a device synchronization and a growth that evicted the experts loaded into them, every
    // turn. The `idle` one goes to the lowest step, and with `cache` first drops its idle device blocks that have Host
    // copies (a later match restores them).
    void shrink(DeviceKVPagePool& pool, ElasticFrames& frames, cudaStream_t stream,
                const std::function<void()>& synchronize, bool idle, const IdleCache* cache = nullptr);

    // The last binding, growth, release or idle shrink. The frames' monitor thread reads idle_due to wake an idle
    // engine for the evicting shrink.
    void busy() noexcept { busy_ticks_.store(Clock::now().time_since_epoch().count()); }
    [[nodiscard]] bool idle_due() const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    [[nodiscard]] std::vector<std::uint8_t> chunks(std::uint32_t pages) const {
        return kv_chunks(layout_, region_bytes_, pages, fixed_);
    }
    [[nodiscard]] bool grow_to(DeviceKVPagePool& pool, std::uint32_t need, std::uint32_t target, ElasticFrames& frames,
                               cudaStream_t stream, const std::function<void()>& synchronize);
    void drop_idle(DeviceKVPagePool& pool, const IdleCache& cache) const;

    DeviceKVPagePoolLayout layout_;
    std::size_t region_bytes_;
    LayoutRegion fixed_;
    std::uint32_t base_pages_;
    VmmRange range_;
    Report report_;
    std::atomic<std::int64_t> busy_ticks_{0};
    std::atomic<bool> grown_{false}; // the pool backs more than its base
    // A growth that stopped part way kept chunks mapped past the backed pages (RX-724): the next shrink, even at the
    // base, unmaps them.
    std::atomic<bool> stray_{false};
};

} // namespace infernix::runtime::expert_offload
