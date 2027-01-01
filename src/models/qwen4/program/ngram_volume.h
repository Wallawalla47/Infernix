#pragma once

// The PLE n-gram table volume written by the converter (docs/maintainer/qwen3_8-flash-next-design.md
// §12.2): a 4 KiB header, then rows of `row_bytes` FP8 codes, `rows_per_block` per 4 KiB block,
// never straddling a block. Rows are read with unbuffered I/O so the 52 GB table never fills the
// page cache. A direct-mapped host cache keeps recently read rows; one call's missing rows are read
// once per distinct block, up to 64 blocks in flight through a fixed ring, so their NVMe latency
// overlaps and the memory stays bounded. A call with many distinct blocks (a prefill chunk: tens of
// thousands) splits them over kReadThreads threads with a kParallelInFlight-block ring each: one
// thread submitting overlapped reads reaches ~220K reads/s on an Optane P5800X, eight threads at
// depth 16 ~880K (fn/probes/ioring_bench.cpp; the volume must not be mapped, design §19.3.8 F9).

#include "core/host_memory.h"
#include "core/read_only_file.h"
#include "models/qwen4/config.h"
#include "models/qwen4/program/miss_order.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace infernix::models::qwen4 {

// The whole table read into RAM, begun before the volume that serves it exists, so it is read beside the weights and not after
// them (IC-94): host memory kept in RAM for the CPU (ResidentHostBuffer: locked in the working set, not page-locked for the
// device, since only read_rows' CPU copies read it, so it stays outside Windows' limit on page-locked memory), filled with large
// unbuffered reads on a thread of its own.
class NgramTableRead {
public:
    NgramTableRead(std::filesystem::path path, const NgramTableConfig& table);
    ~NgramTableRead(); // a read still running ends within a piece (256 MiB)
    NgramTableRead(const NgramTableRead&)            = delete;
    NgramTableRead& operator=(const NgramTableRead&) = delete;

    struct Table {
        std::unique_ptr<ResidentHostBuffer> rows;
        NgramTableConfig validated;
        std::filesystem::path source;
        double seconds = 0.0; // the read, its memory included
        double waited  = 0.0; // of them, what take() waited
    };
    // Waits for the table; throws the read's error. Once.
    [[nodiscard]] Table take();

private:
    void run();

    std::filesystem::path path_;
    NgramTableConfig table_;
    Table read_;
    std::exception_ptr failure_;
    std::atomic<bool> stop_{false};
    std::thread thread_; // the last member: it uses the others
};

class NgramVolume {
public:
    // Validates the header against the artifact's table geometry and volume id. With `resident`, every
    // read_rows call is served from the table it reads into RAM (taken here); the row cache is not allocated.
    NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table, NgramTableRead* resident = nullptr);

    // Host bytes a resident table takes: its blocks (the 4 KiB padding included).
    [[nodiscard]] static std::uint64_t resident_bytes(const NgramTableConfig& table) noexcept {
        return table.blocks * table.block_bytes;
    }
    [[nodiscard]] bool resident() const noexcept { return resident_ != nullptr; }
    // Empty when a resident table is locked in RAM; otherwise the OS's reason (it still serves rows, but
    // Windows may page it out under memory pressure).
    [[nodiscard]] std::string resident_lock_failure() const { return resident_ ? resident_->lock_failure() : std::string(); }
    // How long a resident table's read took, and how much of it the start waited for.
    [[nodiscard]] double resident_read_seconds() const noexcept { return resident_seconds_; }
    [[nodiscard]] double resident_waited_seconds() const noexcept { return resident_waited_; }

    [[nodiscard]] const NgramTableConfig& table() const noexcept { return table_; }

    // Copies each row's codes to out[i * row_bytes, (i + 1) * row_bytes).
    void read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out) const;

    // Whether every row is in the host cache, so read_rows would read nothing from the volume.
    [[nodiscard]] bool cached(std::span<const std::uint32_t> rows) const noexcept;

    // Times up to `reads` unbuffered reads of random blocks the way a prompt chunk's misses are read
    // (kReadThreads threads, kParallelInFlight blocks in flight each), for a startup warning about a
    // drive too slow to serve the table. A read at a time measures latency instead, which the engine
    // never waits on alone: a Samsung 990 PRO read 12,300 a second that way and 1.11M this way, as fast
    // as an Optane P5800X in prefill (design §19.3.8 F9). Rounds double from kReadThreads *
    // kParallelInFlight reads; it stops after the round that reaches `max_seconds`, touches neither
    // the row cache nor the counters, and reads nothing for a resident table.
    struct ReadProbe {
        std::size_t reads = 0;
        double seconds    = 0.0;
        [[nodiscard]] double reads_per_second() const noexcept { return seconds > 0.0 ? static_cast<double>(reads) / seconds : 0.0; }
    };
    [[nodiscard]] ReadProbe probe_reads(std::size_t reads = 16384, double max_seconds = 2.0) const;
    // Distinct blocks a token of new prompt text reads (design §19.3.8 F9: 1.27M for 128K tokens).
    static constexpr double kReadsPerPromptToken = 10.0;
    // Seconds `tokens` tokens of new prompt text spend reading at a probed rate; infinite without one.
    [[nodiscard]] static constexpr double prompt_read_seconds(double tokens, double reads_per_second) noexcept {
        return reads_per_second > 0.0 ? tokens * kReadsPerPromptToken / reads_per_second
                                      : std::numeric_limits<double>::infinity();
    }
    static constexpr std::size_t kReadThreads      = 8;  // threads of a large call
    static constexpr std::size_t kParallelInFlight = 16; // blocks in flight per thread of a large call

    // Row traffic since the volume was opened: rows requested, rows served by the host cache, 4 KiB
    // blocks read from the volume, and the wall time of the calls' volume reads.
    struct Counters {
        std::uint64_t rows = 0, hits = 0, reads = 0, read_ns = 0;
    };
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

    // Bytes of the host row cache a volume of this geometry allocates.
    [[nodiscard]] static std::uint64_t cache_bytes(const NgramTableConfig& table) noexcept {
        return (std::uint64_t{1} << kCacheBits) * table.row_bytes;
    }
    // The table's rows in RAM: every row of a resident table, else the row cache's filled slots (a slot, once filled,
    // stays filled). Any thread may read it while another reads rows.
    [[nodiscard]] std::uint64_t rows_in_ram() const noexcept {
        return resident_ ? table_.rows : cached_rows_.load(std::memory_order_relaxed);
    }

private:
    static constexpr unsigned kCacheBits  = 20; // 2^20 rows, ~170 MB with 160-byte rows
    static constexpr std::size_t kInFlight         = 64;  // blocks read at once (one thread)
    static constexpr std::size_t kParallelBlocks = 512; // distinct blocks that make a call large

    // The direct-mapped cache slot of a row.
    static std::size_t slot_of(std::uint32_t row) noexcept {
        return static_cast<std::size_t>((row * 2654435761U) >> (32U - kCacheBits));
    }
    // The kReadThreads rings of kParallelInFlight blocks a large call reads into (allocated on first use).
    std::byte* parallel_rings() const;
    // Reads the blocks at `offsets` on kReadThreads threads, each a contiguous range into its own ring;
    // consume(i, block) runs on the thread that read block i.
    void read_parallel(std::span<const std::uint64_t> offsets,
                       const std::function<void(std::size_t, std::span<const std::byte>)>& consume) const;

    ReadOnlyFile file_;
    NgramTableConfig table_;
    std::unique_ptr<ResidentHostBuffer> resident_; // the whole table's blocks (RAM mode)
    double resident_seconds_ = 0.0, resident_waited_ = 0.0;
    mutable std::vector<std::byte> ring_storage_; // kInFlight blocks, 4 KiB-aligned at ring_
    mutable std::byte* ring_ = nullptr;
    mutable std::vector<std::byte> parallel_storage_; // kReadThreads rings of kParallelInFlight blocks
    mutable std::byte* parallel_ring_ = nullptr;
    mutable std::vector<std::uint32_t> tags_; // row id per cache slot, UINT32_MAX when empty
    // Row codes per slot, 1 to 2 GB: zero pages that the OS commits as rows arrive, not written at the start.
    struct Freed {
        void operator()(std::byte* p) const noexcept { std::free(p); }
    };
    std::unique_ptr<std::byte[], Freed> cache_;
    mutable std::atomic<std::uint64_t> cached_rows_{0}; // slots of tags_ that hold a row
    // Records `row` in `slot` (the cache's one writer: read_rows).
    void fill_slot(std::size_t slot, std::uint32_t row) const noexcept {
        if (tags_[slot] == 0xFFFFFFFFU) { cached_rows_.fetch_add(1, std::memory_order_relaxed); }
        tags_[slot] = row;
    }
    // One call's misses as (block << 32 | output index), sorted so each block's rows are adjacent;
    // the distinct blocks' offsets and where each block's misses begin.
    mutable std::vector<std::uint64_t> misses_;
    mutable MissOrder miss_order_; // the large-list sort of misses_ (radix passes on the block; bounded reusable scratch)
    mutable std::vector<std::uint64_t> offsets_;
    mutable std::vector<std::size_t> first_miss_;
    mutable Counters counters_;
};

// The volume beside the artifact: `<artifact>.ngram`.
[[nodiscard]] std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact);

// The table a volume holds for this model, from its header: the artifact's own table when the volume
// is its own (its format and volume id), else the volume's table, in any of the four formats (the
// header's format tag, or for a volume written before the tag, its row size), which any
// Qwen3.8-Flash-Next artifact of this geometry accepts in place of its own. Such an FP8 volume needs its
// per-tensor scale (NgramTableConfig::fp8_scale): the BF16 word after the header's fixed fields, which
// volumes written since record, or for a volume published before, the scale known for its volume id;
// an NVFP4 volume its FP32 multiplier (NgramTableConfig::nvfp4_scale), which its header records.
// Throws std::runtime_error for another geometry, an unknown row size or format, or an FP8 or NVFP4
// volume whose scale is unknown.
[[nodiscard]] NgramTableConfig resolve_ngram_volume(const std::filesystem::path& path, const PleConfig& ple);

// The same for the implicit `<artifact>.ngram` sidecar (default_ngram_volume), which must be the artifact's own table:
// its format and volume id, whose geometry the artifact states. Another table there is refused, naming --ngram-volume,
// the explicit way to use one in its place (candidates RX-329).
[[nodiscard]] NgramTableConfig resolve_default_ngram_volume(const std::filesystem::path& path, const PleConfig& ple);

} // namespace infernix::models::qwen4
