#pragma once

#include "infernix/types/diagnostics.h"
#include "core/direct_scratch_file.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/ssd_stats.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernix::runtime::prefix_cache {

class SsdTier;
[[nodiscard]] SsdTierStats ssd_tier_stats(const SsdTier* tier, const PrefixIndexStats& index, std::size_t slab_bytes,
                                          std::uint32_t slabs) noexcept;

// The prefix cache's SSD tier (docs/maintainer/hybrid-prefix-cache-spec.md §5.7), shared by every
// model binding: it owns the scratch file and moves the bytes of the index's SSD jobs between Host
// slabs and the file. The index decides what moves; this class decides when to write back, starts
// promotions for the sources the bindings choose, and applies landed transfers on the Engine worker
// (the index's only mutator). Transfers run on the file's own I/O threads, reads ahead of writes.
//
// Write-back runs while the Host tier's lossless room (PrefixCacheIndex::host_lossless_slabs) is
// below three quarters of it: at most a quarter of the Host tier holds content the SSD does not, so
// a burst that takes most of the tier at once (one prefill unit's captures and blocks, a promotion)
// displaces written copies rather than losing anything.
//
// With the codec, an image is written as a stream of fp32_row_codec payloads (one per kept image
// slab) when that takes fewer SSD slabs: a worker thread encodes it into a staging buffer before the
// write is issued. While write-back has slack (lossless room at least half its target) one packed
// write runs at a time and nothing beside it; under pressure images go raw, beside a packed write in
// flight, so write-back keeps the raw pace. A packed promotion reads the stream into a staging buffer
// and decodes it into the Host image slabs on the codec workers.
//
// With a kept file (the prefix cache file's companion, §5.5) the SSD content outlives the process: the
// tier records each slab's content hash as it writes it (on the I/O threads), the cache's save names
// the slabs it keeps with those hashes, and a restart reopens the file. A slab named by the previous
// run (expect) is checked against its hash the first time a promotion reads it: one a crashed process
// overwrote after the save fails the promotion like a failed read, so it is never used.
// The read rate the tier is priced with after a read at `sample` bytes per second. `measured`: the estimate so far (0: none),
// `assumed`: the cost model's rate until then. A first read faster than assumed is taken as it is; else a quarter of each new
// one, so that one slow read (a drive that had to wake up, a backup beside it) moves it little: a tier priced too slow is
// never chosen, and nothing would measure it again. Slower than kSsdFloorBytesPerSecond counts as that, for the same reason.
inline constexpr double kSsdFloorBytesPerSecond = 0.2e9;
[[nodiscard]] inline double blend_ssd_rate(double measured, double assumed, double sample) noexcept {
    const double rate = sample > kSsdFloorBytesPerSecond ? sample : kSsdFloorBytesPerSecond;
    if (!(measured > 0.0) && rate >= assumed) { return rate; }
    return 0.75 * (measured > 0.0 ? measured : assumed) + 0.25 * rate;
}

class SsdTier {
public:
    struct Counters {
        std::uint64_t write_bytes        = 0;
        std::uint64_t read_bytes         = 0;
        std::uint64_t image_writes       = 0;
        std::uint64_t block_writes       = 0;
        std::uint64_t image_reads        = 0;
        std::uint64_t block_reads        = 0;
        std::uint64_t promotions         = 0; // promotions that landed
        std::uint64_t write_failures     = 0;
        std::uint64_t read_failures      = 0;
        std::uint64_t packed_images      = 0; // images written as codec streams
        std::uint64_t packed_saved_bytes = 0; // SSD bytes those streams saved
        std::uint64_t policy_nanoseconds = 0; // spent choosing write-backs (start_write_backs)
        std::uint64_t kept_slab_mismatches = 0; // slabs of the previous run whose bytes no longer matched
        std::uint64_t promotions_waiting_for_room = 0; // promotions told to wait for a write-back to land
        double read_bytes_per_second     = 0.0; // the promotions' measured rate (blend_ssd_rate)
        double write_bytes_per_second    = 0.0; // the last write-back's
    };

    enum class Promotion : std::uint8_t {
        Ready,       // nothing of the source is only on the SSD
        Pending,     // reads are in flight, or the Host tier has no room only while write-backs are in flight
                     // (their entries are pinned until they land, then clean): quote it again once poll
                     // reports a landing
        Unavailable, // the Host tier cannot take it now, and no write-back would change that; or a failed read
                     // dropped the source (it is gone from the index)
    };

    // `host_slab(id)` is the address of Host slab `id` (4 KiB-aligned); a slab under a transfer stays
    // put because the index keeps its entry pinned. Creates the scratch file in `directory` (or opens
    // `kept_file`, kept across restarts), and with a positive `write_bytes_per_hour` keeps the write
    // budget's level there (SsdWriteBudget). `codec` packs images (fp32_row_codec) when that saves SSD
    // slabs.
    SsdTier(const std::filesystem::path& directory, std::uint32_t slabs, std::size_t slab_bytes,
            std::function<std::byte*(std::uint32_t)> host_slab, std::uint64_t write_bytes_per_hour = 0,
            bool codec = false, const std::filesystem::path& kept_file = {});
    ~SsdTier(); // waits for the transfers and the codec work in flight

    SsdTier(const SsdTier&)            = delete;
    SsdTier& operator=(const SsdTier&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_.path(); }
    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept { return file_.bytes(); }
    // A kept file: its slabs outlive the process, and kept_content says whether this start found the
    // previous run's (an existing file of this size).
    [[nodiscard]] bool kept() const noexcept { return kept_; }
    [[nodiscard]] bool kept_content() const noexcept { return file_.kept_content(); }
    // The content hash of SSD slab `slab` as last written, or as the previous run saved it (kept file
    // only; 0 for a slab never written).
    [[nodiscard]] std::uint64_t slab_hash(std::uint32_t slab) const noexcept {
        return slab < slab_hash_.size() ? slab_hash_[slab] : 0U;
    }
    // A slab the previous run saved with `hash` (restore): its first promotion checks the bytes.
    void expect(std::uint32_t slab, std::uint64_t hash);
    // Makes the written slabs durable before a save names them: the tier must be drained (no transfer
    // in flight). Throws std::system_error when the drive refuses.
    void flush();
    // Kept file: the manifest (the prefix cache file) names the SSD copies this tier holds. Each landed write-back
    // makes a copy durable the manifest does not name yet, so it moves the revision; a save snapshots the revision
    // after the tier is drained and commits the one it wrote. Raw write bytes are not the measure: only landed
    // content counts, and a periodic save coalesces any number of them.
    [[nodiscard]] std::uint64_t manifest_revision() const noexcept { return manifest_revision_; }
    [[nodiscard]] bool manifest_dirty() const noexcept { return kept_ && manifest_revision_ != manifest_committed_; }
    void manifest_committed(std::uint64_t revision) noexcept { manifest_committed_ = revision; }
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }
    // The write budget (absent: every candidate is written).
    [[nodiscard]] const std::optional<SsdWriteBudget>& budget() const noexcept { return budget_; }
    // Why the last refused transfer was refused (empty: none).
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

    // Called on an I/O or codec thread after each finished transfer batch or codec job (the Engine's
    // maintenance waker).
    void set_waker(std::function<void()> waker);
    // Hears when the drive refuses the write-backs and when it takes them again.
    using Report = std::function<void(DiagnosticLevel, const std::string&)>;
    void set_report(Report report) { report_ = std::move(report); }

    // Applies every landed transfer to `index`, then starts write-backs while the Host tier's
    // lossless room is below its target. Returns whether a promotion landed (or failed) since the
    // last call: a request waiting for it can be quoted again.
    bool poll(PrefixCacheIndex& index);
    // Applies every landed transfer, starting nothing (for polls inside an admission); the landings
    // are still reported by the next poll.
    void settle(PrefixCacheIndex& index) { apply(index); }
    // Starts reading the parts of `snapshot` only on the SSD into the Host tier.
    [[nodiscard]] Promotion promote(PrefixCacheIndex& index, SnapshotRef snapshot);
    [[nodiscard]] bool promoting() const noexcept { return promotions_in_flight_ != 0; }
    // Whether poll would start a write-back now (the idle Engine runs its maintenance for it): the Host
    // tier's lossless room was below target with a write slot free when the tier last applied
    // transfers, and the time of the next attempt has come. Lock-free: the Engine reads it outside its
    // execution lock.
    [[nodiscard]] bool write_back_due() const noexcept {
        return wanted_.load(std::memory_order_relaxed) &&
               std::chrono::steady_clock::now().time_since_epoch().count() >= retry_at_.load(std::memory_order_relaxed);
    }
    // While write-back is wanted (as above, whatever the time): when poll next tries, which is in the
    // past when it is due now. Absent when nothing is wanted. A refused attempt (no candidate could be
    // written yet: its Host copies were still landing, or the SSD had no room) is tried again 100 ms
    // later, doubling up to 2 s while the index publishes nothing new, so the idle Engine waits until
    // this time instead of for a wake that may never come. Lock-free, like write_back_due.
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> write_back_retry_at() const noexcept {
        if (!wanted_.load(std::memory_order_relaxed)) { return std::nullopt; }
        return std::chrono::steady_clock::time_point{
            std::chrono::steady_clock::duration{retry_at_.load(std::memory_order_relaxed)}};
    }
    [[nodiscard]] bool busy() const noexcept { return !jobs_.empty(); }
    // Waits for every transfer and codec job in flight and applies it, starting nothing new (before a
    // Host tier resize, a save or the cache's teardown).
    void drain(PrefixCacheIndex& index);
    // Waits for the work in flight and forgets it: the index is being rebuilt empty.
    void abandon() noexcept;

private:
    class Workers;
    struct AlignedFree {
        void operator()(std::byte* p) const noexcept;
    };
    using Staging = std::unique_ptr<std::byte, AlignedFree>;
    enum class Phase : std::uint8_t { Io, Encoding, Decoding };
    struct Job {
        bool promotion = false;
        SsdJob job;
        std::uint64_t host_slabs = 0;
        Phase phase              = Phase::Io;
        Staging staging;              // the codec stream (packed images)
        std::size_t stream_bytes = 0; // its encoded length
        // A write-back's bytes taken from the write budget at admission and not yet settled (issue_write settles
        // them to the bytes it writes; a job that ends unwritten gives them back).
        std::uint64_t budget_taken = 0;
        // A packed image's SSD bytes saved against the kept image, counted once the write completes.
        std::uint64_t packed_saved_bytes = 0;
        // Codec-thread tasks of a promotion still running: its decode parts and the zero fill of the image
        // slabs its SSD copy leaves out. It lands once its reads are done (`read_done`) and none is left.
        std::atomic<std::uint32_t> parts{0};
        std::atomic<bool> failed{false};
        bool read_done = false;   // Engine thread
        bool zero_posted = false; // the zero fill runs on a codec thread (else land_promotion does it)
        // Kept file: each transferred SSD slab and its content hash (the I/O threads fill `hashes`).
        std::vector<std::uint32_t> hash_slabs;
        std::vector<std::uint64_t> hashes;
    };

    void apply(PrefixCacheIndex& index);
    void apply_codec(PrefixCacheIndex& index);
    void land_promotion(PrefixCacheIndex& index, Job& job, bool ok);
    void issue_write(PrefixCacheIndex& index, std::uint64_t tag, Job& job);
    void start_decode(std::uint64_t tag, Job& job);
    void start_write_backs(PrefixCacheIndex& index);
    [[nodiscard]] std::uint64_t write_back_target(const PrefixCacheIndex& index) const noexcept;
    // `count_budget` false: whether a write would be wanted but for the write budget.
    [[nodiscard]] bool compute_wanted(const PrefixCacheIndex& index, bool count_budget) const noexcept;
    // When the blocked budget has refilled to the level that lets a write through (now when it has).
    [[nodiscard]] std::chrono::steady_clock::time_point budget_ready_at(const PrefixCacheIndex& index) const noexcept;
    // Publishes compute_wanted and the next attempt's time for write_back_due / write_back_retry_at.
    void publish_due(const PrefixCacheIndex& index) noexcept;
    // A promotion's reads have finished (`ok`): it lands now, or once its codec-thread tasks have.
    void reads_finished(PrefixCacheIndex& index, std::uint64_t tag, Job& job, bool ok);
    [[nodiscard]] bool budget_still_blocked(const PrefixCacheIndex& index) const noexcept;
    // Gives back a job's unsettled budget bytes (a write that ends unwritten).
    void release_budget(Job& job) noexcept;
    [[nodiscard]] DirectScratchFile::Batch batch(std::uint64_t tag, DirectScratchFile::Op op, Job& job) const;
    // A promotion's reads against the hashes the previous run saved; false when a slab differs.
    [[nodiscard]] bool verify_kept(const Job& job);
    void record_written(const Job& job);
    // A write-back left flight (landed, failed or refused): its accounting, and a waiting promotion's re-quote.
    void write_finished(const Job& job) noexcept;
    [[nodiscard]] Staging take_staging();
    void give_staging(Staging staging) noexcept;
    void codec_done(std::uint64_t tag);

    std::atomic<bool> wanted_{false};
    std::atomic<std::chrono::steady_clock::rep> retry_at_{0}; // next_write_attempt_, as its count since the epoch
    // Before the file: the budget owns the directory's budget state (one owner a file, RX-419), so a second tier on
    // the directory is refused before it reserves any disk, and the file is released before the budget (RX-1219).
    std::optional<SsdWriteBudget> budget_;
    DirectScratchFile file_;
    std::size_t slab_bytes_ = 0;
    // Kept file: every slab's content hash, and the slabs of the previous run not read back since.
    bool kept_ = false;
    std::vector<std::uint64_t> slab_hash_;
    std::uint64_t manifest_revision_  = 0;
    std::uint64_t manifest_committed_ = 0;
    std::vector<std::uint8_t> unverified_;
    std::uint32_t unverified_count_ = 0;
    std::function<std::byte*(std::uint32_t)> host_slab_;
    std::unordered_map<std::uint64_t, std::unique_ptr<Job>> jobs_;
    std::uint64_t next_tag_              = 1;
    std::uint32_t promotions_in_flight_  = 0;
    std::uint32_t writes_in_flight_      = 0;
    std::uint64_t write_slabs_in_flight_ = 0;
    bool promotion_landed_               = false;
    // A promotion found no room while write-backs pinned Host entries: the next write landing counts as a
    // landing for poll, so the waiting request is quoted again.
    bool room_wanted_                    = false;
    std::chrono::steady_clock::time_point next_write_attempt_{};
    // The wait after a refused attempt, and the index's snapshot epoch at the last refusal (the wait doubles
    // only while nothing new was published).
    std::chrono::milliseconds write_retry_{0};
    bool refused_               = false;
    std::uint64_t refused_epoch_ = 0;
    std::vector<DirectScratchFile::Completion> completions_;
    Counters counters_;
    // Failed writes since the last one that landed: the stop rule's count (DR-864); counters_ keeps the total.
    std::uint64_t consecutive_write_failures_ = 0;
    // Past the stop rule's count nothing is written until this time; then the drive is tried again.
    std::chrono::steady_clock::time_point writes_resume_at_{};
    bool pause_reported_ = false;
    Report report_;
    [[nodiscard]] bool writes_paused() const noexcept;
    void write_failed() noexcept;
    void write_landed() noexcept;
    std::string last_error_;
    // Records a failure's text in last_error_ without throwing (a failed copy leaves it empty): every failure path
    // settles its job whatever memory is left.
    void note_error(const std::exception& error) noexcept;
    std::chrono::steady_clock::time_point last_budget_save_{};
    // A scan the budget declined entirely: not repeated before a snapshot is published (the index's
    // epoch moves) or the budget allows another image's bytes.
    bool budget_blocked_                = false;
    std::uint64_t blocked_epoch_        = 0;
    std::uint64_t blocked_available_    = 0;
    std::uint64_t blocked_retry_bytes_  = 0;
    // The codec: its workers, staging buffers (each holds a packed image's stream), whether a packed
    // write is in flight, and the jobs whose codec work finished (filled by the workers).
    std::unique_ptr<Workers> workers_;
    std::size_t staging_bytes_ = 0;
    std::vector<Staging> spare_staging_;
    bool packed_write_busy_ = false;
    std::mutex codec_mutex_;
    std::vector<std::uint64_t> codec_finished_;
    std::mutex waker_mutex_; // waker_ and its calls (codec threads)
    std::function<void()> waker_;
};

namespace testing {
// The next `count` posts to any SSD tier's codec workers throw std::bad_alloc, as a full heap would: an encode not
// posted writes the image raw, a zeroing not posted leaves the landing to fill the slabs.
void refuse_ssd_codec_posts(std::uint32_t count) noexcept;
// The pause of a tier whose writes fail, in milliseconds (0: the tier's own).
void set_ssd_write_pause(std::uint32_t milliseconds) noexcept;
// The next `refused` SSD write submissions of any tier throw (as a file that refuses the transfer), and the next
// `failed` write completions report a failed I/O.
void fail_ssd_writes(std::uint32_t refused, std::uint32_t failed) noexcept;
} // namespace testing

} // namespace infernix::runtime::prefix_cache
