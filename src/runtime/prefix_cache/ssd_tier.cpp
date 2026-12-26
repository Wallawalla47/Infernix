#include "runtime/prefix_cache/ssd_tier.h"

#include "runtime/prefix_cache/fp32_row_codec.h"
#include "core/scoped_threads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace infernix::runtime::prefix_cache {
namespace {

// Two write-backs at once keep the drive busy without a long queue a promotion could find ahead of
// it (the file issues no write while a read waits, but the writes already issued finish first).
constexpr std::uint32_t kWriteJobs = 2;
// After a refused write-back (nothing qualified, or no room) the idle Engine tries another this much later
// (write_back_retry_at; polls between rounds try every time; a landed transfer resets it): a candidate is
// often refused only because its Host copies are still landing, which wakes nobody. While the index
// publishes nothing new the wait doubles up to kWriteRetryMax, so an idle Engine whose candidates stay
// refused scans once in two seconds, not ten times a second.
constexpr std::chrono::milliseconds kWriteRetry{100};
constexpr std::chrono::milliseconds kWriteRetryMax{2000};
// After this many failed writes in a row the tier stops writing for kWritePause (reads go on), says so once, and then tries
// again: three failures take milliseconds, a drive that wakes up or a loose cable longer. A write that lands resets the run
// (DR-864): transient failures spread over a long session never add up to a stop; Counters::write_failures keeps
// the total.
constexpr std::uint64_t kWriteFailureLimit = 3;
constexpr std::chrono::minutes kWritePause{5};
// Consecutive slabs join one I/O up to this size: several in flight reach a drive's sequential rate.
constexpr std::size_t kMaxIoBytes = 8U << 20U;
// Only batches this large measure a rate (smaller ones measure latency).
constexpr std::uint64_t kRateBatchBytes = 16U << 20U;
// The write budget's level, kept across restarts beside the scratch files, saved this often.
constexpr const char* kBudgetFile = "infernix-ssd-write-budget.txt";
constexpr std::chrono::seconds kBudgetSaveInterval{60};
// Staging buffers kept for reuse (a fresh one costs its first-touch page faults on the read path).
constexpr std::size_t kSpareStaging = 1;

std::atomic<std::uint32_t> g_refused_codec_posts{0}; // testing::refuse_ssd_codec_posts
std::atomic<std::uint32_t> g_refused_writes{0};      // testing::fail_ssd_writes
std::atomic<std::uint32_t> g_failed_writes{0};
std::atomic<std::uint32_t> g_write_pause_ms{0}; // testing::set_ssd_write_pause

// Takes one of an injected count, if any is left.
bool take_injected(std::atomic<std::uint32_t>& count) noexcept {
    std::uint32_t left = count.load();
    while (left != 0 && !count.compare_exchange_weak(left, left - 1U)) {}
    return left != 0;
}

} // namespace

void testing::refuse_ssd_codec_posts(std::uint32_t count) noexcept { g_refused_codec_posts.store(count); }
void testing::set_ssd_write_pause(std::uint32_t milliseconds) noexcept { g_write_pause_ms.store(milliseconds); }

void testing::fail_ssd_writes(std::uint32_t refused, std::uint32_t failed) noexcept {
    g_refused_writes.store(refused);
    g_failed_writes.store(failed);
}

// The codec's worker threads: a FIFO of tasks, and a wait for all of them.
class SsdTier::Workers {
public:
    // A thread that fails to start stops and joins the ones started (ScopedThreads), while the queue and the condition
    // variables they wait on live.
    explicit Workers(unsigned count) {
        threads_.reserve(count);
        for (unsigned i = 0; i < count; ++i) { threads_.start([this] { run(); }); }
    }
    ~Workers() { threads_.join(); }
    Workers(const Workers&)            = delete;
    Workers& operator=(const Workers&) = delete;

    [[nodiscard]] unsigned count() const noexcept { return static_cast<unsigned>(threads_.size()); }
    void post(std::function<void()> task) {
        for (std::uint32_t left = g_refused_codec_posts.load(); left != 0;) {
            if (g_refused_codec_posts.compare_exchange_weak(left, left - 1)) { throw std::bad_alloc(); }
        }
        {
            std::lock_guard lock(mutex_);
            tasks_.push_back(std::move(task));
        }
        wake_.notify_one();
    }
    void wait_idle() {
        std::unique_lock lock(mutex_);
        idle_.wait(lock, [&] { return tasks_.empty() && running_ == 0; });
    }

private:
    void run() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
                if (tasks_.empty()) { return; }
                task = std::move(tasks_.front());
                tasks_.pop_front();
                ++running_;
            }
            task();
            {
                std::lock_guard lock(mutex_);
                --running_;
                if (tasks_.empty() && running_ == 0) { idle_.notify_all(); }
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_, idle_;
    std::deque<std::function<void()>> tasks_;
    unsigned running_ = 0;
    bool stop_        = false;
    ScopedThreads threads_{[this] { // last: destroyed first, after it has stopped and joined them
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
    }};
};

void SsdTier::AlignedFree::operator()(std::byte* p) const noexcept {
    ::operator delete(p, std::align_val_t{DirectScratchFile::kAlignment});
}

SsdTierStats ssd_tier_stats(const SsdTier* tier, const PrefixIndexStats& index, std::size_t slab_bytes,
                            std::uint32_t slabs) noexcept {
    SsdTierStats out;
    if (tier == nullptr) { return out; }
    const SsdTier::Counters& counters = tier->counters();
    out.capacity_bytes       = static_cast<std::uint64_t>(slabs) * slab_bytes;
    out.used_bytes           = static_cast<std::uint64_t>(slabs - std::min(slabs, index.ssd_free_slabs)) * slab_bytes;
    out.ssd_only_snapshots   = index.ssd_only_snapshots;
    out.write_bytes          = counters.write_bytes;
    out.read_bytes           = counters.read_bytes;
    out.image_writes         = counters.image_writes;
    out.block_writes         = counters.block_writes;
    out.promotions           = counters.promotions;
    out.promotion_room_waits = counters.promotions_waiting_for_room;
    out.host_image_demotions = index.host_image_demotions;
    out.host_block_demotions = index.host_block_demotions;
    out.snapshot_evictions   = index.ssd_snapshot_evictions;
    out.backup_drops         = index.ssd_backup_drops;
    out.dead_reclaims        = index.ssd_dead_reclaims;
    out.write_failures       = counters.write_failures;
    out.read_failures        = counters.read_failures;
    out.read_bytes_per_second = counters.read_bytes_per_second;
    out.slab_bytes            = slab_bytes;
    if (tier->budget()) {
        out.budget_bytes_per_hour  = tier->budget()->bytes_per_hour();
        out.budget_available_bytes = tier->budget()->available_bytes(SsdWriteBudget::Clock::now());
    }
    out.declined_snapshots = index.ssd_declined_snapshots;
    out.packed_images      = counters.packed_images;
    out.packed_saved_bytes = counters.packed_saved_bytes;
    out.policy_nanoseconds = counters.policy_nanoseconds;
    out.by_kind            = index.ssd_by_kind;
    return out;
}

namespace {

// The directory's write budget (none at 0 bytes an hour), returned as constructed (no copy or move of the budget).
std::optional<SsdWriteBudget> write_budget(std::uint64_t bytes_per_hour, const std::filesystem::path& directory) {
    if (bytes_per_hour == 0) { return std::nullopt; }
    return std::optional<SsdWriteBudget>(std::in_place, bytes_per_hour, directory / kBudgetFile,
                                         SsdWriteBudget::WallClock::now(), SsdWriteBudget::Clock::now());
}

} // namespace

SsdTier::SsdTier(const std::filesystem::path& directory, std::uint32_t slabs, std::size_t slab_bytes,
                 std::function<std::byte*(std::uint32_t)> host_slab, std::uint64_t write_bytes_per_hour, bool codec,
                 const std::filesystem::path& kept_file)
    : budget_(write_budget(write_bytes_per_hour, directory)),
      file_(directory, static_cast<std::uint64_t>(slabs) * slab_bytes, DirectScratchFile::Options{.kept_file = kept_file}),
      slab_bytes_(slab_bytes), kept_(!kept_file.empty()), host_slab_(std::move(host_slab)) {
    if (slab_bytes == 0 || slab_bytes % DirectScratchFile::kAlignment != 0 || slab_bytes % kCodecRowBytes != 0 ||
        !host_slab_) {
        throw std::invalid_argument("SSD tier slabs must be positive multiples of 4 KiB with a Host address");
    }
    if (kept_) {
        slab_hash_.assign(slabs, 0U);
        unverified_.assign(slabs, 0U);
    }
    if (budget_) { last_budget_save_ = std::chrono::steady_clock::now(); }
    if (codec) {
        // Decoding is on a promotion's path: enough threads to keep up with a fast drive's reads.
        workers_ = std::make_unique<Workers>(cpu_share(4, 2, 8));
    }
}

SsdTier::~SsdTier() {
    if (workers_) { workers_->wait_idle(); }
    file_.wait_idle();
    if (budget_) { budget_->save(SsdWriteBudget::WallClock::now(), SsdWriteBudget::Clock::now()); }
}

bool SsdTier::writes_paused() const noexcept {
    return consecutive_write_failures_ >= kWriteFailureLimit && std::chrono::steady_clock::now() < writes_resume_at_;
}

void SsdTier::write_failed() noexcept {
    ++counters_.write_failures;
    if (++consecutive_write_failures_ < kWriteFailureLimit) { return; }
    const std::uint32_t test = g_write_pause_ms.load(std::memory_order_relaxed);
    writes_resume_at_ = std::chrono::steady_clock::now() +
                        (test != 0 ? std::chrono::milliseconds(test) : std::chrono::duration_cast<std::chrono::milliseconds>(kWritePause));
    if (std::exchange(pause_reported_, true) || !report_) { return; }
    try {
        report_(DiagnosticLevel::Warning,
                "the SSD context tier could not write " + std::to_string(kWriteFailureLimit) + " times in a row" +
                    (last_error_.empty() ? std::string() : " (" + last_error_ + ")") + ": conversations stay in RAM only, and it tries again every " +
                    std::to_string(kWritePause.count()) + " minutes; what it holds can still be read");
    } catch (...) {} // no memory for the line
}

void SsdTier::write_landed() noexcept {
    consecutive_write_failures_ = 0;
    if (!std::exchange(pause_reported_, false) || !report_) { return; }
    try {
        report_(DiagnosticLevel::Info, "the SSD context tier writes again");
    } catch (...) {}
}

void SsdTier::set_waker(std::function<void()> waker) {
    {
        // The codec threads call it (codec_done) under this lock while the Engine's owner replaces it: once
        // this returns, the replaced waker is not running and will not run.
        std::lock_guard lock(waker_mutex_);
        waker_ = waker;
    }
    file_.set_waker(std::move(waker));
}

SsdTier::Staging SsdTier::take_staging() {
    if (!spare_staging_.empty()) {
        Staging staging = std::move(spare_staging_.back());
        spare_staging_.pop_back();
        return staging;
    }
    return Staging(static_cast<std::byte*>(::operator new(staging_bytes_, std::align_val_t{DirectScratchFile::kAlignment})));
}

void SsdTier::note_error(const std::exception& error) noexcept {
    try {
        last_error_ = error.what();
    } catch (const std::exception&) { last_error_.clear(); }
}

void SsdTier::give_staging(Staging staging) noexcept {
    if (!staging) { return; }
    if (spare_staging_.size() >= kSpareStaging) { return; }
    try {
        spare_staging_.push_back(std::move(staging));
    } catch (...) {
        // A spare buffer is optional: if the list cannot grow, `staging` is freed on return (this is noexcept).
    }
}

void SsdTier::codec_done(std::uint64_t tag) {
    {
        std::lock_guard lock(codec_mutex_);
        codec_finished_.push_back(tag);
    }
    std::lock_guard lock(waker_mutex_);
    if (waker_) { waker_(); }
}

void SsdTier::expect(std::uint32_t slab, std::uint64_t hash) {
    if (!kept_ || slab >= slab_hash_.size()) { throw std::invalid_argument("SSD tier: no kept slab " + std::to_string(slab)); }
    slab_hash_[slab] = hash;
    if (unverified_[slab] == 0U) {
        unverified_[slab] = 1U;
        ++unverified_count_;
    }
}

void SsdTier::flush() {
    if (!jobs_.empty()) { throw std::logic_error("SSD tier flush requires a drained tier"); }
    file_.flush();
}

bool SsdTier::verify_kept(const Job& job) {
    if (job.hashes.empty()) { return true; }
    for (std::size_t k = 0; k < job.hash_slabs.size(); ++k) {
        const std::uint32_t slab = job.hash_slabs[k];
        if (unverified_[slab] != 0U && job.hashes[k] != slab_hash_[slab]) {
            ++counters_.kept_slab_mismatches;
            return false;
        }
    }
    for (const std::uint32_t slab : job.hash_slabs) {
        if (unverified_[slab] != 0U) {
            unverified_[slab] = 0U;
            --unverified_count_;
        }
    }
    return true;
}

void SsdTier::record_written(const Job& job) {
    for (std::size_t k = 0; k < job.hash_slabs.size(); ++k) {
        const std::uint32_t slab = job.hash_slabs[k];
        slab_hash_[slab]         = job.hashes[k];
        if (unverified_[slab] != 0U) {
            unverified_[slab] = 0U;
            --unverified_count_;
        }
    }
}

DirectScratchFile::Batch SsdTier::batch(std::uint64_t tag, DirectScratchFile::Op op, Job& job) const {
    // Slab copies (blocks, a raw image, a tail) and a packed image's stream slabs from its staging.
    struct Piece {
        std::uint64_t offset;
        std::byte* memory;
    };
    std::vector<Piece> pieces;
    pieces.reserve(job.job.transfers.size() + job.job.image_ssd_slabs.size());
    for (const SsdTransfer& transfer : job.job.transfers) {
        pieces.push_back({static_cast<std::uint64_t>(transfer.ssd_slab) * slab_bytes_, host_slab_(transfer.host_slab)});
    }
    for (std::size_t k = 0; k < job.job.image_ssd_slabs.size(); ++k) {
        pieces.push_back({static_cast<std::uint64_t>(job.job.image_ssd_slabs[k]) * slab_bytes_, job.staging.get() + k * slab_bytes_});
    }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.offset < b.offset; });
    // A kept file hashes every slab it writes, and the slabs of the previous run a read takes.
    job.hash_slabs.clear();
    job.hashes.clear();
    bool hashed = false;
    if (kept_) {
        for (const Piece& piece : pieces) { job.hash_slabs.push_back(static_cast<std::uint32_t>(piece.offset / slab_bytes_)); }
        hashed = op == DirectScratchFile::Op::Write ||
                 (unverified_count_ != 0 &&
                  std::any_of(job.hash_slabs.begin(), job.hash_slabs.end(), [&](std::uint32_t s) { return unverified_[s] != 0U; }));
        if (hashed) {
            job.hashes.assign(pieces.size(), 0U);
        } else {
            job.hash_slabs.clear();
        }
    }
    DirectScratchFile::Batch out{.tag = tag, .op = op, .ios = {}};
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        const Piece& piece = pieces[k];
        if (!out.ios.empty()) {
            DirectScratchFile::Io& last = out.ios.back();
            // Consecutive on the SSD and in memory (one pinned chunk, or a staging buffer): one I/O.
            if (last.offset + last.bytes == piece.offset && last.memory + last.bytes == piece.memory &&
                last.bytes + slab_bytes_ <= kMaxIoBytes) {
                last.bytes += slab_bytes_;
                continue;
            }
        }
        out.ios.push_back(DirectScratchFile::Io{.offset      = piece.offset,
                                                .bytes       = slab_bytes_,
                                                .memory      = piece.memory,
                                                .hashes      = hashed ? job.hashes.data() + k : nullptr,
                                                .hash_stride = hashed ? slab_bytes_ : 0U});
    }
    return out;
}

void SsdTier::land_promotion(PrefixCacheIndex& index, Job& job, bool ok) {
    --promotions_in_flight_;
    promotion_landed_ = true;
    if (ok) {
        // Image slabs the SSD copy leaves out hold zeros, never another slab's bytes: filled on a codec thread
        // while the reads ran (promote), or here without one.
        if (!job.zero_posted) {
            for (const std::uint32_t slab : job.job.zero_host_slabs) { std::memset(host_slab_(slab), 0, slab_bytes_); }
        }
        counters_.block_reads += job.job.nodes.size();
        counters_.image_reads += job.job.image ? 1U : 0U;
        ++counters_.promotions;
        index.complete_ssd_promotion(job.job);
    } else {
        ++counters_.read_failures;
        index.abort_ssd_promotion(job.job);
    }
    give_staging(std::move(job.staging));
}

void SsdTier::start_decode(std::uint64_t tag, Job& job) {
    // The stream's payloads, one per kept image slab, located before any decoding starts.
    const std::size_t available = job.job.image_ssd_slabs.size() * slab_bytes_;
    std::vector<std::size_t> offsets;
    offsets.reserve(job.job.image_host_slabs.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < job.job.image_host_slabs.size(); ++i) {
        if (offset + 4U > available) {
            job.failed = true;
            break;
        }
        offsets.push_back(offset);
        offset += payload_size(job.staging.get() + offset);
    }
    std::vector<std::byte*> targets;
    targets.reserve(job.job.image_host_slabs.size());
    for (const std::uint32_t slab : job.job.image_host_slabs) { targets.push_back(host_slab_(slab)); }
    if (job.failed || offset > available || targets.empty()) {
        // A damaged stream: nothing decodes; the promotion fails once its zero fill (if any) has finished.
        job.failed = true;
        return;
    }
    job.phase           = Phase::Decoding;
    const unsigned parts = std::min<unsigned>(workers_->count(), static_cast<unsigned>(targets.size()));
    // Added to the zero fill's part, which may still run: the last task to finish reports the job.
    job.parts.fetch_add(parts);
    unsigned posted = 0;
    try {
        for (; posted < parts; ++posted) {
            const std::size_t begin = targets.size() * posted / parts, end = targets.size() * (posted + 1U) / parts;
            workers_->post([this, tag, &job, begin, end, offsets, targets, available] {
                for (std::size_t i = begin; i < end && !job.failed; ++i) {
                    if (!decode_slab(job.staging.get() + offsets[i], available - offsets[i], targets[i], slab_bytes_)) {
                        job.failed = true;
                    }
                }
                if (job.parts.fetch_sub(1) == 1U) { codec_done(tag); }
            });
        }
    } catch (const std::exception& error) {
        // A part never posted never reports: the promotion fails, landed by the last task that did start (or by
        // reads_finished once none is left), so its slabs are not freed under a running part. The count first: the
        // message's copy may itself fail under the same pressure.
        job.failed = true;
        job.parts.fetch_sub(parts - posted);
        note_error(error);
    }
}

void SsdTier::issue_write(PrefixCacheIndex& index, std::uint64_t tag, Job& job) {
    job.phase = Phase::Io;
    if (job.staging) {
        // Packed when the stream takes fewer SSD slabs than the kept image; otherwise written raw.
        const auto stream_slabs = static_cast<std::uint32_t>((job.stream_bytes + slab_bytes_ - 1U) / slab_bytes_);
        const std::uint32_t kept = index.ssd_image_slab_count();
        if (stream_slabs < kept) {
            index.pack_ssd_write(job.job, stream_slabs);
            // Counted when the write completes (a refused or failed write saved nothing).
            job.packed_saved_bytes = static_cast<std::uint64_t>(kept - stream_slabs) * slab_bytes_;
        } else {
            give_staging(std::move(job.staging));
            packed_write_busy_ = false;
        }
    }
    try {
        if (take_injected(g_refused_writes)) { throw std::runtime_error("injected SSD write refusal"); }
        file_.submit(batch(tag, DirectScratchFile::Op::Write, job));
    } catch (const std::exception& error) {
        // A transfer the file refuses fails like one the drive fails: the entries stay as they were.
        index.abort_ssd_write(job.job);
        release_budget(job);
        write_failed();
        note_error(error);
        write_finished(job);
        if (job.staging) {
            give_staging(std::move(job.staging));
            packed_write_busy_ = false;
        }
        jobs_.erase(tag);
        return;
    }
    if (budget_) {
        // Settled to the bytes written: a packed image gives back what it saved. As if the written size had been
        // taken at admission: min(taken, written), since what was taken is the level then when it fell short.
        const std::uint64_t written = (job.job.transfers.size() + job.job.image_ssd_slabs.size()) * slab_bytes_;
        budget_->refund(job.budget_taken - std::min(job.budget_taken, written));
        job.budget_taken = 0;
    }
}

void SsdTier::release_budget(Job& job) noexcept {
    if (budget_ && job.budget_taken != 0) { budget_->refund(job.budget_taken); }
    job.budget_taken = 0;
}

void SsdTier::apply_codec(PrefixCacheIndex& index) {
    std::vector<std::uint64_t> finished;
    {
        std::lock_guard lock(codec_mutex_);
        finished.swap(codec_finished_);
    }
    for (const std::uint64_t tag : finished) {
        const auto found = jobs_.find(tag);
        if (found == jobs_.end()) { continue; } // abandoned
        Job& job = *found->second;
        if (job.promotion) {
            // A zero fill that finished before the reads, or decode parts added since it reported: a later
            // report (or reads_finished) lands it.
            if (!job.read_done || job.parts.load() != 0) { continue; }
            land_promotion(index, job, !job.failed);
            jobs_.erase(found);
        } else {
            try {
                issue_write(index, tag, job);
            } catch (const std::exception& error) {
                // An encoded write that cannot be issued fails like a refused transfer.
                note_error(error);
                write_failed();
                index.abort_ssd_write(job.job);
                release_budget(job);
                write_finished(job);
                give_staging(std::move(job.staging));
                packed_write_busy_ = false;
                jobs_.erase(tag);
            }
        }
    }
}

void SsdTier::reads_finished(PrefixCacheIndex& index, std::uint64_t tag, Job& job, bool ok) {
    job.read_done = true;
    if (!ok) {
        job.failed = true;
    } else if (job.job.packed) {
        try {
            start_decode(tag, job);
        } catch (const std::exception& error) {
            // Nothing posted (start_decode settles parts it could not post itself): the promotion fails here.
            note_error(error);
            job.failed  = true;
        }
    }
    // Codec-thread tasks (the zero fill, decode parts) still write its Host slabs: the last one reports the job
    // and apply_codec lands it, a failed one included (its slabs are freed only then).
    if (job.parts.load() != 0) { return; }
    land_promotion(index, job, !job.failed);
    jobs_.erase(tag);
}

void SsdTier::write_finished(const Job& job) noexcept {
    --writes_in_flight_;
    write_slabs_in_flight_ -= job.host_slabs;
    // What it made clean, or left unwritten, changes what the next attempt finds.
    refused_            = false;
    next_write_attempt_ = {};
    if (room_wanted_) {
        // A promotion waits for room (promote): whatever this write's outcome, it quotes again.
        room_wanted_      = false;
        promotion_landed_ = true;
    }
}

void SsdTier::apply(PrefixCacheIndex& index) {
    if (workers_) { apply_codec(index); }
    completions_.clear();
    file_.poll(completions_);
    for (const DirectScratchFile::Completion& done : completions_) {
        const auto found = jobs_.find(done.tag);
        if (found == jobs_.end()) { continue; } // abandoned
        Job& job             = *found->second;
        const double seconds = static_cast<double>(done.nanoseconds) * 1e-9;
        if (job.promotion) {
            if (done.ok) {
                counters_.read_bytes += done.bytes;
                if (done.bytes >= kRateBatchBytes && seconds > 0.0) {
                    counters_.read_bytes_per_second = blend_ssd_rate(counters_.read_bytes_per_second, index.config().cost.ssd_bytes_per_second,
                                                                     static_cast<double>(done.bytes) / seconds);
                    index.set_ssd_rate(counters_.read_bytes_per_second);
                }
            }
            // A slab of the previous run whose bytes changed fails the promotion as a failed read does.
            reads_finished(index, done.tag, job, done.ok && verify_kept(job));
            continue; // landed and erased, or it lands through apply_codec
        } else {
            write_finished(job);
            if (done.ok && !take_injected(g_failed_writes)) {
                counters_.write_bytes += done.bytes;
                counters_.block_writes += job.job.nodes.size();
                counters_.image_writes += job.job.image ? 1U : 0U;
                if (job.packed_saved_bytes != 0) {
                    ++counters_.packed_images;
                    counters_.packed_saved_bytes += job.packed_saved_bytes;
                }
                if (done.bytes >= kRateBatchBytes && seconds > 0.0) {
                    counters_.write_bytes_per_second = static_cast<double>(done.bytes) / seconds;
                }
                if (kept_) {
                    record_written(job);
                    ++manifest_revision_;
                }
                index.complete_ssd_write(job.job);
                write_landed();
            } else {
                write_failed();
                index.abort_ssd_write(job.job);
            }
            if (job.staging) {
                give_staging(std::move(job.staging));
                packed_write_busy_ = false;
            }
        }
        jobs_.erase(found);
    }
    if (workers_) { apply_codec(index); } // decodes that finished meanwhile land in this pass
    publish_due(index);
}

std::uint64_t SsdTier::write_back_target(const PrefixCacheIndex& index) const noexcept {
    // At most a quarter of the Host tier stays unwritten: one prefill unit can take far more than half
    // of it at once (its captures and its released blocks, or a promotion), before a write-back started
    // after it could land, and whatever it then displaces unwritten is lost. (Half unwritten wrote 12 %
    // less on the agentic replay for 1.1 points of cache hits, a trade the write budget makes better.)
    const std::uint64_t host = index.host_slab_limit();
    return host - host / 4U;
}

// Blocked until a snapshot is published or the budget has refilled by the largest image since it blocked (as of
// now: the level refills with time, not only when an image is offered), or is full: an image larger than the
// bucket is written from a full one, so the threshold never passes it.
bool SsdTier::budget_still_blocked(const PrefixCacheIndex& index) const noexcept {
    if (!budget_blocked_ || index.snapshot_epoch() != blocked_epoch_) { return false; }
    const std::uint64_t retry = std::min(blocked_available_ + blocked_retry_bytes_, budget_->bytes_per_hour());
    return budget_->available_bytes(SsdWriteBudget::Clock::now()) < retry;
}

bool SsdTier::compute_wanted(const PrefixCacheIndex& index, bool count_budget) const noexcept {
    const std::uint64_t room   = index.host_lossless_slabs() + write_slabs_in_flight_;
    const std::uint64_t target = write_back_target(index);
    return writes_in_flight_ < kWriteJobs &&
           !(packed_write_busy_ && 2U * room >= target) && !(count_budget && budget_still_blocked(index)) &&
           room < target;
}

std::chrono::steady_clock::time_point SsdTier::budget_ready_at(const PrefixCacheIndex& index) const noexcept {
    const auto now               = SsdWriteBudget::Clock::now();
    const std::uint64_t per_hour = budget_->bytes_per_hour();
    const std::uint64_t retry    = std::min(blocked_available_ + blocked_retry_bytes_, per_hour);
    const std::uint64_t level    = budget_->available_bytes(now);
    (void)index;
    if (level >= retry || per_hour == 0) { return now; }
    // The level refills at bytes_per_hour; at least 50 ms on, so a rounding short of the threshold never spins.
    const double seconds = static_cast<double>(retry - level) * 3600.0 / static_cast<double>(per_hour);
    const auto wait      = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(std::max(seconds, 0.05)));
    return now + wait;
}

void SsdTier::publish_due(const PrefixCacheIndex& index) noexcept {
    // A write the budget alone holds back is still wanted, at the time the budget has refilled: an idle Engine waits
    // for that time rather than for a wake no new arrival may bring (RX-1157).
    const bool wanted          = compute_wanted(index, true);
    const bool budget_held     = !wanted && budget_ && compute_wanted(index, false);
    std::chrono::steady_clock::time_point at = next_write_attempt_;
    if (writes_paused()) { at = std::max(at, writes_resume_at_); } // a pause ends without a wake either
    if (budget_held) { at = std::max(at, budget_ready_at(index)); }
    // The time first: a reader that sees `wanted` then reads the attempt it belongs to, or a later one.
    retry_at_.store(at.time_since_epoch().count(), std::memory_order_relaxed);
    wanted_.store(wanted || budget_held, std::memory_order_relaxed);
}

void SsdTier::start_write_backs(PrefixCacheIndex& index) {
    if (writes_paused()) { return; }
    if (budget_ && budget_still_blocked(index)) { return; }
    const auto began = std::chrono::steady_clock::now();
    struct Timed {
        Counters& counters;
        std::chrono::steady_clock::time_point began;
        ~Timed() {
            counters.policy_nanoseconds += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - began).count());
        }
    } timed{counters_, began};
    // Tried at every poll: a candidate is often blocked only for a moment (the last blocks of a request
    // that just ended still landing in the Host tier), and the next request's prefill must not find it
    // unwritten. A refusal only sets when the idle Engine next wakes for it (write_back_retry_at).
    const auto now             = std::chrono::steady_clock::now();
    const std::uint64_t target = write_back_target(index);
    // With a write budget, a candidate's expected value is its GDSF value density times the share of
    // its kind's SSD images read back so far (a prior of one in two before any).
    std::function<bool(const SsdWriteCandidate&)> admit;
    std::array<double, kSnapshotKinds> read_share{};
    std::uint32_t declined = 0;
    if (budget_) {
        const auto& kinds = index.ssd_kind_stats();
        for (std::size_t k = 0; k < kinds.size(); ++k) {
            read_share[k] = (static_cast<double>(kinds[k].first_reads) + 1.0) / (static_cast<double>(kinds[k].writes) + 2.0);
        }
        admit = [&, now](const SsdWriteCandidate& candidate) {
            const double value = candidate.value * read_share[static_cast<std::size_t>(candidate.kind)];
            const bool admitted =
                budget_->admit(value, static_cast<std::uint64_t>(candidate.slabs) * slab_bytes_, candidate.first_offer, now);
            if (!admitted) { ++declined; }
            return admitted;
        };
    }
    // With the codec, write-back with slack (the Host tier's lossless room at least half its target) runs
    // one packed write at a time, encoded into the staging buffer before it is issued; under pressure
    // images go raw, beside a packed write in flight, so write-back keeps the raw path's pace (one packed
    // write at a time fell behind a small Host tier's captures). Raw writes beside a packed one while
    // there is slack made more content clean early and demoted it, losing a snapshot a later resume
    // needed: with slack the tier waits for the packed write.
    // The pause is tested at every start: a write the file refuses at once (issue_write) fails here,
    // inside the loop, and its candidate is offered again.
    while (!writes_paused() && writes_in_flight_ < kWriteJobs &&
           index.host_lossless_slabs() + write_slabs_in_flight_ < target) {
        const bool slack = 2U * (index.host_lossless_slabs() + write_slabs_in_flight_) >= target;
        if (packed_write_busy_ && slack) { break; }
        declined = 0;
        std::optional<SsdJob> job = index.begin_ssd_write(admit);
        if (!job) {
            // The next attempt of an idle Engine (polls between rounds try every time). A refusal inside the
            // wait leaves it; one at or after it doubles the wait while the index published nothing since.
            const std::uint64_t epoch = index.snapshot_epoch();
            if (!refused_ || epoch != refused_epoch_) {
                write_retry_        = kWriteRetry;
                next_write_attempt_ = now + write_retry_;
            } else if (now >= next_write_attempt_) {
                write_retry_        = std::min(2 * write_retry_, kWriteRetryMax);
                next_write_attempt_ = now + write_retry_;
            }
            refused_       = true;
            refused_epoch_ = epoch;
            if (budget_ && declined != 0) {
                // Every candidate the budget saw was passed over: nothing changes until a snapshot is
                // published or the budget allows another image.
                budget_blocked_      = true;
                blocked_epoch_       = index.snapshot_epoch();
                blocked_available_   = budget_->available_bytes(SsdWriteBudget::Clock::now());
                blocked_retry_bytes_ = static_cast<std::uint64_t>(index.ssd_image_slab_count()) * slab_bytes_;
            }
            return;
        }
        budget_blocked_ = false;
        refused_        = false;
        const std::uint64_t tag = next_tag_++;
        auto entry              = std::make_unique<Job>();
        entry->job              = std::move(*job);
        entry->host_slabs       = entry->job.transfers.size();
        write_slabs_in_flight_ += entry->host_slabs;
        ++writes_in_flight_;
        Job& added = *jobs_.emplace(tag, std::move(entry)).first->second;
        // The budget is taken now, at the raw size: a packed image is charged only when it has been encoded, and a
        // write admitted meanwhile must not spend the same bytes (issue_write settles to what is written).
        if (budget_) {
            added.budget_taken =
                budget_->charge((added.job.transfers.size() + added.job.image_ssd_slabs.size()) * slab_bytes_);
        }
        if (workers_ && added.job.image && slack && !packed_write_busy_) {
            if (staging_bytes_ == 0) { staging_bytes_ = (index.ssd_image_slab_count() + 1U) * slab_bytes_; }
            try {
                added.staging      = take_staging();
                added.phase        = Phase::Encoding;
                packed_write_busy_ = true;
                // The kept image slabs follow the blocks' transfers.
                std::vector<const std::byte*> sources;
                sources.reserve(index.ssd_image_slab_count());
                for (std::uint32_t k = 0; k < index.ssd_image_slab_count(); ++k) {
                    sources.push_back(host_slab_(added.job.transfers[added.job.nodes.size() + k].host_slab));
                }
                workers_->post([this, tag, &added, sources = std::move(sources)] {
                    std::size_t offset = 0;
                    for (const std::byte* source : sources) {
                        offset += encode_slab(source, slab_bytes_, added.staging.get() + offset);
                    }
                    // The stream's last slab is written whole: its bytes past the stream are zeros, not what the
                    // recycled staging buffer held (an earlier stream), so the file's bytes follow from its content.
                    const std::size_t written = (offset + slab_bytes_ - 1U) / slab_bytes_ * slab_bytes_;
                    std::memset(added.staging.get() + offset, 0, written - offset);
                    added.stream_bytes = offset;
                    codec_done(tag);
                });
                continue;
            } catch (const std::exception&) {
                // No staging buffer, or the encode not posted: the image is written raw (issue_write), and the next
                // image may be packed.
                give_staging(std::move(added.staging));
                packed_write_busy_ = false;
            }
        }
        issue_write(index, tag, added);
    }
}

bool SsdTier::poll(PrefixCacheIndex& index) {
    apply(index);
    if (budget_ && std::chrono::steady_clock::now() - last_budget_save_ >= kBudgetSaveInterval) {
        budget_->save(SsdWriteBudget::WallClock::now(), SsdWriteBudget::Clock::now());
        last_budget_save_ = std::chrono::steady_clock::now();
    }
    const bool landed = std::exchange(promotion_landed_, false);
    if (landed) {
        next_write_attempt_ = {};
        refused_            = false;
    }
    start_write_backs(index);
    publish_due(index);
    return landed;
}

SsdTier::Promotion SsdTier::promote(PrefixCacheIndex& index, SnapshotRef snapshot) {
    apply(index);
    // The quote was chosen before this call: a failed read applied just now (this snapshot's own, or one on its
    // path) may have dropped it with its dependents (§9.4). That is a miss, not a stale reference.
    if (!index.valid(snapshot)) { return Promotion::Unavailable; }
    for (const auto& [tag, job] : jobs_) {
        if (job->promotion && job->job.snapshot == snapshot) { return Promotion::Pending; }
    }
    SsdPromotionStart start = index.begin_ssd_promotion(snapshot);
    if (start.status == SsdPromotionStatus::Resident) { return Promotion::Ready; }
    if (start.status == SsdPromotionStatus::NoRoom) {
        // A write-back in flight pins its Host entries until it lands, when they become clean and yield
        // without loss (a restart refills the Host tier with entries the SSD does not hold yet): wait for it.
        if (writes_in_flight_ != 0) {
            room_wanted_ = true;
            ++counters_.promotions_waiting_for_room;
            return Promotion::Pending;
        }
        return Promotion::Unavailable;
    }
    if (start.job) {
        const std::uint64_t tag = next_tag_++;
        auto entry              = std::make_unique<Job>();
        entry->promotion        = true;
        entry->job              = std::move(*start.job);
        entry->host_slabs       = entry->job.transfers.size() + entry->job.image_host_slabs.size();
        if (entry->job.packed) {
            if (staging_bytes_ == 0) { staging_bytes_ = (index.ssd_image_slab_count() + 1U) * slab_bytes_; }
            entry->staging = take_staging();
        }
        try {
            file_.submit(batch(tag, DirectScratchFile::Op::Read, *entry));
        } catch (const std::exception& error) {
            ++counters_.read_failures;
            note_error(error);
            // Nothing was read, so nothing on the SSD is damaged: the entry keeps its SSD copies (abort_ssd_promotion
            // would drop them, and with them an SSD-only snapshot and every prefix resuming through it).
            index.cancel_ssd_promotion(entry->job);
            give_staging(std::move(entry->staging));
            return Promotion::Unavailable;
        }
        ++promotions_in_flight_;
        Job& added = *jobs_.emplace(tag, std::move(entry)).first->second;
        if (workers_ && !added.job.zero_host_slabs.empty()) {
            // The image slabs the SSD copy leaves out are zeroed on a codec thread while the reads run (tens of
            // megabytes for a DFlash2 ring), not on the Engine thread at the landing. They are Filling: nothing
            // else touches them, and the promotion lands only once this has finished (reads_finished).
            try {
                std::vector<std::byte*> zero;
                zero.reserve(added.job.zero_host_slabs.size());
                for (const std::uint32_t slab : added.job.zero_host_slabs) { zero.push_back(host_slab_(slab)); }
                added.zero_posted = true;
                added.parts.fetch_add(1);
                workers_->post([this, tag, &added, zero = std::move(zero), bytes = slab_bytes_] {
                    for (std::byte* slab : zero) { std::memset(slab, 0, bytes); }
                    if (added.parts.fetch_sub(1) == 1U) { codec_done(tag); }
                });
            } catch (const std::exception&) {
                // Not posted: land_promotion fills them.
                if (added.zero_posted) { added.parts.fetch_sub(1); }
                added.zero_posted = false;
            }
        }
    }
    return Promotion::Pending;
}

void SsdTier::drain(PrefixCacheIndex& index) {
    // A finished encode issues its write and a finished read may start a decode: settle until none is left.
    while (!jobs_.empty()) {
        if (workers_) { workers_->wait_idle(); }
        file_.wait_idle();
        apply(index);
    }
}

void SsdTier::abandon() noexcept {
    if (workers_) { workers_->wait_idle(); }
    file_.wait_idle();
    completions_.clear();
    file_.poll(completions_);
    completions_.clear();
    {
        std::lock_guard lock(codec_mutex_);
        codec_finished_.clear();
    }
    for (auto& [tag, job] : jobs_) {
        give_staging(std::move(job->staging));
        release_budget(*job); // an image still encoding was never submitted
    }
    jobs_.clear();
    promotions_in_flight_  = 0;
    writes_in_flight_      = 0;
    write_slabs_in_flight_ = 0;
    packed_write_busy_     = false;
    room_wanted_           = false;
    promotion_landed_      = true; // waiting requests quote the empty cache again
    refused_               = false;
    next_write_attempt_    = {};
    wanted_.store(false, std::memory_order_relaxed);
}

} // namespace infernix::runtime::prefix_cache
