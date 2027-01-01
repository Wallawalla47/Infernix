#include "ops/offloaded_sparse_moe/cpu/miss_service.h"

#include "core/nvtx.h"
#include "ops/offloaded_sparse_moe/csf_record.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#        define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#    endif
#endif
#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif
#if defined(__linux__)
#    include <linux/futex.h>
#    include <pthread.h>
#    include <sched.h>
#    include <sys/syscall.h>
#    include <time.h>
#    include <unistd.h>
#endif

#include <cerrno>

namespace infernix::ops::offloaded_moe {
namespace {

void cuda_require(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CPU miss service ") + what + ": " + cudaGetErrorString(error));
    }
}

void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// The service thread's CPUs (CpuExpertTeam's pin_current_thread does the same for its workers).
void pin(std::uint64_t cpus) {
    if (cpus == 0) { return; }
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 64; ++c) {
        if (((cpus >> c) & 1U) != 0) { CPU_SET(c, &set); }
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(cpus));
#endif
}

} // namespace

CpuMissService::CpuMissService(std::vector<Layer> layers, Options options)
    : layers_(std::move(layers)), options_(std::move(options)) {
    if (options_.workers < 1 || options_.max_jobs < 1 || options_.max_jobs > kMaxCpuJobs ||
        options_.max_columns < 1 || options_.max_columns > kMaxCpuWideCallColumns || options_.max_job_columns < 1 ||
        options_.max_job_columns > kMaxCpuColumns || options_.wide_from < 0 || options_.wide_jobs < 0 ||
        options_.wide_jobs > kMaxCpuJobs || (options_.wide_from > 0) != (options_.wide_jobs > 0)) {
        throw std::invalid_argument("CPU miss service options are out of range");
    }
    const ExpertShape& shape = options_.shape;
    if (options_.mxfp4) {
        // Same RG16 records whether addressed directly or supplied
        // through the RAM table and demand reads. No CSF or side scales.
        if (shape != kMistral5Shape || options_.activation != ExpertActivation::kA16 ||
            options_.narrow_a16 != NarrowA16::kExact || options_.ggml_a8 || options_.nvfp4_a8 || options_.a16_requests ||
            options_.tier_csf_pitch != 0 ||
            std::any_of(layers_.begin(), layers_.end(), [&](const Layer& l) {
                return (!l.records && !options_.records) || l.csf != nullptr || l.ggml.valid() || l.scales != nullptr ||
                       l.decode_scales != nullptr || l.record_stride < mxfp4_record_bytes(shape) ||
                       (l.refs != nullptr) != (layers_.front().refs != nullptr) || (l.refs != nullptr && options_.records);
            })) {
            throw std::invalid_argument(
                "CPU miss service: MXFP4 needs exact A16, Mistral 5 geometry and pinned or tiered RG16 records, all "
                "pinned banks' down matrices in one form");
        }
    } else if (!registered_shape(shape) || (shape != kFlashNextShape && options_.activation != ExpertActivation::kA16)) {
        throw std::invalid_argument("CPU miss service: this expert geometry is registered for A16 banks only");
    }
    if (options_.narrow_a16 == NarrowA16::kA4Residual &&
        (options_.activation != ExpertActivation::kA16 || shape != kFlashNextShape ||
         std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.ggml.valid(); }))) {
        throw std::invalid_argument("CPU miss service: two-term A4 jobs need NVFP4 W4A16 banks of Flash-Next's geometry");
    }
    if (options_.nvfp4_a8 && options_.activation != ExpertActivation::kA16) {
        throw std::invalid_argument("CPU miss service: 8-bit NVFP4 jobs need banks without activation scales (kA16)");
    }
    if (options_.a16_requests &&
        (options_.activation != ExpertActivation::kA4 || options_.narrow_a16 != NarrowA16::kExact || options_.nvfp4_a8 ||
         std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.ggml.valid() || l.decode_scales == nullptr; }))) {
        throw std::invalid_argument("CPU miss service: W4A16 requests on W4A4 banks need every layer's decode scalars");
    }
    for (const auto& layer : layers_) {
        if (options_.mxfp4) { break; } // checked above
        // Without a bank (the SSD tier) every request is tiered: it carries its records' addresses.
        // A GGUF or block-FP8 bank's records are their own size (ggml_expert.h) and carry no per-expert scalars; a
        // GGUF pair needs Flash-Next's geometry, a block-FP8 bank fp8_shape (ggml_cpu_supported).
        const std::uint64_t record =
            layer.ggml.valid() ? 2ULL * static_cast<std::uint64_t>(shape.intermediate) * layer.ggml.gate_row_bytes +
                                     static_cast<std::uint64_t>(shape.hidden) * layer.ggml.down_row_bytes
                               : shape.record_bytes();
        if ((layer.records == nullptr && options_.records == nullptr) ||
            (layer.ggml.valid() ? !ggml_cpu_supported(layer.ggml, shape) || options_.activation != ExpertActivation::kA16
                                : layer.scales == nullptr) ||
            layer.record_stride < record || (layer.csf != nullptr && (layer.ggml.valid() || layer.records == nullptr))) {
            throw std::invalid_argument("CPU miss service layer is incomplete");
        }
    }
    const auto mapped = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_require(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        std::memset(p, 0, bytes);
        return p;
    };
    // A step that throws gives back what the earlier ones took (the destructor does not run for a constructor that
    // throws).
    try {
    request_ = static_cast<MissRequest*>(mapped(sizeof(MissRequest)));
    // A service that takes prefill calls sizes for every job a call may hand it: a gated call's cap
    // (MoeCpuChannel::wide_jobs, set per call) may rise to kMaxCpuJobs.
    jobs_    = options_.wide_jobs > 0 ? kMaxCpuJobs : options_.max_jobs;
    x_       = static_cast<std::uint16_t*>(mapped(sizeof(std::uint16_t) * shape.hidden * kMaxCpuXColumns));
    const std::size_t message_x_bytes = sizeof(std::uint16_t) * shape.hidden * kMessageColumns * kMessageBuffers;
    message_   = static_cast<MissRequest*>(mapped(sizeof(MissRequest) * kMessageBuffers));
    message_x_ = static_cast<std::uint16_t*>(mapped(message_x_bytes));
    std::memset(static_cast<void*>(message_), 0xFF, sizeof(MissRequest) * kMessageBuffers); // kMissingWord
    std::memset(message_x_, 0xFF, message_x_bytes);
    y_       = static_cast<std::uint16_t*>(mapped(sizeof(std::uint16_t) * shape.hidden * jobs_ * kMaxCpuColumns));
    done_    = static_cast<std::uint32_t*>(mapped(64));
    status_  = done_ + 1;
    heartbeat_ = done_ + 2;
    cuda_require(cudaMalloc(&sequence_, sizeof(std::uint32_t)), "cudaMalloc");
    cuda_require(cudaMemset(sequence_, 0, sizeof(std::uint32_t)), "cudaMemset");
#if defined(_WIN32)
    wake_event_ = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    idle_timer_ = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
    thread_ = std::thread([this] { serve(); });
    } catch (...) {
        release();
        throw;
    }
}

CpuMissService::~CpuMissService() {
    stop_.store(true, std::memory_order_release);
    wake();
    if (thread_.joinable()) { thread_.join(); }
    release();
}

void CpuMissService::release() noexcept {
#if defined(_WIN32)
    if (wake_event_ != nullptr) { ::CloseHandle(wake_event_); }
    if (idle_timer_ != nullptr) { ::CloseHandle(idle_timer_); }
    wake_event_ = idle_timer_ = nullptr;
#endif
    cudaFree(sequence_); // null-safe, as cudaFreeHost
    cudaFreeHost(done_);
    cudaFreeHost(y_);
    cudaFreeHost(message_x_);
    cudaFreeHost(message_);
    cudaFreeHost(x_);
    cudaFreeHost(request_);
    sequence_ = nullptr;
    done_     = nullptr;
    y_        = nullptr;
    message_x_ = nullptr;
    message_  = nullptr;
    x_        = nullptr;
    request_  = nullptr;
}

void CpuMissService::wake() const noexcept {
    // A spinning thread sees the count at its next clock check; only a waiting one is signalled, so a decoding
    // round (which calls this before each enqueue) pays no system call. Sequentially consistent with idle_wait's
    // store of sleeping_ and load of wakes_: either the waiter sees this count and does not wait, or this sees
    // sleeping_ and signals it.
    wakes_.fetch_add(1, std::memory_order_seq_cst);
    if (!sleeping_.load(std::memory_order_seq_cst)) { return; }
#if defined(_WIN32)
    if (wake_event_ != nullptr) { ::SetEvent(wake_event_); }
#elif defined(__linux__)
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&wakes_), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#endif
}

void CpuMissService::idle_wait(std::uint32_t microseconds) noexcept {
    sleeping_.store(true, std::memory_order_seq_cst);
    if (wakes_.load(std::memory_order_seq_cst) == 0) {
#if defined(_WIN32)
        // A plain wait's timeout and sleep_for round up to the 15.6 ms timer tick; the high-resolution timer
        // measured 0.51 ms for a 50 us request (2026-10-09, Windows 11, i9-13900K). wake() ends the wait through
        // the event. A signal that lands after a timer wake leaves the auto-reset event set, which ends the next
        // wait at once: harmless, that pass then sees the wake's count.
        bool waited = false;
        if (wake_event_ != nullptr && idle_timer_ != nullptr) {
            LARGE_INTEGER due{};
            due.QuadPart = -10LL * static_cast<long long>(microseconds); // relative, in 100 ns units
            if (::SetWaitableTimerEx(idle_timer_, &due, 0, nullptr, nullptr, nullptr, 0)) {
                const HANDLE handles[2] = {wake_event_, idle_timer_};
                ::WaitForMultipleObjects(2, handles, FALSE, INFINITE);
                waited = true;
            }
        }
        if (!waited) { std::this_thread::sleep_for(std::chrono::microseconds(microseconds)); }
#elif defined(__linux__)
        // Sleeps while the wake count is still 0 (the kernel compares it atomically), until wake()'s FUTEX_WAKE or
        // the timeout.
        timespec timeout{};
        timeout.tv_sec  = static_cast<time_t>(microseconds / 1'000'000U);
        timeout.tv_nsec = static_cast<long>(microseconds % 1'000'000U) * 1000L;
        (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&wakes_), FUTEX_WAIT_PRIVATE, 0U, &timeout,
                        nullptr, 0);
#else
        std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
#endif
    }
    sleeping_.store(false, std::memory_order_relaxed);
}

bool CpuMissService::reset(std::chrono::nanoseconds bound) noexcept {
    const std::uint32_t wanted = resets_wanted_.fetch_add(1, std::memory_order_acq_rel) + 1U;
    const auto until           = std::chrono::steady_clock::now() + bound;
    while (resets_done_.load(std::memory_order_acquire) != wanted) {
        if (stopped_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= until) { return false; }
        wake();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

MoeCpuChannel CpuMissService::channel(int layer) const {
    MoeCpuChannel out;
    out.request     = request_;
    out.x           = x_;
    out.y           = y_;
    out.done        = done_;
    out.status      = status_;
    out.heartbeat   = heartbeat_;
    out.sequence    = sequence_;
    out.message     = message_;
    out.message_x   = message_x_;
    out.layer       = layer;
    out.max_jobs    = options_.max_jobs;
    out.max_columns  = options_.max_columns;
    out.pcie_divisor = options_.pcie_divisor;
    out.one_column_divisor = options_.one_column_divisor;
    out.pcie_share      = options_.pcie_share;
    out.max_job_columns = options_.max_job_columns;
    out.wide_from       = options_.wide_from;
    out.wide_jobs       = options_.wide_jobs;
    out.assist_share    = options_.assist_share;
    out.assist_share_wide = options_.assist_share_wide;
    out.assist_ramp_from  = options_.assist_ramp_from;
    out.narrow_a16      = options_.narrow_a16;
    out.ggml_a8         = options_.ggml_a8 ? 1 : 0;
    out.shape           = options_.shape;
    out.expert_lora     = layers_.at(static_cast<std::size_t>(layer)).lora != nullptr;
    return out;
}

void CpuMissService::serve() {
    // The request being served, for the failure's context (layer -1: none).
    int serving_layer = -1;
    int serving_jobs  = 0;
    const auto stopped = [&](const char* what) {
        std::string text;
        try {
            text = serving_layer < 0 ? std::string("outside a request: ")
                                     : "serving layer " + std::to_string(serving_layer) + " (" +
                                           std::to_string(serving_jobs) + " experts): ";
            text += what != nullptr && *what != '\0' ? what : "unknown exception";
        } catch (...) {}
        record_failure(text);
        stopped_.store(true, std::memory_order_release);
        if (options_.on_failure) {
            try {
                options_.on_failure(failure());
            } catch (...) {}
        }
    };
    try {
        pin(options_.cpus.empty() ? 0 : options_.cpus[0]);
        const bool ggml = std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.ggml.valid(); });
        CpuExpertTeam team({.workers    = options_.workers,
                            .max_jobs   = jobs_,
                            .spin_iterations = options_.spin_iterations,
                            .activation = options_.activation,
                            .narrow_a16 = options_.narrow_a16,
                            .ggml       = ggml,
                            .ggml_a8    = ggml && options_.ggml_a8,
                            .nvfp4_a8   = options_.nvfp4_a8,
                            .a16_jobs   = options_.a16_requests,
                            .mxfp4      = options_.mxfp4,
                            .mxfp4_clamp = options_.mxfp4_clamp,
                            .mxfp4_tall = options_.mxfp4 && !layers_.empty() && layers_.front().refs != nullptr,
                            .lora       = std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.lora != nullptr; }),
                            .shape      = options_.shape,
                            .cpus       = options_.cpus});
        const std::size_t hidden = static_cast<std::size_t>(options_.shape.hidden);
        const auto table_words   = static_cast<std::uint64_t>(csf::Geometry::of(options_.shape).table_words());
        // A tiered record: an expanded one, or a tagged compressed slot whose table is in the slot's tail (false: a
        // tagged record this service was not set up for, Options::tier_csf_pitch).
        const auto tiered_record = [&](CpuExpertJob& job, const std::uint8_t* record) {
            job.record = csf::untag(record);
            job.csf    = nullptr;
            if (!csf::tagged(record)) { return true; }
            if (options_.tier_csf_pitch == 0) { return false; }
            job.csf = csf::slot_table(record, static_cast<int>(table_words), options_.tier_csf_pitch);
            return true;
        };
        std::vector<CpuExpertJob> jobs(static_cast<std::size_t>(jobs_));
        std::vector<CpuExpertJob> ready, read;
        std::vector<char> taken; // of read_jobs, those computed or given up
        std::vector<std::uint32_t> tickets;
        std::vector<int> read_jobs, ready_columns;
        ready_columns.reserve(static_cast<std::size_t>(jobs_));
        auto* volatile_status = reinterpret_cast<volatile std::uint32_t*>(status_);
        auto* volatile_beat   = reinterpret_cast<volatile std::uint32_t*>(heartbeat_);
        std::uint32_t beat    = 0;
        auto* volatile_sequence = reinterpret_cast<volatile std::uint32_t*>(&request_->sequence);
        auto* volatile_done     = reinterpret_cast<volatile std::uint32_t*>(done_);
        // The constructor zeroed the request word before starting this thread, so a request
        // published before the thread first runs is still served.
        std::uint32_t seen      = 0;
        auto last               = std::chrono::steady_clock::now();
        std::uint32_t polls     = 0;
        // Idle (PR #69, dwalthour): spin while requests come; kIdleQuiet after the last request or wake(), wait in
        // timed waits that wake() ends, back to back with no spin between them (each pass still re-reads the
        // request word and advances the heartbeat). The clock is read every kIdleCheckPolls spins: the old 4,096
        // spins between checks, and one wait per 4,096 spins once idle, kept a quiet server spinning most of the
        // time (measured on the PR's 24-core Linux desktop: 37-41 % of a core idle, 0.3-0.7 % with the PR). After
        // kIdleDeep of quiet the waits lengthen to kIdleDeepWaitUs. The GPU publishes a request by writing the
        // mapped word, which no wait can see, so a request that arrives with no wake() first is answered up to one
        // wait late; every round that can request calls wake() before it is enqueued. The device's heartbeat
        // timeout (kHeartbeatTimeoutNs, 10 s) is far above either wait.
        constexpr std::uint32_t kIdleCheckPolls = 64;
        constexpr auto kIdleQuiet               = std::chrono::milliseconds(20);
        constexpr auto kIdleDeep                = std::chrono::milliseconds(1000);
        bool idle                               = false;
        const auto reset_wanted = [&] {
            return resets_wanted_.load(std::memory_order_acquire) != resets_done_.load(std::memory_order_relaxed);
        };
        // Waits for a message's words in [p, p + bytes), which land in any order; false when the service stops or is
        // reset first (a message the device gave up on may never be whole).
        const auto landed = [&](const void* p, std::size_t bytes) {
            const auto* words = static_cast<const std::uint32_t*>(p);
            for (std::uint32_t looks = 1;; ++looks) {
                std::atomic_signal_fence(std::memory_order_seq_cst); // every look reads the memory
                std::uint32_t missing = 0;
                for (std::size_t i = 0; i < bytes / sizeof(std::uint32_t); ++i) { missing |= words[i] == kMissingWord ? 1U : 0U; }
                if (missing == 0) { break; }
                relax();
                if (looks % 4096 == 0) {
                    *volatile_beat = ++beat;
                    if (stop_.load(std::memory_order_acquire) || reset_wanted()) { return false; }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        };
        const std::size_t x_column = sizeof(std::uint16_t) * hidden;
        // The fields a message writes for itself, from layer to columns (its sequence stands in request_).
        constexpr std::size_t kHeader = offsetof(MissRequest, columns) + sizeof(MissRequest::columns) - offsetof(MissRequest, layer);
        // A message whose fields and used x columns have landed.
        const auto message_landed = [&](const MissRequest& r, const std::uint16_t* x) {
            if (!landed(&r.layer, kHeader)) { return false; }
            if (r.jobs < 0 || r.jobs > jobs_ || r.columns < 0 || r.columns > kMessageColumns) {
                throw std::runtime_error("a message of " + std::to_string(r.jobs) + " jobs and " + std::to_string(r.columns) + " columns");
            }
            const auto count = static_cast<std::size_t>(r.jobs);
            if (!landed(r.expert, count * 4) || !landed(r.ncols, count * 4) || !landed(r.record, count * 8)) { return false; }
            std::uint32_t used = 0;
            for (std::size_t j = 0; j < count; ++j) {
                const int columns = std::clamp(r.ncols[j], 0, kMaxCpuColumns);
                if (!landed(r.column[j], static_cast<std::size_t>(columns) * 4)) { return false; }
                for (int c = 0; c < columns; ++c) { used |= 1U << (r.column[j][c] & 31); }
            }
            for (int t = 0; t < kMessageColumns; ++t) {
                if ((used >> t & 1U) != 0U && !landed(x + static_cast<std::size_t>(t) * hidden, x_column)) { return false; }
            }
            return true;
        };
        // Empties a served message for the one after the next (miss_request.h), once its unused columns have landed too.
        const auto empty = [&](MissRequest& r, std::uint16_t* x) {
            const std::size_t count = static_cast<std::size_t>(r.jobs), bytes = static_cast<std::size_t>(r.columns) * x_column;
            if (!landed(x, bytes)) { return; }
            std::memset(x, 0xFF, bytes);
            std::memset(r.expert, 0xFF, count * sizeof(r.expert[0]));
            std::memset(r.ncols, 0xFF, count * sizeof(r.ncols[0]));
            std::memset(r.record, 0xFF, count * sizeof(r.record[0]));
            std::memset(r.column, 0xFF, count * sizeof(r.column[0]));
            std::memset(static_cast<void*>(&r.layer), 0xFF, kHeader);
        };
        while (!stop_.load(std::memory_order_acquire)) {
            if (reset_wanted()) {
                const std::uint32_t wanted = resets_wanted_.load(std::memory_order_acquire);
                seen                       = *volatile_sequence;
                std::memset(static_cast<void*>(message_), 0xFF, sizeof(MissRequest) * kMessageBuffers); // kMissingWord
                std::memset(message_x_, 0xFF, x_column * kMessageColumns * kMessageBuffers);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                resets_done_.store(wanted, std::memory_order_release);
                continue;
            }
            const std::uint32_t sequence = *volatile_sequence;
            *volatile_beat = ++beat;
            if (sequence == seen) {
                if (!idle) {
                    relax();
                    if (++polls % kIdleCheckPolls != 0) { continue; }
                }
                const auto now = std::chrono::steady_clock::now();
                if (wakes_.exchange(0, std::memory_order_acq_rel) != 0) {
                    last = now;
                    idle = false;
                    continue;
                }
                const auto quiet = now - last;
                if (quiet <= kIdleQuiet) { continue; }
                idle = true;
                idle_wait(quiet > kIdleDeep ? kIdleDeepWaitUs : kIdleWaitUs);
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            seen = sequence;
            const bool message = is_message(sequence);
            const int buffer   = message_buffer(sequence);
            MissRequest& r     = message ? message_[buffer] : *request_;
            std::uint16_t* const x = message ? message_x_ + static_cast<std::size_t>(buffer) * kMessageColumns * hidden : x_;
            if (message && !message_landed(r, x)) { continue; } // stopped or reset
            serving_layer        = r.layer;
            serving_jobs         = r.jobs;
            // A request for what is not there gets an error for an answer, and no address is formed from it.
            const bool valid   = request_valid(r, static_cast<int>(layers_.size()), jobs_, options_.experts,
                                               message ? kMessageColumns : kMaxCpuXColumns);
            const Layer& layer = layers_.at(valid ? static_cast<std::size_t>(r.layer) : 0U);
            const int count    = valid ? r.jobs : 0;
            // One request's experts (payload: layer << 32 | job count).
            const nvtx::ScopedRange compute_range(
                nvtx::Name::MoeCpuCompute, nvtx::Category::Moe,
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.layer)) << 32) | static_cast<std::uint32_t>(count));
            std::uint32_t status = valid ? 0U : static_cast<std::uint32_t>(EINVAL);
            ready.clear();
            read_jobs.clear();
            tickets.clear();
            for (int j = 0; j < count; ++j) {
                CpuExpertJob& job = jobs[static_cast<std::size_t>(j)];
                const auto expert = static_cast<std::uint64_t>(r.expert[j]);
                job.refs = r.tiered == 0 && layer.refs != nullptr ? layer.refs + expert * hidden : nullptr;
                // A tiered request's records are the tier's (tagged when compressed); the bank's may be CSF records.
                if (r.tiered != 0) {
                    if (!tiered_record(job, reinterpret_cast<const std::uint8_t*>(r.record[j]))) {
                        job.ncols = 0;
                        status    = EINVAL;
                        continue;
                    }
                } else if (!layer.records) {
                    job.ncols = 0;
                    status = EINVAL;
                    continue;
                } else {
                    job.record = layer.records + expert * layer.record_stride;
                    job.csf    = layer.csf != nullptr ? layer.csf + expert * table_words : nullptr;
                }
                job.ggml          = layer.ggml;
                // The 8-bit activation route: a GGUF bank's jobs take ggml_expert.h's a8 functions (a block-FP8
                // bank keeps its exact route), an NVFP4 bank's w4a8_expert.h's.
                job.a8            = r.a8 != 0 && (!layer.ggml.valid() || layer.ggml.gate_up != QType::FP8_E4M3FN_B128);
                // A W4A4 service's 16-bit request (Options::a16_requests): the exact W4A16 route over the decode
                // scalars; a W4A16 service's requests are all 16-bit (its own scales).
                job.a16           = r.a16 != 0 && options_.activation == ExpertActivation::kA4;
                job.scales        = layer.ggml.valid() || options_.mxfp4 ? ExpertScales{}
                                    : job.a16          ? (layer.decode_scales != nullptr ? layer.decode_scales[expert] : ExpertScales{})
                                                       : layer.scales[expert];
                job.ncols         = r.ncols[j];
                // The device publishes 1..kMaxCpuColumns columns (cpu_plan_body); any other count
                // would index past the job's x/y and the kernels' accumulators. An 8-bit request for an
                // NVFP4 bank this service was not set up for (Options::nvfp4_a8) has no route here.
                // An MXFP4 service takes both. A kA16 call sets MissRequest::a16 on every request; job.a16 is false
                // here (activation kA16).
                if (job.ncols < 1 || job.ncols > kMaxCpuColumns ||
                    (job.a8 && !layer.ggml.valid() && !options_.nvfp4_a8 && !options_.mxfp4) ||
                    (job.a16 && !options_.a16_requests)) {
                    job.ncols = 0;
                    status    = EINVAL;
                    continue;
                }
                job.lora    = layer.lora;
                job.expert  = r.expert[j];
                job.adapted = 0;
                for (int c = 0; c < job.ncols; ++c) {
                    const std::int32_t at = r.column[j][c];
                    if (layer.lora != nullptr && (at & kAdaptedColumn) != 0) { job.adapted |= 1U << c; }
                    job.x[c] = x + static_cast<std::size_t>(at & ~kAdaptedColumn) * hidden;
                    job.y[c] = y_ + (static_cast<std::size_t>(j) * kMaxCpuColumns + c) * hidden;
                }
                if (job.record != nullptr) {
                    ready.push_back(job);
                } else if (options_.records != nullptr) { // its read starts now, under the other jobs
                    read_jobs.push_back(j);
                    tickets.push_back(options_.records->demand(r.layer, static_cast<int>(expert)));
                } else {
                    status = ENOENT;
                }
            }
            const auto started = std::chrono::steady_clock::now();
            team.run(std::span<const CpuExpertJob>(ready.data(), ready.size()), {volatile_beat, &beat});
            if (!ready.empty()) {
                ready_columns.clear();
                const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                const auto arithmetic = [](const CpuExpertJob& job) {
                    return job.a8 ? CpuArithmetic::A8 : job.a16 ? CpuArithmetic::A16 : CpuArithmetic::Native;
                };
                auto kind = arithmetic(ready.front());
                for (const CpuExpertJob& job : ready) {
                    ready_columns.push_back(job.ncols);
                    if (arithmetic(job) != kind) { kind = CpuArithmetic::Mixed; }
                }
                speed_.add(ready_columns, seconds, kind);
            }
            // The experts that had to be read: those whose records are here are computed while the others' are on their way.
            taken.assign(read_jobs.size(), 0);
            for (std::size_t left = read_jobs.size(); left != 0;) {
                read.clear();
                const std::size_t before = left;
                for (std::size_t i = 0; i < read_jobs.size(); ++i) {
                    if (taken[i] != 0 || !options_.records->landed(tickets[i])) { continue; }
                    taken[i] = 1;
                    --left;
                    std::uint32_t st           = 0;
                    const std::uint8_t* record = options_.records->wait(tickets[i], st);
                    if (record == nullptr) {
                        status = st != 0 ? st : EIO;
                        continue;
                    }
                    CpuExpertJob job = jobs[static_cast<std::size_t>(read_jobs[i])];
                    if (!tiered_record(job, record)) {
                        status = EINVAL;
                        continue;
                    }
                    read.push_back(job);
                }
                if (left == before) {
                    *volatile_beat = ++beat;
                    relax();
                } else if (!read.empty()) {
                    team.run(std::span<const CpuExpertJob>(read.data(), read.size()), {volatile_beat, &beat});
                }
            }
            for (const std::uint32_t t : tickets) { options_.records->done(t); }
            *volatile_status = status;
            std::atomic_thread_fence(std::memory_order_release);
            *volatile_done = sequence;
            int experts = count;
            for (int j = 1; j < count; ++j) { experts -= r.expert[j] == r.expert[j - 1]; } // one job for every eight columns of an expert
            if (message) { empty(r, x); }
            served_.fetch_add(1, std::memory_order_relaxed);
            experts_.fetch_add(static_cast<std::uint64_t>(experts), std::memory_order_relaxed);
            serving_layer = -1;
            last          = std::chrono::steady_clock::now();
            polls         = 0;
            idle          = false;
        }
    } catch (const std::exception& error) {
        // A failed service never answers: the device wait ends after its timeout instead of hanging,
        // failure() tells the caller why, and on_failure reports it now.
        stopped(error.what());
    } catch (...) {
        stopped(nullptr);
    }
}

void CpuMissService::record_failure(std::string what) noexcept {
    try {
        const std::lock_guard<std::mutex> lock(failure_mutex_);
        failure_ = what.empty() ? std::string("unknown exception") : std::move(what);
    } catch (...) {}
}

std::string CpuMissService::failure() const {
    const std::lock_guard<std::mutex> lock(failure_mutex_);
    return failure_;
}

} // namespace infernix::ops::offloaded_moe
