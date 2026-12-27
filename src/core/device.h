#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace infernix {

// A CUDA call found no device memory (cudaErrorMemoryAllocation: an allocation, a kernel's first launch,
// which loads its module lazily, or WDDM paging an allocation back in for a stream's work). The error is
// not sticky: once the work already enqueued has drained (settle_after_memory_exhausted) the device is
// usable, so the caller gives up the unit of work that needed the memory and carries on. CUDA_CHECK
// throws it; every other CUDA error aborts the process, as a lost context cannot be recovered.
class DeviceMemoryExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// cudaSuccess returns; cudaErrorMemoryAllocation is reported, cleared from the thread's last error and
// thrown as DeviceMemoryExhausted; any other error is reported and aborts.
void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

// After a DeviceMemoryExhausted: waits for every stream's enqueued work and clears an out-of-memory
// error that work reports (the failed call's own, or an asynchronous one). True when the device is
// usable again; false (reported) when it reports any other error, or keeps reporting no memory.
[[nodiscard]] bool settle_after_memory_exhausted() noexcept;

namespace testing {
// How an injected shortage strikes (candidates IC-166). A real one comes in the last two ways: the driver refuses a call, whose
// work then never runs, or it takes the call and pages nothing in, which only a later wait reports.
enum class MemoryFault : std::uint8_t {
    After,  // the call has run and its work is enqueued; then its CUDA_CHECK throws
    Before, // its CUDA_CHECK throws in the call's place
    AtWait, // the call (a graph's launch, a kernel's through cudaLaunchKernelEx or a copy) is left out without a word, and the next wait
            // throws, also after a disarm. Not a fill: what it sets can be a length or an index of the next kernel, and none checks
            // every one it is given (QSA's counts), so a lost one can still end in an invalid access, which only a restart recovers
    FillAtWait, // the same for a fill (cudaMemsetAsync) alone: for the operators that must withstand it (the chunked GDN kernel)
};
// Fault injection for recovery tests: on the calling thread only, the `after`-th later CUDA_CHECK throws DeviceMemoryExhausted
// as if its call had found no device memory (After counts the calls that succeeded, AtWait the ones that enqueue work).
// 0 disarms. Other threads are never affected, so a test arms the thread that runs the work it targets.
void arm_memory_exhausted_here(std::uint64_t after, MemoryFault kind = MemoryFault::After) noexcept;
// Disarms every thread's countdown at once, from any thread: each armed thread's next CUDA_CHECK sees it and counts no
// further, so work that thread runs after the call is never failed by an earlier arming.
void disarm_memory_exhausted_everywhere() noexcept;
// DeviceMemoryExhausted thrown by that injection so far (all threads).
[[nodiscard]] std::uint64_t memory_exhausted_injections() noexcept;
} // namespace testing

// The reporter behind cuda_check and the CUDA cleanup paths: writes the bare line to stderr, then
// publishes the same text through the observer when one is installed (core/cuda_diagnostics.h).
void report_cuda_check_failure(const char* expr, const char* file, int line,
                               cudaError_t err) noexcept;
void report_cuda_cleanup_failure(const char* op, cudaError_t err) noexcept;

namespace detail {
// Nonzero only while a test has armed a fault that strikes in a call's place: the one word production reads.
inline std::atomic<std::uint32_t> cuda_calls_at_risk{0};
// Whether an armed fault leaves this call out (AtWait); throws where it strikes here.
[[nodiscard]] bool cuda_call_lost(const char* expr, const char* file, int line);
// Lives while this thread captures a CUDA Graph: a captured call does no work yet, so none is lost there.
struct CudaCapture {
    CudaCapture() noexcept;
    ~CudaCapture();
    CudaCapture(const CudaCapture&)            = delete;
    CudaCapture& operator=(const CudaCapture&) = delete;
};
} // namespace detail

// cudaEventQuery, for every poll behind which work counts as done: lost work (testing::MemoryFault::AtWait) is reported here as at a wait.
[[nodiscard]] cudaError_t event_state(cudaEvent_t event);

#define CUDA_CHECK(expr)                                                                                                  \
    ((::infernix::detail::cuda_calls_at_risk.load(std::memory_order_relaxed) != 0 &&                                       \
      ::infernix::detail::cuda_call_lost(#expr, __FILE__, __LINE__))                                                       \
         ? (void)0                                                                                                         \
         : ::infernix::cuda_check((expr), #expr, __FILE__, __LINE__))

// Non-owning execution facts passed to Ops whose launch policy depends on physical device
// capacity. DeviceContext remains the owner and authoritative source of both values.
struct DeviceExecutionView {
    cudaStream_t stream               = nullptr;
    std::int32_t multiprocessor_count = 0;

    [[nodiscard]] constexpr DeviceExecutionView
    on_stream(cudaStream_t target_stream) const noexcept {
        return {target_stream, multiprocessor_count};
    }
};

struct DeviceContext {
    int device                   = 0;
    cudaStream_t stream          = nullptr;
    cudaStream_t transfer_stream = nullptr;
    cudaDeviceProp props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    int compute_capability() const noexcept;
    int multiprocessor_count() const noexcept;
    DeviceExecutionView execution_view() const noexcept;
    std::size_t total_vram() const noexcept;
    const char* sync_mode() const;
    // Waits for the compute stream only. Work on transfer_stream is ordered separately: callers
    // that read what a transfer writes wait on its event or synchronize that stream themselves.
    void synchronize() const;
    // Submits queued work without waiting for it. On a batched driver model (WDDM) a launch can
    // otherwise sit in the command buffer until the next blocking call or launch.
    void flush() const;
    // Replaces `stream` with one of the device's greatest priority, so its kernels are placed before those that run
    // beside them on other streams. For a model's start: nothing may hold the old handle.
    void raise_stream_priority();
};

// Copies `bytes` from pinned host memory to device memory in stream order, read by the SMs
// through the host mapping (pinned allocations are device-accessible under UVA) rather than by a
// copy engine. Small per-round inputs then never queue behind bulk host-to-device transfers of
// other streams (for example expert promotions), which share the copy engine in FIFO order.
// The bytes are those of the source at the call, as a copy from pageable memory would take them: they are copied into
// a pinned staging ring (allocated by the first DeviceContext) and the kernel reads that copy, so the caller may
// rewrite its buffer as soon as this returns, whether or not the stream has reached the upload (a host a boundary
// ahead of the device restages its tables; ZL-01). An upload larger than 16 MiB is copied from pageable memory on the
// copy engine instead. A stream being captured records a node that reads `pinned_src` itself at each replay: the
// caller keeps it valid and current for every replay.
void upload_pinned(void* device_dst, const void* pinned_src, std::size_t bytes, cudaStream_t stream);
// The process's pinned staging ring of upload_pinned (one per process, allocated by the first DeviceContext).
inline constexpr std::size_t kUploadStagingRingBytes = 32ULL << 20;

// Where a kernel reports a fault instead of trapping (a bounded wait that passed its bound, an input
// outside its domain): it stores `value` into the mapped pinned `word` and lets its stream drain,
// and the word's owner reads it after the round and fails that round. A trap would lose the context
// and every lane with it, and on sm_120 one has hung the driver until a power cycle (Basalt #161).
// With a null word the fault goes unreported and the kernel's outputs are undefined.
struct DeviceFault {
    std::uint32_t* word = nullptr;
    std::uint32_t value = 0;
};

// upload_pinned behind a host gate: the copy waits in stream order until the pinned word
// `pinned_ready` equals the device word `device_expected` (staged earlier in stream order), so the
// host may write `pinned_src` after the launch and then release it with publish_pinned_word. The
// host's values must strictly increase, so a word left from an earlier round never matches.
// `bytes` and both buffers are 16-byte multiples/aligned. When `wait_stats` (device U64) is set,
// a wait that found the word unpublished adds its nanoseconds and 1 to the two words at
// `wait_stats + 2 * *wait_row` (row 0 when `wait_row` is null). A wait longer than `timeout_ns`
// reports `fault` and skips the copy: the bound is a producer bug's, not a slow read's.
inline constexpr std::uint64_t kPinnedGateTimeoutNs = 120ULL * 1000 * 1000 * 1000;
void upload_pinned_when(void* device_dst, const void* pinned_src, std::size_t bytes,
                        const std::uint32_t* pinned_ready, const std::uint32_t* device_expected,
                        std::uint64_t* wait_stats, const std::int32_t* wait_row, DeviceFault fault,
                        cudaStream_t stream, std::uint64_t timeout_ns = kPinnedGateTimeoutNs);

// Releases the gates waiting for `value`: orders every earlier store to pinned memory (including
// non-temporal ones) before the word's store.
void publish_pinned_word(std::uint32_t* pinned_ready, std::uint32_t value) noexcept;

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    CudaEventTimer(const DeviceContext& ctx, cudaStream_t stream);
    explicit CudaEventTimer(cudaStream_t stream); // the calling thread is bound to the stream's device
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    // Empty while the recorded stop has not completed on the device (never waits).
    [[nodiscard]] std::optional<float> try_elapsed_ms() const;
    // Waits for the recorded stop to complete, then the elapsed time (no new record).
    [[nodiscard]] float settled_elapsed_ms() const;
    float stop_ms();

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

// Reusable non-timing event for worker-driven asynchronous control transactions. The owning
// component records it after enqueueing one transfer batch and polls it from later boundaries.
class CudaCompletionEvent {
public:
    explicit CudaCompletionEvent(const DeviceContext& ctx);
    ~CudaCompletionEvent();

    CudaCompletionEvent(const CudaCompletionEvent&)            = delete;
    CudaCompletionEvent& operator=(const CudaCompletionEvent&) = delete;
    CudaCompletionEvent(CudaCompletionEvent&& other) noexcept;
    CudaCompletionEvent& operator=(CudaCompletionEvent&& other) noexcept;

    void record(cudaStream_t stream);
    // Capture a record node observable by the host while later graph nodes are still running.
    // Only call during stream capture; this event must outlive every graph referencing it.
    void record_external(cudaStream_t stream);
    void wait(cudaStream_t stream) const;
    [[nodiscard]] bool ready() const;
    void synchronize() const;

private:
    int device_        = 0;
    cudaEvent_t event_ = nullptr;
};

} // namespace infernix
