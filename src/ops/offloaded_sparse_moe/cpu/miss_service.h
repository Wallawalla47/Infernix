#pragma once

// The host side of CPU-served misses (docs/maintainer/qwen3_8-flash-next-design.md §10.3): a
// service thread watches the mapped request that moe_experts publishes for a layer call, computes
// the requested experts with the worker team (the service thread is worker 0) from the pinned
// expert banks, writes the BF16 outputs to mapped memory and answers with the request's sequence.
// The arithmetic is expert_forward's (A16: expert_forward_a16's, or expert_forward_a4r's under
// NarrowA16::kA4Residual; a request on the 8-bit activation route, MissRequest::a8: a GGUF bank's
// ggml_a8_expert_forward's, an NVFP4 W4A16 bank's expert_forward_a8's; an MXFP4 bank's, Options::mxfp4:
// mxfp4_up's and mxfp4_down's), so a CPU-served output equals the GPU's bit for bit.
//
// The service owns the mapped channel buffers and the device sequence counter. It must outlive
// every call that uses its channels, and its destructor must run only when no call is pending.

#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cpu/cpu_speed.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "ops/offloaded_sparse_moe/cpu/record_provider.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace infernix::ops::offloaded_moe {

class CpuMissService {
public:
    struct Layer {
        const std::uint8_t* records = nullptr; // pinned host bank, record_stride apart
        std::uint64_t record_stride = 0;
        // An NVFP4 bank of CSF records (csf_record.h): record e's table at csf + e * table words; null: expanded.
        const std::uint32_t* csf = nullptr;
        const ExpertScales* scales  = nullptr; // host [E] (NVFP4 banks; none for GGUF, block-FP8 and MXFP4 banks)
        GgmlExpertFormat ggml{};               // a GGUF bank: its records' formats (ggml_expert.h)
        // An MXFP4 bank whose down matrices are in the tall form (mxfp4_tall.h): its rows' references, host [E][H].
        const std::uint8_t* refs = nullptr;
        // Options::a16_requests: a W4A4 bank's W4A16 scalars (alpha = the stored multipliers), host [E], which its
        // 16-bit requests (MissRequest::a16) read in place of `scales`.
        const ExpertScales* decode_scales = nullptr;
        // The layer's low-rank expert factors in host memory (they outlive the service): an adapted column's y carries every term. Null: none.
        const ExpertLoraFactors* lora = nullptr;
    };
    struct Options {
        int workers     = 8;     // including the service thread
        int max_jobs    = 4;     // CPU-served experts per layer call, at most kMaxCpuJobs
        int max_columns = 64;    // calls with more columns stay on the GPU, at most kMaxCpuWideCallColumns
        int pcie_divisor = 3;    // misses / pcie_divisor stay on the GPU stage (0: none)
        int one_column_divisor = 0; // one-column calls' divisor instead (0: pcie_divisor)
        int pcie_share = 0;      // > 0: (misses * pcie_share) >> 8 stay on the GPU stage instead (MoeCpuChannel)
        int max_job_columns = kMaxCpuColumns; // misses with more columns stay on the GPU
        int wide_from   = 0;     // calls of at least this many columns (0: none) take wide_jobs as their cap
        int wide_jobs   = 0;     // prefill assist cap, at most kMaxCpuJobs
        int assist_share = 0;    // > 0: an assisted call keeps (misses * assist_share) >> 8 on the stage (MoeCpuChannel)
        int assist_share_wide = 0; // MoeCpuChannel: the share reached at max_columns, from assist_ramp_from columns
        int assist_ramp_from  = 0; // (0: assist_share at every width)
        int spin_iterations = 1 << 16; // the team's pauses between requests before it parks (CpuExpertTeam)
        // Optional: the logical CPUs (a mask, bit i: CPU i) worker i may run on; 0 or a missing entry
        // leaves it unpinned (worker 0 is the service thread).
        std::vector<std::uint64_t> cpus;
        // The arithmetic of every layer's experts; it must equal the calls' MoeExpertSource::activation.
        ExpertActivation activation = ExpertActivation::kA4;
        // The arithmetic of A16 jobs (exact, or expert-a4-residual-decode's two terms); it must equal
        // the calls' MoeExpertSource::narrow_a16, which moe_experts checks through the channel.
        NarrowA16 narrow_a16 = NarrowA16::kExact;
        // --a8-activations: GGUF banks' calls may publish 8-bit activation requests (MissRequest::a8); it must
        // equal the calls' MoeGgmlBank::a8, which moe_experts checks through the channel (MoeCpuChannel::a8).
        bool ggml_a8 = false;
        // --a8-activations: NVFP4 W4A16 banks' calls (activation kA16) may publish 8-bit activation requests
        // (MissRequest::a8), whose jobs take w4a8_expert.h's route; it must equal those calls' choice. Without it
        // such a request is answered with EINVAL in the status word.
        bool nvfp4_a8 = false;
        // W4A4 banks (activation kA4) whose decode and verification calls run W4A16 (Qwen4Exp's MoeConfig::a16_decode):
        // those calls' requests (MissRequest::a16) take the exact W4A16 route over every layer's decode_scales; the
        // other requests stay W4A4. Without it such a request is answered with EINVAL in the status word.
        bool a16_requests = false;
        // Every layer is an MXFP4 bank (mxfp4_expert_rg16_v1: Mistral 5's, shape kMistral5Shape, activation kA16, exact
        // A16 requests only), whose routed experts' clamped ReLU² takes this clamp scale. The calls' MoeGgmlBank::relu2
        // table must be mxfp4_relu2_table of the same clamp: moe_experts checks the geometry, which no other bank
        // kind has, not the table.
        bool mxfp4 = false;
        float mxfp4_clamp = 16.0F;
        // Every layer's expert geometry; it must equal the calls' MoeExpertSource::shape (another
        // registered one than Flash-Next's for NVFP4 A16 banks, fp8_shape for block-FP8 banks, kMistral5Shape for
        // MXFP4 banks).
        ExpertShape shape = kFlashNextShape;
        // The experts of a layer; a request for another is refused (request_valid). 0: not said.
        int experts = 0;
        // Tiered requests (design §19.3.7): a job without a record pointer is read through `records`
        // (demanded before the other jobs run, computed after them); without a provider, or when a
        // read fails, the request is answered with an errno in the status word. The service keeps its
        // heartbeat word changing while it waits for a record and as its team completes work items,
        // so the device waits as long as the request makes progress.
        RecordProvider* records = nullptr;
        // Tiered records may be the SSD tier's compressed slots of this pitch (MoeExpertSource::host_csf_pitch): a
        // record address with bit 0 set (csf::kTag), in a request or from `records`, has its table in its slot's
        // tail. 0: every tiered record is expanded.
        std::uint64_t tier_csf_pitch = 0;
        // Called once, on the service thread, when the thread stops serving, with failure()'s text
        // (the request it was serving and the exception). It must be safe to call from that
        // thread; its own exceptions are ignored.
        std::function<void(const std::string&)> on_failure;
    };

    // Bytes in the aligned request, BF16 input/output buffers
    // and host completion line. Does not include the device sequence.
    [[nodiscard]] static constexpr std::size_t mapped_bytes(ExpertShape shape, int max_jobs, bool wide) {
        return (1 + kMessageBuffers) * sizeof(MissRequest) + 64 + sizeof(std::uint16_t) * shape.hidden *
                   (kMaxCpuXColumns + kMessageBuffers * kMessageColumns + (wide ? kMaxCpuJobs : max_jobs) * kMaxCpuColumns);
    }

    CpuMissService(std::vector<Layer> layers, Options options);
    ~CpuMissService();
    CpuMissService(const CpuMissService&)            = delete;
    CpuMissService& operator=(const CpuMissService&) = delete;

    [[nodiscard]] MoeCpuChannel channel(int layer) const;
    [[nodiscard]] std::uint64_t served_requests() const noexcept { return served_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t served_experts() const noexcept { return experts_.load(std::memory_order_relaxed); }
    // Why the service thread stopped serving; empty while it serves. The device's wait for an
    // answer then times out (kErrorHostSilent) on every later call, so the caller treats a failed
    // service as fatal and reports this cause.
    [[nodiscard]] std::string failure() const;
    // A round that may hand the service requests is about to be enqueued: an idle service thread
    // wakes now and spins again. Requests are served without it too, only later: after 20 ms
    // without a request or a wake() the thread idles in timed waits (kIdleWaitUs; kIdleDeepWaitUs
    // once the quiet stretch passes 1 s) that this ends at once (Windows: an event beside a
    // high-resolution timer; Linux: a futex on the wake count). A spinning thread is not signalled:
    // it sees the count at its next check, so this costs no system call while the service is busy.
    void wake() const noexcept;
    // After a failed round, with the device idle (every request it published is visible here): the service thread drops
    // whatever request or message it still waits for, passes over those it never took and empties both message buffers, so
    // the next round's messages meet the state miss_request.h promises. A device that gave up on a stalled service leaves
    // messages the service never served, whose words a later message would be read with. Waits for the thread at most
    // `bound`; false when it did not answer or has stopped: the channel is then unusable.
    [[nodiscard]] bool reset(std::chrono::nanoseconds bound = kResetBound) noexcept;
    // A round's own bound on an answer (kHeartbeatTimeoutNs * kHostAnswerBoundFactor).
    static constexpr std::chrono::nanoseconds kResetBound = std::chrono::seconds(60);
    // The team's speed against the caller's reference rates (CpuSpeed): each request's experts with their records in
    // memory are timed as the team computes them (tier reads excluded). Before set_reference_rates, 1.
    void set_reference_rates(double expert_rate, double column_rate, CpuArithmetic arithmetic) noexcept {
        speed_.set_reference(expert_rate, column_rate, arithmetic);
    }
    // Observed over predicted time: above 1 the team is slower than its reference rates.
    [[nodiscard]] double time_ratio() const noexcept { return speed_.ratio(); }
    [[nodiscard]] double whole_time_ratio() const noexcept { return speed_.whole_ratio(); } // CpuSpeed::whole_ratio

private:
    // The idle waits (idle_wait): the latency a request pays when it arrives at a waiting service without a
    // wake() first, so both stay far below a decode step. Windows, FP4-Local (2026-12-03): a loaded server left idle
    // takes 0.5-0.8 % of a core as a whole process, and decode is level with the waits before 2de5accbb / 1da0bdd54
    // (those 0.998x at pp512 / pp4096 + tg256, within the runs' 1.2 % / 3.4 % spread).
    static constexpr std::uint32_t kIdleWaitUs     = 50;
    static constexpr std::uint32_t kIdleDeepWaitUs = 1000;

    void serve();
    // Frees the mapped and device words and the wait handles (whichever were taken): the destructor's, and a
    // constructor's that throws partway.
    void release() noexcept;
    // One timed wait, ended early by wake(); none when a wake() is already pending.
    void idle_wait(std::uint32_t microseconds) noexcept;
    void record_failure(std::string what) noexcept;

    std::vector<Layer> layers_;
    Options options_;
    MissRequest* request_ = nullptr; // mapped
    std::uint16_t* x_     = nullptr; // mapped BF16 [H, kMaxCpuXColumns], H = options_.shape.hidden
    MissRequest* message_ = nullptr; // mapped [kMessageBuffers]
    std::uint16_t* message_x_ = nullptr; // mapped BF16 [H, kMessageColumns, kMessageBuffers]
    std::uint16_t* y_     = nullptr; // mapped BF16 [H, max(max_jobs, wide_jobs) * kMaxCpuColumns]
    int jobs_             = 0;       // max(max_jobs, wide_jobs)
    std::uint32_t* done_  = nullptr; // mapped
    std::uint32_t* status_ = nullptr; // mapped, beside done_
    std::uint32_t* heartbeat_ = nullptr; // mapped, beside status_: advanced while the service thread lives
    std::uint32_t* sequence_ = nullptr; // device
    std::atomic<bool> stop_{false};
    std::atomic<std::uint32_t> resets_wanted_{0}, resets_done_{0}; // reset(): asked for, and carried out by the thread
    std::atomic<bool> stopped_{false};                             // the thread serves no more
    // wake() calls the service thread has not seen yet; on Linux also the futex word idle_wait sleeps on.
    mutable std::atomic<std::uint32_t> wakes_{0};
    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t) &&
                  std::atomic<std::uint32_t>::is_always_lock_free);
    std::atomic<bool> sleeping_{false};      // the service thread is in (or entering) an idle_wait
    void* wake_event_ = nullptr;             // Windows: auto-reset event wake() signals
    void* idle_timer_ = nullptr;             // Windows: the idle wait's high-resolution timer
    std::atomic<std::uint64_t> served_{0}, experts_{0};
    CpuSpeed speed_;
    mutable std::mutex failure_mutex_;
    std::string failure_;
    std::thread thread_;
};

} // namespace infernix::ops::offloaded_moe
