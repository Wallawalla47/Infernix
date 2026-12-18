#pragma once

#include "core/device.h"
#include "infernix/types.h"
#include "runtime/engine/kv_capacity.h"

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::runtime {

// Single-owner execution core for offline causal scoring. It deliberately has no request queue,
// Scheduler, ResourceManager, continuation catalog, or batching policy.
template <class Instance>
class CausalScoreCore {
public:
    using ModelContract  = typename Instance::ModelContract;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;

    CausalScoreCore(Instance& instance, DeviceContext& device)
        : instance_(instance), device_(device) {
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~CausalScoreCore() noexcept {
        stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    // Refuses new calls; a call already accepted still completes.
    void stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    CausalScoreCore(const CausalScoreCore&)            = delete;
    CausalScoreCore& operator=(const CausalScoreCore&) = delete;

    [[nodiscard]] ScoreResult score(PreparedPrompt prompt, std::uint32_t first_target,
                                    ScoreOptions options) {
        // One synchronous public call owns the sole job slot until its result is delivered. A caller waiting for the
        // slot owns no job, so a stop refuses it at once instead of after the accepted score finishes (RX-1122).
        auto job                        = std::make_unique<Job>();
        job->prompt                     = std::move(prompt);
        job->first_target               = first_target;
        job->options                    = std::move(options);
        std::future<ScoreResult> result = job->promise.get_future();
        {
            std::unique_lock queue_lock(queue_mutex_);
            queue_cv_.wait(queue_lock, [&] { return stopping_ || !active_; });
            if (stopping_) { throw EngineStopping("causal scoring engine is stopping"); }
            active_ = true;
            job_    = std::move(job);
        }
        struct Slot {
            CausalScoreCore& core;
            ~Slot() {
                {
                    std::lock_guard lock(core.queue_mutex_);
                    core.active_ = false;
                }
                core.queue_cv_.notify_all();
            }
        } slot{*this};
        queue_cv_.notify_all();
        return result.get();
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        return with_kv_capacity(instance_.program->memory_summary(), instance_.kv_capacity_resolution);
    }

    [[nodiscard]] RuntimeStats runtime_stats() const noexcept { return {}; }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    struct Job {
        PreparedPrompt prompt;
        std::uint32_t first_target = 0;
        ScoreOptions options;
        std::promise<ScoreResult> promise;
    };

    void worker_loop() noexcept {
        for (;;) {
            std::unique_ptr<Job> job;
            {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait(lock, [&] { return stopping_ || job_ != nullptr; });
                if (job_ == nullptr) {
                    if (stopping_) { return; }
                    continue;
                }
                job = std::move(job_);
            }
            try {
                ScoreResult result;
                {
                    std::scoped_lock lock(execution_mutex_);
                    result = instance_.program->causal_score(std::move(job->prompt),
                                                             job->first_target, job->options);
                }
                job->promise.set_value(std::move(result));
            } catch (...) {
                try {
                    job->promise.set_exception(std::current_exception());
                } catch (...) {}
            }
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    // Recursive: the worker publishes diagnostics while it holds it, and an observer may call memory_summary or
    // reset_memory_peaks from that callback on the same thread (RX-1235: a plain mutex deadlocked the worker).
    mutable std::recursive_mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_; // the worker's job and the callers' slot
    std::unique_ptr<Job> job_;
    bool active_ = false; // a call owns the slot, from its job's acceptance to its result (queue_mutex_)
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace infernix::runtime
