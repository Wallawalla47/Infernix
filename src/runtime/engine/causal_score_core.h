#pragma once

#include "core/device.h"
#include "core/launch_context.h"
#include "infernix/types/memory.h"
#include "infernix/types/prompt.h"
#include "infernix/types/score.h"
#include "infernix/types/stats.h"
#include "runtime/contract/program_features.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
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
                bind_launch_worker();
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
            // Waiting callers take the slot in the order they came. Until then their windows stay readable in
            // waiting_, so the running one can keep the beginning it shares with the next (expect_score).
            std::unique_lock queue_lock(queue_mutex_);
            waiting_.push_back(job.get());
            queue_cv_.wait(queue_lock, [&] { return stopping_ || (!active_ && waiting_.front() == job.get()); });
            waiting_.erase(std::find(waiting_.begin(), waiting_.end(), job.get()));
            if (failed_) { throw EngineStopping("the causal scoring engine could not recover from a failed score: restart it"); }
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

    // A failed score that could not be recovered from, not an orderly stop nor a call that failed alone.
    [[nodiscard]] bool has_failed() const {
        std::lock_guard lock(queue_mutex_);
        return failed_;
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

    static void fail(Job& job, const std::exception_ptr& error) noexcept {
        try {
            job.promise.set_exception(error);
        } catch (...) {}
    }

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
                    if constexpr (ModelContract::kFeatures.score_lookahead.built) {
                        std::lock_guard waiting(queue_mutex_);
                        const Job* next = waiting_.empty() ? nullptr : waiting_.front();
                        instance_.program->expect_score(job->prompt, job->first_target, job->options, next ? &next->prompt : nullptr,
                                                        next ? next->first_target : 0, next ? &next->options : nullptr);
                    }
                    result = instance_.program->causal_score(std::move(job->prompt),
                                                             job->first_target, job->options);
                }
                job->promise.set_value(std::move(result));
            } catch (const std::invalid_argument&) { // a refused request (RequestError among them): the Program is as it was
                fail(*job, std::current_exception());
            } catch (...) {
                const std::exception_ptr error = std::current_exception();
                auto cause                     = RecoveryCause::Unit;
                bool settled                   = true;
                try {
                    throw;
                } catch (const DeviceMemoryExhausted&) { // reported a second time by the recovery's own wait otherwise
                    cause   = RecoveryCause::MemoryShortage;
                    settled = settle_after_memory_exhausted();
                } catch (...) {}
                // As the generation core does after a failed unit: the CPU expert service's unread messages and what else the
                // score left half done go before the next one starts. A Program that cannot be recovered scores nothing more.
                bool recovered = false;
                {
                    std::scoped_lock lock(execution_mutex_);
                    recovered = settled && instance_.program->recover_after_failure(cause);
                }
                if (!recovered) {
                    std::lock_guard lock(queue_mutex_);
                    failed_ = stopping_ = true;
                }
                if (!recovered) { queue_cv_.notify_all(); }
                fail(*job, error);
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
    std::deque<const Job*> waiting_; // callers without the slot, first come first (queue_mutex_)
    bool active_ = false; // a call owns the slot, from its job's acceptance to its result (queue_mutex_)
    bool stopping_ = false;
    bool failed_   = false; // stopping_ because a failed score left a Program that cannot be recovered (queue_mutex_)
    std::thread worker_;
};

} // namespace infernix::runtime
