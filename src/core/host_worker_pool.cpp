#include "core/host_worker_pool.h"

#include "core/scoped_threads.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace infernix {

struct HostWorkerPool::Impl {
    Impl(std::uint32_t thread_count, std::size_t capacity)
        : threads_count(thread_count), queue_capacity(capacity) {
        if (threads_count == 0) {
            throw std::invalid_argument("host worker count must be nonzero");
        }
        if (queue_capacity == 0) {
            throw std::invalid_argument("host worker queue capacity must be nonzero");
        }
        workers.reserve(threads_count);
        for (std::uint32_t index = 0; index < threads_count; ++index) { workers.start([this] { worker_loop(); }); }
    }

    ~Impl() { workers.join(); }

    void worker_loop() noexcept {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex);
                work_available.wait(lock, [this] { return stopping || !sources.empty(); });
                if (sources.empty()) { return; } // stopping
                // The next thread's turn; behind the others if it has more.
                sources.splice(sources.end(), sources, sources.begin());
                Source& source = sources.back();
                task           = std::move(source.tasks.front());
                source.tasks.pop_front();
                if (source.tasks.empty()) { sources.pop_back(); }
                ++active;
            }
            queue_space.notify_all(); // each waits for room in its own queue
            try {
                task();
            } catch (...) {
                // submit() wraps work in packaged_task, so an escaping exception means the
                // executor contract itself was violated.
                std::terminate();
            }
            {
                std::lock_guard lock(mutex);
                if (active == 0) { std::terminate(); }
                --active;
            }
        }
    }

    const std::uint32_t threads_count;
    const std::size_t queue_capacity;
    mutable std::mutex mutex;
    std::condition_variable work_available;
    std::condition_variable queue_space;
    // The submitting threads that have tasks waiting, the next to be served first.
    struct Source {
        std::thread::id thread;
        std::deque<std::function<void()>> tasks;
    };
    std::list<Source> sources;
    std::size_t active = 0;
    bool stopping      = false;
    // Last: destroyed first, after it has stopped and joined them.
    ScopedThreads workers{[this] {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        work_available.notify_all();
        queue_space.notify_all();
    }};
};

HostWorkerPool::HostWorkerPool(std::uint32_t threads, std::size_t queue_capacity)
    : impl_(std::make_unique<Impl>(threads, queue_capacity)) {}

HostWorkerPool::~HostWorkerPool() = default;

void HostWorkerPool::enqueue(std::function<void()> task, Checkpoint checkpoint) {
    if (!task) { throw std::invalid_argument("host worker task must not be empty"); }
    for (;;) {
        if (checkpoint) { checkpoint(); }
        std::unique_lock lock(impl_->mutex);
        if (impl_->stopping) { throw std::runtime_error("host worker pool is stopping"); }
        const std::thread::id self = std::this_thread::get_id();
        auto source                = std::ranges::find(impl_->sources, self, &Impl::Source::thread);
        if (source == impl_->sources.end() || source->tasks.size() < impl_->queue_capacity) {
            if (source == impl_->sources.end()) { // linked with its task: a source has one always
                std::list<Impl::Source> added;
                added.emplace_back().thread = self;
                added.back().tasks.push_back(std::move(task));
                impl_->sources.splice(impl_->sources.end(), added);
            } else {
                source->tasks.push_back(std::move(task));
            }
            lock.unlock();
            impl_->work_available.notify_one();
            return;
        }
        impl_->queue_space.wait_for(lock, std::chrono::milliseconds(10));
    }
}

HostWorkerPool::Snapshot HostWorkerPool::snapshot() const {
    std::lock_guard lock(impl_->mutex);
    std::size_t queued = 0;
    for (const Impl::Source& source : impl_->sources) { queued += source.tasks.size(); }
    return Snapshot{.threads = impl_->threads_count, .queued = queued, .active = impl_->active};
}

} // namespace infernix
