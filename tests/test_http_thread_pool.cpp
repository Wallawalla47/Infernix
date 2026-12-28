// cpp-httplib's worker pool (third_party/cpp-httplib/LOCAL_CHANGES.md, RX-1014) under allocation failures: a job that
// cannot be queued is refused, a dynamic worker that cannot be added leaves its job queued for the busy base worker,
// a retiring worker allocates nothing, and the pool still serves and shuts down cleanly. Old code ends the process
// (an exception out of enqueue, a joinable temporary thread destroyed, or a throw inside a worker).

#include "httplib.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <thread>

namespace {

// Allocations fail on purpose: `t_fail_after` counts down this thread's allocations (the Nth fails, then they succeed
// again); `g_fail_workers` fails every allocation of every thread but the test's own while it is set.
thread_local int t_fail_after  = -1;
thread_local bool t_test_thread = false;
std::atomic<bool> g_fail_workers{false};

void* allocate(std::size_t size) {
    if (t_fail_after >= 0 && t_fail_after-- == 0) { throw std::bad_alloc(); }
    if (!t_test_thread && g_fail_workers.load()) { throw std::bad_alloc(); }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (p == nullptr) { throw std::bad_alloc(); }
    return p;
}

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// A job that holds its worker until released.
struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool open = false;
    void wait() {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return open; });
    }
    void release() {
        {
            std::lock_guard lock(mutex);
            open = true;
        }
        cv.notify_all();
    }
};

template <class P>
bool eventually(P predicate) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > until) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

} // namespace

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    t_test_thread = true;
    for (int failing = 0; failing < 4; ++failing) {
        // One base worker, one dynamic worker allowed; the base worker is held by a job, so the next job needs a
        // dynamic worker. The allocation `failing` of that enqueue fails: the job node, or the dynamic worker's.
        httplib::ThreadPool pool(1, 2, 0, 1);
        Gate gate;
        std::atomic<int> ran{0};
        std::atomic<bool> started{false};
        check(pool.enqueue([&] { started = true; gate.wait(); ++ran; }), "the first job is queued");
        check(eventually([&] { return started.load(); }), "the first job holds the base worker");
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // the base worker is inside the job, not idle
        std::function<void()> job = [&] { ++ran; };
        bool queued = false;
        bool threw  = false;
        t_fail_after = failing;
        try {
            queued = pool.enqueue(std::move(job));
        } catch (...) { threw = true; }
        t_fail_after = -1;
        check(!threw, "an allocation failure does not leave enqueue as an exception");
        gate.release();
        if (queued) {
            check(eventually([&] { return ran.load() == 2; }), "a queued job runs once a worker is free");
        } else {
            check(eventually([&] { return ran.load() == 1; }), "a refused job does not run");
        }
        // The pool serves after the failure.
        check(pool.enqueue([&] { ++ran; }), "a later job is queued");
        check(eventually([&] { return ran.load() == (queued ? 3 : 2); }), "...and runs");
        pool.shutdown();
    }
    {
        // A dynamic worker retires (1 s idle) while every other thread's allocations fail: retiring allocates nothing.
        httplib::ThreadPool pool(1, 2, 0, 1);
        Gate gate;
        std::atomic<int> ran{0};
        check(pool.enqueue([&] { gate.wait(); }), "the holding job is queued");
        check(pool.enqueue([&] { ++ran; }), "a job for a dynamic worker is queued");
        check(eventually([&] { return ran.load() == 1; }), "the dynamic worker ran it");
        g_fail_workers = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1600)); // past the dynamic worker's idle timeout
        g_fail_workers = false;
        gate.release();
        check(pool.enqueue([&] { ++ran; }), "a job after the retirement is queued");
        check(eventually([&] { return ran.load() == 2; }), "...and runs");
        pool.shutdown();
    }
    { // Every worker holds an idle connection and one more waits: one of them gives way, not both, and none before (IC-161).
        httplib::ThreadPool pool(1, 2, 0, 1);
        std::atomic<int> idle{0}, gave{0}, served{0};
        std::atomic<bool> end{false};
        const auto connection = [&] {
            ++idle;
            while (!end) {
                if (httplib::ThreadPool::should_yield_idle()) {
                    ++gave;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        check(pool.enqueue(connection) && pool.enqueue(connection), "two idle connections");
        check(eventually([&] { return idle.load() == 2; }), "both workers hold one");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check(gave == 0, "an idle connection gave way to nobody");
        check(pool.enqueue([&] { ++served; }), "a third connection is queued");
        check(eventually([&] { return served.load() == 1; }), "no idle connection gave way");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        check(gave == 1, "more than one idle connection gave way to one");
        end = true;
        pool.shutdown();
        check(!httplib::ThreadPool::should_yield_idle(), "a thread outside a pool");
    }
    for (int round = 0; round < 200 && failures == 0; ++round) {
        // Two jobs at once for one idle worker: the first runs until the second has (RX-1015). With the idle worker counted for
        // both, the second waited for the first.
        httplib::ThreadPool pool(1, 2, 0, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1)); // the worker sleeps
        Gate gate;
        std::atomic<int> ran{0};
        check(pool.enqueue([&] { gate.wait(); ++ran; }) && pool.enqueue([&] { ++ran; gate.release(); }), "two jobs are queued");
        const bool both = eventually([&] { return ran.load() == 2; });
        check(both, "a job waited for one that a woken worker had taken");
        if (!both) { gate.release(); }
        pool.shutdown();
    }
    if (failures != 0) {
        std::printf("%d thread pool check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
