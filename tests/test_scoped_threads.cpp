// Threads started and joined through core/scoped_threads.h (candidates CU-07, RX-18): a start that the OS refuses (the
// thread-start fault seam) stops and joins the threads already started and lets its exception leave, so no joinable
// std::thread is destroyed (std::terminate) and the process survives.
//
// 1. ScopedThreads: the stop function runs once, before every thread is joined; a refused start (the third of four)
//    stops and joins the two started; try_start reports the refusal and leaves the started threads running.
// 2. Classes that start their workers through it, with the seam refusing a later worker: HostWorkerPool's constructor
//    throws std::system_error and a pool built afterwards runs work; DirectScratchFile's throws and leaves no scratch
//    file behind.
// 3. cpu_share: its bounds.

#include "core/direct_scratch_file.h"
#include "core/host_worker_pool.h"
#include "core/scoped_threads.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

namespace {

using infernix::ScopedThreads;
namespace seam = infernix::thread_testing;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Workers that wait until stopped, counting their exits.
struct Waiters {
    std::mutex mutex;
    std::condition_variable wake;
    bool stop = false;
    std::atomic<int> running{0}, exited{0}, stops{0};
    void body() {
        ++running;
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return stop; });
        ++exited;
    }
    std::function<void()> stopper() {
        return [this] {
            ++stops;
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            wake.notify_all();
        };
    }
};

void scoped_threads() {
    {
        Waiters w;
        {
            ScopedThreads threads(w.stopper());
            for (int i = 0; i < 4; ++i) { threads.start([&] { w.body(); }); }
            require(threads.size() == 4, "four threads started");
        }
        require(w.stops == 1 && w.exited == 4, "destruction stops once and joins every thread");
    }
    {
        Waiters w;
        ScopedThreads threads(w.stopper());
        seam::fail_start_after(2);
        bool refused = false;
        try {
            for (int i = 0; i < 4; ++i) { threads.start([&] { w.body(); }); }
        } catch (const std::system_error& error) {
            refused = error.code() == std::errc::resource_unavailable_try_again;
        }
        require(refused, "the third start is refused with resource_unavailable_try_again");
        require(w.stops == 1 && w.exited == 2 && threads.empty(),
                "a refused start stops and joins the two started: stops " + std::to_string(w.stops.load()) +
                    ", exited " + std::to_string(w.exited.load()));
        threads.join();
        require(w.stops == 1, "join after a refused start runs no second stop");
    }
    {
        Waiters w;
        ScopedThreads threads(w.stopper());
        seam::fail_start_after(1);
        require(threads.try_start([&] { w.body(); }) == nullptr, "the first try_start starts");
        require(threads.try_start([&] { w.body(); }) != nullptr, "the second try_start reports its refusal");
        require(threads.size() == 1 && w.stops == 0, "try_start leaves the started thread running");
        threads.join();
        require(w.exited == 1 && w.stops == 1, "join stops and joins it");
    }
    {
        ScopedThreads none([] { throw std::logic_error("no thread: no stop"); });
        none.join(); // nothing started: the stop function is not run
    }
}

void host_worker_pool() {
    seam::fail_start_after(2);
    bool refused = false;
    try {
        infernix::HostWorkerPool pool(4, 8);
    } catch (const std::system_error&) {
        refused = true;
    }
    require(refused, "HostWorkerPool: a refused third worker fails its constructor");
    seam::disarm();
    infernix::HostWorkerPool pool(4, 8);
    require(pool.submit([] { return 41 + 1; }).get() == 42, "a pool built afterwards runs work");
}

void direct_scratch_file() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("infernix_scoped_threads_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    seam::fail_start_after(3);
    bool refused = false;
    try {
        infernix::DirectScratchFile file(dir, 1 << 20, infernix::DirectScratchFile::Options{.read_depth = 4, .write_depth = 2});
    } catch (const std::system_error&) {
        refused = true;
    }
    seam::disarm();
    require(refused, "DirectScratchFile: a refused fourth I/O thread fails its constructor");
    std::size_t left = 0;
    for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(dir)) { ++left; }
    std::error_code error;
    std::filesystem::remove_all(dir, error);
    require(left == 0, "the refused scratch file is removed (" + std::to_string(left) + " files left)");
}

void cpu_share() {
    const unsigned hardware = std::thread::hardware_concurrency();
    const unsigned share    = infernix::cpu_share(4, 1, 8);
    require(share >= 1 && share <= 8, "cpu_share stays within its bounds");
    if (hardware >= 4 && hardware / 4 <= 8) { require(share == hardware / 4, "cpu_share is a quarter of the CPUs"); }
    require(infernix::cpu_share(0, 3, 3) == 3, "a zero divisor reads as one and the bounds hold");
}

} // namespace

int main() {
    try {
        scoped_threads();
        host_worker_pool();
        direct_scratch_file();
        cpu_share();
    } catch (const std::exception& error) {
        seam::disarm();
        std::fprintf(stderr, "scoped threads test: %s\n", error.what());
        return 1;
    }
    std::printf("scoped threads test: ok\n");
    return 0;
}
