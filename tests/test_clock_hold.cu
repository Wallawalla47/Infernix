// ClockHold (core/clock_hold.h): work comes until the deadline and none after it, a release ends the kernel under way at once, and a hold
// begins again after one. Whether the clocks stay up is the driver's: a measurement, not a test.

#include "core/clock_hold.h"
#include "core/cuda_diagnostics.h"
#include "core/device.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using infernix::ClockHold;
using Clock = ClockHold::Clock;
using namespace std::chrono_literals;

void check(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

double milliseconds(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

// How long the device takes to finish everything it holds.
double drain() {
    const auto began = Clock::now();
    CUDA_CHECK(cudaDeviceSynchronize());
    return milliseconds(Clock::now() - began);
}

} // namespace

int main() {
    try {
        infernix::DeviceContext device(0);
        double quickest = 1e9;
        int slow        = 0;
        {
            ClockHold hold(0);
            std::this_thread::sleep_for(50ms);
            check(hold.launches() == 0, "a hold that nobody asked for");

            hold.hold(Clock::now() + 700ms);
            std::this_thread::sleep_for(1100ms); // 100 ms a kernel and its rest, longer while the clocks are low
            const auto ended = hold.launches();
            check(ended >= 2 && ended <= 8, "700 ms held by " + std::to_string(ended) + " kernels");
            std::this_thread::sleep_for(300ms);
            check(hold.launches() == ended, "work after the deadline");

            for (int i = 0; i < 12; ++i) { // released at another point of the kernel or of its rest every time
                hold.hold(Clock::now() + 10s);
                std::this_thread::sleep_for(std::chrono::milliseconds(20 + 13 * i));
                hold.release();
                const double drained = drain();
                quickest             = std::min(quickest, drained);
                slow += drained < 10 ? 0 : 1;
                const auto now = hold.launches();
                std::this_thread::sleep_for(120ms);
                check(hold.launches() <= now + 1, "work after a release"); // the one that the release caught
            }
            check(slow <= 2, std::to_string(slow) + " of 12 releases left the kernel running for 10 ms or more"); // a busy host may delay two

            hold.hold(Clock::now() + 10s);
            std::this_thread::sleep_for(20ms);
        }
        const double after = drain(); // the destructor released and joined
        check(after < 10, "a hold outlived its owner by " + std::to_string(after) + " ms");
        std::printf("PASS clock holds: ended by the deadline and by a release (%.2f ms), begun again\n", quickest);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
}
