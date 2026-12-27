#pragma once

// A clock that stands still while the computer sleeps, for limits on how long something may take: std::chrono::steady_clock goes on
// in sleep on Windows (it is the performance counter), so a limit would strike at the first look after the resume. On Linux
// steady_clock is CLOCK_MONOTONIC, which stands still by itself.

#include <chrono>

#ifdef _WIN32
// As <windows.h> declares it (realtimeapiset.h), which this header does not pull in.
extern "C" __declspec(dllimport) int __stdcall QueryUnbiasedInterruptTime(unsigned long long* time);
#endif

namespace infernix {

struct AwakeClock {
    using duration                  = std::chrono::steady_clock::duration;
    using rep                       = duration::rep;
    using period                    = duration::period;
    using time_point                = std::chrono::time_point<AwakeClock>;
    static constexpr bool is_steady = true;

    // To about 16 ms.
    [[nodiscard]] static time_point now() noexcept {
#ifdef _WIN32
        unsigned long long hundred_ns = 0;
        (void)QueryUnbiasedInterruptTime(&hundred_ns);
        using Ticks = std::chrono::duration<long long, std::ratio<1, 10'000'000>>;
        return time_point(std::chrono::duration_cast<duration>(Ticks(static_cast<long long>(hundred_ns))));
#else
        return time_point(std::chrono::steady_clock::now().time_since_epoch());
#endif
    }
};

} // namespace infernix
