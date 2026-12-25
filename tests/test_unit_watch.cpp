// serve/unit_watch.h: when a unit of the Engine that does not return is reported, and when the process gives it up.

#include "serve/unit_watch.h"

#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using infernix::serve::UnitWatch;
using Verdict = UnitWatch::Verdict;
using Percent = std::optional<std::uint32_t>;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// A unit of `seconds`, looked at once a second; `gpu` gives the GPU's utilization at each age. The ages of the verdicts.
struct Seen {
    int warned = -1, lost = -1;
    int warnings = 0;
};
template <class Gpu>
Seen watch(UnitWatch& units, int seconds, Gpu&& gpu) {
    Seen seen;
    const auto start = UnitWatch::Clock::time_point{} + std::chrono::hours(1);
    for (int age = 0; age <= seconds; ++age) {
        switch (units.observe(age, gpu(age), start + std::chrono::seconds(age))) {
        case Verdict::None: break;
        case Verdict::Warn:
            seen.warned = age;
            ++seen.warnings;
            break;
        case Verdict::Lost: seen.lost = age; return seen;
        }
    }
    return seen;
}

void run() {
    UnitWatch units;
    const auto idle = [](int) { return Percent(0); };

    // Between units, and in ordinary ones, whatever the GPU does.
    require(watch(units, 29, idle).warnings == 0, "an ordinary unit was reported");

    // The wait that never ends: a warning, then the end, once the GPU has rested long enough.
    Seen seen = watch(units, 600, idle);
    require(seen.warned == 30 && seen.warnings == 1 && seen.lost == 120, "a lost unit was not given up after its bound");

    // Long work: the GPU is busy, so only the warning. Neither without readings.
    units = {};
    seen  = watch(units, 600, [](int) { return Percent(100); });
    require(seen.warnings == 1 && seen.lost < 0, "a unit the GPU works on was given up");
    units = {};
    seen  = watch(units, 600, [](int) { return Percent(); });
    require(seen.warnings == 1 && seen.lost < 0, "a unit was given up without a reading of the GPU");

    // The rest must be unbroken: one reading of work starts it again.
    units = {};
    seen  = watch(units, 600, [](int age) { return Percent(age % 15 == 0 ? 3 : 0); });
    require(seen.lost < 0, "a GPU that works now and then was taken for idle");
    units = {};
    seen  = watch(units, 600, [](int age) { return Percent(age < 200 ? 100 : 0); });
    require(seen.lost == 220, "the GPU's rest was not measured from its last work");

    // A unit that returned after its warning: the next one is judged afresh.
    units = {};
    require(watch(units, 60, idle).warnings == 1 && units.observe(0.0, 0, {}) == Verdict::None && watch(units, 60, idle).warnings == 1,
            "a later long unit was not reported");
}

} // namespace

int main() {
    try {
        run();
        std::puts("ok");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
