// The PC stays awake while something runs (product/keep_awake): one request to the system with the first piece of work, withdrawn
// once the last has been over for a while, kept through a gap between two; and on Windows the system then reports that it is held.
// Nothing here changes a power setting, and nothing waits for the PC to sleep.
#include "serve/keep_awake.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
extern "C" LONG __stdcall CallNtPowerInformation(int, void*, ULONG, void*, ULONG);
#endif

namespace {

using infernix::serve::KeepAwake;
using namespace std::chrono_literals;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

template <class Done>
bool until(Done done, std::chrono::milliseconds limit = 5000ms) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < end) { std::this_thread::sleep_for(2ms); }
    return done();
}

struct Calls {
    std::atomic<int> made{0}, withdrawn{0};
    bool grants = true;
    KeepAwake::Request request() {
        return [this](bool on) {
            ++(on ? made : withdrawn);
            return grants;
        };
    }
};

} // namespace

int main() {
    {
        Calls calls;
        KeepAwake keep(150ms, calls.request());
        check(!keep.awake() && calls.made == 0, "nothing runs, nothing is asked for");
        {
            const KeepAwake::Hold first = keep.hold();
            KeepAwake::Hold second      = keep.hold();
            check(keep.awake() && calls.made == 1, "two pieces of work make one request");
            second = {};
            std::this_thread::sleep_for(250ms);
            check(keep.awake() && calls.withdrawn == 0, "the request was withdrawn while a piece of work ran");
        }
        check(keep.awake(), "the request ends with the last piece of work, not a while after it");
        {
            const KeepAwake::Hold next = keep.hold(); // the agent's next request, within the while
            check(calls.made == 1, "a gap between two requests made another request");
        }
        check(until([&] { return !keep.awake(); }) && calls.made == 1 && calls.withdrawn == 1, "the request was not withdrawn once");
        const KeepAwake::Hold again = keep.hold();
        check(keep.awake() && calls.made == 2, "work after a rest makes no request");
    }
    {
        // Work that outlives its owner (a response still being sent when the server stops).
        Calls calls;
        auto keep            = std::make_unique<KeepAwake>(1h, calls.request());
        KeepAwake::Hold late = keep->hold();
        keep.reset();
        check(calls.made == 1 && calls.withdrawn == 1, "an owner that ends leaves its request standing");
        late = {};
        check(calls.withdrawn == 1, "a hold that outlived its owner withdrew something");
    }
    {
        // Where the system refuses, or has no such request, work runs all the same.
        Calls calls;
        calls.grants = false;
        KeepAwake refused(1ms, calls.request()), none(1ms, {});
        const KeepAwake::Hold a = refused.hold(), b = none.hold();
        check(!refused.awake() && !none.awake(), "a refused request counts as made");
    }
    {
        std::atomic<int> attempts{0}, withdrawals{0};
        KeepAwake keep(1ms, [&](bool on) {
            if (on) { return ++attempts >= 3; }
            ++withdrawals;
            return true;
        });
        auto work = keep.hold();
        check(until([&] { return keep.awake(); }) && attempts == 3, "one hold must retry acquisition");
        work = {};
        check(until([&] { return withdrawals == 1; }), "withdraw the retried grant once");
    }
    {
        Calls calls;
        calls.grants = false;
        KeepAwake keep(1ms, calls.request());
        { auto work = keep.hold(); }
        const int tries = calls.made;
        std::this_thread::sleep_for(60ms);
        check(tries == calls.made && calls.withdrawn == 0, "obsolete acquisition retried");
    }
    {
        // A withdrawal the system refuses is tried again, and until one is granted no second request is made.
        std::atomic<int> made{0}, standing{0}, attempts{0}, refusals{2};
        const auto flaky = [&](bool on) {
            if (on) {
                ++made;
                ++standing;
                return true;
            }
            ++attempts;
            if (refusals.load() > 0) {
                --refusals;
                return false;
            }
            --standing;
            return true;
        };
        {
            KeepAwake keep(1ms, flaky);
            { const KeepAwake::Hold work = keep.hold(); }
            check(until([&] { return standing == 0; }) && until([&] { return !keep.awake(); }) && made == 1,
                  "a refused withdrawal was taken as made");
            refusals = 1'000'000; // the system never grants one
            { const KeepAwake::Hold work = keep.hold(); }
            check(until([&] { return attempts >= 5; }) && keep.awake(), "a refused withdrawal was not tried again");
            const int tried = attempts;
            { const KeepAwake::Hold work = keep.hold(); }
            std::this_thread::sleep_for(100ms);
            check(made == 2 && attempts - tried < 8, "a standing request was made again, or retried without a pause");
        } // and the owner ends without waiting for a grant
    }
#ifdef _WIN32
    {
        constexpr int kSystemExecutionState = 16;
        const auto held = [] {
            ULONG state = 0;
            return CallNtPowerInformation(kSystemExecutionState, nullptr, 0, &state, sizeof(state)) == 0 && (state & ES_SYSTEM_REQUIRED) != 0;
        };
        const bool before = held(); // another program's request, a playing video say
        KeepAwake keep(1ms);
        {
            const KeepAwake::Hold work = keep.hold();
            check(keep.awake() && until(held), "Windows does not report the system as required while work runs");
        }
        check(until([&] { return !keep.awake(); }), "the request to Windows was not withdrawn");
        if (!before) { check(until([&] { return !held(); }), "Windows reports the system as required after the work"); }
    }
#endif
    if (failures != 0) { return 1; }
    std::cout << "keep awake: ok\n";
    return 0;
}
