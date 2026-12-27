// The Engine worker's lifecycle helpers under host allocation failure and a stalled Engine (candidates RX-309,
// RX-311, RX-321, RX-322). The worker itself runs only with a Program, so what can fail the process or hide a
// request lives in these small pieces, each checked here with one-shot allocation faults and a synthetic clock:
//   - the failure text is read from the exception in place (no copy that can throw in a noexcept handler);
//   - a translated error falls back to a prepared one when its text cannot be built;
//   - Debug admission traces are not built without a reader, and a trace that cannot be built is dropped;
//   - the optional warm-up thread's launch failure is reported, not thrown;
//   - the no-progress stall keeps its origin across recovery retries.
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/progress_stall.h"
#include "runtime/engine/stop_request.h"
#include "runtime/engine/worker_lifecycle.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<long> g_allocations{0};
std::atomic<bool> g_fail_next{false};

} // namespace

void* operator new(std::size_t size) {
    if (g_fail_next.exchange(false)) { throw std::bad_alloc(); }
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* block = std::malloc(size != 0 ? size : 1)) { return block; }
    throw std::bad_alloc();
}
void operator delete(void* block) noexcept { std::free(block); }
void operator delete(void* block, std::size_t) noexcept { std::free(block); }

namespace {

using namespace infernix;
using namespace infernix::runtime;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

// A message that does not fit a small string, whose what() makes the next allocation fail: the host that
// has just run out of memory.
class ArmingError final : public std::exception {
public:
    const char* what() const noexcept override {
        g_fail_next.store(true);
        return "a failure message too long to be kept without a heap block of its own";
    }
};

void failure_text_is_read_in_place() {
    // The harness: copying such a message under the armed fault throws, as at the real worker's catch.
    bool copy_threw = false;
    try {
        throw ArmingError();
    } catch (const std::exception& e) {
        try {
            const std::string copy = e.what();
            (void)copy;
        } catch (const std::bad_alloc&) { copy_threw = true; }
    }
    g_fail_next.store(false);
    check(copy_threw, "the harness: copying the message under the fault throws");

    // The text reaches the publisher although the fault is armed (what() arms it): nothing was copied first.
    bool exact = false;
    with_failure_text(std::make_exception_ptr(ArmingError()), [&](const char* text) noexcept {
        exact = std::strcmp(text, "a failure message too long to be kept without a heap block of its own") == 0;
    });
    check(exact, "the failure text reaches the publisher unchanged");
    g_fail_next.store(false);

    // Whatever the publisher does under the fault, nothing escapes, and an unknown exception has a text.
    g_fail_next.store(false);
    std::string unknown;
    with_failure_text(std::make_exception_ptr(42), [&](const char* text) noexcept { unknown = text; });
    check(unknown == "unknown error", "a non-std exception has the literal text");

    // End to end: the production publisher under the armed fault returns normally.
    bool escaped = false;
    try {
        DiagnosticObserver observer;
        with_failure_text(std::make_exception_ptr(ArmingError()), [&](const char* text) noexcept {
            publish_diagnostic(observer, DiagnosticLevel::Debug, "%s: failed", text);
        });
    } catch (...) { escaped = true; }
    g_fail_next.store(false);
    check(!escaped, "publishing a failure under a host allocation fault does not throw");
}

void translated_error_falls_back() {
    const std::exception_ptr fallback = std::make_exception_ptr(std::runtime_error("prepared"));
    const std::exception_ptr built    = error_or(fallback, [] { return std::runtime_error("built"); });
    std::string what;
    try {
        std::rethrow_exception(built);
    } catch (const std::exception& e) { what = e.what(); }
    check(what == "built", "an error that can be built is the built one");

    g_fail_next.store(true);
    const std::exception_ptr taken = error_or(fallback, [] { return std::runtime_error(std::string(64, 'x')); });
    g_fail_next.store(false);
    check(taken == fallback, "an error whose text cannot be built is the prepared one");

    const std::exception_ptr thrown = error_or(fallback, []() -> std::runtime_error { throw std::logic_error("no"); });
    check(thrown == fallback, "an error whose building throws is the prepared one");
}

struct Recorder {
    std::vector<Diagnostic> shown;
    std::atomic<bool> debug_on{false};

    DiagnosticObserver observer(bool with_hook) {
        DiagnosticObserver result;
        result.callback = [this](const Diagnostic& d) { shown.push_back(d); };
        if (with_hook) { result.enabled = [this](DiagnosticLevel level) { return level != DiagnosticLevel::Debug || debug_on.load(); }; }
        return result;
    }
};

void disabled_trace_builds_nothing() {
    int built = 0;
    std::string last;
    const auto build = [&] {
        ++built;
        return std::string("admission req 13 fresh, prompt 8192: waits for a lane");
    };

    // No observer: Debug is discarded, so the line is never built and nothing allocates.
    DiagnosticObserver none;
    const long before = g_allocations.load();
    for (int i = 0; i < 1024; ++i) { publish_trace(none, last, build); }
    check(built == 0, "no observer: the trace is not built");
    check(g_allocations.load() == before, "no observer: the trace allocates nothing");
    check(last.empty(), "no observer: no line is kept");

    // An observer whose level hides Debug.
    Recorder recorder;
    const DiagnosticObserver hidden = recorder.observer(true);
    const long before_hidden        = g_allocations.load();
    for (int i = 0; i < 1024; ++i) { publish_trace(hidden, last, build); }
    check(built == 0 && recorder.shown.empty(), "Debug hidden by the observer: nothing built or shown");
    check(g_allocations.load() == before_hidden, "Debug hidden by the observer: no allocation");

    // The level changes while the Engine runs.
    recorder.debug_on.store(true);
    publish_trace(hidden, last, build);
    check(built == 1 && recorder.shown.size() == 1, "Debug turned on: the line is shown");
    check(!recorder.shown.empty() && recorder.shown[0].level == DiagnosticLevel::Debug &&
              recorder.shown[0].message == "admission req 13 fresh, prompt 8192: waits for a lane",
          "the shown line is the built one at Debug");
    publish_trace(hidden, last, build);
    check(recorder.shown.size() == 1, "an unchanged line is shown once");
    publish_trace(hidden, last, [] { return std::string("admission req 13 fresh, prompt 8192: bound"); });
    check(recorder.shown.size() == 2, "a changed line is shown again, in order");
    recorder.debug_on.store(false);
    publish_trace(hidden, last, [] { return std::string("another"); });
    check(recorder.shown.size() == 2, "Debug turned off again: nothing more is shown");

    // A callback without a level hook shows every level, as before.
    Recorder plain;
    std::string plain_last;
    publish_trace(plain.observer(false), plain_last, [] { return std::string("shown"); });
    check(plain.shown.size() == 1, "a callback without a hook shows Debug");

    // Info and above are never dropped for lack of an observer.
    check(diagnostic_enabled(none, DiagnosticLevel::Info) && !diagnostic_enabled(none, DiagnosticLevel::Debug),
          "without an observer Info is on and Debug off");
}

void trace_that_cannot_be_built_is_dropped() {
    Recorder recorder;
    recorder.debug_on.store(true);
    const DiagnosticObserver observer = recorder.observer(true);
    std::string last = "previous";
    bool escaped     = false;
    try {
        publish_trace(observer, last, [] {
            g_fail_next.store(true);
            return std::string(128, 'x');
        });
    } catch (...) { escaped = true; }
    g_fail_next.store(false);
    check(!escaped, "a formatting failure does not escape the trace");
    check(recorder.shown.empty() && last == "previous", "a dropped trace leaves the shown line as it was");

    escaped = false;
    try {
        publish_trace(observer, last, []() -> std::string { throw std::length_error("too long"); });
    } catch (...) { escaped = true; }
    check(!escaped, "any exception from the builder stays inside the trace");

    // A throwing level hook is treated as enabled and cannot fail the worker.
    DiagnosticObserver throwing;
    throwing.callback = [](const Diagnostic&) {};
    throwing.enabled  = [](DiagnosticLevel) -> bool { throw std::runtime_error("hook"); };
    escaped           = false;
    try {
        std::string line;
        publish_trace(throwing, line, [] { return std::string("x"); });
    } catch (...) { escaped = true; }
    check(!escaped, "a throwing level hook does not escape");
}

void optional_thread_launch_failure_is_reported() {
    std::thread slot;
    std::atomic<int> ran{0};
    check(try_start_thread(slot, [&] { ran.fetch_add(1); }), "an optional thread starts");
    check(slot.joinable(), "the started thread is held");
    slot.join();
    check(ran.load() == 1, "the started thread ran");

    testing::fail_next_optional_thread().store(true);
    std::thread failed;
    const bool started = try_start_thread(failed, [&] { ran.fetch_add(1); });
    check(!started, "a launch that fails is reported, not thrown");
    check(!failed.joinable() && ran.load() == 1, "a failed launch leaves no thread and runs nothing");
    check(!testing::fail_next_optional_thread().load(), "the launch fault is one-shot");

    check(try_start_thread(failed, [&] { ran.fetch_add(1); }), "the next launch succeeds");
    failed.join();
    check(ran.load() == 2, "and runs");
}

void stall_keeps_its_origin_across_retries() {
    using namespace std::chrono;
    using Clock                = ProgressStall::Clock;
    const Clock::time_point t0 = Clock::time_point{} + hours(1);
    const auto at              = [&](double s) { return t0 + duration_cast<Clock::duration>(duration<double>(s)); };
    const Clock::duration warning = seconds(60);
    const Clock::duration recover = seconds(120);

    ProgressStall stall;
    check(!stall.active() && stall.seconds(at(0)) == 0.0, "no stall at first");
    auto verdict = stall.observe(at(0), warning, recover);
    check(stall.active() && !verdict.warn && !verdict.recover, "the first held cycle starts the stall");
    verdict = stall.observe(at(30), warning, recover);
    check(!verdict.warn && !verdict.recover, "nothing is due at 30 s");
    verdict = stall.observe(at(60), warning, recover);
    check(verdict.warn && !verdict.recover, "the warning is due at 60 s");
    verdict = stall.observe(at(90), warning, recover);
    check(!verdict.warn, "the warning is reported once");

    // The first recovery attempt at 120 s, refused.
    verdict = stall.observe(at(120), warning, recover);
    check(verdict.recover && verdict.stalled == seconds(120), "recovery is due at 120 s");
    stall.attempted(at(120));
    check(std::abs(stall.seconds(at(120)) - 120.0) < 1e-6, "the gauge does not fall at the retry");
    check(std::abs(stall.seconds(at(121)) - 121.0) < 1e-6, "one second later it reads 121 s, not 1 s");
    verdict = stall.observe(at(121), warning, recover);
    check(!verdict.recover, "no second attempt right after the first");
    verdict = stall.observe(at(239), warning, recover);
    check(!verdict.recover, "none before a full interval has passed");
    verdict = stall.observe(at(240), warning, recover);
    check(verdict.recover && verdict.stalled == seconds(240), "the second attempt is due at 240 s, the stall 240 s old");
    stall.attempted(at(240));
    check(std::abs(stall.seconds(at(241)) - 241.0) < 1e-6, "the gauge reads 241 s after the second retry");

    // The first unit at 250 s: the message measures the whole stall.
    const auto lasted = stall.end(at(250));
    check(lasted && duration<double>(*lasted).count() == 250.0, "progress again after 250 s, not 10 s");
    check(!stall.active() && stall.seconds(at(251)) == 0.0, "the stall is over");

    // A successful recovery starts a new stall afresh.
    stall.observe(at(300), warning, recover);
    stall.observe(at(420), warning, recover);
    stall.attempted(at(420));
    stall.clear();
    check(!stall.active() && stall.seconds(at(421)) == 0.0, "a recovered stall leaves no gauge");
    verdict = stall.observe(at(421), warning, recover);
    check(!verdict.warn && !verdict.recover && stall.active(), "the next stall starts at the next held cycle");

    // An idle Engine ends a stall nobody was told of without a message.
    ProgressStall quiet;
    quiet.observe(at(0), warning, recover);
    quiet.observe(at(10), warning, recover);
    check(!quiet.end(at(20)), "a stall below the warning ends silently");

    // The prefix-cache save is not a stall: the origin and the retry deadline move past it.
    ProgressStall saved;
    saved.observe(at(0), warning, recover);
    saved.observe(at(120), warning, recover);
    saved.attempted(at(120));
    saved.exclude(seconds(30));
    check(std::abs(saved.seconds(at(150)) - 120.0) < 1e-6, "the save's 30 s are not counted");
    verdict = saved.observe(at(269), warning, recover);
    check(!verdict.recover, "the retry deadline moved with the save");
    verdict = saved.observe(at(270), warning, recover);
    check(verdict.recover, "and falls due 120 s after the attempt, plus the save");
}

// RX-356: a stop reaches the core before, and independent of, any diagnostic observer. A core fixture refuses
// submissions once stopped; an observer blocked in a diagnostic must not leave it accepting, for the caller or
// for a concurrent second stop.
void stop_reaches_core_while_observer_blocks() {
    struct Core {
        std::atomic<bool> accepting{true};
        void stop() noexcept { accepting = false; }
    } core;
    std::atomic<bool> requested{false};
    std::atomic<bool> release{false};
    std::atomic<bool> in_observer{false};
    infernix::DiagnosticObserver observer;
    observer.callback = [&](const infernix::Diagnostic&) {
        in_observer = true;
        while (!release) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    };
    // The Engine's stop and its destruction announcement, as Impl runs them.
    const auto stop = [&] {
        infernix::runtime::begin_stop(requested, [&] { core.stop(); });
    };
    std::thread first(stop);
    first.join();
    check(!core.accepting, "the first stop left the core accepting");
    core.accepting = true;
    // A second stop still reaches the core (idempotent, not a no-op once claimed).
    stop();
    check(!core.accepting, "a repeated stop did not reach the core");
    // The diagnostic runs only from the destruction path, after the stop: gated here, it blocks only itself.
    std::thread announce([&] {
        infernix::runtime::publish_diagnostic(observer, infernix::DiagnosticLevel::Info, "saving");
    });
    while (!in_observer) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    core.accepting = true;
    stop();
    check(!core.accepting, "a stop made while an observer was blocked did not reach the core");
    release = true;
    announce.join();
}

} // namespace

// With a case name (failure_text, error_fallback, disabled_trace, dropped_trace, thread_launch, stall, stop) only that
// case runs, as a crash in one must not hide the others.
int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const auto run         = [&](const char* name, void (*test)()) {
        if (only.empty() || only == name) { test(); }
    };
    run("failure_text", failure_text_is_read_in_place);
    run("error_fallback", translated_error_falls_back);
    run("disabled_trace", disabled_trace_builds_nothing);
    run("dropped_trace", trace_that_cannot_be_built_is_dropped);
    run("thread_launch", optional_thread_launch_failure_is_reported);
    run("stall", stall_keeps_its_origin_across_retries);
    run("stop", stop_reaches_core_while_observer_blocks);
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
