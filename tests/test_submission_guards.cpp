// The Engine's submission guards (runtime/engine/submission_guards.h): the explicit-deadline rule that Engine::submit's
// queue-free zero-output answer shares with EngineCore::submit (RX-452), and the row-local seal of a cancelled lane's
// final output that both cancellation sites use (RX-451). The worker around them needs a Program, so the engine-level
// cases are in the real tests.
#include "runtime/contract/request.h"
#include "runtime/engine/submission_guards.h"

#include <chrono>
#include <iostream>
#include <new>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
using infernix::runtime::explicit_deadline_expired;
using infernix::runtime::preview_cancelled_terminal;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

// An output session whose terminal preview fails with `failure` (when set) after staging part of the preview.
struct FakeOutput {
    int previews           = 0;
    int discards           = 0;
    bool staged            = false;
    bool throw_bad_alloc   = false;
    bool throw_logic_error = false;

    infernix::runtime::OutputDecision preview_terminal(infernix::FinishReason reason) {
        ++previews;
        staged = true;
        if (throw_bad_alloc) { throw std::bad_alloc(); }
        if (throw_logic_error) { throw std::logic_error("output session is already terminal"); }
        return infernix::runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
    }
    void discard_preview() {
        ++discards;
        staged = false;
    }
};

} // namespace

int main() {
    // Deadlines: an explicit one at or before now is expired; a future one and the default (none) are not.
    const auto now = Clock::now();
    check(explicit_deadline_expired(now, now - std::chrono::seconds(1)), "past deadline not expired");
    check(explicit_deadline_expired(now, now), "deadline equal to now not expired");
    check(!explicit_deadline_expired(now, now + std::chrono::seconds(1)), "future deadline expired");
    check(!explicit_deadline_expired(now, Clock::time_point{}), "default deadline expired");

    // A sealed preview is left for the commit.
    {
        FakeOutput output;
        check(preview_cancelled_terminal(output) == nullptr, "a successful preview reported a failure");
        check(output.previews == 1 && output.discards == 0 && output.staged, "a successful preview was discarded");
    }
    // A Host allocation failure while sealing is returned, with the half-built preview discarded.
    {
        FakeOutput output;
        output.throw_bad_alloc = true;
        std::exception_ptr failure;
        try {
            failure = preview_cancelled_terminal(output);
        } catch (...) {
            check(false, "a failed preview escaped the guard");
        }
        check(failure != nullptr, "a failed preview was not reported");
        check(output.discards == 1 && !output.staged, "a failed preview was not discarded");
        bool is_bad_alloc = false;
        try {
            std::rethrow_exception(failure);
        } catch (const std::bad_alloc&) { is_bad_alloc = true; } catch (...) {}
        check(is_bad_alloc, "the reported failure is not the allocation failure");
    }
    // Any std::exception of the session is row-local too.
    {
        FakeOutput output;
        output.throw_logic_error = true;
        check(preview_cancelled_terminal(output) != nullptr && output.discards == 1,
              "a session error was not returned and discarded");
    }

    if (failures == 0) { std::cout << "submission guards ok\n"; }
    return failures == 0 ? 0 : 1;
}
