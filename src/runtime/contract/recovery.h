#pragma once

// What a Program does after a failed unit (Program::recover_after_failure), in the one order that is right, once for every
// family. Between November and December 2026 eight fixes each added to one family what another had already: a loan given back
// into a cache whose frames had been counted anew, an open pause that outlived its request, a gate nobody opened. A family now
// writes its steps, and one that leaves a step out does not compile; the order is here.

#include "runtime/contract/execution.h"

#include <concepts>

namespace infernix::runtime {

template <class Steps>
concept RecoverySteps = requires(Steps& steps, RecoveryCause cause, bool refill) {
    // Lets go what the device waits for and only this thread gives (a round's gated commit): the wait below would last until
    // that gate's own bound.
    steps.open_gates();
    // Whether what the weights' caches hold is in doubt: after a shortage, or where an operation stopped half way.
    { steps.needs_refill(cause) } -> std::same_as<bool>;
    // With a refill, first of all: the leases that the requests give back below end in frames that are counted anew.
    steps.forget_loans();
    // Waits for everything enqueued on every stream, and for the copies the CPU still makes. False: the device is lost, or a
    // batch is still open whose lanes' state nobody knows.
    { steps.wait() } -> std::same_as<bool>;
    // Every request goes, without publishing what the failed unit may have left undefined.
    steps.release_requests(cause);
    // Nothing of a round, a binding, a pause or a context transaction is left: the next request meets a Program that begins.
    steps.forget_rounds();
    // The services beside the device (the CPU's expert team, its channels). False: one of them cannot go on.
    { steps.reset_services() } -> std::same_as<bool>;
    // The prefix cache (emptied after a shortage: what was published before the wait may never have been computed), then with
    // `refill` the expert cache and what follows it. False: it could not be filled.
    { steps.rebuild_stores(cause, refill) } -> std::same_as<bool>;
};

template <class Steps>
    requires RecoverySteps<Steps>
[[nodiscard]] bool recover_program(Steps&& steps, RecoveryCause cause) noexcept {
    try {
        steps.open_gates();
        const bool refill = steps.needs_refill(cause);
        if (refill) { steps.forget_loans(); }
        if (!steps.wait()) { return false; }
        steps.release_requests(cause);
        steps.forget_rounds();
        return steps.reset_services() && steps.rebuild_stores(cause, refill);
    } catch (...) { return false; }
}

} // namespace infernix::runtime
