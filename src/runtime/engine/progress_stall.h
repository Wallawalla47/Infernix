#pragma once

// The no-progress watch's clock (candidates YJ-02, EA-12, RX-322): one stall runs from its origin until
// progress, a successful recovery or an idle Engine ends it; the retries of recovery have their own
// deadline, so the stall's duration (the /metrics gauge, the request monitor, the "made progress again"
// message) keeps counting across them.

#include "core/awake_clock.h"

#include <chrono>
#include <optional>

namespace infernix::runtime {

class ProgressStall {
public:
    // Not steady_clock: a computer that slept while a request waited would count the night as the stall.
    using Clock = AwakeClock;

    struct Verdict {
        bool warn    = false;     // the warning is due (once per stall)
        bool recover = false;     // a recovery attempt is due
        Clock::duration stalled{}; // since the stall's origin
    };

    // Seconds since the stall began; 0 with none.
    [[nodiscard]] double seconds(Clock::time_point now) const noexcept {
        return origin_ ? std::chrono::duration<double>(now - *origin_).count() : 0.0;
    }

    [[nodiscard]] bool active() const noexcept { return origin_.has_value(); }

    // Progress, or nothing held: the stall ends. The duration it lasted when its warning had been reported
    // (the caller says so), none otherwise.
    std::optional<Clock::duration> end(Clock::time_point now) noexcept {
        const std::optional<Clock::duration> reported =
            origin_ && reported_ ? std::optional<Clock::duration>(now - *origin_) : std::nullopt;
        clear();
        return reported;
    }

    // Requests are held and nothing progressed at `now`. The first call starts the stall (nothing due).
    Verdict observe(Clock::time_point now, Clock::duration warning, Clock::duration recovery) noexcept {
        Verdict verdict;
        if (!origin_) {
            origin_ = now;
            return verdict;
        }
        verdict.stalled = now - *origin_;
        if (!reported_ && verdict.stalled >= warning) {
            reported_    = true;
            verdict.warn = true;
        }
        verdict.recover = now - (attempt_ ? *attempt_ : *origin_) >= recovery;
        return verdict;
    }

    // A recovery attempt starts at `now`: the next one is due a recovery bound later, the stall's origin
    // untouched.
    void attempted(Clock::time_point now) noexcept { attempt_ = now; }

    // Recovery succeeded, or the stall is otherwise over: the next stall starts afresh.
    void clear() noexcept {
        origin_.reset();
        attempt_.reset();
        reported_ = false;
    }

    // Time the requests waited on work that is not a stall (the periodic prefix-cache save) does not count.
    void exclude(Clock::duration waited) noexcept {
        if (origin_) { *origin_ += waited; }
        if (attempt_) { *attempt_ += waited; }
    }

private:
    std::optional<Clock::time_point> origin_;
    std::optional<Clock::time_point> attempt_;
    bool reported_ = false;
};

} // namespace infernix::runtime
