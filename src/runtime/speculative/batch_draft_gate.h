#pragma once

// Whether a compact round of several requests verifies one draft each or none. All rows of a round share its width, so the
// choice is the round's: a row whose drafts are rejected still pays for its column, and one draft each pays while the kept
// drafts bring more tokens a measured millisecond than the plain round. Every row count is timed on its own. Both kinds of
// round give the same tokens: a draft is kept only where it equals the target's own draw.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::runtime::speculative {

class BatchDraftGate {
public:
    static constexpr int kMaxRows = 8;

    // One request's acceptance of its first draft, moving. A new one starts at what drafts usually bring.
    struct Request {
        double accept = 0.6;
    };

    // Whether the round drafts: `accepts` holds each row's Request::accept.
    [[nodiscard]] bool choose(std::span<const double> accepts) noexcept {
        const std::size_t rows = accepts.size();
        if (rows < 2 || rows > static_cast<std::size_t>(kMaxRows)) { return true; }
        auto& c = costs_[rows - 1];
        ++c.rounds;
        // Both kinds are timed before they are compared, drafts first. Then the other one is timed again now and then.
        if (c.drafted.samples < kSamples) { return true; }
        if (c.plain.samples < kSamples) { return false; }
        double tokens = static_cast<double>(rows);
        for (const double accept : accepts) { tokens += accept; }
        const bool drafts = tokens * c.plain.ms >= static_cast<double>(rows) * c.drafted.ms;
        return c.rounds % kProbe == 0 ? !drafts : drafts;
    }

    // A round of `rows` requests that took `ms`.
    void observe_round(std::size_t rows, bool drafted, double ms) noexcept {
        if (rows < 2 || rows > static_cast<std::size_t>(kMaxRows) || !(ms > 0)) { return; }
        auto& kind = drafted ? costs_[rows - 1].drafted : costs_[rows - 1].plain;
        ++kind.samples;
        // The mean of the first samples, then a moving one. A stall counts as at most three usual rounds.
        const double weight = std::max(kWeight, 1.0 / static_cast<double>(kind.samples));
        const double sample = kind.samples > kSamples ? std::min(ms, 3 * kind.ms) : ms;
        kind.ms += weight * (sample - kind.ms);
    }
    // Whether a row kept its first draft.
    static void observe_row(Request& request, bool kept) noexcept {
        request.accept += kAcceptWeight * ((kept ? 1.0 : 0.0) - request.accept);
    }

    [[nodiscard]] double cost_ms(std::size_t rows, bool drafted) const noexcept {
        return drafted ? costs_[rows - 1].drafted.ms : costs_[rows - 1].plain.ms;
    }

private:
    static constexpr std::uint64_t kSamples = 4;
    static constexpr std::uint64_t kProbe   = 64;
    static constexpr double kWeight         = 0.1;
    static constexpr double kAcceptWeight   = 0.05;

    struct Kind {
        double ms             = 0;
        std::uint64_t samples = 0;
    };
    struct Costs {
        Kind plain, drafted;
        std::uint64_t rounds = 0;
    };
    std::array<Costs, kMaxRows> costs_{};
};

} // namespace infernix::runtime::speculative
