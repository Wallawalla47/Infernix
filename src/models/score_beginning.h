#pragma once

// A scoring window that repeats the beginning of the one before it goes on from the state kept there: one context before
// many continuations is computed once.
//
// A column's bits can depend on the calls that its window is cut into. So a window's calls end where the window itself says
// (every `chunk` tokens, and at its prompt's end with ScoreOptions::shared_prompt), never where another window does, and a
// state is kept and taken up only where both windows' calls end: every window has the scores that it has alone.
//
// This is the bookkeeping. The Program copies the state and leaves the last window's keys and values in place.

#include "infernix/types/generation.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace infernix::models {

inline constexpr std::uint32_t kScoreCallAlignment   = 128;
inline constexpr std::uint32_t kSharedScoreBeginning = 1024; // the fewest tokens worth a kept state, or a call end of their own

struct ScoreWindow {
    std::span<const TokenId> tokens;
    std::uint32_t first_target = 0;
    std::uint32_t read_at      = 0; // the first position whose hidden state the window returns: first_target - 1, or before it
    std::uint32_t prompt_end   = 0; // score_prompt_end
    std::uint64_t kind         = 0; // whatever else the state depends on: only windows of one kind share it

    // The tokens a window feeds: its last one is only a target.
    [[nodiscard]] std::uint32_t fed() const noexcept { return static_cast<std::uint32_t>(tokens.size()) - 1U; }
    // The most tokens it can take from another window.
    [[nodiscard]] std::uint32_t limit() const noexcept { return std::min(first_target - 1U, read_at); }
};

// Where the calls of a window end for its prompt's sake: 0 for none.
[[nodiscard]] constexpr std::uint32_t score_prompt_end(std::uint32_t first_target, bool shared_prompt) noexcept {
    const std::uint32_t end = (first_target - 1U) / kScoreCallAlignment * kScoreCallAlignment;
    return shared_prompt && end >= kSharedScoreBeginning ? end : 0U;
}

class ScoreBeginning {
public:
    explicit ScoreBeginning(std::uint32_t chunk) noexcept : chunk_(chunk), step_(std::lcm(chunk, kScoreCallAlignment)) {}

    struct Plan {
        std::uint32_t resumed = 0; // the tokens taken from the kept state (0: the window starts empty)
        std::uint32_t save    = 0; // the call end at which the window's state is to be kept (0: none)
    };

    // The window that runs now; `next` waits behind it. Until finish() nothing is held, so a failed window leaves nothing
    // that a later one could go on from.
    [[nodiscard]] Plan begin(const ScoreWindow& window, const ScoreWindow* next) {
        const std::vector<TokenId> last = std::exchange(tokens_, {});
        const ScoreWindow before{.tokens = last, .prompt_end = prompt_end_, .kind = kind_};
        const std::uint32_t held  = std::exchange(held_, 0U);
        const std::uint32_t known = last.empty() ? 0U : shared(before, window);
        Plan plan;
        if (held != 0 && held <= std::min(known, window.limit()) && call_end(window, held)) { plan.resumed = held; }
        if (next != nullptr) {
            plan.save = common_end(window, *next, std::min(shared(window, *next), next->limit()));
        } else {
            // Without one in sight, what this window repeats of the last one is what the next may repeat of it.
            plan.save = last.empty() ? 0U : common_end(before, window, std::min(known, window.limit()));
            if (plan.save == 0 && plan.resumed == 0) { plan.save = window.prompt_end; }
        }
        if (plan.save < plan.resumed + kSharedScoreBeginning || plan.save >= window.fed()) { plan.save = 0; }
        kept_ = plan.resumed;
        return plan;
    }

    // Another window runs without begin(): it overwrites what is kept.
    void drop() noexcept {
        tokens_.clear();
        held_ = 0;
    }

    // The width of the call at `at`.
    [[nodiscard]] std::uint32_t call(const ScoreWindow& window, std::uint32_t at) const noexcept {
        return std::min((at < window.prompt_end ? window.prompt_end : window.fed()) - at, chunk_);
    }

    // The window's state after `at` tokens is in the kept copy, whose last content is gone.
    void saved(std::uint32_t at) noexcept { kept_ = at; }

    // The window is complete, and its keys and values stay in place.
    void finish(const ScoreWindow& window) {
        tokens_.assign(window.tokens.begin(), window.tokens.end());
        prompt_end_ = window.prompt_end;
        kind_       = window.kind;
        held_       = kept_;
    }

private:
    [[nodiscard]] bool call_end(const ScoreWindow& window, std::uint32_t at) const noexcept {
        return at == window.prompt_end || (at % step_ == 0 && (window.prompt_end == 0 || at < window.prompt_end));
    }
    // How many of the tokens that `first` feeds `second` begins with.
    [[nodiscard]] static std::uint32_t shared(const ScoreWindow& first, const ScoreWindow& second) {
        if (first.kind != second.kind) { return 0; }
        const auto a = first.tokens.first(first.fed()), b = second.tokens;
        return static_cast<std::uint32_t>(std::ranges::mismatch(a, b).in1 - a.begin());
    }
    // The last call end of both windows within `most` tokens, where it is worth keeping.
    [[nodiscard]] std::uint32_t common_end(const ScoreWindow& a, const ScoreWindow& b, std::uint32_t most) const noexcept {
        std::uint32_t end = 0;
        if (a.prompt_end == b.prompt_end && a.prompt_end <= most) { end = a.prompt_end; }
        for (const ScoreWindow* w : {&a, &b}) {
            if (w->prompt_end != 0) { most = std::min(most, w->prompt_end); }
        }
        end = std::max(end, most / step_ * step_);
        return end >= kSharedScoreBeginning ? end : 0U;
    }

    std::uint32_t chunk_;
    std::uint32_t step_; // the call ends that are whole KV pages as well
    std::vector<TokenId> tokens_; // the last completed window (empty: nothing to go on from)
    std::uint32_t prompt_end_ = 0;
    std::uint64_t kind_       = 0;
    std::uint32_t held_       = 0; // the tokens before the kept state, once its window is complete
    std::uint32_t kept_       = 0; // the same while the window runs
};

} // namespace infernix::models
