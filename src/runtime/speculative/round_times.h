#pragma once

// A measured round time as the policies average it. A round can stand for a reason that is not its own: another program took the
// card, a page was read back, the machine slept. Such a time in an average made a model decode for seconds without its drafter, and
// a copy length that looked dear was never tried again, so never measured again. A time counts for at most kStalled times the
// average it joins: one stalled round moves the average by a quarter, and a cost that has really risen is learnt in some rounds. The
// first time of a kind of round has only an estimate beside it. Past the limit it says nothing, and the estimate stands in for it.

namespace infernix::runtime::speculative {

inline constexpr double kStalled = 3.0; // as the MTP and the batch policies

// `expected`: the average so far, or for a `first` time the estimate; 0 when nothing is known, and the time counts as it is.
[[nodiscard]] constexpr double round_time(double measured, double expected, bool first) noexcept {
    if (!(expected > 0.0) || measured <= kStalled * expected) { return measured; }
    return first ? expected : kStalled * expected;
}

} // namespace infernix::runtime::speculative
