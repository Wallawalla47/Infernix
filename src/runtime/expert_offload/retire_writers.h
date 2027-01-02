#pragma once

namespace infernix::runtime::expert_offload {

enum class Retirement { Joined, Drained, Quarantined };

// The copy queue can depend on earlier compute work and expansion can
// depend on a copy. All waits refer to already recorded work. Never add a
// reverse edge on failure, and never short-circuit the second drain.
template <class Join, class Drain>
Retirement retire_writers(bool expansion, Join join, Drain drain) noexcept {
    try {
        join(false);
        if (expansion) { join(true); }
        return Retirement::Joined;
    } catch (...) {
        const bool copied = drain(false);
        const bool expanded = !expansion || drain(true);
        return copied && expanded ? Retirement::Drained : Retirement::Quarantined;
    }
}

} // namespace infernix::runtime::expert_offload
