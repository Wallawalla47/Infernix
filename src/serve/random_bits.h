#pragma once

#include <cstdint>
#include <random>

namespace infernix::serve {

// 64 bits from the system's random source, for the ids a reply carries. A stored Response is read by its id, by whoever
// names it, so ids must not be worked out from other ids: a generator seeded with one 32-bit number could be, from the
// ids in one's own replies (IC-D315). std::random_device is the system's generator (rand_s on Windows; rdrand or
// getrandom under libstdc++).
[[nodiscard]] inline std::uint64_t system_random_bits() {
    static thread_local std::random_device device;
    const std::uint64_t high = device();
    return (high << 32U) | device();
}

} // namespace infernix::serve
