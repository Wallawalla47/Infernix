#pragma once

#include <cmath>

namespace infernix::media::decode {

// Round to nearest, ties to even, independent of the caller's floating-point rounding mode (std::nearbyint follows
// the current mode, so a host that changed it would change pixels and frame choices for the same input).
[[nodiscard]] inline double round_half_even(double value) noexcept {
    const double floor_value = std::floor(value);
    const double fraction    = value - floor_value;
    if (fraction < 0.5) { return floor_value; }
    if (fraction > 0.5) { return floor_value + 1.0; }
    return std::fmod(floor_value, 2.0) == 0.0 ? floor_value : floor_value + 1.0;
}

} // namespace infernix::media::decode
