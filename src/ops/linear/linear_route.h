#pragma once

// infernix::ops::detail - Which kind of route linear() has for a stored matrix, without running it. Host only, and no
// Engine path calls it: tools/kernel_routes lists an artifact's matrices with it, so that a new model's untuned shapes
// are found by reading and not by profiling. linear() takes these routes without saying so; it refuses every other
// format's unregistered shape.

#include "core/weight.h"

#include <cstdint>

namespace infernix::ops::detail {

enum class LinearRouteKind : std::uint8_t {
    Registered,   // the format's shape table has the problem (its entry may still choose a runtime-shape kernel, as measured)
    RuntimeShape, // no entry: the format's runtime-shape kernels (Q8, BF16, packed BF16)
    Refused,      // linear() does not take it: another Op reads the matrix, or no Op does
};

struct LinearRouteSummary {
    LinearRouteKind kind = LinearRouteKind::Refused;
    // Under A16ColumnInvariant: a route of its own, else one A16 call per column. Meaningless when refused.
    bool column_invariant = false;
};

[[nodiscard]] LinearRouteSummary linear_route_summary(QType format, QuantLayout layout, std::int32_t n, std::int32_t k);

} // namespace infernix::ops::detail
