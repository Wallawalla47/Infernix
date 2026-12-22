#include "ops/linear/linear_route.h"

#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/linear.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// The workspace query resolves the problem as the call does, and refuses what it refuses.
bool linear_takes(QType format, std::int32_t n, std::int32_t k) {
    try {
        (void)linear_workspace_capacity_bytes(format, n, k, LinearPolicy::A16Only, 1, 1);
        return true;
    } catch (const std::invalid_argument&) { return false; }
}

bool registered(QType format, std::int32_t n, std::int32_t k) {
    switch (format) {
    case QType::Q8_G32_FP16: return q8_shape_registered(n, k);
    case QType::BF16: return bf16_shape_registered(n, k);
    case QType::BF16_P12: return bf16_p12_linear_tuned(n, k);
    default: return true; // linear() refuses this format's other shapes
    }
}

} // namespace

LinearRouteSummary linear_route_summary(QType format, QuantLayout layout, std::int32_t n, std::int32_t k) {
    // dispatch_linear's layout conditions.
    if ((format == QType::Q8_G32_FP16 && layout != QuantLayout::RowSplit) ||
        (format == QType::NVFP4_MUL && layout != QuantLayout::Rg16) || n <= 0 || k <= 0 || !linear_takes(format, n, k)) {
        return {};
    }
    return {.kind             = registered(format, n, k) ? LinearRouteKind::Registered : LinearRouteKind::RuntimeShape,
            .column_invariant = linear_column_invariant_route(format, n, k)};
}

} // namespace infernix::ops::detail
