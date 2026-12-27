// linear_route_summary against the selections linear() makes: an unregistered Q8 or BF16 shape is reported as
// runtime-shape and really takes the runtime-shape kernel, a registered one is not, and what linear() refuses is refused.
// CPU only: no kernel runs.

#include "infernix/ops/linear.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/linear_route.h"
#include "ops/linear/q8/q8_dispatch.h"

#include <cstdint>
#include <iostream>

namespace {

using namespace infernix;
using namespace infernix::ops;
using ops::detail::LinearRouteKind;

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

LinearRouteKind kind(QType format, QuantLayout layout, std::int32_t n, std::int32_t k) {
    return ops::detail::linear_route_summary(format, layout, n, k).kind;
}

} // namespace

int main() {
    constexpr std::int32_t kOddN = 1040, kOddK = 1296; // no model's shape
    constexpr std::int32_t kWidths[] = {1, 4, 8, 9, 64, 96, 512};

    check(kind(QType::Q8_G32_FP16, QuantLayout::RowSplit, 4608, 3072) == LinearRouteKind::Registered, "Nano's Q8 output projection");
    check(kind(QType::Q8_G32_FP16, QuantLayout::RowSplit, kOddN, kOddK) == LinearRouteKind::RuntimeShape, "an unknown Q8 shape");
    check(kind(QType::BF16, QuantLayout::Contiguous, 5120, 6144) == LinearRouteKind::Registered, "a registered BF16 shape");
    check(kind(QType::BF16, QuantLayout::Contiguous, kOddN, kOddK) == LinearRouteKind::RuntimeShape, "an unknown BF16 shape");
    check(kind(QType::NVFP4, QuantLayout::Contiguous, kOddN, kOddK) == LinearRouteKind::Refused, "an unknown NVFP4 shape");
    check(kind(QType::INT32, QuantLayout::Contiguous, 16, 16) == LinearRouteKind::Refused, "a format linear() does not read");
    check(kind(QType::Q8_G32_FP16, QuantLayout::RowSplit, 0, 16) == LinearRouteKind::Refused, "an empty matrix");

    // The report agrees with the selection at every width.
    for (const std::int32_t t : kWidths) {
        check(ops::detail::select_bf16_a16_launch(kOddN, kOddK, t) == ops::detail::select_bf16_general_launch(t),
              "an unregistered BF16 shape takes the runtime-shape kernel");
        check(ops::detail::select_q8_a16_launch(kOddN, kOddK, t, LinearRoutes::Exact) ==
                  ops::detail::select_q8_a16_launch(kOddN + 16, kOddK + 128, t, LinearRoutes::Exact),
              "unregistered Q8 shapes share the runtime-shape kernels");
    }

    const auto odd = ops::detail::linear_route_summary(QType::Q8_G32_FP16, QuantLayout::RowSplit, kOddN, kOddK);
    check(odd.column_invariant == linear_column_invariant_route(QType::Q8_G32_FP16, kOddN, kOddK), "the column-invariant answer is linear()'s");

    if (failures == 0) { std::cout << "linear_route: ok\n"; }
    return failures == 0 ? 0 : 1;
}
