#include "core/weight.h"
#include "ops/gdn_input_proj/q8/q8_gdn_input_plan.h"

#include "ops/gdn_input_proj/q8/q8_gdn_input_kernels.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kAnyCols = std::numeric_limits<std::int32_t>::max();

struct RouteSpec {
    std::int32_t first;
    std::int32_t last;
    Q8GdnInputScheduleId schedule;
};

constexpr std::array<RouteSpec, 3> kRoutes{{
    {1, 1, Q8GdnInputScheduleId::DecodeR8Direct},
    {2, 96, Q8GdnInputScheduleId::SplitKMmaDirect},
    {97, kAnyCols, Q8GdnInputScheduleId::WideC128},
}};

constexpr bool catalog_is_closed() {
    std::int64_t expected = 1;
    for (const RouteSpec& route : kRoutes) {
        if (route.first != expected || route.first > route.last) { return false; }
        expected = static_cast<std::int64_t>(route.last) + 1;
    }
    return expected == static_cast<std::int64_t>(kAnyCols) + 1;
}

static_assert(catalog_is_closed(), "Q8 GDN input routes must be exact and closed");

bool supported_shape(const Q8GdnInputProblem& problem) noexcept {
    return problem.input_rows == 2048 && problem.qkv_rows == 8192 && problem.z_rows == 4096 &&
           problem.parent_rows == 12288 && problem.padded_k == 2048;
}

} // namespace

bool q8_gdn_input_admits(const Q8GdnInputProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols > 0;
}

Q8GdnInputPlan q8_gdn_input_resolve_plan(const Q8GdnInputProblem& problem,
                                          bool column_invariant) {
    if (!q8_gdn_input_admits(problem)) {
        throw std::invalid_argument("Q8 GDN input: exact problem or column count is not admitted");
    }
    if (column_invariant) { return {Q8GdnInputScheduleId::ColumnInvariant}; }
    for (const RouteSpec& route : kRoutes) {
        if (problem.cols >= route.first && problem.cols <= route.last) { return {route.schedule}; }
    }
    throw std::logic_error("Q8 GDN input: admitted problem has no covering route");
}

Q8GdnInputConvPlan q8_gdn_input_conv_resolve_plan(const Q8GdnInputProblem& problem,
                                                  std::int32_t batch_size, bool column_invariant) {
    if (!q8_gdn_input_admits(problem) || batch_size <= 0 || batch_size > 8) {
        throw std::invalid_argument(
            "Q8 GDN input conv: exact problem or column count is not admitted");
    }
    if (batch_size > 1 || column_invariant) { return {Q8GdnInputConvScheduleId::Materialized}; }
    if (problem.cols == 1) { return {Q8GdnInputConvScheduleId::DecodeFused}; }
    if (problem.cols <= 16) { return {Q8GdnInputConvScheduleId::SplitKMmaFused}; }
    return {Q8GdnInputConvScheduleId::Materialized};
}

void q8_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                           cudaStream_t stream, bool column_invariant) {
    const Q8GdnInputProblem problem{x.ne[0], qkv.ne[0], z.ne[0], weight.n, weight.padded_shape[1],
                                    x.ne[1]};
    const Q8GdnInputPlan plan = q8_gdn_input_resolve_plan(problem, column_invariant);
    switch (plan.schedule) {
    case Q8GdnInputScheduleId::ColumnInvariant:
        q8_gdn_input_column_invariant_launch(x, weight, qkv, z, stream);
        return;
    case Q8GdnInputScheduleId::DecodeR8Direct:
        q8_gdn_input_decode_launch(x, weight, qkv, z, stream);
        return;
    case Q8GdnInputScheduleId::SplitKMmaDirect:
        q8_gdn_input_splitk_mma_launch(x, weight, qkv, z, stream);
        return;
    case Q8GdnInputScheduleId::WideC128:
        q8_gdn_input_wide_c128_launch(x, weight, qkv, z, stream);
        return;
    }
    throw std::logic_error("Q8 GDN input: unknown schedule");
}

} // namespace infernix::ops::detail
