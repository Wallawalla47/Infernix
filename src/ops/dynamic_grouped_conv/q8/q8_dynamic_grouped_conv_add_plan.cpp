#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_plan.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_kernels.h"
#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
struct Plan {
    Q8DynamicConvAddSchedule schedule;
    std::size_t workspace_bytes;
};

// The registered drafters: H = 5120 with C in {4096, 17408} (Qwen3.8-27B), H = 2560 with C in
// {4096, 7680} (Qwen3.8-Flash-Next), H = 3072 with C in {4096, 9216} (Qwen3.5-122B-A10B) or {3072, 12288} (Mistral 5
// Nano: 24 query heads, four taps) and H = 2304
// with C in {4096, 6912} (Inkling 2 Mini), and H = 2048 with C in {2048, 6144} (Qwen4-35B-A3B: 16 query heads).
bool registered(int hidden, int input_rows) {
    return (hidden == 5120 && (input_rows == 4096 || input_rows == 17408)) ||
           (hidden == 2560 && (input_rows == 4096 || input_rows == 7680)) ||
           (hidden == 3072 && (input_rows == 4096 || input_rows == 9216 || input_rows == 3072 || input_rows == 12288)) ||
           (hidden == 2304 && (input_rows == 4096 || input_rows == 6912)) ||
           (hidden == 2048 && (input_rows == 2048 || input_rows == 6144));
}

Plan resolve_plan(int hidden, int input_rows, int width, int batch) {
    if (!registered(hidden, input_rows) && !nvfp4_parent_registered(hidden, input_rows))
        throw std::invalid_argument(
            "linear dynamic grouped conv add: (H, C) must be (5120, 4096|17408), (2560, 4096|7680), "
            "(3072, 3072|4096|9216|12288), (2304, 4096|6912), (2048, 2048|6144) or (6656, 4096|19968)");
    if (width < 2 || width > 16 || batch < 1 || batch > 8)
        throw std::invalid_argument("linear dynamic grouped conv add: invalid W/B profile");
    const int columns = width * batch;
    using S           = Q8DynamicConvAddSchedule;
    const S schedule  = columns <= 88 ? S::TiledMma : S::MmaK128;
    // The projection in FP32: rounded to BF16 before the residual's update it lost exact sums (candidates RX-103).
    return {schedule, static_cast<std::size_t>(hidden) * columns * sizeof(float)};
}
} // namespace

// The NVFP4 parents: the MLP down of Inkling 2 Mini's drafter [2304, 6912] and Qwen4-35B-A3B's [2048, 6144], and the
// attention output and MLP down of Mistral 5 Nano's [3072, 3072] and [3072, 12288] and of Muse Glimmer 1.5's
// [6656, 4096] and [6656, 19968] (that drafter has no Q8 form).
bool nvfp4_parent_registered(int hidden, int input_rows) noexcept {
    return (hidden == 2304 && input_rows == 6912) || (hidden == 2048 && input_rows == 6144) ||
           (hidden == 3072 && (input_rows == 12288 || input_rows == 3072)) ||
           (hidden == 6656 && (input_rows == 4096 || input_rows == 19968));
}

bool dynamic_grouped_conv_add_route(int hidden, int input_rows, QType qtype) noexcept {
    if (qtype == QType::Q8_G32_FP16) { return registered(hidden, input_rows); }
    if (qtype == QType::NVFP4) { return nvfp4_parent_registered(hidden, input_rows); }
    return false;
}

std::size_t q8_linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
    int hidden, int input_rows, int min_width, int max_width, int min_batch, int max_batch, QType qtype, LinearPolicy policy) {
    if (min_width < 2 || max_width > 16 || min_width > max_width || min_batch < 1 ||
        max_batch > 8 || min_batch > max_batch)
        throw std::invalid_argument(
            "linear dynamic grouped conv add workspace: invalid W/B interval");
    // Only a format the Op runs at this (H, C): a Q8 shape in another format (BF16, Q4) has no route (RX-101: the
    // query returned the Q8 capacity for them).
    if (!dynamic_grouped_conv_add_route(hidden, input_rows, qtype)) {
        throw std::invalid_argument(qtype == QType::NVFP4
                                        ? "linear dynamic grouped conv add workspace: no NVFP4 route at this (H, C)"
                                        : "linear dynamic grouped conv add workspace: the projection must be "
                                          "Q8_G32_FP16 or, at an NVFP4 parent's (H, C), NVFP4");
    }
    // Every route shares one projected FP32 matrix (a multiple of 256 bytes at every registered H); its capacity is
    // monotonic in W and B. An NVFP4 parent adds the NVFP4 linear's workspace after it.
    const std::size_t projected = resolve_plan(hidden, input_rows, max_width, max_batch).workspace_bytes;
    if (qtype != QType::NVFP4) { return projected; }
    return projected + ops::linear_workspace_capacity_bytes(QType::NVFP4, hidden, input_rows, policy,
                                                            min_width * min_batch, max_width * max_batch);
}

const char* q8_linear_dynamic_grouped_conv_add_route_name(int hidden, int input_rows, int width,
                                                          int batch) {
    switch (resolve_plan(hidden, input_rows, width, batch).schedule) {
    case Q8DynamicConvAddSchedule::TiledMma:
        return "dynamic_grouped_conv_add.q8.tiled_mma.materialized_fp32";
    case Q8DynamicConvAddSchedule::MmaK128:
        return "dynamic_grouped_conv_add.q8.r64_c64_k128.materialized_fp32";
    }
    throw std::logic_error("linear dynamic grouped conv add: invalid production schedule");
}

void q8_linear_dynamic_grouped_conv_add_dispatch(const Tensor& x, const Weight& weight,
                                                 const Tensor& base, const Tensor& delta,
                                                 Tensor& residual, WorkspaceArena& workspace,
                                                 cudaStream_t stream, LinearPolicy policy) {
    const int hidden         = residual.ne[0];
    const Plan plan          = resolve_plan(hidden, x.ne[0], x.ne[1], x.ne[2]);
    auto scope               = workspace.scope();
    const DeviceSpan storage = workspace.alloc_bytes(plan.workspace_bytes);
    Tensor projected(storage.data, DType::FP32, {hidden, x.ne[1], x.ne[2]});
    if (weight.qtype == QType::NVFP4) {
        // The NVFP4 linear projects every column under `policy`, then the finish (the Q8 route's, on its matrix). Its
        // projection stays BF16 (in the first half of the FP32 matrix's room): the NVFP4 linear writes FP32 only for a
        // vocabulary head, so this route still rounds the projection before the residual's update (RX-103's Q8 fix).
        projected = Tensor(storage.data, DType::BF16, {hidden, x.ne[1], x.ne[2]});
        const int tokens  = x.ne[1] * x.ne[2];
        const Tensor flat = x.view({x.ne[0], tokens});
        Tensor result     = projected.view({hidden, tokens});
        ops::linear(flat, weight, result, policy, workspace, stream);
        dynamic_grouped_conv_add_finish_launch(projected, base, delta, residual, x.ne[1], tokens, stream);
        return;
    }
    q8_dynamic_grouped_conv_add_materialized_launch(plan.schedule, x, weight, base, delta, residual,
                                                    projected, stream);
}
} // namespace infernix::ops::detail
