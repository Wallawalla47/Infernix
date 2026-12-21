#include "core/weight.h"
#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_plan.h"
#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_kernels.h"
#include "infernix/ops/rmsnorm.h"
#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
// The widths that run the fused kernel at every call: Inkling 2 Mini's, and Muse Glimmer 1.5's, whose block of 16 at
// one request is one chunk of 104 CTAs.
constexpr bool fused_only(int hidden) { return hidden == 2304 || hidden == 6656; }

// The RMSNorm, split-K projection and reduction. Complete cold-cache Graph timings favor split-8 R16 through 48
// columns; R32 halves split scratch and avoids the repeated wide tile above that range.
DynamicConvPrepareRoute split_route(int hidden, int tokens) {
    if (tokens <= 48) {
        return {16, tokens <= 8 ? 8 : tokens <= 16 ? 16 : tokens <= 32 ? 32 : 48, dynamic_conv_prepare_r16_split(hidden)};
    }
    return {32, tokens <= 96 ? 32 : 64, 4};
}

DynamicConvPrepareRoute route_on(DynamicConvPrepareChoice choice, int hidden, int width, int batch) {
    const int tokens = width * batch;
    switch (choice) {
    case DynamicConvPrepareChoice::Fused: return {0, 0, 0, true};
    case DynamicConvPrepareChoice::Split: return split_route(hidden, tokens);
    case DynamicConvPrepareChoice::Plan: break;
    }
    // The fused kernel when its grid fits one wave of the device's SMs (a CTA an SM), else the split route; H 2304
    // always fused. Past one wave each further chunk streams the whole projection again. Cold, both routes forced at
    // every W 2-16 x B 1-8 (infernix_dynamic_grouped_conv_prepare_bench --route, 170 SMs, 2026-12-13; its medians step
    // by about 2 us), the rule picks the faster route at 579 of 600 shapes, the exceptions within a step or two. In
    // the 27B's drafter (one row of 8 columns) the prepare's kernels took 118.7 us a round fused against 137.8 us split.
    if (fused_only(hidden) || bf16_dynamic_grouped_conv_prepare_fused_grid(hidden, width, batch).one_wave) {
        return {0, 0, 0, true};
    }
    return split_route(hidden, tokens);
}

// The split partials of every coefficient row (H / 4 of them); the fused kernel needs none.
std::size_t capacity(int hidden, DynamicConvPrepareRoute route, int tokens) {
    return route.fused ? 0 : static_cast<std::size_t>(hidden / 4) * tokens * route.split_k * sizeof(float);
}

void execute(DynamicConvPrepareRoute route, const Tensor& residual, const Tensor& norm, float eps,
             const Tensor& base, const Weight& weight, Tensor& prepared, Tensor& finish,
             WorkspaceArena& workspace, cudaStream_t stream) {
    if (route.fused) {
        bf16_dynamic_grouped_conv_prepare_fused_launch(residual, norm, eps, base, weight, prepared, finish, stream);
        return;
    }
    auto scope       = workspace.scope();
    const int tokens = residual.ne[1] * residual.ne[2];
    float* partial   = static_cast<float*>(
        workspace.alloc_bytes(capacity(residual.ne[0], route, tokens)).data);
    rmsnorm(residual, norm, eps, false, prepared, stream);
    bf16_dynamic_grouped_conv_prepare_partial_launch(route, prepared, weight, partial, stream);
    bf16_dynamic_grouped_conv_prepare_reduce_launch(route, base, partial, prepared, finish, stream);
}
// The plan's route follows the device's SM count, which a capacity query (planning, without a device) does not know:
// the plan's capacity covers the split route wherever the plan may take it on some device, so only H 2304 (always
// fused) needs none.
std::size_t plan_capacity(int hidden, int min_width, int max_width, int min_batch, int max_batch) {
    if (fused_only(hidden)) { return 0; }
    std::size_t maximum = 0;
    for (int w = min_width; w <= max_width; ++w)
        for (int b = min_batch; b <= max_batch; ++b)
            maximum = std::max(maximum, capacity(hidden, split_route(hidden, w * b), w * b));
    return maximum;
}

} // namespace

std::size_t bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(DynamicConvPrepareChoice choice, int hidden,
                                                                       int min_width, int max_width, int min_batch,
                                                                       int max_batch) {
    if (!bf16_dynamic_grouped_conv_prepare_fused_hidden(hidden))
        throw std::invalid_argument(
            "dynamic grouped conv prepare workspace: H must be 5120, 2560, 3072, 2304 or 2048");
    if (min_width < 2 || max_width > 16 || min_width > max_width || min_batch < 1 ||
        max_batch > 8 || min_batch > max_batch)
        throw std::invalid_argument("dynamic grouped conv prepare workspace: invalid W/B interval");
    if (choice == DynamicConvPrepareChoice::Plan) {
        return plan_capacity(hidden, min_width, max_width, min_batch, max_batch);
    }
    std::size_t maximum = 0;
    for (int w = min_width; w <= max_width; ++w)
        for (int b = min_batch; b <= max_batch; ++b)
            maximum = std::max(maximum, capacity(hidden, route_on(choice, hidden, w, b), w * b));
    return maximum;
}

void bf16_dynamic_grouped_conv_prepare_dispatch(DynamicConvPrepareChoice choice, const Tensor& residual,
                                                const Tensor& norm, float eps, const Tensor& base,
                                                const Weight& weight, Tensor& prepared, Tensor& finish,
                                                WorkspaceArena& workspace, cudaStream_t stream) {
    // Four taps have the fused kernel only: the split route's reduction knows two.
    const auto route = base.ne[1] == 4 ? DynamicConvPrepareRoute{0, 0, 0, true}
                                       : route_on(choice, residual.ne[0], residual.ne[1], residual.ne[2]);
    execute(route, residual, norm, eps, base, weight, prepared, finish, workspace, stream);
}
} // namespace infernix::ops::detail
