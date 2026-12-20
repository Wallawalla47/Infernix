// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h): Muse Glimmer 1.5's MLP at prompt widths. The gate and up
// projection's tensor-map tile applies the SwiGLU and encodes the product as the down projection's activation plane, so
// neither projection's BF16 values pass through memory.
#include "infernix/ops/linear_swiglu.h"

#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear_swiglu/token_major_mma_epilogue.cuh"

#include <stdexcept>
#include <type_traits>

namespace infernix::ops {
namespace {

using namespace detail;

constexpr std::int32_t kHidden = 6656, kInner = 19968;

// The model's own steps: BF16 gate and up values, silu(gate) rounded to BF16, then the product, which the caller rounds.
// The codes are the separate encoder's for a calibrated matrix (nvfp4_static_a4.h).
struct RoundedSwiGluProduct {
    static constexpr bool kReciprocalCodes = true;
    __device__ __forceinline__ static float value(float gate, float up) {
        const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
        return rounded(silu(rounded(gate))) * rounded(up);
    }
};

template <Nvfp4ScaleLayout Layout>
void launch_gate_up(const Nvfp4A4Operands& operands, const Nvfp4A4Workspace& product, float divisor, cudaStream_t stream) {
    using Schedule = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>, kHidden>;
    SwiGluA4PlanesEpilogue<1, Layout, RoundedSwiGluProduct> epilogue{};
    epilogue.codes               = product.codes;
    epilogue.scales              = product.scales;
    epilogue.input_scale_divisor = divisor;
    epilogue.down_input_rows     = kInner;
    launch_nvfp4_a4_tma_mma<Schedule>(operands, LinearBf16Output{nullptr, kInner}, epilogue, stream,
                                      SwiGluTokenMajorMmaRows<Schedule>{});
}

struct Planes {
    Nvfp4A4Workspace input, product;
};
template <class Arena>
Planes allocate(Arena& arena, std::int32_t tokens) {
    return {allocate_nvfp4_a4_workspace(arena, tokens, kHidden), allocate_nvfp4_a4_workspace(arena, tokens, kInner)};
}

bool calibrated(const Weight& w, std::int32_t n, std::int32_t k) {
    return w.qtype == QType::NVFP4 && w.n == n && w.k == k && w.input_scale > 0.F;
}

} // namespace

bool rounded_mlp_fused_nvfp4_eligible(const Weight& gate_up, const Weight& down, std::int32_t tokens) {
    return tokens >= kRoundedMlpFusedMinTokens && calibrated(gate_up, 2 * kInner, kHidden) && calibrated(down, kHidden, kInner);
}

std::size_t rounded_mlp_fused_nvfp4_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens < kRoundedMlpFusedMinTokens) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate(layout, max_tokens);
    return layout.peak_bytes(1);
}

void rounded_mlp_fused_nvfp4(const Tensor& x, const Weight& gate_up, const Weight& down, Tensor& out, WorkspaceArena& ws,
                             cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (!rounded_mlp_fused_nvfp4_eligible(gate_up, down, tokens) || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        x.ne[0] != kHidden || out.ne[0] != kHidden || out.ne[1] != tokens || !x.data || !out.data) {
        throw std::invalid_argument("rounded_mlp_fused_nvfp4: operands outside its profile");
    }
    auto scope           = ws.scope();
    const Planes planes  = allocate(ws, tokens);
    const auto in_layout = Nvfp4ScaleLayout::Tiled256, down_layout = nvfp4_n6656_k19968_tma_layout(tokens);
    launch_nvfp4_a4_quantize(x, gate_up, planes.input, in_layout, stream, true);
    const Nvfp4A4Operands operands = nvfp4_a4_operands(gate_up, planes.input, tokens, in_layout);
    if (down_layout == Nvfp4ScaleLayout::Tiled128) {
        launch_gate_up<Nvfp4ScaleLayout::Tiled128>(operands, planes.product, down.input_scale_divisor, stream);
    } else {
        launch_gate_up<Nvfp4ScaleLayout::Tiled256>(operands, planes.product, down.input_scale_divisor, stream);
    }
    launch_nvfp4_a4_tma_linear(Nvfp4GeometryId::N6656K19968, nvfp4_a4_operands(down, planes.product, tokens, down_layout),
                               static_cast<__nv_bfloat16*>(out.data), stream);
}

} // namespace infernix::ops
