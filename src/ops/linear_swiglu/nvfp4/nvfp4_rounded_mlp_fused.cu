// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h): Muse Glimmer 1.5's MLP. The gate and up projection's tile
// applies the SwiGLU and encodes the product as the down projection's activation plane, so neither projection's BF16 values
// pass through memory. Up to kRoundedMlpEncodedTokens columns it is one of the projection's own tiles, above the tensor-map one.
// rounded_mlp_terms_nvfp4 is the same over two or three terms an input.
#include "infernix/ops/linear_swiglu.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.h"

#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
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
    static constexpr int kGroupsAtOnce = 4;
    __device__ __forceinline__ static float value(float gate, float up) {
        const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
        return rounded(silu(rounded(gate))) * rounded(up);
    }
    // value() of a gate and an up that are BF16 values already; sets `special` where silu_in_range leaves the quotient to value().
    __device__ __forceinline__ static float of_rounded(float gate, float up, bool& special) {
        return __bfloat162float(__float2bfloat16_rn(silu_in_range(gate, special))) * up;
    }
};

template <Nvfp4ScaleLayout Layout>
SwiGluA4PlanesEpilogue<1, Layout, RoundedSwiGluProduct> product_epilogue(const Nvfp4A4Workspace& product, float divisor) {
    SwiGluA4PlanesEpilogue<1, Layout, RoundedSwiGluProduct> epilogue{};
    epilogue.codes               = product.codes;
    epilogue.scales              = product.scales;
    epilogue.input_scale_divisor = divisor;
    epilogue.down_input_rows     = kInner;
    return epilogue;
}

template <Nvfp4ScaleLayout Layout>
void launch_gate_up(const Nvfp4A4Operands& operands, const Nvfp4A4Workspace& product, float divisor, cudaStream_t stream) {
    using Schedule = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>, kHidden>;
    launch_nvfp4_a4_tma_mma<Schedule>(operands, LinearBf16Output{nullptr, kInner}, product_epilogue<Layout>(product, divisor), stream,
                                      SwiGluTokenMajorMmaRows<Schedule>{});
}

template <int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
void launch_narrow_gate_up(const Nvfp4A4Operands& operands, const Nvfp4A4Workspace& product, float divisor, cudaStream_t stream) {
    using Schedule = Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<BlockTokens, BlockRows, 256, WarpsTokens, WarpsRows, Stages, PerSm>, kHidden>;
    launch_nvfp4_a4_mma<Schedule>(operands, LinearBf16Output{nullptr, kInner}, product_epilogue<Nvfp4ScaleLayout::RowMajor>(product, divisor),
                                  stream, SwiGluTokenMajorMmaRows<Schedule>{}, pdl::Dependency::Programmatic);
}

template <int Terms, Nvfp4ScaleLayout Layout>
auto terms_epilogue(const Nvfp4ColumnTerms& x, const Nvfp4ColumnTerms& product, float scale) {
    SwiGluTermsPlanesEpilogue<Terms, Layout, RoundedSwiGluProduct> epilogue{};
    epilogue.codes               = product.codes;
    epilogue.scales              = product.scales;
    epilogue.code_plane          = product.code_plane;
    epilogue.scale_plane         = product.scale_plane;
    epilogue.input_scale_divisor = scale;
    epilogue.down_input_rows     = kInner;
    epilogue.inverse             = x.inverse;
    epilogue.product_inverse     = product.inverse;
    epilogue.product_unit        = 1.F / scale; // exact: a power of two
    return epilogue;
}

template <int Terms, int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
void launch_terms_tile(const Weight& gate_up, const Nvfp4ColumnTerms& x, const Nvfp4ColumnTerms& product, float scale, int tokens, cudaStream_t stream) {
    using Schedule = Nvfp4ScheduleInstance<
        Nvfp4A4MmaSchedule<BlockTokens, BlockRows, 256, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, Terms>, kHidden>;
    launch_nvfp4_a4_mma<Schedule>(nvfp4_column_terms_operands(gate_up, x, tokens, Nvfp4ScaleLayout::RowMajor), LinearBf16Output{nullptr, kInner},
                                  terms_epilogue<Terms, Nvfp4ScaleLayout::RowMajor>(x, product, scale), stream, SwiGluTokenMajorMmaRows<Schedule>{},
                                  pdl::Dependency::Programmatic);
}

template <int Terms>
void launch_terms_gate_up(const Weight& gate_up, const Nvfp4ColumnTerms& x, const Nvfp4ColumnTerms& product, float scale, int tokens, cudaStream_t stream) {
    // Three terms take a stage less where three stages of them would pass a block's shared memory, or leave room for one block an SM.
    constexpr bool kTwo = Terms == kNvfp4ColumnTerms;
    if (tokens > kRoundedMlpTermsRowMajor) {
        using Schedule = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<128, kTwo ? 3 : 2, 1, kNvfp4PromptWeightPromotion, Terms>, kHidden>;
        static_assert(Schedule::kScaleLayout == kNvfp4ColumnTermsTiled);
        const auto launch = [&](const auto& epilogue) {
            launch_nvfp4_a4_tma_mma<Schedule>(nvfp4_column_terms_operands(gate_up, x, tokens, kNvfp4ColumnTermsTiled), LinearBf16Output{nullptr, kInner}, epilogue,
                                              stream, SwiGluTokenMajorMmaRows<Schedule>{});
        };
        if (tokens <= kNvfp4N6656K19968TermsRowMajor) { return launch(terms_epilogue<Terms, Nvfp4ScaleLayout::RowMajor>(x, product, scale)); }
        return launch(terms_epilogue<Terms, kNvfp4ColumnTermsTiled>(x, product, scale));
    }
    if (tokens <= 16) { return launch_terms_tile<Terms, 16, 64, 1, 4, 3, 2>(gate_up, x, product, scale, tokens, stream); }
    if (tokens <= 32) { return launch_terms_tile<Terms, 32, 64, 2, 4, kTwo ? 3 : 2, 2>(gate_up, x, product, scale, tokens, stream); }
    launch_terms_tile<Terms, 64, 128, 4, 2, 2, 1>(gate_up, x, product, scale, tokens, stream);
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

// The projection's own row-major tiles (shapes/n39936_k6656.cu) and the down projection's route.
void narrow(const Planes& planes, const Weight& gate_up, const Weight& down, Tensor& out, cudaStream_t stream) {
    const int tokens    = out.ne[1];
    const auto operands = nvfp4_a4_operands(gate_up, planes.input, tokens, Nvfp4ScaleLayout::RowMajor);
    const float divisor = down.input_scale_divisor;
    if (tokens <= 16) {
        launch_narrow_gate_up<16, 64, 1, 4, 2, 2>(operands, planes.product, divisor, stream);
    } else if (tokens <= 32) {
        launch_narrow_gate_up<32, 128, 2, 4, 2, 1>(operands, planes.product, divisor, stream);
    } else if (tokens <= 64) {
        launch_narrow_gate_up<64, 128, 4, 4, 2, 1>(operands, planes.product, divisor, stream);
    } else {
        launch_narrow_gate_up<128, 128, 4, 2, 2, 1>(operands, planes.product, divisor, stream);
    }
    launch_nvfp4_n6656_k19968(planes.product, down, out, stream);
}

} // namespace

bool rounded_mlp_fused_nvfp4_eligible(const Weight& gate_up, const Weight& down, std::int32_t tokens) {
    return tokens > 0 && calibrated(gate_up, 2 * kInner, kHidden) && calibrated(down, kHidden, kInner);
}

void detail::rounded_mlp_fused_nvfp4_encoded(const Nvfp4A4Workspace& x, const Weight& gate_up, const Weight& down, Tensor& out, WorkspaceArena& ws,
                                             cudaStream_t stream) {
    if (!rounded_mlp_fused_nvfp4_eligible(gate_up, down, out.ne[1]) || out.ne[1] > kRoundedMlpEncodedTokens || out.dtype != DType::BF16 || out.ne[0] != kHidden ||
        !out.data || !x.codes || !x.scales || x.terms != 1) {
        throw std::invalid_argument("rounded_mlp_fused_nvfp4: encoded operands outside its profile");
    }
    auto scope = ws.scope();
    narrow({x, allocate_nvfp4_a4_workspace(ws, out.ne[1], kInner)}, gate_up, down, out, stream);
}

void detail::rounded_mlp_terms_nvfp4(const Nvfp4ColumnTerms& x, const Weight& gate_up, const Weight& down, const Nvfp4ColumnTerms& product, Tensor& out,
                                     cudaStream_t stream) {
    const std::int32_t tokens = out.ne[1];
    if (!rounded_mlp_fused_nvfp4_eligible(gate_up, down, tokens) || out.dtype != DType::BF16 || out.ne[0] != kHidden || !out.is_contiguous() || !out.data ||
        (x.terms != kNvfp4ColumnTerms && x.terms != kNvfp4FineTerms) || product.terms != x.terms || !x.codes || !x.scales || !x.inverse ||
        !product.codes || !product.scales || !product.inverse) {
        throw std::invalid_argument("rounded_mlp_terms_nvfp4: operands outside its profile");
    }
    const float scale = nvfp4_static_terms_scale(down);
    if (x.terms == kNvfp4ColumnTerms) {
        launch_terms_gate_up<kNvfp4ColumnTerms>(gate_up, x, product, scale, tokens, stream);
    } else {
        launch_terms_gate_up<kNvfp4FineTerms>(gate_up, x, product, scale, tokens, stream);
    }
    launch_nvfp4_n6656_k19968_terms(product, down, out, stream);
}

std::size_t rounded_mlp_fused_nvfp4_workspace_bytes(std::int32_t max_tokens) {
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
    auto scope          = ws.scope();
    const Planes planes = allocate(ws, tokens);
    if (tokens <= kRoundedMlpEncodedTokens) {
        launch_nvfp4_a4_quantize(x, gate_up, planes.input, Nvfp4ScaleLayout::RowMajor, stream, true);
        return narrow(planes, gate_up, down, out, stream);
    }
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
