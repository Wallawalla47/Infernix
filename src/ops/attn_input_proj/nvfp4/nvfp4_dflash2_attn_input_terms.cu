// Muse Glimmer 1.5's DFlash2 drafter's Q/K/V parent [6144,6656] with its activations as two 4-bit terms
// (ops/linear/nvfp4/nvfp4_column_terms.h): its blocks of several lanes.
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {
constexpr int K = 6656, kRowMajor = 128;
using Output    = LinearBf16SegmentedOutput<4096, 1024, 1024>;

template <int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
void tile(const Nvfp4A4Operands& p, const Output& out, const Nvfp4ColumnTerms& x, cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<
        Nvfp4A4MmaSchedule<BlockTokens, BlockRows, 256, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, kNvfp4ColumnTerms>, K>;
    launch_nvfp4_a4_mma<S>(p, out, Nvfp4ColumnScaleEpilogue{x.inverse}, stream, {}, pdl::Dependency::Programmatic);
}
} // namespace

void nvfp4_dflash2_attn_input_terms_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k, Tensor& v, WorkspaceArena& workspace,
                                           cudaStream_t stream) {
    const int tokens = x.ne[1];
    const Output out{{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data), static_cast<__nv_bfloat16*>(v.data)}};
    auto scope        = workspace.scope();
    const auto terms  = allocate_nvfp4_column_terms(workspace, tokens, K);
    const auto layout = tokens > kRowMajor ? kNvfp4ColumnTermsTiled : Nvfp4ScaleLayout::RowMajor;
    encode_nvfp4_column_terms(x, terms, layout, 0.F, stream);
    const auto p = nvfp4_column_terms_operands(weight, terms, tokens, layout);
    if (tokens > kRowMajor) {
        using S = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<128, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_NONE, kNvfp4ColumnTerms>, K>;
        return launch_nvfp4_a4_tma_mma<S>(p, out, Nvfp4ColumnScaleEpilogue{terms.inverse}, stream);
    }
    if (tokens <= 16) { return tile<16, 64, 1, 4, 3, 2>(p, out, terms, stream); }
    if (tokens <= 32) { return tile<32, 64, 2, 4, 3, 2>(p, out, terms, stream); }
    if (tokens <= 64) { return tile<64, 64, 4, 2, 3, 1>(p, out, terms, stream); }
    tile<64, 128, 4, 2, 2, 1>(p, out, terms, stream);
}
} // namespace infernix::ops::detail
