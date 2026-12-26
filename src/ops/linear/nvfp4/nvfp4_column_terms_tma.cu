// The activation planes of nvfp4_column_terms.cuh on the tensor-map GEMM (nvfp4_a4_tma.cuh), for prompt widths and a
// drafter's wide blocks.
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {

// Three stages of three terms would pass a block's shared memory. Their weights take the prompt tiles' promotion (1 % at K = 6656 and
// 19968, nothing at 4096 nor for two terms; RTX 5090, 2026-12-25).
template <int K, int Terms = kNvfp4ColumnTerms>
void launch(const Nvfp4A4Operands& operands, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    constexpr auto kPromotion = Terms == kNvfp4FineTerms && K != 4096 ? kNvfp4PromptWeightPromotion : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    using Schedule = Nvfp4A4TmaMmaSchedule<128, Terms == kNvfp4ColumnTerms ? 3 : 2, 1, kPromotion, Terms>;
    static_assert(Schedule::kScaleLayout == kNvfp4ColumnTermsTiled);
    launch_nvfp4_a4_tma_mma<Nvfp4ScheduleInstance<Schedule, K>>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), operands.rows}, Nvfp4ColumnScaleEpilogue{x.inverse}, stream);
}

} // namespace

void launch_nvfp4_column_terms_tma(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    const Nvfp4A4Operands operands = nvfp4_column_terms_operands(w, x, y.ne[1], kNvfp4ColumnTermsTiled);
    if (x.terms == kNvfp4FineTerms) {
        if (w.k == 4096) { return launch<4096, kNvfp4FineTerms>(operands, x, y, stream); }
        if (w.k == 6656) { return launch<6656, kNvfp4FineTerms>(operands, x, y, stream); }
        if (w.k == 19968) { return launch<19968, kNvfp4FineTerms>(operands, x, y, stream); }
    }
    if (x.terms != kNvfp4ColumnTerms) { throw std::invalid_argument("nvfp4 column terms: no tensor-map instance for this many terms"); }
    switch (w.k) {
    case 4096: return launch<4096>(operands, x, y, stream);
    case 6656: return launch<6656>(operands, x, y, stream);
    case 6912: return launch<6912>(operands, x, y, stream);
    case 19968: return launch<19968>(operands, x, y, stream);
    case 33280: return launch<33280>(operands, x, y, stream);
    default: throw std::invalid_argument("nvfp4 column terms: no tensor-map instance for this K");
    }
}

} // namespace infernix::ops::detail
