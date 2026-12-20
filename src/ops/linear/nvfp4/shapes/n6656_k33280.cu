// Muse Glimmer 1.5's DFlash2 drafter's feature projection (five target taps) [6656,33280] in NVFP4 (nvfp4_mul
// BlockScale): a round's committed columns with 16-bit activations and, wide, a prefill's context in two 4-bit terms
// (AllowA4Residual). No column-invariant route (a drafter's projections change acceptance, never output).
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<6656, 33280>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2 = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                Nvfp4SimtBlockOrder::RowsContiguous, 1>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 256)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 64, 32, 32, 2, 2>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

// The tensor-map GEMM at every width: only prompt widths gain by it.
void launch_residual(const Tensor& x, const Weight& w, Tensor& y, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr int K  = Geometry::kInputRows;
    auto scope       = workspace.scope();
    const auto terms = allocate_nvfp4_column_terms(workspace, x.ne[1], K, kNvfp4ColumnTerms);
    launch_nvfp4_column_terms_encode<K, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
    launch_nvfp4_column_terms_tma(w, terms, y, stream);
}
std::size_t residual_bytes(std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_column_terms(layout, tokens, Geometry::kInputRows, kNvfp4ColumnTerms);
    return layout.peak_bytes(1);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N6656K33280{6656, 33280, launch_a16, nullptr, uses_a4, nullptr, false, launch_residual, residual_bytes};
} // namespace infernix::ops::detail
