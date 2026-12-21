// Muse Glimmer 1.5 30B's MLP gate/up parent [39936,6656]: gate 19968 rows over up 19968 rows of one nvfp4_mul
// BlockScale matrix with one static activation scale (nvfp4_static_a4.h).
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry          = Nvfp4Geometry<39936, 6656>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2 = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using T16R64            = Nvfp4A4MmaSchedule<16, 64, 256, 1, 4, 2, 2>;
using T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

// The DFlash2 drafter's uncalibrated matrix of the same shape, 16-bit activations at every width.
Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<8, 8, 2, 2, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<128, 64, 64, 32, 32, 2, 1>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    refuse_nvfp4_static_a4_as_a16(w);
    select_a16(x.ne[1])(x, w, y, stream);
}

// AllowA4Residual (nvfp4_column_terms.cuh): the DFlash2 drafter's blocks of several lanes.
void launch_residual(const Tensor& x, const Weight& w, Tensor& y, WorkspaceArena& workspace, cudaStream_t stream) {
    refuse_nvfp4_static_a4_as_a16(w);
    constexpr int K  = Geometry::kInputRows;
    const int tokens = x.ne[1];
    auto scope       = workspace.scope();
    const auto terms = allocate_nvfp4_column_terms(workspace, tokens, K, kNvfp4ColumnTerms);
    if (tokens > 64) {
        launch_nvfp4_column_terms_encode<K, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
        return launch_nvfp4_column_terms_tma(w, terms, y, stream);
    }
    launch_nvfp4_column_terms_encode<K, kNvfp4ColumnTerms>(x, terms, stream);
    launch_nvfp4_column_terms_gemm<K, Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 64, 256, 4, 2, 2, 1>>(w, terms, y, stream);
}
std::size_t residual_bytes(std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_column_terms(layout, tokens, Geometry::kInputRows, kNvfp4ColumnTerms);
    return layout.peak_bytes(1);
}

Nvfp4A4Route select_a4(std::int32_t tokens) {
    if (tokens >= 256) {
        return nvfp4_a4_tma_route<Nvfp4GeometryId::N39936K6656, Nvfp4ScaleLayout::Tiled256, true>();
    }
    if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
    if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, T32R128>();
    if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T64R128>();
    if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T128R128Pipelined>();
    return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
}
} // namespace

const Nvfp4LinearShape kNvfp4N39936K6656{39936, 6656, launch_a16, launch_nvfp4_a4<select_a4>,
                                         nvfp4_static_a4_every_width, nullptr, false, launch_residual, residual_bytes};
} // namespace infernix::ops::detail
