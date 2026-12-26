// Muse Glimmer 1.5 30B's MLP down projection [6656,19968] (nvfp4_mul BlockScale) with a static activation scale
// (nvfp4_static_a4.h).
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry          = Nvfp4Geometry<6656, 19968>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2 = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                Nvfp4SimtBlockOrder::RowsContiguous, 1>;
using T16R64            = Nvfp4A4MmaSchedule<16, 64, 256, 1, 4, 2, 2>;
using T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using T64R64            = Nvfp4A4MmaSchedule<64, 64, 256, 4, 2, 3, 1>;
using T128R64           = Nvfp4A4MmaSchedule<128, 64, 256, 4, 2, 3, 1>;
using T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;

// The DFlash2 drafter's uncalibrated matrix of the same shape, 16-bit activations at every width.
Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<16, 4, 2, 4, 2>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 64, 32, 32, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    refuse_nvfp4_static_a4_as_a16(w);
    select_a16(x.ne[1])(x, w, y, stream);
}

// AllowA4Residual (nvfp4_column_terms.h): the DFlash2 drafter's blocks of several lanes. Three terms are the target's.
void launch_terms(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    if (x.terms == kNvfp4FineTerms) return launch_nvfp4_n6656_k19968_terms(x, w, y, stream); // of at most 64 columns, row-major in both
    launch_nvfp4_column_terms_tile<Geometry::kInputRows, 64, 64, 256, 4, 2, 2, 1>(w, x, y, stream);
}

Nvfp4A4Route select_a4(std::int32_t tokens) {
    if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
    // One read of the matrix for all the columns and three stages (RTX 5090, 2026-12-22): 45.9 against 52.5 us for 32-column blocks at 64
    // columns, 62.5 against 80.2 at 128; at 96 those of 32 columns and 128 rows stay ahead, 54.8 against 60.2.
    if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, T32R64>();
    if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T64R64>();
    if (tokens <= 96) return nvfp4_a4_mma_route<Geometry, T32R128>();
    if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T128R64>();
    if (tokens <= 192) return nvfp4_a4_mma_route<Geometry, T64R128>();
    if (nvfp4_n6656_k19968_tma_layout(tokens) == Nvfp4ScaleLayout::Tiled128) {
        return nvfp4_a4_tma_route<Nvfp4GeometryId::N6656K19968, Nvfp4ScaleLayout::Tiled128, true>();
    }
    return nvfp4_a4_tma_route<Nvfp4GeometryId::N6656K19968, Nvfp4ScaleLayout::Tiled256, true>();
}
} // namespace

void launch_nvfp4_n6656_k19968(const Nvfp4A4Workspace& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    const Nvfp4A4Route route = select_a4(y.ne[1]);
    if (route.scales != Nvfp4ScaleLayout::RowMajor) throw std::invalid_argument("nvfp4 [6656,19968]: too many columns for a row-major input");
    route.launch(w, y, x, y.ne[1], stream);
}

void launch_nvfp4_n6656_k19968_terms(const Nvfp4ColumnTerms& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    constexpr int K = Geometry::kInputRows, kTwo = kNvfp4ColumnTerms, kThree = kNvfp4FineTerms;
    const int tokens = y.ne[1];
    if (x.terms != kTwo && x.terms != kThree) throw std::invalid_argument("nvfp4 [6656,19968]: two terms or three");
    if (tokens > kNvfp4N6656K19968TermsRowMajor) return launch_nvfp4_column_terms_tma(w, x, y, stream);
    // Blocks of 32 columns and 128 rows up to 96, of 64 and 128 past them: 156 and 104 of them on 170 SMs (RTX 5090, 2026-12-25: 67 and
    // 98 us in two terms, 84 and 139 in three, where the tensor-map tile takes 118 and 120, 173 and 174).
    if (x.terms == kTwo) {
        if (tokens <= 16) return launch_nvfp4_column_terms_tile<K, 16, 64, 256, 1, 4, 3, 2, kTwo>(w, x, y, stream);
        if (tokens <= 32) return launch_nvfp4_column_terms_tile<K, 32, 64, 256, 2, 4, 3, 2, kTwo>(w, x, y, stream);
        if (tokens <= 64) return launch_nvfp4_column_terms_tile<K, 64, 64, 256, 4, 2, 3, 1, kTwo>(w, x, y, stream);
        if (tokens <= 96) return launch_nvfp4_column_terms_tile<K, 32, 128, 256, 2, 4, 2, 1, kTwo>(w, x, y, stream);
        return launch_nvfp4_column_terms_tile<K, 64, 128, 256, 4, 2, 2, 1, kTwo>(w, x, y, stream);
    }
    if (tokens <= 16) return launch_nvfp4_column_terms_tile<K, 16, 64, 256, 1, 4, 3, 2, kThree>(w, x, y, stream);
    if (tokens <= 32) return launch_nvfp4_column_terms_tile<K, 32, 64, 256, 2, 4, 3, 1, kThree>(w, x, y, stream);
    if (tokens <= 96) return launch_nvfp4_column_terms_tile<K, 32, 128, 256, 2, 4, 2, 1, kThree>(w, x, y, stream);
    launch_nvfp4_column_terms_tile<K, 64, 128, 256, 4, 2, 2, 1, kThree>(w, x, y, stream);
}

const Nvfp4LinearShape kNvfp4N6656K19968{6656, 19968, launch_a16, launch_nvfp4_a4<select_a4>,
                                         nvfp4_static_a4_every_width, nullptr, false, launch_terms, 64, 1, kNvfp4ColumnTerms, true};
} // namespace infernix::ops::detail
