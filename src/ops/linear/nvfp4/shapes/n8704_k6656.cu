// Muse Glimmer 1.5 30B's attention input parent [8704,6656]: q 4096, k 256, v 256 and the attention gate 4096 rows of
// one nvfp4_mul BlockScale matrix. ModelOpt quantizes its weights only, so every policy runs 16-bit activations.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<8704, 6656>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2 = Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                                Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                Nvfp4SimtBlockOrder::RowsContiguous, 1>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<8, 8, 2, 2, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int Occupancy>
using Wide = Nvfp4A16InterleavedMmaSchedule<Nvfp4A16MmaSchedule<Rows, Tokens, 64, WarpRows, WarpTokens, 2, Occupancy>, 8>;

// Eight K slices at every width, side by side in a narrow tile's warps and in turn in a wide one: one reduction order,
// whatever the call's other columns.
void launch_invariant(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<8, 8, 2, 2, 2>>(x, w, y, stream);
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>>(x, w, y, stream);
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 8, 2>>(x, w, y, stream);
    if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Wide<32, 64, 16, 16, 2>>(x, w, y, stream);
    if (tokens <= 768) return nvfp4_linear_a16_mma<Geometry, Wide<64, 64, 32, 16, 2>>(x, w, y, stream);
    nvfp4_linear_a16_mma<Geometry, Wide<64, 64, 32, 32, 2>>(x, w, y, stream);
}

// AllowA4Residual (nvfp4_column_terms.cuh), prompt calls' route.
template <int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
using Tile = Nvfp4TermsTile<kNvfp4ColumnTerms, BlockTokens, BlockRows, 256, WarpsTokens, WarpsRows, Stages, PerSm>;

void launch_residual(const Tensor& x, const Weight& w, Tensor& y, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr int K  = Geometry::kInputRows;
    const int tokens = x.ne[1];
    auto scope       = workspace.scope();
    const auto terms = allocate_nvfp4_column_terms(workspace, tokens, K, kNvfp4ColumnTerms);
    if (tokens > 128) {
        launch_nvfp4_column_terms_encode<K, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
        return launch_nvfp4_column_terms_tma(w, terms, y, stream);
    }
    launch_nvfp4_column_terms_encode<K, kNvfp4ColumnTerms>(x, terms, stream);
    if (tokens <= 16) return launch_nvfp4_column_terms_gemm<K, Tile<16, 64, 1, 4, 3, 2>>(w, terms, y, stream);
    if (tokens <= 32) return launch_nvfp4_column_terms_gemm<K, Tile<32, 64, 2, 4, 2, 2>>(w, terms, y, stream);
    launch_nvfp4_column_terms_gemm<K, Tile<64, 64, 4, 2, 2, 1>>(w, terms, y, stream);
}
std::size_t residual_bytes(std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_column_terms(layout, tokens, Geometry::kInputRows, kNvfp4ColumnTerms);
    return layout.peak_bytes(1);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N8704K6656{8704, 6656, launch_a16, nullptr, uses_a4, launch_invariant, false,
                                        launch_residual, residual_bytes};
} // namespace infernix::ops::detail
