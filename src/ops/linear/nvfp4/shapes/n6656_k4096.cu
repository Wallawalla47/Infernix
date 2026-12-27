// Muse Glimmer 1.5 30B's attention output projection [6656,4096] (nvfp4_mul BlockScale). ModelOpt quantizes its
// weights only, so every policy runs 16-bit activations.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"
#include "ops/linear/nvfp4/nvfp4_invariant_ring.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<6656, 4096>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using C2 = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                Nvfp4SimtBlockOrder::RowsContiguous, 1>;

// Cold L2, us at 8, 16, 24, 32, 64, 96 and 128 columns (RTX 5090, 22 December 2026): 14.2, 15.9, 23.2, 25.3, 35.7, 38.1 and 56.7.
using Tile8  = Nvfp4SlicedRowsInstance<8, 8, 2, 4, 1, 3>;
using Tile16 = Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1, 3>;
using Tile24 = Nvfp4SlicedRowsInstance<24, 8, 2, 4, 1>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Tile8>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Tile16>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Tile24>;
    if (tokens > 64 && tokens <= 96) return nvfp4_linear_a16_ring<Geometry, 8, 128, 32, 8, 1, 8, 1>;
    if (tokens <= 128) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedRowsInstance<32, 4, 2, 2, 2>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int Occupancy>
using Wide = Nvfp4A16InterleavedMmaSchedule<Nvfp4A16MmaSchedule<Rows, Tokens, 64, WarpRows, WarpTokens, 2, Occupancy>, 8>;

// Eight K slices at every width, side by side in a narrow tile's warps and in turn in the ring and the wide tile: one
// reduction order, whatever the call's other columns.
void launch_invariant(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Tile8>(x, w, y, stream);
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Tile16>(x, w, y, stream);
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Tile24>(x, w, y, stream);
    if (tokens <= 32) return nvfp4_linear_a16_ring<Geometry, 8, 64, 32, 4, 1, 8, 1>(x, w, y, stream);
    if (tokens <= 96) return nvfp4_linear_a16_ring<Geometry, 8, 128, 32, 8, 1, 8, 1>(x, w, y, stream);
    if (tokens <= 128) return nvfp4_linear_a16_ring<Geometry, 8, 32, 32, 2, 2, 4, 2>(x, w, y, stream);
    nvfp4_linear_a16_mma<Geometry, Wide<64, 64, 32, 16, 2>>(x, w, y, stream);
}

// AllowA4Residual (nvfp4_column_terms.h).
void launch_terms(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    constexpr int K = Geometry::kInputRows;
    if (x.terms == kNvfp4FineTerms) { // stages and blocks an SM as their planes leave room for
        constexpr int kThree = kNvfp4FineTerms;
        if (y.ne[1] <= 16) return launch_nvfp4_column_terms_tile<K, 16, 64, 256, 1, 4, 3, 2, kThree>(w, x, y, stream);
        if (y.ne[1] <= 32) return launch_nvfp4_column_terms_tile<K, 32, 64, 256, 2, 4, 3, 1, kThree>(w, x, y, stream);
        if (y.ne[1] <= 96) return launch_nvfp4_column_terms_tile<K, 32, 128, 256, 2, 4, 2, 1, kThree>(w, x, y, stream);
        return launch_nvfp4_column_terms_tile<K, 64, 128, 256, 4, 2, 2, 1, kThree>(w, x, y, stream);
    }
    if (y.ne[1] <= 16) return launch_nvfp4_column_terms_tile<K, 16, 64, 256, 1, 4, 3, 2>(w, x, y, stream);
    if (y.ne[1] <= 32) return launch_nvfp4_column_terms_tile<K, 32, 64, 256, 2, 4, 3, 2>(w, x, y, stream);
    if (y.ne[1] <= 48) return launch_nvfp4_column_terms_tile<K, 48, 64, 256, 3, 4, 3, 1>(w, x, y, stream); // of 48, 13.4 against 14.5 us (RTX 5090, 2026-12-27)
    if (y.ne[1] <= 64) return launch_nvfp4_column_terms_tile<K, 64, 64, 256, 4, 2, 3, 1>(w, x, y, stream);
    launch_nvfp4_column_terms_tile<K, 64, 128, 256, 4, 2, 2, 1>(w, x, y, stream);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N6656K4096{6656, 4096, launch_a16, nullptr, uses_a4, launch_invariant, false,
                                        launch_terms, 128, 1, kNvfp4ColumnTerms, true};
} // namespace infernix::ops::detail
