// Muse Glimmer 1.5's vision tower: the MLP's up projection [8960,1536] (nvfp4_mul BlockScale). ModelOpt quantizes its
// weights only, so a call runs 16-bit activations, or under AllowA4Residual from 129 columns three 4-bit terms (nvfp4_column_terms.h),
// 16 bits' precision to about a BF16 value's rounding. 1536 is six K blocks of 256: at most four K warps, as [13824,2304].
// An image is four patch rows or more and up to 4,096 a call. No column-invariant route: an encode has one width.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

#include <limits>

namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<8960, 1536>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 4, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

void launch_terms(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    launch_nvfp4_column_terms_tile<1536, 128, 128, 128, 4, 2, 2, 1, kNvfp4FineTerms>(w, x, y, stream);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N8960K1536{8960, 1536, launch_a16, nullptr, uses_a4, nullptr, false,
                                        launch_terms, std::numeric_limits<std::int32_t>::max(), 129, kNvfp4FineTerms};
} // namespace infernix::ops::detail
