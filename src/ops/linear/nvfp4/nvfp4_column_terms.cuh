#pragma once

// The GEMM over nvfp4_column_terms.h's row-major planes, for calls of decode and verification widths; the tensor-map tile
// (nvfp4_column_terms_tma.cu) gives the same bits.

#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

struct Nvfp4ColumnScaleEpilogue {
    const float* inverse;

    __device__ __forceinline__ float apply(int, int token, float value) const { return __fmul_rn(value, inverse[token]); }
};

inline Nvfp4A4Operands nvfp4_column_terms_operands(const Weight& w, const Nvfp4ColumnTerms& x, int tokens, Nvfp4ScaleLayout layout) {
    return {x.codes,
            x.scales,
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            w.n,
            w.k,
            tokens,
            nvfp4_a16_alpha(w),
            layout,
            x.terms,
            x.code_plane,
            x.scale_plane,
            w.streamed};
}

template <int K, int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages, int PerSm, int Terms = kNvfp4ColumnTerms>
void launch_nvfp4_column_terms_tile(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    using Schedule = Nvfp4A4MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, Terms>;
    launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, K>>(nvfp4_column_terms_operands(w, x, y.ne[1], Nvfp4ScaleLayout::RowMajor),
                                                            LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                                            Nvfp4ColumnScaleEpilogue{x.inverse}, stream, {}, pdl::Dependency::Programmatic);
}

} // namespace infernix::ops::detail
