#pragma once

#include "core/tensor.h"
#include "infernix/ops/direction_cut.h"
#include "infernix/ops/q8_g128.h"
#include "models/muse_glimmer/geometry.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_f16.h"
#include "ops/linear/nvfp4/nvfp4_terms_tile.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace infernix::models::muse_glimmer::residual_rms {

enum class Route : std::uint8_t { Fused, ShapeFallback, DeviceFallback };
inline constexpr std::int32_t kMaxRows = static_cast<std::int32_t>(kTargetWindow);
inline constexpr float kPostEps = 1e-8F, kNextEps = 1e-5F;

// `next` as the activations of the projection that reads it, written beside its values: the bits of the encoder that
// projection would launch.
struct NextPlanes {
    enum class Form : std::uint8_t {
        None,
        Terms,      // ops::detail::encode_nvfp4_column_terms, every column under its own scale, row-major
        TiledTerms, // the same in kNvfp4ColumnTermsTiled; the last tile's padding is left as it was, which no stored output reads
        Codes,      // a calibrated matrix's 4-bit activations, row-major (ops::detail::launch_nvfp4_a4_quantize, reciprocal)
        Fixed16,    // an 8-bit matrix's fixed-point ones, ops::q8_g128_encode with Bits16
        Fixed8,     // and with Bits8
        FineTerms,  // Terms and TiledTerms with three terms instead of two
        TiledFineTerms,
        F16,        // the values themselves for the FP16 tiles, ops::detail::encode_nvfp4_f16_columns
        Records,    // Terms for the tiles of replies, ops::detail::encode_nvfp4_term_records, every column under its own scale
    } form = Form::None;
    [[nodiscard]] static constexpr Form terms_form(int terms, bool tiled) noexcept {
        if (terms == ops::detail::kNvfp4FineTerms) { return tiled ? Form::TiledFineTerms : Form::FineTerms; }
        return tiled ? Form::TiledTerms : Form::Terms;
    }
    ops::detail::Nvfp4ColumnTerms terms;
    ops::detail::Nvfp4A4Workspace codes;
    float divisor = 0.F; // of `codes`: the matrix's Weight::input_scale_divisor
    ops::Q8G128Planes fixed;
    ops::detail::Nvfp4F16Columns f16;
    ops::detail::Nvfp4TermRecords records;
};

struct Receipt {
    Route route;
    std::uint32_t rows = 0, launches = 0;
};

[[nodiscard]] constexpr Route select(std::int32_t features, std::int32_t rows, int capability) noexcept {
    if (features != static_cast<std::int32_t>(kTargetHiddenSize) || rows < 1 || rows > kMaxRows) {
        return Route::ShapeFallback;
    }
    return capability == 120 ? Route::Fused : Route::DeviceFallback;
}

// Private ModelOpt target glue, not an Engine route. For pinned dimensions:
// residual <- bf16(residual + bf16(RMSOffset(branch, post_gain, 1e-8)));
// next <- bf16(RMSOffset(residual, next_gain, 1e-5)).
// Separate BF16 buffers [6656,rows]; gains [6656]. Nothing is enqueued on fallback.
// Matching geometry with invalid views throws before touching outputs.
//
// An active `cut` (--ablate, docs/ablate.md) takes the direction's part out of the normed branch y before the add:
// residual <- bf16(residual + (y - fl32(alpha c) d)), c = d . y in FP32 in the norm's own order, the difference one FMA and
// unrounded. It is an instance of its own; a column whose lane is not cut (lane_on) keeps the plain instance's bits.
[[nodiscard]] Receipt try_fused(const Tensor& branch, const Tensor& post_gain, Tensor& residual,
                                const Tensor& next_gain, Tensor& next, int capability, cudaStream_t stream,
                                const ops::DirectionCut& cut = {}, const NextPlanes& planes = {});

} // namespace infernix::models::muse_glimmer::residual_rms
