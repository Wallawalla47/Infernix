#pragma once
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
// A shape whose matrix ModelOpt calibrated with a static 4-bit activation quantizer (Muse Glimmer 1.5's MLP). The
// quantizer is part of the model's represented arithmetic, so a calibrated matrix (Weight::input_scale set) runs 4-bit
// activations at every width, and a call whose policy does not admit them is refused instead of skipping the quantizer.
// A caller that wants more than the release prescribes asks for it by name: AllowA4Residual, or the terms of
// nvfp4_column_terms.h, two or three 4-bit terms whose first one is no longer the calibrated quantizer's.
// The model's DFlash2 drafter has uncalibrated matrices of the same shapes, which run 16-bit activations.
//
// Every width encodes with the reciprocal quotient and every A4 tile sums K in one order, so a column's output bits
// depend on that column alone: one token decoded, a verification round and any prompt split agree.
inline void refuse_nvfp4_static_a4_as_a16(const Weight& w) {
    if (w.input_scale != 0.0F) {
        throw std::invalid_argument(
            "nvfp4 linear: a statically calibrated W4A4 matrix needs a policy that admits 4-bit activations");
    }
}

inline bool nvfp4_static_a4_every_width(std::int32_t, std::int32_t) { return true; }

// The down projection [6656,19968]'s tensor-map tile, of 128 tokens or 256. Both make 52 CTAs a token tile, one an SM: the
// smaller one waits less for the last round, until the larger one's fewer reads win (RTX 5090, 2026-12-20).
inline Nvfp4ScaleLayout nvfp4_n6656_k19968_tma_layout(std::int32_t tokens) {
    return tokens <= 1152 ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256;
}

// A calibrated matrix's input as terms of nvfp4_column_terms.h where no kernel sees a whole column before it encodes it: one
// power of two for every column, from the calibration. A term holds up to 6 * 448 / p, which is 2^kNvfp4StaticHeadroom to twice
// that times the largest value the calibration saw; what passes even that goes to the next term, and is cut past the last.
inline constexpr int kNvfp4StaticHeadroom = 2;
inline float nvfp4_static_terms_scale(const Weight& w) {
    if (!(w.input_scale > 0.0F) || !std::isfinite(1.0F / w.input_scale)) {
        throw std::invalid_argument("nvfp4 column terms: a matrix without a calibrated input scale");
    }
    return std::ldexp(1.0F, std::ilogb(1.0F / w.input_scale) - kNvfp4StaticHeadroom);
}

// ops::linear under AllowA4 on the calibrated [6656,19968] over row-major activations that are encoded already, of at most 128 columns.
void launch_nvfp4_n6656_k19968(const Nvfp4A4Workspace& x, const Weight& w, Tensor& y, cudaStream_t stream);
// linear_nvfp4_column_terms on [6656,19968], two terms or three, with narrow tiles of its own: the same bits. Its planes are row-major up
// to so many columns: a tensor-map tile spans 128 of them and leaves two thirds of the SMs idle there.
inline constexpr std::int32_t kNvfp4N6656K19968TermsRowMajor = 128;
void launch_nvfp4_n6656_k19968_terms(const Nvfp4ColumnTerms& x, const Weight& w, Tensor& y, cudaStream_t stream);
} // namespace infernix::ops::detail
