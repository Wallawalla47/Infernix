#pragma once

// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h) over an input that the kernel before it encoded, and the same MLP
// with both inputs as two or three 4-bit terms.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// The widest call that takes one: wider ones read a tiled plane.
inline constexpr std::int32_t kRoundedMlpEncodedTokens = 128;

// x: the [6656, T] input in the 4-bit activations of `gate_up`, row-major, as launch_nvfp4_a4_quantize writes them with the
// reciprocal quotient. The bits of rounded_mlp_fused_nvfp4 on the values; `ws` as it asks for T columns.
void rounded_mlp_fused_nvfp4_encoded(const Nvfp4A4Workspace& x, const Weight& gate_up, const Weight& down, Tensor& out, WorkspaceArena& ws,
                                     cudaStream_t stream);

// The MLP over more than the release's 4 bits: both inputs as x.terms NVFP4 terms (nvfp4_column_terms.h), two (8-bit class) or three
// (16-bit class). x: the [6656, T] input as encode_nvfp4_column_terms writes it, every column under its own scale; `product`: room for
// the [19968, T] product's planes, of as many terms, all under nvfp4_static_terms_scale(down), since a tile holds a few of a column's
// values only. x is row-major up to kRoundedMlpTermsRowMajor columns, kNvfp4ColumnTermsTiled past them. The bits, at every T, of
// linear_nvfp4_column_terms(gate_up), the model's SwiGLU, encode_nvfp4_column_terms (reciprocal) under that scale and
// linear_nvfp4_column_terms(down) as separate launches.
// Replies with two terms run on tiles of their own (ops/linear/nvfp4/nvfp4_terms_tile.h), whose down projection sums in another order.
inline constexpr std::int32_t kRoundedMlpTermsRowMajor = 64;
void rounded_mlp_terms_nvfp4(const Nvfp4ColumnTerms& x, const Weight& gate_up, const Weight& down, const Nvfp4ColumnTerms& product, Tensor& out,
                             cudaStream_t stream);

} // namespace infernix::ops::detail
