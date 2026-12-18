#pragma once

#include "infernix/ops/offloaded_sparse_moe.h"

namespace infernix::ops {

// Mistral 5: logits FP32 [512,T], bias FP32 [512]. Select the ten largest
// sigmoid(logit)+bias, ties to the lower expert id. NaN ranks as -inf.
// Divide the unbiased sigmoid by the sum in selection order, then apply
// the routed scale. ids and weights are [10,T]. The dense shared expert
// has no gate (shared_gate [T] receives 1). The dispatch mask is preserved.
// All tensors are disjoint, contiguous and naturally aligned.
void moe_route_sigmoid(const Tensor& logits, const Tensor& bias, float scale, MoeRouting& routing,
                       cudaStream_t stream);

// As above, with correctly rounded FP32 sigmoid, addition of the
// bias, exact selected sum rounded once to FP32, division and scaling.
void lossless_moe_route_sigmoid(const Tensor& logits, const Tensor& bias, float scale, MoeRouting& routing,
                                cudaStream_t stream);

// BF16 [768,10*T] expert results in dispatch slot order. For each latent
// feature reduce the ten weighted values in FP32, round to BF16, then
// RMS-normalize each column (eps 1e-5). BF16 normalized values multiply
// BF16 weight [768] into BF16 output [768,T]. Masked columns are zero.
void latent_combine_norm(const Tensor& experts, const MoeRouting& routing, const Tensor& weight,
                         Tensor& out, cudaStream_t stream);

// Each FP32 product rounds before the exact sum. Round that sum to
// FP32 then BF16, the exact mean of BF16 squares to FP32, and add
// epsilon and take rsqrt with one FP32 rounding each. Multiply in
// FP32, round to BF16, then apply the BF16 gain in BF16.
void lossless_latent_combine_norm(const Tensor& experts, const MoeRouting& routing, const Tensor& weight,
                                  Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
