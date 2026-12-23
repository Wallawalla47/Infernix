#pragma once

#include "core/weight.h"
#include "infernix/ops/offloaded_sparse_moe.h"

namespace infernix::ops {

// A short call's way from its block's input to its routed experts, in one kernel: the router's FP32 logits and
// moe_route_sigmoid, the latent projection (x BF16 [768,T]), moe_dispatch with its route log, and what
// moe_experts(x, ..., cpu_planned = true, x_prepared = true) with these source, max_jobs, workspace and outputs expects to
// have run: the encoding of x and, where the source's CPU channel serves the call, the plan of the CPU's jobs. Every output
// is the separate calls' (the entries of one expert in column order).
//
// router: BF16 [512,3072]. down: BF16 or Q8_G32_FP16 [768,3072]. exchange: latent_front_exchange_bytes() of device memory
// that the caller fills with 0xFF bytes once and keeps for these calls alone. A call leaves it as it found it, so calls
// that share it follow each other. latent_front_admits says whether a call can take it: at most kLatentFrontColumns columns
// of a pinned MXFP4 bank on the exact 16-bit route.
inline constexpr int kLatentFrontColumns = 8;
[[nodiscard]] std::size_t latent_front_exchange_bytes() noexcept;
[[nodiscard]] bool latent_front_admits(const Weight& router, const Weight& down, const MoeExpertSource& source,
                                       std::int32_t columns);
void latent_front(const Tensor& input, const Weight& router, const Weight& down, const Tensor& bias, float scale, void* exchange,
                  MoeRouting& routing, MoeDispatch& dispatch, std::int32_t* route_log, Tensor& x, const MoeExpertSource& source,
                  std::int32_t max_jobs, void* workspace, const Tensor& outputs, cudaStream_t stream);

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
