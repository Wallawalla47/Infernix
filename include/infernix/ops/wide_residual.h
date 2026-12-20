#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

struct DirectionCut;

// Static three-stream mixer. All tensors are contiguous, 16-byte aligned BF16, H = 3072.
// Streams are [3*H, T], feature d of stream s at s*H+d. Other activations are [H, T].
// Writable tensors must be disjoint from each other and all other operands. T > 0.
// Coefficients are represented BF16 words folded by the model at load.
struct WideResidualWrite {
    std::uint16_t retention[3]; // 1 - max_forget * sigmoid(-retention_logit)
    std::uint16_t scale[3];     // 2 * sigmoid(write_logit)
};

struct WideResidualRead {
    std::uint16_t mix[3]; // sigmoid(read_logit)
    Tensor weight;        // [H], direct RMSNorm weight
    Tensor output;
};

// Each read independently forms z = B(sum_s mix_s * X_s) from the resulting streams,
// then output = B(weight * B(z / sqrt(mean(z^2) + 1e-5))). B rounds to BF16.
// The dot product and reduction accumulate in FP32. No workspace or allocation.
// Expand initializes all streams from the same embedding before the reads.
void wide_residual_expand(const Tensor& embedding, Tensor& streams, const WideResidualRead& first,
                          const WideResidualRead* second, cudaStream_t stream);

// Read existing streams without modifying them, including a standalone final readout.
void wide_residual_read(const Tensor& streams, const WideResidualRead& first,
                        const WideResidualRead* second, cudaStream_t stream);

// In place, before either read, X_s = B(F(B(retention_s * X_s) + scale_s * U)), F rounding to FP32
// (the product is exact), as native BF16 addcmul computes it. U = update, or B(update + extra) for two
// branches. A single read can feed the head.
void wide_residual_boundary(Tensor& streams, const WideResidualWrite& write, const Tensor& update,
                            const Tensor* extra, const WideResidualRead& first,
                            const WideResidualRead* second, cudaStream_t stream);

// Exact variants of the same three operations, with the same layouts,
// coefficient and update boundaries. For each output use the exact dot
// rounded once to BF16, exact mean of its squares rounded once to FP32,
// FP32 epsilon addition and rsqrt, BF16 rounding after the FP32 multiply
// by that inverse root and again after the norm weight. Finite operands
// and intermediates. No scratch. The output itself holds the mixed row.
void lossless_wide_residual_expand(const Tensor& embedding, Tensor& streams, const WideResidualRead& first,
                                   const WideResidualRead* second, cudaStream_t stream);
void lossless_wide_residual_read(const Tensor& streams, const WideResidualRead& first,
                                 const WideResidualRead* second, cudaStream_t stream);
void lossless_wide_residual_boundary(Tensor& streams, const WideResidualWrite& write, const Tensor& update,
                                     const Tensor* extra, const WideResidualRead& first,
                                     const WideResidualRead* second, cudaStream_t stream);

// Native boundary with a direction cut (direction_cut.h) on U.
// Compute c = dot(d,U) and replace U by U - alpha*c*d in FP32
// before scaling, without another BF16 cast. Retain the same stream
// and normalization rounding points. Direction d is an aligned FP32
// unit vector of length 3072, 0 < alpha <= 4. Optional lane switches
// address slots[column / width], width dividing T. Disabled columns
// have the plain boundary's exact bits. No additional workspace.
void wide_residual_cut_boundary(Tensor& streams, const WideResidualWrite& write, const Tensor& update,
                                const Tensor* extra, const WideResidualRead& first,
                                const WideResidualRead* second, const DirectionCut& cut, cudaStream_t stream);

// Mistral 5's MTP has no wide residual. Apply the same two BF16
// rounding points and epsilon to a single [3072,T] row stream. With a
// second pair, normalize both independently into [6144,T], first on top
// (embedding, then hidden). No scratch. Disjoint output.
void mtp_normalize(const Tensor& first, const Tensor& weight, const Tensor* second,
                   const Tensor* second_weight, Tensor& out, cudaStream_t stream);

// residual += update (or residual += bf16(extra + update)), each sum rounded to BF16 as residual_add
// rounds it, then the norm above of the new residual into `out`. [3072,T] throughout, disjoint.
void mtp_add_normalize(const Tensor& update, const Tensor* extra, Tensor& residual, const Tensor& weight,
                       Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
