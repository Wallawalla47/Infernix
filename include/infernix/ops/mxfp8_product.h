#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/lossless_linear.h"

namespace infernix::ops {

// Block-scaled E4M3 GEMM on the represented inputs described below.
// Native sm_120a MMA, FP32 accumulation in increasing groups of 32,
// one BF16 output cast. No scratch or split K. Operand planes are
// contiguous, disjoint and aligned to 16 B. Normal activation and
// weight scales must keep products and accumulations finite.
// Supports Nano's [N,K] = [4608|512|4096|12288,3072] and
// [3072,4096|12288], T in [1,16384]. A column is independent of T.
void mxfp8_product(const Tensor& codes, const Tensor& scales, const Weight& weight, Tensor& output,
                   cudaStream_t stream);

// Lossless products on the declared MX codes. The dynamic quantization
// step is outside the product. Activation codes FP8_E4M3FN [K,T] and
// scales U8 [K/32,T] in mxfp8_activation order. Groups decode with a
// factor of 2^(byte-127). All codes and scales finite. Output BF16
// [N,T], rounded once after exact summation. Contiguous disjoint
// planes, no workspace or implicit conversion to BF16 operands.
void lossless_mxfp8_product(const Tensor& codes, const Tensor& scales, const Weight& weight, Tensor& output,
                            cudaStream_t stream);

// The tiled form uses one ungated MXFP4 record per 64 columns. Up is
// [4096,768], down [768,4096]. The input and output maps are as for
// lossless_linear_tiles. An absent map is identity, a negative input
// column reads zeros and a negative output column omits that write.
void lossless_mxfp4_mxfp8_tiles(const Tensor& codes, const Tensor& scales, const std::int32_t* input_columns,
                                int columns, const LosslessTile* tiles, Tensor& output,
                                const std::int32_t* output_columns, cudaStream_t stream);

} // namespace infernix::ops
