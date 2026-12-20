#pragma once

#include "ops/linear/bf16/bf16_launch.h"

namespace infernix::ops::detail {

[[nodiscard]] Bf16Launch select_bf16_n14336_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n48_k2560(std::int32_t tokens);
// Qwen4-35B-A3B (shapes/qwen4_35b.cu).
[[nodiscard]] Bf16Launch select_bf16_n9856_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n64_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n12288_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2048_k4096(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1024_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2048_k512(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n260_k8192(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k8192(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n8192_k256(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n96_k2560(std::int32_t tokens);
// Mistral 5's GDP decay and beta rows (shapes/n96_k3072.cu).
[[nodiscard]] Bf16Launch select_bf16_n96_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n18432_k3072(std::int32_t tokens);
// The same projection with rows [0,16896) written to qkv and [16896,18432) to z (gdn_input_proj).
void launch_bf16_n18432_k3072_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, cudaStream_t stream);
[[nodiscard]] Bf16Launch select_bf16_n3072_k1536(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n768_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k768(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1664_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k6656(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1152_k1536(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3456_k1152(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1152_k1152(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n4304_k1152(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1152_k4304(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n4608_k4608(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2560_k4608(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k4608(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n13952_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n324_k10240(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n320_k10240(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n10240_k320(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n12800_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n248320_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2560_k6144(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2560_k2560(std::int32_t tokens);
// Qwen3.8-Flash-Next projections NVIDIA stores BF16 (the bit-exact artifact): GDN q/k/v/z and the
// shared expert.
[[nodiscard]] Bf16Launch select_bf16_n16384_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1280_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n2560_k640(std::int32_t tokens);
// A DSpine drafter's bridge (the 27B drafter's code read, bridge projection and write): the skinny GEMV
// in launches of 16 columns up to 128 (shapes/dspine_bridge.cu).
[[nodiscard]] Bf16Launch select_bf16_n1024_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1536_k1024(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k512(std::int32_t tokens);


// Runtime-shape GEMM fallback for any (n, k) the table above does not specialise.
[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens);

// Match the one-column skinny GEMV at every width. Some prompt shapes
// run several independent column tiles in one launch (bf16_general.cu).
[[nodiscard]] Bf16Launch bf16_column_invariant_launch();

} // namespace infernix::ops::detail
