#pragma once

#include "core/tensor.h"
#include "ops/launcher/rope.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// Every drafter's but Muse Glimmer's (1e-5).
inline constexpr float kRmsnormRopeEpsilon = 1.0e-6F;

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k,
                              std::int32_t tokens, cudaStream_t stream);

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                std::int32_t tokens, cudaStream_t stream);

void rmsnorm_rope_prepared_launch(const Tensor& positions, const Tensor* q_norm_weight,
                              const Tensor& k_norm_weight, const PreparedRope& prepared,
                              Tensor* q, Tensor& k, std::int32_t tokens, float epsilon, cudaStream_t stream);

void rmsnorm_rope_text_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, const Tensor& q_in, const Tensor& k_in,
                              Tensor& q_out, Tensor& k_out, std::int32_t tokens,
                              cudaStream_t stream);

} // namespace infernix::ops::detail
