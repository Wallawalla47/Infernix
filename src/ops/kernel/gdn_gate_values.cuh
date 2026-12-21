#pragma once

// infernix::ops - one Gated DeltaNet head's decay and update gates, shared by the gdn_gating kernel
// and the Gated DeltaNet batch update that evaluates them in place (same bits either way).

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cmath>

namespace infernix::ops {

// ADirect: the third input holds A = -exp(A_log) itself (a GGUF import), used as stored.
template <bool ADirect = false>
__device__ __forceinline__ void gdn_gate_values(__nv_bfloat16 a, __nv_bfloat16 b, float A_log, float dt_bias,
                                                float& g, float& beta) {
    const float sp = softplus(__bfloat162float(a) + dt_bias);
    if constexpr (ADirect) {
        g = A_log * sp;
    } else {
        g = -expf(A_log) * sp;
    }
    beta = sigmoid(__bfloat162float(b));
}

// One Gated DeltaProduct head's decay and its Steps update gates (Mistral 5), shared by gdp_gating and the GDP batch
// update that evaluates them in place: gdn_gate_values on the decay and the first logit, the sigmoid of the others.
template <int Steps>
__device__ __forceinline__ void gdp_gate_values(__nv_bfloat16 decay, const __nv_bfloat16* logits, float A_log,
                                                float dt_bias, float& g, float (&beta)[Steps]) {
    gdn_gate_values(decay, logits[0], A_log, dt_bias, g, beta[0]);
#pragma unroll
    for (int j = 1; j < Steps; ++j) { beta[j] = sigmoid(__bfloat162float(logits[j])); }
}

} // namespace infernix::ops
