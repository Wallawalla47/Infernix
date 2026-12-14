#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace infernix::ops {

// The coefficients of a RoPE rotation by `angle` radians (the FP64 position times its FP64 inverse frequency): the
// angle less its nearest whole turn in FP64, then FP32 sincos. Every text rotation (the split Op, the fused norm
// forms and the four QSA rotations) uses this one helper, so their bits agree; an FP32 angle erred by up to ~0.06 rad
// at 1M positions (candidates RX-94/95).
__device__ __forceinline__ void reduced_sincos(double angle, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const float reduced = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, sine, cosine);
}

} // namespace infernix::ops
