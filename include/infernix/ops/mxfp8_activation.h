#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// Byte 0 represents the least UE8M0 power. FlashInfer's SM120
// activation quantizer instead returns signed zeros for that group.
enum class Mxfp8ZeroScale { MinimumPower, FlushToZero };

// Dynamic MXFP8. Finite BF16 [K,T] -> FP8_E4M3FN [K,T] codes and
// U8 [K/32,T] UE8M0 exponents. Each group of 32 consecutive inputs
// takes the least scale 2^(e-127), e >= 0, covering its peak at 448
// (zero group: e = 0). Round to nearest even, preserving signed zero.
// Contiguous, disjoint arrays with 8/4/1 byte alignment respectively.
// K = 768, 3072, 4096 or 12288 and 1 <= T <= 2^20. No workspace.
void mxfp8_activation(const Tensor& x, Tensor& codes, Tensor& exponents, Mxfp8ZeroScale zero, cudaStream_t stream);

} // namespace infernix::ops
