#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// Reference sparse MQA cache, U8 [528,64,pages]. Each physical token is
// [256 K codes | 256 V codes | K0,K1,V0,V1 FP32 scales]. Unrotated BF16
// K and V [256,T]. For each group of 128, round max(amax/448,scale_floor)
// up to a normal power of two (zero stays zero), then encode E4M3FN RNE
// with saturation. Finite inputs, nonnegative finite floor with 448*floor
// finite. I32 slots [T] are physical token IDs. Negative slots skip the row.
// Active slots must be in range and distinct for writes. Contiguous tensors,
// 8-byte aligned BF16, 4-byte aligned slots and cache, no output aliasing.
void qsa_mqa_fp8_write(const Tensor& k, const Tensor& v, const Tensor& slots,
                       Tensor& cache, float scale_floor, cudaStream_t stream);

// Prefill gather. Duplicate reads allowed. BF16 [512,T] receives [K | V]
// decoded from the stored bytes and scales. Negative slots leave output intact.
void qsa_mqa_fp8_gather(const Tensor& cache, const Tensor& slots, Tensor& out,
                        cudaStream_t stream);

} // namespace infernix::ops
