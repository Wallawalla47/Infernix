#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// Per-token sparse indexer, D = 128, four query heads. Every finite BF16 row has
// its own FP32 scale: zero for an all-zero row, otherwise the smallest normal
// power of two s with 448*s >= max(abs(row)). Codes are E4M3FN round-to-nearest
// even of row/s (signed zero for zero scale). Neither pooling nor RoPE applies.
// T > 0. Tensors are contiguous except for the stated column pitches. BF16
// vectors and codes need 8- and 4-byte alignment respectively, scalars natural
// alignment. Outputs are disjoint from each other and all inputs. No workspace.
//
// q BF16 [128,4,T] -> codes FP8 [128,4,T], factors FP32 [4,T]. With no weights,
// factors are the raw scales. With BF16 weights [4,T] (pitch 4 or 132 words,
// e.g. the last four rows of [wk | weights_proj]), return the signed factors
// RN32(RN32(weight*s) * RN32(1/sqrt(512))) for the score after each head's
// unscaled dot and ReLU. The caller supplies weights with finite products.
void qsa_index_query_fp8(const Tensor& q, const Tensor* weights, Tensor& codes, Tensor& factors,
                         cudaStream_t stream);

struct QsaIndexKeyNorm {
    Tensor weight; // BF16 [128]
    Tensor bias;   // BF16 [128]
};

// keys BF16 [128,T] (pitch 128 or 132 words). With norm, first compute
// B((x - mean) * rsqrt(variance + 1e-6) * weight + bias), FP32 accumulation
// and B = BF16 RN. Use finite inputs with finite FP32 intermediates and
// BF16 results. With null norm, supply the normalized BF16 rows directly.
//
// slots I32 [T] supplies physical token slots (64 * page + offset), distinct
// and in range for active columns. Negative slots skip writes. Only these
// slots change in the FP8 [128,64,1,pages] and FP32 [1,64,1,pages] planes.
// The Program resolves addresses, owns the planes and orders their readers.
void qsa_index_key_fp8(const Tensor& keys, const QsaIndexKeyNorm* norm, const Tensor& slots,
                       Tensor& codes, Tensor& scales, cudaStream_t stream);

} // namespace infernix::ops
