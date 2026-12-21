#pragma once

#include "infernix/ops/qsa.h"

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

// Design reference only. Expand one selected sequence for exact BF16
// paged attention. U8 cache as above, I32 tables [stride,rows], I32
// selector and inclusive last position [1]. Logical tokens 0..last are
// decoded through the selected physical page table into separate BF16
// K and V [256,64,1,pages] in logical order. Leave later tokens untouched.
// Emit I32 identity [pages] = 0..pages-1. 1 <= pages <= stride, last
// within those pages. Valid selector and active page IDs, contiguous
// disjoint outputs. Same alignment requirements as the gather above.
void qsa_mqa_fp8_expand(const Tensor& cache, const Tensor& tables, const Tensor& selector,
                        const Tensor& last, Tensor& k, Tensor& v, Tensor& identity, cudaStream_t stream);

// Same Q, token IDs, counts, batch and output as qsa_mqa_attention. Read
// the 16-byte aligned U8 [528,64,pages] device cache directly. Finite
// FP32 intermediates, valid table IDs. All widths use fixed 64-token
// partitions with a shared FP32 merge. Disjoint 256-byte aligned scratch.
[[nodiscard]] std::size_t qsa_mqa_fp8_workspace_bytes(std::int32_t max_columns);
void qsa_mqa_fp8_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                           const Tensor& cache, const QsaBatch& batch, void* workspace,
                           std::size_t workspace_bytes, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
