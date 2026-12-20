#pragma once

// The --lossless route's own small kernels: exact copies, and products rounded once. Its other operations are the shared
// ones (infernix/ops/lossless_*.h), whose attention takes heads 256 wide: Muse's 128 lie in the first half, zeros after.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infernix::models::muse_glimmer::kernels {

// Rows ids[t] of the RG16 table, each element's exact value rounded to BF16.
void lossless_embedding(const int* ids, const Weight& w, Tensor& out, cudaStream_t stream);
// out [256, heads, T] = bf16(x scale), x BF16 [128 heads, T].
void lossless_pad_scale(const Tensor& x, float scale, Tensor& out, cudaStream_t stream);
// out [128 heads, T] = x [256, heads, T] without its padding.
void lossless_unpad(const Tensor& x, Tensor& out, cudaStream_t stream);

// `count` stored positions from `first` in planes of 256-value rows: position p in row p % unit of page table[p / unit]
// (a global layer), or without a table in row lane_row + p % unit (a ring).
struct KeySource {
    const std::uint16_t *key = nullptr, *value = nullptr;
    const int* table         = nullptr;
    std::size_t lane_row     = 0;
    int unit = 0, first = 0, count = 0;
};
// The stored rows, then the call's own (`key` and `value`, BF16 [256, T]), padded: BF16 [256, 2, count + T].
void lossless_gather_keys(const KeySource& from, const Tensor& key, const Tensor& value, Tensor& keys, Tensor& values,
                          cudaStream_t stream);
// out = fp32(x by), FP32 and possibly x itself; x FP32 or BF16.
void lossless_scale(const Tensor& x, float by, Tensor& out, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::kernels
