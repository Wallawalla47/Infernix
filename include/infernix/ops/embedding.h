#pragma once

#include "core/device.h" // DeviceFault
#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T] and `out` is contiguous BF16 [D,T]. An id outside [0,vocab) embeds
 * zeros in its column and reports `fault` (core DeviceFault) instead of reading outside the table;
 * every other column is unchanged. `table` has logical shape [vocab,D] and is contiguous BF16, BF16_P12 P12Rows
 * (BF16 packed at load, include/infernix/ops/bf16_p12.h; D a multiple of 8), Q6_G64_FP16 RowSplit, Q8_G32_FP16
 * RowSplit, or FP8_E4M3FN_ROW_BF16 RowScale. Dense BF16 values, and the BF16 values of a packed table, are copied
 * bit-exactly. For quantized tables,
 * the oracle independently decodes each code and multiplies it
 * by the exact stored scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered domains are Q6 `[248320,5120]`, Q8 `[248320,2048]` or
 * `[248320,5120]`, and FP8 `[248320,5120]`. Q6/Q8 scales are FP16; FP8 has one BF16 multiplier per
 * row and requires 4-byte-aligned output storage. Q6/Q8 planes and outputs need only their element
 * alignment. `out` must not overlap `ids` or any table plane.
 * There is no workspace or persistent state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream, DeviceFault fault = {});

/**
 * embedding() of a BF16_P12 P12Rows table on at most `ctas` CTAs (each looping over tokens), for a gather enqueued
 * beside other work (a prompt's next call embedded on a side stream while the current call runs): from a table in
 * pinned host memory it holds a few SMs on PCIe reads instead of the whole GPU. The same output bits as embedding();
 * `ids` may be in pinned host memory. `ctas` >= 1.
 */
void embedding_beside(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream, std::int32_t ctas,
                      DeviceFault fault = {});

} // namespace infernix::ops
