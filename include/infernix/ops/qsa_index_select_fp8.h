#pragma once

#include "infernix/ops/qsa.h"

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

// Per-token, causal FP8 selection. T = batch.batch * batch.width > 0. Uses only
// QsaBatch's I32 block_tables [stride,rows], table_rows [batch], positions [T]
// and context_bound. Supply valid rows, physical index pages and KV positions
// p in [0,bound), where bound = context_bound or max_context when zero,
// 1 <= bound <= max_context <= 2^20. Table stride covers bound. No tails.
//
// Inputs as produced by qsa_index_{query,key}_fp8 with signed query weights:
// E4M3FN queries [128,4,T], FP32 factors [4,T], E4M3FN keys [128,64,1,pages],
// FP32 key scales [1,64,1,pages]. Use finite values and finite intermediates.
// Each key 0..p scores scale * sum_h factor_h * relu(dot(query_h, key)).
// FP32 dot: lane l sums components 4*l..4*l+3 then 64+4*l..67+4*l
// in order, followed by XOR butterfly 8,4,2,1. Accumulate the four complete
// rectified dots with FP32 FMA in head order from zero, then scale once.
//
// I32 counts [T] = -1 for p < 2048 (dense, selected untouched), else 2048.
// I32 selected [2048,T] receives the best 2048 logical positions in ascending
// position order. Equal scores (including signed zeros) prefer lower positions.
// All tensors contiguous, 4-byte aligned. Outputs and 8-byte aligned scratch
// disjoint from one another and inputs. Scratch may be null for zero bytes.
// Sizing at max_context covers any tighter bound. No host read of device data.
[[nodiscard]] std::size_t qsa_index_select_fp8_scratch_bytes(std::int32_t columns,
                                                             std::int32_t max_context);

void qsa_index_select_fp8(const Tensor& queries, const Tensor& factors, const Tensor& keys,
                          const Tensor& scales, const QsaBatch& batch, std::int32_t max_context,
                          void* scratch, std::size_t scratch_bytes, Tensor& selected,
                          Tensor& counts, cudaStream_t stream);

// Same layout, scratch, counts and tie rules. Round each exact 128-term
// dot to FP32, rectify, round each signed head product to FP32, round the
// exact sum of those products to FP32, then multiply by the key scale
// with one FP32 rounding. All rounding is to nearest, ties to even.
void lossless_qsa_index_select_fp8(const Tensor& queries, const Tensor& factors, const Tensor& keys,
                                   const Tensor& scales, const QsaBatch& batch, std::int32_t max_context,
                                   void* scratch, std::size_t scratch_bytes, Tensor& selected,
                                   Tensor& counts, cudaStream_t stream);

// Pack selected positions for lossless_paged_attention with ratio 1.
// Input IDs and counts as above. Output I32 [words,T] contiguous,
// covering every selected position, with 1..32768 words per column.
// Dense columns have all bits set. Attention applies causality.
void lossless_qsa_index_mask(const Tensor& selected, const Tensor& counts, Tensor& mask, cudaStream_t stream);

} // namespace infernix::ops
