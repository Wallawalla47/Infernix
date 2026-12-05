#pragma once

// The prefill route of hyper_connection_mix (Qwen4-35B-A3B's geometry: 4 streams of 2,048, rank 256): W_down and W_up
// decoded once a call into BF16 workspace copies (a Q8_G32_FP16 RowSplit matrix as bf16(code * scale), the value its Q8
// MMA tiles dequantize; a bf16_p12 matrix unpacked; a BF16 matrix read in place), then two BF16 TMA tensor-core GEMMs:
// z = W_down Rn with the gates in its store (m and the injects; z rounded to BF16 first, as the composed route stores
// it), and u = W_up m with the collapse in its epilogue on persistent CTAs (W_up's tile rows the 4 streams of 16
// features, read by one striped TMA box, so each thread holds a (feature, token)'s 4 streams and collapses them in
// registers; u rounded to BF16 there as the composed route stores it). Every output accumulates over K in ascending k16 steps in one FP32
// accumulator, as every Q8 and BF16 MMA tile of the composed route does, so the route gives the composed route's bits
// for both codecs. Private to the Op.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// Whether the prefill route serves this call: 4 streams of 2,048 features, rank 256, W_down [rank (+ 4), 8,192] (or
// [rank, 8,192] beside injection rows of their own, `inject_rows` [4, 8,192]: hyper_connection_mix_split) and W_up
// [8,192, rank], each Q8_G32_FP16 RowSplit, BF16 Contiguous or bf16_p12, more than kHcPrefillMinColumns columns and
// A16 policies that are not column-invariant.
inline constexpr std::int32_t kHcPrefillMinColumns = 96;
[[nodiscard]] bool hc_prefill_supported(const Weight& down, const Weight* inject_rows, const Weight& up,
                                        std::int32_t hidden, std::int32_t streams, std::int32_t rank,
                                        std::int32_t columns, LinearPolicy policy) noexcept;

// The workspace the prefill route takes for `columns` columns: the decoded matrices and m, and with `normalized` the
// mix's own normalized residual.
[[nodiscard]] std::size_t hc_prefill_workspace_bytes(const Weight& down, const Weight* inject_rows, const Weight& up,
                                                     std::int32_t streams, std::int32_t rank, std::int32_t columns,
                                                     bool normalized) noexcept;

// x (BF16 [H, T]) and inject (FP32 [S, T], or null when there are no injection rows) from the normalized residual
// (BF16 [S*H, T], the composed route's Rn). Injection rows of their own are decoded under down's rows, so one GEMM
// forms all of z (the split route's own [4, K] projection summed them in another order).
void hc_prefill(const Tensor& normalized, const Weight& down, const Weight* inject_rows, const Weight& up,
                std::int32_t streams, std::int32_t rank, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                cudaStream_t stream);

// The composed route (hyper_connection.cu): the norm, the down linear (and the injection rows' own, `inject_rows`),
// the gates, then W_up and the collapse, each step its own Op. hyper_connection_mix and hyper_connection_mix_split run
// it where neither the fused nor the prefill route serves the call; the op test compares the prefill route with it.
void hc_mix_composed(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight* inject_rows,
                     const Weight& up, LinearPolicy policy, LinearPolicy inject_policy, std::int32_t streams,
                     std::int32_t rank, float eps, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                     cudaStream_t stream);

} // namespace infernix::ops::detail
