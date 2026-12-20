#pragma once

#include "core/tensor.h"
#include "infernix/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

// The largest top_k of a row, and the widest token domain.
inline constexpr std::int32_t kSampleTopKMaximum   = 64;
inline constexpr std::int32_t kSampleTopKMaxDomain = 1024 * 256;

[[nodiscard]] constexpr bool sample_top_k_admits(float temperature, std::int32_t top_k) noexcept {
    return !(temperature > 0.0F) || (top_k >= 1 && top_k <= kSampleTopKMaximum);
}

[[nodiscard]] std::size_t sample_top_k_workspace_bytes(std::int32_t token_domain, std::int32_t columns) noexcept;

/**
 * Draws one token a column from a support of at most 64 tokens: for every row sample_top_k_admits, the token
 * sampling_support followed by sample() with full_vocabulary draws, with the same bits throughout.
 *
 * logits: contiguous FP32 [physical_rows, B], physical_rows >= token_domain. out and logical_positions: contiguous I32 [B].
 * configs: device-resident [B], read only; token_counts must be null (apply_token_penalties comes first). For row b with
 * temperature T > 0, over the tokens whose adjusted value a_v (mask at position zero, reasoning exclusions) is finite:
 *
 *   S      = sampling_support's set for top_k, top_p and min_p;
 *   out[b] = argmax over S of a_v / T + g_v, g_v sample()'s full-vocabulary noise of (seed, produced position, v), the
 *            lower id among equals.
 *
 * A row with T <= 0 gives its largest a_v, the lower id among equals. A row without a finite choice is reported as sample()
 * reports it. The selection is exact: the 64 best tokens in the order (a_v descending, id ascending) lie in the 64 groups of 64
 * consecutive tokens whose best tokens come first in it.
 */
void sample_top_k(const Tensor& logits, Tensor& out, std::int32_t token_domain, const SamplingConfig* configs,
                  const Tensor& logical_positions, std::int32_t purpose, void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream);

} // namespace infernix::ops
