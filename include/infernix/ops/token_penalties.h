#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

// A column's penalties over its row's committed tokens. token_counts: device I32 [token_domain], read only; null: none.
struct TokenPenalty {
    const std::int32_t* token_counts = nullptr;
    float presence                   = 0.0F;
    float frequency                  = 0.0F;
};

/**
 * Applies presence and frequency penalties to the columns of a verification round, where sample() would for one token at a
 * time: column c of a row is drawn only after the row's first c drafts were accepted, so its counts are the committed ones and
 * those drafts.
 *
 * logits: contiguous FP32 [physical_rows, width * B], row b's columns at b * width. inputs: contiguous I32 [width * B], the
 * round's input tokens: a row's last committed token, then its drafts; null when width is 1. penalties: device-resident
 * [width * B]. For every column c of row b whose token_counts are not null and every v < token_domain, with
 * n = token_counts[v] + #{1 <= i <= c : inputs[b * width + i] = v}:
 *
 *   logits[v] = logits[v] - presence * (n > 0) - frequency * n,
 *
 * in sample()'s own FP32 arithmetic, so a draw from the result with no penalty in its SamplingConfig is sample()'s draw with
 * the penalty. The counts are not written: increment_token_counts adds what the round committed.
 */
void apply_token_penalties(Tensor& logits, std::int32_t token_domain, const TokenPenalty* penalties, const std::int32_t* inputs,
                           std::int32_t width, cudaStream_t stream);

} // namespace infernix::ops
