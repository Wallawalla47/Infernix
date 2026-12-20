#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

// A column's penalties over its row's committed tokens. token_counts: device I32 [token_domain], read only; null: none. drafts: the
// columns of its row before it, whose drafts it follows.
struct TokenPenalty {
    const std::int32_t* token_counts = nullptr;
    float presence                   = 0.0F;
    float frequency                  = 0.0F;
    std::int32_t drafts              = 0;
};

/**
 * Applies presence and frequency penalties to the columns of a verification round, where sample() would for one token at a
 * time: column c of a row is drawn only after the row's first c drafts were accepted, so its counts are the committed ones and
 * those drafts.
 *
 * logits: contiguous FP32 [physical_rows, columns], a row's columns one after another. inputs: contiguous I32 [columns], the
 * round's input tokens: a row's last committed token, then its drafts; null when no column follows a draft. penalties:
 * device-resident [columns]. For every column c whose token_counts are not null and every v < token_domain, with
 * n = token_counts[v] + #{0 <= i < drafts : inputs[c - i] = v}:
 *
 *   logits[v] = logits[v] - presence * (n > 0) - frequency * n,
 *
 * in sample()'s own FP32 arithmetic, so a draw from the result with no penalty in its SamplingConfig is sample()'s draw with
 * the penalty. The counts are not written: increment_token_counts adds what the round committed.
 */
void apply_token_penalties(Tensor& logits, std::int32_t token_domain, const TokenPenalty* penalties, const std::int32_t* inputs,
                           cudaStream_t stream);

} // namespace infernix::ops
