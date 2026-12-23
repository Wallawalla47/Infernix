#pragma once

#include "infernix/ops/sampling.h"

namespace infernix::ops {

// Largest transient extent over both filtering routes. One sequence
// at a time, from one target to sixteen verification columns. No state.
[[nodiscard]] std::size_t vocabulary_filter_workspace_bytes(int tokens);

// Adjust contiguous FP32 logits [tokens, width] in place for a top_k=0,
// positive-temperature Gumbel draw. A column sees the committed counts
// and its preceding draft IDs, including reasoning-close transitions.
// drafts is device I32 [width-1], null exactly for a single draw.
// The config is passed by value. Its mask, if present, spans width rows.
//
// Retain weights >= min_p * peak and, for top_p < 1, the shortest
// descending prefix reaching top_p of the original mass (at least one,
// lower ID first on ties). Excluded or NaN logits become -infinity.
// Nonfinite winners still reach sample()'s fault reporting. A subsequent
// full_vocabulary sample must omit adjustments already applied here.
// Does not modify config operands, counts, drafts or random state.
void vocabulary_filter(Tensor& logits, SamplingConfig config, const Tensor* drafts,
                       WorkspaceArena& work, cudaStream_t stream);

} // namespace infernix::ops
