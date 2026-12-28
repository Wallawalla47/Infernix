#pragma once

// The certified head's inside, for its test alone.

#include "infernix/ops/certified_head.h"

namespace infernix::ops::testing {

// The upper bound u[r, t] of every row and column, FP32 [rows, T], before anything is left out.
void certified_head_bounds(const Tensor& x, const CertifiedHeadScreen& screen, std::int32_t rows, Tensor& bounds, WorkspaceArena& workspace, cudaStream_t stream);

// Every later certified_head_logits call multiplies what its bound adds to the copy's score by `factor`: below 1 the bound no longer holds, and the test has
// to notice. 1 is the Op.
void shrink_certified_bound(float factor) noexcept;
// certified_head_bounds of a split head.
void split_head_bounds(const Tensor& x, const SplitHead& head, Tensor& bounds, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops::testing
