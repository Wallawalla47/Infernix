#pragma once

#include "infernix/ops/sampling.h"

namespace infernix::ops {

// One row of filtered verification logits. Size covers K = 1..7.
[[nodiscard]] std::size_t vocabulary_rejection_workspace_bytes(int tokens);

// logits is contiguous FP32 [tokens, K+1] after vocabulary_filter.
// drafts is I32 [K], candidate_ids I32 [16,K], q FP32 [16,K].
// Distinct in-range IDs per column, q the normalized law used to
// draw each draft (zero mass off-list). An absent proposal is
// represented by zero q at its ID. tokens is in [16,262144].
// Temperature is finite and positive. first_position is the first
// produced position, i.e. the old round length plus one.
//
// Write I32 winners [K+1] without mutating inputs. Independently
// for each column j, p = softmax(logits[:,j] / temperature). Use
// sampling_uniform(seed, first_position + j, purpose, 0) throughout.
// Accept draft d with probability min(1,p[d]/q[d]) when q[d]>0
// (SpeculativeAccept), else draw from p. On rejection draw from
// normalized max(p-q,0) (SpeculativeCorrection). Column K draws
// from p (SpeculativeBonus). CDF in token order, FP64 masses.
// A column with +infinity or no finite support selects a nonfinite
// logit so the chain verifier faults only if that column is reached.
// Consume the winners as greedy targets against the original drafts.
// No aliasing. Caller-owned workspace. Capturable, no synchronization.
void vocabulary_rejection(const Tensor& logits, const Tensor& drafts, const Tensor& candidate_ids,
                          const Tensor& q, float temperature, std::uint64_t seed, int first_position,
                          Tensor& winners, WorkspaceArena& work, cudaStream_t stream);

} // namespace infernix::ops
