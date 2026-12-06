#pragma once

// infernix::ops::detail - private launch prototypes for the loop Ops. Included by the wrapper (host)
// and defined by the launcher (.cu). Not part of the public api. See docs/op-development.md §2.

#include "infernix/ops/loop.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

void loop_entry_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                       const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                       const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                       float* stats, float* u, cudaStream_t stream);
void loop_mix_launch(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
                     const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
                     float* stats, float* u, cudaStream_t stream);
void loop_mix_project_launch(const Tensor& previous, std::span<const LoopMixDown> mixers,
                             Tensor& u, Tensor& stats, cudaStream_t stream);
void loop_mix_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                           const LoopGateRow& kappa, const LoopGateRow& gamma,
                           cudaStream_t stream);
void loop_cd_hidden_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega,
                           bool rms_match, cudaStream_t stream);
void loop_stream_gram_launch(const Tensor& up, std::int32_t streams, Tensor& gram, cudaStream_t stream);
void loop_entry_streams_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                               const Tensor& anchor_norm, const Tensor& down, const Tensor& up, const Tensor& gram,
                               const LoopGateRow& state_gate, const LoopGateRow& mix_gate, const LoopStreamForm& form,
                               Tensor& out, float* stats, float* u, float* delta_scale, cudaStream_t stream);
void loop_mix_streams_project_launch(const Tensor& previous, std::span<const LoopMixDown> mixers, std::int32_t streams,
                                     Tensor& u, Tensor& stats, cudaStream_t stream);
void loop_mix_streams_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                                   const Tensor& gram, const LoopGateRow& kappa, const LoopGateRow& gamma,
                                   const LoopStreamForm& form, Tensor& scale, cudaStream_t stream);
void loop_cd_hidden_streams_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                                   std::int32_t streams, cudaStream_t stream);
} // namespace infernix::ops::detail
