#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/softmax_attention.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/operands.h"

namespace infernix::ops::detail {
// pv8 runs the kernel's 8-bit (E4M3) PV form.
void k8v4_kv_tiled_attention(const CausalAttentionOperands&, K8V4KvReadView, CausalKvPartition,
                             bool pv8, WorkspaceArena&, cudaStream_t);

// The same call over a layer with an exact window: its exact pairs on the INT8 prompt kernel over `stage`, the others
// from codes (nvfp4/window_prompt.h).
void k8v4_kv_window_prompt_attention(const CausalAttentionOperands&, K8V4KvReadView, const KVWindowStage& stage,
                                     CausalAttentionExecutionEnvelope, WorkspaceArena&, DeviceExecutionView);
} // namespace infernix::ops::detail
