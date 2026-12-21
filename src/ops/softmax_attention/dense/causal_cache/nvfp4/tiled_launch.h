#pragma once
#include "ops/softmax_attention/dense/causal_cache/nvfp4/operands.h"

namespace infernix::ops::detail {
// `stage`: the call's exact rows (kv_window.h), empty for a layer without a window.
void nvfp4_kv_tiled_attention(const CausalAttentionOperands&, Nvfp4KvReadView, const KVWindowStage& stage,
                              cudaStream_t);
} // namespace infernix::ops::detail
