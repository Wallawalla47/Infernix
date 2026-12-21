#pragma once

#include "infernix/ops/softmax_attention.h"
#include "ops/softmax_attention/common/causal_partition.h"

namespace infernix::ops::detail {

enum class Nvfp4KvFamily { Grouped, ParallelGrouped, Tiled };

struct Nvfp4KvCausalPlan {
    Nvfp4KvFamily family;
    int query_heads, width, batch, query_tile;
    CausalAttentionExecutionEnvelope envelope;
    CausalKvPartition partition;
};

Nvfp4KvCausalPlan make_nvfp4_kv_causal_plan(int heads, int width, int batch,
                                            CausalAttentionExecutionEnvelope envelope,
                                            int multiprocessor_count);
// For a layer with or without an exact window.
std::size_t nvfp4_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width, int max_width,
                                     CausalAttentionExecutionEnvelope envelope,
                                     int multiprocessor_count);

} // namespace infernix::ops::detail
