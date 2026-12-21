#include "ops/softmax_attention/dense/causal_cache/nvfp4/fast_prompt_launch.h"
#include "ops/softmax_attention/common/causal_tiled_merge.cuh"
#include "ops/softmax_attention/common/mxfp8_tiled_launch.cuh"
#include "ops/softmax_attention/common/nvfp4_tiled_values.cuh"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/schedule.cuh"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/window_prompt.h"

namespace infernix::ops::detail {
void nvfp4_kv_fast_prompt_attention(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                                    CausalAttentionExecutionEnvelope envelope,
                                    WorkspaceArena& workspace, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    auto scope                = workspace.scope();
    const auto partition =
        mxfp8_tiled_partition(p.query_heads, p.width, static_cast<int>(p.visible_capacity),
                              execution.multiprocessor_count, envelope.prompt_split_workspace_bytes);
    const auto partial =
        allocate_causal_partials(workspace, p.query_heads, p.width, partition.capacity, 1);
    const auto invoke = [&]<class G>() {
        launch_mxfp8_kv_tiled_mma<G, Nvfp4KvArenaTiledSchedule, Nvfp4TiledKeys,
                                  Nvfp4G16TiledValues>(p, cache, partition, partial.view(),
                                                       envelope.fast_prompt_pv8, stream);
        launch_causal_tiled_merge<G, true>(p, cache.valid_columns, partition, partial.view(),
                                           stream);
    };
    with_causal_geometry(p.query_heads, invoke);
}

void nvfp4_kv_window_prompt_attention(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                                      const KVWindowStage& stage, CausalAttentionExecutionEnvelope envelope,
                                      WorkspaceArena& workspace, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    auto scope                = workspace.scope();
    const auto plan           = nvfp4_window_prompt_plan(p.query_heads, p.width, p.visible_capacity,
                                                         execution.multiprocessor_count,
                                                         envelope.prompt_split_workspace_bytes);
    const auto partial = allocate_causal_partials(workspace, p.query_heads, p.width, plan.splits(), 1).view();
    // The 8-bit PV form of the MXFP8 tiled kernel carries its rows and sums times 256.
    const bool pv8   = envelope.fast_prompt_pv8;
    const float gain = pv8 && plan.codes.capacity > 0 ? 256.0F : 1.0F;
    nvfp4_window_exact_attention(p, cache.valid_columns, stage, plan.exact_splits, partial, gain, pv8, stream);
    with_causal_geometry(p.query_heads, [&]<class G>() {
        if (plan.codes.capacity > 0) {
            CausalAttentionOperands codes = p;
            codes.visible_capacity        = p.visible_capacity - kNvfp4WindowKeyLag;
            const std::int64_t rows = static_cast<std::int64_t>(plan.exact_splits) * p.query_heads * p.width;
            const CausalPartialView rest{partial.acc + rows * kCausalHeadDim, partial.maximum + rows,
                                         partial.sum + rows};
            launch_mxfp8_kv_tiled_mma<G, Nvfp4KvArenaTiledSchedule, Nvfp4WindowTiledKeys, Nvfp4G16TiledValues>(
                codes, cache, plan.codes, rest, pv8, stream);
        }
        launch_causal_tiled_merge<G, true>(p, cache.valid_columns, plan.codes, partial, stream, plan.exact_splits,
                                           kNvfp4WindowKeyLag);
    });
}
} // namespace infernix::ops::detail
