#include "ops/softmax_attention/dense/causal_cache/nvfp4/launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/grouped_routes.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/instances.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/template_launch.cuh"
#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/tiled_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/fast_prompt_launch.h"

namespace infernix::ops::detail {
namespace {

template <class Input>
void execute_grouped(const Tensor& q, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     const std::uint32_t* tree_masks, Input input, const Nvfp4KvCausalPlan& plan,
                     WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    auto view =
        make_quantized_causal_cache_view<Nvfp4KvCacheView<Input::writes_cache>>(cache, valid, rows);
    view.tree_masks    = tree_masks;
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    const auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys);
    with_causal_geometry(plan.query_heads, [&]<class G>() {
        nvfp4_kv_grouped_geometry<G>(p, view, input, plan.partition, partial.view(), stream);
    });
}

void execute_parallel(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                      const Nvfp4KvCausalPlan& plan, WorkspaceArena& workspace,
                      cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    with_causal_geometry(plan.query_heads, [&]<class G>() {
        nvfp4_kv_parallel_geometry<G>(p, cache, plan.query_tile, plan.partition, partial.view(), stream);
    });
}

// A Tiled-family call whose keys are all in the cache; `stage` holds its exact rows, or nothing without a window.
void execute_prompt(const CausalAttentionOperands& p, Nvfp4KvReadView cache, const KVWindowStage& stage,
                    CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                    DeviceExecutionView execution) {
    const bool fast = envelope.fast_prompt_kernel && nvfp4_fast_prompt_applies(envelope.max_visible_keys);
    if (!fast)
        nvfp4_kv_tiled_attention(p, cache, stage, execution.stream);
    else if (stage.k_codes == nullptr)
        nvfp4_kv_fast_prompt_attention(p, cache, envelope, workspace, execution);
    else
        nvfp4_kv_window_prompt_attention(p, cache, stage, envelope, workspace, execution);
}

} // namespace

void nvfp4_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const Tensor& positions, const Tensor& valid, const Tensor& rows,
                               const Tensor& tree_masks, float scale, PagedKVBatchLayerView cache,
                               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                               Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto plan           = make_nvfp4_kv_causal_plan(q.ne[1], q.ne[2], q.ne[3], envelope,
                                                          execution.multiprocessor_count);
    const auto* tree = static_cast<const std::uint32_t*>(tree_masks.data);
    if (tree != nullptr && plan.family == Nvfp4KvFamily::Tiled)
        throw std::invalid_argument("NVFP4 attention: a verification tree needs the "
                                    "grouped routes");
    if (plan.family == Nvfp4KvFamily::Tiled) {
        const auto p    = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys);
        const auto view = make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(cache, &valid, &rows);
        if (!cache.window.present()) {
            kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
            execute_prompt(p, view, KVWindowStage{}, envelope, workspace, execution);
            return;
        }
        // The call reads its exact keys from one stage: the slots' rows, and its own, which replace slots only once
        // the attention has read them.
        auto scope       = workspace.scope();
        const auto stage = allocate_kv_window_stage(workspace, q.ne[2], cache.num_kv_heads);
        kv_cache_append_nvfp4_batch_launch(k, v, positions, valid, rows, cache, stream, &stage);
        kv_window_stage_nvfp4_launch(positions, valid, rows, cache, stage, q.ne[2], false, stream);
        execute_prompt(p, view, stage, envelope, workspace, execution);
        kv_window_commit_nvfp4_launch(positions, valid, rows, cache, stage, q.ne[2], stream);
    } else if (plan.family == Nvfp4KvFamily::ParallelGrouped) {
        kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
        const auto p = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys);
        auto view = make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(cache, &valid, &rows);
        view.tree_masks = tree;
        execute_parallel(p, view, plan, workspace, stream);
    } else {
        execute_grouped(q, positions, scale, cache, &valid, &rows, tree,
                        CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                                          static_cast<const __nv_bfloat16*>(v.data)},
                        plan, workspace, out, stream);
    }
}

void nvfp4_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                               const PagedKVLayerView& cache,
                               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                               Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto plan =
        make_nvfp4_kv_causal_plan(q.ne[1], q.ne[2], 1, envelope, execution.multiprocessor_count);
    const auto view = single_row_paged_kv_batch_view(cache);
    if (plan.family == Nvfp4KvFamily::Tiled) {
        auto scope = workspace.scope();
        KVWindowStage stage{};
        if (view.window.present()) {
            stage = allocate_kv_window_stage(workspace, q.ne[2], view.num_kv_heads);
            kv_window_stage_nvfp4_launch(positions, Tensor{}, Tensor{}, view, stage, q.ne[2], true, stream);
        }
        execute_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
                       make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(view), stage, envelope, workspace,
                       execution);
    } else if (plan.family == Nvfp4KvFamily::ParallelGrouped)
        execute_parallel(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
                         make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(view), plan,
                         workspace, stream);
    else
        execute_grouped(q, positions, scale, view, nullptr, nullptr, nullptr, CausalCachedInput{},
                        plan, workspace, out, stream);
}

void nvfp4_kv_cached_rows_attention(const Tensor& q, const Tensor& positions, const Tensor& valid,
                                    const Tensor& rows, float scale, PagedKVBatchLayerView cache,
                                    CausalAttentionExecutionEnvelope envelope, std::int32_t call_batch,
                                    WorkspaceArena& workspace, Tensor& out, DeviceExecutionView execution) {
    auto plan = make_nvfp4_kv_causal_plan(q.ne[1], 1, call_batch, envelope,
                                          execution.multiprocessor_count);
    if (plan.family != Nvfp4KvFamily::Grouped || q.ne[2] != 1)
        throw std::logic_error("NVFP4 attention: one-column rows take the grouped route");
    plan.batch = q.ne[3];
    execute_grouped(q, positions, scale, cache, &valid, &rows, nullptr, CausalCachedInput{}, plan,
                    workspace, out, execution.stream);
}

std::size_t nvfp4_kv_cached_rows_workspace_bytes(int heads, int call_batch, int rows,
                                                 CausalAttentionExecutionEnvelope envelope,
                                                 int multiprocessor_count) {
    const auto plan = make_nvfp4_kv_causal_plan(heads, 1, call_batch, envelope, multiprocessor_count);
    WorkspaceLayoutBuilder layout;
    (void)allocate_causal_partials(layout, heads, 1, plan.partition.capacity, rows);
    return layout.peak_bytes(1);
}

} // namespace infernix::ops::detail
