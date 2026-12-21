#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/common/causal_cache_plan.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/fast_prompt_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/window_prompt.h"
#include <algorithm>

namespace infernix::ops::detail {
namespace {

// NVFP4's constants of the grouped causal-cache planner (causal_cache_plan.h), as measured.
constexpr CausalCachePlanTraits kNvfp4Traits{
    .name                      = "NVFP4",
    .grouped_prefill_max_width = 192,
    .tiled_mxfp8_partition     = false,
    .halved_query_tile         = true,
    .narrow                    = CausalCachePlanTraits::Narrow::TwoRowTiles,
    .two_cta_budget            = CausalCachePlanTraits::TwoCtaBudget::Narrow,
    .balance_shift_24          = 6,
    .decode_split64            = false,
};

static_assert(static_cast<int>(Nvfp4KvFamily::Grouped) == static_cast<int>(CausalCacheFamily::Grouped) &&
              static_cast<int>(Nvfp4KvFamily::ParallelGrouped) == static_cast<int>(CausalCacheFamily::ParallelGrouped) &&
              static_cast<int>(Nvfp4KvFamily::Tiled) == static_cast<int>(CausalCacheFamily::Tiled));

} // namespace

Nvfp4KvCausalPlan make_nvfp4_kv_causal_plan(int heads, int width, int batch, CausalAttentionExecutionEnvelope envelope,
                                            int multiprocessor_count) {
    const CausalCachePlan plan = make_causal_cache_plan(kNvfp4Traits, heads, width, batch, envelope, multiprocessor_count);
    return {static_cast<Nvfp4KvFamily>(plan.family), plan.query_heads, plan.width, plan.batch, plan.query_tile, plan.envelope,
            plan.partition};
}

std::size_t nvfp4_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    std::size_t bytes =
        causal_cache_grouped_workspace_bytes(kNvfp4Traits, heads, batch, min_width, max_width, envelope, multiprocessor_count);
    if (batch != 1 || max_width <= kNvfp4Traits.grouped_prefill_max_width) { return bytes; }
    // The fast prompt kernels publish FP32 split partials for the merge, and a windowed call holds its stage.
    const int first = std::max(min_width, kNvfp4Traits.grouped_prefill_max_width + 1);
    const bool fast = envelope.fast_prompt_kernel && nvfp4_fast_prompt_applies(envelope.max_visible_keys);
    if (fast) {
        bytes = std::max(bytes, mxfp8_tiled_workspace_bytes(heads, first, max_width, envelope.max_visible_keys,
                                                            multiprocessor_count,
                                                            envelope.prompt_split_workspace_bytes));
    }
    return std::max(bytes, nvfp4_window_prompt_workspace_bytes(heads, kv_heads, first, max_width,
                                                               envelope.max_visible_keys, multiprocessor_count,
                                                               envelope.prompt_split_workspace_bytes, fast));
}

} // namespace infernix::ops::detail
