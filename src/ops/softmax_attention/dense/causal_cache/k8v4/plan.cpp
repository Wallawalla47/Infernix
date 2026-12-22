#include "ops/softmax_attention/dense/causal_cache/k8v4/plan.h"
#include "ops/softmax_attention/common/causal_cache_plan.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/window_prompt.h"
#include <algorithm>

namespace infernix::ops::detail {
namespace {

// K8V4's constants of the grouped causal-cache planner (causal_cache_plan.h), as measured.
constexpr CausalCachePlanTraits kK8V4Traits{
    .name                      = "K8V4",
    .grouped_prefill_max_width = 80,
    .tiled_mxfp8_partition     = true,
    .halved_query_tile         = true,
    .narrow                    = CausalCachePlanTraits::Narrow::SingleColumn,
    .two_cta_budget            = CausalCachePlanTraits::TwoCtaBudget::Narrow,
    .balance_shift_24          = 6,
    .decode_split64            = false,
};

static_assert(static_cast<int>(K8V4KvFamily::Grouped) == static_cast<int>(CausalCacheFamily::Grouped) &&
              static_cast<int>(K8V4KvFamily::ParallelGrouped) == static_cast<int>(CausalCacheFamily::ParallelGrouped) &&
              static_cast<int>(K8V4KvFamily::Tiled) == static_cast<int>(CausalCacheFamily::Tiled));

} // namespace

K8V4KvCausalPlan make_k8v4_kv_causal_plan(int heads, int width, int batch, CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count) {
    const CausalCachePlan plan = make_causal_cache_plan(kK8V4Traits, heads, width, batch, envelope, multiprocessor_count);
    return {static_cast<K8V4KvFamily>(plan.family), plan.query_heads, plan.width, plan.batch, plan.query_tile, plan.envelope,
            plan.partition};
}

std::size_t k8v4_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    const std::size_t grouped =
        causal_cache_grouped_workspace_bytes(kK8V4Traits, heads, batch, min_width, max_width, envelope, multiprocessor_count);
    const int first = std::max(min_width, kK8V4Traits.grouped_prefill_max_width + 1);
    if (batch != 1 || max_width < first) { return grouped; }
    // A tiled call's split partials, beside its stage of exact rows with a window.
    return std::max({grouped,
                     mxfp8_tiled_workspace_bytes(heads, first, max_width, envelope.max_visible_keys, multiprocessor_count,
                                                 envelope.prompt_split_workspace_bytes),
                     nvfp4_window_prompt_workspace_bytes(heads, kv_heads, first, max_width, envelope.max_visible_keys,
                                                         multiprocessor_count, envelope.prompt_split_workspace_bytes,
                                                         true)});
}

} // namespace infernix::ops::detail
