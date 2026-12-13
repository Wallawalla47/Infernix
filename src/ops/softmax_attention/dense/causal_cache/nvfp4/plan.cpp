#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/common/causal_cache_plan.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/fast_prompt_launch.h"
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

std::size_t nvfp4_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    const std::size_t grouped =
        causal_cache_grouped_workspace_bytes(kNvfp4Traits, heads, batch, min_width, max_width, envelope, multiprocessor_count);
    // The fast prompt kernel publishes FP32 split partials for the merge.
    if (envelope.fast_prompt_kernel && batch == 1 && max_width > kNvfp4Traits.grouped_prefill_max_width &&
        nvfp4_fast_prompt_applies(envelope.max_visible_keys)) {
        return std::max(grouped, mxfp8_tiled_workspace_bytes(
                                     heads, std::max(min_width, kNvfp4Traits.grouped_prefill_max_width + 1), max_width,
                                     envelope.max_visible_keys, multiprocessor_count,
                                     envelope.prompt_split_workspace_bytes));
    }
    return grouped;
}

} // namespace infernix::ops::detail
