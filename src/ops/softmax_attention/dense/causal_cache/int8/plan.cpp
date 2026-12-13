#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/common/causal_cache_plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/fast_tiled_plan.h"
#include <algorithm>

namespace infernix::ops::detail {
namespace {

// INT8's constants of the grouped causal-cache planner (causal_cache_plan.h), as measured.
constexpr CausalCachePlanTraits kInt8Traits{
    .name                      = "INT8",
    .grouped_prefill_max_width = 256,
    .tiled_mxfp8_partition     = false,
    .halved_query_tile         = false,
    .narrow                    = CausalCachePlanTraits::Narrow::SingleColumn,
    .two_cta_budget            = CausalCachePlanTraits::TwoCtaBudget::Heads24OrFourColumns,
    .balance_shift_24          = 5,
    .decode_split64            = true,
};

static_assert(static_cast<int>(Int8KvFamily::Grouped) == static_cast<int>(CausalCacheFamily::Grouped) &&
              static_cast<int>(Int8KvFamily::ParallelGrouped) == static_cast<int>(CausalCacheFamily::ParallelGrouped) &&
              static_cast<int>(Int8KvFamily::Tiled) == static_cast<int>(CausalCacheFamily::Tiled));

} // namespace

Int8KvCausalPlan make_int8_kv_causal_plan(int heads, int width, int batch, CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count) {
    const CausalCachePlan plan = make_causal_cache_plan(kInt8Traits, heads, width, batch, envelope, multiprocessor_count);
    return {static_cast<Int8KvFamily>(plan.family), plan.query_heads, plan.width, plan.batch, plan.envelope,
            plan.partition};
}

std::size_t int8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    const std::size_t grouped =
        causal_cache_grouped_workspace_bytes(kInt8Traits, heads, batch, min_width, max_width, envelope, multiprocessor_count);
    // The fast prompt kernel may split a prompt-route launch's keys across CTAs.
    if (envelope.fast_prompt_kernel && batch == 1 && max_width > kInt8Traits.grouped_prefill_max_width) {
        return std::max(grouped, int8_fast_prompt_workspace_bytes(
                                     heads, std::max(min_width, kInt8Traits.grouped_prefill_max_width + 1), max_width,
                                     envelope.max_visible_keys, envelope.prompt_split_workspace_bytes));
    }
    return grouped;
}

} // namespace infernix::ops::detail
