#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/common/causal_cache_plan.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include <algorithm>

namespace infernix::ops::detail {
namespace {

// FP8's constants of the grouped causal-cache planner (causal_cache_plan.h), as measured.
constexpr CausalCachePlanTraits kFp8Traits{
    .name                      = "FP8",
    .grouped_prefill_max_width = 80,
    .tiled_mxfp8_partition     = true,
    .halved_query_tile         = false,
    .narrow                    = CausalCachePlanTraits::Narrow::SingleColumn,
    .two_cta_budget            = CausalCachePlanTraits::TwoCtaBudget::Narrow,
    .balance_shift_24          = 6,
    .decode_split64            = false,
};

static_assert(static_cast<int>(Fp8KvFamily::Grouped) == static_cast<int>(CausalCacheFamily::Grouped) &&
              static_cast<int>(Fp8KvFamily::ParallelGrouped) == static_cast<int>(CausalCacheFamily::ParallelGrouped) &&
              static_cast<int>(Fp8KvFamily::Tiled) == static_cast<int>(CausalCacheFamily::Tiled));

} // namespace

Fp8KvCausalPlan make_fp8_kv_causal_plan(int heads, int width, int batch, CausalAttentionExecutionEnvelope envelope,
                                        int multiprocessor_count) {
    const CausalCachePlan plan = make_causal_cache_plan(kFp8Traits, heads, width, batch, envelope, multiprocessor_count);
    return {static_cast<Fp8KvFamily>(plan.family), plan.query_heads, plan.width, plan.batch, plan.envelope,
            plan.partition};
}

std::size_t fp8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    const std::size_t grouped =
        causal_cache_grouped_workspace_bytes(kFp8Traits, heads, batch, min_width, max_width, envelope, multiprocessor_count);
    return std::max(grouped, mxfp8_tiled_workspace_bytes(heads, std::max(min_width, kFp8Traits.grouped_prefill_max_width + 1),
                                                         max_width, envelope.max_visible_keys, multiprocessor_count,
                                                         envelope.prompt_split_workspace_bytes));
}

} // namespace infernix::ops::detail
