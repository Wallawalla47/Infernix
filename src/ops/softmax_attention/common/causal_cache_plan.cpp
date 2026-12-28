#include "ops/softmax_attention/common/causal_cache_plan.h"

#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {

CausalCachePlan make_causal_cache_plan(const CausalCachePlanTraits& traits, int heads, int width, int batch,
                                       CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    if (multiprocessor_count <= 0 || !causal_registered_heads(heads) || width < 1 || batch < 1 || batch > 8 ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys) {
        throw std::invalid_argument(std::string(traits.name) + " attention: invalid plan inputs");
    }
    // A grouped CTA's columns: eight, four at GQA group 16 (64 query rows).
    const int grouped_limit = causal_grouped_tokens(heads);
    const auto family       = width <= grouped_limit                        ? CausalCacheFamily::Grouped
                              : width <= traits.grouped_prefill_max_width ? CausalCacheFamily::ParallelGrouped
                                                                          : CausalCacheFamily::Tiled;
    if (family == CausalCacheFamily::Tiled && traits.tiled_mxfp8_partition) {
        return {family,
                heads,
                width,
                batch,
                0,
                envelope,
                mxfp8_tiled_partition(heads, width, envelope.max_visible_keys, multiprocessor_count,
                                      envelope.prompt_split_workspace_bytes)};
    }
    const int tiles = family == CausalCacheFamily::ParallelGrouped ? (width + grouped_limit - 1) / grouped_limit : 1;
    const int independent_tiles = (envelope.row_invariant_partition ? 1 : batch) * causal_kv_heads(heads) * tiles;
    const int query_tile =
        traits.halved_query_tile && family == CausalCacheFamily::ParallelGrouped && width <= 2 * grouped_limit
            ? (width + 1) / 2
            : std::min(width, grouped_limit);
    const int row_tiles = (query_tile * causal_group_size(heads) + 15) / 16;
    const bool narrow   = traits.narrow == CausalCachePlanTraits::Narrow::SingleColumn ? width == 1 : row_tiles <= 2;
    // Decode budgets two CTAs per SM; wider queries start with one and double the budget if complete query-tile
    // groups would leave over 10% of the SMs idle.
    const std::int64_t sms = multiprocessor_count;
    const bool two_ctas =
        (traits.two_cta_budget == CausalCachePlanTraits::TwoCtaBudget::Narrow ? narrow : query_tile * causal_group_size(heads) <= 48) ||
        causal_query_tiles_underfill_sms(independent_tiles, multiprocessor_count);
    CausalKvPartition partition{1, causal_partition_target(two_ctas ? 2 * sms : sms, independent_tiles)};
    // Bound partial traffic by keeping enough KV work in each split. decode-split64 lets 24-head single-column rows
    // split from 64 keys, so short rows fill the GPU (a different merge order).
    partition.key_shift = (narrow ? 7 : 8) - (causal_kv_heads(heads) == 2 ? 1 : 0);
    if (traits.decode_split64 && envelope.decode_split64 && heads == 24 && width == 1) { partition.key_shift = 6; }
    // Multi-column rows of the 24/4 geometry may split down to 64 keys, so short rows fill the GPU; the live count is
    // then balanced to the fewest splits that keep the largest number of key tiles per split. Rows long enough to
    // saturate the target at the 256-key minimum keep its count (and so its partition).
    if (heads == 24 && !narrow) {
        partition.key_shift     = 6;
        partition.balance_shift = traits.balance_shift_24;
        partition.balance_limit = partition.target << 8;
    }
    partition.capacity = partition.bound(envelope.max_visible_keys);
    // Batch-coupled rows of different lengths share the launch's split slots by their windows (YD-02): one long row
    // among short ones takes most of them. Equal rows keep the plain count; the row-invariant partition (the exact
    // route) keeps each row's own. The share group is the batch (a column's lanes): the rows route's launches hold
    // whole columns, so a column's counts are its one-column call's (ZK-01).
    partition.proportional = !envelope.row_invariant_partition && batch > 1 ? batch : 0;
    return {family, heads, width, batch, query_tile, envelope, partition};
}

std::size_t causal_cache_grouped_workspace_bytes(const CausalCachePlanTraits& traits, int heads, int batch,
                                                 int min_width, int max_width,
                                                 CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    std::size_t maximum = 0;
    for (int width = min_width; width <= std::min(max_width, traits.grouped_prefill_max_width); ++width) {
        const CausalCachePlan plan = make_causal_cache_plan(traits, heads, width, batch, envelope, multiprocessor_count);
        if (plan.family == CausalCacheFamily::Tiled) { continue; }
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

} // namespace infernix::ops::detail
