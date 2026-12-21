#pragma once

// The plan of a windowed NVFP4 prompt call (kv_window.h): its exact pairs run on the INT8 prompt kernel over the call's stage
// rows, and the pairs read from codes on the MXFP8 tiled kernel. Each launch publishes FP32 split partials, the exact splits
// first, and one merge combines them.

#include "infernix/ops/softmax_attention.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"

#include <algorithm>
#include <cstddef>

namespace infernix::ops::detail {

// A query's last key read from codes lies this far before it.
inline constexpr int kNvfp4WindowKeyLag = kKVWindowRecentTokens + 1;

struct Nvfp4WindowPromptPlan {
    int exact_splits = 1;
    CausalKvPartition codes{}; // over the keys read from codes; capacity 0: the envelope has none

    [[nodiscard]] int splits() const { return exact_splits + codes.capacity; }
};

// Every CTA of the exact launch sweeps about the same keys (the sinks, the recent keys and its own 128 columns) and one fits
// an SM, so the launch takes (waves) x (tiles / splits); a split past the first also stores and merges every column's row, as
// mxfp8_tiled_active_splits counts it. The keys read from codes are planned as the MXFP8 tiled kernel's own call.
inline Nvfp4WindowPromptPlan nvfp4_window_prompt_plan(int heads, int width, int visible_capacity,
                                                      int multiprocessor_count, std::size_t split_budget) {
    constexpr int kExactKeys = kKVWindowSinkTokens + kKVWindowRecentTokens + kMxfp8TiledQueryRows;
    constexpr int kMaxSplits = 4;
    Nvfp4WindowPromptPlan plan;
    const int ctas  = div_up(width, kMxfp8TiledQueryRows) * heads;
    float best_cost = 0.0F;
    for (int splits = 1; splits <= kMaxSplits; ++splits) {
        float cost = static_cast<float>(div_up(ctas * splits, multiprocessor_count)) * kExactKeys / splits;
        if (splits > 1) cost += (0.5F / 24.0F) * static_cast<float>(width * splits * heads);
        if (splits == 1 || cost < best_cost) {
            plan.exact_splits = splits;
            best_cost         = cost;
        }
    }
    const int code_keys = visible_capacity - kNvfp4WindowKeyLag;
    if (code_keys <= kKVWindowSinkTokens) {
        plan.codes.capacity = 0;
    } else {
        plan.codes = mxfp8_tiled_partition(heads, width, code_keys, multiprocessor_count, split_budget);
    }
    return plan;
}

// A windowed prompt call's transient bytes over widths [min_width, max_width]: its stage, and the partials when it takes the
// fast route.
inline std::size_t nvfp4_window_prompt_workspace_bytes(int heads, int kv_heads, int min_width, int max_width,
                                                       int visible_capacity, int multiprocessor_count,
                                                       std::size_t split_budget, bool fast) {
    std::size_t maximum = 0;
    for (int width = min_width; width <= max_width; ++width) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_kv_window_stage(layout, width, kv_heads);
        if (fast) {
            const auto plan =
                nvfp4_window_prompt_plan(heads, width, visible_capacity, multiprocessor_count, split_budget);
            (void)allocate_causal_partials(layout, heads, width, plan.splits(), 1);
        }
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

// The exact pairs of a call: partials [0, splits) of `partial`, times `gain`.
void nvfp4_window_exact_attention(const CausalAttentionOperands& p, const std::int32_t* valid_columns,
                                  const KVWindowStage& stage, int splits, CausalPartialView partial, float gain, bool pv8,
                                  cudaStream_t stream);

} // namespace infernix::ops::detail
