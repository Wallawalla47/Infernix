#pragma once

// The grouped causal-cache planner of the quantized KV formats (FP8, INT8, K8V4, NVFP4): one planner over each format's
// constants (CU-06 (a)). The traits are each format's measured values, pinned as they were when the four planners were
// copies (tests/ops/test_causal_cache_plans.cpp); a trait made common to more formats changes their split counts and
// merge order, so it needs each format's oracle and timing (CU-06 (b)). BF16's planner (its own instances, two
// partition targets) is not one of them.

#include "infernix/ops/softmax_attention.h"
#include "ops/softmax_attention/common/causal_partition.h"

#include <cstddef>

namespace infernix::ops::detail {

enum class CausalCacheFamily { Grouped, ParallelGrouped, Tiled };

struct CausalCachePlanTraits {
    const char* name; // "FP8", in the refusal of invalid inputs
    // The widest call the grouped kernels take; wider ones are the Tiled family.
    int grouped_prefill_max_width;
    // A Tiled call takes the MXFP8 tiled partition (FP8, K8V4); elsewhere its partition is planned as a grouped call's.
    bool tiled_mxfp8_partition;
    // A parallel-grouped call up to two grouped tiles wide splits its columns in halves (K8V4, NVFP4).
    bool halved_query_tile;
    // Which calls are narrow (key_shift 7 not 8, and the 24-head multi-column rule's exception): single-column ones, or
    // those of at most two 16-row MMA tiles (NVFP4, whose tile is query_tile x group rows).
    enum class Narrow : unsigned char { SingleColumn, TwoRowTiles } narrow;
    // Which calls budget two CTAs per SM besides those whose query tiles would underfill the SMs: the narrow ones, or
    // (INT8) those whose query tile has at most 48 rows, of which two fit (grouped_pipelined.cuh).
    enum class TwoCtaBudget : unsigned char { Narrow, Rows48 } two_cta_budget;
    // The 24/4 geometry's multi-column rows balance to the fewest splits keeping the most tiles of 2^balance_shift keys.
    int balance_shift_24;
    // decode-split64: 24-head single-column rows split from 64 keys (INT8).
    bool decode_split64;
};

struct CausalCachePlan {
    CausalCacheFamily family;
    int query_heads, width, batch, query_tile;
    CausalAttentionExecutionEnvelope envelope;
    CausalKvPartition partition;
};

[[nodiscard]] CausalCachePlan make_causal_cache_plan(const CausalCachePlanTraits& traits, int heads, int width, int batch,
                                                     CausalAttentionExecutionEnvelope envelope, int multiprocessor_count);

// The grouped calls' split partials: the largest over widths min_width..max_width up to the grouped kernels' widest.
// Each format adds its Tiled calls' workspace.
[[nodiscard]] std::size_t causal_cache_grouped_workspace_bytes(const CausalCachePlanTraits& traits, int heads, int batch,
                                                               int min_width, int max_width,
                                                               CausalAttentionExecutionEnvelope envelope,
                                                               int multiprocessor_count);

} // namespace infernix::ops::detail
