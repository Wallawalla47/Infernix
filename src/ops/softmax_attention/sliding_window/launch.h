#pragma once

#include "infernix/ops/sliding_window_attention.h"

namespace infernix::ops::detail {

inline constexpr std::int32_t kSlidingWindowMaxSplits = 32;

enum class SlidingWindowAttentionRoute {
    Direct,
    SplitKv,
};

struct SlidingWindowAttentionPlan {
    SlidingWindowAttentionRoute route;
    // The registered head profiles: 32 or 24 query / 8 KV heads (T 1..16) and 16 / 2 (T 1..8).
    std::int32_t query_heads;
    std::int32_t kv_heads;
    std::int32_t tokens;
    std::int32_t warps; // one 16-row MMA tile a warp: (tokens * group + 15) / 16
    std::int32_t key_block;
    std::int32_t reduce_warps;
    std::int32_t split_capacity;
    std::int32_t max_context;
    std::int32_t window;
    bool causal;
};

// The largest query block a head profile runs (its Tokens x group query rows of one KV head fill at most the two
// K/V staging tiles that stage the queries), 0 for an unregistered profile.
[[nodiscard]] std::int32_t sliding_window_attention_max_tokens(std::int32_t query_heads, std::int32_t kv_heads);

[[nodiscard]] SlidingWindowAttentionPlan
sliding_window_attention_resolve_plan(std::int32_t query_heads, std::int32_t kv_heads, std::uint32_t window,
                                      SlidingWindowMask mask, std::int32_t tokens, std::int32_t batch,
                                      SlidingWindowAttentionExecutionEnvelope envelope);
[[nodiscard]] const char* sliding_window_attention_route_name(SlidingWindowAttentionRoute route);

void sliding_window_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     const Tensor& lanes, float scale,
                                     const CyclicKVCacheLayerView& context,
                                     const SlidingWindowAttentionPlan& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream);

} // namespace infernix::ops::detail
