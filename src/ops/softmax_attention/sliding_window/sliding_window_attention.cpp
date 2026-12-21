#include "infernix/ops/sliding_window_attention.h"

#include "core/layout.h"
#include "ops/softmax_attention/sliding_window/launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kHeadDim = 128;
constexpr float kExpectedScale  = 0.08838834764831844055f;

bool registered_window(std::uint32_t window) {
    return window == 2048 || window == 4096 || window == 8192 || window == 16384;
}

// The registered head profiles (head dim 128): 32 query / 8 KV heads, T 1..16 (the Qwen3.8-Flash-Next drafter), 24 / 8,
// T 1..16 (Mistral 5 Nano's) and 16 / 2, T 1..8 (Qwen4-35B-A3B's); returns the profile's largest T.
std::int32_t require_profile(AttentionHeadGeometry geometry, std::uint32_t window, const char* op) {
    const std::int32_t max_tokens =
        valid_attention_head_geometry(geometry) && geometry.head_dim == kHeadDim
            ? detail::sliding_window_attention_max_tokens(static_cast<std::int32_t>(geometry.query_heads),
                                                          static_cast<std::int32_t>(geometry.kv_heads))
            : 0;
    if (max_tokens == 0) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
    if (!registered_window(window)) {
        throw std::invalid_argument(std::string(op) +
                                    ": supported windows are 2048, 4096, 8192 and 16384");
    }
    return max_tokens;
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void validate_context(const CyclicKVCacheLayerView& context, std::uint32_t window, std::int32_t kv_heads,
                      const char* op) {
    if (static_cast<std::int32_t>(context.num_kv_heads) != kv_heads || context.head_dim != kHeadDim ||
        context.capacity != window || context.padded_capacity < context.capacity ||
        context.lane_capacity <= 0) {
        throw std::invalid_argument(std::string(op) + ": invalid cyclic context");
    }
    if (context.padded_capacity >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(op) + ": padded capacity exceeds int32");
    }
    const auto padded = static_cast<std::int32_t>(context.padded_capacity);
    if (context.k.dtype != DType::BF16 || context.v.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(op) + ": context K/V must be BF16/FP16");
    }
    require_shape(context.k, kHeadDim, padded, kv_heads, context.lane_capacity, op, "context k");
    require_shape(context.v, kHeadDim, padded, kv_heads, context.lane_capacity, op, "context v");
    require_contiguous_nonnull(context.k, op, "context k");
    require_contiguous_nonnull(context.v, op, "context v");
}

struct PartialWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
PartialWorkspace allocate_workspace(Allocator& workspace, std::int32_t query_heads, std::int32_t tokens,
                                    std::int32_t splits, std::int32_t batch_size) {
    return {
        workspace.alloc(DType::FP32, {kHeadDim, query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {query_heads, tokens, splits * batch_size}),
    };
}

} // namespace

std::size_t sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window,
    SlidingWindowAttentionExecutionEnvelope envelope, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t batch_size) {
    const std::int32_t profile_tokens = require_profile(geometry, window, "sliding_window_attention workspace");
    const auto query_heads = static_cast<std::int32_t>(geometry.query_heads);
    const auto kv_heads    = static_cast<std::int32_t>(geometry.kv_heads);
    if (min_tokens < 1 || max_tokens < min_tokens || max_tokens > profile_tokens || batch_size < 1 ||
        batch_size > 8 || envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(
            "sliding_window_attention workspace: invalid envelope or token interval");
    }
    // Split capacity depends on the query width. The largest width need not have the
    // largest allocation (for example, a wider block can use fewer splits).
    std::size_t capacity = 0;
    for (int tokens = min_tokens; tokens <= max_tokens; ++tokens) {
        // The mask changes no plan field that sizes the workspace.
        const auto plan = detail::sliding_window_attention_resolve_plan(
            query_heads, kv_heads, window, SlidingWindowMask::Symmetric, tokens, batch_size, envelope);
        if (plan.route == detail::SlidingWindowAttentionRoute::Direct) continue;
        WorkspaceLayoutBuilder layout;
        (void)allocate_workspace(layout, query_heads, tokens, plan.split_capacity, batch_size);
        capacity = std::max(capacity, layout.peak_bytes(1));
    }
    return capacity;
}

void sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& lanes, AttentionHeadGeometry geometry,
                              std::uint32_t window, SlidingWindowMask mask, float scale,
                              const CyclicKVCacheLayerView& context,
                              SlidingWindowAttentionExecutionEnvelope envelope,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "sliding_window_attention";
    const std::int32_t max_tokens = require_profile(geometry, window, op);
    const auto query_heads        = static_cast<std::int32_t>(geometry.query_heads);
    const auto kv_heads           = static_cast<std::int32_t>(geometry.kv_heads);
    if (q.dtype != DType::BF16 || query_k.dtype != DType::BF16 || query_v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("sliding_window_attention: q/k/v/out must be BF16");
    }
    if (positions.dtype != DType::I32 || valid_columns.dtype != DType::I32 ||
        lanes.dtype != DType::I32) {
        throw std::invalid_argument(
            "sliding_window_attention: positions/valid_columns/lanes must be I32");
    }
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    if (tokens < 1 || tokens > max_tokens) {
        throw std::invalid_argument("sliding_window_attention: optimized domain is T=1.." + std::to_string(max_tokens) +
                                    " for this head profile");
    }
    if (batch < 1 || batch > 8) {
        throw std::invalid_argument("sliding_window_attention: B must be 1..8");
    }
    require_shape(q, kHeadDim, query_heads, tokens, batch, op, "q");
    require_shape(query_k, kHeadDim, kv_heads, tokens, batch, op, "query k");
    require_shape(query_v, kHeadDim, kv_heads, tokens, batch, op, "query v");
    require_shape(positions, tokens, batch, 1, 1, op, "positions");
    require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns");
    require_shape(lanes, batch, 1, 1, 1, op, "lanes");
    require_shape(out, kHeadDim, query_heads, tokens, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(query_k, op, "query k");
    require_contiguous_nonnull(query_v, op, "query v");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(valid_columns, op, "valid columns");
    require_contiguous_nonnull(lanes, op, "lanes");
    require_contiguous_nonnull(out, op, "out");
    validate_context(context, window, kv_heads, op);
    if (envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sliding_window_attention: invalid execution envelope");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1e-7f) {
        throw std::invalid_argument("sliding_window_attention: scale must be 1/sqrt(128)");
    }

    if (mask != SlidingWindowMask::Symmetric && mask != SlidingWindowMask::Causal) {
        throw std::invalid_argument("sliding_window_attention: unknown mask");
    }
    auto scope = workspace.scope();
    const auto plan = detail::sliding_window_attention_resolve_plan(query_heads, kv_heads, window, mask, tokens,
                                                                    batch, envelope);
    PartialWorkspace partial{};
    if (plan.route == detail::SlidingWindowAttentionRoute::SplitKv) {
        partial = allocate_workspace(workspace, query_heads, tokens, plan.split_capacity, batch);
    }
    detail::sliding_window_attention_launch(q, query_k, query_v, positions, valid_columns, lanes,
                                            scale, context, plan, partial.acc, partial.m, partial.l,
                                            out, stream);
}

} // namespace infernix::ops
