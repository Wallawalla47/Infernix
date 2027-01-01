#include "infernix/ops/gated_delta_net.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/linear_attention/gated_delta_net/operand_checks.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

struct Geometry {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t tokens;
};

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_net: ") + name); }
}

// The stored recurrent state: FP32, or FP16 (fp16-gdn-state).
void require_state_dtype(const Tensor& t, const char* name) {
    if (t.dtype != DType::FP32 && t.dtype != DType::FP16) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name + " must be FP32 or FP16");
    }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
}

Geometry require_geometry(const Tensor& q, const Tensor& v) {
    const Geometry geometry{q.ne[1], v.ne[1], q.ne[2]};
    if (q.ne[0] != detail::gated_delta_net::kStateDim) {
        throw std::invalid_argument("gated_delta_net: state/head dimension must be 128");
    }
    if (!detail::gated_delta_net::are_head_counts_valid(geometry.qk_heads, geometry.value_heads)) {
        throw std::invalid_argument(
            "gated_delta_net: value heads must be at least q/k heads and divisible by them");
    }
    if (geometry.tokens <= 0) {
        throw std::invalid_argument("gated_delta_net: T must be positive");
    }
    return geometry;
}

void require_scale(float scale) {
    const float expected_scale =
        1.0f / std::sqrt(static_cast<float>(detail::gated_delta_net::kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

Geometry validate_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state,
                            const Tensor& out) {
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_state, "ssm_state");

    const Geometry geometry = require_geometry(q, v);
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "out");
    require_shape(g, geometry.value_heads, geometry.tokens, 1, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, 1, 1, "beta");
    require_shape(ssm_state, detail::gated_delta_net::kStateDim, detail::gated_delta_net::kStateDim,
                  geometry.value_heads, 1, "ssm_state");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state, "ssm_state");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

// Every batch-update operand except the gates.
Geometry validate_batch_update_core(const Tensor& q, const Tensor& k, const Tensor& v, float scale,
                                    const Tensor& ssm_states, const Tensor& source_state_slots,
                                    const Tensor& destination_state_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_state_dtype(ssm_states, "ssm_states");
    require_dtype(source_state_slots, DType::I32, "source_state_slots must be I32");
    require_dtype(destination_state_slots, DType::I32, "destination_state_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || geometry.tokens != 1) {
        throw std::invalid_argument("gated_delta_net: batch update requires B=1..8 and W=1");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "out");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid shape for pooled ssm_states");
    }
    require_shape(source_state_slots, batch, 1, 1, 1, "source_state_slots");
    require_shape(destination_state_slots, batch, 1, 1, 1, "destination_state_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    require_contiguous_nonnull(source_state_slots, "source_state_slots");
    require_contiguous_nonnull(destination_state_slots, "destination_state_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

Geometry validate_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         const Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, const Tensor& out) {
    const Geometry geometry =
        validate_batch_update_core(q, k, v, scale, ssm_states, source_state_slots, destination_state_slots, out);
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_shape(g, geometry.value_heads, geometry.tokens, q.ne[3], 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, q.ne[3], 1, "beta");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    return geometry;
}

// a, b: BF16 [Hv, B] with contiguous columns at any non-overlapping element stride (row slices of
// one control projection); A_log, dt_bias: contiguous FP32 [Hv].
void validate_batch_update_gating(const Geometry& geometry, std::int32_t batch, const Tensor& a, const Tensor& b,
                                  const Tensor& a_log, const Tensor& dt_bias) {
    const std::int32_t heads = geometry.value_heads;
    for (const Tensor* t : {&a, &b}) {
        require_dtype(*t, DType::BF16, "gating inputs a/b must be BF16");
        require_shape(*t, heads, batch, 1, 1, "gating input");
        constexpr std::int64_t element = 2;
        if (t->data == nullptr || t->nb[0] != element ||
            (t->ne[1] > 1 && (t->nb[1] < heads * element || t->nb[1] % element != 0))) {
            throw std::invalid_argument("gated_delta_net: gating inputs need contiguous, non-overlapping columns");
        }
    }
    for (const Tensor* t : {&a_log, &dt_bias}) {
        require_dtype(*t, DType::FP32, "A_log/dt_bias must be FP32");
        require_shape(*t, heads, 1, 1, 1, "A_log/dt_bias");
        require_contiguous_nonnull(*t, "A_log/dt_bias");
    }
}

void validate_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, const Tensor& ssm_state_in,
                      const Tensor& ssm_state_out, const Tensor& out) {
    // ssm_state_out carries the running-state contract validated by validate_recurrent;
    // ssm_state_in is an equally-shaped read view (may alias ssm_state_out for in-place).
    const Geometry geometry = validate_recurrent(q, k, v, g, beta, scale, ssm_state_out, out);
    require_dtype(ssm_state_in, ssm_state_out.dtype, "ssm_state_in must have ssm_state_out's dtype");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, geometry.value_heads, 1, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
}

} // namespace

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                     std::int32_t value_heads,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument("gated_delta_net workspace: invalid profile or interval");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    return max_tokens < chunked::kMinTokens
               ? 0
               : chunked::workspace_layout(qk_heads, value_heads, max_tokens).total_bytes;
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, DeviceExecutionView execution,
                     GdnChunkArithmetic arithmetic) {
    gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ws, ssm_state, ssm_state, out,
                    execution, arithmetic);
}

void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, Tensor& ssm_states,
                                  const Tensor& source_state_slots,
                                  const Tensor& destination_state_slots, Tensor& out,
                                  cudaStream_t stream) {
    validate_recurrent_batch_update(q, k, v, g, beta, scale, ssm_states, source_state_slots,
                                    destination_state_slots, out);

    detail::gated_delta_net::launch_recurrent_batch_update(q, k, v, g, beta, scale, normalize_qk,
                                                           ssm_states, source_state_slots,
                                                           destination_state_slots, out, stream);
}

void gated_delta_net_batch_update_gating(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a,
                                         const Tensor& b, const Tensor& A_log, const Tensor& dt_bias, float scale,
                                         bool normalize_qk, Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream,
                                         const GdnHeadNorm* norm) {
    const Geometry geometry =
        validate_batch_update_core(q, k, v, scale, ssm_states, source_state_slots, destination_state_slots, out);
    validate_batch_update_gating(geometry, q.ne[3], a, b, A_log, dt_bias);
    if (norm) {
        detail::gated_delta_net::validate_norm(*norm, out, q.ne[3], a, b,
            {&q, &k, &v, &A_log, &dt_bias, &ssm_states, &source_state_slots, &destination_state_slots});
    } else {
        detail::gated_delta_net::gate_extent(a);
        detail::gated_delta_net::gate_extent(b);
    }
    const detail::gated_delta_net::BatchUpdateGating gating{a, b, A_log, dt_bias};
    detail::gated_delta_net::launch_recurrent_batch_update(q, k, v, Tensor{}, Tensor{}, scale, normalize_qk,
                                                           ssm_states, source_state_slots, destination_state_slots,
                                                           out, stream, &gating, norm);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    validate_chunked(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid SM count");
    }
    const bool fp16 = arithmetic == GdnChunkArithmetic::Fp16Accumulate;
    if (fp16 && !normalize_qk) {
        throw std::invalid_argument("gated_delta_net: FP16 accumulation requires normalize_qk");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    if (q.ne[2] < chunked::kMinTokens) {
        detail::gated_delta_net::launch_recurrent_inout(q, k, v, g, beta, scale, normalize_qk,
                                                        ssm_state_in, ssm_state_out, out,
                                                        execution.stream);
        return;
    }
    auto scope         = ws.scope();
    const auto layout  = chunked::workspace_layout(q.ne[1], v.ne[1], q.ne[2]);
    const auto backing = ws.alloc_bytes(layout.total_bytes);
    auto* qk           = static_cast<chunked::QkChunk*>(layout.qk.bind(backing).data);
    auto* control      = static_cast<chunked::ControlChunk*>(layout.control.bind(backing).data);
    const chunked::Arguments args{static_cast<const __nv_bfloat16*>(q.data),
                                  static_cast<const __nv_bfloat16*>(k.data),
                                  static_cast<const __nv_bfloat16*>(v.data),
                                  static_cast<const float*>(g.data),
                                  static_cast<const float*>(beta.data),
                                  ssm_state_in.data,
                                  ssm_state_out.data,
                                  static_cast<__nv_bfloat16*>(out.data),
                                  q.ne[1],
                                  v.ne[1],
                                  q.ne[2],
                                  scale,
                                  ssm_state_out.dtype == DType::FP16};
    auto* ready = static_cast<int*>(layout.ready.bind(backing).data);
    chunked::launch_chunked(args, qk, control, ready, normalize_qk, execution, arithmetic);
}

} // namespace infernix::ops
