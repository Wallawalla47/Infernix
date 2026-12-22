#include "models/dflash2/backbone.h"

#include "core/nvtx.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rmsnorm_pack_tail.h"
#include "infernix/ops/rmsnorm_rope.h"
#include "infernix/ops/silu_mul.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace infernix::models::dflash2 {
namespace {

constexpr std::size_t kSlack = 256; // an arena allocation's alignment
constexpr auto kQ8           = QType::Q8_G32_FP16;
constexpr auto kA16          = ops::LinearPolicy::A16Only;
constexpr auto kTerms        = ops::LinearPolicy::AllowA4Residual;

// The norm and dynamic-conv prepare in an arena of its own carved from `work` and released on return, so the branch's
// later buffers reuse it (block_terms counts the larger of it and the next scratch); a call that needs no scratch (H
// 2304, always the fused route) runs in `work` itself, as an arena cannot be empty.
void prepare(const Tensor& residual, const Tensor& norm, float eps, const Tensor& base, const Weight& projection,
             Tensor& prepared, Tensor& delta, WorkspaceArena& work, cudaStream_t s) {
    const std::size_t bytes = ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
        residual.ne[0], residual.ne[1], residual.ne[1], residual.ne[2], residual.ne[2]);
    if (bytes == 0) {
        ops::rmsnorm_dynamic_grouped_conv_prepare(residual, norm, eps, base, projection, prepared, delta, work, s);
        return;
    }
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(bytes));
    ops::rmsnorm_dynamic_grouped_conv_prepare(residual, norm, eps, base, projection, prepared, delta, scratch, s);
}

} // namespace

void materialize(const Operands& operands, const Geometry& geometry, const Tensor& features, std::int32_t width,
                 std::int32_t rows, const Tensor& positions, const Tensor& counts, const Tensor& slots,
                 std::span<const CyclicKVCacheLayerView> ring, std::uint32_t count_min, std::uint32_t count_max,
                 WorkspaceArena& work, cudaStream_t s) {
    const std::int32_t H = geometry.hidden, cells = width * rows;
    if (ring.size() != operands.layers.size() || operands.layers.size() > ops::kContextKVMaterializeMaxLayers) {
        throw std::invalid_argument("DFlash2: one context ring layer per drafter layer");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash, static_cast<std::uint64_t>(cells));
    Tensor projected = work.alloc(DType::BF16, {H, cells});
    ops::linear(features, operands.feature_projection, projected, operands.feature_policy, work, s);
    Tensor context = work.alloc(DType::BF16, {H, width, rows});
    Tensor flat    = context.view({H, cells});
    ops::rmsnorm(projected, operands.context_norm, geometry.rms_norm_eps, false, flat, s);
    std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeMaxLayers> layers;
    for (std::size_t l = 0; l < operands.layers.size(); ++l) {
        const LayerOperands& layer = operands.layers[l];
        layers[l]                  = {layer.context_key, layer.context_value, layer.key_norm, ring[l], layer.rotate};
    }
    ops::context_kv_materialize(context, positions, counts, slots, std::span(layers.data(), operands.layers.size()),
                                geometry.rope_theta, {count_min, count_max}, work, s, geometry.rms_norm_eps);
}

Tensor block(const Operands& operands, const Geometry& geometry, Tensor& residual, const Tensor& positions,
             const Tensor& valid, const Tensor& slots, std::span<const CyclicKVCacheLayerView> ring,
             ops::SlidingWindowAttentionExecutionEnvelope envelope, WorkspaceArena& work, cudaStream_t s,
             const Tensor& origin) {
    const std::int32_t H = geometry.hidden, W = residual.ne[1], B = residual.ne[2], columns = W * B;
    const std::int32_t D = geometry.head_dim, Hq = geometry.heads, Hk = geometry.kv_heads, I = geometry.intermediate;
    const std::int32_t G = H / geometry.conv_group, taps = geometry.conv_taps;
    if (ring.size() != operands.layers.size()) { throw std::invalid_argument("DFlash2: one ring layer per drafter layer"); }
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    for (std::size_t l = 0; l < operands.layers.size(); ++l) {
        const LayerOperands& layer = operands.layers[l];
        if (!layer.rotate && origin.data == nullptr) {
            throw std::invalid_argument("DFlash2: an unrotated layer needs the block's zero positions");
        }
        const nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash, l);
        {
            // Attention: prepare (norm, dynamic conv), Q/K/V, Q/K norm and RoPE, attention over the ring and the
            // block, then the output projection, conv finish and residual add.
            auto scope      = work.scope();
            Tensor prepared = work.alloc(DType::BF16, {H, W, B});
            Tensor delta    = work.alloc(DType::BF16, {G, taps, W, B});
            prepare(residual, layer.input_norm, geometry.rms_norm_eps, layer.attention_base, layer.attention_projection,
                    prepared, delta, work, s);
            Tensor q = work.alloc(DType::BF16, {D, Hq, W, B});
            Tensor k = work.alloc(DType::BF16, {D, Hk, W, B});
            Tensor v = work.alloc(DType::BF16, {D, Hk, W, B});
            {
                Tensor qf = q.view({D * Hq, columns}), kf = k.view({D * Hk, columns}), vf = v.view({D * Hk, columns});
                if (geometry.attention_terms(layer.query_key_value.qtype, columns)) {
                    ops::attn_input_proj_terms(prepared.view({H, columns}), layer.query_key_value, qf, kf, vf, work, s);
                } else {
                    ops::attn_input_proj(prepared.view({H, columns}), layer.query_key_value, qf, kf, vf, s);
                }
            }
            ops::rmsnorm_rope(layer.rotate ? positions : origin, layer.query_norm, layer.key_norm, operands.rope, q, k, s,
                              geometry.rms_norm_eps);
            Tensor attention = work.alloc(DType::BF16, {D, Hq, W, B});
            ops::sliding_window_attention(q, k, v, positions, valid, slots, {D, Hq, Hk}, ring[l].capacity, geometry.mask,
                                          scale, ring[l], envelope, work, attention, s);
            const ops::LinearPolicy policy = geometry.attention_terms(layer.output.qtype, columns) ? kTerms : kA16;
            WorkspaceArena scratch(work.alloc_bytes(
                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, D * Hq, W, W, B, B, layer.output.qtype, policy)));
            ops::linear_dynamic_grouped_conv_add(attention.view({D * Hq, W, B}), layer.output, layer.attention_base,
                                                 delta, residual, scratch, s, policy);
        }
        {
            // MLP: prepare, SwiGLU(gate, up), then down, conv finish and residual add.
            auto scope      = work.scope();
            Tensor prepared = work.alloc(DType::BF16, {H, W, B});
            Tensor delta    = work.alloc(DType::BF16, {G, taps, W, B});
            prepare(residual, layer.post_attention_norm, geometry.rms_norm_eps, layer.mlp_base, layer.mlp_projection,
                    prepared, delta, work, s);
            Tensor product = work.alloc(DType::BF16, {I, W, B});
            {
                Tensor flat = product.view({I, columns});
                if (geometry.gate_up_terms(layer.gate_up.qtype, columns)) {
                    ops::linear_swiglu_terms(prepared.view({H, columns}), layer.gate_up, flat, work, s);
                } else if (layer.gate_up.qtype == QType::NVFP4 && geometry.nvfp4_gate_up == Nvfp4GateUp::LinearThenSwiGlu) {
                    // The NVFP4 linear's A16 route over the stacked parent, then SwiGLU of its gate rows [0, I) and
                    // up rows [I, 2I).
                    auto inner     = work.scope();
                    Tensor gate_up = work.alloc(DType::BF16, {2 * I, columns});
                    ops::linear(prepared.view({H, columns}), layer.gate_up, gate_up, layer.gate_up_policy, work, s);
                    ops::silu_mul(gate_up.slice(0, 0, I), gate_up.slice(0, I, I), flat, s);
                } else {
                    // The fused SwiGLU of the Q8 or NVFP4 parent (gate rows [0, I), up rows [I, 2I)).
                    ops::linear_swiglu(prepared.view({H, columns}), layer.gate_up, flat, layer.gate_up_policy, work, s);
                }
            }
            const ops::LinearPolicy down = geometry.down_terms(layer.down.qtype, columns) ? kTerms : kA16;
            WorkspaceArena scratch(work.alloc_bytes(
                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, I, W, W, B, B, layer.down.qtype, down)));
            ops::linear_dynamic_grouped_conv_add(product, layer.down, layer.mlp_base, delta, residual, scratch, s, down);
        }
    }
    // The mask columns' final hidden.
    Tensor hidden = work.alloc(DType::BF16, {H, (W - 1) * B});
    ops::rmsnorm_pack_tail(residual, operands.final_norm, hidden, s, geometry.rms_norm_eps);
    return hidden;
}

std::size_t materialize_bytes(const Geometry& geometry, std::int32_t layers, std::int32_t feature_width,
                              std::int32_t columns, std::int32_t rows) {
    const std::size_t H = static_cast<std::size_t>(geometry.hidden);
    const std::size_t cells = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
    return 2 * (H * cells * 2 + kSlack) +
           ops::linear_workspace_capacity_bytes(geometry.outputs, geometry.hidden, feature_width, kA16, 1,
                                                static_cast<std::int32_t>(cells)) +
           ops::context_kv_materialize_workspace_capacity_bytes(layers, geometry.kv_heads, rows, 1, columns,
                                                                geometry.projections);
}

BlockTerms block_terms(const Geometry& geometry, std::int32_t w, std::int32_t b, std::uint32_t max_context,
                       const Operands* bound) {
    const std::int32_t H = geometry.hidden, I = geometry.intermediate, q = geometry.heads * geometry.head_dim;
    const std::int32_t cells = w * b;
    BlockTerms t;
    t.prepare       = ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(H, w, w, b, b);
    t.window        = ops::sliding_window_attention_workspace_capacity_bytes(
        {geometry.head_dim, geometry.heads, geometry.kv_heads}, geometry.window, {0, max_context}, w, w, b);
    // A call of `cells` columns, or a narrower one with 16-bit activations.
    const auto add_bytes = [&](std::int32_t input, QType stored, bool terms) {
        const auto bytes = [&](ops::LinearPolicy policy) {
            return ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, input, w, w, b, b, stored, policy);
        };
        return terms ? std::max(bytes(kTerms), bytes(kA16)) : bytes(kA16);
    };
    const auto gate_up_bytes = [&](QType stored, auto&& a16) {
        if (!geometry.gate_up_terms(stored, cells)) { return a16(cells); }
        return std::max(ops::linear_swiglu_terms_workspace_bytes(H, cells), a16(std::min(cells, geometry.terms_from.gate_up)));
    };
    t.add_attention = add_bytes(q, geometry.outputs, geometry.attention_terms(geometry.outputs, cells));
    if (geometry.attention_terms(geometry.projections, cells)) { t.window = std::max(t.window, ops::attn_input_proj_terms_workspace_bytes(H, cells)); }
    if (bound != nullptr) {
        if (geometry.nvfp4_gate_up != Nvfp4GateUp::FusedSwiGlu) {
            throw std::invalid_argument("DFlash2: bound operands size the fused SwiGLU only");
        }
        for (const LayerOperands& layer : bound->layers) {
            t.swiglu  = std::max(t.swiglu, gate_up_bytes(layer.gate_up.qtype, [&](std::int32_t columns) {
                                     return ops::linear_swiglu_workspace_capacity_bytes(layer.gate_up.qtype, layer.gate_up.n, layer.gate_up.k, layer.gate_up_policy, 1,
                                                                                        columns);
                                 }));
            t.add_mlp = std::max(t.add_mlp, add_bytes(I, layer.down.qtype, geometry.down_terms(layer.down.qtype, cells)));
        }
        return t;
    }
    // The MLP's gate/up and down Q8 or NVFP4 (the plan sees only the configuration): the larger.
    struct Nvfp4Mlp {
        std::size_t gate_up = 0, add = 0;
    };
    const Nvfp4Mlp nvfp4 = [&]() -> Nvfp4Mlp {
        if (geometry.nvfp4_gate_up == Nvfp4GateUp::LinearThenSwiGlu) {
            // The [2I] product, then the linear's scratch; its Ops register every shape this form is used at, so an
            // unregistered one fails the plan.
            return {gate_up_bytes(QType::NVFP4, [&](std::int32_t columns) {
                        return (2 * static_cast<std::size_t>(I) * static_cast<std::size_t>(columns) * 2 + kSlack) +
                               ops::linear_workspace_capacity_bytes(QType::NVFP4, 2 * I, H, kA16, 1, columns);
                    }),
                    add_bytes(I, QType::NVFP4, geometry.down_terms(QType::NVFP4, cells))};
        }
        // The fused SwiGLU registers NVFP4 only at the shapes of the drafters that have an NVFP4 MLP (Qwen4-35B-A3B's,
        // where the finish has its NVFP4 route); elsewhere (Flash-Next's drafter, Q8 only) nothing is planned for it.
        // Asked, not caught: any other refusal is a planning error and propagates (candidates RX-101).
        if (!ops::linear_dynamic_grouped_conv_add_supported(H, I, QType::NVFP4)) { return {}; }
        return {gate_up_bytes(QType::NVFP4, [&](std::int32_t columns) { return ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, 2 * I, H, kA16, 1, columns); }),
                add_bytes(I, QType::NVFP4, geometry.down_terms(QType::NVFP4, cells))};
    }();
    if (geometry.outputs == QType::NVFP4) { // no Q8 form of the drafter
        t.add_mlp = nvfp4.add;
        t.swiglu  = nvfp4.gate_up;
        return t;
    }
    t.add_mlp = std::max(ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, I, w, w, b, b), nvfp4.add);
    t.swiglu  = std::max(ops::linear_swiglu_workspace_capacity_bytes(kQ8, 2 * I, H, kA16, 1, cells), nvfp4.gate_up);
    return t;
}

std::size_t branch_bytes(const Geometry& geometry, const BlockTerms& t, std::size_t cells) {
    const auto H = static_cast<std::size_t>(geometry.hidden), I = static_cast<std::size_t>(geometry.intermediate);
    const auto q  = static_cast<std::size_t>(geometry.heads) * static_cast<std::size_t>(geometry.head_dim);
    const auto kv = static_cast<std::size_t>(geometry.kv_heads) * static_cast<std::size_t>(geometry.head_dim);
    const std::size_t G = H / static_cast<std::size_t>(geometry.conv_group);
    const auto taps             = static_cast<std::size_t>(geometry.conv_taps);
    const std::size_t branch    = (H * cells * 2 + kSlack) + (G * taps * cells * 2 + kSlack);
    const std::size_t attention = branch + (q + 2 * kv) * cells * 2 + 3 * kSlack + (q * cells * 2 + kSlack) +
                                  std::max(t.prepare, t.window) + t.add_attention + 2 * kSlack;
    const std::size_t mlp = branch + (I * cells * 2 + kSlack) + std::max(t.prepare, t.swiglu) + t.add_mlp + 2 * kSlack;
    return std::max(attention, mlp);
}

} // namespace infernix::models::dflash2
