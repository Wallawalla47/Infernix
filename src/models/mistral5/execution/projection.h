#pragma once

#include "core/layout.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/lossless_linear.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/mxfp8_product.h"
#include "models/mistral5/execution/lora.h"

#include <type_traits>

namespace infernix::models::mistral5 {

// A packed BF16 matrix serves short calls directly, 16 columns a
// pass. Past this width, and where the prompt path asks for its one
// reduction order, the call decodes it and runs the BF16 route.
inline constexpr int kPackedColumns = 48;

inline bool decodes_rows(const Weight& weight, int columns, ops::LinearPolicy policy) {
    return weight.qtype == QType::BF16_P12 && (columns > kPackedColumns || policy == ops::LinearPolicy::A16Only);
}

inline Weight decoded_weight(const Weight& packed, const Tensor& rows) {
    Weight w;
    w.qtype = QType::BF16;
    w.payload = w.qdata = rows.data;
    w.payload_bytes = rows.bytes();
    w.shape[0] = w.padded_shape[0] = w.n = packed.n;
    w.shape[1] = w.padded_shape[1] = w.k = packed.k;
    w.ndim = 2;
    w.layout = QuantLayout::Contiguous;
    return w;
}

// A prompt call's policy for one matrix. Q8, and BF16 with `mma`,
// have wide tiles whose bits do not depend on the width either, but
// differ from decode's.
inline ops::LinearPolicy call_policy(const Weight& weight, ops::LinearPolicy policy, bool prompt, bool mma) {
    const bool wide = weight.qtype == QType::Q8_G32_FP16 ||
                      (mma && (weight.qtype == QType::BF16 || weight.qtype == QType::BF16_P12));
    return prompt && wide ? ops::LinearPolicy::A16Only : policy;
}

// Whole dense projections share the same scratch lifetime in the
// planner and at execution, including a lossless BF16 weight scan.
inline std::size_t projection_scratch(const Weight& weight, int columns, ops::LinearPolicy policy, bool lossless,
                                      bool mxfp8_inputs = false,
                                      ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
    if (mxfp8_inputs && weight.qtype == QType::FP8_E4M3FN_G32_E8M0) {
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::FP8_E4M3FN, {weight.k, columns});
        (void)layout.alloc(DType::U8, {weight.k / 32, columns});
        return layout.peak_bytes();
    }
    if (decodes_rows(weight, columns, policy)) {
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {weight.k, weight.n});
        const auto bytes = ops::linear_workspace_capacity_bytes(QType::BF16, weight.n, weight.k, policy, 1, columns);
        if (bytes) { (void)layout.alloc_bytes(bytes); }
        return layout.peak_bytes();
    }
    return lossless ? ops::lossless_linear_workspace_bytes(weight, weight.n, columns)
                    : ops::linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy, 1, columns,
                                                           routes);
}

template <class Arena>
void project_columns(const Tensor& input, const Weight& weight, Tensor& output, int columns,
                     ops::LinearPolicy policy, bool lossless, Arena& work, cudaStream_t stream, bool mxfp8_inputs = false,
                     ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
    auto scope = work.scope();
    if constexpr (std::is_same_v<Arena, WorkspaceArena>) {
        if (mxfp8_inputs && weight.qtype == QType::FP8_E4M3FN_G32_E8M0) {
            auto codes = work.alloc(DType::FP8_E4M3FN, {weight.k, columns});
            auto scales = work.alloc(DType::U8, {weight.k / 32, columns});
            ops::mxfp8_activation(input, codes, scales, ops::Mxfp8ZeroScale::FlushToZero, stream);
            if (lossless) { ops::lossless_mxfp8_product(codes, scales, weight, output, stream); }
            else { ops::mxfp8_product(codes, scales, weight, output, stream); }
        } else if (lossless) {
            ops::lossless_linear(input, weight, 0, weight.n, output, 0, work, stream);
        } else if (decodes_rows(weight, columns, policy)) {
            auto rows = work.alloc(DType::BF16, {weight.k, weight.n});
            ops::bf16_p12_decode(weight, rows, stream);
            ops::linear(input, decoded_weight(weight, rows), output, policy, work, stream);
        } else {
            ops::linear(input, weight, output, policy, work, stream, routes);
        }
    } else {
        const auto bytes = projection_scratch(weight, columns, policy, lossless, mxfp8_inputs, routes);
        if (bytes) { (void)work.alloc_bytes(bytes); }
    }
}

// Base and adapter run in sequence. Their transients share
// the same frame, with the rounded base output live through both.
template <class Arena>
void adapt_projection(const LoraLayer* layer, LoraGroup LoraLayer::* member,
                      const Tensor& x, Tensor& y, int columns, bool lossless,
                      Arena& work, cudaStream_t stream, Tensor* gate = nullptr) {
    if (!layer || !(layer->*member).count) { return; }
    const auto& group = layer->*member;
    if constexpr (std::is_same_v<Arena, WorkspaceArena>) {
        add_lora(group, x, y, lossless, work, stream, gate, layer->lanes);
    } else {
        auto scope = work.scope();
        (void)work.alloc_bytes(lora_workspace_bytes(group, columns, lossless));
    }
}

} // namespace infernix::models::mistral5
