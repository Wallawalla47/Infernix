#include "core/weight.h"
#include "infernix/ops/linear_add.h"

#include "ops/linear_add/bf16/bf16_linear_add_plan.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan.h"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "ops/linear_add/q4/q4_linear_add_dispatch.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_add/q8/q8_linear_add_plan.h"
#include "ops/linear/q8/q8_dual_int8_ops.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

void require_tensor(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t columns,
                    const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != columns || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("linear_add: invalid ") + name);
    }
}

void require_q4(const Weight& w) {
    if (w.qtype != QType::Q4_G64_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q4_G64_FP16 row-split");
    }
}

void require_q5(const Weight& w) {
    if (w.qtype != QType::Q5_G64_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh == nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q5_G64_FP16 row-split");
    }
}

void require_q8(const Weight& w) {
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 32 || w.group != 32 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q8_G32_FP16 row-split");
    }
}

void require_bf16(const Weight& w) {
    if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous || w.qdata == nullptr) {
        throw std::invalid_argument("linear_add: weight must be contiguous BF16");
    }
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    return lhs_begin < rhs_begin + rhs.bytes() && rhs_begin < lhs_begin + lhs.bytes();
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::A16ColumnInvariant:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
    // The NVFP4 and FP8 8-bit routes (the Engine binds A8Only on NVIDIA's NVFP4 and FP8 projections only).
    case LinearPolicy::A8Only:
        return;
    }
    throw std::invalid_argument("linear_add: invalid compute policy");
}

// Row-scaled FP8: fp8_e4m3fn_row_bf16 [5120,6144] and [5120,17408]; static-scale fp8_e4m3fn_row_f32
// [3072,8192] (Qwen3.5-122B-A10B) and [5120,6144] (NVIDIA's QAD 27B): attention and GDN output projections.
bool fp8_linear_add_shape(QType qtype, std::int32_t output_rows, std::int32_t input_rows) {
    const bool n5120_k6144 =
        output_rows == detail::Fp8N5120K6144::kOutputRows && input_rows == detail::Fp8N5120K6144::kInputRows;
    if (qtype == QType::FP8_E4M3FN_ROW_F32) { return (output_rows == 3072 && input_rows == 8192) || n5120_k6144; }
    return (output_rows == detail::Fp8N5120K6144::kOutputRows &&
            input_rows == detail::Fp8N5120K6144::kInputRows) ||
           (output_rows == detail::Fp8N5120K17408::kOutputRows &&
            input_rows == detail::Fp8N5120K17408::kInputRows);
}

} // namespace

std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                std::int32_t input_rows, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    return linear_add_workspace_capacity_bytes(qtype, output_rows, input_rows,
                                               LinearPolicy::A16Only, min_tokens, max_tokens);
}

bool linear_add_column_invariant_route(QType qtype, std::int32_t output_rows,
                                       std::int32_t input_rows) noexcept {
    if (qtype == QType::Q8_G32_FP16) { return output_rows == 2048 && input_rows == 4096; }
    return qtype == QType::NVFP4 || is_fp8_row(qtype) || qtype == QType::Q5_G64_FP16 ||
           qtype == QType::BF16;
}

std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                std::int32_t input_rows, LinearPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                LinearRoutes routes) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear_add workspace: invalid token interval");
    }
    if (column_invariant(policy) && !linear_add_column_invariant_route(qtype, output_rows, input_rows)) {
        // One A16 call per column.
        return linear_add_workspace_capacity_bytes(qtype, output_rows, input_rows,
                                                   LinearPolicy::A16Only, 1, 1);
    }
    if (qtype == QType::BF16) {
        (void)detail::bf16_linear_add_select(output_rows, input_rows, min_tokens);
        (void)detail::bf16_linear_add_select(output_rows, input_rows, max_tokens);
        return 0;
    }
    if (qtype == QType::Q4_G64_FP16) {
        (void)detail::select_q4_linear_add(output_rows, input_rows, min_tokens);
        (void)detail::select_q4_linear_add(output_rows, input_rows, max_tokens);
        return 0;
    }
    if (qtype == QType::Q8_G32_FP16) {
        (void)detail::q8_linear_add_resolve_plan({output_rows, input_rows, input_rows, min_tokens},
                                                 column_invariant(policy));
        (void)detail::q8_linear_add_resolve_plan({output_rows, input_rows, input_rows, max_tokens},
                                                 column_invariant(policy));
        // q8-dual-int8 (two limbs): the encoded activations (the exact route needs none).
        return column_invariant(policy) || detail::q8_dual_int8_limbs(routes) != 2
                   ? 0
                   : detail::q8_dual_int8_workspace_bytes(output_rows, input_rows, input_rows, max_tokens, routes);
    }
    if (qtype == QType::Q5_G64_FP16) {
        return detail::q5_linear_add_capacity_workspace_bytes(output_rows, input_rows, input_rows,
                                                              min_tokens, max_tokens,
                                                              column_invariant(policy));
    }
    if (qtype == QType::NVFP4) {
        const bool supported = (output_rows == detail::Nvfp4N5120K6144::kOutputRows &&
                                input_rows == detail::Nvfp4N5120K6144::kInputRows) ||
                               (output_rows == detail::Nvfp4N5120K17408::kOutputRows &&
                                input_rows == detail::Nvfp4N5120K17408::kInputRows);
        if (!supported) {
            throw std::invalid_argument("linear_add workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_linear_add_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                                 min_tokens, max_tokens);
    }
    if (is_fp8_row(qtype)) {
        const bool supported = fp8_linear_add_shape(qtype, output_rows, input_rows);
        if (!supported) {
            throw std::invalid_argument("linear_add workspace: unsupported FP8 profile");
        }
        return detail::fp8_linear_add_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                               min_tokens, max_tokens);
    }
    throw std::invalid_argument("linear_add workspace: unsupported weight format");
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, WorkspaceArena& ws,
                cudaStream_t stream) {
    linear_add(x, w, residual_out, LinearPolicy::A16Only, ws, stream);
}

bool linear_add_supported(QType qtype, QuantLayout layout, std::int32_t output_rows,
                          std::int32_t input_rows) noexcept {
    switch (qtype) {
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q8_G32_FP16:
        if (layout != QuantLayout::RowSplit) { return false; }
        break;
    case QType::BF16:
        if (layout != QuantLayout::Contiguous) { return false; }
        break;
    case QType::NVFP4:
        if (layout != QuantLayout::BlockScaleK16M128x4) { return false; }
        break;
    default:
        if (!is_fp8_row(qtype)) { return false; }
        break;
    }
    try {
        // The workspace query refuses every unregistered (format, shape), as linear_add itself does.
        (void)linear_add_workspace_capacity_bytes(qtype, output_rows, input_rows, 1, 1);
        return true;
    } catch (...) {
        return false;
    }
}

bool linear_add_lora_supported(QType qtype, std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == 5120 && (input_rows == 6144 || input_rows == 17408) &&
           (qtype == QType::NVFP4 || is_fp8_row(qtype) || qtype == QType::Q5_G64_FP16);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, LinearPolicy policy,
                WorkspaceArena& ws, cudaStream_t stream, LinearRoutes routes, const LoraAddend* lora) {
    validate_policy(policy);
    if (!valid_linear_routes(routes)) { throw std::invalid_argument("linear_add: unknown route flags"); }
    const std::int32_t t = x.ne[1];
    if (t <= 0) { throw std::invalid_argument("linear_add: T must be positive"); }
    require_tensor(x, DType::BF16, w.k, t, "x");
    require_tensor(residual_out, DType::BF16, w.n, t, "residual_out");
    if (overlaps(x, residual_out)) {
        throw std::invalid_argument("linear_add: x and residual_out must not overlap");
    }
    if (lora != nullptr) {
        if (!linear_add_lora_supported(w.qtype, w.n, w.k)) {
            throw std::invalid_argument("linear_add: this weight takes no LoRA term");
        }
        validate_lora_addend(*lora, w.n, t);
    }
    if (column_invariant(policy) && !linear_add_column_invariant_route(w.qtype, w.n, w.k)) {
        // No dedicated column-invariant route: the exact one-column route, once per column (the term's U column
        // with it).
        for (std::int32_t column = 0; column < t; ++column) {
            const Tensor x_column = x.slice(1, column, 1);
            Tensor residual_column = residual_out.slice(1, column, 1);
            LoraAddend column_lora;
            if (lora != nullptr) { column_lora = lora_columns_from(*lora, column); }
            linear_add(x_column, w, residual_column, LinearPolicy::A16Only, ws, stream, LinearRoutes::Exact,
                       lora != nullptr ? &column_lora : nullptr);
        }
        return;
    }

    if (w.qtype == QType::BF16) {
        require_bf16(w);
        if (!detail::bf16_linear_add_admits(w.n, w.k, t)) {
            throw std::invalid_argument("linear_add: unsupported BF16 shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16)) {
            throw std::invalid_argument(
                "linear_add: BF16 requires 16-byte x/residual/weight alignment");
        }
        (void)ws;
        detail::bf16_linear_add_dispatch(x, w, residual_out, stream, column_invariant(policy));
        return;
    }

    if (w.qtype == QType::Q4_G64_FP16) {
        require_q4(w);
        const auto launch = detail::select_q4_linear_add(w.n, w.k, t);
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q4 requires 16-byte x/residual/code/scale alignment");
        }
        launch(x, w, residual_out, stream);
        return;
    }

    if (w.qtype == QType::Q5_G64_FP16) {
        require_q5(w);
        const bool supported_shape = (w.n == 5120 && w.k == 17408) || (w.n == 5120 && w.k == 6144);
        if (!supported_shape) { throw std::invalid_argument("linear_add: unsupported Q5 shape"); }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.qhigh, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q5 requires 16-byte x/residual/code/high/scale alignment");
        }
        detail::q5_linear_add_dispatch(x, w, residual_out, ws, stream, column_invariant(policy),
                                       has_route(routes, LinearRoutes::Q5KSplit), lora);
        return;
    }

    if (w.qtype == QType::Q8_G32_FP16) {
        require_q8(w);
        if (!detail::q8_linear_add_admits({w.n, w.k, w.padded_shape[1], t})) {
            throw std::invalid_argument("linear_add: unsupported Q8 shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q8 requires 16-byte x/residual/code/scale alignment");
        }
        // q8-dual-int8 (Qwen3.6-35B-A3B's prompt calls): by the problem's shape, whatever the call's width; a LoRA term
        // takes no dual route (linear_add_lora_supported: no Q8 weight does, so none reaches here).
        if (const int limbs = detail::q8_dual_int8_limbs(routes);
            limbs == 2 && !column_invariant(policy) && detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs)) {
            detail::q8_dual_int8_linear_add(x, w, residual_out, limbs, ws, stream);
            return;
        }
        detail::q8_linear_add_dispatch(x, w, residual_out, stream, column_invariant(policy));
        return;
    }

    if (w.qtype == QType::NVFP4) {
        detail::validate_nvfp4_weight(w, "nvfp4 linear_add");
        const bool supported_shape = (w.n == detail::Nvfp4N5120K6144::kOutputRows &&
                                      w.k == detail::Nvfp4N5120K6144::kInputRows) ||
                                     (w.n == detail::Nvfp4N5120K17408::kOutputRows &&
                                      w.k == detail::Nvfp4N5120K17408::kInputRows);
        if (!supported_shape) {
            throw std::invalid_argument("nvfp4 linear_add: unsupported weight shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16)) {
            throw std::invalid_argument("linear_add: NVFP4 requires 16-byte x/residual alignment");
        }
        detail::nvfp4_linear_add_dispatch(x, w, residual_out, policy, ws, stream,
                                          has_route(routes, LinearRoutes::WideDownTile), lora);
        return;
    }

    if (is_fp8_row(w.qtype)) {
        (void)detail::validate_fp8_weight(w, "fp8 linear_add");
        const bool supported_shape = fp8_linear_add_shape(w.qtype, w.n, w.k);
        if (!supported_shape) {
            throw std::invalid_argument("fp8 linear_add: unsupported weight shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16)) {
            throw std::invalid_argument("linear_add: FP8 requires 16-byte x/residual alignment");
        }
        detail::fp8_linear_add_dispatch(x, w, residual_out, policy, ws, stream, lora);
        return;
    }

    throw std::invalid_argument("linear_add: unsupported weight format");
}

} // namespace infernix::ops
