#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rg16_linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16_p12/bf16_p12_dispatch.h"
#include "ops/linear/f16acc/f16acc_plan.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_format.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/q8/q8_dual_int8_ops.h"
#include "ops/linear/qsa_group.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::A16ColumnInvariant:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
    case LinearPolicy::A8Only:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || (out.dtype != DType::BF16 && out.dtype != DType::FP32)) {
        throw std::invalid_argument("linear: x must be BF16 and out BF16 or FP32");
    }
    if (out.dtype == DType::FP32 && !linear_fp32_output(w.qtype)) {
        throw std::invalid_argument("linear: FP32 output needs a Q6, Q8, BF16, row FP8 or NVFP4 vocabulary head");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, LinearRoutes routes,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        // Every Q8 kernel reads row_split_k128_v1's row-major planes: a q8_tiles16 matrix (Inkling 2's DSpark
        // projections, which their own Ops read) would be misread.
        if (w.layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("linear: a Q8_G32_FP16 weight must be row_split_k128_v1");
        }
        // q8-dual-int8 / a8-activations: an admitted problem's activations encoded in the workspace, any width.
        if (const int limbs = detail::q8_dual_int8_limbs(routes);
            limbs != 0 && workspace != nullptr && !column_invariant(policy) &&
            detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs)) {
            detail::q8_dual_int8_linear(x, w, out, limbs, *workspace, stream);
            return;
        }
        detail::q8_dispatch(x, w, out, policy, routes, stream);
        return;
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16_P12:
        detail::bf16_p12_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
        detail::fp8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::FP8_E4M3FN_G32_E8M0:
        detail::mxfp8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::NVFP4_MUL:
        // A dense nvfp4_rg16_v1 matrix (the 122B head, FP4-Local's vision MLP and merger): the
        // canonical W4A16 projection (exact sums), every policy.
        if (w.layout != QuantLayout::Rg16 || workspace == nullptr) { break; }
        rg16_linear(x, w, out, *workspace, stream);
        return;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

// The formats a vocabulary head is stored in (NVFP4: the 27B head NVIDIA's QAD artifact stores as NVFP4).
bool linear_fp32_output(QType qtype) noexcept {
    return qtype == QType::Q6_G64_FP16 || qtype == QType::Q8_G32_FP16 || qtype == QType::BF16 ||
           qtype == QType::BF16_P12 || qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_F32 ||
           qtype == QType::NVFP4_MUL || qtype == QType::NVFP4;
}

bool linear_column_invariant_route(QType qtype, std::int32_t output_rows,
                                   std::int32_t input_rows) noexcept {
    if (qtype == QType::Q4_G64_FP16) { return detail::q4_column_invariant_route(output_rows, input_rows); }
    if (qtype == QType::Q6_G64_FP16) { return detail::q6_column_invariant_route(output_rows, input_rows); }
    if (qtype == QType::Q8_G32_FP16) { return detail::q8_column_invariant_route(output_rows, input_rows); }
    if (is_fp8_row(qtype)) { return detail::fp8_linear_column_invariant_route(qtype, output_rows, input_rows); }
    if (qtype == QType::FP8_E4M3FN_G32_E8M0) {
        return detail::mxfp8_column_invariant_route(output_rows, input_rows);
    }
    if (qtype == QType::NVFP4) { return detail::nvfp4_linear_column_invariant_route(output_rows, input_rows); }
    // nvfp4_rg16_v1 sums exactly: every route is column-invariant.
    if (qtype == QType::NVFP4_MUL) { return true; }
    // bf16_p12: the packed skinny GEMV, 16 columns a pass (bf16_p12_dispatch.h).
    if (qtype == QType::BF16_P12) { return true; }
    // BF16: the skinny GEMV, 16 columns a launch, where it is the problem's one-column route (bf16_dispatch.h).
    if (qtype == QType::BF16) { return detail::bf16_column_invariant_route(output_rows, input_rows); }
    return false;
}

std::size_t linear_f16_accumulate_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::f16_accumulate_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_fp8_a8_pair_block32_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::fp8_a8_pair_block32_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens, LinearRoutes routes) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }
    if (a8_only(policy) && qtype != QType::NVFP4 && !is_fp8_row(qtype)) {
        throw std::invalid_argument("linear: A8Only takes NVFP4 or row-scaled FP8 weights");
    }
    if (column_invariant(policy) && !linear_column_invariant_route(qtype, output_rows, input_rows)) {
        // One A16 call per column.
        return linear_workspace_capacity_bytes(qtype, output_rows, input_rows, LinearPolicy::A16Only,
                                               1, 1);
    }

    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy, LinearRoutes::Exact);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy, LinearRoutes::Exact);
        // The encoded activations of q8-dual-int8 / a8-activations (the padded K of a Q8 matrix is K rounded up to
        // 128; the admitted problems have none).
        return column_invariant(policy) ? 0
                                        : detail::q8_dual_int8_workspace_bytes(output_rows, input_rows, input_rows,
                                                                               max_tokens, routes);
    case QType::BF16:
        // The column-invariant route (checked above) takes no workspace.
        if (!column_invariant(policy)) {
            (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
            (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        }
        return 0;
    case QType::BF16_P12:
        // No bf16_p12 route takes workspace.
        return 0;
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
        return detail::fp8_linear_workspace_capacity_bytes(qtype, output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::FP8_E4M3FN_G32_E8M0:
        return detail::mxfp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy, min_tokens, max_tokens);
    case QType::NVFP4_MUL:
        // The encoded activations grow with the columns.
        return rg16_linear_workspace_bytes(output_rows, input_rows, max_tokens);
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

bool linear_lora_supported(const Weight& w, std::int32_t tokens, LinearPolicy policy, LinearRoutes routes) noexcept {
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit || tokens <= 0 ||
        !valid_linear_routes(routes)) {
        return false;
    }
    // q8-dual-int8's encoded route has no adapter instance.
    if (const int limbs = detail::q8_dual_int8_limbs(routes);
        limbs != 0 && detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs)) {
        return false;
    }
    return detail::select_q8_lora_launch(w.n, w.k, tokens, policy, routes) != nullptr;
}

namespace {
// Whether linear() takes q8-dual-int8 / a8-activations for the problem (dispatch_linear's condition; linear() passes
// its workspace).
bool q8_dual_int8_route(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept {
    const int limbs = detail::q8_dual_int8_limbs(routes);
    return limbs != 0 && !column_invariant(policy) && detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs);
}
} // namespace

bool linear_lora_rounded_supported(const Weight& w, std::int32_t tokens, LinearPolicy policy, LinearRoutes routes,
                                   std::int32_t lora_rank) noexcept {
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit || !valid_linear_routes(routes) ||
        column_invariant(policy) || a8_only(policy) || tokens <= 0 || lora_rank <= 0 || lora_rank > kLoraRoundedMaxRank) {
        return false;
    }
    if (q8_dual_int8_route(w, policy, routes)) {
        // q8-dual-int8, at two limbs.
        return detail::q8_dual_int8_lora_rounded_admits(w.n, w.k, w.padded_shape[1], detail::q8_dual_int8_limbs(routes));
    }
    // Else the route linear()'s Q8 selection takes for the width: the staging ring's (launch_q8_a16_wide_t128 from
    // q8_ring_min_tokens()), whole 128-row tiles.
    try {
        return tokens >= detail::q8_ring_min_tokens() && w.n % 128 == 0 &&
               detail::select_q8_launch(w.n, w.k, tokens, policy, routes) == &detail::launch_q8_a16_wide_t128;
    } catch (...) {
        return false;
    }
}

void linear_lora_rounded(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, WorkspaceArena& workspace,
                         cudaStream_t stream, LinearRoutes routes, const LoraAddend& lora) {
    validate_linear_semantics(x, w, out, policy);
    if (!valid_linear_routes(routes)) { throw std::invalid_argument("linear: unsupported route set"); }
    if (out.dtype != DType::BF16 || !linear_lora_rounded_supported(w, x.ne[1], policy, routes, lora.rank)) {
        throw std::invalid_argument(
            "linear: this weight, width, policy, routes and rank take no LoRA term after the rounding");
    }
    validate_lora_addend(lora, w.n, x.ne[1]);
    if (q8_dual_int8_route(w, policy, routes)) {
        detail::q8_dual_int8_linear_lora_rounded(x, w, out, detail::q8_dual_int8_limbs(routes), lora, workspace, stream);
    } else {
        detail::launch_q8_a16_wide_t128_lora_rounded(x, w, out, lora, stream);
    }
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, WorkspaceArena& workspace,
            cudaStream_t stream, LinearRoutes routes, const LoraAddend* lora) {
    if (lora == nullptr || !lora->present()) {
        linear(x, w, out, policy, workspace, stream, routes);
        return;
    }
    validate_linear_semantics(x, w, out, policy);
    if (!valid_linear_routes(routes)) { throw std::invalid_argument("linear: unsupported route set"); }
    if (out.dtype != DType::BF16 || !linear_lora_supported(w, x.ne[1], policy, routes)) {
        throw std::invalid_argument("linear: this weight, width, policy and routes take no LoRA term");
    }
    validate_lora_addend(*lora, w.n, x.ne[1]);
    detail::select_q8_lora_launch(w.n, w.k, x.ne[1], policy, routes)(x, w, out, *lora, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    validate_linear_semantics(x, w, out, policy);
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("linear: unsupported route set");
    }
    if (a8_only(policy) && w.qtype != QType::NVFP4 && !is_fp8_row(w.qtype)) {
        throw std::invalid_argument("linear: A8Only takes NVFP4 or row-scaled FP8 weights");
    }
    if (column_invariant(policy) && !linear_column_invariant_route(w.qtype, w.n, w.k)) {
        // No dedicated column-invariant route: the exact one-column route, once per column.
        for (std::int32_t column = 0; column < x.ne[1]; ++column) {
            const Tensor x_column = x.slice(1, column, 1);
            Tensor out_column     = out.slice(1, column, 1);
            linear(x_column, w, out_column, LinearPolicy::A16Only, workspace, stream);
        }
        return;
    }
    dispatch_linear(x, w, out, policy, routes, &workspace, stream);
}

namespace {

// [9856,2048] on linear()'s q8-dual-int8 / Q8 int8 route (dispatch_linear's condition, a workspace given).
bool qsa_group_9856_dual(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept {
    const int limbs = detail::q8_dual_int8_limbs(routes);
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.n == 9856 && w.k == 2048 && limbs != 0 && !column_invariant(policy) &&
           detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs);
}

} // namespace

bool linear_qsa_group_supported(const Weight& w, const Tensor* const* parts, LinearPolicy policy,
                                LinearRoutes routes) noexcept {
    // Q8's segmented kernels read row_split_k128_v1's planes, as linear()'s do (a q8_tiles16 matrix would be misread).
    const bool q8    = w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit;
    const bool mxfp8 = w.qtype == QType::FP8_E4M3FN_G32_E8M0;
    const bool wide  = w.n == 13952 && w.k == 2560;
    // Q8 under A16ColumnInvariant takes its own SIMT route in linear(), which has no segmented form.
    if (!(wide || qsa_group_9856_dual(w, policy, routes)) || !(q8 || mxfp8) || (q8 && column_invariant(policy)) ||
        !valid_linear_policy(policy) || !valid_linear_routes(routes) || parts == nullptr) {
        return false;
    }
    const std::int32_t* rows = wide ? detail::kQsaGroupRows : detail::kQsaGroupRows9856;
    for (std::int32_t i = 0; i < kQsaGroupSegments; ++i) {
        const Tensor* part = parts[i];
        if (part == nullptr || part->dtype != DType::BF16 || part->data == nullptr || !part->is_contiguous() ||
            part->ne[0] != rows[i] || part->ne[1] != parts[0]->ne[1] || part->ne[2] != 1 ||
            part->ne[3] != 1 ||
            reinterpret_cast<std::uintptr_t>(part->data) % 16 != 0) {
            return false;
        }
    }
    return true;
}

void linear_qsa_group(const Tensor& x, const Weight& w, Tensor* const* parts, LinearPolicy policy,
                      WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    if (!linear_qsa_group_supported(w, parts, policy, routes) || x.dtype != DType::BF16 ||
        !x.is_contiguous() || x.ne[0] != w.k || x.ne[1] != parts[0]->ne[1] || x.ne[1] <= 0 || x.ne[2] != 1 ||
        x.ne[3] != 1 || !aligned_to(x.data, 16)) {
        throw std::invalid_argument("linear_qsa_group: unsupported weight, segments or input");
    }
    // The x checks linear() makes, and no segment over x (the kernels read x while they write the segments).
    const auto x_begin = reinterpret_cast<std::uintptr_t>(x.data);
    for (std::int32_t i = 0; i < kQsaGroupSegments; ++i) {
        const auto part_begin = reinterpret_cast<std::uintptr_t>(parts[i]->data);
        if (part_begin < x_begin + x.bytes() && x_begin < part_begin + parts[i]->bytes()) {
            throw std::invalid_argument("linear_qsa_group: a segment overlaps x");
        }
    }
    detail::QsaGroupParts out{};
    for (std::int32_t i = 0; i < kQsaGroupSegments; ++i) { out.data[i] = static_cast<__nv_bfloat16*>(parts[i]->data); }
    if (w.n == 9856) {
        // linear()'s q8-dual-int8 / Q8 int8 route into the six segments (the output map changes only where a value
        // is stored).
        detail::q8_dual_int8_qsa_group(x, w, out, detail::q8_dual_int8_limbs(routes), workspace, stream);
    } else if (w.qtype == QType::Q8_G32_FP16) {
        detail::q8_qsa_group(x, w, out, stream);
    } else {
        (void)detail::validate_mxfp8_weight(w, "linear_qsa_group");
        // MXFP8's routes give a column the same bits at every T; column invariance masks the others.
        detail::mxfp8_qsa_group(x, w, out, column_invariant(policy) ? LinearRoutes::Exact : routes, &workspace, stream);
    }
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, LinearRoutes::Exact, nullptr, stream);
}

} // namespace infernix::ops
