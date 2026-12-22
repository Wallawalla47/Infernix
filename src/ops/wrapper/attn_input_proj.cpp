#include "core/weight.h"
#include "infernix/ops/attn_input_proj.h"

#include "ops/attn_input_proj/bf16/bf16_attn_input_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "ops/attn_input_proj/q8/q8_attn_input_plan.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/q8/q8_dual_int8_ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_matrix(const Tensor& tensor, std::int32_t rows, std::int32_t cols, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != cols ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_rowsplit(const Weight& weight, QType qtype, std::int32_t rows, const char* label) {
    const bool q4_planes =
        qtype != QType::Q4_G64_FP16 || (weight.qhigh == nullptr && weight.high_plane_bytes == 0);
    const bool q5_planes =
        qtype != QType::Q5_G64_FP16 || (weight.qhigh != nullptr && weight.high_plane_bytes != 0);
    if (weight.qtype != qtype || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 64 || weight.group != 64 ||
        weight.ndim != 2 || weight.n != rows || weight.k != 5120 || weight.shape[0] != rows ||
        weight.shape[1] != 5120 || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != 5120 || !q4_planes || !q5_planes ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 4) ||
        (qtype == QType::Q5_G64_FP16 && !aligned_to(weight.qhigh, 16))) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_q8_rowsplit(const Weight& weight, std::int32_t rows, std::int32_t hidden,
                         const char* label) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.group != 32 ||
        weight.ndim != 2 || weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr ||
        weight.high_plane_bytes != 0 || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_bf16_contiguous(const Weight& weight, std::int32_t rows, std::int32_t hidden,
                             const char* label) {
    const std::uint64_t payload_bytes = static_cast<std::uint64_t>(rows) *
                                        static_cast<std::uint64_t>(hidden) * sizeof(std::uint16_t);
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.payload_bytes < payload_bytes || weight.high_plane_bytes != 0 || weight.ndim != 2 ||
        weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.group_size != 0 || weight.group != 0 || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

// Every registered parent (BF16, NVFP4, FP8, Q8 [9216,2048] and [17408,3072], the Q4/Q5 pair) has a dedicated
// column-invariant route.
void validate_policy(LinearPolicy policy, QType qtype) {
    (void)qtype;
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::A16ColumnInvariant:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
        return;
    case LinearPolicy::A8Only:
        // The 8-bit routes of the NVFP4 and row-scaled FP8 parents.
        if (qtype == QType::NVFP4 || is_fp8_row(qtype)) { return; }
        throw std::invalid_argument("attn_input_proj: A8Only takes NVFP4 or row-scaled FP8 parents");
    }
    throw std::invalid_argument("attn_input_proj: invalid compute policy");
}

void dispatch_single_parent(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                            Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena* workspace,
                            cudaStream_t stream, const LoraAddend* lora = nullptr,
                            LinearRoutes routes = LinearRoutes::Exact) {
    validate_policy(policy, weight.qtype);
    if (lora != nullptr) {
        if (!attn_input_proj_lora_supported(weight.qtype, weight.n, weight.k)) {
            throw std::invalid_argument("attn_input_proj: this parent takes no LoRA term");
        }
        validate_lora_addend(*lora, weight.n, x.ne[1]);
    }
    if (weight.qtype == QType::BF16) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        require_bf16_contiguous(weight, kRows, kHidden, "query/key/gate/value weight");
        detail::bf16_attn_input_dispatch(x, weight, q, gate, k, v, stream, column_invariant(policy));
        return;
    }

    if (weight.qtype == QType::NVFP4) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
        }
        detail::nvfp4_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream, lora);
        return;
    }

    // The 27B's [14336,5120] parent: BF16 row words, or FP32 ones (fp8_e4m3fn_row_f32: ModelOpt's
    // per-tensor weight scale kept exactly, with its static input scale for 8-bit activations).
    if (is_fp8_row(weight.qtype) && weight.k == 5120) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_fp8_weight(weight, "fp8 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
        }
        detail::fp8_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream, lora);
        return;
    }

    if (weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        // Qwen3.5-122B-A10B: 32 query and 2 key/value heads of 256 over H 3072.
        constexpr std::int32_t kHidden = 3072;
        constexpr std::int32_t kQRows  = 8192;
        constexpr std::int32_t kKvRows = 512;
        constexpr std::int32_t kRows   = 17408;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_fp8_weight(weight, "fp8 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
        }
        detail::fp8_attn_input_n17408_dispatch(x, weight, q, gate, k, v, policy, workspace,
                                               stream);
        return;
    }

    // The Q8 MTP parents: the Qwen3.6-35B-A3B's [9216, 2048] (16 query and 2 key/value heads of 256)
    // and the Qwen3.5-122B-A10B's [17408, 3072] (32 and 2).
    const bool n17408           = weight.n == 17408;
    const std::int32_t hidden   = n17408 ? 3072 : 2048;
    const std::int32_t q_rows   = n17408 ? 8192 : 4096;
    constexpr std::int32_t kKvRows = 512;
    const std::int32_t rows     = n17408 ? 17408 : 9216;
    const std::int32_t cols     = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    require_matrix(x, hidden, cols, "x");
    require_matrix(q, q_rows, cols, "q");
    require_matrix(gate, q_rows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_q8_rowsplit(weight, rows, hidden, "query/key/gate/value weight");
    // q8-dual-int8 (Qwen3.6-35B-A3B prompt calls): the [9216,2048] parent, by shape whatever the width; a LoRA term
    // keeps the exact route.
    if (const int limbs = detail::q8_dual_int8_limbs(routes);
        limbs == 2 && workspace != nullptr && !column_invariant(policy) && lora == nullptr && weight.n == 9216 &&
        detail::q8_dual_int8_admits(weight.n, weight.k, weight.padded_shape[1], limbs)) {
        detail::q8_dual_int8_attn_input(x, weight, q, gate, k, v, limbs, *workspace, stream);
        return;
    }
    detail::q8_attn_input_dispatch(x, weight, q, gate, k, v, stream, column_invariant(policy));
}

} // namespace

std::size_t attn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                                     std::int32_t input_rows, LinearPolicy policy,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens, LinearRoutes routes) {
    validate_policy(policy, parent_qtype);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("attn_input_proj workspace: invalid token interval");
    }

    switch (parent_qtype) {
    case QType::BF16:
        if (parent_rows != 14336 || input_rows != 5120) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported BF16 profile");
        }
        return 0;
    case QType::NVFP4:
        if (parent_rows != detail::Nvfp4N14336K5120::kOutputRows ||
            input_rows != detail::Nvfp4N14336K5120::kInputRows) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_attn_input_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
        if (parent_qtype == QType::FP8_E4M3FN_ROW_F32 && parent_rows == 17408 && input_rows == 3072) {
            return detail::fp8_attn_input_n17408_workspace_capacity_bytes(policy, min_tokens, max_tokens);
        }
        if (parent_rows != detail::Fp8N14336K5120::kOutputRows ||
            input_rows != detail::Fp8N14336K5120::kInputRows) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported FP8 profile");
        }
        return detail::fp8_attn_input_workspace_capacity_bytes(parent_qtype, policy, min_tokens, max_tokens);
    case QType::Q8_G32_FP16: {
        if (!(parent_rows == 9216 && input_rows == 2048) && !(parent_rows == 17408 && input_rows == 3072)) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported Q8 profile");
        }
        const std::int32_t q_rows = parent_rows == 17408 ? 8192 : 4096;
        (void)detail::q8_attn_input_resolve_plan(
            {input_rows, q_rows, 512, parent_rows, input_rows, min_tokens}, column_invariant(policy));
        (void)detail::q8_attn_input_resolve_plan(
            {input_rows, q_rows, 512, parent_rows, input_rows, max_tokens}, column_invariant(policy));
        // q8-dual-int8 (the [9216,2048] parent only): the encoded activations.
        return column_invariant(policy) || parent_rows != 9216 || detail::q8_dual_int8_limbs(routes) != 2
                   ? 0
                   : detail::q8_dual_int8_workspace_bytes(parent_rows, input_rows, input_rows, max_tokens, routes);
    }
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("attn_input_proj workspace: unsupported parent qtype");
}

void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     cudaStream_t stream) {
    attn_input_proj(x, query_key_weight, gate_value_weight, q, gate, k, v, LinearPolicy::A16Only,
                    stream);
}

bool attn_input_proj_lora_supported(QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows) {
    return parent_rows == 14336 && input_rows == 5120 && (parent_qtype == QType::NVFP4 || is_fp8_row(parent_qtype));
}

void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     LinearPolicy policy, cudaStream_t stream, const LoraAddend* lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("attn_input_proj: invalid compute policy");
    }
    if (lora != nullptr) {
        // The two parents' rows are the single parent's query/key then gate/value halves.
        validate_lora_addend(*lora, 14336, x.ne[1]);
    }
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kQRows  = 6144;
    constexpr std::int32_t kKvRows = 1024;
    const std::int32_t cols        = x.ne[1];
    require_matrix(x, kHidden, cols, "x");
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_rowsplit(query_key_weight, QType::Q4_G64_FP16, kQRows + kKvRows, "query/key weight");
    require_rowsplit(gate_value_weight, QType::Q5_G64_FP16, kQRows + kKvRows, "gate/value weight");

    detail::q4_q5_attn_input_dispatch(x, query_key_weight, gate_value_weight, q, gate, k, v,
                                      stream, column_invariant(policy), lora);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora, LinearRoutes routes) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, policy, &workspace,
                           stream, lora, routes);
}

bool attn_input_proj_fused_rmsnorm_nvfp4_eligible(const Weight& weight, LinearPolicy policy,
                                                  std::int32_t tokens) {
    return policy == LinearPolicy::AllowA4 && detail::nvfp4_attn_input_tma_route(tokens) &&
           weight.qtype == QType::NVFP4 && weight.layout == QuantLayout::BlockScaleK16M128x4 &&
           weight.n == 14336 && weight.k == 5120;
}

void attn_input_proj_fused_rmsnorm_nvfp4(const Tensor& residual, const Tensor& norm_weight,
                                         float eps, const Weight& projection_weight, Tensor& q,
                                         Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                                         WorkspaceArena& workspace, cudaStream_t stream,
                                         const LoraSite* lora, const Tensor* normalized) {
    const std::int32_t tokens = residual.ne[1];
    if (!attn_input_proj_fused_rmsnorm_nvfp4_eligible(projection_weight, policy, tokens)) {
        throw std::invalid_argument("fused rmsnorm attn_input_proj: unsupported route");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "fused rmsnorm attn_input_proj: eps must be positive and finite");
    }
    require_matrix(residual, 5120, tokens, "residual");
    if (norm_weight.dtype != DType::BF16 || norm_weight.ne[0] != 5120 || norm_weight.ne[1] != 1 ||
        norm_weight.ne[2] != 1 || norm_weight.ne[3] != 1 || !norm_weight.is_contiguous() ||
        !aligned_to(norm_weight.data, 16)) {
        throw std::invalid_argument("fused rmsnorm attn_input_proj: invalid norm weight");
    }
    require_matrix(q, 6144, tokens, "q");
    require_matrix(gate, 6144, tokens, "gate");
    require_matrix(k, 1024, tokens, "k");
    require_matrix(v, 1024, tokens, "v");
    detail::validate_nvfp4_weight(projection_weight, "fused rmsnorm attn_input_proj");
    if (lora != nullptr) {
        if (normalized == nullptr) {
            throw std::invalid_argument("fused rmsnorm attn_input_proj: a LoRA site needs the normalized output");
        }
        require_matrix(*normalized, 5120, tokens, "normalized");
        if (lora->a.a == nullptr || lora->a.k != 5120 || lora->a.rows != lora->addend.u_rows) {
            throw std::invalid_argument("fused rmsnorm attn_input_proj: LoRA A does not match the input");
        }
        LoraAddend addend = lora->addend;
        addend.u          = lora->a.a; // the call binds U in its workspace
        validate_lora_addend(addend, projection_weight.n, tokens);
    }
    detail::nvfp4_attn_input_fused_rmsnorm_launch(residual, norm_weight, eps, projection_weight, q,
                                                  gate, k, v, workspace, stream, lora, normalized);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, LinearPolicy::A16Only,
                           nullptr, stream);
}

namespace {
// Muse Glimmer 1.5's DFlash2 drafter: 32 query and 8 K/V heads over H 6656.
void require_nvfp4_drafter(const Tensor& x, const Weight& weight, const Tensor& q, const Tensor& k, const Tensor& v) {
    detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
    if (weight.n != 6144 || weight.k != 6656) { throw std::invalid_argument("nvfp4 attn_input_proj: unsupported Q/K/V parent"); }
    require_matrix(x, 6656, x.ne[1], "x");
    require_matrix(q, 4096, x.ne[1], "q");
    require_matrix(k, 1024, x.ne[1], "k");
    require_matrix(v, 1024, x.ne[1], "v");
}
} // namespace

std::size_t attn_input_proj_terms_workspace_bytes(std::int32_t input_rows, std::int32_t max_tokens) {
    return detail::nvfp4_column_terms_bytes(max_tokens, input_rows);
}

void attn_input_proj_terms(const Tensor& x, const Weight& query_key_value_weight, Tensor& q, Tensor& k, Tensor& v, WorkspaceArena& workspace,
                           cudaStream_t stream) {
    if (x.ne[1] <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    require_nvfp4_drafter(x, query_key_value_weight, q, k, v);
    detail::nvfp4_dflash2_attn_input_terms_launch(x, query_key_value_weight, q, k, v, workspace, stream);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_value_weight, Tensor& q, Tensor& k,
                     Tensor& v, cudaStream_t stream) {
    const std::int32_t hidden      = x.ne[0];
    const std::int32_t cols        = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    if (query_key_value_weight.qtype == QType::NVFP4) {
        require_nvfp4_drafter(x, query_key_value_weight, q, k, v);
        detail::nvfp4_dflash2_attn_input_launch(x, query_key_value_weight, q, k, v, stream);
        return;
    }
    // The 35B-A3B DFlash drafter (2048) and the DFlash2 drafters: Qwen3.8-Flash-Next's (2560),
    // Qwen3.5-122B-A10B's (3072), Qwen3.8-27B's (5120) and Inkling 2 Mini's (2304), of 32 query and 8 K/V heads;
    // Mistral 5 Nano's (3072), of 24 and 8, and Qwen4-35B-A3B's (2048), of 16 and 2 (the query rows say which).
    if (hidden != 2048 && hidden != 2560 && hidden != 3072 && hidden != 5120 && hidden != 2304) {
        throw std::invalid_argument("attn_input_proj: unsupported Q8 Q/K/V profile");
    }
    const bool heads_16_2          = hidden == 2048 && q.ne[0] == 2048;
    const bool heads_24_8          = hidden == 3072 && q.ne[0] == 3072;
    const std::int32_t kQRows      = heads_16_2 ? 2048 : heads_24_8 ? 3072 : 4096;
    const std::int32_t kKvRows     = heads_16_2 ? 256 : 1024;
    const std::int32_t kRows       = kQRows + 2 * kKvRows;
    require_matrix(x, hidden, cols, "x");
    require_matrix(q, kQRows, cols, "q");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_q8_rowsplit(query_key_value_weight, kRows, hidden, "query/key/value weight");

    detail::q8_attn_input_dispatch(x, query_key_value_weight, q, k, v, stream);
}

} // namespace infernix::ops
