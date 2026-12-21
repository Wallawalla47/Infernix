#include "core/weight.h"
#include "infernix/ops/gdn_input_proj.h"

#include "core/layout.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"
#include "ops/gdn_input_proj/q8/q8_gdn_conv_prefill.h"
#include "ops/gdn_input_proj/q8/q8_gdn_input_kernels.h"
#include "ops/gdn_input_proj/q8/q8_gdn_input_plan.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/q8/q8_dual_int8_ops.h"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/mxfp8/mxfp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_format.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

// The row-scaled FP8 parents: fp8_e4m3fn_row_bf16 [16384,5120] and Qwen3.5-122B-A10B's static-scale
// fp8_e4m3fn_row_f32 [20480,3072] (16 key heads and 64 value heads of 128).
struct Fp8GdnShape {
    std::int32_t hidden;
    std::int32_t query;
    std::int32_t key;
    std::int32_t value;
    std::int32_t z;
};

// The registered parents by K: Qwen3.5-122B-A10B's static-scale fp8_e4m3fn_row_f32 [20480,3072], and
// the 27B's [16384,5120] in either row word (fp8_e4m3fn_row_f32: NVIDIA's per-tensor scales kept exactly).
Fp8GdnShape fp8_gdn_shape(QType qtype, std::int32_t input_rows) {
    return qtype == QType::FP8_E4M3FN_ROW_F32 && input_rows == 3072 ? Fp8GdnShape{3072, 2048, 2048, 8192, 8192}
                                                                    : Fp8GdnShape{5120, 2048, 2048, 6144, 6144};
}

bool fp8_gdn_profile(QType qtype, std::int32_t parent_rows, std::int32_t input_rows) {
    if (!is_fp8_row(qtype)) { return false; }
    const Fp8GdnShape shape = fp8_gdn_shape(qtype, input_rows);
    return parent_rows == shape.query + shape.key + shape.value + shape.z &&
           input_rows == shape.hidden;
}

void require_matrix(const Tensor& tensor, std::int32_t rows, std::int32_t cols, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != cols ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("gdn_input_proj: invalid ") + label);
    }
}

void require_conv_tensor(const Tensor& tensor, std::int32_t rows, std::int32_t width,
                         std::int32_t batch, const char* op, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != width ||
        tensor.ne[2] != batch || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    return lhs_begin < rhs_begin + rhs.bytes() && rhs_begin < lhs_begin + lhs.bytes();
}

void require_single_parent_nonoverlap(const Tensor& x, const Tensor& qkv, const Tensor& z) {
    if (overlaps(x, qkv) || overlaps(x, z) || overlaps(qkv, z)) {
        throw std::invalid_argument("gdn_input_proj: x, qkv, and z must not overlap");
    }
}

struct ConvGeometry {
    std::int32_t width;
    std::int32_t batch;
    std::int32_t aggregate_columns;
};

ConvGeometry require_snapshot_input(const Tensor& x, std::int32_t hidden) {
    constexpr std::int32_t kMaximumBatch = 8;
    // A multi-request call admits the verification widths; one request also admits prefill.
    constexpr std::int32_t kMaximumWidth = 64;
    const std::int32_t width             = x.ne[1];
    const std::int32_t batch             = x.ne[2];
    if (width <= 0 || batch <= 0 || batch > kMaximumBatch || (batch > 1 && width > kMaximumWidth)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot: unsupported B/W domain");
    }
    require_conv_tensor(x, hidden, width, batch, "gdn_input_proj_conv_snapshot", "x");
    return {width, batch, width * batch};
}

ConvGeometry require_record_input(const Tensor& x, std::int32_t hidden) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMinimumWidth = 2;
    constexpr std::int32_t kMaximumWidth = 64;
    const std::int32_t width             = x.ne[1];
    const std::int32_t batch             = x.ne[2];
    if (width < kMinimumWidth || width > kMaximumWidth || batch <= 0 || batch > kMaximumBatch) {
        throw std::invalid_argument("gdn_input_proj_conv_record: unsupported B/T domain");
    }
    require_conv_tensor(x, hidden, width, batch, "gdn_input_proj_conv_record", "x");
    return {width, batch, width * batch};
}

void require_snapshot_operands(const Tensor& conv_weight, const Tensor& conv_states,
                               const Tensor& valid_columns, const Tensor& initial_state_slots,
                               const Tensor& snapshot_base_slots, std::int32_t channels,
                               ConvGeometry geometry) {
    require_matrix(conv_weight, channels, 4, "conv weight");
    if (conv_states.dtype != DType::BF16 || conv_states.ne[0] != channels ||
        conv_states.ne[1] != 3 || conv_states.ne[2] < geometry.aggregate_columns ||
        conv_states.ne[3] != 1 || !conv_states.is_contiguous() ||
        !aligned_to(conv_states.data, 16)) {
        throw std::invalid_argument(
            "gdn_input_proj_conv_snapshot: invalid convolution snapshot state");
    }
    const auto valid_selector = [batch = geometry.batch](const Tensor& selector) {
        return selector.dtype == DType::I32 && selector.ne[0] == batch && selector.ne[1] == 1 &&
               selector.ne[2] == 1 && selector.ne[3] == 1 && selector.is_contiguous() &&
               selector.data != nullptr;
    };
    if (!valid_selector(initial_state_slots) || !valid_selector(snapshot_base_slots)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot: invalid state selector");
    }
    if (valid_columns.data != nullptr) {
        if (!valid_selector(valid_columns)) {
            throw std::invalid_argument("gdn_input_proj_conv_snapshot: invalid valid columns");
        }
    }
}

Tensor flatten_columns(const Tensor& tensor, std::int32_t rows, ConvGeometry geometry) {
    return Tensor(tensor.data, tensor.dtype, {rows, geometry.aggregate_columns});
}

void require_record_operands(const Tensor& conv_weight, const Tensor& conv_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             std::int32_t channels, ConvGeometry geometry) {
    require_matrix(conv_weight, channels, 4, "conv weight");
    if (conv_states.dtype != DType::BF16 || conv_states.ne[0] != channels ||
        conv_states.ne[1] != 3 || conv_states.ne[2] <= 0 || conv_states.ne[3] != 1 ||
        !conv_states.is_contiguous() || !aligned_to(conv_states.data, 16)) {
        throw std::invalid_argument("gdn_input_proj_conv_record: invalid convolution state");
    }
    const auto valid_selector = [batch = geometry.batch](const Tensor& selector) {
        return selector.dtype == DType::I32 && selector.ne[0] == batch && selector.ne[1] == 1 &&
               selector.ne[2] == 1 && selector.ne[3] == 1 && selector.is_contiguous() &&
               selector.data != nullptr;
    };
    if (!valid_selector(initial_state_slots)) {
        throw std::invalid_argument("gdn_input_proj_conv_record: invalid initial state selector");
    }
    if (valid_columns.data != nullptr && !valid_selector(valid_columns)) {
        throw std::invalid_argument("gdn_input_proj_conv_record: invalid valid columns");
    }
}

bool overlaps_range(const Tensor& tensor, const void* base, std::size_t bytes) {
    if (tensor.data == nullptr || base == nullptr || bytes == 0) { return false; }
    const auto tensor_begin = reinterpret_cast<std::uintptr_t>(tensor.data);
    const auto range_begin  = reinterpret_cast<std::uintptr_t>(base);
    return tensor_begin < range_begin + bytes && range_begin < tensor_begin + tensor.bytes();
}

void require_record_nonoverlap(const Tensor& x, const Tensor& conv_weight,
                               const Tensor& conv_states, const Tensor& valid_columns,
                               const Tensor& initial_state_slots, const Tensor& conv_record,
                               const Tensor& query, const Tensor& key, const Tensor& value,
                               const Tensor& z, const WorkspaceArena& workspace) {
    const std::array<const Tensor*, 10> tensors{
        &x,           &conv_weight, &conv_states, &valid_columns, &initial_state_slots,
        &conv_record, &query,       &key,         &value,         &z};
    for (std::size_t lhs = 0; lhs < tensors.size(); ++lhs) {
        if (tensors[lhs]->data == nullptr) { continue; }
        for (std::size_t rhs = lhs + 1; rhs < tensors.size(); ++rhs) {
            if (tensors[rhs]->data != nullptr && overlaps(*tensors[lhs], *tensors[rhs])) {
                throw std::invalid_argument(
                    "gdn_input_proj_conv_record: tensor operands must not overlap");
            }
        }
        if (overlaps_range(*tensors[lhs], workspace.base(), workspace.capacity())) {
            throw std::invalid_argument(
                "gdn_input_proj_conv_record: tensor operand overlaps live workspace");
        }
    }
}

void require_snapshot_nonoverlap(const Tensor& x, const Tensor& conv_weight,
                                 const Tensor& conv_states, const Tensor& valid_columns,
                                 const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, const Tensor& query,
                                 const Tensor& key, const Tensor& value, const Tensor& z,
                                 const WorkspaceArena& workspace) {
    const std::array<const Tensor*, 10> tensors{&x,
                                                &conv_weight,
                                                &conv_states,
                                                &valid_columns,
                                                &initial_state_slots,
                                                &snapshot_base_slots,
                                                &query,
                                                &key,
                                                &value,
                                                &z};
    for (std::size_t lhs = 0; lhs < tensors.size(); ++lhs) {
        if (tensors[lhs]->data == nullptr) { continue; }
        for (std::size_t rhs = lhs + 1; rhs < tensors.size(); ++rhs) {
            const bool shared_state_selectors =
                tensors[lhs] == &initial_state_slots && tensors[rhs] == &snapshot_base_slots;
            if (!shared_state_selectors && tensors[rhs]->data != nullptr &&
                overlaps(*tensors[lhs], *tensors[rhs])) {
                throw std::invalid_argument(
                    "gdn_input_proj_conv_snapshot: tensor operands must not overlap");
            }
        }
        if (overlaps_range(*tensors[lhs], workspace.base(), workspace.capacity())) {
            throw std::invalid_argument(
                "gdn_input_proj_conv_snapshot: tensor operand overlaps live workspace");
        }
    }
}

template <std::size_t Count>
void require_parent_nonoverlap(const Weight& weight,
                               const std::array<const Tensor*, Count>& tensors,
                               const WorkspaceArena& workspace, const char* operation) {
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr &&
            overlaps_range(*tensor, weight.payload,
                           static_cast<std::size_t>(weight.payload_bytes))) {
            throw std::invalid_argument(std::string(operation) +
                                        ": tensor operand overlaps parent weight");
        }
    }
    if (weight.payload != nullptr && workspace.base() != nullptr && workspace.capacity() != 0) {
        const auto weight_begin    = reinterpret_cast<std::uintptr_t>(weight.payload);
        const auto workspace_begin = reinterpret_cast<std::uintptr_t>(workspace.base());
        if (weight_begin < workspace_begin + workspace.capacity() &&
            workspace_begin < weight_begin + weight.payload_bytes) {
            throw std::invalid_argument(std::string(operation) +
                                        ": parent weight overlaps live workspace");
        }
    }
}

void require_snapshot_capacity_domain(std::int32_t batch_size, std::int32_t min_width,
                                      std::int32_t max_width) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMaximumWidth = 64;
    if (batch_size <= 0 || batch_size > kMaximumBatch || min_width <= 0 || max_width < min_width ||
        (batch_size > 1 && max_width > kMaximumWidth)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot workspace: invalid B/W domain");
    }
}

void require_record_capacity_domain(std::int32_t batch_size, std::int32_t min_width,
                                    std::int32_t max_width) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMinimumWidth = 2;
    constexpr std::int32_t kMaximumWidth = 64;
    if (batch_size <= 0 || batch_size > kMaximumBatch || min_width < kMinimumWidth ||
        max_width < min_width || max_width > kMaximumWidth) {
        throw std::invalid_argument("gdn_input_proj_conv_record workspace: invalid B/T domain");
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
        throw std::invalid_argument(std::string("gdn_input_proj: invalid ") + label);
    }
}

void require_q8_rowsplit(const Weight& weight, std::int32_t rows, const char* label) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.group != 32 ||
        weight.ndim != 2 || weight.n != rows || weight.k != 2048 || weight.shape[0] != rows ||
        weight.shape[1] != 2048 || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != 2048 || weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("gdn_input_proj: invalid ") + label);
    }
}

// A Q8_G32_FP16 [rows,hidden] query/key/value/z parent on linear's routes: Qwen3.8-Flash-Next's [16384,2560] and
// Mistral 5's [18432,3072].
void require_q8_parent(const Weight& weight, std::int32_t rows, std::int32_t hidden, const char* operation) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.n != rows || weight.k != hidden ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.ndim != 2 ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string(operation) +
                                    ": invalid query/key/value/z weight");
    }
}

void validate_policy(LinearPolicy policy, QType qtype) {
    // Every single-parent format serves the column-invariant policy: a dedicated route
    // (gdn_input_proj_column_invariant_route) or its exact one-column route once per column.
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
        throw std::invalid_argument("gdn_input_proj: A8Only takes NVFP4 or row-scaled FP8 parents");
    }
    throw std::invalid_argument("gdn_input_proj: invalid compute policy");
}

// The single parent's LoRA term (gdn_input_proj_lora_supported) over `columns` columns (W * B for the convolution
// forms); refused before any launch.
void require_single_parent_lora(const LoraAddend* lora, const Weight& weight, std::int32_t columns,
                                const char* operation) {
    if (lora == nullptr) { return; }
    if (!gdn_input_proj_lora_supported(weight.qtype, weight.n, weight.k)) {
        throw std::invalid_argument(std::string(operation) + ": this parent takes no LoRA term");
    }
    validate_lora_addend(*lora, weight.n, columns);
}

// The two-parent Q4/Q5 form's term: the single parent's [16384] rows (q/k, then value/z).
void require_two_parent_lora(const LoraAddend* lora, std::int32_t columns) {
    if (lora != nullptr) { validate_lora_addend(*lora, 16384, columns); }
}

void dispatch_single_parent(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                            LinearPolicy policy, LinearRoutes routes, WorkspaceArena* workspace,
                            cudaStream_t stream, const LoraAddend* lora = nullptr) {
    validate_policy(policy, weight.qtype);
    const std::int32_t cols = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("gdn_input_proj: T must be positive"); }
    require_single_parent_lora(lora, weight, cols, "gdn_input_proj");

    if (weight.qtype == QType::NVFP4) {
        constexpr std::int32_t kHidden  = 5120;
        constexpr std::int32_t kQkvRows = 10240;
        constexpr std::int32_t kZRows   = 6144;
        constexpr std::int32_t kRows    = kQkvRows + kZRows;
        require_matrix(x, kHidden, cols, "x");
        require_matrix(qkv, kQkvRows, cols, "qkv");
        require_matrix(z, kZRows, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        detail::validate_nvfp4_weight(weight, "nvfp4 gdn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("nvfp4 gdn_input_proj: unsupported weight shape");
        }
        detail::nvfp4_gdn_input_dispatch(x, weight, qkv, z, policy, workspace, stream, lora);
        return;
    }

    if (is_fp8_row(weight.qtype)) {
        const Fp8GdnShape shape     = fp8_gdn_shape(weight.qtype, weight.k);
        const std::int32_t hidden   = shape.hidden;
        const std::int32_t qkv_rows = shape.query + shape.key + shape.value;
        const std::int32_t z_rows   = shape.z;
        const std::int32_t rows     = qkv_rows + z_rows;
        require_matrix(x, hidden, cols, "x");
        require_matrix(qkv, qkv_rows, cols, "qkv");
        require_matrix(z, z_rows, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        detail::validate_fp8_weight(weight, "fp8 gdn_input_proj");
        if (weight.n != rows || weight.k != hidden) {
            throw std::invalid_argument("fp8 gdn_input_proj: unsupported weight shape");
        }
        detail::fp8_gdn_input_dispatch(x, weight, qkv, z, policy, workspace, stream, lora);
        return;
    }

    if (weight.qtype == QType::FP8_E4M3FN_G32_E8M0) {
        // NVIDIA FP4-Local's MXFP8 [16384,2560] parent on linear's route for that shape (16-bit
        // activations under every policy), the q/k/v and z rows written to their own destinations.
        constexpr std::int32_t kHidden  = 2560;
        constexpr std::int32_t kQkvRows = 10240;
        constexpr std::int32_t kZRows   = 6144;
        require_matrix(x, kHidden, cols, "x");
        require_matrix(qkv, kQkvRows, cols, "qkv");
        require_matrix(z, kZRows, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        detail::validate_mxfp8_weight(weight, "mxfp8 gdn_input_proj");
        if (weight.n != kQkvRows + kZRows || weight.k != kHidden) {
            throw std::invalid_argument("mxfp8 gdn_input_proj: unsupported weight shape");
        }
        detail::mxfp8_gdn_input_n16384_k2560(x, weight, qkv, z, column_invariant(policy) ? LinearRoutes::Exact : routes,
                                             workspace, stream);
        return;
    }

    if (weight.qtype == QType::Q8_G32_FP16 && weight.k == 2560) {
        // Qwen3.8-Flash-Next: the [16384,2560] parent on the routes linear selects for that shape,
        // with the q/k/v and z rows written to their own destinations.
        constexpr std::int32_t kHidden  = 2560;
        constexpr std::int32_t kQkvRows = 10240;
        constexpr std::int32_t kZRows   = 6144;
        require_matrix(x, kHidden, cols, "x");
        require_matrix(qkv, kQkvRows, cols, "qkv");
        require_matrix(z, kZRows, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        require_q8_parent(weight, kQkvRows + kZRows, kHidden, "gdn_input_proj");
        if (column_invariant(policy)) {
            // No dedicated column-invariant route: the exact one-column route, once per column.
            for (std::int32_t column = 0; column < cols; ++column) {
                const Tensor x_column = x.slice(1, column, 1);
                Tensor qkv_column     = qkv.slice(1, column, 1);
                Tensor z_column       = z.slice(1, column, 1);
                detail::launch_q8_n16384_k2560_split(x_column, weight, qkv_column, z_column,
                                                     LinearRoutes::Exact, stream);
            }
            return;
        }
        detail::launch_q8_n16384_k2560_split(x, weight, qkv, z, routes, stream);
        return;
    }

    if (weight.qtype == QType::BF16) {
        // Mistral 5's GDP parent at prompt widths, on the schedules linear selects for the shape.
        require_matrix(x, 3072, cols, "x");
        require_matrix(qkv, 16896, cols, "qkv");
        require_matrix(z, 1536, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        if (weight.n != 18432 || weight.k != 3072 || !aligned_to(weight.qdata, 16) || column_invariant(policy)) {
            throw std::invalid_argument("bf16 gdn_input_proj: unsupported weight shape or policy");
        }
        detail::launch_bf16_n18432_k3072_split(x, weight, qkv, z, stream);
        return;
    }

    if (weight.qtype == QType::Q8_G32_FP16 && weight.k == 3072) {
        // Mistral 5's GDP parent [18432,3072]: q 3,072, keys 9,216 and values 4,608 rows (the convolution's channels)
        // to qkv, z 1,536 to z, on linear's route for the shape under the same policy.
        constexpr std::int32_t kHidden  = 3072;
        constexpr std::int32_t kQkvRows = 16896;
        constexpr std::int32_t kZRows   = 1536;
        require_matrix(x, kHidden, cols, "x");
        require_matrix(qkv, kQkvRows, cols, "qkv");
        require_matrix(z, kZRows, cols, "z");
        require_single_parent_nonoverlap(x, qkv, z);
        require_q8_parent(weight, kQkvRows + kZRows, kHidden, "gdn_input_proj");
        if (const int limbs = detail::q8_dual_int8_limbs(routes);
            limbs == 2 && workspace != nullptr && !column_invariant(policy)) {
            detail::q8_dual_int8_gdn_input(x, weight, qkv, z, limbs, *workspace, stream);
            return;
        }
        detail::launch_q8_n18432_k3072_split(x, weight, qkv, z, column_invariant(policy), stream);
        return;
    }

    constexpr std::int32_t kHidden  = 2048;
    constexpr std::int32_t kQkvRows = 8192;
    constexpr std::int32_t kZRows   = 4096;
    constexpr std::int32_t kRows    = kQkvRows + kZRows;
    require_matrix(x, kHidden, cols, "x");
    require_matrix(qkv, kQkvRows, cols, "qkv");
    require_matrix(z, kZRows, cols, "z");
    require_single_parent_nonoverlap(x, qkv, z);
    require_q8_rowsplit(weight, kRows, "query/key/value/z weight");
    // q8-dual-int8 / a8-activations (Qwen4-35B-A3B's prefill calls): the activations encoded in the workspace.
    if (const int limbs = detail::q8_dual_int8_limbs(routes);
        limbs != 0 && workspace != nullptr && !column_invariant(policy) && lora == nullptr) {
        detail::q8_dual_int8_gdn_input(x, weight, qkv, z, limbs, *workspace, stream);
        return;
    }
    if (lora != nullptr) {
        // A term runs the column-invariant route's adapter instances under every policy (gdn_input_proj_lora_supported).
        detail::q8_gdn_input_column_invariant_lora_launch(x, weight, qkv, z, *lora, stream);
        return;
    }
    detail::q8_gdn_input_dispatch(x, weight, qkv, z, stream, column_invariant(policy));
}

detail::Q4Q5GdnInputConvPlan resolve_q4_q5_conv_plan(std::int32_t tokens, std::int32_t batch_size,
                                                     bool column_invariant = false) {
    return detail::q4_q5_gdn_input_conv_resolve_plan({5120, 4096, 12288, 10240, 6144, 5120, tokens},
                                                     batch_size, column_invariant);
}

detail::Q8GdnInputConvPlan resolve_q8_conv_plan(std::int32_t tokens, std::int32_t batch_size,
                                                bool column_invariant = false) {
    return detail::q8_gdn_input_conv_resolve_plan({2048, 8192, 4096, 12288, 2048, tokens},
                                                  batch_size, column_invariant);
}

struct ProjectedWorkspace {
    Tensor projected;
};

template <class Allocator>
ProjectedWorkspace allocate_projected_workspace(Allocator& allocator, std::int32_t channels,
                                                std::int32_t tokens) {
    ProjectedWorkspace out;
    out.projected = allocator.alloc(DType::BF16, {channels, tokens});
    return out;
}

std::size_t composed_snapshot_capacity(std::int32_t channels, std::int32_t aggregate_columns,
                                       std::size_t projection_workspace_bytes) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_projected_workspace(layout, channels, aggregate_columns);
    if (projection_workspace_bytes != 0) { (void)layout.alloc_bytes(projection_workspace_bytes); }
    return layout.peak_bytes(1);
}

template <class Project>
void compose_batched_snapshot(const Tensor& x, const Tensor& conv_weight, Tensor& conv_states,
                              const Tensor& valid_columns, const Tensor& initial_state_slots,
                              const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                              Tensor& value, Tensor& z, std::int32_t query_rows,
                              std::int32_t key_rows, std::int32_t value_rows, ConvGeometry geometry,
                              WorkspaceArena& workspace, cudaStream_t stream, Project&& project) {
    const std::int32_t channels = query_rows + key_rows + value_rows;
    auto scope                  = workspace.scope();
    ProjectedWorkspace scratch =
        allocate_projected_workspace(workspace, channels, geometry.aggregate_columns);

    Tensor x_flat = flatten_columns(x, x.ne[0], geometry);
    Tensor z_flat = flatten_columns(z, z.ne[0], geometry);
    project(x_flat, scratch.projected, z_flat);

    Tensor projected(scratch.projected.data, DType::BF16,
                     {channels, geometry.width, geometry.batch});
    detail::gdn_projected_conv_snapshot_launch(projected, conv_weight, conv_states, valid_columns,
                                               initial_state_slots, snapshot_base_slots, query, key,
                                               value, stream);
}

template <class Project>
void compose_record(const Tensor& x, const Tensor& conv_weight, const Tensor& conv_states,
                    const Tensor& valid_columns, const Tensor& initial_state_slots,
                    Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                    ConvGeometry geometry, WorkspaceArena& workspace, cudaStream_t stream,
                    Project&& project) {
    auto scope         = workspace.scope();
    Tensor x_flat      = flatten_columns(x, x.ne[0], geometry);
    Tensor record_flat = flatten_columns(conv_record, conv_record.ne[0], geometry);
    Tensor z_flat      = flatten_columns(z, z.ne[0], geometry);
    project(x_flat, record_flat, z_flat);
    detail::gdn_projected_conv_record_launch(conv_record, conv_weight, conv_states, valid_columns,
                                             initial_state_slots, query, key, value, stream);
}

void dispatch_single_parent_snapshot(const Tensor& x, const Weight& weight,
                                     const Tensor& conv_weight, Tensor& conv_states,
                                     const Tensor& valid_columns, const Tensor& initial_state_slots,
                                     const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                     Tensor& value, Tensor& z, LinearPolicy policy,
                                     WorkspaceArena& workspace, cudaStream_t stream,
                                     const LoraAddend* lora = nullptr) {
    validate_policy(policy, weight.qtype);
    require_single_parent_lora(lora, weight, x.ne[1] * x.ne[2], "gdn_input_proj_conv_snapshot");
    // Every format's snapshot: no operand aliases another, the live workspace or the parent weight (the record forms
    // check the same).
    const std::array<const Tensor*, 10> operands{&x,     &conv_weight, &conv_states, &valid_columns, &initial_state_slots,
                                                 &snapshot_base_slots, &query, &key, &value, &z};
    require_snapshot_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots, snapshot_base_slots,
                                query, key, value, z, workspace);
    require_parent_nonoverlap(weight, operands, workspace, "gdn_input_proj_conv_snapshot");

    if (weight.qtype == QType::NVFP4) {
        constexpr std::int32_t kHidden     = 5120;
        constexpr std::int32_t kQueryRows  = 2048;
        constexpr std::int32_t kKeyRows    = 2048;
        constexpr std::int32_t kValueRows  = 6144;
        constexpr std::int32_t kZRows      = 6144;
        constexpr std::int32_t kChannels   = kQueryRows + kKeyRows + kValueRows;
        constexpr std::int32_t kParentRows = kChannels + kZRows;
        const ConvGeometry geometry        = require_snapshot_input(x, kHidden);
        detail::validate_nvfp4_weight(weight, "nvfp4 gdn_input_proj_conv_snapshot");
        if (weight.n != kParentRows || weight.k != kHidden) {
            throw std::invalid_argument(
                "nvfp4 gdn_input_proj_conv_snapshot: unsupported weight shape");
        }
        require_snapshot_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                                  snapshot_base_slots, kChannels, geometry);
        require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "query");
        require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "key");
        require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "value");
        require_conv_tensor(z, kZRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "z");
        const detail::Nvfp4GdnConvPlan plan =
            detail::nvfp4_gdn_conv_resolve_plan(policy, geometry.width, geometry.batch);
        if (geometry.batch > 1 || column_invariant(policy)) {
            if (plan.schedule != detail::Nvfp4GdnConvScheduleId::Materialized) {
                throw std::logic_error("batched NVFP4 GDN conv selected a fused schedule");
            }
            compose_batched_snapshot(x, conv_weight, conv_states, valid_columns,
                                     initial_state_slots, snapshot_base_slots, query, key, value, z,
                                     kQueryRows, kKeyRows, kValueRows, geometry, workspace, stream,
                                     [&](const Tensor& x_flat, Tensor& projected, Tensor& z_flat) {
                                         gdn_input_proj(x_flat, weight, projected, z_flat, policy,
                                                        workspace, stream, LinearRoutes::Exact, lora);
                                     });
            return;
        }
        // One row: a term takes the Materialized schedule at every width (nvfp4_gdn_snapshot_dispatch).
        detail::nvfp4_gdn_snapshot_dispatch(x, weight, conv_weight, conv_states, valid_columns,
                                            initial_state_slots, snapshot_base_slots, query, key,
                                            value, z, policy, workspace, stream, lora);
        return;
    }

    if (is_fp8_row(weight.qtype)) {
        const Fp8GdnShape shape        = fp8_gdn_shape(weight.qtype, weight.k);
        const std::int32_t hidden      = shape.hidden;
        const std::int32_t query_rows  = shape.query;
        const std::int32_t key_rows    = shape.key;
        const std::int32_t value_rows  = shape.value;
        const std::int32_t z_rows      = shape.z;
        const std::int32_t channels    = query_rows + key_rows + value_rows;
        const std::int32_t parent_rows = channels + z_rows;
        const ConvGeometry geometry    = require_snapshot_input(x, hidden);
        detail::validate_fp8_weight(weight, "fp8 gdn_input_proj_conv_snapshot");
        if (weight.n != parent_rows || weight.k != hidden) {
            throw std::invalid_argument(
                "fp8 gdn_input_proj_conv_snapshot: unsupported weight shape");
        }
        require_snapshot_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                                  snapshot_base_slots, channels, geometry);
        require_conv_tensor(query, query_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "query");
        require_conv_tensor(key, key_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "key");
        require_conv_tensor(value, value_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "value");
        require_conv_tensor(z, z_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_snapshot", "z");
        detail::fp8_gdn_snapshot_dispatch(x, weight, conv_weight, conv_states, valid_columns,
                                          initial_state_slots, snapshot_base_slots, query, key,
                                          value, z, policy, workspace, stream, lora);
        return;
    }

    constexpr std::int32_t kHidden    = 2048;
    constexpr std::int32_t kQueryRows = 2048;
    constexpr std::int32_t kKeyRows   = 2048;
    constexpr std::int32_t kValueRows = 4096;
    constexpr std::int32_t kZRows     = 4096;
    constexpr std::int32_t kChannels  = kQueryRows + kKeyRows + kValueRows;
    const ConvGeometry geometry       = require_snapshot_input(x, kHidden);
    require_q8_rowsplit(weight, kChannels + kZRows, "query/key/value/z weight");
    require_snapshot_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                              snapshot_base_slots, kChannels, geometry);
    require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "query");
    require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "key");
    require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "value");
    require_conv_tensor(z, kZRows, geometry.width, geometry.batch, "gdn_input_proj_conv_snapshot",
                        "z");
    // Batched rows and the column-invariant policy compose the projection and the convolution.
    if (geometry.batch > 1 || column_invariant(policy) || lora != nullptr) {
        // A term: the projection Op with it, then the convolution (as every parent's).
        compose_batched_snapshot(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                                 snapshot_base_slots, query, key, value, z, kQueryRows, kKeyRows,
                                 kValueRows, geometry, workspace, stream,
                                 [&](const Tensor& x_flat, Tensor& projected, Tensor& z_flat) {
                                     gdn_input_proj(x_flat, weight, projected, z_flat, policy,
                                                    workspace, stream, LinearRoutes::Exact, lora);
                                 });
        return;
    }

    const detail::Q8GdnInputConvPlan plan = resolve_q8_conv_plan(geometry.width, geometry.batch);
    if (plan.schedule == detail::Q8GdnInputConvScheduleId::DecodeFused) {
        detail::q8_gdn_input_decode_conv_snapshot_launch(
            x, weight, conv_weight, conv_states, valid_columns, initial_state_slots,
            snapshot_base_slots, query, key, value, z, stream);
        return;
    }
    if (plan.schedule == detail::Q8GdnInputConvScheduleId::SplitKMmaFused) {
        detail::q8_gdn_input_splitk_conv_snapshot_launch(
            x, weight, conv_weight, conv_states, valid_columns, initial_state_slots,
            snapshot_base_slots, query, key, value, z, stream);
        return;
    }

    auto scope                 = workspace.scope();
    ProjectedWorkspace scratch = allocate_projected_workspace(workspace, kChannels, geometry.width);
    gdn_input_proj(x, weight, scratch.projected, z, stream);
    detail::gdn_projected_conv_snapshot_launch(scratch.projected, conv_weight, conv_states,
                                               valid_columns, initial_state_slots,
                                               snapshot_base_slots, query, key, value, stream);
}

void dispatch_single_parent_record(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   const Tensor& conv_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& conv_record,
                                   Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                   LinearPolicy policy, WorkspaceArena& workspace,
                                   cudaStream_t stream, const Tensor* tree_rows = nullptr,
                                   const LoraAddend* lora = nullptr) {
    validate_policy(policy, weight.qtype);
    require_single_parent_lora(lora, weight, x.ne[1] * x.ne[2], "gdn_input_proj_conv_record");
    if (tree_rows != nullptr) {
        if (x.ne[1] < 2 || x.ne[1] > kSpeculativeTreeMaxNodes) {
            throw std::invalid_argument(
                "gdn_input_proj_conv_record: a tree's width must be in [2,32]");
        }
        validate_speculative_tree_rows(*tree_rows, x.ne[2], "gdn_input_proj_conv_record");
    }

    if (weight.qtype == QType::NVFP4) {
        constexpr std::int32_t kHidden     = 5120;
        constexpr std::int32_t kQueryRows  = 2048;
        constexpr std::int32_t kKeyRows    = 2048;
        constexpr std::int32_t kValueRows  = 6144;
        constexpr std::int32_t kZRows      = 6144;
        constexpr std::int32_t kChannels   = kQueryRows + kKeyRows + kValueRows;
        constexpr std::int32_t kParentRows = kChannels + kZRows;
        const ConvGeometry geometry        = require_record_input(x, kHidden);
        detail::validate_nvfp4_weight(weight, "nvfp4 gdn_input_proj_conv_record");
        if (weight.n != kParentRows || weight.k != kHidden) {
            throw std::invalid_argument(
                "nvfp4 gdn_input_proj_conv_record: unsupported weight shape");
        }
        require_record_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                                kChannels, geometry);
        require_conv_tensor(conv_record, kChannels, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "conv record");
        require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "query");
        require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "key");
        require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "value");
        require_conv_tensor(z, kZRows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                            "z");
        require_record_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                                  conv_record, query, key, value, z, workspace);

        if (tree_rows != nullptr) {
            // The projection over the call's columns as one matrix (rows of a batch side by side), then each
            // column's window over its ancestors.
            auto scope         = workspace.scope();
            Tensor x_flat      = flatten_columns(x, x.ne[0], geometry);
            Tensor record_flat = flatten_columns(conv_record, conv_record.ne[0], geometry);
            Tensor z_flat      = flatten_columns(z, z.ne[0], geometry);
            gdn_input_proj(x_flat, weight, record_flat, z_flat, policy, workspace, stream, LinearRoutes::Exact,
                           lora);
            detail::gdn_projected_conv_record_tree_launch(conv_record, conv_weight, conv_states,
                                                          valid_columns, initial_state_slots,
                                                          *tree_rows, query, key, value, stream);
            return;
        }
        const detail::Nvfp4GdnConvPlan plan =
            detail::nvfp4_gdn_conv_resolve_plan(policy, geometry.width, geometry.batch);
        if (plan.schedule == detail::Nvfp4GdnConvScheduleId::Materialized &&
            (geometry.batch > 1 || column_invariant(policy))) {
            compose_record(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                           conv_record, query, key, value, z, geometry, workspace, stream,
                           [&](const Tensor& x_flat, Tensor& record_flat, Tensor& z_flat) {
                               gdn_input_proj(x_flat, weight, record_flat, z_flat, policy,
                                              workspace, stream, LinearRoutes::Exact, lora);
                           });
            return;
        }
        // A term has no fused form: one row materializes at every width (as the snapshot does).
        if (plan.schedule == detail::Nvfp4GdnConvScheduleId::SmallTFusedA16 && lora == nullptr) {
            detail::nvfp4_gdn_record_small_t_launch(x, weight, conv_weight, conv_states,
                                                    valid_columns, initial_state_slots, conv_record,
                                                    query, key, value, z, stream);
            return;
        }

        auto scope = workspace.scope();
        gdn_input_proj(x, weight, conv_record, z, policy, workspace, stream, LinearRoutes::Exact, lora);
        detail::nvfp4_gdn_record_post_launch(conv_record, conv_weight, conv_states, valid_columns,
                                             initial_state_slots, query, key, value, stream);
        return;
    }

    if (is_fp8_row(weight.qtype)) {
        const Fp8GdnShape shape        = fp8_gdn_shape(weight.qtype, weight.k);
        const std::int32_t hidden      = shape.hidden;
        const std::int32_t query_rows  = shape.query;
        const std::int32_t key_rows    = shape.key;
        const std::int32_t value_rows  = shape.value;
        const std::int32_t z_rows      = shape.z;
        const std::int32_t channels    = query_rows + key_rows + value_rows;
        const std::int32_t parent_rows = channels + z_rows;
        const ConvGeometry geometry    = require_record_input(x, hidden);
        detail::validate_fp8_weight(weight, "fp8 gdn_input_proj_conv_record");
        if (weight.n != parent_rows || weight.k != hidden) {
            throw std::invalid_argument("fp8 gdn_input_proj_conv_record: unsupported weight shape");
        }
        require_record_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                                channels, geometry);
        require_conv_tensor(conv_record, channels, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "conv record");
        require_conv_tensor(query, query_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "query");
        require_conv_tensor(key, key_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "key");
        require_conv_tensor(value, value_rows, geometry.width, geometry.batch,
                            "gdn_input_proj_conv_record", "value");
        require_conv_tensor(z, z_rows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                            "z");
        require_record_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                                  conv_record, query, key, value, z, workspace);
        const std::array<const Tensor*, 10> tensors{
            &x,           &conv_weight, &conv_states, &valid_columns, &initial_state_slots,
            &conv_record, &query,       &key,         &value,         &z};
        require_parent_nonoverlap(weight, tensors, workspace, "fp8 gdn_input_proj_conv_record");
        detail::fp8_gdn_record_dispatch(tree_rows, x, weight, conv_weight, conv_states,
                                        valid_columns, initial_state_slots, conv_record, query, key,
                                        value, z, policy, workspace, stream, lora);
        return;
    }

    constexpr std::int32_t kHidden    = 2048;
    constexpr std::int32_t kQueryRows = 2048;
    constexpr std::int32_t kKeyRows   = 2048;
    constexpr std::int32_t kValueRows = 4096;
    constexpr std::int32_t kZRows     = 4096;
    constexpr std::int32_t kChannels  = kQueryRows + kKeyRows + kValueRows;
    const ConvGeometry geometry       = require_record_input(x, kHidden);
    require_q8_rowsplit(weight, kChannels + kZRows, "query/key/value/z weight");
    require_record_operands(conv_weight, conv_states, valid_columns, initial_state_slots, kChannels,
                            geometry);
    require_conv_tensor(conv_record, kChannels, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "conv record");
    require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "query");
    require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                        "key");
    require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "value");
    require_conv_tensor(z, kZRows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                        "z");
    require_record_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                              conv_record, query, key, value, z, workspace);

    if (tree_rows != nullptr) {
        // The projection materialized into the record, then each column's window over its
        // ancestors, as for the NVFP4 parent.
        auto scope         = workspace.scope();
        Tensor x_flat      = flatten_columns(x, x.ne[0], geometry);
        Tensor record_flat = flatten_columns(conv_record, conv_record.ne[0], geometry);
        Tensor z_flat      = flatten_columns(z, z.ne[0], geometry);
        gdn_input_proj(x_flat, weight, record_flat, z_flat, policy, workspace, stream, LinearRoutes::Exact, lora);
        detail::gdn_projected_conv_record_tree_launch(conv_record, conv_weight, conv_states,
                                                      valid_columns, initial_state_slots,
                                                      *tree_rows, query, key, value, stream);
        return;
    }
    if (geometry.batch > 1 || geometry.width > 16 || column_invariant(policy) || lora != nullptr) {
        compose_record(x, conv_weight, conv_states, valid_columns, initial_state_slots, conv_record,
                       query, key, value, z, geometry, workspace, stream,
                       [&](const Tensor& x_flat, Tensor& record_flat, Tensor& z_flat) {
                           gdn_input_proj(x_flat, weight, record_flat, z_flat, policy, workspace,
                                          stream, LinearRoutes::Exact, lora);
                       });
        return;
    }
    const detail::Q8GdnInputConvPlan plan = resolve_q8_conv_plan(geometry.width, geometry.batch);
    if (plan.schedule != detail::Q8GdnInputConvScheduleId::SplitKMmaFused) {
        throw std::logic_error("Q8 ReplaySSM record domain selected a non-record schedule");
    }
    detail::q8_gdn_input_splitk_conv_record_launch(x, weight, conv_weight, conv_states,
                                                   valid_columns, initial_state_slots, conv_record,
                                                   query, key, value, z, stream);
}

} // namespace

void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, cudaStream_t stream) {
    gdn_input_proj(x, qk_weight, value_z_weight, qkv, z, LinearPolicy::A16Only, stream);
}

void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, LinearPolicy policy, cudaStream_t stream, const LoraAddend* lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("gdn_input_proj: invalid compute policy");
    }
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQkRows     = 4096;
    constexpr std::int32_t kValueRows  = 6144;
    constexpr std::int32_t kZRows      = 6144;
    constexpr std::int32_t kQkvRows    = kQkRows + kValueRows;
    constexpr std::int32_t kParentRows = kValueRows + kZRows;
    const std::int32_t cols            = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("gdn_input_proj: T must be positive"); }
    require_matrix(x, kHidden, cols, "x");
    require_matrix(qkv, kQkvRows, cols, "qkv");
    require_matrix(z, kZRows, cols, "z");
    require_rowsplit(qk_weight, QType::Q4_G64_FP16, kQkRows, "qk weight");
    require_rowsplit(value_z_weight, QType::Q5_G64_FP16, kParentRows, "value/z weight");
    require_two_parent_lora(lora, cols);

    detail::q4_q5_gdn_input_dispatch(x, qk_weight, value_z_weight, qkv, z, stream,
                                     column_invariant(policy), lora);
}

bool gdn_input_proj_lora_supported(QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows) noexcept {
    return (parent_rows == 16384 && input_rows == 5120 && (parent_qtype == QType::NVFP4 || is_fp8_row(parent_qtype))) ||
           (parent_rows == 12288 && input_rows == 2048 && parent_qtype == QType::Q8_G32_FP16);
}

bool gdn_input_proj_column_invariant_route(QType parent_qtype, std::int32_t parent_rows,
                                           std::int32_t input_rows) noexcept {
    if (parent_qtype == QType::Q8_G32_FP16) { return !(parent_rows == 16384 && input_rows == 2560); }
    // MXFP8's one route is column-invariant at every width.
    return parent_qtype == QType::NVFP4 || is_fp8_row(parent_qtype) ||
           parent_qtype == QType::FP8_E4M3FN_G32_E8M0;
}

std::size_t gdn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                                    std::int32_t input_rows, LinearPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens, LinearRoutes routes) {
    validate_policy(policy, parent_qtype);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gdn_input_proj workspace: invalid token interval");
    }
    if (parent_qtype == QType::NVFP4) {
        if (parent_rows != detail::Nvfp4N16384K5120::kOutputRows ||
            input_rows != detail::Nvfp4N16384K5120::kInputRows) {
            throw std::invalid_argument("gdn_input_proj workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_gdn_input_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    }
    if (is_fp8_row(parent_qtype)) {
        if (!fp8_gdn_profile(parent_qtype, parent_rows, input_rows)) {
            throw std::invalid_argument("gdn_input_proj workspace: unsupported FP8 profile");
        }
        return detail::fp8_gdn_input_workspace_capacity_bytes(parent_qtype, policy, input_rows, min_tokens,
                                                              max_tokens);
    }
    if (parent_qtype == QType::FP8_E4M3FN_G32_E8M0 && parent_rows == 16384 && input_rows == 2560) {
        // The exact route needs none; the f16-accumulate route (the query takes no route flags) its
        // encoded activation.
        return column_invariant(policy) ? 0 : detail::mxfp8_gdn_input_workspace_capacity_bytes(max_tokens);
    }
    if (parent_qtype == QType::Q8_G32_FP16 && parent_rows == 16384 && input_rows == 2560) {
        // The exact routes and the column-by-column one need none.
        return 0;
    }
    if ((parent_qtype == QType::Q8_G32_FP16 || parent_qtype == QType::BF16) && parent_rows == 18432 && input_rows == 3072) {
        // Mistral 5's GDP parent: linear's routes need none but q8-dual-int8's encoded activations.
        return parent_qtype == QType::Q8_G32_FP16 && !column_invariant(policy) && detail::q8_dual_int8_limbs(routes) == 2
                   ? detail::q8_dual_int8_workspace_bytes(parent_rows, input_rows, input_rows, max_tokens, routes)
                   : 0;
    }
    if (parent_qtype == QType::Q8_G32_FP16 && parent_rows == 12288 && input_rows == 2048) {
        (void)detail::q8_gdn_input_resolve_plan(
            {input_rows, 8192, 4096, parent_rows, input_rows, min_tokens}, column_invariant(policy));
        (void)detail::q8_gdn_input_resolve_plan(
            {input_rows, 8192, 4096, parent_rows, input_rows, max_tokens}, column_invariant(policy));
        // q8-dual-int8 / a8-activations: the encoded activations.
        return column_invariant(policy)
                   ? 0
                   : detail::q8_dual_int8_workspace_bytes(parent_rows, input_rows, input_rows, max_tokens, routes);
    }
    throw std::invalid_argument("gdn_input_proj workspace: unsupported parent profile");
}

void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes,
                    const LoraAddend* lora) {
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("gdn_input_proj: unsupported route set");
    }
    dispatch_single_parent(x, query_key_value_z_weight, qkv, z, policy, routes, &workspace, stream, lora);
}

void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    cudaStream_t stream, LinearRoutes routes) {
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("gdn_input_proj: unsupported route set");
    }
    dispatch_single_parent(x, query_key_value_z_weight, qkv, z, LinearPolicy::A16Only, routes, nullptr,
                           stream);
}

bool gdn_input_proj_lora_rounded_supported(QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows,
                                           LinearRoutes routes, std::int32_t lora_rank) noexcept {
    return valid_linear_routes(routes) && parent_qtype == QType::Q8_G32_FP16 && parent_rows == 12288 &&
           input_rows == 2048 && lora_rank > 0 && lora_rank <= kLoraRoundedMaxRank &&
           detail::q8_dual_int8_lora_rounded_admits(parent_rows, input_rows, input_rows, detail::q8_dual_int8_limbs(routes));
}

void gdn_input_proj_lora_rounded(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                                 WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes,
                                 const LoraAddend& lora) {
    const Weight& weight = query_key_value_z_weight;
    if (!gdn_input_proj_lora_rounded_supported(weight.qtype, weight.n, weight.k, routes, lora.rank)) {
        throw std::invalid_argument(
            "gdn_input_proj_lora_rounded: the parent, routes and rank take no term after the rounding");
    }
    const std::int32_t cols = x.ne[1];
    require_matrix(x, 2048, cols, "x");
    require_matrix(qkv, 8192, cols, "qkv");
    require_matrix(z, 4096, cols, "z");
    require_single_parent_nonoverlap(x, qkv, z);
    require_q8_rowsplit(weight, 12288, "query/key/value/z weight");
    validate_lora_addend(lora, weight.n, cols);
    detail::q8_dual_int8_gdn_input(x, weight, qkv, z, detail::q8_dual_int8_limbs(routes), workspace, stream, &lora);
}

bool gdn_input_proj_conv_prefill_supported(QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows,
                                           std::int32_t tokens, LinearRoutes routes) noexcept {
    return parent_qtype == QType::Q8_G32_FP16 && detail::q8_gdn_conv_prefill_admits(parent_rows, input_rows, input_rows,
                                                                                    tokens, routes);
}

std::size_t gdn_input_proj_conv_prefill_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                                                 std::int32_t input_rows, std::int32_t max_tokens,
                                                                 LinearRoutes routes) {
    if (!gdn_input_proj_conv_prefill_supported(parent_qtype, parent_rows, input_rows, max_tokens, routes)) {
        throw std::invalid_argument("gdn_input_proj_conv_prefill: the problem is not admitted");
    }
    return detail::q8_gdn_conv_prefill_workspace_bytes(parent_rows, input_rows, input_rows, max_tokens, routes);
}

bool gdn_input_proj_conv_prefill_lora_supported(QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows,
                                                std::int32_t tokens, LinearRoutes routes,
                                                std::int32_t lora_rank) noexcept {
    return gdn_input_proj_conv_prefill_supported(parent_qtype, parent_rows, input_rows, tokens, routes) &&
           detail::q8_dual_int8_limbs(routes) == 2 && lora_rank > 0 && lora_rank <= kLoraRoundedMaxRank;
}

void gdn_input_proj_conv_prefill(const Tensor& x, const Weight& query_key_value_z_weight, const Tensor& conv_weight,
                                 const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& query, Tensor& key,
                                 Tensor& value, Tensor& z, LinearRoutes routes, WorkspaceArena& workspace,
                                 cudaStream_t stream, const LoraAddend* lora) {
    constexpr std::int32_t kHidden = 2048, kChannels = 8192, kZRows = 4096;
    const std::int32_t cols = x.ne[1];
    if (!valid_linear_routes(routes) ||
        !gdn_input_proj_conv_prefill_supported(query_key_value_z_weight.qtype, query_key_value_z_weight.n,
                                               query_key_value_z_weight.k, cols, routes)) {
        throw std::invalid_argument("gdn_input_proj_conv_prefill: the problem is not admitted");
    }
    const bool adapted = lora != nullptr && lora->present();
    if (adapted) {
        if (!gdn_input_proj_conv_prefill_lora_supported(query_key_value_z_weight.qtype, query_key_value_z_weight.n,
                                                        query_key_value_z_weight.k, cols, routes, lora->rank)) {
            throw std::invalid_argument(
                "gdn_input_proj_conv_prefill: a LoRA term takes q8-dual-int8's two limbs and a narrow adapter");
        }
        validate_lora_addend(*lora, query_key_value_z_weight.n, cols);
    }
    require_q8_rowsplit(query_key_value_z_weight, kChannels + kZRows, "query/key/value/z weight");
    require_matrix(x, kHidden, cols, "x");
    require_matrix(query, 2048, cols, "query");
    require_matrix(key, 2048, cols, "key");
    require_matrix(value, 4096, cols, "value");
    require_matrix(z, kZRows, cols, "z");
    const auto state_ok = [](const Tensor& t) {
        return t.dtype == DType::BF16 && t.ne[0] == kChannels && t.ne[1] == 3 && t.ne[2] == 1 && t.ne[3] == 1 &&
               t.is_contiguous() && aligned_to(t.data, 4);
    };
    if (!state_ok(conv_state_in) || !state_ok(conv_state_out) || conv_weight.dtype != DType::BF16 ||
        conv_weight.ne[0] != kChannels || conv_weight.ne[1] != 4 || !conv_weight.is_contiguous() ||
        !aligned_to(conv_weight.data, 4)) {
        throw std::invalid_argument("gdn_input_proj_conv_prefill: invalid convolution weight or state");
    }
    if (conv_state_in.data != conv_state_out.data && overlaps(conv_state_in, conv_state_out)) {
        throw std::invalid_argument("gdn_input_proj_conv_prefill: the states are disjoint or the same storage");
    }
    const std::array<const Tensor*, 4> outputs{&query, &key, &value, &z};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (const Tensor* other : std::initializer_list<const Tensor*>{&x, &conv_weight, &conv_state_in, &conv_state_out}) {
            if (overlaps(*outputs[i], *other)) {
                throw std::invalid_argument("gdn_input_proj_conv_prefill: operands and outputs must not overlap");
            }
        }
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            if (overlaps(*outputs[i], *outputs[j])) {
                throw std::invalid_argument("gdn_input_proj_conv_prefill: the outputs must not overlap");
            }
        }
    }
    detail::q8_gdn_conv_prefill(x, query_key_value_z_weight, conv_weight, conv_state_in, conv_state_out, query, key, value,
                                z, routes, workspace, stream, adapted ? lora : nullptr);
}

std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width) {
    return gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        query_rows, key_rows, value_rows, LinearPolicy::A16Only, batch_size, min_width, max_width);
}

std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width, bool lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot workspace: invalid compute policy");
    }
    const bool q4_q5 = query_rows == 2048 && key_rows == 2048 && value_rows == 6144;
    const bool q8    = query_rows == 2048 && key_rows == 2048 && value_rows == 4096;
    if (!q4_q5 && !q8) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot workspace: unregistered shape");
    }
    require_snapshot_capacity_domain(batch_size, min_width, max_width);
    const std::int32_t channels = query_rows + key_rows + value_rows;
    if (column_invariant(policy) || (q8 && lora)) {
        // Every width composes the invariant projection (no workspace; the Q8 parent's term takes its column-invariant
        // route at every policy) and the convolution.
        if (q4_q5) {
            (void)resolve_q4_q5_conv_plan(min_width, batch_size, true);
            (void)resolve_q4_q5_conv_plan(max_width, batch_size, true);
        } else {
            (void)resolve_q8_conv_plan(min_width, batch_size, true);
            (void)resolve_q8_conv_plan(max_width, batch_size, true);
        }
        return composed_snapshot_capacity(channels, batch_size * max_width, 0);
    }
    if (batch_size > 1) {
        if (q4_q5) {
            (void)resolve_q4_q5_conv_plan(min_width, batch_size);
            (void)resolve_q4_q5_conv_plan(max_width, batch_size);
        } else {
            (void)resolve_q8_conv_plan(min_width, batch_size);
            (void)resolve_q8_conv_plan(max_width, batch_size);
        }
        return composed_snapshot_capacity(channels, batch_size * max_width, 0);
    }

    std::int32_t largest_materialized_width = 0;
    if (q4_q5) {
        (void)resolve_q4_q5_conv_plan(min_width, 1);
        (void)resolve_q4_q5_conv_plan(max_width, 1);
        // A term materializes at every width.
        if (max_width >= 7 || lora) {
            largest_materialized_width = max_width;
        } else if (min_width <= 4 && max_width >= 4) {
            largest_materialized_width = 4;
        }
    } else {
        (void)resolve_q8_conv_plan(min_width, 1);
        (void)resolve_q8_conv_plan(max_width, 1);
        if (max_width >= 17) { largest_materialized_width = max_width; }
    }
    if (largest_materialized_width == 0) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate_projected_workspace(layout, channels, largest_materialized_width);
    return layout.peak_bytes(1);
}

std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width, bool lora) {
    validate_policy(policy, parent_qtype);
    require_snapshot_capacity_domain(batch_size, min_width, max_width);
    if (lora && !gdn_input_proj_lora_supported(parent_qtype, parent_rows, input_rows)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot workspace: this parent takes no LoRA term");
    }
    if (fp8_gdn_profile(parent_qtype, parent_rows, input_rows)) {
        return detail::fp8_gdn_snapshot_workspace_capacity_bytes(parent_qtype, policy, input_rows, batch_size,
                                                                 min_width, max_width, lora);
    }
    if (parent_qtype != QType::NVFP4 || parent_rows != detail::Nvfp4N16384K5120::kOutputRows ||
        input_rows != detail::Nvfp4N16384K5120::kInputRows) {
        throw std::invalid_argument(
            "gdn_input_proj_conv_snapshot workspace: unsupported single-parent profile");
    }
    if (batch_size == 1 && !column_invariant(policy)) {
        return detail::nvfp4_gdn_snapshot_workspace_capacity_bytes(policy, min_width, max_width, lora);
    }

    (void)detail::nvfp4_gdn_conv_resolve_plan(policy, min_width, batch_size);
    (void)detail::nvfp4_gdn_conv_resolve_plan(policy, max_width, batch_size);

    constexpr std::int32_t kChannels       = 10240;
    const std::int32_t aggregate_columns   = batch_size * max_width;
    const std::size_t projection_workspace = gdn_input_proj_workspace_capacity_bytes(
        parent_qtype, parent_rows, input_rows, policy, batch_size * min_width, aggregate_columns);
    return composed_snapshot_capacity(kChannels, aggregate_columns, projection_workspace);
}

std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width) {
    return gdn_input_proj_conv_record_workspace_capacity_bytes(
        query_rows, key_rows, value_rows, LinearPolicy::A16Only, batch_size, min_width, max_width);
}

std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width, bool lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("gdn_input_proj_conv_record workspace: invalid compute policy");
    }
    const bool q4_q5 = query_rows == 2048 && key_rows == 2048 && value_rows == 6144;
    const bool q8    = query_rows == 2048 && key_rows == 2048 && value_rows == 4096;
    if (!q4_q5 && !q8) {
        throw std::invalid_argument("gdn_input_proj_conv_record workspace: unregistered shape");
    }
    require_record_capacity_domain(batch_size, min_width, max_width);
    if (q4_q5) {
        // The materialized projection (every width with a term) writes directly to the caller's conv_record.
        (void)resolve_q4_q5_conv_plan(min_width, batch_size, column_invariant(policy));
        (void)resolve_q4_q5_conv_plan(max_width, batch_size, column_invariant(policy));
    } else if (column_invariant(policy) || lora) {
        // A term composes the projection into the caller's record (no workspace), as the column-invariant policy.
        (void)resolve_q8_conv_plan(min_width, batch_size, true);
        (void)resolve_q8_conv_plan(max_width, batch_size, true);
    } else {
        (void)resolve_q8_conv_plan(min_width, batch_size);
        (void)resolve_q8_conv_plan(max_width, batch_size);
    }
    return 0;
}

std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width, bool lora) {
    validate_policy(policy, parent_qtype);
    require_record_capacity_domain(batch_size, min_width, max_width);
    if (lora && !gdn_input_proj_lora_supported(parent_qtype, parent_rows, input_rows)) {
        throw std::invalid_argument("gdn_input_proj_conv_record workspace: this parent takes no LoRA term");
    }
    if (fp8_gdn_profile(parent_qtype, parent_rows, input_rows)) {
        return detail::fp8_gdn_record_workspace_capacity_bytes(parent_qtype, policy, input_rows, batch_size,
                                                               min_width, max_width, lora);
    }
    if (parent_qtype != QType::NVFP4 || parent_rows != detail::Nvfp4N16384K5120::kOutputRows ||
        input_rows != detail::Nvfp4N16384K5120::kInputRows) {
        throw std::invalid_argument(
            "gdn_input_proj_conv_record workspace: unsupported single-parent profile");
    }
    const detail::Nvfp4GdnConvPlan minimum_plan =
        detail::nvfp4_gdn_conv_resolve_plan(policy, min_width, batch_size);
    const detail::Nvfp4GdnConvPlan maximum_plan =
        detail::nvfp4_gdn_conv_resolve_plan(policy, max_width, batch_size);
    if (batch_size == 1) {
        if (minimum_plan.schedule == detail::Nvfp4GdnConvScheduleId::DecodeFusedA16) {
            throw std::logic_error("ReplaySSM record planner admitted NVFP4 decode");
        }
        // A term materializes every width into the caller's record: the projection's workspace alone.
        if (lora) { return detail::nvfp4_gdn_input_workspace_capacity_bytes(policy, min_width, max_width); }
        if (maximum_plan.schedule == detail::Nvfp4GdnConvScheduleId::SmallTFusedA16) { return 0; }
        // Below the fused A16 kernel's widths only A8Only materializes (nvfp4_gdn_conv_resolve_plan).
        return detail::nvfp4_gdn_input_workspace_capacity_bytes(
            policy, a8_only(policy) ? min_width : std::max(min_width, 4), max_width);
    }
    return detail::nvfp4_gdn_input_workspace_capacity_bytes(policy, batch_size * min_width,
                                                            batch_size * max_width);
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& qk_weight,
                                  const Weight& value_z_weight, const Tensor& conv_weight,
                                  Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream) {
    gdn_input_proj_conv_snapshot(x, qk_weight, value_z_weight, conv_weight, conv_states,
                                 valid_columns, initial_state_slots, snapshot_base_slots, query,
                                 key, value, z, LinearPolicy::A16Only, ws, stream);
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& qk_weight,
                                  const Weight& value_z_weight, const Tensor& conv_weight,
                                  Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearPolicy policy, WorkspaceArena& ws,
                                  cudaStream_t stream, const LoraAddend* lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot: invalid compute policy");
    }
    require_two_parent_lora(lora, x.ne[1] * x.ne[2]);
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQueryRows  = 2048;
    constexpr std::int32_t kKeyRows    = 2048;
    constexpr std::int32_t kValueRows  = 6144;
    constexpr std::int32_t kZRows      = 6144;
    constexpr std::int32_t kChannels   = kQueryRows + kKeyRows + kValueRows;
    constexpr std::int32_t kParentRows = kValueRows + kZRows;
    const ConvGeometry geometry        = require_snapshot_input(x, kHidden);
    require_rowsplit(qk_weight, QType::Q4_G64_FP16, kQueryRows + kKeyRows, "qk weight");
    require_rowsplit(value_z_weight, QType::Q5_G64_FP16, kParentRows, "value/z weight");
    require_snapshot_operands(conv_weight, conv_states, valid_columns, initial_state_slots,
                              snapshot_base_slots, kChannels, geometry);
    require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "query");
    require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "key");
    require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_snapshot", "value");
    require_conv_tensor(z, kZRows, geometry.width, geometry.batch, "gdn_input_proj_conv_snapshot",
                        "z");
    const std::array<const Tensor*, 10> operands{&x,     &conv_weight, &conv_states, &valid_columns, &initial_state_slots,
                                                 &snapshot_base_slots, &query, &key, &value, &z};
    require_snapshot_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots, snapshot_base_slots,
                                query, key, value, z, ws);
    require_parent_nonoverlap(qk_weight, operands, ws, "gdn_input_proj_conv_snapshot");
    require_parent_nonoverlap(value_z_weight, operands, ws, "gdn_input_proj_conv_snapshot");

    // Batched rows and the column-invariant policy compose the projection and the convolution, so
    // a column reads the same BF16 projection whatever the call's width or batch.
    if (geometry.batch > 1 || column_invariant(policy)) {
        compose_batched_snapshot(
            x, conv_weight, conv_states, valid_columns, initial_state_slots, snapshot_base_slots,
            query, key, value, z, kQueryRows, kKeyRows, kValueRows, geometry, ws, stream,
            [&](const Tensor& x_flat, Tensor& projected, Tensor& z_flat) {
                gdn_input_proj(x_flat, qk_weight, value_z_weight, projected, z_flat, policy,
                               stream, lora);
            });
        return;
    }

    const detail::Q4Q5GdnInputConvPlan plan =
        resolve_q4_q5_conv_plan(geometry.width, geometry.batch);
    // A term has no fused form: it materializes at every width.
    if (plan.schedule == detail::Q4Q5GdnInputConvScheduleId::ProjectionEpilogueFused && lora == nullptr) {
        detail::q4_q5_gdn_input_conv_snapshot_launch(
            x, qk_weight, value_z_weight, conv_weight, conv_states, valid_columns,
            initial_state_slots, snapshot_base_slots, query, key, value, z, stream);
        return;
    }

    auto scope                 = ws.scope();
    ProjectedWorkspace scratch = allocate_projected_workspace(ws, kChannels, geometry.width);
    // One row, a policy that is not column-invariant: the A16 routes.
    gdn_input_proj(x, qk_weight, value_z_weight, scratch.projected, z, LinearPolicy::A16Only, stream, lora);
    detail::gdn_projected_conv_snapshot_launch(scratch.projected, conv_weight, conv_states,
                                               valid_columns, initial_state_slots,
                                               snapshot_base_slots, query, key, value, stream);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& qk_weight,
                                const Weight& value_z_weight, const Tensor& conv_weight,
                                const Tensor& conv_states, const Tensor& valid_columns,
                                const Tensor& initial_state_slots, Tensor& conv_record,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                WorkspaceArena& workspace, cudaStream_t stream) {
    gdn_input_proj_conv_record(x, qk_weight, value_z_weight, conv_weight, conv_states,
                               valid_columns, initial_state_slots, conv_record, query, key, value,
                               z, LinearPolicy::A16Only, workspace, stream);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& qk_weight,
                                const Weight& value_z_weight, const Tensor& conv_weight,
                                const Tensor& conv_states, const Tensor& valid_columns,
                                const Tensor& initial_state_slots, Tensor& conv_record,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream, const LoraAddend* lora) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("gdn_input_proj_conv_record: invalid compute policy");
    }
    require_two_parent_lora(lora, x.ne[1] * x.ne[2]);
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQueryRows  = 2048;
    constexpr std::int32_t kKeyRows    = 2048;
    constexpr std::int32_t kValueRows  = 6144;
    constexpr std::int32_t kZRows      = 6144;
    constexpr std::int32_t kChannels   = kQueryRows + kKeyRows + kValueRows;
    constexpr std::int32_t kParentRows = kValueRows + kZRows;
    const ConvGeometry geometry        = require_record_input(x, kHidden);
    require_rowsplit(qk_weight, QType::Q4_G64_FP16, kQueryRows + kKeyRows, "qk weight");
    require_rowsplit(value_z_weight, QType::Q5_G64_FP16, kParentRows, "value/z weight");
    require_record_operands(conv_weight, conv_states, valid_columns, initial_state_slots, kChannels,
                            geometry);
    require_conv_tensor(conv_record, kChannels, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "conv record");
    require_conv_tensor(query, kQueryRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "query");
    require_conv_tensor(key, kKeyRows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                        "key");
    require_conv_tensor(value, kValueRows, geometry.width, geometry.batch,
                        "gdn_input_proj_conv_record", "value");
    require_conv_tensor(z, kZRows, geometry.width, geometry.batch, "gdn_input_proj_conv_record",
                        "z");
    require_record_nonoverlap(x, conv_weight, conv_states, valid_columns, initial_state_slots,
                              conv_record, query, key, value, z, workspace);

    const detail::Q4Q5GdnInputConvPlan plan =
        resolve_q4_q5_conv_plan(geometry.width, geometry.batch, column_invariant(policy));
    // A term has no fused form: it materializes at every width.
    if (plan.schedule == detail::Q4Q5GdnInputConvScheduleId::ProjectionEpilogueFused && lora == nullptr) {
        detail::q4_q5_gdn_input_conv_record_launch(x, qk_weight, value_z_weight, conv_weight,
                                                   conv_states, valid_columns, initial_state_slots,
                                                   conv_record, query, key, value, z, stream);
        return;
    }
    compose_record(x, conv_weight, conv_states, valid_columns, initial_state_slots, conv_record,
                   query, key, value, z, geometry, workspace, stream,
                   [&](const Tensor& x_flat, Tensor& record_flat, Tensor& z_flat) {
                       gdn_input_proj(x_flat, qk_weight, value_z_weight, record_flat, z_flat,
                                      policy, stream, lora);
                   });
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearPolicy policy, WorkspaceArena& ws,
                                  cudaStream_t stream, const LoraAddend* lora) {
    dispatch_single_parent_snapshot(x, query_key_value_z_weight, conv_weight, conv_states,
                                    valid_columns, initial_state_slots, snapshot_base_slots, query,
                                    key, value, z, policy, ws, stream, lora);
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream) {
    dispatch_single_parent_snapshot(x, query_key_value_z_weight, conv_weight, conv_states,
                                    valid_columns, initial_state_slots, snapshot_base_slots, query,
                                    key, value, z, LinearPolicy::A16Only, ws, stream);
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearRoutes routes,
                                  cudaStream_t stream) {
    static constexpr char kOperation[] = "gdn_input_proj_conv_snapshot";
    constexpr std::int32_t kHidden     = 2560;
    constexpr std::int32_t kQueryRows  = 2048;
    constexpr std::int32_t kKeyRows    = 2048;
    constexpr std::int32_t kValueRows  = 6144;
    constexpr std::int32_t kZRows      = 6144;
    constexpr std::int32_t kChannels   = kQueryRows + kKeyRows + kValueRows;
    constexpr std::int32_t kMaxBatch   = 8;
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("gdn_input_proj_conv_snapshot: unsupported route set");
    }
    require_q8_parent(query_key_value_z_weight, kChannels + kZRows, kHidden, kOperation);
    const std::int32_t batch = x.ne[2];
    if (x.ne[1] != 1 || batch <= 0 || batch > kMaxBatch) {
        throw std::invalid_argument(
            "gdn_input_proj_conv_snapshot: the routes form takes W=1 and B=1..8");
    }
    require_conv_tensor(x, kHidden, 1, batch, kOperation, "x");
    const ConvGeometry geometry{1, batch, batch};
    require_snapshot_operands(conv_weight, conv_states, Tensor{}, initial_state_slots,
                              snapshot_base_slots, kChannels, geometry);
    require_conv_tensor(query, kQueryRows, 1, batch, kOperation, "query");
    require_conv_tensor(key, kKeyRows, 1, batch, kOperation, "key");
    require_conv_tensor(value, kValueRows, 1, batch, kOperation, "value");
    require_conv_tensor(z, kZRows, 1, batch, kOperation, "z");

    // Every operand and the parent are mutually disjoint, except that the two read-only selectors
    // may be the same tensor (decode publishes each window over its own initial slot).
    const std::array<const Tensor*, 9> tensors{&x,     &conv_weight, &conv_states,
                                               &initial_state_slots, &snapshot_base_slots,
                                               &query, &key,         &value, &z};
    const Weight& parent = query_key_value_z_weight;
    for (std::size_t lhs = 0; lhs < tensors.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < tensors.size(); ++rhs) {
            const bool shared_state_selectors =
                tensors[lhs] == &initial_state_slots && tensors[rhs] == &snapshot_base_slots;
            if (!shared_state_selectors && overlaps(*tensors[lhs], *tensors[rhs])) {
                throw std::invalid_argument(
                    "gdn_input_proj_conv_snapshot: tensor operands must not overlap");
            }
        }
        if (overlaps_range(*tensors[lhs], parent.payload,
                           static_cast<std::size_t>(parent.payload_bytes))) {
            throw std::invalid_argument(
                "gdn_input_proj_conv_snapshot: tensor operand overlaps parent weight");
        }
    }

    const Tensor x_columns(x.data, x.dtype, {kHidden, batch});
    detail::launch_q8_n16384_k2560_conv_snapshot(x_columns, parent, conv_weight, conv_states,
                                                 initial_state_slots, snapshot_base_slots, query,
                                                 key, value, z, routes, stream);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream, const LoraAddend* lora) {
    dispatch_single_parent_record(x, query_key_value_z_weight, conv_weight, conv_states,
                                  valid_columns, initial_state_slots, conv_record, query, key,
                                  value, z, policy, workspace, stream, nullptr, lora);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                const Tensor& tree_rows, Tensor& conv_record, Tensor& query,
                                Tensor& key, Tensor& value, Tensor& z, LinearPolicy policy,
                                WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora) {
    dispatch_single_parent_record(x, query_key_value_z_weight, conv_weight, conv_states,
                                  valid_columns, initial_state_slots, conv_record, query, key,
                                  value, z, policy, workspace, stream, &tree_rows, lora);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    dispatch_single_parent_record(x, query_key_value_z_weight, conv_weight, conv_states,
                                  valid_columns, initial_state_slots, conv_record, query, key,
                                  value, z, LinearPolicy::A16Only, workspace, stream);
}

} // namespace infernix::ops
