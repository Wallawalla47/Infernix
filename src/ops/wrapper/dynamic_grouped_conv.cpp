#include "core/weight.h"
#include "infernix/ops/dynamic_grouped_conv.h"

#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_plan.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_plan.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kGroupWidth = 16;
constexpr std::int32_t kSides      = 2;
constexpr const char* kPrepareOp   = "dynamic grouped conv prepare";
constexpr const char* kAddOp       = "linear dynamic grouped conv add";

// The registered hidden widths: Qwen3.8-27B's drafter and Qwen3.8-Flash-Next's.
// The DFlash2 drafters: Qwen3.8-27B's (5120), Qwen3.8-Flash-Next's (2560), Qwen3.5-122B-A10B's (3072),
// Inkling 2 Mini's (2304), Qwen4-35B-A3B's (2048), Muse Glimmer 1.5's (6656).
bool registered_hidden(std::int32_t hidden) {
    return hidden == 5120 || hidden == 2560 || hidden == 3072 || hidden == 2304 || hidden == 2048 || hidden == 6656;
}
std::int32_t groups(std::int32_t hidden) { return hidden / kGroupWidth; }
std::int32_t coefficient_rows(std::int32_t hidden, std::int32_t taps) { return groups(hidden) * taps * kSides; }

// The base kernel's taps: two, or four at H 3072 (Mistral 5 Nano's drafter).
std::int32_t require_taps(const Tensor& base, std::int32_t hidden, const char* op) {
    if (base.ne[1] != 2 && !(base.ne[1] == 4 && hidden == 3072)) {
        throw std::invalid_argument(std::string(op) + ": two taps, or four at H 3072");
    }
    return base.ne[1];
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::int32_t d0, std::int32_t d1,
                    std::int32_t d2, std::int32_t d3, const char* op, const char* label) {
    if (tensor.dtype != dtype || tensor.ne[0] != d0 || tensor.ne[1] != d1 || tensor.ne[2] != d2 ||
        tensor.ne[3] != d3 || !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
}

void require_kernel_projection_weight(const Weight& weight, std::int32_t hidden, std::int32_t taps) {
    const std::int32_t rows = coefficient_rows(hidden, taps);
    const std::uint64_t payload_bytes =
        static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(hidden) * sizeof(std::uint16_t);
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.payload_bytes < payload_bytes || weight.high_plane_bytes != 0 || weight.ndim != 2 ||
        weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.group_size != 0 || weight.group != 0 || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "dynamic grouped conv prepare: invalid kernel_projection_weight");
    }
}

std::uint64_t required_q8_payload_bytes(std::int32_t hidden, std::int32_t input_rows) {
    const std::uint64_t rows       = static_cast<std::uint64_t>(hidden);
    const std::uint64_t columns    = static_cast<std::uint64_t>(input_rows);
    const std::uint64_t code_bytes = rows * columns;
    const std::uint64_t groups     = columns / 32U;
    return code_bytes + rows * groups * sizeof(std::uint16_t);
}

void require_finish_projection_weight(const Weight& weight, std::int32_t hidden,
                                      std::int32_t input_rows) {
    if (!detail::dynamic_grouped_conv_add_route(hidden, input_rows, weight.qtype)) {
        throw std::invalid_argument("linear dynamic grouped conv add: no route for projection_weight's format at this "
                                    "(H, C)");
    }
    if (weight.qtype == QType::NVFP4) {
        // An NVFP4 parent where its linear shape is registered (Inkling 2 Mini's and Qwen4-35B-A3B's drafters' MLP
        // down); the NVFP4 linear checks its planes.
        if (!detail::nvfp4_parent_registered(hidden, input_rows) || weight.layout != QuantLayout::BlockScaleK16M128x4 ||
            weight.ndim != 2 || weight.n != hidden || weight.k != input_rows) {
            throw std::invalid_argument("linear dynamic grouped conv add: invalid NVFP4 projection_weight");
        }
        return;
    }
    const std::uint64_t payload_bytes = required_q8_payload_bytes(hidden, input_rows);
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.group != 32 ||
        weight.ndim != 2 || weight.n != hidden || weight.k != input_rows ||
        weight.shape[0] != hidden || weight.shape[1] != input_rows || weight.shape[2] != 1 ||
        weight.shape[3] != 1 || weight.padded_shape[0] != hidden ||
        weight.padded_shape[1] != input_rows || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1 || weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < payload_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument("linear dynamic grouped conv add: invalid projection_weight");
    }
}

struct Range {
    const void* pointer;
    std::size_t bytes;
    const char* label;
};

bool overlaps(const Range& lhs, const Range& rhs) {
    if (lhs.bytes == 0 || rhs.bytes == 0 || lhs.pointer == nullptr || rhs.pointer == nullptr) {
        return false;
    }
    const std::uintptr_t lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.pointer);
    const std::uintptr_t rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.pointer);
    if (lhs.bytes > std::numeric_limits<std::uintptr_t>::max() - lhs_begin ||
        rhs.bytes > std::numeric_limits<std::uintptr_t>::max() - rhs_begin) {
        throw std::overflow_error("dynamic grouped conv: operand range overflows");
    }
    return lhs_begin < rhs_begin + rhs.bytes && rhs_begin < lhs_begin + lhs.bytes;
}

template <std::size_t N>
void require_disjoint(const std::array<Range, N>& ranges, const char* op) {
    for (std::size_t first = 0; first < ranges.size(); ++first) {
        for (std::size_t second = first + 1; second < ranges.size(); ++second) {
            if (overlaps(ranges[first], ranges[second])) {
                throw std::invalid_argument(std::string(op) + ": " + ranges[first].label +
                                            " overlaps " + ranges[second].label);
            }
        }
    }
}

} // namespace

std::size_t rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size) {
    return detail::bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
        detail::DynamicConvPrepareChoice::Plan, hidden, min_width, max_width, min_batch_size, max_batch_size);
}

void rmsnorm_dynamic_grouped_conv_prepare(const Tensor& residual, const Tensor& norm_weight,
                                          float eps, const Tensor& base_kernel,
                                          const Weight& kernel_projection_weight, Tensor& prepared,
                                          Tensor& finish_delta, WorkspaceArena& workspace,
                                          cudaStream_t stream) {
    const std::int32_t hidden     = residual.ne[0];
    const std::int32_t batch_size = residual.ne[2];
    const std::int32_t width      = residual.ne[1];
    if (!registered_hidden(hidden)) {
        throw std::invalid_argument("dynamic grouped conv prepare: H must be 5120, 2560, 3072, 2304, 2048 or 6656");
    }
    if (width < 2 || width > 16) {
        throw std::invalid_argument("dynamic grouped conv prepare: W must be in [2,16]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "dynamic grouped conv prepare: eps must be positive and finite");
    }
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("dynamic grouped conv prepare: B must be in [1,8]");
    }
    require_tensor(residual, DType::BF16, hidden, width, batch_size, 1, kPrepareOp, "residual");
    require_tensor(norm_weight, DType::BF16, hidden, 1, 1, 1, kPrepareOp, "norm_weight");
    const std::int32_t taps = require_taps(base_kernel, hidden, kPrepareOp);
    require_tensor(base_kernel, DType::BF16, hidden, taps, kSides, 1, kPrepareOp, "base_kernel");
    require_tensor(prepared, DType::BF16, hidden, width, batch_size, 1, kPrepareOp, "prepared");
    require_tensor(finish_delta, DType::BF16, groups(hidden), taps, width, batch_size, kPrepareOp,
                   "finish_delta");
    require_kernel_projection_weight(kernel_projection_weight, hidden, taps);
    const std::size_t weight_bytes = static_cast<std::size_t>(coefficient_rows(hidden, taps)) *
                                     static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
    // A shape whose route takes no scratch has no live workspace, so the caller's arena may hold its tensors.
    const bool scratch = detail::bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                             detail::DynamicConvPrepareChoice::Plan, hidden, width, width, batch_size, batch_size) != 0;
    require_disjoint(std::array<Range, 7>{{
                         {residual.data, residual.bytes(), "residual"},
                         {norm_weight.data, norm_weight.bytes(), "norm_weight"},
                         {base_kernel.data, base_kernel.bytes(), "base_kernel"},
                         {kernel_projection_weight.qdata, weight_bytes, "kernel_projection_weight"},
                         {prepared.data, prepared.bytes(), "prepared"},
                         {finish_delta.data, finish_delta.bytes(), "finish_delta"},
                         {workspace.base(), scratch ? workspace.capacity() : 0, "workspace"},
                     }},
                     kPrepareOp);

    detail::bf16_dynamic_grouped_conv_prepare_dispatch(detail::DynamicConvPrepareChoice::Plan, residual, norm_weight,
                                                       eps, base_kernel,
                                                       kernel_projection_weight, prepared,
                                                       finish_delta, workspace, stream);
}

bool linear_dynamic_grouped_conv_add_supported(std::int32_t hidden, std::int32_t input_rows, QType qtype) noexcept {
    return detail::dynamic_grouped_conv_add_route(hidden, input_rows, qtype);
}

std::size_t linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t input_rows, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size, QType qtype, LinearPolicy policy) {
    return detail::q8_linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        hidden, input_rows, min_width, max_width, min_batch_size, max_batch_size, qtype, policy);
}

void linear_dynamic_grouped_conv_add(const Tensor& x, const Weight& projection_weight,
                                     const Tensor& base_kernel, const Tensor& finish_delta,
                                     Tensor& residual, WorkspaceArena& workspace,
                                     cudaStream_t stream, LinearPolicy policy) {
    const std::int32_t hidden     = residual.ne[0];
    const std::int32_t input_rows = x.ne[0];
    const std::int32_t batch_size = x.ne[2];
    const std::int32_t width      = x.ne[1];
    if (width < 2 || width > 16)
        throw std::invalid_argument("linear dynamic grouped conv add: W must be in [2,16]");
    if (!detail::dynamic_grouped_conv_add_route(hidden, input_rows, QType::Q8_G32_FP16) &&
        !detail::dynamic_grouped_conv_add_route(hidden, input_rows, QType::NVFP4)) {
        throw std::invalid_argument(
            "linear dynamic grouped conv add: (H, C) must be (5120, 4096|17408), (2560, 4096|7680), "
            "(3072, 3072|4096|9216|12288), (2304, 4096|6912), (2048, 2048|6144) or (6656, 4096|19968)");
    }
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("linear dynamic grouped conv add: B must be in [1,8]");
    }
    require_tensor(x, DType::BF16, input_rows, width, batch_size, 1, kAddOp, "x");
    const std::int32_t taps = require_taps(base_kernel, hidden, kAddOp);
    require_tensor(base_kernel, DType::BF16, hidden, taps, kSides, 1, kAddOp, "base_kernel");
    require_tensor(finish_delta, DType::BF16, groups(hidden), taps, width, batch_size, kAddOp,
                   "finish_delta");
    require_tensor(residual, DType::BF16, hidden, width, batch_size, 1, kAddOp, "residual");
    require_finish_projection_weight(projection_weight, hidden, input_rows);
    if (policy != LinearPolicy::A16Only && (projection_weight.qtype != QType::NVFP4 || !allows_a4_residual(policy))) {
        throw std::invalid_argument("linear dynamic grouped conv add: a projection policy its format does not have");
    }
    // The planes' bytes: Q8 codes and an FP16 scale per 32, or NVFP4 E2M1 codes and an E4M3 scale per 16.
    const bool nvfp4 = projection_weight.qtype == QType::NVFP4;
    const std::size_t values     = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(input_rows);
    const std::size_t code_bytes = nvfp4 ? values / 2 : values;
    const std::size_t scale_bytes =
        nvfp4 ? values / 16 : static_cast<std::size_t>(hidden) * static_cast<std::size_t>(input_rows / 32) * sizeof(std::uint16_t);
    require_disjoint(std::array<Range, 7>{{
                         {x.data, x.bytes(), "x"},
                         {projection_weight.qdata, code_bytes, "projection codes"},
                         {projection_weight.scales, scale_bytes, "projection scales"},
                         {base_kernel.data, base_kernel.bytes(), "base_kernel"},
                         {finish_delta.data, finish_delta.bytes(), "finish_delta"},
                         {residual.data, residual.bytes(), "residual"},
                         {workspace.base(), workspace.capacity(), "workspace"},
                     }},
                     kAddOp);

    detail::q8_linear_dynamic_grouped_conv_add_dispatch(x, projection_weight, base_kernel,
                                                        finish_delta, residual, workspace, stream, policy);
}

} // namespace infernix::ops
