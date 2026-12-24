#include "core/weight.h"
#include "infernix/ops/sparse_moe.h"

#include "core/nvtx.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"
#include "ops/sparse_moe/sparse_moe_lora.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {
namespace {

constexpr std::int32_t kHidden         = 2048;
constexpr std::int32_t kExperts        = 256;
constexpr std::int32_t kRouterRows     = kExperts + 1;
constexpr std::int32_t kExpertRows     = 1024;
constexpr std::int32_t kIntermediate   = 512;
constexpr std::int32_t kRoutedGateRows = kExperts * kExpertRows;
constexpr std::int32_t kRoutedDownRows = kExperts * kHidden;
constexpr std::int32_t kSharedGateRows = 2 * kIntermediate;

struct AddressRange {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
    std::string name;
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

AddressRange address_range(const void* pointer, std::size_t bytes, std::string name) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument("sparse_moe: " + name + " storage must be non-empty");
    }
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("sparse_moe: " + name + " address range overflows");
    }
    return {begin, begin + bytes, std::move(name)};
}

void require_disjoint(const std::vector<AddressRange>& ranges) {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {
                throw std::invalid_argument("sparse_moe: " + ranges[i].name + " overlaps " +
                                            ranges[j].name);
            }
        }
    }
}

std::int32_t require_tensor(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != kHidden || tensor.ne[1] < 1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid ") + name);
    }
    return tensor.ne[1];
}

void require_matrix_metadata(const Weight& weight, std::int32_t n, std::int32_t k,
                             const char* name) {
    if (weight.ndim != 2 || weight.n != n || weight.k != k || weight.shape[0] != n ||
        weight.shape[1] != k || weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.padded_shape[0] != n || weight.padded_shape[1] != k || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string("sparse_moe: invalid shape for ") + name);
    }
}

void require_router(const Weight& weight, std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, kRouterRows, kHidden, "router_shared_gate");
    const std::size_t bytes = static_cast<std::size_t>(kRouterRows) * kHidden * 2;
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "sparse_moe: router_shared_gate must be aligned contiguous BF16");
    }
    ranges.push_back(address_range(weight.qdata, bytes, "router_shared_gate"));
}

struct QuantGeometry {
    std::int32_t group_size;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return {64, 32, 0};
    case QType::Q5_G64_FP16:
        return {64, 32, 8};
    case QType::Q6_G64_FP16:
        return {64, 32, 16};
    case QType::Q8_G32_FP16:
        return {32, 32, 0};
    default:
        throw std::invalid_argument("sparse_moe: unsupported quantized weight format");
    }
}

void require_quantized(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const QuantGeometry geometry       = quant_geometry(weight.qtype);
    const std::size_t groups           = static_cast<std::size_t>(n) * k / geometry.group_size;
    const std::size_t code_bytes       = groups * geometry.code_bytes_per_group;
    const std::size_t high_bytes       = groups * geometry.high_bytes_per_group;
    const std::size_t scale_bytes      = groups * 2;
    const std::size_t required_payload = code_bytes + high_bytes + scale_bytes;
    if (weight.layout != QuantLayout::RowSplit || weight.scale_dtype != DType::FP16 ||
        weight.group_size != static_cast<std::uint32_t>(geometry.group_size) ||
        weight.group != geometry.group_size || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.payload_bytes < required_payload ||
        weight.high_plane_bytes < high_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid row-split ") + name);
    }
    if ((high_bytes == 0 && weight.qhigh != nullptr) ||
        (high_bytes != 0 && (weight.qhigh == nullptr || !aligned_to(weight.qhigh, 16)))) {
        throw std::invalid_argument(std::string("sparse_moe: invalid high plane for ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    if (high_bytes != 0) {
        ranges.push_back(address_range(weight.qhigh, high_bytes, std::string(name) + " high"));
    }
    ranges.push_back(address_range(weight.scales, scale_bytes, std::string(name) + " scales"));
}

void validate_weights(const SparseMoeWeights& weights, std::vector<AddressRange>& ranges) {
    require_router(weights.router_shared_gate, ranges);
    if (weights.routed_gate_up.qtype != QType::Q4_G64_FP16 &&
        weights.routed_gate_up.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_gate_up must be Q4 or Q8");
    }
    if (weights.routed_down.qtype != QType::Q5_G64_FP16 &&
        weights.routed_down.qtype != QType::Q6_G64_FP16 &&
        weights.routed_down.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_down must be Q5, Q6, or Q8");
    }
    if (weights.shared_gate_up.qtype != QType::Q8_G32_FP16 ||
        weights.shared_down.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: shared weights must be Q8");
    }
    require_quantized(weights.routed_gate_up, kRoutedGateRows, kHidden, "routed_gate_up", ranges);
    require_quantized(weights.routed_down, kRoutedDownRows, kIntermediate, "routed_down", ranges);
    require_quantized(weights.shared_gate_up, kSharedGateRows, kHidden, "shared_gate_up", ranges);
    require_quantized(weights.shared_down, kHidden, kIntermediate, "shared_down", ranges);
}

} // namespace

std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    return sparse_moe_workspace_capacity_bytes(routed_gate_up, routed_down, LinearPolicy::A16Only,
                                               min_tokens, max_tokens);
}

std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                LinearPolicy policy, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("sparse_moe workspace: invalid compute policy");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_moe workspace: invalid token interval");
    }
    (void)detail::resolve_sparse_moe_decode_plan(routed_gate_up, routed_down);
    if (column_invariant(policy)) {
        // T=1 runs decode; wider calls run small-T slices of at most kSparseMoeSmallTMax tokens
        // (a one-token remainder runs decode).
        std::size_t required = detail::sparse_moe_decode_workspace_bytes();
        if (max_tokens >= detail::kSparseMoeSmallTMin) {
            const std::int32_t widest = std::min(max_tokens, detail::kSparseMoeSmallTMax);
            (void)detail::resolve_sparse_moe_small_t_plan(widest, routed_gate_up, routed_down, true);
            required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(widest));
        }
        return required;
    }

    const bool q8_profile =
        routed_gate_up == QType::Q8_G32_FP16 && routed_down == QType::Q8_G32_FP16;
    const std::int32_t prefill_first =
        q8_profile ? detail::kSparseMoePrefillQ8Q8Min
                   : (routed_down == QType::Q5_G64_FP16 ? detail::kSparseMoePrefillQ4Q5Min
                                                        : detail::kSparseMoePrefillQ4Q6Min);

    std::size_t required = 0;
    if (min_tokens == 1) { required = detail::sparse_moe_decode_workspace_bytes(); }

    const std::int32_t small_first = std::max(min_tokens, detail::kSparseMoeSmallTMin);
    const std::int32_t small_last =
        std::min({max_tokens, detail::kSparseMoeSmallTMax, prefill_first - 1});
    if (small_first <= small_last) {
        required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(small_last));
    }

    const std::int32_t prefill_interval_first = std::max(min_tokens, prefill_first);
    if (prefill_interval_first <= max_tokens) {
        required =
            std::max(required, detail::sparse_moe_prefill_workspace_bytes(max_tokens, q8_profile));
    }
    return required;
}

std::size_t sparse_moe_workspace_capacity_bytes(const SparseMoeWeights& weights, std::int32_t min_tokens, std::int32_t max_tokens) {
    const std::size_t base =
        sparse_moe_workspace_capacity_bytes(weights.routed_gate_up.qtype, weights.routed_down.qtype, weights.policy, min_tokens, max_tokens);
    if (!weights.lora.any()) { return base; }
    const bool q8 = weights.routed_gate_up.qtype == QType::Q8_G32_FP16;
    std::size_t own = detail::sparse_moe_lora_workspace_bytes(weights.lora, std::min(max_tokens, detail::kSparseMoeSmallTMax), false, q8);
    if (!column_invariant(weights.policy) && detail::sparse_moe_uses_prefill(max_tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype)) {
        own = std::max(own, detail::sparse_moe_lora_workspace_bytes(weights.lora, std::min(max_tokens, detail::kSparseMoePrefillSliceMax), true, q8));
    }
    return base + own;
}

bool sparse_moe_geometry(const SparseMoeWeights& weights) noexcept {
    return weights.router_shared_gate.n == kRouterRows && weights.router_shared_gate.k == kHidden &&
           weights.routed_gate_up.n == kRoutedGateRows && weights.routed_gate_up.k == kHidden &&
           weights.routed_down.n == kRoutedDownRows && weights.routed_down.k == kIntermediate &&
           weights.shared_gate_up.n == kSharedGateRows && weights.shared_gate_up.k == kHidden &&
           weights.shared_down.n == kHidden && weights.shared_down.k == kIntermediate;
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, DeviceExecutionView execution) {
    sparse_moe(x, weights, epilogue, destination, SparseMoeHints{}, workspace, execution);
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                DeviceExecutionView execution) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("sparse_moe: physical SM count must be positive");
    }
    const cudaStream_t stream = execution.stream;
    if (epilogue != SparseMoeEpilogue::AddResidual) {
        throw std::invalid_argument("sparse_moe: unsupported epilogue");
    }
    const std::int32_t tokens = require_tensor(x, "x");
    if (require_tensor(destination, "destination") != tokens) {
        throw std::invalid_argument("sparse_moe: x and destination token counts must match");
    }

    std::vector<AddressRange> ranges;
    ranges.reserve(16);
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    ranges.push_back(address_range(destination.data, destination.bytes(), "destination"));
    validate_weights(weights, ranges);
    if (!valid_linear_policy(weights.policy)) {
        throw std::invalid_argument("sparse_moe: invalid compute policy");
    }

    // An adapter's planes stand behind the route's own workspace; its products run between the route's kernels.
    const MoeLoraTerms& lora = weights.lora;
    const auto adapter = [&](const MoeLoraTerms& terms, std::int32_t count, bool grouped) -> std::optional<detail::SparseMoeLoraCall> {
        if (!terms.any()) { return std::nullopt; }
        return detail::SparseMoeLoraCall(terms, detail::allocate_sparse_moe_lora_workspace(workspace, terms, count, grouped, weights.routed_gate_up.qtype == QType::Q8_G32_FP16),
                                         count, stream);
    };

    if (column_invariant(weights.policy)) {
        // The request-invariant exact route: decode for one token, small-T slices of at most
        // kSparseMoeSmallTMax tokens otherwise (a one-token remainder runs decode). Per token the
        // two routes compute the same router reduction and the same expert arithmetic.
        const std::size_t required = sparse_moe_workspace_capacity_bytes(weights, tokens, tokens);
        if (workspace.base() == nullptr || workspace.capacity() < required ||
            workspace.used() > workspace.capacity() - required) {
            throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
        }
        ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
        require_disjoint(ranges);
        nvtx::ScopedRange moe_range(tokens == 1 ? nvtx::Name::SparseMoeDecode
                                                : nvtx::Name::SparseMoeSmallT,
                                    nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
        for (std::int32_t offset = 0; offset < tokens;) {
            const std::int32_t count = detail::sparse_moe_lora_slice_columns(lora, offset, tokens, detail::kSparseMoeSmallTMax);
            const Tensor x_slice     = x.slice(1, offset, count);
            Tensor destination_slice = destination.slice(1, offset, count);
            auto scope               = workspace.scope();
            if (count == 1) {
                const detail::SparseMoeDecodePlan plan = detail::resolve_sparse_moe_decode_plan(
                    weights.routed_gate_up.qtype, weights.routed_down.qtype, hints);
                const detail::SparseMoeDecodeWorkspace views =
                    detail::allocate_sparse_moe_decode_workspace(workspace);
                const auto adapted = adapter(detail::sparse_moe_lora_slice(lora, offset, count), count, false);
                detail::sparse_moe_decode_launch(x_slice, weights, destination_slice, plan, views,
                                                 stream, adapted ? &*adapted : nullptr);
            } else {
                const detail::SparseMoeSmallTPlan plan = detail::resolve_sparse_moe_small_t_plan(
                    count, weights.routed_gate_up.qtype, weights.routed_down.qtype, true, hints);
                const detail::SparseMoeSmallTWorkspace views =
                    detail::allocate_sparse_moe_small_t_workspace(workspace, count);
                const auto adapted = adapter(detail::sparse_moe_lora_slice(lora, offset, count), count, false);
                detail::sparse_moe_small_t_launch(x_slice, weights, destination_slice, plan, views,
                                                  stream, adapted ? &*adapted : nullptr);
            }
            offset += count;
        }
        return;
    }

    const bool use_small_t = detail::sparse_moe_uses_small_t(tokens);
    const bool use_prefill = detail::sparse_moe_uses_prefill(tokens, weights.routed_gate_up.qtype,
                                                             weights.routed_down.qtype);
    nvtx::ScopedRange moe_range(use_prefill   ? nvtx::Name::SparseMoePrefill
                                : use_small_t ? nvtx::Name::SparseMoeSmallT
                                              : nvtx::Name::SparseMoeDecode,
                                nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
    std::size_t required = 0;
    if (use_prefill) {
        required = detail::resolve_sparse_moe_prefill_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype)
                       .workspace_bytes;
    } else if (use_small_t) {
        required = detail::resolve_sparse_moe_small_t_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype)
                       .workspace_bytes;
    } else {
        required = detail::resolve_sparse_moe_decode_plan(weights.routed_gate_up.qtype,
                                                          weights.routed_down.qtype)
                       .workspace_bytes;
    }
    if (lora.any()) { required = sparse_moe_workspace_capacity_bytes(weights, tokens, tokens); }
    if (workspace.base() == nullptr || workspace.capacity() < required ||
        workspace.used() > workspace.capacity() - required) {
        throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
    }
    ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
    require_disjoint(ranges);

    auto scope = workspace.scope();
    if (use_prefill) {
        const detail::SparseMoePrefillPlan plan = detail::resolve_sparse_moe_prefill_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype);
        const detail::SparseMoePrefillWorkspace views =
            detail::allocate_sparse_moe_prefill_workspace(
                workspace, plan.slice_tokens, weights.routed_gate_up.qtype == QType::Q8_G32_FP16);
        const auto adapted = lora.any() ? std::optional(detail::allocate_sparse_moe_lora_workspace(workspace, lora, plan.slice_tokens, true,
                                                                                                   weights.routed_gate_up.qtype == QType::Q8_G32_FP16))
                                        : std::nullopt;
        detail::sparse_moe_prefill_launch(x, weights, destination, plan, views, execution, adapted ? &*adapted : nullptr);
        return;
    }
    if (use_small_t) {
        const detail::SparseMoeSmallTPlan plan = detail::resolve_sparse_moe_small_t_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype, false, hints);
        const detail::SparseMoeSmallTWorkspace views =
            detail::allocate_sparse_moe_small_t_workspace(workspace, tokens);
        const auto adapted = adapter(lora, tokens, false);
        detail::sparse_moe_small_t_launch(x, weights, destination, plan, views, stream, adapted ? &*adapted : nullptr);
        return;
    }

    const detail::SparseMoeDecodePlan plan = detail::resolve_sparse_moe_decode_plan(
        weights.routed_gate_up.qtype, weights.routed_down.qtype, hints);
    const detail::SparseMoeDecodeWorkspace views =
        detail::allocate_sparse_moe_decode_workspace(workspace);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const Tensor x_column     = x.slice(1, token, 1);
        Tensor destination_column = destination.slice(1, token, 1);
        auto column_scope         = workspace.scope();
        const auto adapted        = adapter(detail::sparse_moe_lora_slice(lora, token, 1), 1, false);
        detail::sparse_moe_decode_launch(x_column, weights, destination_column, plan, views,
                                         stream, adapted ? &*adapted : nullptr);
    }
}

} // namespace infernix::ops
