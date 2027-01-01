#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gated_delta_product.h"
#include "infernix/ops/gdn_replay.h"

#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/linear_attention/gated_delta_net/operand_checks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace infernix::ops {
namespace {

constexpr std::int32_t kStateDim    = detail::gated_delta_net::kStateDim;
constexpr std::int32_t kMaximumRows = 8;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    std::uintptr_t alignment, const char* op, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
    }
}

struct MemoryRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryRange make_range(const void* pointer, std::size_t bytes, const char* label) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument(std::string(label) + " has an empty memory range");
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error(std::string(label) + " address range overflows");
    }
    return {begin, begin + bytes};
}

MemoryRange tensor_range(const Tensor& tensor, const char* label) {
    return make_range(tensor.data, tensor.bytes(), label);
}

MemoryRange layer_range(const Tensor& layer0, std::int64_t stride_bytes, std::int32_t layer,
                        const char* label) {
    const auto base    = reinterpret_cast<std::uintptr_t>(layer0.data);
    const auto stride  = static_cast<std::uint64_t>(stride_bytes);
    const auto layer_u = static_cast<std::uint64_t>(layer);
    if (layer_u != 0 && stride > std::numeric_limits<std::uintptr_t>::max() / layer_u) {
        throw std::overflow_error(std::string(label) + " layer offset overflows");
    }
    const auto offset = static_cast<std::uintptr_t>(stride * layer_u);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
        throw std::overflow_error(std::string(label) + " layer address overflows");
    }
    return make_range(reinterpret_cast<const void*>(base + offset), layer0.bytes(), label);
}

bool overlaps(MemoryRange lhs, MemoryRange rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

template <class Ranges>
void require_pairwise_disjoint(const Ranges& ranges, const char* message) {
    for (std::size_t lhs = 0; lhs < ranges.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < ranges.size(); ++rhs) {
            if (overlaps(ranges[lhs], ranges[rhs])) { throw std::invalid_argument(message); }
        }
    }
}

void require_scale(float scale, const char* op) {
    const float expected = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(128)");
    }
}

void validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& states,
                            const Tensor& valid_columns, const Tensor& initial_slots,
                            const Tensor& key_record, const Tensor& value_record,
                            const Tensor& gate_record, const Tensor& out) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    const bool registered_heads =
        qk_heads == 16 && (value_heads == 48 || value_heads == 32 || value_heads == 64);
    if (!registered_heads || width < 2 || width > 64 || rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    if (states.ne[3] <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": state slot count must be positive");
    }

    require_tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q");
    require_tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k");
    require_tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v");
    require_tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g");
    require_tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta");
    // The pooled state: FP32, or FP16 under fp16-gdn-state.
    if (states.dtype != DType::FP32 && states.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(kOp) + ": states must be FP32 or FP16");
    }
    require_tensor(states, states.dtype, {kStateDim, kStateDim, value_heads, states.ne[3]}, 16, kOp,
                   "states");
    require_tensor(initial_slots, DType::I32, {rows}, 4, kOp, "initial state slots");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns");
    }
    require_tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp,
                   "key record");
    require_tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp,
                   "value record");
    require_tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 8, kOp, "gate record");
    require_tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out");
    require_scale(scale, kOp);

    const std::array<const Tensor*, 12> tensors{&q,
                                                &k,
                                                &v,
                                                &g,
                                                &beta,
                                                &states,
                                                &valid_columns,
                                                &initial_slots,
                                                &key_record,
                                                &value_record,
                                                &gate_record,
                                                &out};
    std::vector<MemoryRange> ranges;
    ranges.reserve(tensors.size());
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr) { ranges.push_back(tensor_range(*tensor, kOp)); }
    }
    require_pairwise_disjoint(ranges, "gated_delta_net_replay_record: tensors must not overlap");
}

bool is_registered_fold_geometry(const GdnReplayRecordSpec& spec) {
    const bool geometry_48 = spec.layers == 48 && spec.qk_heads == 16 && spec.value_heads == 48 &&
                             spec.conv_channels == 10240;
    const bool geometry_30 = spec.layers == 30 && spec.qk_heads == 16 && spec.value_heads == 32 &&
                             spec.conv_channels == 8192;
    const bool geometry_36 = spec.layers == 36 && spec.qk_heads == 16 && spec.value_heads == 48 &&
                             spec.conv_channels == 10240;
    const bool geometry_36x64 = spec.layers == 36 && spec.qk_heads == 16 && spec.value_heads == 64 &&
                                spec.conv_channels == 12288;
    // Qwen3.8-27B with a loop adapter: 48 + 12 (T - 1) GDN layer visits, T = 2 .. 8.
    const bool looped_27b = spec.layers > 48 && spec.layers <= 48 + 12 * 7 && (spec.layers - 48) % 12 == 0 &&
                            spec.qk_heads == 16 && spec.value_heads == 48 && spec.conv_channels == 10240;
    // Qwen4-35B-A3B with a loop adapter: 30 + 12 (T - 1) visits, T = 2 .. 8. Qwen3.8-Flash-Next's (36 + 12 (T - 1))
    // are geometry_48's and looped_27b's counts and geometry.
    const bool looped_35b = spec.layers > 30 && spec.layers <= 30 + 12 * 7 && (spec.layers - 30) % 12 == 0 &&
                            spec.qk_heads == 16 && spec.value_heads == 32 && spec.conv_channels == 8192;
    return spec.steps == 1 && spec.key_dim == kStateDim && spec.value_dim == kStateDim &&
           (geometry_48 || geometry_30 || geometry_36 || geometry_36x64 || looped_27b || looped_35b);
}

// Mistral 5's Gated DeltaProduct: 32 layers of 24 heads, key 128, value 64, three steps, 16,896 channels.
bool is_gdp_fold_geometry(const GdnReplayRecordSpec& spec) {
    return spec.steps == kGdpSteps && spec.layers == 32 && spec.qk_heads == kGdpHeads &&
           spec.value_heads == kGdpHeads && spec.key_dim == kGdpKeyDim && spec.value_dim == kGdpValueDim &&
           spec.conv_channels == 16896;
}

void validate_fold_records(const GdnReplayRecords& records) {
    constexpr const char* kOp       = "gdn_replay_fold";
    const GdnReplayRecordSpec& spec = records.spec;
    if (!(is_registered_fold_geometry(spec) || is_gdp_fold_geometry(spec)) || spec.record_capacity <= 0 ||
        spec.record_capacity > kMaximumRows || spec.width < 2 || spec.width > 64) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported record geometry");
    }
    if (spec.layers > std::numeric_limits<std::int32_t>::max() / spec.record_capacity) {
        throw std::overflow_error(std::string(kOp) + ": record outer extent overflows");
    }
    const std::int32_t outer = spec.layers * spec.record_capacity;
    require_tensor(records.conv, DType::BF16, {spec.conv_channels, spec.width, outer}, 256, kOp,
                   "conv records");
    require_tensor(records.key, DType::BF16, {spec.key_dim * spec.steps, spec.qk_heads, spec.width, outer}, 256,
                   kOp, "key records");
    require_tensor(records.value, DType::BF16, {spec.value_dim * spec.steps, spec.value_heads, spec.width, outer},
                   256, kOp, "value records");
    require_tensor(records.gate, DType::FP32, {1 + spec.steps, spec.value_heads, spec.width, outer}, 256, kOp,
                   "gate records");

    const std::array<MemoryRange, 4> record_ranges{
        tensor_range(records.conv, kOp), tensor_range(records.key, kOp),
        tensor_range(records.value, kOp), tensor_range(records.gate, kOp)};
    require_pairwise_disjoint(record_ranges, "gdn_replay_fold: record planes overlap");
}

void validate_fold_states(const GdnReplayRecords& records,
                          LinearAttentionStateAllLayersView states) {
    constexpr const char* kOp = "gdn_replay_fold";
    const auto& record        = records.spec;
    const auto& state         = states.spec;
    // The GDP replay keeps its state in FP32 (gated_delta_product's only state type).
    const bool fp16_allowed = record.steps == 1;
    if (state.layers != static_cast<std::uint32_t>(record.layers) ||
        state.conv_channels != record.conv_channels || state.conv_width != 3 ||
        state.value_heads != record.value_heads || state.value_head_dim != record.value_dim ||
        state.key_head_dim != record.key_dim || state.slot_count <= 0 ||
        state.conv_dtype != DType::BF16 ||
        (state.recurrent_dtype != DType::FP32 && (!fp16_allowed || state.recurrent_dtype != DType::FP16))) {
        throw std::invalid_argument(std::string(kOp) + ": state geometry does not match records");
    }
    require_tensor(states.conv_layer0, DType::BF16, {record.conv_channels, 3, state.slot_count},
                   256, kOp, "conv state layer 0");
    require_tensor(states.recurrent_layer0, state.recurrent_dtype,
                   {record.key_dim, record.value_dim, record.value_heads, state.slot_count}, 256, kOp,
                   "recurrent state layer 0");
    const auto recurrent_element =
        static_cast<std::int64_t>(state.recurrent_dtype == DType::FP16 ? sizeof(std::uint16_t) : sizeof(float));
    if (states.conv_layer_stride_bytes <= 0 || states.recurrent_layer_stride_bytes <= 0 ||
        states.conv_layer_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
        states.recurrent_layer_stride_bytes % recurrent_element != 0 ||
        static_cast<std::uint64_t>(states.conv_layer_stride_bytes) < states.conv_layer0.bytes() ||
        static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes) <
            states.recurrent_layer0.bytes()) {
        throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
    }

    for (std::int32_t layer = 0; layer < record.layers; ++layer) {
        (void)layer_range(states.conv_layer0, states.conv_layer_stride_bytes, layer,
                          "gdn_replay_fold conv state");
        (void)layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                          "gdn_replay_fold recurrent state");
    }
    std::int32_t conv_layer      = 0;
    std::int32_t recurrent_layer = 0;
    while (conv_layer < record.layers && recurrent_layer < record.layers) {
        const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                             conv_layer, "gdn_replay_fold conv state");
        const MemoryRange recurrent =
            layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes,
                        recurrent_layer, "gdn_replay_fold recurrent state");
        if (overlaps(conv, recurrent)) {
            throw std::invalid_argument("gdn_replay_fold: state layer regions overlap");
        }
        if (conv.end <= recurrent.begin) {
            ++conv_layer;
        } else {
            ++recurrent_layer;
        }
    }
}

void require_records_disjoint_from_states(const GdnReplayRecords& records,
                                          LinearAttentionStateAllLayersView states) {
    const std::array<MemoryRange, 4> record_ranges{
        tensor_range(records.conv, "gdn_replay_fold conv records"),
        tensor_range(records.key, "gdn_replay_fold key records"),
        tensor_range(records.value, "gdn_replay_fold value records"),
        tensor_range(records.gate, "gdn_replay_fold gate records")};
    for (const MemoryRange record : record_ranges) {
        for (std::int32_t layer = 0; layer < records.spec.layers; ++layer) {
            const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                                 layer, "gdn_replay_fold conv state");
            const MemoryRange recurrent =
                layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                            "gdn_replay_fold recurrent state");
            if (overlaps(record, conv) || overlaps(record, recurrent)) {
                throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
            }
        }
    }
}

detail::gated_delta_net::GdnReplayFoldKernelRows
validate_fold_rows(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                   std::span<const GdnReplayFoldRow> rows) {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records.spec.record_capacity)) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].source_state_slot < 0 ||
            rows[row].source_state_slot >= states.spec.slot_count ||
            rows[row].destination_state_slot < 0 ||
            rows[row].destination_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument("gdn_replay_fold: linear state slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.spec.width) {
            throw std::invalid_argument("gdn_replay_fold: commit extent is out of range");
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].destination_state_slot == rows[row].destination_state_slot ||
                rows[previous].destination_state_slot == rows[row].source_state_slot ||
                rows[row].destination_state_slot == rows[previous].source_state_slot) {
                throw std::invalid_argument(
                    "gdn_replay_fold: active state source/destination bindings overlap");
            }
        }
        packed.row[row] = {rows[row].source_state_slot, rows[row].destination_state_slot,
                           rows[row].commit_columns, 0};
    }
    return packed;
}

// gated_delta_net_replay_record_conv: the geometry comes from the records (Hq = 16, Hv = 48 or 32, width 2..16,
// 1..8 rows, or one row of them that a packed call's 1..8 sequences share); outputs are pairwise disjoint and disjoint
// from every input.
void validate_replay_record_conv(const Tensor& qkv, const Tensor& conv_weight, const Tensor& conv_states,
                                 const Tensor& a, const Tensor& b, const Tensor& a_log, const Tensor& dt_bias,
                                 float scale, const Tensor& states, const Tensor& initial_slots,
                                 const Tensor& key_record, const Tensor& value_record, const Tensor& gate_record,
                                 const Tensor& out, const PackedRows* packed) {
    constexpr const char* kOp      = "gated_delta_net_replay_record_conv";
    const std::int32_t qk_heads    = key_record.ne[1];
    const std::int32_t value_heads = value_record.ne[1];
    const std::int32_t width       = key_record.ne[2];
    const std::int32_t rows        = key_record.ne[3];
    if (qk_heads != 16 || (value_heads != 48 && value_heads != 32) || width < 2 ||
        width > detail::gated_delta_net::kRecordConvMaxWidth || rows <= 0 || rows > kMaximumRows ||
        (packed != nullptr && rows != 1)) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    if (packed != nullptr) { require_packed_rows(*packed, width, kMaximumRows, kOp); }
    const std::int32_t channels = kStateDim * (2 * qk_heads + value_heads);
    require_tensor(qkv, DType::BF16, {channels, width, rows}, 2, kOp, "qkv");
    require_tensor(conv_weight, DType::BF16, {channels, 4}, 2, kOp, "convolution weight");
    if (conv_states.ne[2] <= 0) { throw std::invalid_argument(std::string(kOp) + ": empty convolution state pool"); }
    require_tensor(conv_states, DType::BF16, {channels, 3, conv_states.ne[2]}, 2, kOp, "convolution states");
    for (const Tensor* t : {&a, &b}) {
        constexpr std::int64_t element = 2;
        if (t->data == nullptr || t->dtype != DType::BF16 || t->ne[0] != value_heads || t->ne[1] != width * rows ||
            t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != element ||
            (t->ne[1] > 1 && (t->nb[1] < value_heads * element || t->nb[1] % element != 0))) {
            throw std::invalid_argument(std::string(kOp) + ": gating inputs need BF16 [Hv, T] with contiguous, "
                                                           "non-overlapping columns");
        }
    }
    require_tensor(a_log, DType::FP32, {value_heads}, 4, kOp, "A_log");
    require_tensor(dt_bias, DType::FP32, {value_heads}, 4, kOp, "dt_bias");
    if (states.dtype != DType::FP32 && states.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(kOp) + ": states must be FP32 or FP16");
    }
    if (states.ne[3] <= 0) { throw std::invalid_argument(std::string(kOp) + ": state slot count must be positive"); }
    require_tensor(states, states.dtype, {kStateDim, kStateDim, value_heads, states.ne[3]}, 16, kOp, "states");
    require_tensor(initial_slots, DType::I32, {packed != nullptr ? packed->sequences : rows}, 4, kOp, "initial state slots");
    require_tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "key record");
    require_tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "value record");
    require_tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 8, kOp, "gate record");
    require_tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out");
    require_scale(scale, kOp);

    const std::array<MemoryRange, 4> outputs{tensor_range(key_record, kOp), tensor_range(value_record, kOp),
                                             tensor_range(gate_record, kOp), tensor_range(out, kOp)};
    require_pairwise_disjoint(outputs, "gated_delta_net_replay_record_conv: outputs must not overlap");
    const auto column_span = [&](const Tensor& t) {
        return make_range(t.data, detail::gated_delta_net::gate_extent(t), kOp);
    };
    const std::array<MemoryRange, 9> inputs{tensor_range(qkv, kOp),     tensor_range(conv_weight, kOp),
                                            tensor_range(conv_states, kOp), column_span(a),
                                            column_span(b),             tensor_range(a_log, kOp),
                                            tensor_range(dt_bias, kOp), tensor_range(states, kOp),
                                            tensor_range(initial_slots, kOp)};
    for (const MemoryRange output : outputs) {
        for (const MemoryRange input : inputs) {
            if (overlaps(output, input)) {
                throw std::invalid_argument("gated_delta_net_replay_record_conv: outputs must not overlap inputs");
            }
        }
    }
}

} // namespace

void gated_delta_net_replay_record_conv(const Tensor& qkv, const Tensor& conv_weight, const Tensor& conv_states,
                                        const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                                        bool a_direct, float scale, const Tensor& ssm_states,
                                        const Tensor& initial_state_slots, Tensor& key_record, Tensor& value_record,
                                        Tensor& gate_record, Tensor& out, cudaStream_t stream, const GdnHeadNorm* norm,
                                        const PackedRows* packed) {
    validate_replay_record_conv(qkv, conv_weight, conv_states, a, b, A_log, dt_bias, scale, ssm_states,
                                initial_state_slots, key_record, value_record, gate_record, out, packed);
    if (norm) {
        detail::gated_delta_net::validate_norm(*norm, out, packed ? packed->sequences : out.ne[3], a, b,
            {&qkv, &conv_weight, &conv_states, &A_log, &dt_bias, &ssm_states, &initial_state_slots,
             &key_record, &value_record, &gate_record, packed ? &packed->first : nullptr, packed ? &packed->row : nullptr});
    }
    const detail::gated_delta_net::RecordConvInputs inputs{qkv, conv_weight, conv_states, a, b, A_log, dt_bias,
                                                           a_direct};
    detail::gated_delta_net::launch_recurrent_record_conv(inputs, key_record.ne[1], scale, ssm_states,
                                                          initial_state_slots, key_record, value_record, gate_record,
                                                          out, stream, norm, packed);
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream) {
    validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots,
                           key_record, value_record, gate_record, out);
    detail::gated_delta_net::launch_recurrent_record(q, k, v, g, beta, scale, ssm_states,
                                                     valid_columns, initial_state_slots, key_record,
                                                     value_record, gate_record, out, stream);
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, const Tensor& tree_rows,
                                   Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                   Tensor& out, cudaStream_t stream, GdnTreeRecordRoute route) {
    if (valid_columns.data == nullptr || q.ne[2] < 2 || q.ne[2] > kSpeculativeTreeMaxNodes) {
        throw std::invalid_argument("gated_delta_net_replay_record: a tree needs valid columns "
                                    "and a width of at most 32");
    }
    validate_speculative_tree_rows(tree_rows, q.ne[3], "gated_delta_net_replay_record");
    validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots,
                           key_record, value_record, gate_record, out);
    detail::gated_delta_net::launch_recurrent_tree_record(
        q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots, tree_rows,
        key_record, value_record, gate_record, out, stream, route == GdnTreeRecordRoute::ClosedForm);
}

GdnReplayFoldPlan::GdnReplayFoldPlan(const GdnReplayRecords& records,
                                     LinearAttentionStateAllLayersView states)
    : records_(records), states_(states) {
    validate_fold_records(records_);
    validate_fold_states(records_, states_);
    require_records_disjoint_from_states(records_, states_);
}

void GdnReplayFoldPlan::execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const {
    const detail::gated_delta_net::GdnReplayFoldKernelRows packed =
        validate_fold_rows(records_, states_, rows);
    detail::gated_delta_net::launch_replay_fold(records_, states_, packed,
                                                static_cast<std::int32_t>(rows.size()), stream);
}

void GdnReplayFoldPlan::execute_device(const Tensor& slots, const Tensor& commit_columns, std::int32_t rows,
                                       cudaStream_t stream, const PackedRows* packed) const {
    if (packed != nullptr) {
        require_packed_rows(*packed, records_.spec.width, kMaximumRows, "gdn_replay_fold");
        if (records_.spec.record_capacity != 1 || records_.spec.steps != 1 || packed->sequences != rows) {
            throw std::invalid_argument("gdn_replay_fold: packed rows share the one record row of a Gated DeltaNet layer");
        }
    } else if (rows < 1 || rows > records_.spec.record_capacity) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    const auto selector = [rows](const Tensor& t, const char* what) {
        if (t.data == nullptr || t.dtype != DType::I32 || !t.is_contiguous() || t.numel() < rows) {
            throw std::invalid_argument(std::string("gdn_replay_fold: ") + what +
                                        " must be a contiguous I32 device tensor of at least the active rows");
        }
        return static_cast<const std::int32_t*>(t.data);
    };
    const detail::gated_delta_net::GdnReplayFoldDeviceRows device{selector(slots, "slots"),
                                                                  selector(commit_columns, "commit_columns"), packed};
    detail::gated_delta_net::launch_replay_fold_device(records_, states_, device, rows, stream);
}

} // namespace infernix::ops
