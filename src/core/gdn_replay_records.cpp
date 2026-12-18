#include "core/gdn_replay_records.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix {
namespace {

constexpr std::size_t kRecordAlignment        = 256;
constexpr std::int32_t kMaximumRecordCapacity = 8;

void require_positive(std::int32_t value, const char* label) {
    if (value <= 0) {
        throw std::invalid_argument(std::string("GDN replay ") + label + " must be positive");
    }
}

std::int32_t checked_outer_extent(const GdnReplayRecordSpec& spec) {
    const auto layers   = static_cast<std::int64_t>(spec.layers);
    const auto capacity = static_cast<std::int64_t>(spec.record_capacity);
    if (layers > std::numeric_limits<std::int32_t>::max() / capacity) {
        throw std::overflow_error("GDN replay layer/row extent exceeds int32");
    }
    return static_cast<std::int32_t>(layers * capacity);
}

void validate_spec(const GdnReplayRecordSpec& spec) {
    require_positive(spec.layers, "layer count");
    require_positive(spec.record_capacity, "record capacity");
    require_positive(spec.width, "width");
    require_positive(spec.conv_channels, "convolution channel count");
    require_positive(spec.qk_heads, "Q/K head count");
    require_positive(spec.value_heads, "value head count");
    require_positive(spec.key_dim, "key dimension");
    require_positive(spec.value_dim, "value dimension");
    require_positive(spec.steps, "step count");
    if (spec.record_capacity > kMaximumRecordCapacity) {
        throw std::invalid_argument("GDN replay record capacity exceeds eight rows");
    }
    if (spec.value_heads % spec.qk_heads != 0) {
        throw std::invalid_argument("GDN replay value heads must be grouped by Q/K heads");
    }
    (void)checked_outer_extent(spec);
}

// The planes' shapes at `width` columns and `outer` layer rows.
std::array<std::int32_t, 4> key_shape(const GdnReplayRecordSpec& spec, std::int32_t width, std::int32_t outer) {
    return {spec.key_dim * spec.steps, spec.qk_heads, width, outer};
}

std::array<std::int32_t, 4> value_shape(const GdnReplayRecordSpec& spec, std::int32_t width, std::int32_t outer) {
    return {spec.value_dim * spec.steps, spec.value_heads, width, outer};
}

std::array<std::int32_t, 4> gate_shape(const GdnReplayRecordSpec& spec, std::int32_t width, std::int32_t outer) {
    return {1 + spec.steps, spec.value_heads, width, outer};
}

Tensor plane(void* data, DType dtype, const std::array<std::int32_t, 4>& shape) {
    return Tensor(data, dtype, {shape[0], shape[1], shape[2], shape[3]});
}

void require_region(const TensorRegion& region, DType dtype,
                    const std::array<std::int32_t, 4>& shape, const char* label) {
    if (region.dtype != dtype || region.shape != shape ||
        region.region.alignment != kRecordAlignment) {
        throw std::logic_error(std::string("GDN replay ") + label +
                               " layout does not match its spec");
    }
    const Tensor expected(nullptr, dtype, {shape[0], shape[1], shape[2], shape[3]});
    if (region.region.bytes != expected.bytes()) {
        throw std::logic_error(std::string("GDN replay ") + label +
                               " layout has an inconsistent byte size");
    }
}

void require_disjoint(const TensorRegion& a, const TensorRegion& b) {
    const std::size_t a_begin = a.region.offset;
    const std::size_t b_begin = b.region.offset;
    if (a.region.bytes > std::numeric_limits<std::size_t>::max() - a_begin ||
        b.region.bytes > std::numeric_limits<std::size_t>::max() - b_begin) {
        throw std::overflow_error("GDN replay region end overflows size_t");
    }
    const std::size_t a_end = a_begin + a.region.bytes;
    const std::size_t b_end = b_begin + b.region.bytes;
    if (a_begin < b_end && b_begin < a_end) {
        throw std::logic_error("GDN replay record planes overlap");
    }
}

void validate_layout(const GdnReplayRecordLayout& layout) {
    validate_spec(layout.spec);
    const std::int32_t outer = checked_outer_extent(layout.spec);
    require_region(layout.conv, DType::BF16,
                   {layout.spec.conv_channels, layout.spec.width, outer, 1}, "conv");
    require_region(layout.key, DType::BF16, key_shape(layout.spec, layout.spec.width, outer), "key");
    require_region(layout.value, DType::BF16, value_shape(layout.spec, layout.spec.width, outer), "value");
    require_region(layout.gate, DType::FP32, gate_shape(layout.spec, layout.spec.width, outer), "gate");

    const TensorRegion* regions[] = {&layout.conv, &layout.key, &layout.value, &layout.gate};
    for (std::size_t i = 0; i < std::size(regions); ++i) {
        for (std::size_t j = 0; j < i; ++j) { require_disjoint(*regions[i], *regions[j]); }
    }
}

} // namespace

GdnReplayRecordLayout plan_gdn_replay_records(LayoutBuilder& builder,
                                              const GdnReplayRecordSpec& spec) {
    validate_spec(spec);
    const std::int32_t outer = checked_outer_extent(spec);

    GdnReplayRecordLayout layout;
    layout.spec = spec;
    layout.conv = builder.add_tensor(DType::BF16, {spec.conv_channels, spec.width, outer},
                                     kRecordAlignment, "GDN replay conv records");
    const auto key = key_shape(spec, spec.width, outer), value = value_shape(spec, spec.width, outer),
               gate = gate_shape(spec, spec.width, outer);
    layout.key   = builder.add_tensor(DType::BF16, {key[0], key[1], key[2], key[3]}, kRecordAlignment,
                                      "GDN replay key records");
    layout.value = builder.add_tensor(DType::BF16, {value[0], value[1], value[2], value[3]}, kRecordAlignment,
                                      "GDN replay value records");
    layout.gate  = builder.add_tensor(DType::FP32, {gate[0], gate[1], gate[2], gate[3]}, kRecordAlignment,
                                      "GDN replay gate records");
    return layout;
}

std::size_t GdnReplayRecordLayout::payload_bytes() const noexcept {
    return conv.region.bytes + key.region.bytes + value.region.bytes + gate.region.bytes;
}

GdnReplayRecords::GdnReplayRecords(DeviceSpan backing, const GdnReplayRecordLayout& layout)
    : conv(layout.conv.bind(backing)), key(layout.key.bind(backing)),
      value(layout.value.bind(backing)), gate(layout.gate.bind(backing)), spec(layout.spec) {
    validate_layout(layout);
}

GdnReplayRecords GdnReplayRecords::narrowed(std::int32_t width, std::int32_t rows) const {
    validate_spec(spec);
    if (width <= 0 || width > spec.width) {
        throw std::invalid_argument("GDN replay narrowed width must be in [1,spec.width]");
    }
    if (rows <= 0 || rows > kMaximumRecordCapacity ||
        static_cast<std::int64_t>(width) * rows > static_cast<std::int64_t>(spec.width) * spec.record_capacity) {
        throw std::invalid_argument("GDN replay narrowed rows must fit the storage's columns a layer");
    }
    for (const Tensor* plane : {&conv, &key, &value, &gate}) {
        if (plane->data == nullptr || !plane->is_contiguous()) {
            throw std::invalid_argument("GDN replay narrowed view requires bound dense planes");
        }
    }
    GdnReplayRecords result;
    result.spec                 = spec;
    result.spec.width           = width;
    result.spec.record_capacity = rows;
    const std::int32_t outer    = checked_outer_extent(result.spec);
    result.conv                 = Tensor(conv.data, DType::BF16, {spec.conv_channels, width, outer});
    result.key   = plane(key.data, DType::BF16, key_shape(spec, width, outer));
    result.value = plane(value.data, DType::BF16, value_shape(spec, width, outer));
    result.gate  = plane(gate.data, DType::FP32, gate_shape(spec, width, outer));
    return result;
}

GdnReplayRecordLayer GdnReplayRecordLayer::single_row_prefix(std::int32_t width) const {
    if (width <= 0 || width > conv.ne[1] || conv.ne[2] != 1 || conv.ne[3] != 1 ||
        !conv.is_contiguous()) {
        throw std::invalid_argument("GDN replay prefix requires one packed row and a valid width");
    }
    for (const Tensor* tensor : {&key, &value, &gate}) {
        if (tensor->ne[2] != conv.ne[1] || tensor->ne[3] != 1 || !tensor->is_contiguous()) {
            throw std::invalid_argument("GDN replay prefix planes do not match the packed row");
        }
    }
    return {conv.slice(1, 0, width), key.slice(2, 0, width), value.slice(2, 0, width),
            gate.slice(2, 0, width)};
}

GdnReplayRecordLayer GdnReplayRecords::layer(std::int32_t layer_index, std::int32_t rows) const {
    validate_spec(spec);
    if (layer_index < 0 || layer_index >= spec.layers) {
        throw std::out_of_range("GDN replay layer index out of range");
    }
    if (rows <= 0 || rows > spec.record_capacity) {
        throw std::out_of_range("GDN replay active row count out of range");
    }
    const std::int32_t outer_begin = layer_index * spec.record_capacity;
    return GdnReplayRecordLayer{
        .conv  = conv.slice(2, outer_begin, rows).view({spec.conv_channels, spec.width, rows}),
        .key   = key.slice(3, outer_begin, rows),
        .value = value.slice(3, outer_begin, rows),
        .gate  = gate.slice(3, outer_begin, rows),
    };
}

} // namespace infernix
