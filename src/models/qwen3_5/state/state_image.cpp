#include "models/qwen3_5/state/state_image.h"

#include "core/device.h"
#include "core/range_batch.h"
#include "infernix/ops/state_codec.h"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5 {
namespace {

constexpr std::size_t kStateImageAlignment = 256;

// The packed form of a recurrent Host format; absent for the exact one.
std::optional<ops::PackedStateFormat> packed_format(RecurrentHostFormat format) {
    switch (format) {
    case RecurrentHostFormat::Exact: return std::nullopt;
    case RecurrentHostFormat::Fp24: return ops::PackedStateFormat::Fp24;
    case RecurrentHostFormat::Bf16: return ops::PackedStateFormat::Bf16;
    }
    throw std::invalid_argument("StateImage recurrent Host format is invalid");
}

std::size_t checked_mul(std::size_t left, std::size_t right, const char* label) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::overflow_error(label);
    }
    return left * right;
}

std::size_t checked_add(std::size_t left, std::size_t right, const char* label) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error(label);
    }
    return left + right;
}

std::uint32_t padded_dflash_capacity(std::uint32_t capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("StateImage DFlash capacity must be positive");
    }
    constexpr std::uint64_t alignment = 128;
    const std::uint64_t padded =
        (static_cast<std::uint64_t>(capacity) + alignment - 1U) & ~(alignment - 1U);
    if (padded > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("StateImage DFlash padded capacity exceeds int32");
    }
    return static_cast<std::uint32_t>(padded);
}

bool same_linear_spec(const LinearAttentionStatePoolSpec& left,
                      const LinearAttentionStatePoolSpec& right) noexcept {
    return left.layers == right.layers && left.conv_channels == right.conv_channels &&
           left.conv_width == right.conv_width && left.value_heads == right.value_heads &&
           left.value_head_dim == right.value_head_dim && left.key_head_dim == right.key_head_dim &&
           left.slot_count == right.slot_count && left.conv_dtype == right.conv_dtype &&
           left.recurrent_dtype == right.recurrent_dtype;
}

bool same_dflash_spec(const std::optional<DFlashLocalStateSpec>& left,
                      const std::optional<DFlashLocalStateSpec>& right) noexcept {
    if (left.has_value() != right.has_value()) { return false; }
    if (!left) { return true; }
    return left->layers == right->layers && left->capacity == right->capacity &&
           left->kv_heads == right->kv_heads && left->head_dim == right->head_dim;
}

bool same_window_spec(const std::optional<KVWindowStateSpec>& left,
                      const std::optional<KVWindowStateSpec>& right) noexcept {
    if (left.has_value() != right.has_value()) { return false; }
    return !left || (left->layers == right->layers && left->kv_heads == right->kv_heads);
}

// One slot's window bytes of every layer on the Device.
std::size_t kv_window_device_bytes(const KVWindowStateSpec& spec) {
    return checked_mul(static_cast<std::size_t>(kKVWindowSlots) *
                           static_cast<std::size_t>(spec.kv_heads) * kKVWindowRowBytes,
                       spec.layers, "StateImage KV window bytes overflow");
}

bool same_region(const LayoutRegion& left, const LayoutRegion& right) noexcept {
    return left.offset == right.offset && left.bytes == right.bytes &&
           left.alignment == right.alignment;
}

bool same_optional_region(const std::optional<LayoutRegion>& left,
                          const std::optional<LayoutRegion>& right) noexcept {
    return left.has_value() == right.has_value() && (!left || same_region(*left, *right));
}

bool same_host_layout(const StateImageHostLayout& left,
                      const StateImageHostLayout& right) noexcept {
    return same_linear_spec(left.spec.linear, right.spec.linear) &&
           left.spec.hidden == right.spec.hidden &&
           left.spec.recurrent_host == right.spec.recurrent_host &&
           same_dflash_spec(left.spec.dflash_local, right.spec.dflash_local) &&
           same_window_spec(left.spec.kv_window, right.spec.kv_window) &&
           same_optional_region(left.kv_window, right.kv_window) &&
           left.kv_window_layer_bytes == right.kv_window_layer_bytes &&
           same_region(left.linear_conv, right.linear_conv) &&
           left.linear_conv_layer_bytes == right.linear_conv_layer_bytes &&
           same_region(left.linear_recurrent, right.linear_recurrent) &&
           left.linear_recurrent_layer_bytes == right.linear_recurrent_layer_bytes &&
           same_region(left.continuation_hidden, right.continuation_hidden) &&
           same_optional_region(left.dflash_local_k, right.dflash_local_k) &&
           same_optional_region(left.dflash_local_v, right.dflash_local_v) &&
           left.dflash_local_layer_bytes == right.dflash_local_layer_bytes &&
           left.image_bytes == right.image_bytes;
}

StateImageHostLayout plan_host_state_image(const StateImageSpec& spec) {
    if (spec.linear.layers == 0 || spec.linear.conv_channels <= 0 || spec.linear.conv_width <= 0 ||
        spec.linear.value_heads <= 0 || spec.linear.value_head_dim <= 0 ||
        spec.linear.key_head_dim <= 0 || spec.linear.slot_count <= 0 ||
        (spec.linear.conv_dtype != DType::BF16 && spec.linear.conv_dtype != DType::FP32) ||
        (spec.linear.recurrent_dtype != DType::FP16 && spec.linear.recurrent_dtype != DType::FP32) ||
        spec.hidden <= 0) {
        throw std::invalid_argument("StateImage host geometry is invalid");
    }
    if (spec.dflash_local && (spec.dflash_local->layers == 0 || spec.dflash_local->kv_heads <= 0 ||
                              spec.dflash_local->head_dim <= 0)) {
        throw std::invalid_argument("StateImage host DFlash geometry is invalid");
    }

    LayoutBuilder builder;
    StateImageHostLayout host;
    host.spec = spec;
    const Tensor conv_slot(nullptr, spec.linear.conv_dtype,
                           {spec.linear.conv_channels, spec.linear.conv_width});
    const Tensor recurrent_slot(
        nullptr, spec.linear.recurrent_dtype,
        {spec.linear.key_head_dim, spec.linear.value_head_dim, spec.linear.value_heads});
    const Tensor hidden_slot(nullptr, DType::BF16, {spec.hidden});
    host.linear_conv_layer_bytes = conv_slot.bytes();
    host.linear_conv = builder.add(checked_mul(host.linear_conv_layer_bytes, spec.linear.layers,
                                               "StateImage host convolution bytes overflow"),
                                   kStateImageAlignment, "StateImage host convolution");
    const std::optional<ops::PackedStateFormat> packed = packed_format(spec.recurrent_host);
    if (packed && spec.linear.recurrent_dtype != DType::FP32) {
        throw std::invalid_argument("StateImage packs only an FP32 recurrent state for the Host");
    }
    host.linear_recurrent_layer_bytes =
        packed ? ops::packed_state_bytes(recurrent_slot.numel(), *packed) : recurrent_slot.bytes();
    host.linear_recurrent =
        builder.add(checked_mul(host.linear_recurrent_layer_bytes, spec.linear.layers,
                                "StateImage host recurrent bytes overflow"),
                    kStateImageAlignment, "StateImage host recurrent");
    host.continuation_hidden = builder.add(hidden_slot.bytes(), kStateImageAlignment,
                                           "StateImage host continuation hidden");
    if (spec.dflash_local) {
        const Tensor local_slot(
            nullptr, DType::BF16,
            {spec.dflash_local->head_dim,
             static_cast<std::int32_t>(padded_dflash_capacity(spec.dflash_local->capacity)),
             spec.dflash_local->kv_heads});
        host.dflash_local_layer_bytes = local_slot.bytes();
        const std::size_t component_bytes =
            checked_mul(host.dflash_local_layer_bytes, spec.dflash_local->layers,
                        "StateImage host DFlash local bytes overflow");
        host.dflash_local_k =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local K");
        host.dflash_local_v =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local V");
    }
    if (spec.kv_window) {
        if (spec.kv_window->layers == 0 || spec.kv_window->kv_heads <= 0) {
            throw std::invalid_argument("StateImage KV window geometry is invalid");
        }
        host.kv_window_layer_bytes = kv_window_image_bytes(spec.kv_window->kv_heads);
        host.kv_window             = builder.add(
            checked_mul(host.kv_window_layer_bytes, spec.kv_window->layers,
                        "StateImage KV window bytes overflow"),
            kStateImageAlignment, "StateImage host KV window");
    }
    host.image_bytes = builder.finish(kStateImageAlignment, "StateImage host image");
    return host;
}

std::byte* byte_offset(std::byte* base, std::size_t offset) noexcept { return base + offset; }

const std::byte* byte_offset(const std::byte* base, std::size_t offset) noexcept {
    return base + offset;
}

void validate_slot(std::int32_t slot, std::int32_t slot_count, const char* label) {
    if (slot < 0 || slot >= slot_count) { throw std::out_of_range(label); }
}

} // namespace

StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                    const StateImageSpec& spec) {
    if (spec.hidden <= 0) {
        throw std::invalid_argument("StateImage hidden width must be positive");
    }

    StateImageDeviceLayout out;
    out.linear = plan_linear_attention_state_pool(builder, spec.linear);
    out.continuation_hidden =
        builder.add_tensor(DType::BF16, {spec.hidden, spec.linear.slot_count}, kStateImageAlignment,
                           "StateImage continuation hidden");
    if (spec.dflash_local) {
        const DFlashLocalStateSpec& dflash = *spec.dflash_local;
        out.dflash_local =
            plan_cyclic_kv_cache(builder, dflash.layers, dflash.capacity, dflash.kv_heads,
                                 dflash.head_dim, spec.linear.slot_count);
    }
    if (spec.kv_window) {
        const std::int32_t heads = spec.kv_window->kv_heads;
        const auto extent        = static_cast<std::int32_t>(
            checked_mul(spec.kv_window->layers, static_cast<std::size_t>(spec.linear.slot_count),
                        "StateImage KV window extent overflow"));
        out.kv_window = KVWindowDeviceLayout{
            .k_codes  = builder.add_tensor(DType::I8, {kD256KVCacheHeadDim, kKVWindowSlots, heads, extent},
                                           kStateImageAlignment, "StateImage KV window K codes"),
            .v_codes  = builder.add_tensor(DType::I8, {kD256KVCacheHeadDim, kKVWindowSlots, heads, extent},
                                           kStateImageAlignment, "StateImage KV window V codes"),
            .k_scales = builder.add_tensor(DType::FP16, {kKVWindowGroups, kKVWindowSlots, heads, extent},
                                           kStateImageAlignment, "StateImage KV window K scales"),
            .v_scales = builder.add_tensor(DType::FP16, {kKVWindowGroups, kKVWindowSlots, heads, extent},
                                           kStateImageAlignment, "StateImage KV window V scales"),
            .tags     = builder.add_tensor(DType::I32, {2, kKVWindowSlots, heads, extent},
                                           kStateImageAlignment, "StateImage KV window tags"),
        };
    }

    out.host = plan_host_state_image(spec);
    if (packed_format(spec.recurrent_host)) {
        if (out.host.linear_recurrent_layer_bytes >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("StateImage packed recurrent layer exceeds int32");
        }
        out.recurrent_staging = builder.add_tensor(
            DType::I8, {static_cast<std::int32_t>(out.host.linear_recurrent_layer_bytes), 2},
            kStateImageAlignment, "StateImage recurrent Host staging");
    }
    return out;
}

TransferWork state_image_transfer_work(const StateImageHostLayout& layout) {
    std::size_t payload = checked_add(layout.linear_conv.bytes, layout.linear_recurrent.bytes,
                                      "StateImage transfer payload overflow");
    payload             = checked_add(payload, layout.continuation_hidden.bytes,
                                      "StateImage transfer payload overflow");
    if (layout.dflash_local_k) {
        if (!layout.spec.dflash_local || !layout.dflash_local_v) {
            throw std::invalid_argument("StateImage DFlash transfer layout is incomplete");
        }
        const std::size_t component_bytes =
            checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                        "StateImage transfer payload overflow");
        payload = checked_add(
            payload, checked_mul(component_bytes, 2U, "StateImage transfer payload overflow"),
            "StateImage transfer payload overflow");
    }
    if (layout.kv_window) {
        payload = checked_add(payload, layout.kv_window->bytes,
                              "StateImage transfer payload overflow");
    }
    const std::uint64_t operations =
        2ULL * layout.spec.linear.layers + 1ULL +
        (layout.spec.dflash_local ? 2ULL * layout.spec.dflash_local->layers : 0ULL) +
        (layout.spec.kv_window ? layout.spec.kv_window->layers : 0ULL);
    if (operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage transfer operation count exceeds uint32");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(payload),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

TransferWork fork_local_transfer_work(const StateImageHostLayout& layout) {
    if (!layout.spec.dflash_local && !layout.spec.kv_window) {
        throw std::invalid_argument("StateImage has no fork-local component");
    }
    std::size_t payload      = 0;
    std::uint64_t operations = 0;
    if (layout.spec.dflash_local) {
        if (!layout.dflash_local_k || !layout.dflash_local_v) {
            throw std::invalid_argument("StateImage DFlash local layout is incomplete");
        }
        const std::size_t component_bytes =
            checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                        "StateImage fork transfer payload overflow");
        payload    = checked_mul(component_bytes, 2U, "StateImage fork transfer payload overflow");
        operations = 2ULL * layout.spec.dflash_local->layers;
    }
    if (layout.spec.kv_window) {
        if (!layout.kv_window) {
            throw std::invalid_argument("StateImage KV window layout is incomplete");
        }
        // A fork copies the slot's planes whole on the Device.
        payload = checked_add(payload, kv_window_device_bytes(*layout.spec.kv_window),
                              "StateImage fork transfer payload overflow");
        operations += 5ULL * layout.spec.kv_window->layers;
    }
    if (operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage fork transfer work exceeds its representation");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(payload),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

StateImageDevicePool::StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout)
    : linear_(backing, layout.linear),
      continuation_hidden_(layout.continuation_hidden.bind(backing)), host_layout_(layout.host) {
    if (continuation_hidden_.dtype != DType::BF16 || !continuation_hidden_.is_contiguous() ||
        continuation_hidden_.ne[0] != host_layout_.spec.hidden ||
        continuation_hidden_.ne[1] != linear_.slot_count()) {
        throw std::invalid_argument("StateImage continuation hidden layout is inconsistent");
    }
    if (layout.dflash_local.has_value() != host_layout_.spec.dflash_local.has_value()) {
        throw std::invalid_argument("StateImage DFlash layout is inconsistent");
    }
    StateImageSpec device_spec{.linear         = layout.linear.spec,
                               .hidden         = continuation_hidden_.ne[0],
                               .recurrent_host = layout.host.spec.recurrent_host};
    if (layout.recurrent_staging.has_value() !=
        packed_format(layout.host.spec.recurrent_host).has_value()) {
        throw std::invalid_argument("StateImage recurrent Host staging is inconsistent");
    }
    if (layout.recurrent_staging) { recurrent_staging_ = layout.recurrent_staging->bind(backing); }
    if (layout.kv_window) {
        const std::int32_t extent = layout.kv_window->tags.shape[3];
        if (extent % linear_.slot_count() != 0) {
            throw std::invalid_argument("StateImage KV window extent is inconsistent");
        }
        kv_window_layers_       = static_cast<std::uint32_t>(extent / linear_.slot_count());
        device_spec.kv_window   = KVWindowStateSpec{.layers   = kv_window_layers_,
                                                    .kv_heads = layout.kv_window->tags.shape[2]};
        kv_window_              = PagedKVWindowView{
            .k_codes  = layout.kv_window->k_codes.bind(backing),
            .v_codes  = layout.kv_window->v_codes.bind(backing),
            .k_scales = layout.kv_window->k_scales.bind(backing),
            .v_scales = layout.kv_window->v_scales.bind(backing),
            .tags     = layout.kv_window->tags.bind(backing),
        };
    }
    if (layout.dflash_local) {
        device_spec.dflash_local = DFlashLocalStateSpec{
            .layers   = static_cast<std::uint32_t>(layout.dflash_local->k.size()),
            .capacity = layout.dflash_local->capacity,
            .kv_heads = layout.dflash_local->num_kv_heads,
            .head_dim = layout.dflash_local->head_dim,
        };
    }
    if (!same_host_layout(host_layout_, plan_host_state_image(device_spec))) {
        throw std::invalid_argument("StateImage host layout does not match its device components");
    }
    if (layout.dflash_local) {
        if (layout.dflash_local->lane_capacity != linear_.slot_count()) {
            throw std::invalid_argument("StateImage components do not share one slot geometry");
        }
        dflash_local_.emplace(backing, *layout.dflash_local);
    }
}

StateImageDeviceSlotView StateImageDevicePool::slot_view(std::int32_t slot) const {
    StateImageDeviceSlotView view{
        .linear              = linear_.slot_view(slot),
        .continuation_hidden = continuation_hidden_slot(slot),
    };
    if (dflash_local_) { view.dflash_local = dflash_local_->slot_view(slot); }
    return view;
}

Tensor StateImageDevicePool::continuation_hidden_slot(std::int32_t slot) const {
    validate_slot(slot, slot_count(), "StateImage slot is out of range");
    return continuation_hidden_.slice(1, slot, 1).view({host_layout_.spec.hidden});
}

CyclicKVCache* StateImageDevicePool::dflash_local() noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

const CyclicKVCache* StateImageDevicePool::dflash_local() const noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

PagedKVWindowView StateImageDevicePool::kv_window_view(std::uint32_t layer) const {
    if (!kv_window_ || layer >= kv_window_layers_) {
        throw std::out_of_range("StateImage KV window layer is out of range");
    }
    const auto base  = static_cast<std::int32_t>(layer) * slot_count();
    const auto count = slot_count();
    return PagedKVWindowView{
        .k_codes  = kv_window_->k_codes.slice(3, base, count),
        .v_codes  = kv_window_->v_codes.slice(3, base, count),
        .k_scales = kv_window_->k_scales.slice(3, base, count),
        .v_scales = kv_window_->v_scales.slice(3, base, count),
        .tags     = kv_window_->tags.slice(3, base, count),
    };
}

PagedKVWindowView StateImageDevicePool::kv_window_slot_view(std::uint32_t layer,
                                                            std::int32_t slot) const {
    validate_slot(slot, slot_count(), "StateImage KV window slot is out of range");
    return kv_window_row(kv_window_view(layer), slot);
}

void StateImageDevicePool::zero_slot(std::int32_t slot, cudaStream_t stream) {
    validate_slot(slot, slot_count(), "StateImage zero slot is out of range");
    linear_.zero_slot(slot, stream);
    const Tensor hidden = continuation_hidden_slot(slot);
    CUDA_CHECK(cudaMemsetAsync(hidden.data, 0, hidden.bytes(), stream));
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            const Tensor k                    = view.k.slice(3, slot, 1);
            const Tensor v                    = view.v.slice(3, slot, 1);
            CUDA_CHECK(cudaMemsetAsync(k.data, 0, k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(v.data, 0, v.bytes(), stream));
        }
    }
    // A zero tag never matches (tags are odd), so clearing the tags empties the window.
    std::vector<DeviceRange> cleared;
    for (std::uint32_t layer = 0; kv_window_ && layer < kv_window_layers_; ++layer) {
        const Tensor tags = kv_window_slot_view(layer, slot).tags;
        cleared.push_back({tags.data, tags.bytes()});
    }
    zero_device_ranges(cleared, stream);
}

void StateImageDevicePool::zero_all(cudaStream_t stream) {
    linear_.zero_all(stream);
    CUDA_CHECK(cudaMemsetAsync(continuation_hidden_.data, 0, continuation_hidden_.bytes(), stream));
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            CUDA_CHECK(cudaMemsetAsync(view.k.data, 0, view.k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(view.v.data, 0, view.v.bytes(), stream));
        }
    }
    if (kv_window_) {
        CUDA_CHECK(cudaMemsetAsync(kv_window_->tags.data, 0, kv_window_->tags.bytes(), stream));
    }
}

void StateImageDevicePool::copy_slot(std::int32_t source, std::int32_t destination,
                                     cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage copy destination is out of range");
    if (source == destination) { return; }
    linear_.copy_slot(source, destination, stream);
    const Tensor source_hidden      = continuation_hidden_slot(source);
    const Tensor destination_hidden = continuation_hidden_slot(destination);
    CUDA_CHECK(cudaMemcpyAsync(destination_hidden.data, source_hidden.data,
                               destination_hidden.bytes(), cudaMemcpyDeviceToDevice, stream));
    if (dflash_local_) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
    copy_kv_window(source, destination, stream);
}

void StateImageDevicePool::copy_kv_window(std::int32_t source, std::int32_t destination,
                                          cudaStream_t stream) {
    std::vector<DeviceRangeCopy> copies;
    for (std::uint32_t layer = 0; kv_window_ && layer < kv_window_layers_; ++layer) {
        const PagedKVWindowView from = kv_window_slot_view(layer, source);
        const PagedKVWindowView to   = kv_window_slot_view(layer, destination);
        for (const auto& [f, t] : {std::pair{from.k_codes, to.k_codes}, std::pair{from.v_codes, to.v_codes},
                                   std::pair{from.k_scales, to.k_scales},
                                   std::pair{from.v_scales, to.v_scales}, std::pair{from.tags, to.tags}}) {
            copies.push_back({t.data, f.data, t.bytes()});
        }
    }
    copy_device_ranges(copies, stream);
}

void StateImageDevicePool::copy_fork_local(std::int32_t source, std::int32_t destination,
                                           cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage fork copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage fork copy destination is out of range");
    if (source == destination) { return; }
    if (dflash_local_) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
    copy_kv_window(source, destination, stream);
}

void StateImageDevicePool::copy_dflash_local(std::int32_t source, std::int32_t destination,
                                             cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage DFlash copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage DFlash copy destination is out of range");
    if (!dflash_local_) { throw std::logic_error("StateImage has no DFlash local component"); }
    if (source != destination) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
}

void StateImageDevicePool::validate_host_layout(const StateImageHostLayout* layout,
                                                const std::byte* data) const {
    if (layout == nullptr || data == nullptr || !same_host_layout(*layout, host_layout_)) {
        throw std::invalid_argument("Host and device StateImage layouts do not match");
    }
}

template <class Visit>
void StateImageDevicePool::for_each_host_component(std::int32_t slot, Visit&& visit) const {
    for (std::uint32_t layer = 0; layer < linear_.layer_count(); ++layer) {
        for_each_host_component(
            slot, StateImagePart{.kind = StateImagePart::Kind::LinearLayer, .layer = layer}, visit);
    }
    for_each_host_component(slot, StateImagePart{.kind = StateImagePart::Kind::Rest}, visit);
}

template <class Visit>
void StateImageDevicePool::for_each_host_component(std::int32_t slot, StateImagePart part,
                                                   Visit&& visit) const {
    if (part.kind == StateImagePart::Kind::LinearLayer) {
        if (part.layer >= linear_.layer_count()) {
            throw std::out_of_range("StateImage linear layer is out of range");
        }
        const Tensor conv = linear_.conv_slot(part.layer, slot);
        visit(conv.data,
              host_layout_.linear_conv.offset + part.layer * host_layout_.linear_conv_layer_bytes,
              conv.bytes(), false);
        const Tensor recurrent = linear_.recurrent_slot(part.layer, slot);
        visit(recurrent.data,
              host_layout_.linear_recurrent.offset +
                  part.layer * host_layout_.linear_recurrent_layer_bytes,
              recurrent.bytes(), true);
        return;
    }
    const Tensor hidden = continuation_hidden_slot(slot);
    visit(hidden.data, host_layout_.continuation_hidden.offset, hidden.bytes(), false);
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            const Tensor k                    = view.k.slice(3, slot, 1);
            const Tensor v                    = view.v.slice(3, slot, 1);
            visit(k.data,
                  host_layout_.dflash_local_k->offset +
                      layer * host_layout_.dflash_local_layer_bytes,
                  k.bytes(), false);
            visit(v.data,
                  host_layout_.dflash_local_v->offset +
                      layer * host_layout_.dflash_local_layer_bytes,
                  v.bytes(), false);
        }
    }
}

std::vector<KVWindowHostImage> StateImageDevicePool::kv_window_images(std::int32_t slot, std::uint32_t first,
                                                                      std::uint32_t count) const {
    std::vector<KVWindowHostImage> out;
    out.reserve(count);
    for (std::uint32_t layer = first; layer < first + count; ++layer) {
        out.push_back({.row    = kv_window_slot_view(layer, slot),
                       .offset = host_layout_.kv_window->offset + layer * host_layout_.kv_window_layer_bytes});
    }
    return out;
}

void StateImageDevicePool::require_device_form() const {
    if (packed_format(host_layout_.spec.recurrent_host) || kv_window_) {
        throw std::logic_error("a StateImage with a packed recurrent Host form or a KV window is copied in segments");
    }
}

void StateImageDevicePool::copy_to_host(std::int32_t source, HostStateImageView destination,
                                        cudaStream_t stream) const {
    validate_slot(source, slot_count(), "StateImage copy-to-host source is out of range");
    validate_host_layout(destination.layout, destination.data);
    require_device_form();
    for_each_host_component(source,
                            [&](void* device, std::size_t offset, std::size_t bytes, bool) {
                                CUDA_CHECK(cudaMemcpyAsync(byte_offset(destination.data, offset),
                                                           device, bytes, cudaMemcpyDeviceToHost,
                                                           stream));
                            });
}

void StateImageDevicePool::copy_from_host(HostStateImageConstView source, std::int32_t destination,
                                          cudaStream_t stream) {
    validate_slot(destination, slot_count(),
                  "StateImage copy-from-host destination is out of range");
    validate_host_layout(source.layout, source.data);
    require_device_form();
    for_each_host_component(destination,
                            [&](void* device, std::size_t offset, std::size_t bytes, bool) {
                                CUDA_CHECK(cudaMemcpyAsync(device, byte_offset(source.data, offset),
                                                           bytes, cudaMemcpyHostToDevice, stream));
                            });
}

namespace {

// Visits the pieces of the host byte range [offset, offset + bytes) that fall in each fixed-size
// segment of a segmented host image.
template <class Visit>
void split_segments(std::size_t offset, std::size_t bytes, std::size_t segment_bytes,
                    Visit&& visit) {
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t position = offset + done;
        const std::size_t segment  = position / segment_bytes;
        const std::size_t within   = position % segment_bytes;
        const std::size_t count    = std::min(bytes - done, segment_bytes - within);
        visit(segment, within, done, count);
        done += count;
    }
}

void validate_segments(std::size_t segment_count, std::size_t segment_bytes,
                       std::size_t image_bytes) {
    if (segment_bytes == 0 || segment_count == 0 ||
        segment_count < 1U + (image_bytes - 1U) / segment_bytes) {
        throw std::invalid_argument("segmented StateImage host copy does not cover the image");
    }
}

} // namespace

std::uint32_t StateImageDevicePool::copy_to_host_segments(std::int32_t source,
                                                          std::uint32_t frontier,
                                                          std::span<std::byte* const> segments,
                                                          std::size_t segment_bytes,
                                                          cudaStream_t stream) const {
    validate_slot(source, slot_count(), "StateImage segmented D2H source is out of range");
    validate_segments(segments.size(), segment_bytes, host_layout_.image_bytes);
    const std::optional<ops::PackedStateFormat> packed =
        packed_format(host_layout_.spec.recurrent_host);
    std::uint32_t copies = 0;
    for_each_host_component(
        source, [&](void* device, std::size_t offset, std::size_t bytes, bool recurrent) {
            const std::byte* from = static_cast<const std::byte*>(device);
            if (recurrent && packed) {
                // Packed into the staging buffer, which this stream's next copy reuses only after
                // this one has left it.
                const Tensor state(device, DType::FP32, {static_cast<std::int32_t>(bytes / 4U)});
                std::byte* staging = static_cast<std::byte*>(recurrent_staging_.data);
                ops::pack_fp32_state(state, staging, *packed, stream);
                from  = staging;
                bytes = host_layout_.linear_recurrent_layer_bytes;
            }
            split_segments(
                offset, bytes, segment_bytes,
                [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t count) {
                    CUDA_CHECK(cudaMemcpyAsync(segments[segment] + within, from + done, count,
                                               cudaMemcpyDeviceToHost, stream));
                    ++copies;
                });
        });
    if (kv_window_) {
        copies += copy_kv_windows_to_host(kv_window_images(source, 0, kv_window_layers_), frontier,
                                          segments, segment_bytes, stream);
    }
    return copies;
}

std::uint32_t StateImageDevicePool::copy_from_host_segments(std::span<const std::byte* const> segments,
                                                            std::size_t segment_bytes,
                                                            std::int32_t destination,
                                                            std::uint32_t frontier, cudaStream_t stream) {
    std::uint32_t copies = 0;
    for (std::uint32_t layer = 0; layer < linear_.layer_count(); ++layer) {
        copies += copy_from_host_segments(
            segments, segment_bytes, destination, frontier,
            StateImagePart{.kind = StateImagePart::Kind::LinearLayer, .layer = layer}, stream);
    }
    if (kv_window_) {
        copies += copy_kv_windows_from_host(kv_window_images(destination, 0, kv_window_layers_), frontier,
                                            segments, segment_bytes, stream);
    }
    return copies + copy_from_host_segments(segments, segment_bytes, destination, frontier,
                                            StateImagePart{.kind = StateImagePart::Kind::Rest}, stream);
}

std::uint32_t StateImageDevicePool::copy_from_host_segments(std::span<const std::byte* const> segments,
                                                            std::size_t segment_bytes,
                                                            std::int32_t destination,
                                                            std::uint32_t frontier, StateImagePart part,
                                                            cudaStream_t stream) {
    validate_slot(destination, slot_count(),
                  "StateImage segmented H2D destination is out of range");
    validate_segments(segments.size(), segment_bytes, host_layout_.image_bytes);
    if (part.kind == StateImagePart::Kind::KvWindow) {
        return copy_kv_windows_from_host(kv_window_images(destination, part.layer, 1), frontier, segments,
                                         segment_bytes, stream);
    }
    const std::optional<ops::PackedStateFormat> packed =
        packed_format(host_layout_.spec.recurrent_host);
    std::uint32_t copies = 0;
    for_each_host_component(
        destination, part,
        [&](void* device, std::size_t offset, std::size_t bytes, bool recurrent) {
            const bool staged = recurrent && packed;
            // The second staging column: copies from the Host run on their own stream.
            std::byte* to = staged ? static_cast<std::byte*>(recurrent_staging_.data) +
                                         host_layout_.linear_recurrent_layer_bytes
                                   : static_cast<std::byte*>(device);
            const std::size_t host_bytes =
                staged ? host_layout_.linear_recurrent_layer_bytes : bytes;
            split_segments(
                offset, host_bytes, segment_bytes,
                [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t count) {
                    CUDA_CHECK(cudaMemcpyAsync(to + done, segments[segment] + within, count,
                                               cudaMemcpyHostToDevice, stream));
                    ++copies;
                });
            if (staged) {
                Tensor state(device, DType::FP32, {static_cast<std::int32_t>(bytes / 4U)});
                ops::unpack_fp32_state(to, state, *packed, stream);
            }
        });
    return copies;
}

} // namespace infernix::models::qwen3_5
