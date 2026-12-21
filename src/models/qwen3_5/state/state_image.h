#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/kv_window_image.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "core/transfer_work.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::qwen3_5 {

struct DFlashLocalStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
};

// Exact recent-key window of the vector-quantized KV formats (core/paged_kv_storage.h): for each
// slot and attention layer (the Main Text layers, then MTP), INT8-G64 copies of rotated K/V rows,
// their group scales and slot tags (PagedKVWindowView).
struct KVWindowStateSpec {
    std::uint32_t layers  = 0;
    std::int32_t kv_heads = 0;
};

// The Host form of the linear-attention recurrent state: the pool's own bytes (exact: FP32, or FP16
// under fp16-gdn-state), or an FP32 pool's state packed by ops::pack_fp32_state (a Host copy then
// restores a rounded state).
enum class RecurrentHostFormat : std::uint8_t { Exact, Fp24, Bf16 };

struct StateImageSpec {
    LinearAttentionStatePoolSpec linear;
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
    std::optional<KVWindowStateSpec> kv_window;
    RecurrentHostFormat recurrent_host = RecurrentHostFormat::Exact;
};

struct StateImageHostLayout {
    StateImageSpec spec;
    LayoutRegion linear_conv;
    std::size_t linear_conv_layer_bytes = 0;
    LayoutRegion linear_recurrent;
    std::size_t linear_recurrent_layer_bytes = 0;
    LayoutRegion continuation_hidden;
    std::optional<LayoutRegion> dflash_local_k;
    std::optional<LayoutRegion> dflash_local_v;
    std::size_t dflash_local_layer_bytes = 0;
    // One layer's window image: the rows a resume at the snapshot's frontier can read (core/kv_window_image.h).
    std::optional<LayoutRegion> kv_window;
    std::size_t kv_window_layer_bytes = 0;
    std::size_t image_bytes           = 0;
};

// Window planes of every (layer, slot): last extent layer * slot_count + slot.
struct KVWindowDeviceLayout {
    TensorRegion k_codes;
    TensorRegion v_codes;
    TensorRegion k_scales;
    TensorRegion v_scales;
    TensorRegion tags;
};

struct StateImageDeviceLayout {
    LinearAttentionStatePoolLayout linear;
    TensorRegion continuation_hidden;
    std::optional<CyclicKVCacheLayout> dflash_local;
    std::optional<KVWindowDeviceLayout> kv_window;
    // A packed Host recurrent form stages one layer's packed bytes on the Device: [bytes, 2], the
    // first for copies to the Host and the second for copies from it (one stream each).
    std::optional<TensorRegion> recurrent_staging;
    StateImageHostLayout host;
};

[[nodiscard]] TransferWork state_image_transfer_work(const StateImageHostLayout& layout);
// The sequence-local components a fork copies eagerly: DFlash local state and the KV window.
[[nodiscard]] TransferWork fork_local_transfer_work(const StateImageHostLayout& layout);

[[nodiscard]] StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                                  const StateImageSpec& spec);

struct HostStateImageView {
    std::byte* data                    = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct HostStateImageConstView {
    const std::byte* data              = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct StateImageDeviceSlotView {
    LinearAttentionStateSlotView linear;
    Tensor continuation_hidden;
    std::optional<CyclicKVCacheSlotView> dflash_local;
};

// One independently transferable part of a StateImage's Host form: one linear-attention layer's
// conv and recurrent state, one layer's KV window, or everything else (continuation hidden, DFlash local KV).
struct StateImagePart {
    enum class Kind : std::uint8_t {
        LinearLayer,
        KvWindow,
        Rest,
    };

    Kind kind           = Kind::Rest;
    std::uint32_t layer = 0; // among the linear-attention layers, or the KV window's
};

/**
 * Caller-backed fixed storage for Qwen3.6 continuation state.
 *
 * Every absolute slot contains common GDN/hidden state and, for a DFlash Program, its local cyclic
 * K/V state. The pool owns neither slot roles nor logical checkpoint identity.
 */
class StateImageDevicePool {
public:
    StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout);

    StateImageDevicePool(const StateImageDevicePool&)            = delete;
    StateImageDevicePool& operator=(const StateImageDevicePool&) = delete;
    StateImageDevicePool(StateImageDevicePool&&)                 = delete;
    StateImageDevicePool& operator=(StateImageDevicePool&&)      = delete;

    [[nodiscard]] std::int32_t slot_count() const noexcept { return linear_.slot_count(); }

    [[nodiscard]] StateImageDeviceSlotView slot_view(std::int32_t slot) const;
    [[nodiscard]] Tensor continuation_hidden_slot(std::int32_t slot) const;

    [[nodiscard]] LinearAttentionStatePool& linear() noexcept { return linear_; }

    [[nodiscard]] const LinearAttentionStatePool& linear() const noexcept { return linear_; }

    [[nodiscard]] Tensor& continuation_hidden_store() noexcept { return continuation_hidden_; }

    [[nodiscard]] const Tensor& continuation_hidden_store() const noexcept {
        return continuation_hidden_;
    }

    [[nodiscard]] CyclicKVCache* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCache* dflash_local() const noexcept;

    [[nodiscard]] bool has_kv_window() const noexcept { return kv_window_.has_value(); }
    // The Main Text attention layers, then MTP's; 0 without a window.
    [[nodiscard]] std::uint32_t kv_window_layer_count() const noexcept { return kv_window_layers_; }
    // The window planes of one attention layer for every slot (extent slot_count), or for one
    // slot (extent one).
    [[nodiscard]] PagedKVWindowView kv_window_view(std::uint32_t layer) const;
    [[nodiscard]] PagedKVWindowView kv_window_slot_view(std::uint32_t layer,
                                                        std::int32_t slot) const;

    [[nodiscard]] const StateImageHostLayout& host_layout() const noexcept { return host_layout_; }

    void zero_slot(std::int32_t slot, cudaStream_t stream);
    void zero_all(cudaStream_t stream);
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    void copy_dflash_local(std::int32_t source, std::int32_t destination,
                           cudaStream_t stream);
    // Whether a fork must copy sequence-local components before its first step (DFlash local
    // state, the KV window), and that copy.
    [[nodiscard]] bool has_fork_local() const noexcept {
        return dflash_local_.has_value() || kv_window_.has_value();
    }
    void copy_fork_local(std::int32_t source, std::int32_t destination,
                         cudaStream_t stream);
    void copy_to_host(std::int32_t source, HostStateImageView destination,
                      cudaStream_t stream) const;
    void copy_from_host(HostStateImageConstView source, std::int32_t destination,
                        cudaStream_t stream);
    // Segmented host images: the packed host image byte o lives at
    // segments[o / segment_bytes] + o % segment_bytes (fixed-size slabs of a shared pinned pool).
    // A packed recurrent Host form is packed and unpacked through the Device staging buffers:
    // every copy to the Host runs on one stream and every copy from it on another. The unsegmented
    // copies above support neither it nor a KV window. `frontier` is the position the state
    // continues at: it names the window rows the image holds (core/kv_window_image.h), so a
    // restore passes the capture's. Each returns the copy calls it issued.
    std::uint32_t copy_to_host_segments(std::int32_t source, std::uint32_t frontier,
                                        std::span<std::byte* const> segments,
                                        std::size_t segment_bytes, cudaStream_t stream) const;
    std::uint32_t copy_from_host_segments(std::span<const std::byte* const> segments,
                                          std::size_t segment_bytes, std::int32_t destination,
                                          std::uint32_t frontier, cudaStream_t stream);
    // One part of the image, so a restore can land the state a forward pass reads first ahead of
    // the rest.
    std::uint32_t copy_from_host_segments(std::span<const std::byte* const> segments,
                                          std::size_t segment_bytes, std::int32_t destination,
                                          std::uint32_t frontier, StateImagePart part,
                                          cudaStream_t stream);

private:
    void validate_host_layout(const StateImageHostLayout* layout, const std::byte* data) const;

    LinearAttentionStatePool linear_;
    Tensor continuation_hidden_;
    std::optional<CyclicKVCache> dflash_local_;
    std::optional<PagedKVWindowView> kv_window_;
    std::uint32_t kv_window_layers_ = 0;
    // [packed layer bytes, 2] for a packed recurrent Host form; empty for the exact one.
    Tensor recurrent_staging_;
    StateImageHostLayout host_layout_;

    void copy_kv_window(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    // `slot`'s windows of `count` layers from `first`, with their places in the Host image.
    [[nodiscard]] std::vector<KVWindowHostImage> kv_window_images(std::int32_t slot, std::uint32_t first,
                                                                  std::uint32_t count) const;
    // Refuses the unsegmented copies of an image whose Host form is not the Device's bytes.
    void require_device_form() const;
    // Visits every Device component of `slot` (or of one part) but the KV window, with its Host
    // image offset and whether it is a recurrent state (Host bytes per its RecurrentHostFormat).
    template <class Visit>
    void for_each_host_component(std::int32_t slot, Visit&& visit) const;
    template <class Visit>
    void for_each_host_component(std::int32_t slot, StateImagePart part, Visit&& visit) const;
};

} // namespace infernix::models::qwen3_5
