#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix {

// Existing dense Op ABI uses Weight axes directly; callers establish BF16/FP32 and layout.
inline Tensor as_dense(const Weight& weight) {
    const auto dtype = weight.qtype == QType::FP32 ? DType::FP32 : DType::BF16;
    auto* data       = const_cast<void*>(weight.qdata);
    switch (weight.ndim) {
    case 1:
        return Tensor(data, dtype, {weight.shape[0]});
    case 2:
        return Tensor(data, dtype, {weight.shape[0], weight.shape[1]});
    case 3:
        return Tensor(data, dtype, {weight.shape[0], weight.shape[1], weight.shape[2]});
    default:
        return Tensor(data, dtype,
                      {weight.shape[0], weight.shape[1], weight.shape[2], weight.shape[3]});
    }
}

// Geometry describes one complete encoded parent. Regions address its logical elements;
// padding and scale words do not belong to that element domain.
struct WeightGeometry {
    QType format       = QType::BF16;
    QuantLayout layout = QuantLayout::Contiguous;
    std::vector<std::uint64_t> shape;
    std::uint64_t elements            = 0;
    std::uint64_t bytes               = 0;
    std::uint64_t alignment           = 256;
    std::uint64_t padded_columns      = 0;
    std::uint64_t group_size          = 0;
    std::uint64_t code_bytes_per_row  = 0;
    std::uint64_t high_bytes_per_row  = 0;
    std::uint64_t scale_bytes_per_row = 0;
    std::uint64_t code_bytes          = 0;
    std::uint64_t high_offset         = 0;
    std::uint64_t high_bytes          = 0;
    std::uint64_t scale_offset        = 0;
    std::uint64_t scale_bytes         = 0;
    std::uint64_t divisor_offset      = 0;
    // Expert-bank layouts only: one expert's record bytes and its 4 KiB-aligned pitch.
    std::uint64_t record_bytes  = 0;
    std::uint64_t record_stride = 0;
    // bf16_p12 only: the escape list (u32 entries) after the row words (the scale plane).
    std::uint64_t escape_offset = 0;
    std::uint64_t escape_bytes  = 0;
};

[[nodiscard]] WeightGeometry weight_geometry(QType format, QuantLayout layout,
                                             std::span<const std::uint64_t> shape);
// A bf16_p12 [n, k] matrix holding `escapes` escaped weights (QuantLayout::P12Rows): its geometry depends
// on the data, so the packer, not the artifact, supplies the count.
// The escapes one bf16_p12 parent holds, exclusive (its 24-bit escape indices).
inline constexpr std::uint64_t kBf16P12MaxEscapes = std::uint64_t{1} << 24;
[[nodiscard]] WeightGeometry bf16_p12_geometry(std::uint64_t n, std::uint64_t k, std::uint64_t escapes);
[[nodiscard]] std::uint64_t weight_element_count(std::span<const std::uint64_t> shape);

struct WeightParent {
    WeightGeometry geometry;
    const std::byte* data      = nullptr;
    float weight_scale_divisor = 0.0F;
    // Where device code reads `data`: data itself for device memory, the mapped address for pinned
    // host memory (registered host memory may map elsewhere: WDDM), null for host-only memory.
    const std::byte* device = nullptr;
    // nvfp4_mul (nvfp4_rg16_v1 or BlockScale): the matrix's FP32 multiplier (ModelOpt weight_scale_2),
    // read from divisor_offset.
    float weight_multiplier = 0.0F;
};

struct WeightRegion {
    const WeightParent* parent = nullptr;
    std::uint64_t begin        = 0;
    std::uint64_t end          = 0;
};

struct WeightView {
    std::vector<std::uint64_t> shape;
    std::vector<WeightRegion> parts;
};

// Coalesce adjacent logical regions without moving their bytes. Fails for a gather or
// multiple parents; those remain explicit inputs for a consumer supporting that form.
[[nodiscard]] WeightRegion contiguous_weight_region(const WeightView& view);
[[nodiscard]] bool is_complete_weight(const WeightView& view);
[[nodiscard]] std::uint64_t weight_scale_offset(const WeightGeometry& geometry, std::uint64_t row,
                                                std::uint64_t group);

struct WeightRowPlanes {
    const std::byte* codes        = nullptr;
    const std::byte* high         = nullptr;
    const std::byte* scales       = nullptr;
    std::uint64_t row_begin       = 0;
    std::uint64_t row_count       = 0;
    std::uint64_t code_row_bytes  = 0;
    std::uint64_t high_row_bytes  = 0;
    std::uint64_t scale_row_bytes = 0;
    // NVFP4 keeps the parent scale base; use its row origin and block geometry.
    bool swizzled_scales = false;
};

[[nodiscard]] WeightRowPlanes weight_row_planes(const WeightRegion& region);
[[nodiscard]] Tensor weight_tensor(const WeightView& view,
                                   std::initializer_list<std::int32_t> internal_shape);
// Native Weight views include whole 128-row scale tiles of a BlockScale
// NVFP4 parent. Both planes advance together, keeping its coefficient.
// The row-scaled FP8 and MXFP8 layouts require a complete parent.
[[nodiscard]] Weight native_weight(const WeightView& view, float input_divisor = 0.0F);
// native_weight read by device code from a pinned host parent: its pointers at the parent's device
// address (WeightParent::device).
[[nodiscard]] Weight device_native_weight(const WeightView& view, float input_divisor = 0.0F);

// A routed-expert bank: nvfp4_expert_rg16_v1 (Qwen3.8-Flash-Next design §6.2), a ggml expert
// layout (ggml_expert_*_v1), fp8_expert_b128_v1 (whose tile scales follow the down rows, at
// record_bytes - 3 * (hidden / 128) * (intermediate / 128) * 2) or mxfp8_expert_rg16_v1 (528-byte
// units, the down matrix at gate_up_bytes). Pointers are in the parent's memory space; nothing is
// dereferenced.
struct ExpertBankPlanes {
    const std::byte* records     = nullptr; // expert e at records + e * record_stride
    const std::byte* device_records = nullptr; // records where device code reads them (WeightParent::device)
    const float* multipliers     = nullptr; // [experts][3]: gate, up, down weight_scale_2 (NVFP4 only)
    std::uint64_t record_bytes   = 0;
    std::uint64_t record_stride  = 0;
    std::uint64_t gate_up_bytes  = 0; // the down matrix starts here inside a record
    std::uint32_t experts        = 0;
    std::uint32_t hidden         = 0;
    std::uint32_t intermediate   = 0;
    // ggml and block-FP8 banks: the gate/up and down formats (NVFP4_MUL for nvfp4_expert_rg16_v1)
    // and their row bytes; the up rows start at intermediate * gate_row_bytes.
    QType gate_up_format         = QType::NVFP4_MUL;
    QType down_format            = QType::NVFP4_MUL;
    std::uint64_t gate_row_bytes = 0;
    std::uint64_t down_row_bytes = 0;
    // An MXFP4 bank whose down matrices the load rewrote in the tall form (ops/offloaded_sparse_moe/mxfp4_tall.h;
    // runtime/expert_offload/expert_bank.h raise_down_matrices): [experts][hidden] row references. Null: as stored.
    const std::uint8_t* tall_refs = nullptr;
};
[[nodiscard]] ExpertBankPlanes expert_bank_planes(const WeightParent& parent);
// The layout of a bank whose records are not resident (read in place by the SSD tier): records is
// null and the multipliers are the caller's copy of the bank's scale tail.
[[nodiscard]] ExpertBankPlanes expert_bank_layout(const WeightGeometry& geometry, const float* multipliers);

} // namespace infernix
