#include "core/weight.h"
#include "infernix/ops/context_kv_materialize.h"

#include "core/layout.h"
#include "ops/common/dflash_rope_table.h"
#include "ops/context_kv_materialize/launch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

// The registered context widths: Qwen3.8-27B's DFlash2 (5120), Qwen3.8-Flash-Next's (2560),
// Qwen3.5-122B-A10B's (3072), Inkling 2 Mini's (2304) and Qwen4-35B-A3B's (2048), in Q8; Muse Glimmer 1.5's (6656),
// in NVFP4.
constexpr std::int32_t kNvfp4Hidden = 6656;
bool registered_hidden(std::int32_t hidden) {
    return hidden == 5120 || hidden == 2560 || hidden == 3072 || hidden == 2304 || hidden == 2048 ||
           hidden == kNvfp4Hidden;
}
constexpr std::int32_t kHeadDim    = 128;
// The registered K/V head counts: 8 (every drafter before Qwen4-35B-A3B's) and 2 (Qwen4-35B-A3B's).
bool registered_kv_heads(std::int32_t heads) { return heads == 8 || heads == 2; }
// The widest single-request prefill block, and the smallest ring (DFlash2's trained window).
constexpr std::int32_t kCapacity   = 2048;
// The ring capacities: DFlash2's 2048 (Mistral 5 Nano's 4096 and 16384) and the DSpine drafter's 2048, 4096 or 8192.
bool registered_capacity(std::uint32_t capacity) {
    return capacity == 2048 || capacity == 4096 || capacity == 8192 || capacity == 16384;
}
// The widest multi-request append: every row of an ngram copy round of 63 drafts.
constexpr std::int32_t kBatchedWidth = 64;
constexpr const char* kOp          = "context_kv_materialize";

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1,
                    std::int32_t n2, std::int32_t n3, std::size_t alignment, const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 ||
        tensor.ne[3] != n3 || !tensor.is_contiguous() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid " + name);
    }
}

void require_weight(const Weight& weight, std::int32_t hidden, std::int32_t kv_heads, const char* name) {
    const std::int32_t kKVSize = kv_heads * kHeadDim;
    const std::uint64_t code_bytes =
        static_cast<std::uint64_t>(kKVSize) * static_cast<std::uint64_t>(hidden);
    const std::uint64_t scale_bytes =
        static_cast<std::uint64_t>(kKVSize) * static_cast<std::uint64_t>(hidden / 32) * 2U;
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group != 32 || weight.group_size != 32 ||
        weight.ndim != 2 || weight.n != kKVSize || weight.k != hidden ||
        weight.shape[0] != kKVSize || weight.shape[1] != hidden ||
        weight.padded_shape[0] != kKVSize || weight.padded_shape[1] != hidden ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < code_bytes + scale_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 4)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid " + name);
    }
}

// A layer's key and value rows: one run of its NVFP4 Q/K/V parent, the keys first.
void require_nvfp4_weights(const ContextKVMaterializeLayerView& layer) {
    constexpr std::int32_t kRows      = 8 * kHeadDim;
    constexpr std::size_t kCodeBytes  = static_cast<std::size_t>(kRows) * kNvfp4Hidden / 2;
    constexpr std::size_t kScaleBytes = static_cast<std::size_t>(kRows) * kNvfp4Hidden / 16;
    const Weight &k = layer.key_weight, &v = layer.value_weight;
    for (const Weight* w : {&k, &v}) {
        if (w->qtype != QType::NVFP4 || w->layout != QuantLayout::BlockScaleK16M128x4 || w->n != kRows ||
            w->k != kNvfp4Hidden || !detail::valid_nvfp4_coefficient(*w) || !aligned_to(w->qdata, 16) ||
            !aligned_to(w->scales, 16)) {
            throw std::invalid_argument("context_kv_materialize: invalid NVFP4 key or value weight");
        }
    }
    if (static_cast<const std::byte*>(v.qdata) != static_cast<const std::byte*>(k.qdata) + kCodeBytes ||
        static_cast<const std::byte*>(v.scales) != static_cast<const std::byte*>(k.scales) + kScaleBytes ||
        detail::nvfp4_a16_alpha(v) != detail::nvfp4_a16_alpha(k)) {
        throw std::invalid_argument("context_kv_materialize: NVFP4 key and value rows must follow one another in one parent");
    }
}

// The columns an NVFP4 call projects: one request's committed prefix, or every column of several.
std::int32_t nvfp4_columns(std::int32_t width, std::int32_t batch, std::int32_t max_count) {
    return batch == 1 ? max_count : width * batch;
}

template <class Allocator>
Tensor allocate_nvfp4_projection(Allocator& allocator, std::int32_t columns, std::int32_t layers) {
    return allocator.alloc(DType::BF16, {16 * kHeadDim, columns, detail::context_kv_nvfp4_group(columns, layers)});
}

void require_profile(std::int32_t width, std::int32_t batch, std::int32_t most) {
    if (batch < 1 || batch > most || width < 1) {
        throw std::invalid_argument("context_kv_materialize: invalid W/B");
    }
    if (width <= kBatchedWidth) return;
    if (batch == 1 && width <= kCapacity) return;
    throw std::invalid_argument("context_kv_materialize: unsupported W/B profile");
}

void require_interval(std::int32_t batch, std::int32_t most, std::int32_t min_width, std::int32_t max_width) {
    if (batch < 1 || batch > most || min_width < 1 || max_width < min_width) {
        throw std::invalid_argument("context_kv_materialize workspace: invalid interval");
    }
    if (batch == 1) {
        if (max_width > kCapacity) {
            throw std::invalid_argument("context_kv_materialize workspace: W exceeds 2048");
        }
        return;
    }
    if (max_width > kBatchedWidth) {
        throw std::invalid_argument("context_kv_materialize workspace: batched W exceeds 64");
    }
}

template <class Allocator>
Tensor allocate_key_scratch(Allocator& allocator, std::int32_t kv_heads, std::int32_t columns, std::int32_t layers) {
    return allocator.alloc(DType::FP32, {kv_heads * kHeadDim, columns, layers});
}

std::size_t key_scratch_capacity(std::int32_t kv_heads, std::int32_t columns, std::int32_t layers) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_key_scratch(layout, kv_heads, columns, layers);
    return layout.peak_bytes(1);
}

void validate_cache(const CyclicKVCacheLayerView& cache, std::int32_t padded, std::int32_t kv_heads,
                    std::int32_t lane_capacity) {
    if (!registered_capacity(cache.capacity) ||
        cache.padded_capacity != static_cast<std::uint32_t>(padded) ||
        cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim ||
        cache.lane_capacity != lane_capacity || padded < static_cast<std::int32_t>(cache.capacity) ||
        lane_capacity <= 0) {
        throw std::invalid_argument("context_kv_materialize: invalid cyclic cache geometry");
    }
    require_tensor(cache.k, DType::BF16, kHeadDim, padded, kv_heads, lane_capacity, 16, "cache K");
    require_tensor(cache.v, DType::FP16, kHeadDim, padded, kv_heads, lane_capacity, 16, "cache V");
}

} // namespace

std::size_t context_kv_materialize_workspace_capacity_bytes(std::int32_t layers, std::int32_t kv_heads,
                                                            std::int32_t batch_size, std::int32_t min_width,
                                                            std::int32_t max_width, QType qtype) {
    if (layers < 0 || !context_kv_materialize_layer_count(static_cast<std::size_t>(layers))) {
        throw std::invalid_argument("context_kv_materialize workspace: the drafter has 5 or 6 layers");
    }
    if (!registered_kv_heads(kv_heads)) {
        throw std::invalid_argument("context_kv_materialize workspace: the drafter has 8 or 2 K/V heads");
    }
    require_interval(batch_size, qtype == QType::NVFP4 ? 16 : 8, min_width, max_width);
    if (qtype == QType::NVFP4) {
        if (kv_heads != 8) { throw std::invalid_argument("context_kv_materialize workspace: NVFP4 has 8 K/V heads"); }
        std::size_t capacity = 0;
        for (int count = 1; count <= max_width; ++count) {
            WorkspaceLayoutBuilder layout;
            (void)allocate_nvfp4_projection(layout, count * batch_size, layers);
            capacity = std::max(capacity, layout.peak_bytes(1));
        }
        return capacity;
    }
    if (qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("context_kv_materialize workspace: the K/V weights are Q8 or NVFP4");
    }
    std::size_t capacity = 0;
    // Every W admits max_count=0..W. Thus max_width includes the envelopes of all smaller W,
    // including scratch-requiring routes below the fully fused interval.
    for (int count = 1; count <= max_width; ++count) {
        const int columns = count * batch_size;
        if (detail::context_kv_materialize_uses_scratch(
                detail::context_kv_materialize_route(columns)))
            capacity = std::max(capacity, key_scratch_capacity(kv_heads, columns, layers));
    }
    return capacity;
}

void context_kv_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    std::span<const ContextKVMaterializeLayerView> layers,
    float rope_theta, ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace,
    cudaStream_t stream, float epsilon) {
    const std::int32_t hidden = context.ne[0];
    const std::int32_t width  = context.ne[1];
    const std::int32_t batch  = context.ne[2];
    if (!registered_hidden(hidden)) {
        throw std::invalid_argument("context_kv_materialize: H must be 5120, 2560, 3072, 2304, 2048 or 6656");
    }
    if (!(rope_theta > 1.0F) || !std::isfinite(rope_theta)) {
        throw std::invalid_argument("context_kv_materialize: theta must be finite and above 1");
    }
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("context_kv_materialize: epsilon must be positive and finite");
    }
    if (!context_kv_materialize_layer_count(layers.size())) {
        throw std::invalid_argument("context_kv_materialize: the drafter has 5 or 6 layers");
    }
    require_profile(width, batch, hidden == kNvfp4Hidden ? 16 : 8);
    require_tensor(context, DType::BF16, hidden, width, batch, 1, 16, "context");
    require_tensor(positions, DType::I32, width, batch, 1, 1, alignof(std::int32_t), "positions");
    require_tensor(counts, DType::I32, batch, 1, 1, 1, alignof(std::int32_t), "counts");
    require_tensor(state_slots, DType::I32, batch, 1, 1, 1, alignof(std::int32_t), "state slots");
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(width) ||
        envelope.max_count > static_cast<std::uint32_t>(kCapacity)) {
        throw std::invalid_argument("context_kv_materialize: invalid execution envelope");
    }

    const std::int32_t lane_capacity = layers.front().cache.lane_capacity;
    const std::int32_t kv_heads      = layers.front().cache.num_kv_heads;
    if (!registered_kv_heads(kv_heads)) {
        throw std::invalid_argument("context_kv_materialize: the caches hold 8 or 2 K/V heads");
    }
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const ContextKVMaterializeLayerView& layer = layers[index];
        if (hidden == kNvfp4Hidden) {
            require_nvfp4_weights(layer);
        } else {
            require_weight(layer.key_weight, hidden, kv_heads, "key weight");
            require_weight(layer.value_weight, hidden, kv_heads, "value weight");
        }
        require_tensor(layer.key_norm_weight, DType::BF16, kHeadDim, 1, 1, 1, 4, "key norm weight");
        if (layer.cache.padded_capacity > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("context_kv_materialize: padded capacity exceeds int32");
        }
        validate_cache(layer.cache, static_cast<std::int32_t>(layer.cache.padded_capacity), kv_heads, lane_capacity);
        // A wider call would write one slot twice.
        if (envelope.max_count > layer.cache.capacity) {
            throw std::invalid_argument("context_kv_materialize: more columns than a layer's ring holds");
        }
    }

    if (hidden == kNvfp4Hidden && kv_heads != 8) {
        throw std::invalid_argument("context_kv_materialize: the NVFP4 drafter has 8 K/V heads");
    }
    if (envelope.max_count == 0) return;
    // theta^(-2j/128): the stored words of the 1e7 table, else prepare_rope's (so these keys rotate
    // exactly as a prepared rmsnorm_rope rotates the query block's).
    static constexpr std::array<double, 64> k1e7{INFERNIX_DFLASH_ROPE_1E7_INV_FREQUENCY};
    std::array<double, 64> inv_frequency = k1e7;
    if (rope_theta != 1.0e7F) {
        for (int pair = 0; pair < 64; ++pair) {
            inv_frequency[static_cast<std::size_t>(pair)] =
                std::pow(static_cast<double>(rope_theta), -2.0 * pair / kHeadDim);
        }
    }
    auto scope = workspace.scope();
    if (hidden == kNvfp4Hidden) {
        const Tensor projected = allocate_nvfp4_projection(
            workspace, nvfp4_columns(width, batch, static_cast<std::int32_t>(envelope.max_count)),
            static_cast<std::int32_t>(layers.size()));
        detail::context_kv_materialize_nvfp4_launch(context, positions, counts, state_slots, layers, inv_frequency,
                                                    epsilon, envelope, projected, stream);
        return;
    }
    const int columns = envelope.max_count * batch;
    const auto route  = detail::context_kv_materialize_route(columns);
    Tensor key_scratch;
    if (detail::context_kv_materialize_uses_scratch(route))
        key_scratch = allocate_key_scratch(workspace, kv_heads, columns, static_cast<std::int32_t>(layers.size()));
    detail::context_kv_materialize_launch(context, positions, counts, state_slots, layers,
                                          inv_frequency, epsilon, envelope, route, key_scratch, stream);
}

} // namespace infernix::ops
