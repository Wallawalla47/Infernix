#include "ops/context_kv_materialize/launch.h"
#include "ops/context_kv_materialize/device_layers.cuh"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

#include <algorithm>

namespace infernix::ops::detail {
namespace {
constexpr int kHidden = 6656, kHeads = 8, kRows = 2 * kHeads * kHeadDim; // key rows, then value rows

// One CTA a column and layer, one warp a head: the key's norm, rotation and BF16 store, the value's FP16 store.
__global__ __launch_bounds__(kHeads * 32) void context_kv_nvfp4_store_kernel(
    const __nv_bfloat16* __restrict__ projected, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ slots, DeviceLayers layers,
    int first_layer, int columns, int width, int min_count, int max_count) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x), batch = column / width;
    const int count  = counts[batch];
    if (count < min_count || count > max_count || column % width >= count) { return; }
    const int head   = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const auto layer = layers.layer[first_layer + static_cast<int>(blockIdx.y)];
    const auto* row  = projected + static_cast<std::int64_t>(kRows) * (column + static_cast<std::int64_t>(columns) * blockIdx.y);

    const auto* value = reinterpret_cast<const __nv_bfloat162*>(row + (kHeads + head) * kHeadDim);
    const auto slot   = static_cast<std::int64_t>(kHeadDim) *
                      ((positions[column] & layer.capacity_mask) +
                       static_cast<std::int64_t>(layer.padded_capacity) * (head + layers.kv_heads * slots[batch]));
    auto* stored = reinterpret_cast<__half2*>(layer.cache_v + slot);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float2 v            = __bfloat1622float2(value[lane + 32 * half]);
        stored[lane + 32 * half]  = __floats2half2_rn(v.x, v.y);
    }
    const auto* source = reinterpret_cast<const __nv_bfloat162*>(row + head * kHeadDim);
    const float2 low = __bfloat1622float2(source[lane]), high = __bfloat1622float2(source[lane + 32]);
    store_key_pair(low, high, layers, layer, positions, slots, column, width, head);
}

template <class Schedule>
using Instance = Nvfp4ScheduleInstance<Schedule, kHidden>;

void project(const Nvfp4A16Operands& p, __nv_bfloat16* out, cudaStream_t stream) {
    const LinearBf16Output output{out, kRows};
    const LinearIdentityEpilogue identity{};
    if (p.tokens == 1) {
        using Gemv = Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
        launch_nvfp4_a16_gemv<Instance<Gemv>>(p, output, identity, stream);
    } else if (p.tokens <= 8) {
        launch_nvfp4_a16_sliced_k_mma<Instance<Nvfp4SlicedInstance<8, 8, 2>>>(p, output, identity, stream);
    } else if (p.tokens <= 16) {
        launch_nvfp4_a16_sliced_k_mma<Instance<Nvfp4SlicedInstance<16, 8, 2>>>(p, output, identity, stream);
    } else if (p.tokens <= 32) {
        launch_nvfp4_a16_sliced_k_mma<Instance<Nvfp4SlicedInstance<32, 4, 2>>>(p, output, identity, stream);
    } else if (p.tokens <= 64) {
        launch_nvfp4_a16_mma<Instance<Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>>(p, output, identity, stream);
    } else {
        launch_nvfp4_a16_mma<Instance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>>(p, output, identity, stream);
    }
}
} // namespace

void context_kv_materialize_nvfp4_launch(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    std::span<const ContextKVMaterializeLayerView> layers, const std::array<double, 64>& inv_frequency,
    float epsilon, ContextKVMaterializeExecutionEnvelope envelope, const Tensor& projected, cudaStream_t stream) {
    const DeviceLayers device_layers = make_device_layers(layers, inv_frequency, epsilon);
    const int columns = projected.ne[1], group = projected.ne[2], count = static_cast<int>(layers.size());
    auto* out = static_cast<__nv_bfloat16*>(projected.data);
    for (int first = 0; first < count; first += group) {
        const int live = std::min(group, count - first);
        // A round's few columns: one layer's 128 tiles would not fill the GPU.
        const bool together = columns > 1 && columns <= 16 && live <= Nvfp4BankedRows::kMaxBanks;
        if (together) {
            Nvfp4BankedRows banks{};
            banks.banks = live;
            for (int l = 0; l < live; ++l) {
                const Weight& key = layers[static_cast<std::size_t>(first + l)].key_weight;
                banks.codes[l]    = static_cast<const std::uint8_t*>(key.qdata);
                banks.scales[l]   = static_cast<const std::uint8_t*>(key.scales);
                banks.alpha[l]    = nvfp4_a16_alpha(key);
            }
            const Nvfp4A16Operands p{static_cast<const __nv_bfloat16*>(context.data), banks.codes[0], banks.scales[0], kRows, kHidden, columns,
                                     banks.alpha[0]};
            const LinearBf16Output output{out, kRows};
            if (columns <= 8) {
                launch_nvfp4_a16_sliced_k_mma<Instance<Nvfp4SlicedRowsInstance<8, 8, 2, 2, 2>>>(p, output, LinearIdentityEpilogue{}, stream, banks);
            } else {
                launch_nvfp4_a16_sliced_k_mma<Instance<Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>>>(p, output, LinearIdentityEpilogue{}, stream, banks);
            }
        }
        for (int l = 0; l < live && !together; ++l) {
            const Weight& key = layers[static_cast<std::size_t>(first + l)].key_weight;
            project({static_cast<const __nv_bfloat16*>(context.data), static_cast<const std::uint8_t*>(key.qdata),
                     static_cast<const std::uint8_t*>(key.scales), kRows, kHidden, columns, nvfp4_a16_alpha(key)},
                    out + static_cast<std::int64_t>(kRows) * columns * l, stream);
        }
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(columns, live), dim3(kHeads * 32), 0, stream}, context_kv_nvfp4_store_kernel,
            static_cast<const __nv_bfloat16*>(projected.data), static_cast<const int*>(positions.data),
            static_cast<const int*>(counts.data), static_cast<const int*>(state_slots.data), device_layers, first, columns,
            context.ne[1], static_cast<int>(envelope.min_count), static_cast<int>(envelope.max_count)));
    }
}
} // namespace infernix::ops::detail
