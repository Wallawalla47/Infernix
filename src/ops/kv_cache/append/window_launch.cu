#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/window_append.cuh"

#include <cstdint>
#include <stdexcept>

// A wide call's stage of exact rows (append/window_append.cuh), for NVFP4 and K8V4.

namespace infernix::ops::detail {
namespace {

constexpr int kBlock = 256;

// Runs `launch` with the head geometry and the block-table metadata of a call of one sequence.
template <class Launch>
void launch_rows(const PagedKVBatchLayerView& cache, const Tensor& valid_columns, const Tensor& table_rows,
                 Launch launch) {
    const auto* tables = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* rows   = static_cast<const std::int32_t*>(table_rows.data);
    dispatch_kv_append_geometry(cache.num_kv_heads, [&]<class Geometry>() {
        if (rows == nullptr) {
            launch.template operator()<Geometry>(PagedKVDirectMetadata{tables});
        } else if (valid_columns.data == nullptr) {
            launch.template operator()<Geometry>(
                PagedKVBatchMetadata<false>{tables, nullptr, rows, cache.block_tables.ne[0]});
        } else {
            launch.template operator()<Geometry>(PagedKVBatchMetadata<true>{
                tables, static_cast<const std::int32_t*>(valid_columns.data), rows, cache.block_tables.ne[0]});
        }
    });
}

} // namespace

void kv_window_stage_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                            const PagedKVBatchLayerView& cache, const KVWindowStage& stage, std::int32_t width,
                            bool own_columns, cudaStream_t stream) {
    if (!cache.window.present() || stage.stride != kKVWindowStageLead + width) {
        throw std::invalid_argument("KV window stage: a windowed cache and the call's stage are required");
    }
    const int rows = own_columns ? stage.stride : kKVWindowStageLead;
    launch_rows(cache, valid_columns, table_rows, [&]<class Geometry, class Metadata>(Metadata metadata) {
        const auto launch = [&]<bool Fp8Keys>() {
            kv_window_stage_kernel<Geometry, Metadata, Fp8Keys>
                <<<div_up(2 * rows * Geometry::KVHeads, kBlock / 32), kBlock, 0, stream>>>(
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<const std::uint8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const std::uint8_t*>(cache.k_scale_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_scale_pages.data), make_kv_window_planes(cache.window), stage,
                    width, own_columns);
        };
        if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void kv_window_commit_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                             const PagedKVBatchLayerView& cache, const KVWindowStage& stage, std::int32_t width,
                             cudaStream_t stream) {
    if (!cache.window.present() || stage.stride != stage.lead + width) {
        throw std::invalid_argument("KV window commit: a windowed cache and the call's stage are required");
    }
    launch_rows(cache, valid_columns, table_rows, [&]<class Geometry, class Metadata>(Metadata metadata) {
        kv_window_commit_kernel<Geometry, Metadata>
            <<<div_up(2 * kKVWindowSlots * Geometry::KVHeads, kBlock / 32), kBlock, 0, stream>>>(
                static_cast<const std::int32_t*>(positions.data), metadata, make_kv_window_planes(cache.window), stage,
                width);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
