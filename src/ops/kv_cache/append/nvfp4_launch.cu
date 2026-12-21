#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/nvfp4_kernel.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr int kBlock = 256;

template <typename Geometry, typename CacheView, typename Metadata>
void launch_nvfp4_for(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                      Metadata metadata, const KVCacheNvfp4Window& window, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    auto* cache_k     = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cache_v     = static_cast<std::uint8_t*>(cache.v_pages.data);
    auto* scale_k     = static_cast<std::uint8_t*>(cache.k_scale_pages.data);
    auto* scale_v     = static_cast<std::uint8_t*>(cache.v_scale_pages.data);
    if (tokens >= 128 && Geometry::KVHeads == 2) {
        constexpr int TokensPerTile = 8;
        const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
        const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(Geometry::KVHeads));
        kv_cache_append_full_nvfp4_page_kernel<Geometry, Metadata><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v, scale_k,
            scale_v, tokens, window);
    } else {
        constexpr int FillWarps       = kBlock / 32;
        const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int grid = static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
        kv_cache_append_full_nvfp4_kernel<Geometry, Metadata><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v, scale_k,
            scale_v, tokens, window);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename CacheView, typename Metadata>
void dispatch_nvfp4(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                    Metadata metadata, const KVCacheNvfp4Window& window, cudaStream_t stream) {
    dispatch_kv_append_geometry(k.ne[1], [&]<class Geometry>() {
        launch_nvfp4_for<Geometry>(k, v, positions, cache, metadata, window, stream);
    });
}

// Runs `launch` with the block-table metadata of a call of one sequence.
template <class Launch>
void with_row_metadata(const PagedKVBatchLayerView& cache, const Tensor& valid_columns, const Tensor& table_rows,
                       Launch launch) {
    const auto* tables = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* rows   = static_cast<const std::int32_t*>(table_rows.data);
    if (rows == nullptr) {
        launch(PagedKVDirectMetadata{tables});
    } else if (valid_columns.data == nullptr) {
        launch(PagedKVBatchMetadata<false>{tables, nullptr, rows, cache.block_tables.ne[0]});
    } else {
        launch(PagedKVBatchMetadata<true>{tables, static_cast<const std::int32_t*>(valid_columns.data), rows,
                                          cache.block_tables.ne[0]});
    }
}

} // namespace

void kv_cache_append_nvfp4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    dispatch_nvfp4(k, v, positions, cache, metadata, {.planes = make_kv_window_planes(cache.window)}, stream);
}

void kv_cache_append_nvfp4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream,
                                        const KVWindowStage* stage) {
    if (stage != nullptr && stage->lead != 0 && k.ne[3] != 1) {
        throw std::invalid_argument("NVFP4 append: a staged prompt call takes one sequence");
    }
    const KVCacheNvfp4Window window{.planes = make_kv_window_planes(cache.window),
                                    .stage  = stage != nullptr ? *stage : KVWindowStage{}};
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (k.ne[3] > 1) {
            const auto append = [&]<class G>() {
                const dim3 grid(div_up(k.ne[2] * G::KVHeads, 8), 1, k.ne[3]);
                kv_cache_append_full_nvfp4_kernel<G, PagedKVBatchMetadata<Masked>, true>
                    <<<grid, kBlock, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(k.data),
                        static_cast<const __nv_bfloat16*>(v.data),
                        static_cast<const std::int32_t*>(positions.data), metadata,
                        static_cast<std::uint8_t*>(cache.k_pages.data),
                        static_cast<std::uint8_t*>(cache.v_pages.data),
                        static_cast<std::uint8_t*>(cache.k_scale_pages.data),
                        static_cast<std::uint8_t*>(cache.v_scale_pages.data), k.ne[2], window);
            };
            dispatch_kv_append_geometry(k.ne[1], append);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        dispatch_nvfp4(k, v, positions, cache, metadata, window, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

void kv_window_stage_nvfp4_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                                  const PagedKVBatchLayerView& cache, const KVWindowStage& stage, std::int32_t width,
                                  bool own_columns, cudaStream_t stream) {
    if (!cache.window.present() || stage.stride != kKVWindowStageLead + width) {
        throw std::invalid_argument("NVFP4 window stage: a windowed cache and the call's stage are required");
    }
    const int rows = own_columns ? stage.stride : kKVWindowStageLead;
    dispatch_kv_append_geometry(cache.num_kv_heads, [&]<class Geometry>() {
        with_row_metadata(cache, valid_columns, table_rows, [&]<class Metadata>(Metadata metadata) {
            kv_window_stage_nvfp4_kernel<Geometry, Metadata>
                <<<div_up(2 * rows * Geometry::KVHeads, kBlock / 32), kBlock, 0, stream>>>(
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<const std::uint8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const std::uint8_t*>(cache.k_scale_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_scale_pages.data),
                    make_kv_window_planes(cache.window), stage, width, own_columns);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void kv_window_commit_nvfp4_launch(const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                                   const PagedKVBatchLayerView& cache, const KVWindowStage& stage,
                                   std::int32_t width, cudaStream_t stream) {
    if (!cache.window.present() || stage.stride != stage.lead + width) {
        throw std::invalid_argument("NVFP4 window commit: a windowed cache and the call's stage are required");
    }
    dispatch_kv_append_geometry(cache.num_kv_heads, [&]<class Geometry>() {
        with_row_metadata(cache, valid_columns, table_rows, [&]<class Metadata>(Metadata metadata) {
            kv_window_commit_nvfp4_kernel<Geometry, Metadata>
                <<<div_up(2 * kKVWindowSlots * Geometry::KVHeads, kBlock / 32), kBlock, 0, stream>>>(
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    make_kv_window_planes(cache.window), stage, width);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
