#include "core/device.h"
#include "infernix/ops/kv_cache_append.h"
#include "ops/common/memory.cuh"
#include "ops/kv_cache/kv_window.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kMaxLayers = 64;
constexpr int kBlock     = 256;

// Planes of one layer by role (0 = K, 1 = V).
struct RowPlanes {
    std::int8_t* codes[2];
    __half* scales[2];
    std::int32_t* tags;
};

struct CommitRowsArgs {
    RowPlanes from[kMaxLayers];
    RowPlanes to[kMaxLayers];
    int kv_heads, width, path, slot, first, columns;
};

RowPlanes planes_of(const PagedKVWindowView& view) {
    return {{static_cast<std::int8_t*>(view.k_codes.data), static_cast<std::int8_t*>(view.v_codes.data)},
            {static_cast<__half*>(view.k_scales.data), static_cast<__half*>(view.v_scales.data)},
            static_cast<std::int32_t*>(view.tags.data)};
}

// Grid (units / 8, layers): one warp copies one row and role with its tag.
__launch_bounds__(kBlock) __global__ void kv_window_commit_rows_kernel(const CommitRowsArgs args) {
    const int unit = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (unit >= 2 * args.columns * args.kv_heads) return;
    const int role           = unit & 1;
    const int kv_head        = (unit >> 1) % args.kv_heads;
    const int column         = (unit >> 1) / args.kv_heads;
    const std::int64_t from  = (static_cast<std::int64_t>(args.path) * args.kv_heads + kv_head) * args.width + column;
    const std::int64_t to    = (static_cast<std::int64_t>(args.slot) * args.kv_heads + kv_head) * kKVWindowSlots +
                            kv_window_slot(args.first + column);
    const RowPlanes& source      = args.from[blockIdx.y];
    const RowPlanes& destination = args.to[blockIdx.y];
    if (lane < kD256KVCacheHeadDim / 16) {
        store_vec(destination.codes[role] + to * kD256KVCacheHeadDim + 16 * lane,
                  load_vec<int4>(source.codes[role] + from * kD256KVCacheHeadDim + 16 * lane));
    }
    if (lane == 0) {
        store_vec(destination.scales[role] + to * kKVWindowGroups,
                  load_vec<int2>(source.scales[role] + from * kKVWindowGroups));
        destination.tags[2 * to + role] = source.tags[2 * from + role];
    }
}

} // namespace

void kv_window_commit_rows(std::span<const PagedKVWindowView> windows, std::span<const PagedKVWindowView> held,
                           std::int32_t path, std::int32_t slot, std::int32_t first_position, std::int32_t columns,
                           cudaStream_t stream) {
    if (windows.empty() || windows.size() != held.size() || windows.size() > kMaxLayers) {
        throw std::invalid_argument("kv_window_commit_rows: one held block for each of 1..64 windows");
    }
    CommitRowsArgs args{};
    args.kv_heads = windows[0].tags.ne[2];
    args.width    = held[0].tags.ne[1];
    args.path     = path;
    args.slot     = slot;
    args.first    = first_position;
    args.columns  = columns;
    for (std::size_t l = 0; l < windows.size(); ++l) {
        const Tensor &to = windows[l].tags, &from = held[l].tags;
        if (!windows[l].present() || !held[l].present() || to.ne[1] != kKVWindowSlots || to.ne[2] != args.kv_heads ||
            from.ne[2] != args.kv_heads || from.ne[1] != args.width || path < 0 || path >= from.ne[3] || slot < 0 ||
            slot >= to.ne[3]) {
            throw std::invalid_argument("kv_window_commit_rows: the layers' windows and held rows disagree");
        }
        args.to[l]   = planes_of(windows[l]);
        args.from[l] = planes_of(held[l]);
    }
    if (first_position < 0 || columns < 1 || columns > args.width || columns > kKVWindowRingTokens) {
        throw std::invalid_argument("kv_window_commit_rows: invalid positions");
    }
    const int units = 2 * columns * args.kv_heads;
    kv_window_commit_rows_kernel<<<dim3(static_cast<unsigned>((units + 7) / 8), static_cast<unsigned>(windows.size())),
                                   kBlock, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
