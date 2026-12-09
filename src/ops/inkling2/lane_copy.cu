// Inkling 2's lane state copy (include/infernix/ops/inkling2_lane_copy.h). A CTA copies one position of one ring, every
// head, in the ring's widest aligned unit: blockIdx.y the ring, blockIdx.x the position (newest first).

#include "infernix/ops/inkling2_lane_copy.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace infernix::ops::inkling2 {
namespace {

constexpr int kThreads = 128;

template <typename V>
__device__ __forceinline__ void copy_position(const LaneRing& r, const std::uint8_t* from, std::uint8_t* to, int slot) {
    const int per_head  = r.row_bytes / static_cast<int>(sizeof(V));
    const int total     = r.heads * per_head;
    const auto row_base = static_cast<std::int64_t>(slot) * r.row_bytes;
    for (int i = static_cast<int>(threadIdx.x); i < total; i += kThreads) {
        const int h               = i / per_head;
        const int e               = i - h * per_head;
        const std::int64_t offset = h * r.head_stride + row_base + static_cast<std::int64_t>(e) * sizeof(V);
        *reinterpret_cast<V*>(to + offset) = *reinterpret_cast<const V*>(from + offset);
    }
}

__global__ void __launch_bounds__(kThreads) lane_copy_kernel(LaneCopyArgs a) {
    const LaneRing r = a.rings[blockIdx.y];
    const int lo     = max(a.first, a.end - r.ring_rows);
    const int p      = a.end - 1 - static_cast<int>(blockIdx.x);
    if (p < lo) { return; }
    const int slot          = p % r.ring_rows;
    const std::uint8_t* src = r.base + a.source * r.lane_stride;
    std::uint8_t* dst       = r.base + a.target * r.lane_stride;
    const auto bits = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(r.base)) |
                      static_cast<std::uint64_t>(r.lane_stride) | static_cast<std::uint64_t>(r.head_stride) |
                      static_cast<std::uint64_t>(r.row_bytes);
    if ((bits & 15U) == 0) {
        copy_position<int4>(r, src, dst, slot);
    } else if ((bits & 7U) == 0) {
        copy_position<int2>(r, src, dst, slot);
    } else if ((bits & 3U) == 0) {
        copy_position<int>(r, src, dst, slot);
    } else if ((bits & 1U) == 0) {
        copy_position<short>(r, src, dst, slot);
    } else {
        copy_position<char>(r, src, dst, slot);
    }
}

} // namespace

void copy_lane_positions(const LaneCopyArgs& a, cudaStream_t stream) {
    if (a.count < 0 || (a.count > 0 && (a.rings == nullptr || a.largest_ring <= 0)) || a.source < 0 || a.target < 0 ||
        a.source == a.target || a.first < 0 || a.end < a.first) {
        throw std::invalid_argument("inkling2 copy_lane_positions: rings, two distinct lanes and positions 0 <= first <= end");
    }
    if (a.count == 0 || a.end == a.first) { return; }
    const int rows = std::min(a.end - a.first, a.largest_ring);
    lane_copy_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(a.count)), kThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::inkling2
