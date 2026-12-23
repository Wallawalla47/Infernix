#include "core/range_batch.h"

#include "core/device.h"

#include <algorithm>
#include <limits>

namespace infernix {

namespace {

constexpr int kThreads                = 256;
constexpr int kUnroll                 = 4;                      // 16-byte words in flight per thread
constexpr std::uint32_t kTileVectors = kThreads * kUnroll * 2; // a CTA's share of a range: 32 KiB

// The launch's ranges in tiles: range i's tiles are the CTAs [first_tile[i], first_tile[i + 1]).
struct Ranges {
    uint4* destination[kRangesPerLaunch];
    const uint4* source[kRangesPerLaunch]; // unread by a clear
    std::uint32_t vectors[kRangesPerLaunch];
    std::uint32_t first_tile[kRangesPerLaunch];
    std::uint32_t count;
};

template <bool Zero>
__global__ void __launch_bounds__(kThreads) device_ranges_kernel(const __grid_constant__ Ranges ranges) {
    std::uint32_t low = 0, high = ranges.count; // the last range whose first tile is at or before this CTA
    while (high - low > 1) {
        const std::uint32_t middle = (low + high) / 2;
        if (ranges.first_tile[middle] <= blockIdx.x) {
            low = middle;
        } else {
            high = middle;
        }
    }
    const std::uint32_t begin = (blockIdx.x - ranges.first_tile[low]) * kTileVectors;
    const std::uint32_t end   = min(ranges.vectors[low], begin + kTileVectors);
    uint4* const dst          = ranges.destination[low];
    const uint4* const src    = ranges.source[low];
    std::uint32_t i           = begin + threadIdx.x;
    if constexpr (Zero) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (; i < end; i += kThreads) { dst[i] = zero; }
    } else {
        for (; i + (kUnroll - 1) * kThreads < end; i += kUnroll * kThreads) {
            uint4 v[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) { v[u] = src[i + u * kThreads]; }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) { dst[i + u * kThreads] = v[u]; }
        }
        for (; i < end; i += kThreads) { dst[i] = src[i]; }
    }
}

// Launches the pending ranges.
template <bool Zero>
void launch(Ranges& ranges, std::uint32_t& tiles, cudaStream_t stream) {
    if (ranges.count == 0) { return; }
    device_ranges_kernel<Zero><<<tiles, kThreads, 0, stream>>>(ranges);
    CUDA_CHECK(cudaGetLastError());
    ranges.count = 0;
    tiles        = 0;
}

template <bool Zero>
void add(Ranges& ranges, std::uint32_t& tiles, void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) { return; }
    if ((reinterpret_cast<std::uintptr_t>(destination) | reinterpret_cast<std::uintptr_t>(source) | bytes) % 16 != 0 ||
        bytes / 16 > std::numeric_limits<std::uint32_t>::max() - kTileVectors) {
        if constexpr (Zero) {
            CUDA_CHECK(cudaMemsetAsync(destination, 0, bytes, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (ranges.count == kRangesPerLaunch) { launch<Zero>(ranges, tiles, stream); }
    const auto vectors               = static_cast<std::uint32_t>(bytes / 16);
    ranges.destination[ranges.count] = static_cast<uint4*>(destination);
    ranges.source[ranges.count]      = static_cast<const uint4*>(source);
    ranges.vectors[ranges.count]     = vectors;
    ranges.first_tile[ranges.count]  = tiles;
    ++ranges.count;
    tiles += (vectors + kTileVectors - 1) / kTileVectors;
}

} // namespace

void copy_device_ranges(std::span<const DeviceRangeCopy> copies, cudaStream_t stream) {
    Ranges ranges;
    ranges.count        = 0;
    std::uint32_t tiles = 0;
    for (const DeviceRangeCopy& copy : copies) { add<false>(ranges, tiles, copy.destination, copy.source, copy.bytes, stream); }
    launch<false>(ranges, tiles, stream);
}

void zero_device_ranges(std::span<const DeviceRange> cleared, cudaStream_t stream) {
    Ranges ranges;
    ranges.count        = 0;
    std::uint32_t tiles = 0;
    for (const DeviceRange& range : cleared) { add<true>(ranges, tiles, range.data, nullptr, range.bytes, stream); }
    launch<true>(ranges, tiles, stream);
}

} // namespace infernix
