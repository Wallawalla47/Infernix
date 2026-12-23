#pragma once

// Copies and clears of many device ranges of any sizes, in one kernel launch for up to kRangesPerLaunch of them. The
// driver runs a small device-to-device copy or a memset as a launch of its own and holds the host about 7.5 us for each
// (block_copy.h; one cudaMemcpyBatchAsync of them is no faster), and a KV page is a copy a plane: about 50 on
// Qwen4-35B-A3B. Copies from or to the host go through CopyBatch instead.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix {

inline constexpr std::uint32_t kRangesPerLaunch = 256;

struct DeviceRangeCopy {
    void* destination  = nullptr;
    const void* source = nullptr;
    std::size_t bytes  = 0;
};
struct DeviceRange {
    void* data        = nullptr;
    std::size_t bytes = 0;
};

// In stream order, each range's bytes. No destination overlaps another range's destination or source. Empty ranges are
// skipped; one whose addresses or size are not multiples of 16 bytes takes a driver call of its own.
void copy_device_ranges(std::span<const DeviceRangeCopy> copies, cudaStream_t stream);
// In stream order, zeros the ranges, which do not overlap; the same alignment rule.
void zero_device_ranges(std::span<const DeviceRange> ranges, cudaStream_t stream);

} // namespace infernix
