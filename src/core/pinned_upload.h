#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <span>

namespace infernix {

// Several small uploads as one launch, at most kMaxGroupedUploads, the bytes taken at the call as upload_pinned takes them. Destinations
// must not overlap. Empty entries are skipped. A stream being captured records one node each.
struct PinnedUpload {
    void* device_dst       = nullptr;
    const void* pinned_src = nullptr;
    std::size_t bytes      = 0;
};
inline constexpr std::size_t kMaxGroupedUploads = 8;
void upload_pinned_group(std::span<const PinnedUpload> uploads, cudaStream_t stream);

// Several small results written to pinned host memory by one kernel, at most kMaxGroupedUploads, each a whole number
// of 32-bit words. They wait for no copy engine, whose queue may hold bulk expert copies. The host reads them once
// the stream has passed the launch. Empty entries are skipped. Capturable: a replay writes the same addresses.
struct PinnedResult {
    void* pinned_dst       = nullptr;
    const void* device_src = nullptr;
    std::size_t bytes      = 0;
};
void store_pinned_group(std::span<const PinnedResult> results, cudaStream_t stream);

// `rows` rows of `row_bytes`, `pitch` apart in both memories, written to pinned host memory by one kernel for the same reason.
// All three are whole numbers of 32-bit words. What lies between two rows is left alone.
void store_pinned_rows(void* pinned_dst, const void* device_src, std::size_t pitch, std::size_t row_bytes, std::size_t rows,
                       cudaStream_t stream);

} // namespace infernix
