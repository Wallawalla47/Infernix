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
inline constexpr std::size_t kMaxGroupedUploads = 4;
void upload_pinned_group(std::span<const PinnedUpload> uploads, cudaStream_t stream);

} // namespace infernix
