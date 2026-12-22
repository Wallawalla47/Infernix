#include "core/copy_batch.h"

#include "core/device.h"

#include <iterator>

namespace infernix {

std::byte* host_device_address(const std::byte* host) noexcept {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, host) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return attributes.type == cudaMemoryTypeHost ? static_cast<std::byte*>(attributes.devicePointer) : nullptr;
}

bool mapped_elsewhere(const void* address) noexcept {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, address) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeHost && attributes.hostPointer == address &&
           attributes.devicePointer != nullptr && attributes.devicePointer != address;
}

bool CopyBatch::pending(const void* destination, std::size_t bytes) const {
    if (bytes == 0) { return false; }
    const auto begin = reinterpret_cast<std::uintptr_t>(destination), end = begin + bytes;
    // Overlap: the first pending range starting after `begin` starts before `end`, or the last one
    // starting at or before `begin` ends after it.
    const auto next = ranges_.upper_bound(begin);
    return (next != ranges_.end() && next->first < end) || (next != ranges_.begin() && std::prev(next)->second > begin);
}

void CopyBatch::add(void* destination, const void* source, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (!distinct_) {
        const auto begin = reinterpret_cast<std::uintptr_t>(destination), end = begin + bytes;
        if (pending(destination, bytes)) { flush(); }
        ranges_.emplace(begin, end);
    }
    destinations_.push_back(destination);
    sources_.push_back(source);
    sizes_.push_back(bytes);
}

void CopyBatch::flush() {
    if (sizes_.empty()) { return; }
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t first         = 0;
    CUDA_CHECK(cudaMemcpyBatchAsync(destinations_.data(), sources_.data(), sizes_.data(), sizes_.size(), &attributes,
                                    &first, 1, stream_));
    ++calls_;
    destinations_.clear();
    sources_.clear();
    sizes_.clear();
    ranges_.clear();
}

} // namespace infernix
