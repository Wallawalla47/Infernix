#include "core/vmm_arena.h"

#include "core/cuda_vmm.h"

#include <algorithm>
#include <stdexcept>

namespace infernix {

namespace {

// Creates, maps and opens one chunk at `va`; false when the device has no memory for it. Under WDDM the
// driver may accept cuMemCreate and report the shortage only when the chunk is made resident (cuMemMap or
// cuMemSetAccess), most of all past the OS budget (--vram-past-budget), so every step's out-of-memory is
// the same answer.
bool map_device_chunk(CUdeviceptr va, std::size_t bytes, int device, CUmemGenericAllocationHandle& handle) {
    const CUmemAllocationProp prop = vmm::device_prop(device);
    const CUresult created         = cuMemCreate(&handle, bytes, &prop, 0);
    if (created == CUDA_ERROR_OUT_OF_MEMORY) { return false; }
    vmm::check(created, "cuMemCreate");
    if (const CUresult mapped = cuMemMap(va, bytes, 0, handle, 0); mapped != CUDA_SUCCESS) {
        (void)cuMemRelease(handle);
        if (mapped == CUDA_ERROR_OUT_OF_MEMORY) { return false; }
        vmm::check(mapped, "cuMemMap");
    }
    if (const CUresult access = vmm::try_set_access(va, bytes, device); access != CUDA_SUCCESS) {
        (void)cuMemUnmap(va, bytes);
        (void)cuMemRelease(handle);
        if (access == CUDA_ERROR_OUT_OF_MEMORY) { return false; }
        vmm::check(access, "cuMemSetAccess");
    }
    return true;
}

} // namespace

VmmArena::VmmArena(int device, std::size_t reserve_bytes, std::size_t chunk_bytes)
    : device_(device), chunk_(chunk_bytes) {
    if (!vmm::supported(device)) { throw std::runtime_error("VMM arena: the device lacks virtual memory management"); }
    const std::size_t granularity = vmm::granularity(device);
    if (chunk_bytes == 0 || chunk_bytes % granularity != 0) {
        throw std::invalid_argument("VMM arena: the chunk is not a multiple of the allocation granularity");
    }
    reserved_ = (reserve_bytes + chunk_ - 1) / chunk_ * chunk_;
    if (reserved_ == 0) { throw std::invalid_argument("VMM arena: nothing to reserve"); }
    vmm::check(cuMemAddressReserve(&base_, reserved_, chunk_, 0, 0), "cuMemAddressReserve");
}

VmmArena::~VmmArena() {
    // Work still queued may read or write the arena (an owner whose constructor failed after it enqueued work, before
    // its first synchronize): unmapping under it is undefined, so the device drains first. Teardown only.
    if (!chunks_.empty()) { (void)cudaDeviceSynchronize(); }
    while (!chunks_.empty()) {
        const std::size_t offset = (chunks_.size() - 1) * chunk_;
        (void)cuMemUnmap(base_ + offset, chunk_);
        (void)cuMemRelease(chunks_.back());
        chunks_.pop_back();
    }
    if (base_ != 0) { (void)cuMemAddressFree(base_, reserved_); }
}

bool VmmArena::supported(int device) { return vmm::supported(device); }

namespace testing {
void set_vmm_supported(std::optional<bool> supported) noexcept {
    vmm::forced_support().store(supported ? (*supported ? 1 : 0) : -1, std::memory_order_relaxed);
}
} // namespace testing

bool VmmArena::map_chunk() {
    if (mapped_bytes() + chunk_ > reserved_) { return false; }
    CUmemGenericAllocationHandle handle{};
    if (!map_device_chunk(base_ + mapped_bytes(), chunk_, device_, handle)) { return false; }
    chunks_.push_back(handle);
    return true;
}

VmmRange::VmmRange(int device, std::size_t reserve_bytes, std::size_t chunk_bytes)
    : device_(device), chunk_(chunk_bytes) {
    if (!vmm::supported(device)) { throw std::runtime_error("VMM range: the device lacks virtual memory management"); }
    const std::size_t granularity = vmm::granularity(device);
    if (chunk_bytes == 0 || chunk_bytes % granularity != 0) {
        throw std::invalid_argument("VMM range: the chunk is not a multiple of the allocation granularity");
    }
    reserved_ = (reserve_bytes + chunk_ - 1) / chunk_ * chunk_;
    if (reserved_ == 0) { throw std::invalid_argument("VMM range: nothing to reserve"); }
    // The handle table first: a failed allocation then leaves no address range reserved (a throwing constructor runs
    // no destructor to free it).
    mappings_.resize(reserved_ / chunk_);
    vmm::check(cuMemAddressReserve(&base_, reserved_, chunk_, 0, 0), "cuMemAddressReserve");
}

VmmRange::~VmmRange() {
    // As ~VmmArena: queued work may still use a chunk (a Program constructor that failed after map_kv_chunks enqueued the
    // chunks' zeroing, before its first synchronize), so the device drains before anything is unmapped.
    if (mapped_ != 0) { (void)cudaDeviceSynchronize(); }
    for (std::size_t chunk = 0; chunk < chunk_count();) {
        const Mapping& run = mappings_[chunk];
        if (run.handle == 0) {
            ++chunk;
            continue;
        }
        // cuMemUnmap requires the exact range of the original cuMemMap.
        (void)cuMemUnmap(base_ + chunk * chunk_, run.chunks * chunk_);
        (void)cuMemRelease(run.handle);
        chunk += run.chunks;
    }
    if (base_ != 0) { (void)cuMemAddressFree(base_, reserved_); }
}

bool VmmRange::map(std::size_t chunk) {
    if (chunk >= chunk_count()) { throw std::out_of_range("VMM range: chunk outside the reservation"); }
    return mapped(chunk) || map_run(chunk, 1);
}

bool VmmRange::map_run(std::size_t first, std::size_t count) {
    if (count == 0 || first >= chunk_count() || count > chunk_count() - first) {
        throw std::out_of_range("VMM range: invalid mapping extent");
    }
    for (std::size_t chunk = first; chunk < first + count; ++chunk) {
        if (mapped(chunk)) { throw std::logic_error("VMM range: overlapping mappings"); }
    }
    CUmemGenericAllocationHandle handle{};
    if (!map_device_chunk(base_ + first * chunk_, count * chunk_, device_, handle)) { return false; }
    std::fill_n(mappings_.data() + first, count, Mapping{handle, count});
    mapped_ += count;
    return true;
}

void VmmRange::unmap(std::size_t chunk) {
    if (chunk >= chunk_count() || !mapped(chunk)) { throw std::logic_error("VMM range: chunk not mapped"); }
    if (mappings_[chunk].chunks != 1) { throw std::logic_error("VMM range: cannot unmap part of a run"); }
    vmm::check(cuMemUnmap(base_ + chunk * chunk_, chunk_), "cuMemUnmap");
    vmm::check(cuMemRelease(mappings_[chunk].handle), "cuMemRelease");
    mappings_[chunk] = {};
    --mapped_;
}

void VmmArena::unmap_chunk() {
    if (chunks_.empty()) { throw std::logic_error("VMM arena: no chunk to release"); }
    const CUdeviceptr va = base_ + (chunks_.size() - 1) * chunk_;
    vmm::check(cuMemUnmap(va, chunk_), "cuMemUnmap");
    vmm::check(cuMemRelease(chunks_.back()), "cuMemRelease");
    chunks_.pop_back();
}

} // namespace infernix
