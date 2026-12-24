#pragma once

// A device arena whose backing grows and shrinks at its top while its base address never moves
// (CUDA virtual memory management): one virtual range is reserved up front, and physical chunks
// are mapped or released at the top. Kernels and captured CUDA graphs may keep addresses below the
// mapped top across resizes. Not thread-safe; the owner orders every resize after the device work
// that reads the released range.

#include <cuda.h>

#include <cstddef>
#include <optional>
#include <vector>

namespace infernix {

class VmmArena {
public:
    // Reserves `reserve_bytes` (rounded up to whole chunks) of address space on `device`; maps
    // nothing. `chunk_bytes` must be a multiple of the device's allocation granularity.
    VmmArena(int device, std::size_t reserve_bytes, std::size_t chunk_bytes);
    ~VmmArena();
    VmmArena(const VmmArena&)            = delete;
    VmmArena& operator=(const VmmArena&) = delete;

    // Whether the device supports virtual memory management.
    [[nodiscard]] static bool supported(int device);

    [[nodiscard]] void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t chunk_bytes() const noexcept { return chunk_; }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_; }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return chunks_.size() * chunk_; }

    // Maps one more chunk at the top; false (nothing mapped) when the device has no memory for it.
    [[nodiscard]] bool map_chunk();
    // Releases the top chunk; the caller has finished every device access to it.
    void unmap_chunk();

private:
    int device_            = 0;
    std::size_t chunk_     = 0;
    std::size_t reserved_  = 0;
    CUdeviceptr base_      = 0;
    std::vector<CUmemGenericAllocationHandle> chunks_;
};

// A reserved virtual range with individually releasable chunks and optional runs that stay
// mapped for its lifetime (design §19.3.11). Unmapped chunks must never be
// accessed. Not thread-safe; the owner orders every unmap after the device work that reads it.
class VmmRange {
public:
    VmmRange(int device, std::size_t reserve_bytes, std::size_t chunk_bytes);
    ~VmmRange();
    VmmRange(const VmmRange&)            = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    [[nodiscard]] void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t chunk_bytes() const noexcept { return chunk_; }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_; }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return mappings_.size(); }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapped_ * chunk_; }
    [[nodiscard]] bool mapped(std::size_t chunk) const noexcept { return mappings_[chunk].handle != 0; }

    // Maps chunk `chunk`; false (nothing mapped) when the device has no memory for it.
    [[nodiscard]] bool map(std::size_t chunk);
    // Maps a fresh contiguous run as one allocation. On exhaustion returns false with nothing
    // mapped. A multi-chunk mapping can only be released as a whole, at destruction.
    [[nodiscard]] bool map_run(std::size_t first, std::size_t count);
    // Releases a single-chunk mapping; the caller has finished every device access to it.
    void unmap(std::size_t chunk);

private:
    int device_           = 0;
    std::size_t chunk_    = 0;
    std::size_t reserved_ = 0;
    std::size_t mapped_   = 0;
    CUdeviceptr base_     = 0;
    struct Mapping {
        CUmemGenericAllocationHandle handle = 0;
        std::size_t chunks = 0; // repeated across the run so no member can be partially unmapped
    };
    std::vector<Mapping> mappings_;
};

namespace testing {
// Answers every later "does the device support virtual memory management" question (VmmArena::supported,
// EvictableWeightPool::supported) with `supported`; empty asks the device again. For tests of the
// plans and allocations that fall back without it.
void set_vmm_supported(std::optional<bool> supported) noexcept;
} // namespace testing

} // namespace infernix
