#pragma once

#include "core/dtype.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>

namespace infernix {

struct DeviceSpan {
    void* data        = nullptr;
    std::size_t bytes = 0;
};

// A DeviceArena allocation past the arena's capacity. A std::bad_alloc, so callers that catch one still do, whose
// what() names the request, the offset it would start at and the capacity: "bad allocation" alone said neither which
// allocation failed nor by how much (GitHub #115).
class ArenaExhausted : public std::bad_alloc {
public:
    ArenaExhausted(std::size_t requested, std::size_t offset, std::size_t capacity) noexcept;
    [[nodiscard]] const char* what() const noexcept override { return message_; }
    [[nodiscard]] std::size_t requested() const noexcept { return requested_; }
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

private:
    std::size_t requested_ = 0;
    std::size_t offset_    = 0;
    std::size_t capacity_  = 0;
    char message_[192]{};
};

// Device allocation for long-lived buffers. DeviceArena remains the suballocation primitive for
// workspaces; this type owns exactly one cudaMalloc, or none when borrowed.
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t size_bytes);
    ~DeviceBuffer();
    // A view of `span`, a range of an allocation its owner keeps and frees (this frees nothing): the buffers a
    // Program carves from its one device block, so the driver's 2 MiB pages round them once.
    [[nodiscard]] static DeviceBuffer borrowed(DeviceSpan span) noexcept;

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    // Both complete on the device before returning. Callers must first order any prior device
    // accesses to the destination range.
    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t byte_offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t byte_offset = 0) const;

    // Raw access is intentional: Tensor and Weight are non-owning views.
    void* p           = nullptr;
    std::size_t bytes = 0;

private:
    void require_range(std::size_t byte_offset, std::size_t count, const char* operation) const;

    bool owns_ = true;
};

class DeviceArena {
public:
    class Scope {
    public:
        ~Scope() noexcept;

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&&) = delete;

    private:
        friend class DeviceArena;

        explicit Scope(DeviceArena& arena) noexcept;

        DeviceArena* arena_          = nullptr;
        std::size_t saved_offset_    = 0;
        // The arena state the scope was opened in: after a reset() the saved offset names
        // another generation's layout, so the scope no longer rolls back.
        std::uint64_t saved_generation_ = 0;
    };

    explicit DeviceArena(std::size_t capacity_bytes);
    // Non-owning arena over an already allocated device region.
    explicit DeviceArena(DeviceSpan storage);
    ~DeviceArena();

    DeviceArena(const DeviceArena&)            = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&& other) noexcept;
    DeviceArena& operator=(DeviceArena&& other) noexcept;

    DeviceSpan alloc_bytes(std::size_t bytes, std::size_t align = 256);
    Tensor alloc(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t align = 256);
    [[nodiscard]] Scope scope() noexcept;
    void reset() noexcept;

    void* base() const noexcept;
    std::size_t used() const noexcept;
    std::size_t capacity() const noexcept;
    std::size_t peak_used() const noexcept;
    void reset_peak() noexcept;

private:
    void* base_       = nullptr;
    std::size_t cap_  = 0;
    std::size_t off_  = 0;
    std::size_t peak_ = 0;
    std::uint64_t generation_ = 0;
    bool owns_        = true;
};

class PinnedHostBuffer {
public:
    explicit PinnedHostBuffer(std::size_t size_bytes) : PinnedHostBuffer(size_bytes, 0) {}
    // `alignment` (a power of two, 0 for cudaMallocHost's own): data() is a multiple of it. cudaMallocHost
    // guarantees only 256 bytes (a 1 GiB buffer came back 512-byte aligned), less than unbuffered file I/O
    // needs (the prefix cache's SSD tier, 4 KiB); a larger alignment over-allocates by it.
    PinnedHostBuffer(std::size_t size_bytes, std::size_t alignment);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    void* data() const noexcept;
    std::size_t size() const noexcept;

private:
    void* raw_        = nullptr; // what cudaMallocHost returned
    void* data_       = nullptr;
    std::size_t size_ = 0;
};

using WorkspaceArena = DeviceArena;

} // namespace infernix
