#include "core/arena.h"
#include "core/page_lock_limit.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace infernix {
namespace {

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::uintptr_t checked_add_uintptr(std::uintptr_t a, std::size_t b) {
    if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
        throw std::overflow_error("arena address arithmetic overflow");
    }
    return a + b;
}

std::uintptr_t align_up_addr(std::uintptr_t addr, std::size_t align) {
    const std::size_t mask         = align - 1;
    const std::uintptr_t with_mask = checked_add_uintptr(addr, mask);
    return with_mask & ~static_cast<std::uintptr_t>(mask);
}

void free_device(void*& ptr) noexcept {
    if (ptr != nullptr) {
        report_cuda_cleanup_failure("cudaFree", cudaFree(ptr));
        ptr = nullptr;
    }
}

void free_pinned(void*& ptr) noexcept {
    if (ptr != nullptr) {
        report_cuda_cleanup_failure("cudaFreeHost", cudaFreeHost(ptr));
        ptr = nullptr;
    }
}

// testing::arm_arena_exhausted_here: this thread's countdown (0: disarmed), valid while the generation it was armed in
// is current (testing::disarm_arena_exhausted_everywhere starts a new one). Read only while armed: production threads,
// never armed, pay the one countdown test.
thread_local std::uint64_t t_arena_fault_countdown  = 0;
thread_local std::uint64_t t_arena_fault_generation = 0;
std::atomic<std::uint64_t> g_arena_fault_generation{0};
std::atomic<std::uint64_t> g_arena_fault_injections{0};

// True when this allocation is the one an armed countdown injects a failure at.
bool arena_fault_injected() noexcept {
    if (t_arena_fault_countdown == 0) [[likely]] { return false; }
    if (t_arena_fault_generation != g_arena_fault_generation.load(std::memory_order_acquire)) {
        t_arena_fault_countdown = 0; // disarmed from another thread
        return false;
    }
    if (--t_arena_fault_countdown != 0) { return false; }
    g_arena_fault_injections.fetch_add(1, std::memory_order_relaxed);
    return true;
}

} // namespace

ArenaExhausted::ArenaExhausted(std::size_t requested, std::size_t offset, std::size_t capacity, bool injected) noexcept
    : requested_(requested), offset_(offset), capacity_(capacity) {
    // alloc_bytes has checked that offset + requested does not overflow.
    const std::size_t short_by = offset + requested > capacity ? offset + requested - capacity : 0;
    if (injected) {
        std::snprintf(message_, sizeof(message_),
                      "workspace arena exhausted: %zu bytes asked at offset %zu of a %zu-byte arena (injected by a test)",
                      requested, offset, capacity);
    } else {
        std::snprintf(message_, sizeof(message_),
                      "workspace arena exhausted: %zu bytes asked at offset %zu of a %zu-byte arena (%.1f MiB short)",
                      requested, offset, capacity, static_cast<double>(short_by) / (1024.0 * 1024.0));
    }
}

ArenaExhausted::ArenaExhausted(const ArenaExhausted& from, const char* context) noexcept
    : requested_(from.requested_), offset_(from.offset_), capacity_(from.capacity_) {
    std::snprintf(message_, sizeof(message_), "%s%s", context != nullptr ? context : "", from.message_);
}

namespace testing {
void arm_arena_exhausted_here(std::uint64_t after) noexcept {
    t_arena_fault_generation = g_arena_fault_generation.load(std::memory_order_acquire);
    t_arena_fault_countdown  = after;
}
void disarm_arena_exhausted_everywhere() noexcept { g_arena_fault_generation.fetch_add(1, std::memory_order_acq_rel); }
std::uint64_t arena_exhausted_injections() noexcept { return g_arena_fault_injections.load(std::memory_order_relaxed); }
} // namespace testing

namespace {
// A shortage keeps its kind, so one inside a unit costs the running requests and not the Engine (IC-D314).
[[noreturn]] void throw_allocation_failed(std::size_t bytes, cudaError_t err) {
    const std::string what = cuda_error_message(("cudaMalloc of " + std::to_string(bytes) + " bytes failed").c_str(), err);
    if (err == cudaErrorMemoryAllocation) { throw DeviceMemoryExhausted(what); }
    throw std::runtime_error(what);
}
} // namespace

DeviceBuffer::DeviceBuffer(std::size_t size_bytes) : bytes(size_bytes) {
    if (bytes == 0) { return; }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        // The failure is also the runtime's last error: consumed here, it is reported once, by this
        // exception, and not again by the next launch's error check (which would abort a process that
        // recovered from the failed allocation; closed PR #46).
        (void)cudaGetLastError();
        throw_allocation_failed(bytes, err);
    }
    p = ptr;
}

DeviceBuffer::~DeviceBuffer() {
    if (owns_) { free_device(p); }
}

DeviceBuffer DeviceBuffer::borrowed(DeviceSpan span) noexcept {
    DeviceBuffer view;
    view.p     = span.data;
    view.bytes = span.bytes;
    view.owns_ = false;
    return view;
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes), owns_(other.owns_) {
    other.p     = nullptr;
    other.bytes = 0;
    other.owns_ = true;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    if (owns_) { free_device(p); }
    p     = other.p;
    bytes = other.bytes;
    owns_ = other.owns_;

    other.p     = nullptr;
    other.bytes = 0;
    other.owns_ = true;
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes == 0) { return; }
    const cudaError_t err = cudaMemset(p, byte_value, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemset failed", err));
    }
    // A device memset may return before it completes; settle the default stream as
    // copy_from_host does.
    const cudaError_t settled = cudaStreamSynchronize(nullptr);
    if (settled != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("device fill synchronization failed", settled));
    }
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
    require_range(byte_offset, count, "host-to-device copy");
    if (count == 0) { return; }
    void* destination     = static_cast<std::uint8_t*>(p) + byte_offset;
    const cudaError_t err = cudaMemcpy(destination, source, count, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy host-to-device failed", err));
    }
    // Pageable H2D copies may return before the device transfer completes. Settle the
    // default stream before callers submit consumers on non-blocking streams.
    const cudaError_t settled = cudaStreamSynchronize(nullptr);
    if (settled != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("host-to-device copy synchronization failed", settled));
    }
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count,
                                std::size_t byte_offset) const {
    require_range(byte_offset, count, "device-to-host copy");
    if (count == 0) { return; }
    const void* source    = static_cast<const std::uint8_t*>(p) + byte_offset;
    const cudaError_t err = cudaMemcpy(destination, source, count, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy device-to-host failed", err));
    }
}

void DeviceBuffer::require_range(std::size_t byte_offset, std::size_t count,
                                 const char* operation) const {
    if (byte_offset > bytes || count > bytes - byte_offset) {
        throw std::out_of_range(std::string(operation) + " exceeds device buffer");
    }
}

DeviceArena::Scope::Scope(DeviceArena& arena) noexcept
    : arena_(&arena), saved_offset_(arena.off_), saved_generation_(arena.generation_) {}

DeviceArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr && arena_->generation_ == saved_generation_ &&
        saved_offset_ <= arena_->off_) {
        arena_->off_ = saved_offset_;
    }
}

DeviceArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_offset_(other.saved_offset_),
      saved_generation_(other.saved_generation_) {
    other.arena_ = nullptr;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("DeviceArena capacity must be nonzero");
    }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, capacity_bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // reported by this exception only (see DeviceBuffer)
        throw_allocation_failed(capacity_bytes, err);
    }

    base_ = ptr;
    cap_  = capacity_bytes;
    off_  = 0;
}

DeviceArena::DeviceArena(DeviceSpan storage)
    : base_(storage.data), cap_(storage.bytes), owns_(false) {
    if (base_ == nullptr || cap_ == 0) {
        throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
    }
}

DeviceArena::~DeviceArena() {
    if (owns_) { free_device(base_); }
}

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), off_(other.off_), peak_(other.peak_),
      generation_(other.generation_),
      owns_(other.owns_) {
    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
    if (this == &other) { return *this; }

    if (owns_) { free_device(base_); }
    base_ = other.base_;
    cap_  = other.cap_;
    off_  = other.off_;
    peak_ = other.peak_;
    generation_ = other.generation_;
    owns_ = other.owns_;

    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
    return *this;
}

DeviceSpan DeviceArena::alloc_bytes(std::size_t bytes, std::size_t align) {
    if (base_ == nullptr) { throw std::runtime_error("DeviceArena has no backing allocation"); }
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("arena alignment must be a nonzero power of two");
    }
    if (bytes == 0) { throw std::invalid_argument("arena allocation must be nonzero"); }

    const std::uintptr_t base_addr           = reinterpret_cast<std::uintptr_t>(base_);
    const std::uintptr_t current_addr        = checked_add_uintptr(base_addr, off_);
    const std::uintptr_t aligned_addr        = align_up_addr(current_addr, align);
    const std::uintptr_t aligned_offset_addr = aligned_addr - base_addr;
    if (aligned_offset_addr > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("arena aligned offset overflows size_t");
    }
    const auto aligned_offset = static_cast<std::size_t>(aligned_offset_addr);
    if (bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
        throw std::overflow_error("arena allocation end offset overflows size_t");
    }
    const std::size_t end = aligned_offset + bytes;
    if (end > cap_) { throw ArenaExhausted(bytes, aligned_offset, cap_); }
    if (arena_fault_injected()) [[unlikely]] { throw ArenaExhausted(bytes, aligned_offset, cap_, true); }

    auto* ptr = static_cast<unsigned char*>(base_) + aligned_offset;
    off_      = end;
    if (off_ > peak_) { peak_ = off_; }
    return DeviceSpan{ptr, bytes};
}

Tensor DeviceArena::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                          std::size_t align) {
    Tensor view(nullptr, dtype, shape);
    const DeviceSpan storage = alloc_bytes(view.bytes(), align);
    return Tensor(storage.data, dtype, shape);
}

DeviceArena::Scope DeviceArena::scope() noexcept { return Scope(*this); }

void DeviceArena::reset() noexcept {
    off_ = 0;
    ++generation_;
}

void* DeviceArena::base() const noexcept { return base_; }

std::size_t DeviceArena::used() const noexcept { return off_; }

std::size_t DeviceArena::capacity() const noexcept { return cap_; }

std::size_t DeviceArena::peak_used() const noexcept { return peak_; }

void DeviceArena::reset_peak() noexcept { peak_ = off_; }

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes, std::size_t alignment) {
    if (size_bytes == 0) { throw std::invalid_argument("PinnedHostBuffer size must be nonzero"); }
    if (alignment != 0 && (alignment & (alignment - 1U)) != 0) {
        throw std::invalid_argument("PinnedHostBuffer alignment must be a power of two");
    }

    void* ptr             = nullptr;
    const std::size_t pad = alignment > 1 ? alignment : 0;
    const PageLockHold hold = reserve_page_lock(size_bytes + pad, "a page-locked host buffer");
    const cudaError_t err = cudaMallocHost(&ptr, size_bytes + pad);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // reported by this exception only (see DeviceBuffer)
        throw std::runtime_error(cuda_error_message("cudaMallocHost failed", err));
    }

    raw_ = ptr;
    data_ = ptr;
    if (pad != 0) {
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        data_              = reinterpret_cast<void*>((address + alignment - 1U) & ~(static_cast<std::uintptr_t>(alignment) - 1U));
    }
    size_ = size_bytes;
}

PinnedHostBuffer::~PinnedHostBuffer() { free_pinned(raw_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : raw_(other.raw_), data_(other.data_), size_(other.size_) {
    other.raw_  = nullptr;
    other.data_ = nullptr;
    other.size_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_pinned(raw_);
    raw_  = other.raw_;
    data_ = other.data_;
    size_ = other.size_;

    other.raw_  = nullptr;
    other.data_ = nullptr;
    other.size_ = 0;
    return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }

std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

} // namespace infernix
