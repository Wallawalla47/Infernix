#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix {

// Physical Host memory the OS can hand out now without paging: free plus reclaimable file cache
// (Windows ullAvailPhys, Linux MemAvailable). Callers that lock large Host blocks check it first,
// since pinned pages cannot be paged out and an oversized lock pushes other processes to swap.

// Copies `bytes` from `source` to `destination` with streaming (non-temporal) stores where the CPU has them (x86-64,
// both pointers 16-byte aligned and `bytes` a multiple of 16; memcpy otherwise), visible to other threads on return.
// For large background copies (the RAM tiers' moves and record fills): they then neither evict what the threads
// serving requests keep in the caches nor read each destination line first, so they take less memory bandwidth.
void copy_streaming(void* destination, const void* source, std::size_t bytes) noexcept;

// One reading of the Host memory a startup ledger plans against.
struct HostMemorySnapshot {
    std::uint64_t total_physical = 0;
    // Free now (Windows ullAvailPhys, Linux MemAvailable, lowered to what the process's cgroup still allows).
    std::uint64_t available_physical = 0;
    // Memory the OS can still commit (Windows ullAvailPageFile: the commit limit less what is
    // committed; Linux: MemAvailable plus free swap, as Linux commits lazily).
    std::uint64_t available_commit = 0;
    // This process's private committed bytes (Windows PrivateUsage, Linux VmRSS).
    std::uint64_t process_private = 0;
    // This process's resident bytes (Windows WorkingSetSize, Linux VmRSS).
    std::uint64_t process_resident = 0;
};

[[nodiscard]] HostMemorySnapshot host_memory_snapshot();
// Counts `released` bytes another process holds as available (core/released_memory.h, a plan only), up to the total.
void count_released_memory(HostMemorySnapshot& snapshot, std::uint64_t released) noexcept;

// The cgroup v2 path of a /proc/self/cgroup reading (its "0::" line), or none (cgroup v1 alone).
[[nodiscard]] std::optional<std::string> cgroup_v2_path(std::string_view proc_self_cgroup);
// This process's (/proc/self/cgroup), or the hierarchy's root "/" when it names none.
[[nodiscard]] std::string process_cgroup_v2_path();
// The memory a cgroup v2 hierarchy mounted at mount still allows the cgroup at cgroup (a path from
// cgroup_v2_path): the least memory.max less the memory in use over it and each ancestor up to the mount, so a finite
// limit on a nested service cgroup holds under an unlimited root (RX-498). In use is memory.current less the file cache
// the kernel would drop to stay under the limit (memory.stat). None when no level has a finite limit.
[[nodiscard]] std::optional<std::uint64_t> cgroup_memory_headroom(const std::string& mount, std::string_view cgroup);

// Whether this process runs inside a WSL2 virtual machine (Linux: the kernel release names Microsoft; false
// elsewhere). Every reading above is then the VM's memory, not the Windows host's: the VM grows into the host's
// RAM as the process page-locks it, and the host cannot take page-locked guest memory back.
[[nodiscard]] bool host_is_wsl() noexcept;
// The test of host_is_wsl on a kernel release string (/proc/sys/kernel/osrelease).
[[nodiscard]] bool kernel_release_is_wsl(std::string_view release) noexcept;
// Whether Windows' WDDM schedules this process's GPU work, and resets the card when some of it does not yield within two
// seconds (its default): on Windows, and under WSL2, where the card is the Windows host's.
[[nodiscard]] bool gpu_under_wddm() noexcept;
// How long Windows lets one kernel hold the GPU before it resets the driver (TdrDelay of its GraphicsDrivers key, 2 s without one).
[[nodiscard]] std::uint64_t wddm_reset_ns() noexcept;
// The same from the key's value; nullopt: it has none. A value of 0 or past a minute counts as the default or as a minute.
[[nodiscard]] constexpr std::uint64_t wddm_reset_ns(std::optional<std::uint32_t> tdr_delay_seconds) noexcept {
    const std::uint32_t seconds = tdr_delay_seconds.value_or(0) == 0 ? 2U : *tdr_delay_seconds;
    return std::uint64_t{1000000000} * (seconds > 60U ? 60U : seconds);
}

// Keeps at least `bytes` of this process resident (Windows: a hard minimum working set), so a small
// RAM reserve trims other programs before Infernix's own pageable memory. Empty on success and where
// the OS has no such control (Linux); otherwise the OS's reason (non-fatal: the caller logs it).
[[nodiscard]] std::string reserve_process_working_set(std::uint64_t bytes);

// Host memory pinned after it is filled. The block is committed pageable memory: prefault() touches
// pages (the OS zeroes a page at its first touch) and pin() then page-locks the whole block and maps
// it for the device in one call (cudaHostRegister, portable and mapped). cudaMallocHost commits,
// zeroes and locks in one serial call (0.11 s/GiB on an i9-13900K, 7 s for Qwen3.8-Flash-Next's
// experts); here threads zero the pages while a reader fills them, and the registration costs about
// 0.003 s/GiB. The device reaches the block at device_data(), which differs from data() where the
// driver cannot map the host address (WDDM).
class RegisteredHostBuffer {
public:
    explicit RegisteredHostBuffer(std::size_t bytes);
    ~RegisteredHostBuffer();
    RegisteredHostBuffer(const RegisteredHostBuffer&)            = delete;
    RegisteredHostBuffer& operator=(const RegisteredHostBuffer&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    // Writes one byte of every page of [begin, end) that nothing has written yet, so its first
    // touch (the zeroing) happens here; it must not overlap bytes already filled.
    void prefault(std::size_t begin, std::size_t end) const noexcept;
    // Page-locks and maps the block for the device; once. One registration of the whole block; when
    // the driver refuses it and `boundaries` (ascending offsets inside the block where an object
    // begins) are given, slices of at most kSliceBytes that end only at those offsets, each mapped
    // on its own (Basalt #73/#82: a Windows host refused 39.5 GiB whole and pinned it in slices).
    // Throws when a slice is refused too. `slice_bytes` is for tests.
    static constexpr std::size_t kSliceBytes = std::size_t{4} << 30;
    void pin(std::span<const std::size_t> boundaries = {}, std::size_t slice_bytes = kSliceBytes);
    // Where the device reaches byte `offset` (null before pin()). Contiguous within a slice, so an
    // object that begins at one of pin()'s boundaries reads from here to its end.
    [[nodiscard]] std::byte* device_at(std::size_t offset) const noexcept;
    [[nodiscard]] std::byte* device_data() const noexcept { return device_at(0); }
    // Registrations the block took: 1 whole, more in slices, 0 before pin().
    [[nodiscard]] std::size_t registrations() const noexcept { return slices_.size(); }

private:
    struct Slice {
        std::size_t begin  = 0;
        std::size_t bytes  = 0;
        std::byte* device = nullptr;
    };
    // Registers [begin, begin + bytes) and appends it to slices_; false when the driver refuses it.
    bool register_slice(std::size_t begin, std::size_t bytes, std::string& failure);
    void unregister() noexcept;

    std::byte* data_  = nullptr;
    std::size_t size_ = 0;
    std::vector<Slice> slices_;
};

namespace testing {
// Makes RegisteredHostBuffer::pin refuse every registration larger than `bytes` (0: none), as a
// driver that will not page-lock one large block would (sliced-pinning tests).
void refuse_next_decommit() noexcept;
void refuse_host_registrations_above(std::size_t bytes);
} // namespace testing

// Host memory kept in RAM for the CPU without page-locking it for the device: on Windows the
// process's hard minimum working set grows by its size and its pages are VirtualLock'ed; on Linux
// they are mlock'ed. The device cannot read it, so it does not count toward the limit Windows puts
// on page-locked memory (the adapter's shared system memory, VramSnapshot::shared_system). Committed
// at construction and page-aligned; locking touches (zeroes) every page. When the OS refuses the
// lock, the memory still works but may be paged out under memory pressure: lock_failure() says why.
class ResidentHostBuffer {
public:
    explicit ResidentHostBuffer(std::size_t bytes);
    ~ResidentHostBuffer();
    ResidentHostBuffer(const ResidentHostBuffer&)            = delete;
    ResidentHostBuffer& operator=(const ResidentHostBuffer&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    // Empty when every page is locked in RAM; otherwise the OS's reason.
    [[nodiscard]] const std::string& lock_failure() const noexcept { return lock_failure_; }
    // Gives the pages of [offset, offset + bytes) (page-aligned, committed) back to the OS: unlocked and decommitted
    // (Linux: dropped), and the hard minimum working set lowered by their size. Their bytes are lost; recommit them
    // before touching them again.
    // On refusal the bytes remain committed, but may no longer be locked.
    enum class Disposition { Released, BackedUnlocked, BackedLockUnknown };
    [[nodiscard]] Disposition decommit(std::size_t offset, std::size_t bytes) noexcept;
    // Commits a decommitted range again (zeroed) and locks it as the constructor does; false when the OS refuses the
    // commit (the range stays decommitted). A refused lock leaves the pages pageable (lock_failure()).
    [[nodiscard]] bool recommit(std::size_t offset, std::size_t bytes);

private:
    std::byte* data_  = nullptr;
    std::size_t size_ = 0;
    std::size_t raised_ = 0; // Windows: what the minimum working set grew by
    // Windows: of raised_, what decommitted pages left in the minimum because it could not be lowered for them; their
    // recommit raises by that much less.
    std::size_t not_lowered_ = 0;
    std::string lock_failure_;
};

// A range of this process's address space reserved with no memory behind it: nothing is committed
// and any access faults. A plan-only materialization (artifact::materialize_geometry) binds weights
// at addresses inside one, so their views have the shape and offsets a load gives them while no
// byte is read, uploaded or pinned. Zero bytes reserves nothing (data() is null).
class AddressReservation {
public:
    explicit AddressReservation(std::size_t bytes);
    ~AddressReservation();
    AddressReservation(const AddressReservation&)            = delete;
    AddressReservation& operator=(const AddressReservation&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    std::byte* data_  = nullptr;
    std::size_t size_ = 0;
};

} // namespace infernix
