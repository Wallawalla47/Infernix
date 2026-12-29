#pragma once

// Physical facts about one CUDA device's video memory: device-wide free memory, this process's OS
// budget (Windows WDDM, through DXGI) and whether the device drives a display. No policy: sizing
// decisions live with their owners (docs/maintainer/qwen3_8-flash-next-design.md §19.3.7).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace infernix {

enum class DisplayState : std::uint8_t {
    Headless, // no output attached and no display reported
    Attached, // an output is attached, or the driver reports an active display
    Unknown,  // neither source could tell; callers treat it as Attached
};

struct VramSnapshot {
    // cudaMemGetInfo (device-wide under WDDM); under WDDM with a DXGI budget, past the budget or with
    // several CUDA devices visible, the budget less this process's usage instead. At most physical_free
    // where NVML reads it: other programs' memory is never counted as free.
    std::size_t device_free  = 0;
    std::size_t device_total = 0;
    // Windows WDDM: this process's local-memory budget and usage (DXGI QueryVideoMemoryInfo).
    bool has_budget            = false;
    std::uint64_t local_budget = 0;
    std::uint64_t local_usage  = 0;
    // Whether local_usage is this process's device-memory use: with has_budget on Windows, and under WSL2 through
    // DXCore's budget query of the local segment, which only reports it (no WSL2 sizing reads a budget).
    bool has_local_usage = false;
    // Whether device_free is the DXGI budget less local_usage rather than cudaMemGetInfo's figure (past the
    // budget, or with several CUDA devices visible).
    bool free_from_budget = false;
    DisplayState display       = DisplayState::Unknown;
    int outputs                = -1; // DXGI outputs of the adapter; -1 unknown
    // A source opened past the budget: the bytes added to the OS budget (already included in
    // local_budget and device_free); 0 otherwise.
    std::uint64_t budget_allowance = 0;
    // Windows WDDM: the adapter's shared system memory (DXGI_ADAPTER_DESC SharedSystemMemory) and
    // this process's use of it (NON_LOCAL CurrentUsage), 0 unknown; under WSL2 the same two facts
    // through DXCore (core/dxcore_adapter.h), native Linux 0. Every byte page-locked for the
    // device (cudaHostAlloc, cudaHostRegister) counts in the usage, and page-locking fails just
    // below the shared size (RTX 5090, 95.8 GiB of RAM: shared 76.61 GiB, locking failed at 76.07
    // GiB in 64 MiB steps, the same for mapped, unmapped and registered memory; on 2026-12-11 at
    // 76.00 GiB, the driver's own allocations failing from 75.94; kPageLockMarginBytes, core/page_lock_limit.h).
    // The limit is the process's own: another process's page-locked memory does not lower it. Windows
    // sets the size, often half of RAM (80 % on that machine); the NON_LOCAL budget is not the limit.
    std::uint64_t shared_system  = 0;
    std::uint64_t nonlocal_usage = 0;
    // NVML (nvmlDeviceGetMemoryInfo_v2): the device's memory in use and free over every process, 0 unknown. Under
    // WDDM neither the budget nor cudaMemGetInfo moved while another process held 3 GiB (RTX 5090, 2026-11-17, issue
    // #68), NVML did; the source caps device_free at physical_free (since 2026-11-20).
    std::uint64_t physical_used = 0;
    std::uint64_t physical_free = 0;
};

// One device's source. query() may be called from any thread on which the device is current.
class VramBudgetSource {
public:
    virtual ~VramBudgetSource()             = default;
    [[nodiscard]] virtual VramSnapshot query() = 0;
    // A Windows event handle (HANDLE) signalled when the OS changes this process's video-memory
    // budget, or nullptr; it stays valid for the source's lifetime.
    [[nodiscard]] virtual void* change_event() { return nullptr; }
};

// The free device memory of a reading, once its sources are read. `released` (core/released_memory.h, a plan only) is
// device memory another process holds that counts as free: it comes off NVML's memory in use, and on a device without an
// OS budget off cudaMemGetInfo's (which counts every process there; under WDDM neither that figure nor the budget moves
// with another process's memory). Then device_free is at most what NVML finds free, where it could be read.
void settle_free_memory(VramSnapshot& snapshot, bool physical_known, std::uint64_t released) noexcept;

// The source for `device`: DXGI and NVML where present (both loaded or created lazily; their
// absence never fails, it only leaves fields unknown), else CUDA alone.
//
// `past_budget` (--vram-past-budget): WDDM's per-process budget withholds part of the physical
// VRAM that is allocatable at device speed (RTX 5090: budget 31,419 MiB against 32,187 MiB of
// physical memory less the driver's reserve; 640 MiB more allocated, design §19.3.8 VRAM item 2).
// The source then measures once, at open, allowance = NVML physical (total - reserved) - the
// budget - kPastBudgetMargin, and reports budget + allowance as the budget and free memory derived
// from it, as cudaMemGetInfo derives it (budget - usage). A later budget cut by the OS lowers the
// effective budget by the same amount. Memory past the budget may be demoted to system memory
// when another program needs VRAM. Without DXGI or NVML the allowance is 0. Free memory stays at most
// what NVML finds free over every process (VramSnapshot::device_free), so the allowance never takes
// another program's memory.
inline constexpr std::uint64_t kPastBudgetMargin = 128ULL << 20;
[[nodiscard]] std::unique_ptr<VramBudgetSource> open_vram_budget_source(int device, bool past_budget = false);
// Counts the changes of testing::set_vram_budget_source (0 until a test sets a source). A source kept past the call
// that opened it (core/page_lock_limit's) opens again when the count moves, so it never outlives the fake it copied.
[[nodiscard]] std::uint64_t vram_budget_source_generation() noexcept;

// A device allocation step that the driver placed partly in system memory (the Windows WDDM sysmem
// fallback) lowers device free memory by less than it allocated. The bytes of a step of `bytes`
// missing from the drop in free memory beyond `tolerance`; 0: resident.
inline constexpr std::uint64_t kSpillToleranceBytes = 32ULL << 20;
[[nodiscard]] std::uint64_t spill_shortfall(std::uint64_t free_before, std::uint64_t free_after,
                                            std::uint64_t bytes,
                                            std::uint64_t tolerance = kSpillToleranceBytes) noexcept;
// The same from this process's shared system memory use before and after the step: its rise beyond
// the `pinned_bytes` the step page-locked and `tolerance`, at most `bytes`; 0: resident.
[[nodiscard]] std::uint64_t spill_rise(std::uint64_t nonlocal_before, std::uint64_t nonlocal_after,
                                       std::uint64_t bytes, std::uint64_t pinned_bytes,
                                       std::uint64_t tolerance = kSpillToleranceBytes) noexcept;

// The same from this process's own device-memory use (DXGI / DXCore LOCAL usage) before and after
// the step: the bytes of `bytes` it did not rise by, beyond `tolerance`; 0: resident.
[[nodiscard]] std::uint64_t local_shortfall(std::uint64_t local_before, std::uint64_t local_after,
                                            std::uint64_t bytes,
                                            std::uint64_t tolerance = kSpillToleranceBytes) noexcept;

// The device memory a step that prepares CUDA Graph executables took, and what of them the driver's sysmem fallback
// placed off the device, from one source's readings before and after the step (CU-01: every family's rule).
// bytes: this process's own device-memory rise where the OS reports it (DXGI's local usage on Windows, DXCore's under
// WSL2), else the drop in free memory. Under WDDM cudaMemGetInfo's free figure is device-wide, so another program's
// allocation during the step counted as graph memory: 2026-11-18, four consecutive real tests read 44,810,240 B more
// than the same configurations ever did again; on a quiet card the two readings agree to the byte. Every allocation of
// this process still counts, so an overrun of the graphs' own is never hidden.
// spilled: under the Windows sysmem fallback the driver never reports the shortage: executables past the free device
// memory land in shared system memory, where every replay reads them over the link, and the drop in free memory misses
// them. This process's shared system memory use shows them (spill_rise), when `spill_checked` (a step that page-locks
// host memory, as offloaded experts' tiers and promotions do, raises it too) and the source reads it; else 0.
struct GraphMemoryReading {
    std::uint64_t bytes   = 0;
    std::uint64_t spilled = 0;
    // The rise of this process's shared system memory use over the step, whatever its cause (0 when unread).
    std::uint64_t shared_rise = 0;
};
[[nodiscard]] GraphMemoryReading graph_memory(const VramSnapshot& before, const VramSnapshot& after,
                                              bool spill_checked) noexcept;

// Checks device allocation steps against a source's readings. A spill is confirmed by a second
// reading, since another program or thread can change a reading during the step.
class SpillGuard {
public:
    explicit SpillGuard(VramBudgetSource& source) : source_(source) {}
    // Records free memory before a step.
    void begin() { before_ = source_.query(); }
    // The reading begin() took: what a caller decides the step against before taking it.
    [[nodiscard]] const VramSnapshot& before() const noexcept { return before_; }
    // After a step that allocated `bytes` of device memory and page-locked nothing: the bytes not
    // placed in device memory (0: resident). Where the source reads this process's own device-memory
    // (LOCAL) use (Windows, WSL2), the step's spill is that use's rise short of `bytes`: free memory is
    // the OS budget less that use, so the free drop also moved with the budget, which the OS can
    // change during the step (a display GPU at startup, issue #68), and clamps at 0 past the budget.
    // On an RTX 5090 (2026-11-19, 494 64 MiB pieces grown to the card's end, VMM and cudaMalloc alike)
    // every piece raised LOCAL use by exactly 64 MiB and ran at VRAM speed, the free drop read 10 of them
    // as spilled once the budget bound, and the driver refused the pieces past the card instead of
    // placing them in system memory. Without that reading the drop in free device memory decides.
    [[nodiscard]] std::uint64_t end(std::uint64_t bytes);
    // The same for a step that also page-locked `pinned_bytes` of host memory for the device (net of
    // what it released again). Where the source reads this process's shared system memory use
    // (Windows, WSL2) that use is the evidence: a sysmem fallback raises it by the bytes it placed
    // there, page-locked memory by its size, and no other program's allocations move it. Without
    // that reading the free-memory drop decides, as above.
    [[nodiscard]] std::uint64_t end(std::uint64_t bytes, std::uint64_t pinned_bytes);
    // The last step's readings, for its failure: free device memory before and after a step of
    // `bytes` (and where it comes from), and where the source reads them the OS budget, this process's
    // LOCAL and shared-system memory use (a real sysmem fallback raises the latter, a misread free
    // figure does not) and NVML's free memory over every process.
    [[nodiscard]] std::string readings(std::uint64_t bytes) const;

private:
    VramBudgetSource& source_;
    VramSnapshot before_;
    VramSnapshot after_;
};

namespace testing {
// Replaces every source opened afterwards with `fake` (tests of sizing and monitoring); an empty
// function restores the real sources.
void set_vram_budget_source(std::function<VramSnapshot()> fake);
} // namespace testing

} // namespace infernix
