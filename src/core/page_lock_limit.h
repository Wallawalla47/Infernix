#pragma once

// The process's page-locking limit (MR-08). Page-locking past the adapter's shared system memory fails, and on
// Windows that refusal leaves the CUDA context unusable (RTX 5090, shared 76.61 GiB, 2026-12-11: with 75.88 GiB
// page-locked every call worked, at 75.94 GiB creating a stream failed, at 76.00 GiB page-locking was refused and the
// context was lost). The memory plan keeps its pins kPageLockMarginBytes below the shared size, but a plan is a
// forecast: a pin it did not foresee, or two staging paths page-locking at once, could still cross the limit. So
// every large page-locking call reserves its bytes here first: the reservation is refused (PageLockRefused, a clean
// error that leaves the context working) when the process's page-locked memory now (the adapter's NON_LOCAL usage,
// which counts every pin of this process, the driver's own included) plus the bytes other reservations hold but have
// not page-locked yet, plus these bytes, would pass the shared size less the margin. A hold ends when its call
// returns: page-locked bytes then count in the usage, refused ones in nothing. Native Linux reports no shared size:
// nothing is refused there.

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

namespace infernix {

// The margin kept below the adapter's shared system memory, by the memory plan's forecast and by every reservation.
inline constexpr std::uint64_t kPageLockMarginBytes = 1ULL << 30;
// Smaller page-locking calls (a request's image embedding, a Program's I/O words, the upload ring) are granted without
// reading the adapter or holding anything: the margin covers the few in flight at once, and once page-locked they
// count in the usage the next large reservation reads.
inline constexpr std::uint64_t kPageLockCheckedBytes = 64ULL << 20;

class PageLockRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Bytes reserved for one page-locking call; released when it goes (the call has page-locked them, or failed).
class PageLockHold {
public:
    PageLockHold() = default;
    PageLockHold(PageLockHold&& other) noexcept : bytes_(std::exchange(other.bytes_, 0)) {}
    PageLockHold& operator=(PageLockHold&& other) noexcept {
        if (this != &other) {
            release();
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }
    PageLockHold(const PageLockHold&)            = delete;
    PageLockHold& operator=(const PageLockHold&) = delete;
    ~PageLockHold() { release(); }

private:
    friend PageLockHold reserve_page_lock(std::uint64_t bytes, const char* what);
    explicit PageLockHold(std::uint64_t bytes) noexcept : bytes_(bytes) {}
    void release() noexcept;
    std::uint64_t bytes_ = 0;
};

// Reserves `bytes` for a page-locking call (`what` names it in the refusal), or throws PageLockRefused.
[[nodiscard]] PageLockHold reserve_page_lock(std::uint64_t bytes, const char* what);

namespace testing {
// Replaces the adapter's reading (its shared system memory, this process's use of it) for tests; empty restores it.
void set_page_lock_view(std::function<std::pair<std::uint64_t, std::uint64_t>()> view);
} // namespace testing

} // namespace infernix
