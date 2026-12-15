// The process's page-locking limit (core/page_lock_limit.h, MR-08): a reservation is refused when the adapter's
// page-locked memory now plus the bytes other reservations hold plus its own would pass the shared system memory
// less kPageLockMarginBytes; a hold returns its bytes when it goes; no shared size (native Linux) refuses nothing; and
// a Host buffer past the limit fails cleanly before any CUDA call (the driver's own refusal would lose the context).
// CPU only: the adapter is replaced by testing::set_page_lock_view. The source the limit keeps lives as long as the
// process: one destroyed by the exit handlers released its adapter after WSL's libdxcore had torn down, which aborted
// every WSL process that page-locked a large buffer (exit status 134).

#include "core/host_memory.h"
#include "core/page_lock_limit.h"
#include "core/vram_budget.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

// Set once main has returned: a fake source's capture destroyed after that was destroyed by the exit handlers.
std::atomic<bool> g_exiting{false};
struct ExitCheck {
    ~ExitCheck() {
        if (g_exiting.load()) {
            std::fprintf(stderr, "FAIL: the exit handlers destroyed the page-lock limit's kept VRAM source\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

bool refused(std::uint64_t bytes, const char* what = "test") {
    try {
        (void)infernix::reserve_page_lock(bytes, what);
        return false;
    } catch (const infernix::PageLockRefused&) {
        return true;
    }
}

} // namespace

int main() {
    using infernix::reserve_page_lock;
    try {
        std::uint64_t used = 2 * kGiB;
        infernix::testing::set_page_lock_view([&] { return std::pair<std::uint64_t, std::uint64_t>{12 * kGiB, used}; });
        // Limit 11 GiB (12 less the 1 GiB margin), 2 page-locked: 9 GiB of room.
        require(!refused(9 * kGiB), "a reservation that reaches the limit exactly is granted");
        require(refused(9 * kGiB + 1), "one byte past the limit is refused");
        {
            infernix::PageLockHold first = reserve_page_lock(6 * kGiB, "first");
            require(refused(4 * kGiB), "a held reservation counts against the next (concurrent staging)");
            infernix::PageLockHold second = reserve_page_lock(3 * kGiB, "second");
            require(refused(infernix::kPageLockCheckedBytes), "two holds fill the room");
            require(!refused(infernix::kPageLockCheckedBytes - 1), "a small call is granted unchecked (the margin)");
        }
        require(!refused(9 * kGiB), "holds that went gave their bytes back");
        {
            infernix::PageLockHold hold = reserve_page_lock(5 * kGiB, "landed");
            used += 5 * kGiB; // the call page-locked them: the usage holds them now, the hold ends
        }
        require(refused(4 * kGiB + 1) && !refused(4 * kGiB), "page-locked bytes count through the usage");
        try {
            (void)reserve_page_lock(8 * kGiB, "page-locking a named buffer");
            require(false, "refused");
        } catch (const infernix::PageLockRefused& error) {
            require(std::string(error.what()).find("page-locking a named buffer") != std::string::npos,
                    "the refusal names what asked");
        }
        // A Host buffer past the limit fails before cudaHostRegister (no CUDA call: this test has no device).
        used = 11 * kGiB;
        infernix::RegisteredHostBuffer buffer(std::size_t{64} << 20);
        bool failed = false;
        try {
            buffer.pin();
        } catch (const std::runtime_error& error) {
            failed = std::string(error.what()).find("page-locking a Host buffer") != std::string::npos;
        }
        require(failed && buffer.registrations() == 0, "a Host buffer past the limit is refused cleanly");
        // No shared size (native Linux): nothing is refused here.
        infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{0, 0}; });
        require(!refused(1000 * kGiB), "no shared size, no limit");
        infernix::testing::set_page_lock_view({});

        // Through the VRAM source (no view): the limit reads a source it keeps, which a test's fake source replaces.
        // A fake set after the first read is read in its place (the hooks group's vram_pressure left its fake in the
        // kept source, whose captures were gone when the next case page-locked; the release suite's segfault).
        const auto fake = [](std::uint64_t shared, std::uint64_t used_now) {
            return [shared, used_now] {
                infernix::VramSnapshot s;
                s.shared_system  = shared;
                s.nonlocal_usage = used_now;
                return s;
            };
        };
        infernix::testing::set_vram_budget_source(fake(12 * kGiB, 0));
        require(!refused(9 * kGiB), "the first fake source leaves 11 GiB of room");
        // The second fake's capture reports its destruction after main returns (below): the limit keeps it to the end.
        infernix::testing::set_vram_budget_source(
            [at_exit = std::make_shared<ExitCheck>(), read = fake(12 * kGiB, 10 * kGiB)] { return read(); });
        require(refused(2 * kGiB), "a fake set later is the one read (1 GiB of room)");
        require(!refused(1 * kGiB), "...to its exact room");
        infernix::testing::set_vram_budget_source({});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("page-lock limit checks passed\n");
    std::fflush(stdout);
    g_exiting.store(true);
    return 0;
}
