#include "core/page_lock_limit.h"

#include "core/vram_budget.h"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <string>

namespace infernix {
namespace {

std::mutex g_mutex;
std::uint64_t g_pending = 0; // reserved and not yet page-locked (or refused)
std::function<std::pair<std::uint64_t, std::uint64_t>()> g_view;
// Never destroyed: the exit handlers would release its adapter after the OS library's own teardown, and WSL's libdxcore
// aborts the process then (every WSL process that page-locked a large buffer ended in SIGABRT, exit status 134). The OS
// reclaims its handles with the process.
VramBudgetSource* g_source = nullptr;
int g_device                = -1;
std::uint64_t g_generation  = 0; // vram_budget_source_generation() when g_source was opened

// The adapter's shared system memory and this process's use of it (0, 0 where unknown: native Linux).
std::pair<std::uint64_t, std::uint64_t> read_view() {
    if (g_view) { return g_view(); }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        device = 0;
    }
    // Opened again after a test changes the VRAM source: a fake kept here would outlive what it reads (the hooks
    // group's vram_pressure left one whose captures were gone, and the next case's pin crashed in it).
    const std::uint64_t generation = vram_budget_source_generation();
    if (g_source == nullptr || g_device != device || g_generation != generation) {
        std::unique_ptr<VramBudgetSource> fresh = open_vram_budget_source(device, false);
        delete g_source;
        g_source     = fresh.release();
        g_device     = device;
        g_generation = generation;
    }
    const VramSnapshot snapshot = g_source->query();
    return {snapshot.shared_system, snapshot.nonlocal_usage};
}

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ULL << 30); }

} // namespace

void PageLockHold::release() noexcept {
    if (bytes_ == 0) { return; }
    std::lock_guard lock(g_mutex);
    g_pending -= bytes_;
    bytes_ = 0;
}

PageLockHold reserve_page_lock(std::uint64_t bytes, const char* what) {
    if (bytes < kPageLockCheckedBytes) { return {}; } // the margin covers it; a request path asks nothing of the adapter
    std::lock_guard lock(g_mutex);
    const auto [shared, used] = read_view();
    if (shared != 0) {
        const std::uint64_t limit = shared > kPageLockMarginBytes ? shared - kPageLockMarginBytes : 0;
        if (used + g_pending + bytes > limit) {
            char text[320];
            std::snprintf(text, sizeof(text),
                          "%s: page-locking %.2f GiB more would pass this process's limit (%.2f GiB page-locked, %.2f "
                          "being page-locked, limit %.2f GiB: the adapter's shared system memory %.2f less %.2f), past "
                          "which the driver refuses and the CUDA context is lost",
                          what, gib(bytes), gib(used), gib(g_pending), gib(limit), gib(shared), gib(kPageLockMarginBytes));
            throw PageLockRefused(text);
        }
    }
    g_pending += bytes;
    return PageLockHold(bytes);
}

void testing::set_page_lock_view(std::function<std::pair<std::uint64_t, std::uint64_t>()> view) {
    std::lock_guard lock(g_mutex);
    g_view = std::move(view);
}

} // namespace infernix
