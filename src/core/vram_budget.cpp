#include "core/vram_budget.h"

#include "core/released_memory.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#else
#    include "core/dxcore_adapter.h"

#    include <dlfcn.h>
#endif

namespace infernix {
namespace {

std::mutex& fake_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::function<VramSnapshot()>& fake_source() {
    static std::function<VramSnapshot()> fake;
    return fake;
}

std::atomic<std::uint64_t> g_fake_generation{0};

// NVML through the driver's library, loaded at runtime so its absence never stops startup.
class Nvml {
public:
    explicit Nvml(const cudaDeviceProp& props) {
#ifdef _WIN32
        library_ = ::LoadLibraryA("nvml.dll");
        if (library_ == nullptr) { return; }
        const auto symbol = [&](const char* name) { return reinterpret_cast<void*>(::GetProcAddress(library_, name)); };
#else
        library_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (library_ == nullptr) { return; }
        const auto symbol = [&](const char* name) { return ::dlsym(library_, name); };
#endif
        init_         = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
        shutdown_     = reinterpret_cast<int (*)()>(symbol("nvmlShutdown"));
        by_pci_       = reinterpret_cast<int (*)(const char*, void**)>(symbol("nvmlDeviceGetHandleByPciBusId_v2"));
        display_      = reinterpret_cast<int (*)(void*, int*)>(symbol("nvmlDeviceGetDisplayActive"));
        memory_       = reinterpret_cast<int (*)(void*, MemoryV2*)>(symbol("nvmlDeviceGetMemoryInfo_v2"));
        if (init_ == nullptr || shutdown_ == nullptr || by_pci_ == nullptr || display_ == nullptr ||
            init_() != 0) {
            release();
            return;
        }
        initialized_ = true;
        char bus[32];
        std::snprintf(bus, sizeof(bus), "%08x:%02x:%02x.0", props.pciDomainID, props.pciBusID, props.pciDeviceID);
        if (by_pci_(bus, &device_) != 0) { device_ = nullptr; }
    }

    ~Nvml() { release(); }

    Nvml(const Nvml&)            = delete;
    Nvml& operator=(const Nvml&) = delete;

    // Physical device memory less the driver's reserve (nvmlDeviceGetMemoryInfo_v2); 0 unknown.
    [[nodiscard]] std::uint64_t usable_bytes() const {
        if (device_ == nullptr || memory_ == nullptr) { return 0; }
        MemoryV2 memory{};
        memory.version = static_cast<unsigned>(sizeof(MemoryV2)) | (2U << 24U);
        if (memory_(device_, &memory) != 0 || memory.reserved > memory.total) { return 0; }
        return memory.total - memory.reserved;
    }

    // The device's memory in use and free over every process (nvmlDeviceGetMemoryInfo_v2); false unknown.
    [[nodiscard]] bool memory_info(std::uint64_t& used, std::uint64_t& free) const {
        if (device_ == nullptr || memory_ == nullptr) { return false; }
        MemoryV2 memory{};
        memory.version = static_cast<unsigned>(sizeof(MemoryV2)) | (2U << 24U);
        if (memory_(device_, &memory) != 0) { return false; }
        used = memory.used;
        free = memory.free;
        return true;
    }

    // 1 active, 0 inactive, -1 unknown.
    [[nodiscard]] int display_active() const {
        if (device_ == nullptr) { return -1; }
        int active = 0;
        return display_(device_, &active) == 0 ? (active != 0 ? 1 : 0) : -1;
    }

private:
    struct MemoryV2 { // nvmlMemory_v2_t
        unsigned version;
        unsigned long long total, reserved, free, used;
    };

    void release() noexcept {
        if (initialized_) { (void)shutdown_(); }
        initialized_ = false;
        device_      = nullptr;
        if (library_ == nullptr) { return; }
#ifdef _WIN32
        ::FreeLibrary(library_);
#else
        ::dlclose(library_);
#endif
        library_ = nullptr;
    }

#ifdef _WIN32
    HMODULE library_ = nullptr;
#else
    void* library_ = nullptr;
#endif
    int (*init_)()                         = nullptr;
    int (*shutdown_)()                     = nullptr;
    int (*by_pci_)(const char*, void**)    = nullptr;
    int (*display_)(void*, int*)           = nullptr;
    int (*memory_)(void*, MemoryV2*)       = nullptr;
    void* device_                          = nullptr;
    bool initialized_                      = false;
};

class DeviceSource final : public VramBudgetSource {
public:
    DeviceSource(int device, bool past_budget) : device_(device) {
        if (cudaGetDeviceProperties(&props_, device) != cudaSuccess) {
            throw std::runtime_error("VRAM budget: cannot read the device's properties");
        }
        nvml_ = std::make_unique<Nvml>(props_);
#ifdef _WIN32
        int devices      = 0;
        several_devices_ = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 1;
        budget_event_ = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
        open_adapter();
        if (past_budget) {
            const VramSnapshot now     = query();
            const std::uint64_t usable = nvml_->usable_bytes();
            if (now.has_budget && usable > now.local_budget + kPastBudgetMargin) {
                allowance_ = usable - now.local_budget - kPastBudgetMargin;
            }
        }
#else
        (void)past_budget;
        // CUDA's LUID is valid where its node mask is set; otherwise the only NVIDIA adapter.
        dxcore_ = DxcoreAdapter::open(props_.luidDeviceNodeMask != 0
                                          ? reinterpret_cast<const unsigned char*>(props_.luid)
                                          : nullptr);
#endif
    }

    ~DeviceSource() override {
#ifdef _WIN32
        release_adapter();
        if (budget_event_ != nullptr) { ::CloseHandle(budget_event_); }
#endif
    }

    void* change_event() override {
#ifdef _WIN32
        return budget_event_;
#else
        return nullptr;
#endif
    }

    VramSnapshot query() override {
        const std::lock_guard<std::mutex> lock(mutex_);
        VramSnapshot out;
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            throw std::runtime_error("VRAM budget: cudaMemGetInfo failed");
        }
        out.device_free  = free_bytes;
        out.device_total = total_bytes;
#ifdef _WIN32
        // An adapter's output list is a snapshot of its factory: recreate both after a hot-plug.
        if (factory_ != nullptr && !factory_->IsCurrent()) {
            release_adapter();
            open_adapter();
        }
        if (adapter_ != nullptr) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                out.has_budget      = true;
                out.has_local_usage = true;
                out.local_budget    = info.Budget;
                out.local_usage     = info.CurrentUsage;
                // Free memory as cudaMemGetInfo derives it on one visible device (budget less
                // usage), from the wider budget past it. With several CUDA devices visible,
                // cudaMemGetInfo fell below the budget less usage and stopped following allocations
                // once 64 GiB of host memory was page-locked, so every frame chunk looked spilled
                // and the expert cache started empty (RTX 5090 beside an RTX 3090, mdbro's fork,
                // 2026-10-11): the budget less usage is read directly there too.
                if (allowance_ != 0 || several_devices_) {
                    out.free_from_budget = true;
                    out.budget_allowance = allowance_;
                    out.local_budget += allowance_;
                    out.device_free = out.local_budget > out.local_usage
                                          ? static_cast<std::size_t>(out.local_budget - out.local_usage)
                                          : 0;
                }
            }
            if (shared_ != 0 && SUCCEEDED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                out.shared_system  = shared_;
                out.nonlocal_usage = info.CurrentUsage;
            }
            out.outputs = outputs_;
        }
#else
        std::uint64_t nonlocal = 0, local = 0;
        if (dxcore_ != nullptr && dxcore_->nonlocal_usage(nonlocal)) {
            out.shared_system  = dxcore_->shared_system();
            out.nonlocal_usage = nonlocal;
        }
        if (dxcore_ != nullptr && dxcore_->local_usage(local)) {
            out.has_local_usage = true;
            out.local_usage     = local;
        }
#endif
        // A successful reading of zero free memory on a full card is a reading (the cap below then applies), not an
        // unknown (DR-201); an all-zero answer (a driver path that succeeds without filling the record) still is.
        const bool physical_known = nvml_->memory_info(out.physical_used, out.physical_free) &&
                                    out.physical_used + out.physical_free != 0;
        // Free memory never exceeds what NVML finds free over every process: the OS budget does not see another
        // process's VRAM, so past the budget (whose allowance is the card's usable memory less the budget, read
        // once) the budget less this process's usage counted other programs' memory as this process's to take
        // (2026-11-20, RTX 5090, headless: 25,221 MiB free against NVML's 25,052 with 534 MiB used by others; the
        // expert frames then left ~180 MiB of the card free, and VRAM pressure from another program put the W4A4
        // row-pair decode into a slow state that outlasted the process). Startup sizing, the frames' growth and
        // the pressure check all read it here.
        settle_free_memory(out, physical_known, released_vram_bytes());
        const int active = nvml_->display_active();
        if (out.outputs > 0 || active == 1) {
            out.display = DisplayState::Attached;
        } else if (out.outputs == 0 && active != 1) {
            out.display = DisplayState::Headless;
        } else if (out.outputs < 0 && active == 0) {
            out.display = DisplayState::Headless;
        } else {
            out.display = DisplayState::Unknown;
        }
        return out;
    }

private:
#ifdef _WIN32
    void open_adapter() {
        IDXGIFactory4* factory = nullptr;
        if (FAILED(CreateDXGIFactory2(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) { return; }
        LUID luid{};
        std::memcpy(&luid, props_.luid, sizeof(luid));
        IDXGIAdapter3* adapter = nullptr;
        if (FAILED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter)))) {
            factory->Release();
            return;
        }
        factory_ = factory;
        adapter_ = adapter;
        DXGI_ADAPTER_DESC desc{};
        shared_ = SUCCEEDED(adapter_->GetDesc(&desc)) ? desc.SharedSystemMemory : 0;
        if (budget_event_ != nullptr &&
            FAILED(adapter_->RegisterVideoMemoryBudgetChangeNotificationEvent(budget_event_, &budget_cookie_))) {
            budget_cookie_ = 0;
        }
        outputs_ = 0;
        for (UINT i = 0;; ++i) {
            IDXGIOutput* output  = nullptr;
            const HRESULT status = adapter_->EnumOutputs(i, &output);
            if (status == DXGI_ERROR_NOT_FOUND) { break; }
            if (FAILED(status)) { // e.g. DXGI_ERROR_NOT_CURRENTLY_AVAILABLE in Session 0: unknown, not none
                outputs_ = -1;
                break;
            }
            if (output != nullptr) {
                output->Release();
                ++outputs_;
            }
        }
    }

    void release_adapter() noexcept {
        if (adapter_ != nullptr && budget_cookie_ != 0) {
            adapter_->UnregisterVideoMemoryBudgetChangeNotification(budget_cookie_);
            budget_cookie_ = 0;
        }
        if (adapter_ != nullptr) { adapter_->Release(); }
        if (factory_ != nullptr) { factory_->Release(); }
        adapter_ = nullptr;
        factory_ = nullptr;
        shared_  = 0;
        outputs_ = -1;
    }

    IDXGIFactory4* factory_ = nullptr;
    IDXGIAdapter3* adapter_ = nullptr;
    std::uint64_t shared_   = 0; // the adapter's shared system memory
    int outputs_            = -1;
    HANDLE budget_event_    = nullptr;
    DWORD budget_cookie_    = 0;
#else
    std::unique_ptr<DxcoreAdapter> dxcore_; // WSL2 only
#endif
    int device_ = 0;
    std::uint64_t allowance_ = 0; // past the budget (measured at open); 0: the OS budget as reported
    bool several_devices_ =
        false; // more than one CUDA device visible (Windows: free memory from DXGI)
    cudaDeviceProp props_{};
    std::unique_ptr<Nvml> nvml_;
    std::mutex mutex_;
};

class FakeSource final : public VramBudgetSource {
public:
    explicit FakeSource(std::function<VramSnapshot()> fake) : fake_(std::move(fake)) {}
    VramSnapshot query() override { return fake_(); }

private:
    std::function<VramSnapshot()> fake_;
};

} // namespace

void settle_free_memory(VramSnapshot& snapshot, bool physical_known, std::uint64_t released) noexcept {
    if (!snapshot.has_budget && snapshot.device_total > snapshot.device_free) {
        snapshot.device_free += static_cast<std::size_t>(
            std::min<std::uint64_t>(released, snapshot.device_total - snapshot.device_free));
    }
    if (!physical_known) { return; }
    const std::uint64_t given_back = std::min(released, snapshot.physical_used);
    snapshot.physical_used -= given_back;
    snapshot.physical_free += given_back;
    if (snapshot.physical_free < snapshot.device_free) {
        snapshot.device_free = static_cast<std::size_t>(snapshot.physical_free);
    }
}

std::uint64_t spill_shortfall(std::uint64_t free_before, std::uint64_t free_after, std::uint64_t bytes,
                              std::uint64_t tolerance) noexcept {
    const std::uint64_t dropped = free_before > free_after ? free_before - free_after : 0;
    const std::uint64_t missing = bytes > dropped ? bytes - dropped : 0;
    return missing > tolerance ? missing : 0;
}

std::uint64_t local_shortfall(std::uint64_t local_before, std::uint64_t local_after, std::uint64_t bytes,
                              std::uint64_t tolerance) noexcept {
    const std::uint64_t rose    = local_after > local_before ? local_after - local_before : 0;
    const std::uint64_t missing = bytes > rose ? bytes - rose : 0;
    return missing > tolerance ? missing : 0;
}

namespace {

// A device-only step's spill between two readings (SpillGuard::end(bytes)).
std::uint64_t device_step_spill(const VramSnapshot& before, const VramSnapshot& after, std::uint64_t bytes) {
    if (before.has_local_usage && after.has_local_usage) {
        return local_shortfall(before.local_usage, after.local_usage, bytes);
    }
    return spill_shortfall(before.device_free, after.device_free, bytes);
}

} // namespace

std::uint64_t SpillGuard::end(std::uint64_t bytes) {
    after_ = source_.query();
    if (device_step_spill(before_, after_, bytes) == 0) { return 0; }
    after_ = source_.query();
    return device_step_spill(before_, after_, bytes);
}

std::uint64_t spill_rise(std::uint64_t nonlocal_before, std::uint64_t nonlocal_after, std::uint64_t bytes,
                         std::uint64_t pinned_bytes, std::uint64_t tolerance) noexcept {
    const std::uint64_t rise    = nonlocal_after > nonlocal_before ? nonlocal_after - nonlocal_before : 0;
    const std::uint64_t spilled = rise > pinned_bytes ? rise - pinned_bytes : 0;
    return spilled > tolerance ? (spilled < bytes ? spilled : bytes) : 0;
}

GraphMemoryReading graph_memory(const VramSnapshot& before, const VramSnapshot& after, bool spill_checked) noexcept {
    GraphMemoryReading out;
    if (before.has_local_usage && after.has_local_usage) {
        out.bytes = after.local_usage > before.local_usage ? after.local_usage - before.local_usage : 0;
    } else {
        out.bytes = before.device_free > after.device_free ? before.device_free - after.device_free : 0;
    }
    if (before.shared_system != 0 && after.shared_system != 0 && after.nonlocal_usage > before.nonlocal_usage) {
        out.shared_rise = after.nonlocal_usage - before.nonlocal_usage;
    }
    if (spill_checked && before.shared_system != 0 && after.shared_system != 0) {
        out.spilled = spill_rise(before.nonlocal_usage, after.nonlocal_usage, std::numeric_limits<std::uint64_t>::max(), 0);
    }
    return out;
}

std::uint64_t SpillGuard::end(std::uint64_t bytes, std::uint64_t pinned_bytes) {
    after_ = source_.query();
    if (before_.shared_system != 0 && after_.shared_system != 0) {
        return spill_rise(before_.nonlocal_usage, after_.nonlocal_usage, bytes, pinned_bytes);
    }
    if (spill_shortfall(before_.device_free, after_.device_free, bytes) == 0) { return 0; }
    after_ = source_.query();
    return spill_shortfall(before_.device_free, after_.device_free, bytes);
}

std::string SpillGuard::readings(std::uint64_t bytes) const {
    const auto mib = [](std::uint64_t value) { return std::to_string(value >> 20) + " MiB"; };
    std::string out = "free device memory " + mib(before_.device_free) + " before and " + mib(after_.device_free) +
                      " after " + mib(bytes) + " of allocations" +
                      (after_.free_from_budget ? " (the OS budget less this process's use)" : " (cudaMemGetInfo)");
    if (before_.has_budget && after_.has_budget) {
        out += "; OS budget " + mib(before_.local_budget) + " before and " + mib(after_.local_budget) + " after";
    }
    if (before_.has_local_usage && after_.has_local_usage) {
        out += "; this process's device memory use " + mib(before_.local_usage) + " before and " +
               mib(after_.local_usage) + " after";
    }
    if (before_.shared_system != 0 && after_.shared_system != 0) {
        out += "; this process's shared system memory use " + mib(before_.nonlocal_usage) + " before and " +
               mib(after_.nonlocal_usage) + " after";
    }
    if (before_.physical_free != 0 || after_.physical_free != 0) {
        out += "; free over every process " + mib(before_.physical_free) + " before and " + mib(after_.physical_free) +
               " after (NVML)";
    }
    return out;
}

std::unique_ptr<VramBudgetSource> open_vram_budget_source(int device, bool past_budget) {
    {
        const std::lock_guard<std::mutex> lock(fake_mutex());
        if (fake_source()) { return std::make_unique<FakeSource>(fake_source()); }
    }
    return std::make_unique<DeviceSource>(device, past_budget);
}

std::uint64_t vram_budget_source_generation() noexcept { return g_fake_generation.load(std::memory_order_acquire); }

namespace testing {
void set_vram_budget_source(std::function<VramSnapshot()> fake) {
    const std::lock_guard<std::mutex> lock(fake_mutex());
    fake_source() = std::move(fake);
    g_fake_generation.fetch_add(1, std::memory_order_acq_rel);
}
} // namespace testing

} // namespace infernix
