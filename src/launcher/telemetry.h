#pragma once

// The dashboard's system readings, sampled once a second into a 10-minute history: CPU usage and
// temperature, RAM, and each NVIDIA GPU through NVML (part of every NVIDIA driver, loaded at run
// time, so its absence only hides the GPU tiles). Everything works without extra software. CPU
// temperature on Windows: the CPU package sensor from HWiNFO or Core Temp shared memory when one of
// them happens to run, else the ACPI thermal zone Windows itself reports (no tool or administrator
// needed; a motherboard zone, not the package); Linux reads the kernel's hwmon (coretemp, k10temp).
// A machine with no readable sensor reports none.

#include "launcher/util.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace infernix::launcher {

struct GpuReading {
    std::uint32_t index = 0; // NVML's
    std::string name;
    std::optional<double> usage;
    std::optional<double> mem_usage;
    std::uint64_t vram_total = 0;
    std::uint64_t vram_used  = 0;
    int compute_capability   = 0; // CUDA's, 120 for 12.0; 0: NVML cannot tell (read for the listing order)
    std::optional<double> temp_c;
    std::optional<double> power_w;
    std::optional<double> power_limit_w;
    std::optional<double> sm_clock_mhz;
    std::optional<double> mem_clock_mhz;
    std::optional<double> fan_pct;
    std::optional<double> pcie_rx_bps;
    std::optional<double> pcie_tx_bps;
    std::optional<double> pcie_gen;
    std::optional<double> pcie_width;
};

struct ServerReading {
    std::uint32_t instance      = 0; // which server instance the probe measured (CPU seconds restart per instance)
    std::uint64_t working_set   = 0;
    std::uint64_t private_bytes = 0;
    std::optional<double> cpu;
};

struct SystemReading {
    std::int64_t t = 0;
    double cpu_usage = 0.0;
    std::optional<double> cpu_temp_c;
    std::optional<std::string> cpu_temp_source;
    // Why a better CPU sensor is missing: "hwinfo-sharing-off" (HWiNFO runs without Shared Memory Support) or
    // "fixed-zone" (Windows' thermal zones have read one fixed value, a placeholder rather than a sensor).
    std::optional<std::string> cpu_temp_note;
    std::uint64_t ram_total     = 0;
    std::uint64_t ram_available = 0;
    // Whether ram_available was read: a sampled 0 is the lowest real amount, an unread figure is unknown (both are 0).
    bool ram_available_known = false;
    std::vector<GpuReading> gpus;
    std::optional<ServerReading> server;
};

// Whether a reading shows available RAM below `floor` bytes (an unknown or zero-total reading does not).
[[nodiscard]] bool ram_below_floor(const SystemReading& reading, std::uint64_t floor);

[[nodiscard]] Json to_json(const SystemReading& reading);

// The aggregate "cpu" line of /proc/stat (the first one) as busy-time counters (exposed for tests): the total of
// user, nice, system, idle, iowait, irq, softirq and steal (the guest fields are already in user and nice), and the
// idle share (idle + iowait). Nullopt when the line is incomplete.
struct ProcStatCpu {
    std::uint64_t total = 0;
    std::uint64_t idle  = 0;
};
[[nodiscard]] std::optional<ProcStatCpu> parse_proc_stat_cpu(std::string_view text);
// Percent busy between two samples; nullopt when a counter went backwards or no time passed.
[[nodiscard]] std::optional<double> cpu_percent_between(const ProcStatCpu& before, const ProcStatCpu& after);

// The order the launcher lists GPUs in (readings, facts, the dashboard's gauges, default launch
// parameters, load advice): the inference GPU first, then the others in NVML order. infernix-serve
// names its device on no endpoint the launcher reads, so the inference GPU is the NVIDIA device of
// compute capability 12.0 (the one infernix-serve runs on) with the most VRAM, else the one with the
// most, the first of equals in NVML order: CUDA numbers the fastest device first while NVML
// orders by PCI bus, so on a PC with a smaller second card that is infernix-serve's default
// --device 0. Returns positions in `gpus`.
[[nodiscard]] std::vector<std::size_t> gpu_listing_order(const std::vector<GpuReading>& gpus);

// What decides the GPU one infernix-serve start computes on: its `--device` (a CUDA ordinal among the visible devices,
// default 0) and the environment it runs in. Unset members are nullopt.
struct DeviceSelection {
    std::optional<std::string> device;          // --device
    std::optional<std::string> visible_devices; // CUDA_VISIBLE_DEVICES
    std::optional<std::string> device_order;    // CUDA_DEVICE_ORDER
};

// The selection a configuration's launch parameters and environment (the last value of a name wins; names compare
// case-insensitively, as Windows does) make.
[[nodiscard]] DeviceSelection device_selection(const std::vector<std::string>& args,
                                               const std::vector<std::pair<std::string, std::string>>& env);

// The position in `listing` (readings in gpu_listing_order, the inference GPU first) of the GPU `selection` computes
// on, or nullopt when the launcher cannot tell (a UUID or malformed entry, an ordinal past the visible devices, or a
// non-default CUDA ordinal whose device the launcher cannot place: CUDA numbers the fastest device first, which only
// the first, or the other one of two, identifies). Figures taken from a GPU are the effective device's or unknown,
// never another GPU's.
[[nodiscard]] std::optional<std::size_t> effective_gpu_position(const std::vector<GpuReading>& listing,
                                                                const DeviceSelection& selection);

// Whether replacing the running server releases its VRAM on the planned device.
[[nodiscard]] bool same_inference_gpu(const std::vector<GpuReading>& listing, const DeviceSelection& planned,
                                      const std::optional<DeviceSelection>& running);

struct GpuFacts {
    std::uint32_t index = 0; // NVML's
    std::string name;
    std::uint64_t vram_total = 0;
    int compute_capability   = 0; // GpuReading's
};

struct SystemFacts {
    std::string hostname;
    std::string os;
    std::string cpu_name;
    std::uint32_t cores   = 0;
    std::uint32_t threads = 0;
    std::uint64_t ram_total = 0;
    std::vector<GpuFacts> gpus; // in gpu_listing_order (the inference GPU first)
    // Whether the inference GPU drives a display (NVML); empty when NVML cannot tell.
    std::optional<bool> inference_gpu_display;
    std::optional<std::string> driver_version;
    std::optional<std::string> cpu_temp_source;
    // The latest reading's SystemReading::cpu_temp_note.
    std::optional<std::string> cpu_temp_note;
};

[[nodiscard]] Json to_json(const SystemFacts& facts);

class Telemetry {
public:
    static constexpr std::size_t kHistory = 600;
    // `server` returns the managed process's memory and CPU seconds, when one runs.
    using ServerProbe = std::function<std::optional<std::pair<ServerReading, double>>()>;
    using Listener    = std::function<void(const SystemReading&)>;

    Telemetry(ServerProbe server, Listener listener);
    ~Telemetry();

    [[nodiscard]] SystemFacts facts() const;
    [[nodiscard]] Json history() const;
    [[nodiscard]] std::optional<SystemReading> latest() const;
    void stop();

private:
    struct Sources;
    void run();
    void open_nvml();

    ServerProbe server_;
    Listener listener_;
    std::unique_ptr<Sources> sources_;
    mutable std::mutex mutex_;
    std::deque<SystemReading> history_;
    SystemFacts facts_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace infernix::launcher
