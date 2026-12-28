#include "core/cpu_topology.h"

#include "core/host_memory.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__linux__)
#    include <pthread.h>
#    include <sched.h>

#    include <map>
#    include <sstream>
#endif

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

namespace infernix {
namespace {

#if defined(__linux__)
// A sysfs CPU list ("0-7,16,18-19") as a mask; CPUs past 63 make the list unusable (returns false).
bool parse_cpu_list(const std::string& text, std::uint64_t& out) {
    out = 0;
    std::stringstream in(text);
    std::string part;
    while (std::getline(in, part, ',')) {
        if (part.empty() || part == "\n") { continue; }
        const auto dash = part.find('-');
        const int lo    = std::stoi(part.substr(0, dash));
        const int hi    = dash == std::string::npos ? lo : std::stoi(part.substr(dash + 1));
        if (lo < 0 || hi > 63 || lo > hi) { return false; }
        for (int c = lo; c <= hi; ++c) { out |= std::uint64_t{1} << c; }
    }
    return true;
}

bool read_text(const std::string& path, std::string& out) {
    std::ifstream file(path);
    if (!file) { return false; }
    std::getline(file, out);
    return true;
}
#endif

} // namespace

std::vector<PhysicalCore> physical_cores() {
    std::vector<PhysicalCore> cores;
#if defined(_WIN32)
    if (GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) > 64) { return cores; }
    DWORD bytes = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (bytes == 0) { return cores; }
    std::vector<std::uint8_t> buffer(bytes);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes)) { return cores; }
    for (DWORD at = 0; at < bytes;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
        if (entry->Relationship == RelationProcessorCore && entry->Processor.GroupCount == 1 &&
            entry->Processor.GroupMask[0].Group == 0) {
            cores.push_back({static_cast<std::uint64_t>(entry->Processor.GroupMask[0].Mask), entry->Processor.EfficiencyClass});
        }
        at += entry->Size;
    }
#elif defined(__linux__)
    std::uint64_t online = 0, performance = 0;
    std::string text;
    if (!read_text("/sys/devices/system/cpu/online", text) || !parse_cpu_list(text, online)) { return cores; }
    // Hybrid Intel CPUs list their P-cores here; elsewhere every core has the same class.
    const bool hybrid = read_text("/sys/devices/cpu_core/cpus", text) && parse_cpu_list(text, performance);
    std::map<std::pair<int, int>, std::size_t> index; // (package, core id) -> cores[i]
    for (int cpu = 0; cpu < 64; ++cpu) {
        if (((online >> cpu) & 1U) == 0) { continue; }
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::string package, core;
        if (!read_text(base + "physical_package_id", package) || !read_text(base + "core_id", core)) { return {}; }
        const auto key = std::make_pair(std::stoi(package), std::stoi(core));
        const auto [it, added] = index.emplace(key, cores.size());
        if (added) {
            cores.push_back({0, static_cast<std::uint8_t>(hybrid && ((performance >> cpu) & 1U) != 0 ? 1 : 0)});
        }
        cores[it->second].cpus |= std::uint64_t{1} << cpu;
    }
#endif
    return cores;
}

std::uint32_t process_logical_cpus() noexcept {
#if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0) {
        return static_cast<std::uint32_t>(std::popcount(static_cast<std::uint64_t>(process)));
    }
    return static_cast<std::uint32_t>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) { return 0; }
    return static_cast<std::uint32_t>(CPU_COUNT(&set));
#else
    return 0;
#endif
}

std::uint64_t process_cpu_mask() noexcept {
#if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) { return static_cast<std::uint64_t>(process); }
    return 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) { return 0; }
    std::uint64_t mask = 0;
    for (int c = 0; c < 64; ++c) {
        if (CPU_ISSET(c, &set)) { mask |= std::uint64_t{1} << c; }
    }
    return mask;
#else
    return 0;
#endif
}

std::uint32_t cgroup_cpu_limit(const std::string& mount, std::string_view cgroup) {
    std::uint64_t limit = 0;
    const std::filesystem::path root(mount);
    for (std::filesystem::path level = std::filesystem::path(std::string(cgroup)).relative_path();;
         level = level.parent_path()) {
        // "<quota> <period>" in microseconds, or "max <period>".
        std::ifstream file((level.empty() ? root : root / level) / "cpu.max");
        std::uint64_t quota = 0, period = 0;
        if (file >> quota >> period && period != 0) {
            const std::uint64_t cpus = std::max<std::uint64_t>(1, quota / period);
            limit                    = limit == 0 ? cpus : std::min(limit, cpus);
        }
        if (level.empty()) { break; }
    }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(limit, std::numeric_limits<std::uint32_t>::max()));
}

std::uint32_t process_cpu_limit() {
#if defined(__linux__)
    return cgroup_cpu_limit("/sys/fs/cgroup", process_cgroup_v2_path());
#else
    return 0;
#endif
}

std::vector<PhysicalCore> restrict_cores(std::vector<PhysicalCore> cores, std::uint64_t allowed) {
    if (allowed == 0) { return cores; }
    for (PhysicalCore& core : cores) { core.cpus &= allowed; }
    std::erase_if(cores, [](const PhysicalCore& core) { return core.cpus == 0; });
    return cores;
}

int first_cpu(std::uint64_t cpus) noexcept { return cpus == 0 ? -1 : std::countr_zero(cpus); }

bool raise_current_thread() noexcept {
#if defined(_WIN32)
    return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0;
#else
    return true;
#endif
}

std::uint64_t set_current_thread_cpus(std::uint64_t cpus) noexcept {
    if (cpus == 0) { return 0; }
#if defined(_WIN32)
    return static_cast<std::uint64_t>(SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(cpus)));
#elif defined(__linux__)
    cpu_set_t before;
    CPU_ZERO(&before);
    std::uint64_t previous = 0;
    if (pthread_getaffinity_np(pthread_self(), sizeof(before), &before) == 0) {
        for (int c = 0; c < 64; ++c) {
            if (CPU_ISSET(c, &before)) { previous |= std::uint64_t{1} << c; }
        }
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 64; ++c) {
        if (((cpus >> c) & 1U) != 0) { CPU_SET(c, &set); }
    }
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0 ? previous : 0;
#else
    return 0;
#endif
}

namespace {

#if defined(__linux__)
// Linux keeps an affinity for each thread, which a new thread takes from its creator, and none for the process. Read
// before main, and so before any thread is placed, it is the one taskset gave the process.
const std::uint64_t g_start_cpus = process_cpu_mask();
#endif

std::uint64_t given_cpus() noexcept {
#if defined(__linux__)
    return g_start_cpus;
#else
    return process_cpu_mask();
#endif
}

} // namespace

std::uint64_t class_cpus(std::vector<PhysicalCore> cores, std::uint64_t allowed, bool slowest) {
    cores = restrict_cores(std::move(cores), allowed);
    if (cores.empty()) { return 0; }
    std::uint8_t lowest = 255, highest = 0;
    for (const PhysicalCore& core : cores) {
        lowest  = std::min(lowest, core.efficiency);
        highest = std::max(highest, core.efficiency);
    }
    std::uint64_t mask = 0;
    if (lowest != highest) {
        const std::uint8_t wanted = slowest ? lowest : highest;
        for (const PhysicalCore& core : cores) { mask |= core.efficiency == wanted ? core.cpus : 0; }
    }
    return mask;
}

std::uint64_t slow_core_cpus() {
    static const std::uint64_t slow = class_cpus(physical_cores(), given_cpus(), true);
    return slow;
}

std::uint64_t fast_core_cpus() {
    static const std::uint64_t fast = class_cpus(physical_cores(), given_cpus(), false);
    return fast;
}

} // namespace infernix
