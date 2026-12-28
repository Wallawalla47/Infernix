#pragma once

// The host CPU's physical cores and the logical CPUs of each (SMT siblings), with each core's
// efficiency class, so a placement can give threads one physical core each or keep a core apart.
// Logical CPUs are bits of a 64-bit mask (bit i: logical CPU i of the process's processor group);
// machines with more than 64 logical CPUs report no topology.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infernix {

struct PhysicalCore {
    std::uint64_t cpus      = 0; // the core's logical CPUs (two with SMT); the lowest bit is its first thread
    std::uint8_t efficiency = 0; // the OS's efficiency class: higher is a faster core (hybrid CPUs: P-cores)
};

// The physical cores in the OS's order (Windows: GetLogicalProcessorInformationEx; Linux: sysfs
// core ids and, on hybrid Intel CPUs, /sys/devices/cpu_core/cpus). Empty when the platform does not
// tell or the machine has more than 64 logical CPUs.
[[nodiscard]] std::vector<PhysicalCore> physical_cores();

// The logical CPUs this process may run on: its affinity (Windows: the process mask, else every
// active CPU; Linux: sched_getaffinity, so a taskset or a container's cpuset counts), not the
// machine's. 0 when unknown.
[[nodiscard]] std::uint32_t process_logical_cpus() noexcept;

// The same CPUs as a mask (bits past 63 dropped); 0 when unknown.
[[nodiscard]] std::uint64_t process_cpu_mask() noexcept;

// The CPU time this process may use, as whole CPUs: a container's --cpus (cpu.max of its cgroup v2 and the ancestors)
// limits time and leaves the affinity above as it is, and once its threads have used it up the kernel stops them all for
// the rest of the period (100 ms). 0 without such a limit, as always on Windows.
[[nodiscard]] std::uint32_t process_cpu_limit();
// The same for the cgroup at `cgroup` (a path from cgroup_v2_path) of a hierarchy mounted at `mount`: the least quota
// over period on the way to the mount. Rounded down, as a part of a CPU keeps no spinning thread running, and at least 1.
[[nodiscard]] std::uint32_t cgroup_cpu_limit(const std::string& mount, std::string_view cgroup);

// cores with each core cut to the CPUs of llowed and the cores left with none dropped (RX-499: a cpuset that
// allows only some siblings, or some cores, must not pin a worker where the process may not run). llowed 0 (unknown)
// leaves them as they are.
[[nodiscard]] std::vector<PhysicalCore> restrict_cores(std::vector<PhysicalCore> cores, std::uint64_t allowed);

// The lowest logical CPU of a non-empty mask.
[[nodiscard]] int first_cpu(std::uint64_t cpus) noexcept;

// Lets the calling thread run before other programs' ordinary work: the GPU waits for it inside a round, at most as long as Windows
// lets a kernel run (wddm_reset_ns). With every core busy (a build beside the server) an ordinary thread stood for half a second.
// Best effort; does nothing on Linux, where it needs a right the process seldom has. False when it was refused.
bool raise_current_thread() noexcept;

// Restricts the calling thread to the logical CPUs of `cpus` (0: no change) and returns its previous
// mask (0 when unknown or when the change failed).
std::uint64_t set_current_thread_cpus(std::uint64_t cpus) noexcept;

// set_current_thread_cpus(cpus) for a scope: the thread's previous CPUs come back when it ends, on every way out (a
// probe that throws part-way would otherwise leave the calling thread pinned to one CPU).
class ScopedThreadCpus {
public:
    explicit ScopedThreadCpus(std::uint64_t cpus) noexcept : previous_(set_current_thread_cpus(cpus)) {}
    ~ScopedThreadCpus() { restore(); }
    ScopedThreadCpus(const ScopedThreadCpus&)            = delete;
    ScopedThreadCpus& operator=(const ScopedThreadCpus&) = delete;
    // The previous CPUs now (once).
    void restore() noexcept {
        if (!restored_) { (void)set_current_thread_cpus(previous_); }
        restored_ = true;
    }

private:
    std::uint64_t previous_;
    bool restored_ = false;
};

// Of the CPUs in `allowed` (0: unknown, any), the logical CPUs of the slowest or the fastest class of `cores`; 0 when
// those cores are all of one class.
[[nodiscard]] std::uint64_t class_cpus(std::vector<PhysicalCore> cores, std::uint64_t allowed, bool slowest);

// The logical CPUs of a hybrid CPU's slowest cores (its E-cores): where background threads run,
// leaving the fast cores to the threads serving requests. Of the CPUs the process was started with alone (a taskset
// holds for every thread). 0 where those are of one class or without a topology (set_current_thread_cpus then changes
// nothing).
[[nodiscard]] std::uint64_t slow_core_cpus();

// The logical CPUs of a hybrid CPU's fastest cores (its P-cores): where the Engine's round thread runs when its
// Program places it nowhere else, so the host's share of each round (reading results, staging and launching the next
// graphs) never lands on a slow core. The same limits and cases of 0 as slow_core_cpus.
[[nodiscard]] std::uint64_t fast_core_cpus();

} // namespace infernix
