// The host's physical cores (core/cpu_topology.h), which the temporary CPU placement switches
// (runtime/expert_offload/placement.h) give one expert worker each: every logical CPU belongs
// to exactly one core, a core's first thread is in it, and a thread restricted to one core's CPU runs
// there and gets its old mask back. Also the process's logical CPUs and the default CPU expert team they
// allow (GitHub issue #48: 16 workers on 16 vCPUs starved the engine thread), and the rule that settles
// the team's measured rates.

#include "test_temp_path.h"
#include "core/cpu_topology.h"
#include "runtime/expert_offload/placement.h"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

} // namespace

int main() {
    // The default team leaves four logical CPUs, keeps at least one worker and never grows.
    using infernix::runtime::expert_offload::default_workers;
    check(default_workers(16, 16) == 12, "16 GGUF workers on 16 logical CPUs become 12");
    check(default_workers(16, 32) == 16, "a 32-CPU host keeps 16 workers");
    check(default_workers(6, 8) == 4, "6 NVFP4 workers on 8 logical CPUs become 4");
    check(default_workers(6, 4) == 1 && default_workers(16, 2) == 1, "a tiny host keeps one worker");
    check(default_workers(16, 0) == 16, "an unknown CPU count keeps the configured team");
    check(default_workers(0, 16) == 0, "a disabled team stays off");

    // A container's CPU limit (docker --cpus) sizes the team where it is below the CPUs the process may run on: the least
    // quota of the cgroup and its ancestors, in whole CPUs and at least one.
    {
        using infernix::cgroup_cpu_limit;
        using infernix::runtime::expert_offload::team_cpus;
        const std::filesystem::path mount = infernix::test::unique_temp_path("cgroup_cpu");
        const auto limit                  = [&](const std::filesystem::path& cgroup, const char* text) {
            std::filesystem::create_directories(mount / cgroup);
            std::ofstream(mount / cgroup / "cpu.max", std::ios::trunc) << text << '\n';
            return cgroup_cpu_limit(mount.string(), "/pod/server");
        };
        check(cgroup_cpu_limit(mount.string(), "/pod/server") == 0, "no cpu.max: no limit");
        check(limit("", "max 100000") == 0 && limit("pod/server", "max 100000") == 0, "max is no limit");
        check(limit("pod/server", "800000 100000") == 8, "--cpus=8 is 8 CPUs");
        check(limit("pod/server", "790000 100000") == 7, "a part of a CPU carries no spinning thread");
        check(limit("pod/server", "20000 100000") == 1, "less than one CPU counts as one");
        check(limit("pod/server", "3200000 200000") == 16 && limit("pod", "600000 100000") == 6,
              "the least limit on the way to the root holds");
        check(limit("pod", "2400000 100000") == 16, "a wider ancestor changed the limit");
        check(cgroup_cpu_limit(mount.string(), "/") == 0, "the root took a child's limit");
        std::filesystem::remove_all(mount);

        check(team_cpus(32, 8) == 8 && default_workers(16, team_cpus(32, 8)) == 4, "16 workers under a limit of 8 CPUs become 4");
        check(team_cpus(8, 16) == 8 && team_cpus(32, 0) == 32 && team_cpus(0, 0) == 0, "no limit, or a wider one, changes nothing");
        check(team_cpus(0, 8) == 8, "a limit counts where the affinity is unknown");
        // What this process gets (its own limit counts when this runs in a container with one).
        const std::uint32_t cpus = team_cpus(infernix::process_logical_cpus(), infernix::process_cpu_limit());
        check(infernix::runtime::expert_offload::cpu_placement({}, 16).workers == default_workers(16, cpus),
              "the team is not sized for the CPUs the process gets");
    }

    // The 122B's decode split: 256 / (1 + 1.46 C t), C t = C x record / link.
    using infernix::runtime::expert_offload::decode_link_share_256;
    check(decode_link_share_256(27.5e9, 10'650.0, 5'308'416.0) == 64, "Ornith on this machine keeps 64/256 on the link");
    check(decode_link_share_256(55.0e9, 10'650.0, 5'308'416.0) > 64, "a faster link takes a larger share");
    check(decode_link_share_256(27.5e9, 21'300.0, 5'308'416.0) < 64, "a faster CPU team takes the larger part");
    check(decode_link_share_256(0.0, 10'650.0, 5'308'416.0) == 0 && decode_link_share_256(27.5e9, 0.0, 1.0) == 0,
          "no measured link or CPU rate gives no share");
    check(decode_link_share_256(1.0e15, 1.0, 1.0) == 256, "a link far faster than the CPU takes every miss");

    // The settled CPU rates: a second reading after a pause, more while one beats the best experts/s by over 3 %,
    // at most five; the best of each rate stands.
    using infernix::runtime::expert_offload::CpuRateReading;
    using infernix::runtime::expert_offload::settle_cpu_rates;
    using infernix::runtime::expert_offload::SettledCpuRates;
    const auto settle = [](std::vector<CpuRateReading> readings, int* pauses) {
        std::size_t next = 0;
        *pauses          = 0;
        return settle_cpu_rates(
            [&]() -> std::optional<CpuRateReading> {
                if (next == readings.size()) { return std::nullopt; }
                return readings[next++];
            },
            [&] { ++*pauses; });
    };
    int pauses = 0;
    SettledCpuRates rates = settle({{10'000.0, 80'000.0, -1.0, "a"}, {10'200.0, 78'000.0, -1.0, "b"}}, &pauses);
    check(rates.readings.size() == 2 && pauses == 1, "a quiet start takes two readings");
    check(rates.experts == 10'200.0 && rates.columns == 80'000.0, "each rate keeps its best reading");
    check(rates.note == "b" && rates.busy_share < 0.0, "the report takes the last reading's note");
    check(rates.readings_text() == "; the best of 2 readings (10000, 10200 experts/s)", "the report lists the readings");
    rates = settle({{12'000.0, 1.0, -1.0, ""}, {9'000.0, 1.0, -1.0, ""}}, &pauses);
    check(rates.readings.size() == 2 && rates.experts == 12'000.0, "a lower second reading leaves the first");
    // The 122B after a peer's large run (2026-10-30): 4,923 experts/s, then the settled 9,515-12,805.
    rates = settle({{4'923.0, 1.0, -1.0, ""},
                    {9'515.0, 1.0, -1.0, ""},
                    {12'805.0, 1.0, -1.0, ""},
                    {15'000.0, 1.0, -1.0, ""},
                    {18'000.0, 1.0, -1.0, ""},
                    {20'000.0, 1.0, -1.0, ""}},
                   &pauses);
    check(rates.readings.size() == 5 && pauses == 4 && rates.experts == 18'000.0,
          "a recovering memory reads at most five times");
    // PROBE-1 (Flash-Next, 2026-12-13): 11,465 then 12,213 experts/s, its settled rate about 20,700. A rise of 6.5 %
    // is still recovery: a rule that stopped below 10 % kept 12,213 for the session (decode -9.9 %).
    rates = settle({{11'465.0, 1.0, -1.0, ""}, {12'213.0, 1.0, -1.0, ""}, {20'700.0, 1.0, -1.0, ""}, {20'900.0, 1.0, -1.0, ""}},
                   &pauses);
    check(rates.readings.size() == 4 && pauses == 3 && rates.experts == 20'900.0,
          "a reading still rising by over 3 % reads again");
    rates = settle({{5'000.0, 1.0, -1.0, ""}, {5'100.0, 1.0, -1.0, ""}, {20'000.0, 1.0, -1.0, ""}}, &pauses);
    check(rates.readings.size() == 2 && rates.experts == 5'100.0, "a rise of 3 % or less ends the readings");
    rates = settle({}, &pauses);
    check(rates.readings.empty() && pauses == 0 && rates.experts == 0.0 && rates.readings_text().empty(),
          "no expert record in RAM: no reading, no pause");
    rates = settle({{9'000.0, 1.0, 0.40, ""}, {10'000.0, 1.0, -1.0, ""}}, &pauses);
    check(rates.busy_share < 0.0, "a quiet reading clears the busy warning");
    rates = settle({{9'000.0, 1.0, -1.0, ""}, {10'000.0, 1.0, 0.40, ""}, {9'500.0, 1.0, 0.50, ""}}, &pauses);
    check(rates.busy_share < 0.0, "a busy reading after a quiet one does not warn");
    rates = settle({{5'000.0, 1.0, 0.40, ""}, {9'000.0, 1.0, 0.50, ""}, {9'500.0, 1.0, 0.45, ""}}, &pauses);
    check(rates.busy_share == 0.45, "every reading busy: the warning gives the last one's share");
    // RX-549: a reading whose CPU load could not be measured is not a quiet one.
    rates = settle({CpuRateReading{.experts = 9'000.0, .columns = 1.0, .busy_share = 0.0, .unverified = true}}, &pauses);
    check(rates.unverified && rates.busy_share >= 0.0, "an unmeasured load is not quiet");
    rates = settle({CpuRateReading{.experts = 9'000.0, .columns = 1.0, .busy_share = 0.0, .unverified = true},
                    CpuRateReading{.experts = 10'000.0, .columns = 1.0, .busy_share = -1.0}},
                   &pauses);
    check(!rates.unverified && rates.busy_share < 0.0, "a quiet reading after an unmeasured one settles it");
    // DR-262: a rising columns/s rate is still recovery even when experts/s no longer rises.
    rates = settle({{10'000.0, 40'000.0, -1.0, ""}, {10'100.0, 80'000.0, -1.0, ""}, {10'100.0, 80'500.0, -1.0, ""}}, &pauses);
    check(rates.readings.size() == 3 && rates.columns == 80'500.0, "the columns rate settles as well as the experts rate");

    // With an earlier start's settled reading as the reference: two readings back to back; their best within 10 % of
    // the reference either way ends the readings without a pause, else they settle as without one, the pause first.
    using infernix::runtime::expert_offload::CpuRateReference;
    const auto settle_ref = [](std::vector<CpuRateReading> readings, int* pauses, const CpuRateReference& reference) {
        std::size_t next = 0;
        *pauses          = 0;
        return settle_cpu_rates(
            [&]() -> std::optional<CpuRateReading> {
                if (next == readings.size()) { return std::nullopt; }
                return readings[next++];
            },
            [&] { ++*pauses; }, &reference);
    };
    const CpuRateReference reference{.experts = 20'000.0, .columns = 50'000.0, .when = "2026-11-16"};
    rates = settle_ref({{19'000.0, 49'000.0, -1.0, ""}, {20'300.0, 50'500.0, -1.0, ""}, {30'000.0, 1.0, -1.0, ""}}, &pauses,
                       reference);
    check(rates.confirmed && pauses == 0 && rates.readings.size() == 2 && rates.experts == 20'300.0 &&
              rates.columns == 50'500.0,
          "readings that agree with the reference end at two, with no pause, and keep this start's rates");
    check(rates.readings_text() == "; the best of 2 readings (19000, 20300 experts/s), confirmed against 20000 from 2026-11-16",
          "the report names the reference a start was confirmed against");
    // Memory still slow after the bulk reads (two of 2026-11-16/17's Flash-Next starts read about half at first).
    rates = settle_ref({{10'700.0, 1.0, -1.0, ""}, {11'200.0, 1.0, -1.0, ""}, {19'900.0, 1.0, -1.0, ""}, {20'100.0, 1.0, -1.0, ""}},
                       &pauses, reference);
    check(!rates.confirmed && pauses == 2 && rates.readings.size() == 4 && rates.experts == 20'100.0,
          "low readings settle as without a reference: a pause, then more while they rise");
    // A faster machine than the reference was taken on: the readings settle in full and stand.
    rates = settle_ref({{26'000.0, 1.0, -1.0, ""}, {26'500.0, 1.0, -1.0, ""}, {26'700.0, 1.0, -1.0, ""}}, &pauses, reference);
    check(!rates.confirmed && pauses == 1 && rates.readings.size() == 3 && rates.experts == 26'700.0,
          "readings above the reference's band settle in full");
    rates = settle_ref({}, &pauses, reference);
    check(rates.readings.empty() && pauses == 0, "a reference without expert records: no reading");
    // DR-262: experts/s agreeing with the reference does not confirm a columns/s rate that differs from it.
    rates = settle_ref({{19'800.0, 25'000.0, -1.0, ""}, {20'100.0, 25'200.0, -1.0, ""}, {20'200.0, 25'100.0, -1.0, ""}}, &pauses,
                       reference);
    check(!rates.confirmed && pauses >= 1, "readings whose columns rate differs from the reference's are not confirmed");

    // The reference file: a full quiet settle is recorded under its key, other keys' lines kept; a confirmed start, a
    // busy one and a reading-less one record nothing (a confirmed start rewriting its reference would ratchet it
    // down by up to 10 % a start).
    {
        using infernix::runtime::expert_offload::load_cpu_rate_reference;
        using infernix::runtime::expert_offload::save_cpu_rate_reference;
        const std::filesystem::path file = std::filesystem::temp_directory_path() / "infernix_cpu_rates_test.cpu-rates";
        std::filesystem::remove(file);
        check(!load_cpu_rate_reference(file, "a"), "no file: no reference");
        SettledCpuRates settled;
        settled.experts       = 19'500.0;
        settled.columns       = 48'000.0;
        settled.quiet_experts = 19'500.0;
        settled.quiet_columns = 48'000.0;
        settled.readings      = {19'000.0, 19'500.0};
        check(save_cpu_rate_reference(file, "a", settled).empty(), "a saved reference reports no error");
        check(!save_cpu_rate_reference(file.parent_path() / "infernix_no_such_folder" / "x", "a", settled).empty(),
              "a reference that cannot be saved says why");
        settled.experts = settled.quiet_experts = 9'000.0;
        save_cpu_rate_reference(file, "b", settled);
        auto loaded = load_cpu_rate_reference(file, "a");
        check(loaded && loaded->experts == 19'500.0 && loaded->columns == 48'000.0 && loaded->when.size() == 10,
              "a full quiet settle is recorded, dated");
        SettledCpuRates confirmed = settled;
        confirmed.experts         = 18'000.0;
        confirmed.confirmed       = CpuRateReference{.experts = 19'500.0, .columns = 48'000.0, .when = "x"};
        save_cpu_rate_reference(file, "a", confirmed);
        SettledCpuRates busy = settled;
        busy.experts         = 10'000.0;
        busy.busy_share      = 0.5;
        save_cpu_rate_reference(file, "a", busy);
        save_cpu_rate_reference(file, "a", SettledCpuRates{});
        loaded = load_cpu_rate_reference(file, "a");
        check(loaded && loaded->experts == 19'500.0, "a confirmed, a busy or a reading-less start records nothing");
        settled.experts = settled.quiet_experts = 21'000.0;
        save_cpu_rate_reference(file, "a", settled);
        loaded               = load_cpu_rate_reference(file, "a");
        const auto other_key = load_cpu_rate_reference(file, "b");
        check(loaded && loaded->experts == 21'000.0 && other_key && other_key->experts == 9'000.0,
              "a later full settle replaces its key's reference and keeps the others");
        // IC-D354: a rate that the run contradicts goes, and the next start measures again; the others stay.
        using infernix::runtime::expert_offload::cpu_rate_doubted;
        using infernix::runtime::expert_offload::forget_cpu_rate_reference;
        check(cpu_rate_doubted(0.45) && !cpu_rate_doubted(0.85) && !cpu_rate_doubted(1.0) && !cpu_rate_doubted(2.0) && !cpu_rate_doubted(0.0),
              "which rates the run contradicts");
        check(forget_cpu_rate_reference(file, "a").empty() && !load_cpu_rate_reference(file, "a") && load_cpu_rate_reference(file, "b"),
              "a doubted rate is forgotten, and no other");
        check(forget_cpu_rate_reference(file, "a").empty() && load_cpu_rate_reference(file, "b"), "forgetting it twice");
        save_cpu_rate_reference(file, "a", settled);
        // DR-467: a busy reading above the quiet ones stands for the session, never for the reference.
        int pauses_467 = 0;
        std::size_t next_467 = 0;
        const std::vector<CpuRateReading> mixed{{10'000.0, 40'000.0, -1.0, ""}, {12'000.0, 45'000.0, 0.30, ""}};
        const SettledCpuRates mixed_rates = settle_cpu_rates(
            [&]() -> std::optional<CpuRateReading> {
                if (next_467 == mixed.size()) { return std::nullopt; }
                return mixed[next_467++];
            },
            [&] { ++pauses_467; });
        check(mixed_rates.experts == 12'000.0 && mixed_rates.columns == 45'000.0 && mixed_rates.busy_share < 0.0,
              "the session takes the best reading, busy or not");
        check(mixed_rates.quiet_experts == 10'000.0 && mixed_rates.quiet_columns == 40'000.0,
              "the quiet maxima leave the busy reading out");
        save_cpu_rate_reference(file, "a", mixed_rates);
        loaded = load_cpu_rate_reference(file, "a");
        check(loaded && loaded->experts == 10'000.0 && loaded->columns == 40'000.0,
              "the reference records the quiet readings' best, not the busy reading");
        std::filesystem::remove(file);
    }
    // RX-431: a malformed row (infinite, trailing text, not a number, non-positive) is skipped, a later valid row for
    // the key still loads, and with no valid row there is no reference (the start measures).
    {
        using infernix::runtime::expert_offload::load_cpu_rate_reference;
        using infernix::runtime::expert_offload::save_cpu_rate_reference;
        const std::filesystem::path file = std::filesystem::temp_directory_path() / "infernix_cpu_rates_bad.cpu-rates";
        const auto write                 = [&](const std::string& text) {
            std::ofstream out(file, std::ios::trunc);
            out << text;
        };
        write("a\tinf\t48000\t2026-12-01\na\t4200x\t48000\t2026-12-02\na\tabc\t48000\t2026-12-03\n"
              "a\t100\t-5\t2026-12-04\na\t100\tnan\t2026-12-05\n");
        check(!load_cpu_rate_reference(file, "a"), "only malformed rows: no reference");
        write("a\tinf\t48000\t2026-12-01\na\t4200x\t48000\t2026-12-02\na\t18000\t47000\t2026-12-06\n");
        const auto loaded = load_cpu_rate_reference(file, "a");
        check(loaded && loaded->experts == 18'000.0 && loaded->columns == 47'000.0 && loaded->when == "2026-12-06",
              "a valid row after malformed ones is read");
        std::filesystem::remove(file);
        SettledCpuRates bad;
        bad.experts  = std::numeric_limits<double>::infinity();
        bad.columns  = 48'000.0;
        bad.quiet_experts = std::numeric_limits<double>::infinity();
        bad.quiet_columns = 48'000.0;
        bad.readings = {1.0};
        save_cpu_rate_reference(file, "a", bad);
        check(!std::filesystem::exists(file), "a non-finite rate is not saved");
    }
    check(!infernix::runtime::expert_offload::cpu_rate_machine_key().empty(), "the machine key names the machine");

    const std::uint32_t process = infernix::process_logical_cpus();
    const unsigned machine      = std::thread::hardware_concurrency();
    check(process >= 1, "the process may run on at least one logical CPU");
    check(machine == 0 || process <= machine, "the process's logical CPUs are at most the machine's");
    check(std::popcount(infernix::process_cpu_mask()) == static_cast<int>(process) || process > 64,
          "the process's CPU mask is not its logical CPUs");

    // RX-499: a cpuset that allows only each core's second sibling, or only some cores, keeps the allowed CPUs.
    {
        using infernix::PhysicalCore;
        const std::vector<PhysicalCore> machine_cores{{0b0011, 1}, {0b1100, 1}, {0b110000, 0}};
        const auto second_only = infernix::restrict_cores(machine_cores, 0b101010);
        check(second_only.size() == 3 && second_only[0].cpus == 0b0010 && second_only[1].cpus == 0b1000 &&
                  second_only[2].cpus == 0b100000 && second_only[0].efficiency == 1,
              "a second-sibling-only cpuset lost its allowed siblings");
        const auto sparse = infernix::restrict_cores(machine_cores, 0b0001);
        check(sparse.size() == 1 && sparse[0].cpus == 0b0001, "cores outside a sparse cpuset were kept");
        check(infernix::restrict_cores(machine_cores, 0).size() == 3, "an unknown mask dropped cores");
        // The fast and slow cores the round thread and the background threads are placed on: of the CPUs the process was
        // given, and none where those are of one class, so that no thread leaves them.
        using infernix::class_cpus;
        for (const std::uint64_t all : {std::uint64_t{0b111111}, std::uint64_t{0}}) {
            check(class_cpus(machine_cores, all, false) == 0b001111 && class_cpus(machine_cores, all, true) == 0b110000,
                  "with every CPU allowed a class is all of its cores' CPUs");
        }
        check(class_cpus(machine_cores, 0b010010, false) == 0b000010 && class_cpus(machine_cores, 0b010010, true) == 0b010000,
              "a class took CPUs outside the process's");
        check(class_cpus(machine_cores, 0b001111, false) == 0 && class_cpus(machine_cores, 0b001111, true) == 0 &&
                  class_cpus(machine_cores, 0b110000, false) == 0,
              "CPUs of one class left a class to move threads to");
        check(class_cpus({}, 0b1, true) == 0, "no topology: no class");
    }

    const auto cores = infernix::physical_cores();
    if (cores.empty()) {
        std::printf("no CPU topology on this platform or machine; no core to check\n");
        return g_failures == 0 ? 0 : 1;
    }
    std::uint64_t seen = 0;
    bool disjoint = true, nonempty = true;
    for (const auto& core : cores) {
        nonempty &= core.cpus != 0;
        disjoint &= (seen & core.cpus) == 0;
        seen |= core.cpus;
    }
    check(nonempty, "every physical core has a logical CPU");
    check(disjoint, "no logical CPU belongs to two physical cores");
    const unsigned logical = std::thread::hardware_concurrency();
    check(logical == 0 || static_cast<unsigned>(std::popcount(seen)) <= logical,
          "the cores hold at most the machine's logical CPUs");
    check(infernix::first_cpu(cores.front().cpus) >= 0 &&
              ((cores.front().cpus >> infernix::first_cpu(cores.front().cpus)) & 1U) != 0,
          "a core's first CPU is one of its own");
    check(infernix::first_cpu(0) == -1, "an empty mask has no first CPU");

    // Pin to the last core's first thread and back.
    const std::uint64_t one = std::uint64_t{1} << infernix::first_cpu(cores.back().cpus);
    const std::uint64_t before = infernix::set_current_thread_cpus(one);
    check(before != 0, "the thread's previous mask is reported");
    check(infernix::set_current_thread_cpus(before) == one, "the pinned mask is reported when restoring");
    check(infernix::set_current_thread_cpus(0) == 0, "an empty mask changes nothing");

    // The round thread runs before ordinary work, and no other thread changes with it.
    bool raised = false;
#ifdef _WIN32
    int priority = 0;
    std::thread([&] {
        raised   = infernix::raise_current_thread();
        priority = ::GetThreadPriority(::GetCurrentThread());
    }).join();
    check(priority == THREAD_PRIORITY_ABOVE_NORMAL, "a raised thread is above normal");
    check(::GetThreadPriority(::GetCurrentThread()) == THREAD_PRIORITY_NORMAL, "raising a thread left the others alone");
#else
    std::thread([&] { raised = infernix::raise_current_thread(); }).join();
#endif
    check(raised, "a thread may be raised");

    // A hybrid CPU's fastest and slowest cores (the round thread's and the host workers' placements): whole cores of
    // the topology as far as this process may run on them, apart, and both empty on a CPU of one class.
    const std::uint64_t fast = infernix::fast_core_cpus(), slow = infernix::slow_core_cpus();
    check((fast & slow) == 0, "no logical CPU is both fast and slow");
    check((fast == 0) == (slow == 0), "a CPU of one class has neither; a hybrid CPU has both");
    check(((fast | slow) & ~seen) == 0, "the fast and slow CPUs are the topology's");
    const std::uint64_t given = infernix::process_cpu_mask();
    check(given == 0 || ((fast | slow) & ~given) == 0, "a fast or slow CPU is not this process's");
    for (const infernix::PhysicalCore& core : infernix::restrict_cores(cores, given)) {
        check((core.cpus & fast) == 0 || (core.cpus & fast) == core.cpus, "a fast core's every logical CPU is fast");
        check((core.cpus & slow) == 0 || (core.cpus & slow) == core.cpus, "a slow core's every logical CPU is slow");
    }

    std::printf("%zu physical cores, %d logical CPUs\n", cores.size(), std::popcount(seen));
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all CPU topology checks passed\n");
    return 0;
}
