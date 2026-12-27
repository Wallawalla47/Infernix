// The CPU expert team's rate reference (placement.h: load_cpu_rate_reference, save_cpu_rate_reference,
// cpu_rate_machine_key): a settled reading an earlier start left beside the saved expert state, which lets a start
// whose own readings agree with it skip the settling pause (settle_cpu_rates).

#include "runtime/expert_offload/placement.h"

#include "core/host_memory.h"
#include "core/temporary_sibling.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#    include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#    include <cpuid.h>
#endif

namespace infernix::runtime::expert_offload {

namespace {

// The CPU's brand string (CPUID leaves 0x80000002-4), trimmed; empty where there is none.
std::string cpu_brand() {
    char brand[49] = {};
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {};
    __cpuid(info, static_cast<int>(0x80000000U));
    if (static_cast<unsigned>(info[0]) < 0x80000004U) { return {}; }
    for (int i = 0; i < 3; ++i) {
        __cpuid(info, static_cast<int>(0x80000002U + static_cast<unsigned>(i)));
        std::memcpy(brand + 16 * i, info, 16);
    }
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(0x80000000U, &a, &b, &c, &d) == 0 || a < 0x80000004U) { return {}; }
    for (unsigned i = 0; i < 3; ++i) {
        unsigned regs[4] = {};
        if (__get_cpuid(0x80000002U + i, &regs[0], &regs[1], &regs[2], &regs[3]) == 0) { return {}; }
        std::memcpy(brand + 16 * i, regs, 16);
    }
#endif
    std::string out(brand);
    const auto first = out.find_first_not_of(' ');
    if (first == std::string::npos) { return {}; }
    return out.substr(first, out.find_last_not_of(' ') - first + 1);
}

std::string today() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char text[16];
    std::strftime(text, sizeof(text), "%Y-%m-%d", &local);
    return text;
}

} // namespace

std::string cpu_rate_machine_key() {
    const std::uint64_t gib = host_memory_snapshot().total_physical >> 30;
    return "cpu " + cpu_brand() + " | logical " + std::to_string(std::thread::hardware_concurrency()) + " | ram " +
           std::to_string(gib) + " GiB";
}

namespace {
// A rate field: a finite positive number the whole field spells.
std::optional<double> parse_rate(const std::string& field) {
    try {
        std::size_t used = 0;
        const double value = std::stod(field, &used);
        if (used == field.size() && std::isfinite(value) && value > 0.0) { return value; }
    } catch (...) {}
    return std::nullopt;
}
} // namespace

// The file: one line a key, "<key>\t<experts/s>\t<expert columns/s>\t<date>". Keys hold no tab or line break.
// A malformed row is skipped; a later valid row for the key still counts.
std::optional<CpuRateReference> load_cpu_rate_reference(const std::filesystem::path& path, const std::string& key) {
    try {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::string stored, experts, columns, when;
            if (!std::getline(fields, stored, '\t') || stored != key || !std::getline(fields, experts, '\t') ||
                !std::getline(fields, columns, '\t') || !std::getline(fields, when)) {
                continue;
            }
            const std::optional<double> e = parse_rate(experts), c = parse_rate(columns);
            if (e && c) { return CpuRateReference{.experts = *e, .columns = *c, .when = when}; }
        }
    } catch (...) {}
    return std::nullopt;
}

namespace {
// Writes the file again without `key`'s lines and, with `row`, with that one. Returns why it could not, else nothing.
std::string rewrite_cpu_rates(const std::filesystem::path& file, const std::string& key, const std::string* row) {
    try {
        std::vector<std::string> kept;
        bool held = false;
        {
            std::ifstream in(file);
            // A registry that exists and cannot be read is kept as it is: replacing it with this key's row alone
            // would drop every other key's reference (DR-681).
            if (!in.is_open()) {
                std::error_code error;
                if (std::filesystem::exists(file, error) || error) { return "cannot read " + file.string(); }
            }
            std::string line;
            while (std::getline(in, line)) {
                if (line.rfind(key + '\t', 0) == 0) {
                    held = true;
                } else if (!line.empty()) {
                    kept.push_back(line);
                }
            }
            // A read error part-way: the rows read are not the whole registry.
            if (in.bad()) { return "cannot read " + file.string(); }
        }
        if (row != nullptr) {
            kept.push_back(*row);
        } else if (!held) {
            return {};
        }
        TemporarySibling temporary(file);
        {
            // Closed and checked before the rename: a failed write keeps the previous rate table (RX-132).
            std::ofstream out(temporary.path(), std::ios::trunc);
            for (const std::string& line : kept) { out << line << '\n'; }
            out.close();
            if (out.fail()) { return "writing " + temporary.path().string() + " failed"; }
        }
        temporary.publish();
    } catch (const std::exception& error) { return error.what(); }
    return {};
}
} // namespace

std::string forget_cpu_rate_reference(const std::filesystem::path& path, const std::string& key) {
    if (path.empty() || key.empty()) { return {}; }
    return rewrite_cpu_rates(path, key, nullptr);
}

std::string save_cpu_rate_reference(const std::filesystem::path& path, const std::string& key, const SettledCpuRates& rates) {
    // The quiet readings' best, never a busy reading's (DR-467): a reference stands for the quiet machine.
    if (path.empty() || rates.readings.empty() || rates.confirmed || rates.busy_share >= 0.0 || rates.unverified ||
        key.find_first_of("\t\n\r") != std::string::npos || !std::isfinite(rates.quiet_experts) ||
        !std::isfinite(rates.quiet_columns) || rates.quiet_experts <= 0.0 || rates.quiet_columns <= 0.0) {
        return {};
    }
    char numbers[96];
    std::snprintf(numbers, sizeof(numbers), "\t%.0f\t%.0f\t", rates.quiet_experts, rates.quiet_columns);
    const std::string row = key + numbers + today();
    return rewrite_cpu_rates(path, key, &row);
}

} // namespace infernix::runtime::expert_offload
