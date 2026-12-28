#include "launcher/usage.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <stdexcept>

namespace infernix::launcher {

std::string local_day(std::int64_t ms) {
    const std::time_t seconds = static_cast<std::time_t>(ms / 1000);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char day[16];
    std::strftime(day, sizeof(day), "%Y-%m-%d", &local);
    return day;
}

bool is_valid_day(const std::string& day) {
    if (day.size() != 10 || day[4] != '-' || day[7] != '-') { return false; }
    for (std::size_t i = 0; i < day.size(); ++i) {
        if (i != 4 && i != 7 && (day[i] < '0' || day[i] > '9')) { return false; }
    }
    const int y      = std::stoi(day.substr(0, 4));
    const int m      = std::stoi(day.substr(5, 2));
    const int d      = std::stoi(day.substr(8, 2));
    const bool leap  = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    static const int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m < 1 || m > 12 || d < 1) { return false; }
    return d <= month_days[m - 1] + (m == 2 && leap ? 1 : 0);
}

std::string add_days(const std::string& day, const int days) {
    int y = 0;
    unsigned m = 0;
    unsigned d = 0;
    char tail  = 0;
    if (!is_valid_day(day)) { throw std::invalid_argument("a day is a real calendar date, YYYY-MM-DD: " + day); }
    if (std::sscanf(day.c_str(), "%4d-%2u-%2u%c", &y, &m, &d, &tail) != 3) {
        throw std::invalid_argument("a day is YYYY-MM-DD: " + day);
    }
    // Days since 1970-01-01 of a proleptic Gregorian date, and back (H. Hinnant's civil-day algorithms).
    y -= m <= 2 ? 1 : 0;
    const long long era  = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe   = static_cast<unsigned>(y - era * 400);
    const unsigned doy   = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const unsigned doe   = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    long long z          = era * 146097 + static_cast<long long>(doe) - 719468 + days;
    z += 719468;
    const long long era2 = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe2  = static_cast<unsigned>(z - era2 * 146097);
    const unsigned yoe2  = (doe2 - doe2 / 1460 + doe2 / 36524 - doe2 / 146096) / 365;
    const unsigned doy2  = doe2 - (365 * yoe2 + yoe2 / 4 - yoe2 / 100);
    const unsigned mp    = (5 * doy2 + 2) / 153;
    const unsigned d2    = doy2 - (153 * mp + 2) / 5 + 1;
    const unsigned m2    = mp < 10 ? mp + 3 : mp - 9;
    const long long y2   = static_cast<long long>(yoe2) + era2 * 400 + (m2 <= 2 ? 1 : 0);
    char out[32];
    std::snprintf(out, sizeof(out), "%04lld-%02u-%02u", y2, m2, d2);
    return out;
}

UsageBook::UsageBook(std::filesystem::path dir) : file_(std::move(dir) / kFile) {
    if (!load_locked(kFilePatience)) { // said once; the launcher's event log takes it (take_save_failure)
        save_failure_ = "cannot read " + path_utf8(file_) +
                        " (another program holds it, or it may not be read): it is "
                        "left as it is, and what is used meanwhile is added to it once it can be read";
    }
}

UsageBook::~UsageBook() { flush(); }

namespace {

// A saved counter: a non-negative integer, else the fallback (a negative or fractional value must not wrap to
// nearly 2^64).
std::uint64_t counter_or(const Json& row, const char* key, std::uint64_t fallback) {
    const auto it = row.find(key);
    if (it == row.end() || !it->is_number_integer()) { return fallback; }
    if (it->is_number_unsigned()) { return it->get<std::uint64_t>(); }
    const std::int64_t value = it->get<std::int64_t>();
    return value < 0 ? fallback : static_cast<std::uint64_t>(value);
}

} // namespace

bool UsageBook::load_locked(const std::chrono::milliseconds patience) {
    last_read_          = std::chrono::steady_clock::now();
    const FileRead file = read_file_state(file_, patience);
    if (file.state == FileState::Unreadable) { return false; }
    if (file.state == FileState::Missing) { return loaded_ = true; }
    Json data;
    try {
        data = Json::parse(file.text);
    } catch (const Json::exception&) { data = Json(); }
    if (!data.is_object() || !data.contains("rows") || !data["rows"].is_array()) {
        // Unreadable or wrong-shaped: start empty, and keep the file for inspection (the next save replaces it).
        std::filesystem::path aside = file_;
        aside += ".invalid";
        std::error_code failed;
        std::filesystem::rename(file_, aside, failed);
        if (failed) { return false; } // not kept yet, so not written over
        std::fprintf(stderr, "launcher: %s is not a usage ledger; moved aside\n", path_utf8(file_).c_str());
        return loaded_ = true;
    }
    std::map<Key, Totals> stored;
    for (const Json& row : data["rows"]) {
        if (!row.is_object()) { continue; }
        Totals totals;
        totals.model          = json_or<std::string>(row, "model", "");
        totals.requests       = counter_or(row, "requests", 0);
        totals.failed         = counter_or(row, "failed", 0);
        totals.prompt_tokens  = counter_or(row, "prompt_tokens", 0);
        totals.cached_tokens  = counter_or(row, "cached_tokens", 0);
        totals.prefill_tokens = counter_or(row, "prefill_tokens", 0);
        totals.output_tokens  = counter_or(row, "output_tokens", 0);
        // A row saved before 2026-12-04 has no decode tokens: one fewer than the output per request is its best
        // estimate (exact when every request produced output in one generation).
        totals.decode_tokens = counter_or(
            row, "decode_tokens",
            totals.output_tokens > totals.requests ? totals.output_tokens - totals.requests : 0);
        totals.prefill_s      = json_or<double>(row, "prefill_s", 0.0);
        totals.decode_s       = json_or<double>(row, "decode_s", 0.0);
        stored[{json_or<std::string>(row, "day", ""), json_or<std::string>(row, "config_id", ""),
                json_or<std::string>(row, "client", "")}] = totals;
    }
    // What was gathered while the file could not be read, once.
    for (const auto& [key, gathered] : rows_) {
        Totals& totals = stored[key];
        totals.model   = gathered.model;
        totals.requests += gathered.requests;
        totals.failed += gathered.failed;
        totals.prompt_tokens += gathered.prompt_tokens;
        totals.cached_tokens += gathered.cached_tokens;
        totals.prefill_tokens += gathered.prefill_tokens;
        totals.output_tokens += gathered.output_tokens;
        totals.decode_tokens += gathered.decode_tokens;
        totals.prefill_s += gathered.prefill_s;
        totals.decode_s += gathered.decode_s;
    }
    rows_ = std::move(stored);
    return loaded_ = true;
}

void UsageBook::add(const UsageSample& sample) {
    std::lock_guard lock(mutex_);
    Totals& totals = rows_[{local_day(sample.t), sample.config_id, sample.client}];
    totals.model   = sample.model;
    ++totals.requests;
    totals.failed += sample.failed ? 1 : 0;
    totals.prompt_tokens += sample.prompt_tokens;
    totals.cached_tokens += sample.cached_tokens;
    totals.prefill_tokens += sample.prefill_tokens;
    totals.output_tokens += sample.output_tokens;
    totals.decode_tokens += sample.decode_tokens;
    totals.prefill_s += sample.prefill_s;
    totals.decode_s += sample.decode_s;
    dirty_ = true;
    if (due_locked(30000)) { save_locked(); }
}

Json UsageBook::rows(const std::string& from, const std::string& to) const {
    std::lock_guard lock(mutex_);
    Json out = Json::array();
    for (const auto& [key, totals] : rows_) {
        const auto& [day, config_id, client] = key;
        if (day < from || day > to) { continue; }
        out.push_back({{"day", day},
                       {"config_id", config_id},
                       {"model", totals.model},
                       {"client", client},
                       {"requests", totals.requests},
                       {"failed", totals.failed},
                       {"prompt_tokens", totals.prompt_tokens},
                       {"cached_tokens", totals.cached_tokens},
                       {"prefill_tokens", totals.prefill_tokens},
                       {"output_tokens", totals.output_tokens},
                       {"decode_tokens", totals.decode_tokens},
                       {"prefill_s", totals.prefill_s},
                       {"decode_s", totals.decode_s}});
    }
    return out;
}

void UsageBook::flush() {
    std::lock_guard lock(mutex_);
    if (!dirty_) { return; }
    if (!loaded_) { (void)load_locked(kFilePatience); }
    save_locked();
}

void UsageBook::flush_if_due(const std::int64_t interval_ms) {
    std::lock_guard lock(mutex_);
    if (!loaded_) { // tried again each second, so that the history shows soon after the file is free
        const std::chrono::milliseconds wait(std::min<std::int64_t>(interval_ms, 1000));
        if (std::chrono::steady_clock::now() - last_read_ < wait || !load_locked({})) { return; }
    }
    if (dirty_ && due_locked(interval_ms)) { save_locked(); }
}

// By the steady clock: a wall clock set back would hold the saves off for as long as the step.
bool UsageBook::due_locked(const std::int64_t interval_ms) const {
    return !last_save_ || std::chrono::steady_clock::now() - *last_save_ >= std::chrono::milliseconds(interval_ms);
}

void UsageBook::save_locked() {
    last_save_ = std::chrono::steady_clock::now();
    if (!loaded_ && !load_locked({})) { return; } // stays dirty
    Json rows = Json::array();
    for (const auto& [key, totals] : rows_) {
        const auto& [day, config_id, client] = key;
        rows.push_back({{"day", day},
                        {"config_id", config_id},
                        {"model", totals.model},
                        {"client", client},
                        {"requests", totals.requests},
                        {"failed", totals.failed},
                        {"prompt_tokens", totals.prompt_tokens},
                        {"cached_tokens", totals.cached_tokens},
                        {"prefill_tokens", totals.prefill_tokens},
                        {"output_tokens", totals.output_tokens},
                        {"decode_tokens", totals.decode_tokens},
                        {"prefill_s", totals.prefill_s},
                        {"decode_s", totals.decode_s}});
    }
    try {
        write_file_atomic(file_, Json{{"schema", 1}, {"rows", rows}}.dump(1) + "\n");
        dirty_ = false; // clean only once published, so a flush after a failed write retries
    } catch (const std::exception& error) { // not printed: see Store::save
        save_failure_ = error.what();
    }
}

std::optional<std::string> UsageBook::take_save_failure() {
    std::lock_guard lock(mutex_);
    return std::exchange(save_failure_, std::nullopt);
}

} // namespace infernix::launcher
