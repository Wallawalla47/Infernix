#pragma once

// Usage accounting: tokens and requests per local day, configuration and client, from the server's
// own per-request rows (GET /metrics?format=json, matched to the launcher's requests by the
// X-Infernix-Proxy-Id it sent). Kept in infernix-launcher-usage.json beside the memory file, written
// at most every 30 seconds and when the launcher stops.

#include "launcher/util.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>

namespace infernix::launcher {

struct UsageSample {
    std::int64_t t = 0; // when it ended (Unix ms)
    std::string config_id;
    std::string model; // the configuration's model id then
    std::string client;
    bool failed = false;
    std::uint64_t prompt_tokens  = 0;
    std::uint64_t cached_tokens  = 0;
    std::uint64_t prefill_tokens = 0;
    std::uint64_t output_tokens  = 0;
    // The output tokens decode produced (the server row's decode_tokens): each generation's first came from its
    // prefill. The decode rate is these over decode_s.
    std::uint64_t decode_tokens  = 0;
    double prefill_s = 0.0;
    double decode_s  = 0.0;
};

// "2026-10-31" (local time).
[[nodiscard]] std::string local_day(std::int64_t ms);
// The calendar day `days` after (or before, when negative) a "YYYY-MM-DD" day: calendar arithmetic, so a range of days
// keeps its length across a daylight-saving change. Throws std::invalid_argument for a day of another form.
[[nodiscard]] std::string add_days(const std::string& day, int days);
// True for a real Gregorian calendar date written "YYYY-MM-DD" (not 2026-02-30 or 2026-13-01).
[[nodiscard]] bool is_valid_day(const std::string& day);

class UsageBook {
public:
    static constexpr const char* kFile = "infernix-launcher-usage.json";

    // A ledger that cannot be read at the start is left as it is: what is gathered meanwhile is added to it, once, when
    // it can be read, and nothing is written before that.
    explicit UsageBook(std::filesystem::path dir);
    ~UsageBook();

    void add(const UsageSample& sample);
    // Rows of days in [from, to] (inclusive "YYYY-MM-DD").
    [[nodiscard]] Json rows(const std::string& from, const std::string& to) const;
    // Writes the file now when anything changed.
    void flush();
    // Writes the file when something changed and the last write was at least `interval_ms` ago: the launcher's
    // housekeeping thread calls it, so totals do not wait for later traffic to be saved.
    void flush_if_due(std::int64_t interval_ms = 30000);
    // Why the last save failed, once (then empty until another fails): the totals are kept and saved again later.
    [[nodiscard]] std::optional<std::string> take_save_failure();

private:
    struct Totals {
        std::string model;
        std::uint64_t requests = 0, failed = 0, prompt_tokens = 0, cached_tokens = 0, prefill_tokens = 0,
                      output_tokens = 0, decode_tokens = 0;
        double prefill_s = 0.0, decode_s = 0.0;
    };
    using Key = std::tuple<std::string, std::string, std::string>; // day, configuration, client

    // Reads the ledger and adds it to what was gathered meanwhile; false while it cannot be read.
    bool load_locked(std::chrono::milliseconds patience);
    void save_locked();
    [[nodiscard]] bool due_locked(std::int64_t interval_ms) const;

    std::filesystem::path file_;
    mutable std::mutex mutex_;
    std::map<Key, Totals> rows_;
    bool loaded_               = false; // the file has been read, or there is none
    bool dirty_                = false;
    std::chrono::steady_clock::time_point last_read_; // the last try while not loaded_
    std::optional<std::chrono::steady_clock::time_point> last_save_; // none yet: the next change is written
    std::optional<std::string> save_failure_;
};

} // namespace infernix::launcher
