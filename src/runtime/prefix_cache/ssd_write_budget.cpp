#include "runtime/prefix_cache/ssd_write_budget.h"

#include "core/temporary_sibling.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::runtime::prefix_cache {
namespace {

constexpr const char* kStateTag = "infernix-ssd-write-budget";
constexpr double kHourSeconds   = 3'600.0;

double seconds_between(SsdWriteBudget::Clock::time_point from, SsdWriteBudget::Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

SsdWriteBudget::SsdWriteBudget(std::uint64_t bytes_per_hour, std::filesystem::path state_file, Clock::time_point now)
    : bytes_per_hour_(bytes_per_hour), level_(static_cast<double>(bytes_per_hour)), last_(now),
      state_file_(std::move(state_file)) {
    if (bytes_per_hour == 0) { throw std::invalid_argument("an SSD write budget needs a positive hourly size"); }
    // A saved level refills from the time it was saved; a missing or unreadable file starts full. A time
    // after `now` (the clock was ahead when it was saved) refills from `now`.
    std::ifstream in(state_file_);
    std::string tag;
    double level           = 0.0;
    long long saved_millis = 0;
    if (in >> tag >> level >> saved_millis && tag == kStateTag && level >= 0.0) {
        level_ = std::min(level, static_cast<double>(bytes_per_hour_));
        last_  = Clock::time_point{std::chrono::milliseconds{saved_millis}};
        refill(now);
    }
}

double SsdWriteBudget::level_at(Clock::time_point now) const noexcept {
    const double seconds = seconds_between(last_, now);
    if (seconds <= 0.0) { return level_; }
    return std::min(static_cast<double>(bytes_per_hour_), level_ + seconds * static_cast<double>(bytes_per_hour_) / kHourSeconds);
}

void SsdWriteBudget::refill(Clock::time_point now) noexcept {
    level_ = level_at(now);
    // A clock set back refills from its new time rather than waiting for it to pass the old one.
    last_ = now;
}

double SsdWriteBudget::threshold(double share) const {
    // The value above which the recent candidates hold `share` of their bytes.
    std::vector<Offer> offers(recent_.begin(), recent_.begin() + static_cast<std::ptrdiff_t>(recent_count_));
    std::sort(offers.begin(), offers.end(), [](const Offer& a, const Offer& b) { return a.value > b.value; });
    double total = 0.0;
    for (const Offer& offer : offers) { total += static_cast<double>(offer.bytes); }
    double kept = 0.0;
    for (const Offer& offer : offers) {
        kept += static_cast<double>(offer.bytes);
        if (kept >= share * total) { return offer.value; }
    }
    return offers.empty() ? 0.0 : offers.back().value;
}

bool SsdWriteBudget::admit(double value, std::uint64_t bytes, bool first, Clock::time_point now) {
    refill(now);
    if (first) {
        recent_[recent_next_] = Offer{.value = value, .bytes = bytes};
        recent_next_          = (recent_next_ + 1U) % kRecent;
        recent_count_         = std::min(recent_count_ + 1U, kRecent);
    }
    // Larger than what is left: passed over, except from a full bucket. A candidate larger than an hour's bytes
    // (one long conversation's unwritten path against a small budget) could otherwise never be written; from a
    // full bucket it takes the whole of it, so the hour's bytes still bound the rate.
    if (static_cast<double>(bytes) > level_) { return level_ >= static_cast<double>(bytes_per_hour_); }
    const double fill = level_ / static_cast<double>(bytes_per_hour_);
    if (fill >= 0.5 || recent_count_ == 0) { return true; }
    return value >= threshold(2.0 * fill);
}

std::uint64_t SsdWriteBudget::charge(std::uint64_t bytes) noexcept {
    const double taken = std::min(level_, static_cast<double>(bytes));
    level_ -= taken;
    return static_cast<std::uint64_t>(taken);
}

void SsdWriteBudget::refund(std::uint64_t bytes) noexcept {
    level_ = std::min(static_cast<double>(bytes_per_hour_), level_ + static_cast<double>(bytes));
}

std::uint64_t SsdWriteBudget::available_bytes(Clock::time_point now) const noexcept {
    return static_cast<std::uint64_t>(level_at(now));
}

void SsdWriteBudget::save(Clock::time_point now) const noexcept {
    try {
        // The level as of `now` (refill is a pure function of time, so saving it is the same as refilling).
        const double level = level_at(now);
        const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        TemporarySibling temporary(state_file_);
        {
            // Closed and checked before the rename: a write or flush that failed keeps the last good state rather than
            // replacing it with a short record (RX-132).
            std::ofstream out(temporary.path(), std::ios::trunc);
            out << kStateTag << ' ' << static_cast<long long>(level) << ' ' << static_cast<long long>(millis) << '\n';
            out.close();
            if (out.fail()) { return; }
        }
        // A rename that failed (the state file held open elsewhere, say) leaves no temporary file behind (the
        // destructor removes it); the budget then restarts from its next save, as it does without a file.
        std::error_code error;
        (void)temporary.publish(error);
    } catch (...) {
    }
}

} // namespace infernix::runtime::prefix_cache
