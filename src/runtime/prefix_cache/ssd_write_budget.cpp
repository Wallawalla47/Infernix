#include "runtime/prefix_cache/ssd_write_budget.h"

#include "core/temporary_sibling.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

namespace infernix::runtime::prefix_cache {
namespace {

constexpr const char* kStateTag = "infernix-ssd-write-budget";
constexpr double kHourSeconds   = 3'600.0;

template <class TimePoint> double seconds_between(TimePoint from, TimePoint to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

// The exclusive lock on the sidecar: held while the budget lives, dropped by the OS when the process ends.
struct SsdWriteBudget::OwnerLock {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    explicit OwnerLock(const std::filesystem::path& file) {
        const std::string busy = "the SSD write budget " + file.string() +
                                 " is in use by another SSD cache; give each its own --ssd-context-dir";
#ifdef _WIN32
        // No sharing: a second open fails with ERROR_SHARING_VIOLATION while this handle lives.
        handle = ::CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                               nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            const DWORD error = ::GetLastError();
            if (error == ERROR_SHARING_VIOLATION || error == ERROR_LOCK_VIOLATION) { throw std::runtime_error(busy); }
            throw std::runtime_error("cannot open " + file.string() + " (Windows error " + std::to_string(error) + ")");
        }
#else
        fd = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) { throw std::runtime_error("cannot open " + file.string()); }
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            throw std::runtime_error(busy);
        }
#endif
    }
    ~OwnerLock() {
#ifdef _WIN32
        ::CloseHandle(handle);
#else
        ::close(fd);
#endif
    }
    OwnerLock(const OwnerLock&)            = delete;
    OwnerLock& operator=(const OwnerLock&) = delete;
};

SsdWriteBudget::~SsdWriteBudget() = default;

SsdWriteBudget::SsdWriteBudget(std::uint64_t bytes_per_hour, std::filesystem::path state_file, WallClock::time_point wall_now,
                             Clock::time_point now)
    : bytes_per_hour_(bytes_per_hour), level_(static_cast<double>(bytes_per_hour)), last_(now),
      state_file_(std::move(state_file)) {
    if (bytes_per_hour == 0) { throw std::invalid_argument("an SSD write budget needs a positive hourly size"); }
    owner_ = std::make_unique<OwnerLock>(std::filesystem::path(state_file_) += ".lock");
    // A saved level refills over the wall time since it was saved (the downtime); a missing or unreadable file
    // starts full. A time after `wall_now` (the clock was ahead when it was saved) adds nothing.
    std::ifstream in(state_file_);
    std::string tag;
    double level           = 0.0;
    long long saved_millis = 0;
    if (in >> tag >> level >> saved_millis && tag == kStateTag && level >= 0.0) {
        level_ = std::min(level, static_cast<double>(bytes_per_hour_));
        const double downtime = seconds_between(WallClock::time_point{std::chrono::milliseconds{saved_millis}}, wall_now);
        if (downtime > 0.0) {
            level_ = std::min(static_cast<double>(bytes_per_hour_),
                              level_ + downtime * static_cast<double>(bytes_per_hour_) / kHourSeconds);
        }
    }
}

double SsdWriteBudget::level_at(Clock::time_point now) const noexcept {
    const double seconds = seconds_between(last_, now);
    if (seconds <= 0.0) { return level_; }
    return std::min(static_cast<double>(bytes_per_hour_), level_ + seconds * static_cast<double>(bytes_per_hour_) / kHourSeconds);
}

void SsdWriteBudget::refill(Clock::time_point now) noexcept {
    level_ = level_at(now);
    if (now > last_) { last_ = now; }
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

void SsdWriteBudget::save(WallClock::time_point wall_now, Clock::time_point now) const noexcept {
    try {
        // The level as of `now` (refill is a pure function of time, so saving it is the same as refilling), stamped
        // with the wall time the next start measures its downtime from.
        const double level = level_at(now);
        const auto millis  = std::chrono::duration_cast<std::chrono::milliseconds>(wall_now.time_since_epoch()).count();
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
