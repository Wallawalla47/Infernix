#include "models/media_cache.h"

#include "core/scoped_threads.h"

#include <string>

namespace infernix::models {
namespace {

using Clock = std::chrono::steady_clock;

} // namespace

MediaCacheSummary media_cache_summary(const MediaCacheStats& stats) noexcept {
    return MediaCacheSummary{
        .capacity_bytes      = stats.capacity_bytes,
        .live_capacity_bytes = stats.live_capacity_bytes,
        .retained_bytes      = stats.retained_bytes,
        .live_bytes          = stats.live_bytes,
        .entries             = stats.entries,
        .inflight            = stats.inflight,
        .queued_tasks        = stats.queued_tasks,
        .active_tasks        = stats.active_tasks,
        .preprocess_threads  = stats.preprocess_threads,
        .hits                = stats.hits,
        .misses              = stats.misses,
        .singleflight_waits  = stats.singleflight_waits,
        .evictions           = stats.evictions,
        .oversize_bypasses   = stats.oversize_bypasses,
    };
}

void check_preparation_control(const PreparationControl& control, std::string_view stage) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "inference request was cancelled during " + std::string(stage));
    }
    if (control.deadline != Clock::time_point{} && Clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired during " + std::string(stage));
    }
}

MediaPreparationPermit::MediaPreparationPermit(std::shared_ptr<MediaPreparationGate> gate) noexcept
    : gate_(std::move(gate)) {}

void MediaPreparationPermit::release() noexcept {
    if (!gate_) { return; }
    {
        std::lock_guard lock(gate_->mutex);
        if (gate_->active == 0) { std::terminate(); }
        --gate_->active;
    }
    gate_->changed.notify_one();
    gate_.reset();
}

MediaPreparationPermit::~MediaPreparationPermit() { release(); }

MediaPreparationPermit::MediaPreparationPermit(MediaPreparationPermit&&) noexcept = default;

MediaPreparationPermit& MediaPreparationPermit::operator=(MediaPreparationPermit&& other) noexcept {
    if (this == &other) { return *this; }
    release();
    gate_ = std::move(other.gate_);
    return *this;
}

namespace detail {

bool MediaMemoryAccount::try_reserve(std::size_t bytes) {
    std::lock_guard lock(mutex);
    if (bytes > limit || live > limit - bytes) { return false; }
    live += bytes;
    return true;
}

void MediaMemoryAccount::release(std::size_t bytes) noexcept {
    {
        std::lock_guard lock(mutex);
        if (bytes > live) { std::terminate(); }
        live -= bytes;
    }
    changed.notify_all();
}

std::size_t MediaMemoryAccount::current() const {
    std::lock_guard lock(mutex);
    return live;
}

std::uint32_t media_cache_threads(std::uint32_t requested, std::size_t live_capacity_bytes,
                                  std::size_t maximum_request_bytes) {
    const std::uint32_t threads = requested != 0 ? requested : cpu_share(1, 1, 16);
    if (live_capacity_bytes == 0) { throw std::invalid_argument("media live-byte capacity must be nonzero"); }
    if (threads == 0 || threads > 64) { throw std::invalid_argument("media preprocessing threads must be in [1,64]"); }
    if (maximum_request_bytes > live_capacity_bytes) {
        throw std::invalid_argument("maximum request media payload exceeds media live-byte capacity");
    }
    return threads;
}

bool media_control_error(const std::exception_ptr& error, const PreparationControl& control) noexcept {
    try {
        if (control.cancellation.requested() ||
            (control.deadline != Clock::time_point{} && Clock::now() >= control.deadline)) {
            return true;
        }
    } catch (...) { return true; }
    try {
        std::rethrow_exception(error);
    } catch (const RequestError& failure) {
        return failure.kind() == RequestErrorKind::Cancelled || failure.kind() == RequestErrorKind::QueueTimeout;
    } catch (...) { return false; }
}

} // namespace detail
} // namespace infernix::models
