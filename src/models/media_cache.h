#pragma once

// A frontend's bounded cache of preprocessed media, shared by the families that take images: one build per key at a
// time (later requests wait on it), a worker pool for the builds, a retained-byte limit with least-recently-used
// eviction, and a live-byte account that every payload is charged to until its last holder lets it go. A family gives
// its key, its prepared media and what only it knows through Traits:
//   using Key   = ...;  using KeyHash = ...;             // what names one prepared result
//   using Media = ...;                                   // copyable, cheap (a shared payload and its description)
//   static std::size_t bytes(const Media&);              // the payload's bytes; throws without a payload
//   static bool producer_error(const std::exception_ptr&) noexcept; // an error of the producing request, not the media

#include "core/host_worker_pool.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace infernix::models {

enum class MediaCacheDisposition : std::uint8_t {
    Hit,
    Producer,
    SingleflightWaiter,
};

struct MediaCacheRequestStats {
    std::size_t hits               = 0;
    std::size_t misses             = 0;
    std::size_t singleflight_waits = 0;
    std::size_t built_patch_bytes  = 0;
    std::size_t reused_patch_bytes = 0;
    double build_seconds           = 0.0;
};

struct MediaCacheStats {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

[[nodiscard]] MediaCacheSummary media_cache_summary(const MediaCacheStats& stats) noexcept;

// A single-flight waiter's flight failed for its producer's own reasons, not the media's: the producer's control
// tripped (cancelled or expired) or its per-request vision budget was exceeded, or the build never started. The waiter
// prepares the item again under its own control (begin_prepare with its own builder). A content error (undecodable
// media, one item over Vision's capacity) is shared with every waiter instead.
class MediaFlightAbandoned final : public std::runtime_error {
public:
    MediaFlightAbandoned() : std::runtime_error("the shared media preparation failed for its producer's own reasons") {}
};

void check_preparation_control(const PreparationControl& control, std::string_view stage = "preparation");

// The requests that may prepare media at once, so that those preparing never wait on each other's live bytes.
struct MediaPreparationGate {
    explicit MediaPreparationGate(std::size_t maximum_) : maximum(maximum_) {}

    std::mutex mutex;
    std::condition_variable changed;
    const std::size_t maximum;
    std::size_t active = 0;
};

class MediaPreparationPermit {
public:
    MediaPreparationPermit() noexcept = default;
    explicit MediaPreparationPermit(std::shared_ptr<MediaPreparationGate> gate) noexcept; // one already counted
    ~MediaPreparationPermit();
    MediaPreparationPermit(MediaPreparationPermit&&) noexcept;
    MediaPreparationPermit& operator=(MediaPreparationPermit&&) noexcept;

    MediaPreparationPermit(const MediaPreparationPermit&)            = delete;
    MediaPreparationPermit& operator=(const MediaPreparationPermit&) = delete;

    void reset() noexcept { release(); }

private:
    void release() noexcept;
    std::shared_ptr<MediaPreparationGate> gate_;
};

namespace detail {

struct MediaMemoryAccount {
    explicit MediaMemoryAccount(std::size_t limit_) : limit(limit_) {}

    bool try_reserve(std::size_t bytes);
    void release(std::size_t bytes) noexcept;
    [[nodiscard]] std::size_t current() const;
    // Whether try_reserve would have room now; `mutex` held.
    [[nodiscard]] bool fits(std::size_t bytes) const noexcept { return bytes <= limit && live <= limit - bytes; }

    mutable std::mutex mutex;
    std::condition_variable changed;
    const std::size_t limit;
    std::size_t live = 0;
};

// The thread count, after the limits are judged: a rejected configuration starts no worker (DR-257).
[[nodiscard]] std::uint32_t media_cache_threads(std::uint32_t requested, std::size_t live_capacity_bytes,
                                                std::size_t maximum_request_bytes);

// Whether a failed build belongs to its producer's control (tripped by then, or the error is a trip) rather than to
// the media; nullopt when neither says so and the family decides. When unsure it is the producer's: a waiter that
// prepares again pays a build, one that inherits a foreign error fails for nothing. The cancellation callback is the
// producer's own code and may throw; that never escapes: the flight must always finish, or its waiters wait on a build
// no one will complete (RX-471). A callback that cannot answer is the producer's, like any other doubt.
[[nodiscard]] bool media_control_error(const std::exception_ptr& error, const PreparationControl& control) noexcept;

} // namespace detail

template <class Media>
struct MediaFlight {
    std::mutex mutex;
    std::condition_variable changed;
    Media result{};
    std::exception_ptr error;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point finished;
    std::size_t bytes = 0;
    bool done         = false;
    // The error is the producer's own (its control or per-request budget, or no build at all): a waiter prepares again.
    bool abandoned = false;
};

template <class Media>
struct PendingMediaItem {
    MediaCacheDisposition disposition = MediaCacheDisposition::Hit;
    Media ready{};
    std::shared_ptr<MediaFlight<Media>> flight;
};

template <class Traits>
class MediaCache {
public:
    using Key     = typename Traits::Key;
    using Media   = typename Traits::Media;
    using Pending = PendingMediaItem<Media>;
    using Builder = std::function<Media()>;

    MediaCache(std::size_t capacity_bytes, std::size_t live_capacity_bytes, std::uint32_t preprocess_threads = 0,
               std::size_t maximum_request_bytes = 0)
        : threads_(detail::media_cache_threads(preprocess_threads, live_capacity_bytes, maximum_request_bytes)),
          state_(std::make_shared<State>(capacity_bytes, live_capacity_bytes)),
          request_gate_(std::make_shared<MediaPreparationGate>(
              maximum_request_bytes == 0 ? 1
                                         : std::max<std::size_t>(1, live_capacity_bytes / maximum_request_bytes))),
          workers_(std::make_shared<HostWorkerPool>(threads_, std::max<std::size_t>(64, threads_ * 8ULL))) {}

    MediaCache(const MediaCache&)            = delete;
    MediaCache& operator=(const MediaCache&) = delete;

    // `make()`'s object (a unique_ptr) with `bytes` reserved against the live-byte capacity until its last holder lets
    // it go. Waits for live bytes, evicting retained media first.
    template <class Payload, class Make>
    [[nodiscard]] std::shared_ptr<Payload> allocate(std::size_t bytes, const PreparationControl& control, Make make) {
        if (bytes > state_->account->limit) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "one prepared media payload exceeds the configured live-byte capacity");
        }
        for (;;) {
            check_preparation_control(control);
            if (state_->account->try_reserve(bytes)) { break; }
            bool evicted = false;
            {
                std::lock_guard lock(state_->mutex);
                evicted = state_->evict_one_locked();
            }
            if (evicted) { continue; }
            std::unique_lock lock(state_->account->mutex);
            // A release between the attempt above and this lock has passed its notification: what is free says so.
            state_->account->changed.wait_for(lock, std::chrono::milliseconds(10), [&] { return state_->account->fits(bytes); });
        }
        Payload* payload = nullptr;
        try {
            payload = make().release();
        } catch (...) {
            state_->account->release(bytes);
            throw;
        }
        auto account = state_->account;
        return std::shared_ptr<Payload>(payload, [account = std::move(account), bytes](Payload* value) {
            delete value;
            account->release(bytes);
        });
    }

    [[nodiscard]] MediaPreparationPermit acquire_request(const PreparationControl& control) const {
        for (;;) {
            check_preparation_control(control);
            std::unique_lock lock(request_gate_->mutex);
            if (request_gate_->active < request_gate_->maximum) {
                ++request_gate_->active;
                return MediaPreparationPermit(request_gate_);
            }
            request_gate_->changed.wait_for(lock, std::chrono::milliseconds(10));
        }
    }

    // The producer's builder runs under `control` (its trips stop the build early); a build that finished is a result
    // whatever the producer's control does afterwards.
    [[nodiscard]] Pending begin_prepare(const Key& key, const PreparationControl& control, Builder builder) {
        check_preparation_control(control);
        Pending pending;
        {
            std::lock_guard lock(state_->mutex);
            if (auto found = state_->ready.find(key); found != state_->ready.end()) {
                state_->lru.splice(state_->lru.begin(), state_->lru, found->second.lru);
                ++state_->hits;
                pending.disposition = MediaCacheDisposition::Hit;
                pending.ready       = found->second.media;
                return pending;
            }
            if (auto found = state_->inflight.find(key); found != state_->inflight.end()) {
                ++state_->singleflight_waits;
                pending.disposition = MediaCacheDisposition::SingleflightWaiter;
                pending.flight      = found->second;
                return pending;
            }
            pending.flight = std::make_shared<Flight>();
            state_->inflight.emplace(key, pending.flight);
            ++state_->misses;
            pending.disposition = MediaCacheDisposition::Producer;
        }

        try {
            // Inside the rollback: a copy of `control` that throws must not leave the flight published with no build.
            const auto checkpoint = [control] { check_preparation_control(control); };
            auto state            = state_;
            auto flight           = pending.flight;
            (void)workers_->submit(
                [state = std::move(state), key, control, builder = std::move(builder),
                 flight = std::move(flight)]() mutable { build(*state, key, control, builder, *flight); },
                checkpoint);
        } catch (...) {
            // The build never started (the producer's control tripped while it queued, or the pool refused it): no
            // verdict on the media, so a waiter prepares again.
            const std::exception_ptr error = std::current_exception();
            {
                std::lock_guard lock(state_->mutex);
                state_->inflight.erase(key);
            }
            {
                std::lock_guard lock(pending.flight->mutex);
                pending.flight->error     = error;
                pending.flight->abandoned = true;
                pending.flight->started   = Clock::now();
                pending.flight->finished  = pending.flight->started;
                pending.flight->done      = true;
            }
            pending.flight->changed.notify_all();
            std::rethrow_exception(error);
        }
        return pending;
    }

    // begin_prepare and await, preparing again (a copy of `builder`) when a flight it waited on was abandoned.
    [[nodiscard]] Media get_or_prepare(const Key& key, const PreparationControl& control, Builder builder,
                                       MediaCacheRequestStats& request_stats) {
        // Each attempt takes its own copy of the builder: a moved-from one would fail inside the worker as a shared error.
        for (;;) {
            try {
                return await(begin_prepare(key, control, builder), control, request_stats);
            } catch (const MediaFlightAbandoned&) {} // another request's flight failed for its own reasons: again
        }
    }

    // The flight's result, or its error: the producer gets its own; a waiter gets a content error, or
    // MediaFlightAbandoned for one that was the producer's own.
    [[nodiscard]] Media await(const Pending& pending, const PreparationControl& control,
                              MediaCacheRequestStats& request_stats) const {
        check_preparation_control(control);
        if (pending.disposition == MediaCacheDisposition::Hit) {
            ++request_stats.hits;
            request_stats.reused_patch_bytes += Traits::bytes(pending.ready);
            return pending.ready;
        }
        if (!pending.flight) { throw std::logic_error("pending media has no preprocessing flight"); }
        std::unique_lock lock(pending.flight->mutex);
        while (!pending.flight->done) {
            check_preparation_control(control);
            pending.flight->changed.wait_for(lock, std::chrono::milliseconds(10));
        }
        if (pending.flight->error) {
            if (pending.flight->abandoned && pending.disposition == MediaCacheDisposition::SingleflightWaiter) {
                throw MediaFlightAbandoned();
            }
            std::rethrow_exception(pending.flight->error);
        }
        // A success signal can race the caller's deadline or cancellation: judged again before success is reported (DR-256).
        check_preparation_control(control);
        if (pending.disposition == MediaCacheDisposition::Producer) {
            ++request_stats.misses;
            request_stats.built_patch_bytes += pending.flight->bytes;
            request_stats.build_seconds +=
                std::chrono::duration<double>(pending.flight->finished - pending.flight->started).count();
        } else {
            ++request_stats.singleflight_waits;
            request_stats.reused_patch_bytes += pending.flight->bytes;
        }
        return pending.flight->result;
    }

    // Returns once a flight the caller produced has finished, whatever its outcome, with no deadline: its builder,
    // which may read the producing request's stack, no longer runs. A hit or a single-flight waiter returns at once:
    // a waiter's flight is another request's. Copies and allocates nothing (RX-28).
    void settle(const Pending& pending) const noexcept {
        if (pending.disposition != MediaCacheDisposition::Producer || !pending.flight) { return; }
        std::unique_lock lock(pending.flight->mutex);
        pending.flight->changed.wait(lock, [&] { return pending.flight->done; });
    }

    [[nodiscard]] std::size_t live_capacity_bytes() const noexcept { return state_->account->limit; }

    [[nodiscard]] MediaCacheStats stats() const {
        MediaCacheStats out;
        {
            std::lock_guard lock(state_->mutex);
            out.capacity_bytes      = state_->capacity_bytes;
            out.live_capacity_bytes = state_->account->limit;
            out.retained_bytes      = state_->retained_bytes;
            out.entries             = state_->ready.size();
            out.inflight            = state_->inflight.size();
            out.hits                = state_->hits;
            out.misses              = state_->misses;
            out.singleflight_waits  = state_->singleflight_waits;
            out.evictions           = state_->evictions;
            out.oversize_bypasses   = state_->oversize_bypasses;
        }
        out.live_bytes                         = state_->account->current();
        const HostWorkerPool::Snapshot workers = workers_->snapshot();
        out.preprocess_threads                 = workers.threads;
        out.queued_tasks                       = workers.queued;
        out.active_tasks                       = workers.active;
        return out;
    }

private:
    using Clock   = std::chrono::steady_clock;
    using Flight  = MediaFlight<Media>;
    using KeyHash = typename Traits::KeyHash;

    struct Ready {
        Media media{};
        std::size_t bytes = 0;
        typename std::list<Key>::iterator lru;
    };

    struct State {
        State(std::size_t retained_capacity, std::size_t live_capacity)
            : capacity_bytes(retained_capacity),
              account(std::make_shared<detail::MediaMemoryAccount>(live_capacity)) {}

        // Retains `media` (bytes <= capacity_bytes) at the hot end, then evicts from the cold end until the retained
        // bytes fit; the new entry is never evicted (it alone fits). The map's node and the list's are both allocated
        // before the entry is charged, and a failure in either takes the other back, so the two structures always
        // hold the same keys (RX-27: a list node without its map entry ended the process at its eviction). False,
        // and nothing changed, when `key` is already retained.
        bool retain_locked(const Key& key, const Media& media, std::size_t bytes) {
            auto [slot, inserted] = ready.try_emplace(key);
            if (!inserted) { return false; }
            try {
                slot->second.media = media;
                lru.push_front(key);
            } catch (...) {
                ready.erase(slot);
                throw;
            }
            slot->second.bytes = bytes;
            slot->second.lru   = lru.begin();
            retained_bytes += bytes;
            while (retained_bytes > capacity_bytes && evict_one_locked()) {}
            return true;
        }

        bool evict_one_locked() {
            if (lru.empty()) { return false; }
            const Key key = lru.back();
            auto found    = ready.find(key);
            if (found == ready.end() || found->second.bytes > retained_bytes) { std::terminate(); }
            retained_bytes -= found->second.bytes;
            lru.pop_back();
            ready.erase(found);
            ++evictions;
            return true;
        }

        const std::size_t capacity_bytes;
        std::shared_ptr<detail::MediaMemoryAccount> account;
        mutable std::mutex mutex;
        std::list<Key> lru;
        std::unordered_map<Key, Ready, KeyHash> ready;
        std::unordered_map<Key, std::shared_ptr<Flight>, KeyHash> inflight;
        std::size_t retained_bytes       = 0;
        std::uint64_t hits               = 0;
        std::uint64_t misses             = 0;
        std::uint64_t singleflight_waits = 0;
        std::uint64_t evictions          = 0;
        // Built media not retained: larger than the cache, or (rarely) its retention failed to allocate.
        std::uint64_t oversize_bypasses  = 0;
    };

    static void build(State& state, const Key& key, const PreparationControl& control, Builder& builder, Flight& flight) {
        Media built{};
        std::exception_ptr error;
        bool abandoned = false;
        flight.started = Clock::now();
        try {
            // A build that finished is the media's result: a trip of the producer's control after it reaches the
            // producer through its own await, not every waiter's.
            built                   = builder();
            const std::size_t bytes = Traits::bytes(built);
            // Retaining it is the cache's own bookkeeping, not the media: a failure there (an allocation) leaves the
            // cache as it was, and the built media still answers this flight.
            try {
                std::lock_guard lock(state.mutex);
                if (bytes <= state.capacity_bytes) {
                    (void)state.retain_locked(key, built, bytes);
                } else {
                    ++state.oversize_bypasses;
                }
            } catch (...) {
                std::lock_guard lock(state.mutex);
                ++state.oversize_bypasses;
            }
            flight.bytes = bytes;
        } catch (...) {
            error     = std::current_exception();
            abandoned = detail::media_control_error(error, control) || Traits::producer_error(error);
        }
        const Clock::time_point finished = Clock::now();
        // Out of `inflight` before it is done: a waiter that prepares again finds no dead flight to wait on.
        {
            std::lock_guard lock(state.mutex);
            state.inflight.erase(key);
        }
        {
            std::lock_guard lock(flight.mutex);
            flight.result    = std::move(built);
            flight.error     = error;
            flight.abandoned = abandoned;
            flight.finished  = finished;
            flight.done      = true;
        }
        flight.changed.notify_all();
    }

    const std::uint32_t threads_;
    std::shared_ptr<State> state_;
    std::shared_ptr<MediaPreparationGate> request_gate_;
    std::shared_ptr<HostWorkerPool> workers_; // last: its threads end before the state goes
};

} // namespace infernix::models
