#pragma once

// What the prefix cache keeps for requests that are waiting (hybrid-prefix-cache-spec §9.6) and for conversations whose client is
// expected back (§9.7). Host bookkeeping, at a request's end, a binding and the Engine's admission pass: no decode round comes here.
//
// `Cache`: a cache whose captures publish when their copies land, under the id their caller gave them: capture_result(id), empty
// until then, forget_capture(id), and index().

#include "runtime/prefix_cache/prefix_index.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace infernix::runtime::prefix_cache {

// The snapshots kept, soonest needed first (PrefixCacheIndex::set_queue_holds). A snapshot several requests resume from takes one place.
class QueueHolds {
public:
    [[nodiscard]] bool full() const noexcept { return count_ == refs_.size(); }
    void add(SnapshotRef snapshot) noexcept {
        const auto held = refs();
        if (!full() && std::find(held.begin(), held.end(), snapshot) == held.end()) { refs_[count_++] = snapshot; }
    }
    [[nodiscard]] std::span<const SnapshotRef> refs() const noexcept { return std::span(refs_).first(count_); }

private:
    std::array<SnapshotRef, kMaxQueueHolds> refs_;
    std::size_t count_ = 0;
};

// Tool-call holds: after a reply that ends in a tool call the client is back within the tool's run time, so what the conversation's
// next turn resumes from is kept like a waiting request's, behind every one of those, until a deadline or that turn. A rebuilt cache
// knows none of their captures and snapshots: they then hold nothing and go at their deadlines.
class ToolHolds {
public:
    using Clock = std::chrono::steady_clock;

    // Without it nothing is kept and finished() takes no capture.
    void enable(bool on) {
        enabled_ = on;
        if (on) { holds_.reserve(kMaxQueueHolds + 1); }
    }

    // A request has finished. Takes the last two of `captures` (its accepted ones, oldest first): the state after the reply, for a
    // client that sends it back as it was, and the one before it, for one that does not. They stay known until the next request
    // finishes, or through the hold. `source`: the snapshot the request started from, which serves its next turn when it took none.
    template <class Cache>
    void finished(Cache& cache, std::vector<std::uint64_t>& captures, std::optional<SnapshotRef> source) noexcept {
        finished_without_state(cache);
        if (!enabled_) { return; }
        finished_.source = source;
        for (std::uint64_t& capture : finished_.captures) {
            if (captures.empty()) { break; }
            capture = captures.back();
            captures.pop_back();
        }
    }

    // A request has finished and left nothing its next turn may use (what it published is withdrawn).
    template <class Cache>
    void finished_without_state(Cache& cache) noexcept {
        drop(cache, finished_);
        finished_ = {};
    }

    // The request that finished last ended in a tool call, or was the idle pass over such a turn, which leaves a later state of the
    // same conversation: that replaces the hold it started from.
    template <class Cache>
    void place(Cache& cache, Clock::time_point deadline) noexcept {
        Hold hold = std::exchange(finished_, {});
        if (!enabled_ || (hold.captures[0] == 0 && !hold.source)) { return; }
        if (hold.source) { end(cache, *hold.source, false); }
        hold.deadline = deadline;
        holds_.insert(std::upper_bound(holds_.begin(), holds_.end(), deadline,
                                       [](Clock::time_point at, const Hold& other) { return at < other.deadline; }),
                      hold);
        if (holds_.size() > kMaxQueueHolds) {
            drop(cache, holds_.back());
            holds_.pop_back();
        }
        changed_ = true;
        ++placed_;
    }

    // A client's request resumes from `snapshot`: the hold on it has served.
    template <class Cache>
    void resumed(Cache& cache, SnapshotRef snapshot) noexcept { end(cache, snapshot, true); }

    // Whether the holds in the index are out of date: one placed, ended or past its deadline, or a capture that has landed since.
    template <class Cache>
    [[nodiscard]] bool stale(const Cache& cache) const noexcept {
        if (changed_ || holds_.empty()) { return changed_; }
        const auto now = Clock::now();
        return std::any_of(holds_.begin(), holds_.end(), [&](const Hold& hold) {
            if (hold.deadline <= now) { return true; }
            for (std::size_t i = 0; i < hold.captures.size(); ++i) {
                if (hold.captures[i] != 0 && !hold.landed[i] && cache.capture_result(hold.captures[i])) { return true; }
            }
            return false;
        });
    }

    // Adds them to `out`, the soonest deadline first. `endpoints`: whether a client's request may resume from a reply's own state.
    template <class Cache>
    void apply(Cache& cache, bool endpoints, QueueHolds& out) {
        const auto now = Clock::now();
        std::erase_if(holds_, [&](const Hold& hold) {
            if (hold.deadline > now) { return false; }
            drop(cache, hold);
            return true;
        });
        const auto& index = cache.index();
        for (Hold& hold : holds_) {
            for (std::size_t i = 0; i < hold.captures.size(); ++i) {
                const auto result = hold.captures[i] != 0 ? cache.capture_result(hold.captures[i]) : std::nullopt;
                hold.landed[i]    = result.has_value();
                if (result && index.valid(result->snapshot) && (endpoints || index.snapshot(result->snapshot).kind != SnapshotKind::Endpoint)) {
                    out.add(result->snapshot);
                    // Where the turn began, if the reply is its only state: a client that does not send the reply back as it was
                    // resumes there.
                    if (const SnapshotRef start = index.kept_source(result->snapshot); start.valid()) { out.add(start); }
                }
            }
            if (hold.captures[0] == 0 && index.valid(*hold.source)) { out.add(*hold.source); }
        }
        changed_ = false;
    }

    [[nodiscard]] std::uint64_t placed() const noexcept { return placed_; }
    // The capture results they keep known.
    template <class Cache>
    [[nodiscard]] std::size_t known(const Cache& cache) const noexcept {
        const auto landed = [&](const Hold& hold) {
            return static_cast<std::size_t>(std::ranges::count_if(
                hold.captures, [&](std::uint64_t id) { return id != 0 && cache.capture_result(id).has_value(); }));
        };
        std::size_t count = landed(finished_);
        for (const Hold& hold : holds_) { count += landed(hold); }
        return count;
    }

private:
    struct Hold {
        std::array<std::uint64_t, 2> captures{}; // the last first; 0: none
        std::array<bool, 2> landed{};            // as of the last apply()
        std::optional<SnapshotRef> source;
        Clock::time_point deadline;
    };

    template <class Cache>
    static void drop(Cache& cache, const Hold& hold) noexcept {
        for (const std::uint64_t id : hold.captures) {
            if (id != 0) { cache.forget_capture(id); }
        }
    }

    template <class Cache>
    void end(Cache& cache, SnapshotRef snapshot, bool returning) noexcept {
        // Two concurrent turns can leave different replies behind the same start. Placing one
        // never consumes its sibling. On return prefer an exact capture over an indirect tap.
        auto match = holds_.end();
        int best = 0;
        bool ambiguous = false;
        for (auto it = holds_.begin(); it != holds_.end(); ++it) {
            int rank = it->source == snapshot && it->captures[0] == 0 ? 2 : 0;
            for (const auto id : it->captures) {
                if (!id) { continue; }
                const auto result = cache.capture_result(id);
                if (result && result->snapshot == snapshot) { rank = 2; break; }
                if (returning && ((!result && it->source == snapshot) ||
                                  (result && cache.index().valid(result->snapshot) &&
                                   cache.index().kept_source(result->snapshot) == snapshot))) {
                    rank = 1;
                }
            }
            if (rank > best) {
                best = rank;
                match = it;
                ambiguous = false;
            } else if (rank == best) {
                ambiguous = true;
            }
        }
        if (!ambiguous && match != holds_.end()) {
            drop(cache, *match);
            holds_.erase(match);
            changed_ = true;
        }
    }

    bool enabled_ = false;
    bool changed_ = false;
    Hold finished_;           // of the request that finished last
    std::vector<Hold> holds_; // the soonest deadline first
    std::uint64_t placed_ = 0;
};

} // namespace infernix::runtime::prefix_cache
