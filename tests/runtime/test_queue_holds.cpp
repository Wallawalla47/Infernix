// What the prefix cache keeps for conversations expected back after a tool call (runtime/prefix_cache/queue_holds.h), over a cache
// that only knows which captures have landed: what a finished request leaves, when a hold begins and ends, and that no capture's
// result stays known after its hold.

#include "runtime/prefix_cache/queue_holds.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace pc = infernix::runtime::prefix_cache;
using namespace std::chrono_literals;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

pc::SnapshotRef snapshot(std::uint32_t n) { return {.index = n, .generation = 1}; }

struct Cache {
    struct Result {
        pc::SnapshotRef snapshot;
    };
    struct View {
        pc::SnapshotKind kind = pc::SnapshotKind::Tap;
    };
    struct Index {
        std::set<std::uint32_t> gone, endpoints;
        std::map<std::uint32_t, std::uint32_t> starts; // of a reply's state: where its turn began
        [[nodiscard]] bool valid(pc::SnapshotRef ref) const { return ref.valid() && !gone.contains(ref.index); }
        [[nodiscard]] pc::SnapshotRef kept_source(pc::SnapshotRef ref) const {
            const auto start = starts.find(ref.index);
            return start != starts.end() && valid({.index = start->second, .generation = 1}) ? pc::SnapshotRef{.index = start->second, .generation = 1}
                                                                                            : pc::SnapshotRef{};
        }
        [[nodiscard]] View snapshot(pc::SnapshotRef ref) const {
            return {endpoints.contains(ref.index) ? pc::SnapshotKind::Endpoint : pc::SnapshotKind::Tap};
        }
    };
    std::map<std::uint64_t, Result> landed;
    std::vector<std::uint64_t> forgotten;
    Index entries;

    [[nodiscard]] std::optional<Result> capture_result(std::uint64_t id) const {
        const auto found = landed.find(id);
        return found == landed.end() ? std::nullopt : std::optional(found->second);
    }
    void forget_capture(std::uint64_t id) {
        landed.erase(id);
        forgotten.push_back(id);
    }
    [[nodiscard]] const Index& index() const { return entries; }
    // Capture `id` has landed as snapshot `id`.
    void land(std::uint64_t id) { landed[id] = {snapshot(static_cast<std::uint32_t>(id))}; }
};

std::vector<std::uint32_t> held(pc::ToolHolds& holds, Cache& cache, bool endpoints = true) {
    pc::QueueHolds out;
    holds.apply(cache, endpoints, out);
    std::vector<std::uint32_t> numbers;
    for (const pc::SnapshotRef ref : out.refs()) { numbers.push_back(ref.index); }
    return numbers;
}
using Numbers = std::vector<std::uint32_t>;

auto later(std::chrono::milliseconds wait = 60s) { return pc::ToolHolds::Clock::now() + wait; }

void finish(pc::ToolHolds& holds, Cache& cache, std::vector<std::uint64_t> captures, std::optional<pc::SnapshotRef> source = {}) {
    for (const std::uint64_t id : captures) { cache.land(id); }
    holds.finished(cache, captures, source);
    for (const std::uint64_t id : captures) { cache.forget_capture(id); } // as the lane's release does with the rest
}

void queue() {
    pc::QueueHolds holds;
    for (std::uint32_t i = 0; i < 2 * pc::kMaxQueueHolds; ++i) { holds.add(snapshot(i / 2)); }
    require(holds.full() && holds.refs().size() == pc::kMaxQueueHolds && holds.refs().back() == snapshot(pc::kMaxQueueHolds - 1),
            "a repeated snapshot takes one place");
}

void life() {
    Cache cache;
    pc::ToolHolds holds;
    finish(holds, cache, {1, 2, 3});
    holds.place(cache, later());
    require(cache.landed.empty() && held(holds, cache).empty() && holds.placed() == 0, "switched off, nothing is held or stays known");

    holds.enable(true);
    finish(holds, cache, {4, 5, 6});
    require(!cache.landed.contains(4) && cache.landed.size() == 2 && holds.known(cache) == 2, "the last two captures stay known");
    require(!holds.stale(cache) && held(holds, cache).empty(), "a reply without a tool call holds nothing");
    finish(holds, cache, {7, 8});
    require(cache.landed.size() == 2 && cache.landed.contains(8), "until the next request finishes");
    holds.place(cache, later());
    require(holds.stale(cache) && held(holds, cache) == Numbers{8, 7} && !holds.stale(cache) && holds.placed() == 1,
            "after a tool call the reply's state is held, then the one before it");
    require(held(holds, cache, false) == Numbers{8, 7}, "a prompt's snapshots serve every route");
    cache.entries.endpoints = {8};
    require(held(holds, cache, false) == Numbers{7}, "a reply's own state only where a request may resume from it");
    finish(holds, cache, {9});
    require(held(holds, cache) == Numbers{8, 7}, "another request's end leaves the hold");

    holds.resumed(cache, snapshot(9));
    require(!holds.stale(cache), "another conversation's return leaves the hold");
    holds.resumed(cache, snapshot(7));
    require(holds.stale(cache) && held(holds, cache).empty() && !cache.landed.contains(7) && !cache.landed.contains(8),
            "the conversation's return ends it, whichever of the two it resumes from");
}

// A turn whose only state is its reply: where it began is held with it, for a client that does not send the reply back as it was.
void start() {
    Cache cache;
    pc::ToolHolds holds;
    holds.enable(true);
    cache.entries.endpoints = {2};
    cache.entries.starts    = {{2, 1}};
    finish(holds, cache, {2}, snapshot(1));
    holds.place(cache, later());
    require(held(holds, cache) == Numbers{2, 1}, "the turn's start is held after its reply");
    holds.resumed(cache, snapshot(1));
    require(held(holds, cache).empty(), "a return to the start ends the hold too");
    finish(holds, cache, {2}, snapshot(1));
    holds.place(cache, later());
    cache.entries.gone = {1};
    require(held(holds, cache) == Numbers{2}, "a start that went away is left out");
}

void divergent() {
    for (bool pending : {false, true}) {
        Cache cache;
        pc::ToolHolds holds;
        holds.enable(true);
        cache.entries.endpoints = {2, 3};
        cache.entries.starts = {{2, 1}, {3, 1}};
        for (std::uint64_t id : {2, 3}) {
            std::vector<std::uint64_t> captures{id};
            if (!pending) { cache.land(id); }
            holds.finished(cache, captures, snapshot(1));
            holds.place(cache, later());
        }
        if (pending) {
            cache.land(3);
            holds.resumed(cache, snapshot(1));
            cache.land(2);
        }
        holds.resumed(cache, snapshot(1));
        require(held(holds, cache) == Numbers{2, 1, 3} && holds.known(cache) == 2,
                "a shared start identifies neither returning branch");
        holds.resumed(cache, snapshot(2));
        require(held(holds, cache) == Numbers{3, 1} && !cache.landed.contains(2),
                "an exact return consumes just its branch");
        holds.resumed(cache, snapshot(1));
        require(held(holds, cache).empty(), "the sole remaining start is unambiguous");
    }
}

void landing() {
    Cache cache;
    pc::ToolHolds holds;
    holds.enable(true);
    std::vector<std::uint64_t> captures{1, 2};
    cache.land(1);
    holds.finished(cache, captures, {});
    holds.place(cache, later());
    require(held(holds, cache) == Numbers{1} && !holds.stale(cache), "a capture still copying holds nothing yet");
    cache.land(2);
    require(holds.stale(cache) && held(holds, cache) == Numbers{2, 1}, "it does once it has landed");
    cache.entries.gone = {2};
    require(held(holds, cache) == Numbers{1}, "a snapshot that went away is left out");
}

void deadline() {
    Cache cache;
    pc::ToolHolds holds;
    holds.enable(true);
    finish(holds, cache, {1});
    holds.place(cache, later(60s));
    finish(holds, cache, {2});
    holds.place(cache, later(20ms));
    require(held(holds, cache) == Numbers{2, 1}, "the soonest deadline ranks first");
    std::this_thread::sleep_for(30ms);
    require(holds.stale(cache) && held(holds, cache) == Numbers{1} && !cache.landed.contains(2), "a hold ends at its deadline");
    for (std::uint64_t id = 10; id < 10 + pc::kMaxQueueHolds; ++id) {
        finish(holds, cache, {id});
        holds.place(cache, later(120s));
    }
    require(held(holds, cache).size() == pc::kMaxQueueHolds && cache.landed.size() == pc::kMaxQueueHolds && cache.landed.contains(1),
            "one more than the most drops the latest deadline and forgets its capture");
}

void source() {
    Cache cache;
    pc::ToolHolds holds;
    holds.enable(true);
    finish(holds, cache, {}, snapshot(1));
    holds.place(cache, later());
    require(held(holds, cache) == Numbers{1}, "a request that took no snapshot holds the one it started from");
    // The idle pass started from it and leaves a later state of the same conversation.
    finish(holds, cache, {2}, snapshot(1));
    holds.place(cache, later());
    require(held(holds, cache) == Numbers{2}, "a later state of the conversation replaces it");
    finish(holds, cache, {});
    holds.place(cache, later());
    require(holds.placed() == 2, "a request that leaves nothing holds nothing");
    finish(holds, cache, {3});
    holds.finished_without_state(cache);
    holds.place(cache, later());
    require(holds.placed() == 2 && !cache.landed.contains(3), "nor does one whose entries were withdrawn");
}

} // namespace

int main() {
    try {
        queue();
        life();
        start();
        divergent();
        landing();
        deadline();
        source();
    } catch (const std::exception& error) {
        std::printf("FAIL %s\n", error.what());
        return 1;
    }
    std::printf("queue holds: ok\n");
    return 0;
}
