// Host expert cache of Qwen3.8-Flash-Next (docs/maintainer/qwen3_8-flash-next-design.md §9):
// LFRU decisions equal tools/expert_cache_replay step for step, residency words round-trip,
// frames are never reused while a round that may read them is in flight, and a resized pool (design
// §19.3.7, RT8) evicts the lowest-score experts wherever they sit, moves the survivors below the new
// top and never names a frame above it.

#include "test_temp_path.h"
#include "models/qwen4/program/calibrated_order.h"
#include "runtime/expert_offload/expert_cache.h"
#include "runtime/expert_offload/expert_state.h"
#include "runtime/expert_offload/route_predictor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <windows.h> // WIN32_LEAN_AND_MEAN and NOMINMAX come from the build
#    undef near // the header's legacy macros collide with the test's names
#    undef far
#endif

#ifndef INFERNIX_SOURCE_DIR
#    define INFERNIX_SOURCE_DIR "."
#endif

using namespace infernix::runtime::expert_offload::expert_cache;
using infernix::models::qwen4::calibrated_expert_order;
using infernix::models::qwen4::ExpertOrderShape;
using infernix::models::qwen4::kFlashNextOrderShape;
using infernix::models::qwen4::kQwen4_35BOrderShape;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}
void check(bool ok, const std::string& what) { check(ok, what.c_str()); }

void test_lfru_conformance() {
    const std::string path = std::string(INFERNIX_SOURCE_DIR) + "/tests/fixtures/expert_cache/lfru_conformance.txt";
    std::ifstream in(path);
    if (!in) {
        check(false, "conformance fixture readable");
        return;
    }
    std::string line;
    std::getline(in, line);
    unsigned keys = 0, capacity = 0, halving = 0;
    long hits = 0, misses = 0;
    std::sscanf(line.c_str(), "# keys %u capacity %u halving %u hits %ld misses %ld", &keys, &capacity, &halving,
                &hits, &misses);
    check(halving > 0, "the fixture's LFRU halves its counts");
    LfruPolicy policy(keys, capacity, halving);
    LfruPolicy::Step step;
    long got_hits = 0, got_misses = 0, groups = 0, mismatches = 0;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string token;
        s >> token; // "G"
        std::vector<std::uint32_t> group, victims;
        bool after_bar = false;
        while (s >> token) {
            if (token == "|") {
                after_bar = true;
                continue;
            }
            (after_bar ? victims : group).push_back(static_cast<std::uint32_t>(std::stoul(token)));
        }
        policy.step(group, step);
        got_hits += static_cast<long>(step.hits.size());
        got_misses += static_cast<long>(step.misses.size());
        if (step.victims != victims) { ++mismatches; }
        ++groups;
    }
    std::printf("LFRU conformance: %ld groups, %ld mismatching steps\n", groups, mismatches);
    check(groups > 1000 && mismatches == 0, "LFRU victims equal the replay tool's, step for step");
    check(got_hits == hits && got_misses == misses, "LFRU hit and miss totals equal the replay tool's");
}

void test_residency_entries() {
    ResidencyEntry e{ResidencyState::kReady, 63, ResidencyEntry::kMaxFrame};
    check(ResidencyEntry::decode(e.encode()).frame == ResidencyEntry::kMaxFrame, "frame round trip");
    check(e.encode() == 0xBFFFFFFFU, "entry bit layout");
    const auto absent = e.next(ResidencyState::kAbsent, 0);
    check(absent.generation == 0 && absent.frame == 0 && absent.state == ResidencyState::kAbsent, "generation wraps");
    bool threw = false;
    try {
        (void)ResidencyEntry::decode(0xC0000000U);
    } catch (const std::exception&) { threw = true; }
    check(threw, "state 3 is invalid");
}

void test_budgeted_admission() {
    std::mt19937 rng(4);
    LfruPolicy policy(1024, 100);
    LfruPolicy::Step step;
    for (int i = 0; i < 5000; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 10) { g.insert(static_cast<std::uint32_t>(rng() % (i % 500 < 250 ? 300 : 1024))); }
        const std::vector<std::uint32_t> group(g.begin(), g.end());
        const std::size_t budget = i % 3;
        policy.step(group, step, budget);
        check(step.admitted.size() <= std::max<std::size_t>(budget, 0) || budget >= step.misses.size(), "budget respected");
        check(policy.resident_count() <= policy.capacity(), "capacity respected");
        for (std::uint32_t v : step.victims) { check(!g.count(v), "current group never evicted"); }
        // With one admission, the victim is the lowest (score, key) resident outside the group, as
        // a full sort of the residents would order them (scores of other keys are unchanged by
        // the eviction).
        if (budget == 1 && step.victims.size() == 1) {
            const std::uint32_t v = step.victims[0];
            for (std::uint32_t r : policy.residents()) {
                if (g.count(r) || std::find(step.admitted.begin(), step.admitted.end(), r) != step.admitted.end()) {
                    continue;
                }
                const double sr = policy.score(r), sv = policy.score(v);
                check(sr > sv || (sr == sv && r > v), "the single victim is the lowest (score, key) resident");
            }
        }
        if (g_failures) { return; }
    }
    // The cost of one budgeted step at production size (9,000 residents of 24,576 keys), reported
    // for comparison; no bound is asserted.
    LfruPolicy big(24576, 9000);
    std::mt19937 rng2(5);
    for (int i = 0; i < 9000 / 8 + 200; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 8) { g.insert(static_cast<std::uint32_t>(rng2() % 24576)); }
        big.step(std::vector<std::uint32_t>(g.begin(), g.end()), step);
    }
    const auto start = std::chrono::steady_clock::now();
    constexpr int kSteps = 2000;
    for (int i = 0; i < kSteps; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 8) { g.insert(static_cast<std::uint32_t>(rng2() % 24576)); }
        big.step(std::vector<std::uint32_t>(g.begin(), g.end()), step, 1);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    // The previous selection (a (score, key) pair per resident, partially sorted) on the same
    // residents, for the comparison; it must name the same key as a scan.
    std::vector<std::pair<double, std::uint32_t>> pairs;
    std::uint32_t named = 0;
    const auto start_sort = std::chrono::steady_clock::now();
    for (int i = 0; i < kSteps; ++i) {
        pairs.clear();
        for (std::uint32_t k : big.residents()) { pairs.emplace_back(big.score(k), k); }
        std::partial_sort(pairs.begin(), pairs.begin() + 1, pairs.end());
        named = pairs[0].second;
    }
    const double us_sort = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start_sort).count();
    std::uint32_t scanned = big.residents()[0];
    for (std::uint32_t k : big.residents()) {
        const double s = big.score(k), b = big.score(scanned);
        if (s < b || (s == b && k < scanned)) { scanned = k; }
    }
    check(named == scanned, "a scan names the partial sort's first resident");
    std::printf("budgeted LFRU step at 9,000 residents: %.2f us; one sort-based victim selection: %.2f us\n",
                us / kSteps, us_sort / kSteps);
}

// The victim search's low set (more residents than LfruPolicy::kLowSize): every step's victims are the lowest
// (score, key) residents outside its group, as a scan of every resident orders them, across the set's rebuilds, a
// shifting hot set, halving periods, credits, and each admission path (budgets 0 to unlimited, an eviction gate).
void test_low_set() {
    std::mt19937 rng(9);
    const LfruPolicy::Admissible gate = [](std::uint32_t) { return true; };
    for (const std::uint32_t halving : {0U, 300U}) {
        LfruPolicy policy(24576, 3000, halving);
        LfruPolicy::Step step;
        std::size_t checked = 0;
        for (int i = 0; i < 6000; ++i) {
            std::set<std::uint32_t> g;
            const auto hot = static_cast<std::uint32_t>(i / 1000) * 3000;
            while (g.size() < 24) { g.insert((hot + static_cast<std::uint32_t>(rng() % 6000)) % 24576); }
            const std::vector<std::uint32_t> group(g.begin(), g.end());
            if (i % 97 == 0 && policy.resident_count() > 0) { // a prompt's credit of some residents
                std::vector<std::uint32_t> keys;
                std::vector<double> amounts;
                for (int c = 0; c < 8; ++c) {
                    keys.push_back(policy.residents()[rng() % policy.resident_count()]);
                    amounts.push_back(0.25 * static_cast<double>(1 + rng() % 8));
                }
                policy.credit(keys, amounts);
            }
            const std::size_t budget = i % 4 == 3 ? static_cast<std::size_t>(-1) : static_cast<std::size_t>(i % 4);
            policy.step(group, step, budget, nullptr, i % 8 == 7 ? &gate : nullptr);
            if (step.victims.empty()) { continue; }
            // Evictions leave the other scores unchanged: every resident outside the group ranks above every victim.
            double top_score     = -1;
            std::uint32_t top_key = 0;
            for (const std::uint32_t v : step.victims) {
                check(!g.count(v) && !policy.resident(v), "a victim is outside the group and evicted");
                const double s = policy.score(v);
                if (s > top_score || (s == top_score && v > top_key)) {
                    top_score = s;
                    top_key   = v;
                }
            }
            for (const std::uint32_t r : policy.residents()) {
                if (g.count(r)) { continue; }
                const double s = policy.score(r);
                check(s > top_score || (s == top_score && r > top_key), "victims are the lowest (score, key) residents");
            }
            checked += step.victims.size();
            if (g_failures) { return; }
        }
        std::printf("low set (halving %u): %zu victims checked\n", halving, checked);
        check(checked > 2000, "the low-set run evicted enough victims");
    }
}

void test_frame_epochs() {
    FramePool pool(3, 1);
    auto a = pool.acquire(), b = pool.acquire(), c = pool.acquire();
    check(a && b && c && !pool.acquire(), "three frames, then none");
    pool.retire(*a, 10); // round_started sampled as 10 after the ABSENT write became visible
    pool.on_round_done(10);
    check(!pool.is_free(*a), "round 11 may still read the frame");
    pool.on_round_done(11);
    check(pool.is_free(*a) && pool.acquire() == a, "free once round_done >= r_s + D");
    pool.retire(*b, 50);
    pool.on_quiescent();
    check(pool.is_free(*b), "quiescence frees every pending frame");
}

void test_pool_resize() {
    FramePool pool(4, 1, 8);
    check(pool.backed() == 4 && pool.max_frames() == 8, "4 of 8 frames backed");
    std::vector<std::uint32_t> held;
    while (auto f = pool.acquire()) { held.push_back(*f); }
    check(held.size() == 4, "only backed frames are handed out");
    pool.resize(6);
    auto e = pool.acquire(), f = pool.acquire();
    check(e && f && *e >= 4 && *f >= 4 && !pool.acquire(), "growing frees exactly the new frames");
    pool.release_now(*e);
    pool.release_now(*f);
    pool.release_now(held[0]);
    const auto low = pool.acquire_below(4);
    check(low && *low < 4, "a relocation target lies below the limit");
    pool.release_now(*low);
    pool.resize(4);
    check(pool.backed() == 4 && pool.free_count() == 1, "shrinking drops the top frames from the free list");
    bool threw = false;
    try {
        pool.resize(2); // frames 2 and 3 hold experts
    } catch (const std::logic_error&) { threw = true; }
    check(threw, "a shrink over held frames is refused");
}

// Fills a 12-frame pool, gives the experts distinct scores, shrinks to 5 and grows back to 9:
// victims are the 7 lowest-score experts wherever their frames are; every survivor ends below 5
// (relocated by kRelocate commands from its old frame); growing loads queued experts only into the
// new frames.
void test_controller_resize() {
    constexpr std::uint32_t kKeys = 64;
    CacheController cache(kKeys, 12, 0, 1, 16);
    std::vector<CacheController::Command> cmds;
    std::vector<std::uint32_t> frame_of(kKeys, ~0U);
    const auto apply = [&] {
        for (const auto& c : cmds) {
            if (c.kind == CacheController::Command::Kind::kCopy) { frame_of[c.key] = c.frame; }
            if (c.kind == CacheController::Command::Kind::kRelocate) {
                check(frame_of[c.key] == c.source, "a relocation starts from the expert's frame");
                frame_of[c.key] = c.frame;
            }
            if (c.kind == CacheController::Command::Kind::kWriteEntry &&
                ResidencyEntry::decode(c.word).state == ResidencyState::kAbsent) {
                frame_of[c.key] = ~0U;
            }
        }
        cmds.clear();
    };
    std::uint64_t round = 0;
    // Key k (0..11) is routed k + 1 times: key 11 scores highest.
    for (std::uint32_t k = 0; k < 12; ++k) {
        for (std::uint32_t use = 0; use <= k; ++use) {
            const std::uint32_t group[] = {k};
            cache.on_route(group, ++round, cmds);
            cache.on_quiescent(cmds);
            apply();
        }
    }
    check(cache.policy().resident_count() == 12 && cache.queued_loads() == 0, "12 experts resident");
    cache.resize(5, cmds);
    const std::vector<CacheController::Command> shrink = cmds;
    apply();
    check(cache.frames() == 5 && cache.policy().resident_count() == 5, "the pool and the policy shrink to 5");
    for (std::uint32_t k = 0; k < 12; ++k) {
        const bool kept = k >= 7;
        check(cache.policy().resident(k) == kept, "the 7 lowest-score experts are evicted");
        check(kept ? (frame_of[k] < 5 && cache.entry(k).state == ResidencyState::kReady &&
                      cache.entry(k).frame == frame_of[k])
                   : (frame_of[k] == ~0U && cache.entry(k).state == ResidencyState::kAbsent),
              "survivors sit below the new top, victims are absent");
    }
    const bool relocations_last = std::is_partitioned(shrink.begin(), shrink.end(), [](const auto& c) {
        return c.kind == CacheController::Command::Kind::kWriteEntry;
    });
    check(relocations_last, "evictions precede relocations");
    // Growing makes room: the next routes' experts load into the new frames.
    cache.resize(9, cmds);
    apply();
    check(cache.frames() == 9, "the pool grows to 9");
    for (std::uint32_t k = 20; k < 24; ++k) {
        const std::uint32_t group[] = {k};
        cache.on_route(group, ++round, cmds);
        cache.on_quiescent(cmds);
        apply();
    }
    std::set<std::uint32_t> frames;
    for (std::uint32_t k = 0; k < kKeys; ++k) {
        if (frame_of[k] != ~0U) {
            check(frame_of[k] < 9, "no expert above the grown top");
            check(frames.insert(frame_of[k]).second, "one expert per frame");
        }
    }
    check(cache.policy().resident_count() == 9, "the grown pool fills");
    // Shrinking to zero evicts everything and leaves a working, empty cache.
    cache.resize(0, cmds);
    apply();
    check(cache.frames() == 0 && cache.policy().resident_count() == 0, "a pool can shrink to no frames");
    const std::uint32_t group[] = {30};
    cache.on_route(group, ++round, cmds);
    check(cmds.empty() && cache.queued_loads() == 0, "an empty pool admits nothing");
}

// An agent-and-device simulation. Each round reads the frames named by READY entries; the agent
// applies the route log while that round runs and its commands become visible to later rounds.
// Invariants: a READY entry's frame holds its expert, and a frame is overwritten only after every
// round that read its previous expert has finished (design §9.5).
void test_agent_simulation() {
    const std::uint32_t keys = 6 * 64, frames = 120;
    // Slack covers peak admissions per round times (D + 1): ~27 per round here, held one extra round.
    CacheController cache(keys, frames + 48, 48, 1);
    std::vector<std::uint32_t> device_entry(keys, 0);
    std::vector<std::int64_t> frame_content(frames + 48, -1);
    std::vector<std::uint64_t> frame_last_read(frames + 48, 0);
    std::vector<CacheController::Command> cmds;
    std::mt19937 rng(77);
    std::uint64_t round_done = 0;
    long cpu_served = 0, gpu_served = 0, policy_hits = 0, violations = 0;
    auto apply = [&](std::uint64_t done) {
        for (const auto& c : cmds) {
            if (c.kind == CacheController::Command::Kind::kCopy) {
                if (frame_content[c.frame] >= 0 && frame_last_read[c.frame] > done) { ++violations; }
                frame_content[c.frame] = c.key;
            } else {
                device_entry[c.key] = c.word;
            }
        }
        cmds.clear();
    };
    for (std::uint64_t round = 1; round <= 3000; ++round) {
        for (int layer = 0; layer < 6; ++layer) {
            std::set<std::uint32_t> g;
            while (g.size() < 8) { g.insert(layer * 64 + static_cast<std::uint32_t>(rng() % (round % 400 < 200 ? 24 : 64))); }
            for (std::uint32_t k : g) {
                policy_hits += cache.policy().resident(k) ? 1 : 0;
                const auto e = ResidencyEntry::decode(device_entry[k]);
                if (e.state == ResidencyState::kReady) {
                    if (frame_content[e.frame] != static_cast<std::int64_t>(k)) { ++violations; }
                    frame_last_read[e.frame] = round;
                    ++gpu_served;
                } else {
                    ++cpu_served;
                }
            }
            const std::vector<std::uint32_t> group(g.begin(), g.end());
            cache.on_route(group, round, cmds);
            apply(round_done);
        }
        round_done = (rng() % 2 == 0 || round == 1) ? round : round - 1; // completion lags by 0 or 1
        cache.on_round_done(round_done, cmds);
        apply(round_done);
    }
    std::printf("agent simulation: %ld GPU-served, %ld CPU-served, %ld policy hits, %zu loads still queued\n",
                gpu_served, cpu_served, policy_hits, cache.queued_loads());
    check(violations == 0, "no frame reused while a round may read it; READY frames hold their expert");
    // Queued loads lag the policy only while frames retire: the device serves almost every policy hit.
    check(gpu_served >= policy_hits * 95 / 100, "device residency tracks the policy");
}

} // namespace

// The ABA case of load publication (design §19.3.2, "Frame lending and the two expert-cache fixes"):
// K loads into the only frame (serial s1); K2 evicts it and loads into the same frame; K re-enters it
// (serial s2) while s1's copy could still be in flight. Only the newest copy of a key in its frame
// may be published: complete_load(K, f, s1) is false, (K, f, s2) true, and K2's copy is stale too.
void test_load_serials() {
    constexpr std::uint32_t kKeys = 8, K = 3, K2 = 5;
    CacheController cache(kKeys, 1, 0, 1);
    std::vector<CacheController::Command> cmds;
    struct Copy {
        std::uint32_t key, frame;
        std::uint64_t serial;
    };
    std::vector<Copy> copies;
    std::uint64_t round = 0;
    // Routes `key` until its copy is issued; returns that copy.
    const auto admit = [&](std::uint32_t key) -> std::optional<Copy> {
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t group[] = {key};
            cache.on_route(group, ++round, cmds);
            cache.on_quiescent(cmds);
            std::optional<Copy> issued;
            for (const auto& c : cmds) {
                if (c.kind == CacheController::Command::Kind::kCopy && c.key == key) { issued = Copy{c.key, c.frame, c.serial}; }
            }
            cmds.clear();
            if (issued) { return issued; }
        }
        return std::nullopt;
    };
    const auto first = admit(K);
    check(first.has_value(), "K loads into the empty cache");
    if (!first) { return; }
    check(cache.complete_load(K, first->frame, first->serial), "K's only copy publishes");
    const auto other = admit(K2);
    check(other.has_value() && other->frame == first->frame, "K2 evicts K and loads into the same frame");
    if (!other) { return; }
    check(!cache.complete_load(K, first->frame, first->serial), "an evicted key's copy does not publish");
    const auto again = admit(K);
    check(again.has_value() && again->frame == first->frame, "K re-enters the same frame");
    if (!again) { return; }
    check(again->serial != first->serial, "each copy has its own serial");
    check(!cache.complete_load(K, first->frame, first->serial), "K's first copy (ABA) does not publish");
    check(cache.complete_load(K, again->frame, again->serial), "K's newest copy publishes");
    check(!cache.complete_load(K2, other->frame, other->serial), "the evicted K2's copy does not publish");
}

// Frame lending (design §19.3.2, VT4): choose_run picks the run of held experts with the minimum
// summed LFRU score, never a lent frame, and avoids busy frames while a run without them exists;
// lend shrinks the capacity by the run, which evicts the lowest-score experts wherever they are
// (ABSENT), relocates the run's other experts into frames outside it (no frame maps into the run)
// and lends it; give_back restores the capacity and loads queued experts into it. With lending,
// the ABA case: K's copy from before the loan (serial s1) does not publish once K is re-admitted
// (s2), s2 does. Every frame is back after the last give_back.
void test_lending() {
    constexpr std::uint32_t kKeys = 64, kFrames = 8;
    CacheController cache(kKeys, kFrames, 0, 1);
    std::vector<CacheController::Command> cmds;
    std::vector<std::uint32_t> frame_of(kKeys, ~0U);
    std::vector<std::uint64_t> serial_of(kKeys, 0);
    std::uint32_t relocations = 0;
    const auto apply = [&] {
        for (const auto& c : cmds) {
            if (c.kind == CacheController::Command::Kind::kCopy) {
                frame_of[c.key]  = c.frame;
                serial_of[c.key] = c.serial;
            }
            if (c.kind == CacheController::Command::Kind::kRelocate) {
                check(frame_of[c.key] == c.source, "a relocation moves the key from its frame");
                frame_of[c.key] = c.frame;
                ++relocations;
            }
            if (c.kind == CacheController::Command::Kind::kWriteEntry &&
                ResidencyEntry::decode(c.word).state == ResidencyState::kAbsent) {
                frame_of[c.key] = ~0U;
            }
        }
        cmds.clear();
    };
    std::uint64_t round = 0;
    // Keys 0..7 fill the frames; key k is routed k + 1 times (key 7 scores highest).
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        for (std::uint32_t use = 0; use <= k; ++use) {
            const std::uint32_t group[] = {k};
            cache.on_route(group, ++round, cmds);
            cache.on_quiescent(cmds);
            apply();
        }
    }
    bool all = true;
    for (std::uint32_t k = 0; k < kFrames; ++k) { all &= frame_of[k] != ~0U; }
    check(all, "eight keys fill the eight frames");

    // The lowest summed score over 3 contiguous frames, by brute force.
    const auto brute = [&](std::uint32_t count, const std::vector<std::uint8_t>& busy, bool avoid) {
        std::optional<std::uint32_t> best;
        double best_score = 0.0;
        for (std::uint32_t first = 0; first + count <= kFrames; ++first) {
            double sum = 0.0;
            bool ok    = true;
            for (std::uint32_t f = first; f < first + count; ++f) {
                ok &= !(avoid && busy[f]);
                const auto key = cache.frame_key(f);
                sum += key ? cache.policy().score(*key) : 0.0;
            }
            if (ok && (!best || sum < best_score)) {
                best       = first;
                best_score = sum;
            }
        }
        return best;
    };
    const std::vector<std::uint8_t> none(kFrames, 0);
    check(cache.choose_run(3, none) == brute(3, none, false), "choose_run picks the minimum-score run");
    std::vector<std::uint8_t> busy(kFrames, 0);
    if (const auto run = cache.choose_run(3, none)) { busy[*run] = 1; }
    const auto avoided = cache.choose_run(3, busy);
    check(avoided.has_value() && avoided == brute(3, busy, true), "choose_run avoids busy frames while it can");
    check(cache.choose_run(kFrames, std::vector<std::uint8_t>(kFrames, 1)) == std::optional<std::uint32_t>(0),
          "choose_run takes busy frames when no run avoids them");

    // Lend the run of the three highest-score experts (keys 5..7 in frames 5..7): the three
    // lowest-score experts (keys 0..2) leave and keys 5..7 move into their frames. K = key 0.
    const std::uint32_t first = 5;
    check(cache.frame_key(first) == std::optional<std::uint32_t>(5), "key k fills frame k");
    const std::uint32_t K        = 0;
    const std::uint32_t K_frame  = frame_of[K];
    const std::uint64_t s1       = serial_of[K];
    const std::uint32_t capacity = cache.policy().capacity();
    const std::uint32_t evicted  = cache.lend(first, 3, cmds);
    apply();
    check(evicted == 3, "lend evicts three experts");
    check(relocations == 3, "lend relocates the run's three experts");
    check(cache.loaned_frames() == 3 && cache.policy().capacity() == capacity - 3, "lend shrinks the capacity by the run");
    bool lowest = true;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        lowest &= (k < 3) == (cache.entry(k).state == ResidencyState::kAbsent);
        if (k >= 3) { lowest &= cache.entry(k).frame == frame_of[k] && cache.frame_key(frame_of[k]) == std::optional(k); }
    }
    check(lowest, "the lowest-score experts are ABSENT, the others READY where the commands put them");
    bool clear = true;
    for (std::uint32_t f = first; f < first + 3; ++f) { clear &= !cache.frame_key(f).has_value(); }
    for (std::uint32_t k = 0; k < kKeys; ++k) { clear &= frame_of[k] == ~0U || frame_of[k] < first || frame_of[k] >= first + 3; }
    check(clear, "no expert maps to a lent frame");
    check(!cache.choose_run(kFrames, none).has_value(), "lent frames are never chosen");
    // Frames 5..7 of 8 are lent: one more lease is one run, at most frames 0..4.
    check(cache.longest_unloaned_run() == 5 && cache.choose_run(5, none).has_value() &&
              !cache.choose_run(6, none).has_value(),
          "the longest unlent run bounds the next lease");

    // Routes K until it is resident again (queued while the frames are lent, then loaded).
    const auto route_k = [&] {
        for (int i = 0; i < 64 && frame_of[K] == ~0U; ++i) {
            const std::uint32_t group[] = {K};
            cache.on_route(group, ++round, cmds);
            cache.on_quiescent(cmds);
            apply();
        }
    };
    cache.give_back(first, 3, cmds);
    apply();
    check(cache.loaned_frames() == 0 && cache.policy().capacity() == capacity, "give_back restores the capacity");
    bool reloaded = true;
    for (std::uint32_t k = 0; k < 3; ++k) {
        reloaded &= cache.entry(k).state == ResidencyState::kReady && frame_of[k] != ~0U && cache.policy().resident(k);
    }
    check(reloaded, "give_back reloads the experts the loan evicted");
    route_k();
    check(frame_of[K] != ~0U, "K is resident again after the give-back");
    check(!cache.complete_load(K, K_frame, s1), "K's copy from before the loan (ABA) does not publish");
    check(cache.complete_load(K, frame_of[K], serial_of[K]) && serial_of[K] != s1, "K's newest copy publishes");
    bool threw = false;
    try {
        cache.give_back(first, 1, cmds);
    } catch (const std::logic_error&) { threw = true; }
    check(threw, "a frame is given back only while lent");
}

// RX-350: the steps after CacheController::lend (the tier's reports, the queue pins, the moves and table upload, the
// writer fences) leave the run accounted for whichever one throws. A device model applies the controller's commands as
// the residency does: after a failure in the pins, the settle or the fences the run is back in the cache and no table
// entry points into a frame another expert could take; a failure while the tier hears the victims also returns the
// run but marks the lender unrecoverable; a settle that cannot be retried keeps the run lent and marks it too.
void test_lend_step_faults() {
    constexpr std::uint32_t kKeys = 64, kFrames = 8, kFirst = 5, kCount = 3;
    enum class Fault { kNone, kReport, kPins, kSettleOnce, kSettleAlways, kFence };
    for (const Fault fault : {Fault::kNone, Fault::kReport, Fault::kPins, Fault::kSettleOnce, Fault::kSettleAlways, Fault::kFence}) {
        const std::string name = "lend fault " + std::to_string(static_cast<int>(fault)) + ": ";
        CacheController cache(kKeys, kFrames, 0, 1);
        std::vector<CacheController::Command> cmds;
        std::vector<std::uint32_t> device(kKeys, ~0U); // the device table: the frame each key reads
        const auto apply_to_device = [&] {
            for (const auto& c : cmds) {
                if (c.kind == CacheController::Command::Kind::kCopy || c.kind == CacheController::Command::Kind::kRelocate) {
                    device[c.key] = c.frame;
                }
                if (c.kind == CacheController::Command::Kind::kWriteEntry &&
                    ResidencyEntry::decode(c.word).state == ResidencyState::kAbsent) {
                    device[c.key] = ~0U;
                }
            }
        };
        std::uint64_t round = 0;
        for (std::uint32_t k = 0; k < kFrames; ++k) {
            for (std::uint32_t use = 0; use <= k; ++use) {
                const std::uint32_t group[] = {k};
                cache.on_route(group, ++round, cmds);
                cache.on_quiescent(cmds);
                apply_to_device();
                cmds.clear();
            }
        }
        cache.lend(kFirst, kCount, cmds);
        int settles = 0;
        LendSteps steps;
        steps.report = [&] {
            if (fault == Fault::kReport) { throw std::runtime_error("the read agent has stopped"); }
        };
        steps.pins = [&] {
            if (fault == Fault::kPins) { throw std::runtime_error("queue pin"); }
        };
        steps.settle = [&] {
            ++settles;
            if (fault == Fault::kSettleAlways || (fault == Fault::kSettleOnce && settles == 1)) {
                throw std::runtime_error("table upload");
            }
            apply_to_device();
        };
        steps.fence = [&] {
            if (fault == Fault::kFence) { throw std::runtime_error("writer fence"); }
        };
        steps.give_back = [&] {
            cmds.clear();
            cache.give_back(kFirst, kCount, cmds);
            apply_to_device();
        };
        bool unrecoverable = true;
        bool threw         = false;
        try {
            run_lend_steps(steps, unrecoverable);
        } catch (const std::runtime_error&) { threw = true; }
        if (fault == Fault::kNone) {
            check(!threw && !unrecoverable && cache.loaned_frames() == kCount, name + "the lend completes and the run stays lent");
            continue;
        }
        check(threw, name + "the original exception reaches the caller");
        const bool returned = fault != Fault::kSettleAlways;
        check(cache.loaned_frames() == (returned ? 0U : kCount),
              name + (returned ? "the run is back in the cache" : "the run stays lent (its table is not settled)"));
        check(unrecoverable == (fault == Fault::kReport || fault == Fault::kSettleAlways),
              name + "unrecoverable only where the tier or the table cannot be reconciled");
        if (returned) {
            bool consistent = true;
            for (std::uint32_t k = 0; k < kKeys; ++k) {
                if (device[k] == ~0U) { continue; }
                consistent &= cache.entry(k).state == ResidencyState::kReady && cache.entry(k).frame == device[k] &&
                              cache.frame_key(device[k]) == std::optional<std::uint32_t>(k);
            }
            check(consistent, name + "every device table entry names the frame that holds its expert");
        }
    }
}

// The SSD tier's lends and shrinks (design §19.3.7): with first_victims, the experts it accepts (those
// with a RAM copy) leave first, lowest score first, then the others; without, the lowest scores leave.
void test_lending_prefers_host_copies() {
    constexpr std::uint32_t kKeys = 32, kFrames = 8;
    // The policy alone: keys 0..7 resident, key k routed k + 1 times.
    LfruPolicy policy(kKeys, kFrames);
    LfruPolicy::Step step;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        for (std::uint32_t use = 0; use <= k; ++use) {
            const std::uint32_t group[] = {k};
            policy.step(group, step);
        }
    }
    const LfruPolicy::Admissible copies = [](std::uint32_t k) { return k == 2 || k == 5 || k == 7; };
    std::vector<std::uint32_t> victims;
    policy.set_capacity(5, victims, &copies);
    check(victims == std::vector<std::uint32_t>({2, 5, 7}), "the experts with a copy leave first, lowest score first");
    const LfruPolicy::Admissible one = [](std::uint32_t k) { return k == 6; };
    victims.clear();
    policy.set_capacity(3, victims, &one);
    check(victims == std::vector<std::uint32_t>({6, 0}), "then the lowest-score others");
    victims.clear();
    policy.set_capacity(2, victims);
    check(victims == std::vector<std::uint32_t>({1}) && policy.resident_count() == 2, "without a preference, the lowest score");

    // The controller's lend: the loan of three frames evicts the two keys with a copy (4 and 6) and
    // the lowest-score other (0); the run's experts move out of it.
    CacheController cache(kKeys, kFrames, 0, 1);
    std::vector<CacheController::Command> cmds;
    std::uint64_t round = 0;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        for (std::uint32_t use = 0; use <= k; ++use) {
            const std::uint32_t group[] = {k};
            cache.on_route(group, ++round, cmds);
            cache.on_quiescent(cmds);
        }
    }
    for (const auto& c : cmds) {
        if (c.kind == CacheController::Command::Kind::kCopy) { check(cache.complete_load(c.key, c.frame, c.serial), "a load publishes"); }
    }
    cmds.clear();
    const LfruPolicy::Admissible host = [](std::uint32_t k) { return k == 4 || k == 6; };
    const auto run = cache.choose_run(3, std::vector<std::uint8_t>(kFrames, 0));
    check(run.has_value(), "a run to lend");
    check(cache.lend(*run, 3, cmds, &host) == 3, "the loan evicts three experts");
    bool expected = true;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        const bool absent = cache.entry(k).state == ResidencyState::kAbsent;
        expected &= absent == (k == 0 || k == 4 || k == 6);
    }
    check(expected, "the loan's victims: the keys with a copy, then the lowest-score other");
}

// Warm start (design §19.3.5 S4b): seed sets the counts, then loads the ranked keys best first into
// free frames while the policy has capacity (frames - slack), skipping keys already resident or out
// of range; each loaded key issues one copy into a distinct frame and publishes when that copy lands.
void test_seed() {
    constexpr std::uint32_t kKeys = 64, kFrames = 10, kSlack = 2;
    CacheController cache(kKeys, kFrames, kSlack, 1);
    std::vector<std::uint32_t> counts(kKeys, 0);
    for (std::uint32_t k = 0; k < kKeys; ++k) { counts[k] = k % 7; }
    const std::vector<std::uint32_t> ranked{40, 3, 40, 99, 7, 12, 5, 6, 8, 9, 10, 11, 13};
    std::vector<CacheController::Command> cmds;
    const std::uint32_t loaded = cache.seed(ranked, counts, cmds);
    check(loaded == kFrames - kSlack, "seed fills the policy's capacity (frames - slack)");
    std::set<std::uint32_t> frames, keys;
    for (const auto& c : cmds) {
        if (c.kind == CacheController::Command::Kind::kCopy) {
            frames.insert(c.frame);
            keys.insert(c.key);
            check(cache.complete_load(c.key, c.frame, c.serial), "a seeded copy publishes");
        }
    }
    check(frames.size() == loaded && keys.size() == loaded, "each seeded key copies into its own frame");
    check(keys.count(40) == 1 && keys.count(3) == 1 && keys.count(99) == 0, "duplicates and out-of-range keys are skipped");
    check(keys.count(11) == 0 && keys.count(13) == 0, "keys past the capacity are not loaded");
    check(cache.policy().resident(40) && std::floor(cache.policy().count(40)) == 40 % 7,
          "seeded keys are resident with their counts (and a rank fraction under half a use)");
    check(cache.policy().count(50) == 50 % 7, "counts are seeded for every key");
    cmds.clear();
    check(cache.seed(ranked, {}, cmds) == 0 && cmds.empty(), "a full cache seeds nothing more");

    // Ties at the callers' cap break by rank (candidates QA-19): keys 9, 2, 5 seeded in that order with one count
    // leave lowest rank first (5, then 2), not lowest key first; a higher count still outranks a better rank.
    CacheController tied(kKeys, 4, 0, 1);
    std::vector<std::uint32_t> capped(kKeys, 16);
    capped[1] = 3;
    capped[7] = 4;
    const std::vector<std::uint32_t> order{9, 2, 5, 1};
    cmds.clear();
    check(tied.seed(order, capped, cmds) == 4, "four seeds fill four frames");
    const LfruPolicy& p = tied.policy();
    check(p.score(9) > p.score(2) && p.score(2) > p.score(5), "equal counts order by rank");
    check(p.score(5) > p.score(1), "unequal counts keep their order");
    check(p.count(7) == 4.0, "a key not seeded keeps its whole count");
    for (const auto& c : cmds) {
        if (c.kind == CacheController::Command::Kind::kCopy) { check(tied.complete_load(c.key, c.frame, c.serial), "a seed publishes"); }
    }
    cmds.clear();
    const std::uint32_t miss[] = {7};
    tied.on_route(miss, 1, cmds);
    tied.on_quiescent(cmds);
    check(!p.resident(1) && p.resident(5) && p.resident(7), "the lowest count leaves first");
    const std::uint32_t both[] = {7, 8}; // 7 hits and 8 misses: the victim is one of the tied seeds
    tied.on_route(both, 2, cmds);
    tied.on_quiescent(cmds);
    check(p.resident(8) && !p.resident(5) && p.resident(9) && p.resident(2),
          "then the lowest-ranked of the tied seeds, not the lowest key");
}

// Prompt seeding (design §19.3.27): credit adds weighted uses, marked used now, with no clock tick
// and no admission; the credit then ranks the next budgeted admission and its victim.
void test_prompt_credit() {
    LfruPolicy policy(64, 4);
    LfruPolicy::Step step;
    const std::vector<std::uint32_t> fill{0, 1, 2, 3};
    policy.step(fill, step); // now 1: every key count 1
    const std::vector<std::uint32_t> hot{0, 1};
    for (int i = 0; i < 3; ++i) { policy.step(hot, step); } // now 4: keys 0, 1 count 4; keys 2, 3 age 3
    const std::uint64_t now = policy.now();
    const std::vector<std::uint32_t> keys{10, 2};
    const std::vector<double> amounts{5.0, 2.0};
    policy.credit(keys, amounts);
    check(policy.now() == now, "credit does not tick the clock");
    check(!policy.resident(10) && policy.resident_count() == 4, "credit admits nothing");
    check(policy.count(10) == 5.0 && policy.score(10) == 5.0, "a credited miss gains its amount, used now");
    check(policy.count(2) == 3.0 && policy.score(2) == 3.0, "a credited resident gains its amount, used now");
    // The next call routes keys 10 and 11, both missing, with room for one admission: credited key 10
    // (6 / 1) outranks 11 (1 / 1), and the victim is key 3 (1 / 5), not key 2, which tied with it
    // before the credit (lowest key first) and now scores 3 / 2.
    const std::vector<std::uint32_t> next{10, 11};
    policy.step(next, step, 1);
    check(step.admitted == std::vector<std::uint32_t>{10} && step.victims == std::vector<std::uint32_t>{3},
          "the credit ranks the next admission and its victim");
    check(policy.resident(2) && !policy.resident(3), "the credited resident outlives its uncredited twin");
    bool threw = false;
    try {
        const std::vector<double> one{1.0};
        policy.credit(keys, one);
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "credit rejects mismatched key and amount counts");

    // The controller forwards the credit and issues nothing.
    CacheController cache(64, 6, 2, 1);
    const std::vector<std::uint32_t> prompt{40};
    const std::vector<double> credit{8.0};
    cache.credit(prompt, credit);
    check(cache.policy().count(40) == 8.0 && !cache.policy().resident(40) && cache.queued_loads() == 0,
          "the controller credits without loading");
}

// The saved state file: a round trip keeps counts and ranking; another identity, key count, version
// or a truncated file loads nothing (with a reason).
void test_state_file() {
    const auto path = infernix::test::unique_temp_path("infernix_expert_state_test.bin");
    SavedState state;
    state.counts = {5, 0, 9, 1};
    state.ranked = {2, 0, 3};
    check(save_expert_state(path, "artifact A", state).empty(), "the state saves");
    const ExpertStateLoad same = load_expert_state(path, "artifact A", 4);
    check(same.state && same.state->counts == state.counts && same.state->ranked == state.ranked, "a saved state round-trips");
    check(!load_expert_state(path, "artifact B", 4).state, "another artifact's state is ignored");
    check(!load_expert_state(path, "artifact A", 5).state, "a state with another key count is ignored");
    check(!load_expert_state(infernix::test::unique_temp_path("infernix_expert_state_missing.bin"), "artifact A", 4).state, "a missing file loads nothing");
    {
        const auto size = std::filesystem::file_size(path);
        std::filesystem::resize_file(path, size - 3);
    }
    const ExpertStateLoad cut = load_expert_state(path, "artifact A", 4);
    check(!cut.state && !cut.message.empty(), "a truncated file is refused with a reason");
    std::filesystem::remove(path);
    check(infernix::test::temporary_siblings(path).empty(), "no temporary file is left behind");
}

// RX-432: a repeated key in the saved ranking is damage: the file is refused (the start falls back to the calibrated
// order) instead of seeding one expert fewer. A short ranking of distinct keys stays valid.
void test_state_duplicates() {
    const auto path = infernix::test::unique_temp_path("infernix_expert_state_dup.bin");
    SavedState state;
    state.counts = {5, 0, 9, 1};
    state.ranked = {2, 2, 3}; // the duplicate sits before a later unique key
    check(save_expert_state(path, "artifact A", state).empty(), "a duplicate ranking is written");
    const ExpertStateLoad dup = load_expert_state(path, "artifact A", 4);
    check(!dup.state && !dup.message.empty(), "a ranking with a repeated key is refused with a reason");
    SavedState calibrated;
    calibrated.counts = {1, 2, 3, 4};
    calibrated.ranked = {3, 2, 1, 0};
    const WarmStartSeed fell_back = choose_warm_start(path, "artifact A", 4, true, &calibrated);
    check(fell_back.source == WarmStartSource::Calibrated && fell_back.state && fell_back.state->ranked == calibrated.ranked,
          "a duplicate ranking falls back to the calibrated order");
    state.ranked = {2, 3};
    check(save_expert_state(path, "artifact A", state).empty(), "a short ranking is written");
    const ExpertStateLoad shorter = load_expert_state(path, "artifact A", 4);
    check(shorter.state && shorter.state->ranked == state.ranked, "a short ranking of distinct keys loads");
    std::filesystem::remove(path);
}

// RX-430: a failed save leaves the route watermark where it was, so maintenance retries with unchanged routing, once
// per interval (never every call); a successful one clears it. The target is blocked as a held-open file blocks a
// replacement (Windows: opened without delete sharing) or, elsewhere, by a directory in its place.
void test_save_retry_after_failure() {
    using Clock = StateSaveSchedule::Clock;
    const auto path = infernix::test::unique_temp_path("infernix_expert_state_retry.bin");
    SavedState state;
    state.counts = {5, 0, 9, 1};
    state.ranked = {2, 0, 3};
    const auto interval = std::chrono::minutes(10);
    const auto t0       = Clock::now();

    // One maintenance call, as the programs make it: returns whether a save was attempted.
    StateSaveSchedule schedule;
    std::string last_error;
    const auto maintain = [&](Clock::time_point now, std::uint64_t routed) {
        if (!schedule.due(now, routed, interval)) { return false; }
        schedule.attempted = now;
        last_error         = schedule.finish(now, routed, save_expert_state(path, "artifact A", state));
        return true;
    };

    check(save_expert_state(path, "artifact A", state).empty(), "the first state saves");
    schedule.mark_clean(t0, 100);
    check(!maintain(t0 + interval * 2, 100), "unchanged routing is clean");
    check(maintain(t0 + interval, 150) && last_error.empty() && schedule.routed == 150, "routing since the save saves");

#ifdef _WIN32
    HANDLE held = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(held != INVALID_HANDLE_VALUE, "the saved file can be held open");
    const auto release = [&] { CloseHandle(held); };
#else
    std::filesystem::remove(path);
    std::filesystem::create_directories(path / "kept");
    const auto release = [&] { std::filesystem::remove_all(path); };
#endif
    const auto t1 = t0 + interval * 3;
    check(maintain(t1, 200) && !last_error.empty(), "a blocked target fails the save");
    check(schedule.routed == 150, "a failed save keeps the route watermark");
    check(!maintain(t1 + std::chrono::minutes(1), 200), "a failed save is not retried before the interval");
    check(!maintain(t1 + interval - std::chrono::seconds(1), 200), "nor just before it");
    check(maintain(t1 + interval, 200) && !last_error.empty() && schedule.routed == 150,
          "after the interval it retries with unchanged routing, and fails again while blocked");
    release();
    check(maintain(t1 + interval * 2, 200) && last_error.empty() && schedule.routed == 200,
          "unblocked, the retry saves with unchanged routing");
    check(!maintain(t1 + interval * 4, 200), "and the state is clean again");
    const ExpertStateLoad loaded = load_expert_state(path, "artifact A", 4);
    check(loaded.state && loaded.state->ranked == state.ranked, "the retried file loads");
    std::filesystem::remove(path);
}

// The calibrated orders, the seed of a start without a saved state, looked up by the model's geometry: every layer
// ranks each of its experts once, counts reverse the ranks, and the ranked list interleaves the layers by rank.
void check_calibrated_order(const ExpertOrderShape& shape, const char* name) {
    const SavedState* order = calibrated_expert_order(shape);
    check(order != nullptr, std::string(name) + " has an order");
    if (order == nullptr) { return; }
    const std::uint32_t L = shape.layers, E = shape.experts, keys = L * E;
    check(order->counts.size() == keys && order->ranked.size() == keys, std::string(name) + ": every key once");
    bool counts_ok = true;
    for (std::uint32_t layer = 0; layer < L; ++layer) {
        std::vector<std::uint32_t> counts(order->counts.begin() + layer * E, order->counts.begin() + (layer + 1) * E);
        std::sort(counts.begin(), counts.end());
        for (std::uint32_t i = 0; i < E; ++i) { counts_ok = counts_ok && counts[i] == i + 1; }
    }
    check(counts_ok, std::string(name) + ": each layer's counts are its ranks reversed, 1 to the expert count");
    std::vector<std::uint32_t> ranked = order->ranked;
    std::sort(ranked.begin(), ranked.end());
    bool ranked_ok = true;
    for (std::uint32_t key = 0; key < keys && ranked_ok; ++key) { ranked_ok = ranked[key] == key; }
    check(ranked_ok, std::string(name) + ": the ranked list is a permutation of the keys");
    bool interleaved = true;
    for (std::uint32_t i = 0; i < keys; ++i) {
        const std::uint32_t key = order->ranked[i], layer = key / E;
        interleaved = interleaved && layer == i % L && order->counts[key] == E - i / L;
    }
    check(interleaved, std::string(name) + ": the ranked list takes every layer's next-ranked expert in turn");
    check(calibrated_expert_order(shape) == order, std::string(name) + ": the order is built once");
}

void test_calibrated_order() {
    check_calibrated_order(kFlashNextOrderShape, "Qwen3.8-Flash-Next");
    // Layer 0's first experts as NInfer f8a774f73 lists them: 90, 109, 93.
    const SavedState& flash = *calibrated_expert_order(kFlashNextOrderShape);
    const std::uint32_t L = kFlashNextOrderShape.layers;
    check(flash.ranked[0] == 90 && flash.ranked[L] == 109 && flash.ranked[2 * L] == 93,
          "Flash-Next's layer 0 first experts are NInfer's");
    check_calibrated_order(kQwen4_35BOrderShape, "Qwen4-35B-A3B");
    ExpertOrderShape near = kQwen4_35BOrderShape;
    near.top_k = 10;
    check(calibrated_expert_order(near) == nullptr, "the 35B's keys at another top-k have no order");
    near = kFlashNextOrderShape;
    near.hidden = 2048;
    check(calibrated_expert_order(near) == nullptr, "Flash-Next's keys at another hidden size have no order");
}

// Fill-phase landing (design §19.3.5 S4): reserve_free pops free frames only while the policy has
// room; adopt makes a landed key READY and resident in its frame, drops its queued load (no second
// copy), refuses a key loading elsewhere, and release returns unused frames.
void test_landing() {
    constexpr std::uint32_t kKeys = 32, kFrames = 6;
    CacheController cache(kKeys, kFrames, 0, 1);
    std::vector<CacheController::Command> cmds;
    std::vector<std::uint32_t> reserved;
    check(cache.reserve_free(4, reserved) == 4 && cache.free_frames() == kFrames - 4, "reserve_free pops free frames");
    // Key 3 lands in reserved[0]; key 5 is loading elsewhere when it lands: refused.
    const std::uint32_t group[] = {3, 5};
    check(cache.adopt(3, reserved[0], group, 1, cmds), "a landed key is adopted");
    check(cache.entry(3).state == ResidencyState::kReady && cache.entry(3).frame == reserved[0] &&
              cache.policy().resident(3) && cache.frame_key(reserved[0]) == 3U,
          "an adopted key is READY and resident in its frame");
    check(!cache.adopt(3, reserved[1], group, 1, cmds), "a resident key is not adopted twice");
    cache.release(reserved[1]);
    cmds.clear();
    const std::uint32_t five[] = {5};
    cache.on_route(five, 1, cmds); // admitted and loaded into a free frame
    check(cache.entry(5).state != ResidencyState::kAbsent, "key 5 loads through on_route");
    check(!cache.adopt(5, reserved[2], group, 1, cmds), "a key loading elsewhere is refused");
    cache.release(reserved[2]);
    cache.release(reserved[3]);
    check(cache.free_frames() == kFrames - 2, "released frames return to the pool");
    // Room: the policy holds 2 of 6; reserve_free never reserves past capacity - residents.
    reserved.clear();
    check(cache.reserve_free(10, reserved) == 4, "reserve_free stops at the policy's room");
    for (const auto f : reserved) { cache.release(f); }
}

// The SSD tier's pieces (design §19.3.7): the admission filter and the eviction gate of the LFRU step,
// and a demoted expert's frame held past quiescence until its copy completes.
void test_tier_gates() {
    LfruPolicy policy(16, 2);
    LfruPolicy::Step step;
    const LfruPolicy::Admissible only_even = [](std::uint32_t key) { return key % 2 == 0; };
    const std::uint32_t first[] = {0, 1, 2};
    policy.step(first, step, static_cast<std::size_t>(-1), &only_even);
    check(policy.resident(0) && policy.resident(2) && !policy.resident(1) && step.misses.size() == 3,
          "a key without a host copy counts as used but is not admitted");
    // A hotter key would replace the coldest resident, but the gate refuses that victim.
    for (int i = 0; i < 5; ++i) {
        const std::uint32_t hot[] = {4};
        const LfruPolicy::Admissible refuse = [](std::uint32_t) { return false; };
        policy.step(hot, step, static_cast<std::size_t>(-1), nullptr, &refuse);
        check(step.victims.empty() && !policy.resident(4), "a refused victim stops the admission");
    }
    const std::uint32_t hot[] = {4};
    const LfruPolicy::Admissible allow = [](std::uint32_t) { return true; };
    policy.step(hot, step, static_cast<std::size_t>(-1), nullptr, &allow);
    check(policy.resident(4) && step.victims.size() == 1, "an allowed victim makes room");

    CacheController cache(8, 2, 0, 1);
    std::vector<CacheController::Command> cmds;
    const std::uint32_t a[] = {1, 2};
    cache.on_route(a, 1, cmds);
    cache.on_quiescent(cmds);
    std::uint32_t frame_of_1 = cache.entry(1).frame;
    // Key 3 replaces key 1 (key 2 is in the group); key 1's frame is held for its demotion.
    for (int i = 0; i < 3; ++i) {
        const std::uint32_t b[] = {2, 3};
        cmds.clear();
        cache.on_route(b, 2, cmds);
    }
    if (cache.entry(1).state == ResidencyState::kAbsent) {
        cache.hold(frame_of_1);
        cmds.clear();
        cache.on_quiescent(cmds);
        check(cache.free_frames() == 0 && cache.entry(3).state == ResidencyState::kAbsent,
              "a held frame is not freed by quiescence and its newcomer waits");
        cmds.clear();
        cache.release_held(frame_of_1, cmds);
        check(cache.entry(3).state != ResidencyState::kAbsent && cache.entry(3).frame == frame_of_1,
              "releasing the held frame loads the queued newcomer into it");
    } else {
        check(false, "key 1 should have been evicted");
    }
}

// The adaptive tier (candidates §7.6 D12): Basalt's swaps through CacheController::exchange. A swap
// retires the victim's frame (ABSENT write) and loads the newcomer once a frame is free; with no victim the newcomer
// takes the policy's room, and nothing happens without room or for a resident newcomer or a non-resident victim.
void test_exchange() {
    CacheController cache(8, 2, 0, 1);
    std::vector<CacheController::Command> cmds;
    const std::uint32_t a[] = {1, 2};
    cache.on_route(a, 1, cmds);
    cache.on_quiescent(cmds);
    const std::uint32_t frame_of_1 = cache.entry(1).frame;
    cmds.clear();
    check(!cache.exchange(3, std::nullopt, 2, cmds) && cmds.empty(), "no room: a swap without a victim is refused");
    check(!cache.exchange(2, 1, 2, cmds) && !cache.exchange(3, 5, 2, cmds) && cmds.empty(),
          "a resident newcomer or a non-resident victim is refused");
    check(cache.exchange(3, 1, 2, cmds), "the swap is made");
    check(cache.policy().resident(3) && !cache.policy().resident(1) && cache.entry(1).state == ResidencyState::kAbsent,
          "the newcomer replaces the victim in the policy and the table");
    const bool absent_written = std::any_of(cmds.begin(), cmds.end(), [](const CacheController::Command& c) {
        return c.kind == CacheController::Command::Kind::kWriteEntry && c.key == 1;
    });
    check(absent_written && cache.entry(3).state == ResidencyState::kAbsent, "the victim's frame retires first");
    cmds.clear();
    cache.on_quiescent(cmds);
    check(cache.entry(3).state != ResidencyState::kAbsent && cache.entry(3).frame == frame_of_1,
          "the newcomer loads into the victim's frame once it is free");
}

// INFERNIX_TMP_ROUTE_PROTECT (candidates §13 PUB-22): guarded residents are evicted last, as
// tools/expert_cache_replay's TierSim.guard (test_guarded_residents_are_evicted_last) decides.
void test_route_guard() {
    struct Case {
        std::vector<std::uint32_t> guarded;
        std::uint32_t evicted;
    };
    for (const Case& c : {Case{{}, 0}, Case{{0}, 1}, Case{{0, 1}, 0}}) {
        LfruPolicy policy(8, 2);
        LfruPolicy::Step step;
        int calls = 0;
        const LfruPolicy::Guard guard = [&] {
            ++calls;
            return std::span<const std::uint32_t>(c.guarded);
        };
        for (const std::uint32_t k : {0U, 1U, 1U}) { policy.step(std::span<const std::uint32_t>(&k, 1), step); }
        const std::uint32_t miss = 2;
        policy.step(std::span<const std::uint32_t>(&miss, 1), step, static_cast<std::size_t>(-1), nullptr, nullptr,
                    &guard);
        check(step.victims == std::vector<std::uint32_t>{c.evicted}, "a guarded resident is evicted last");
        check(calls == 1, "the guard is evaluated once, when a victim is needed");
        // Without a guard the next step forgets it: the LFRU order alone decides.
        const std::uint32_t again = 3;
        policy.step(std::span<const std::uint32_t>(&again, 1), step);
        check(calls == 1 && step.victims.size() == 1, "a guard holds for its own step only");
    }
}

// The engine's route predictor learns a lane's expert sequence (route_predictor.py's
// test_transition_predictor_learns_a_lane_sequence).
void test_route_predictor() {
    RoutePredictor predictor(1, 8, 1, 1);
    const std::int32_t cycle[] = {0, 3, 5};
    const std::int32_t lane0[] = {0}, lane1[] = {1};
    bool learned = true;
    for (int t = 0; t < 12; ++t) {
        predictor.observe(&cycle[t % 3], 1, 1, lane0, {});
        const auto keys = predictor.predict(0);
        if (t >= 3) {
            learned = learned && keys.size() == 1 && keys[0] == static_cast<std::uint32_t>(cycle[(t + 1) % 3]);
        }
    }
    check(learned, "each token predicts its successor once the cycle repeats");
    const std::int32_t other = 7;
    predictor.observe(&other, 1, 1, lane1, {});
    check(predictor.predict(0).empty(), "a lane's first token follows nothing and predicts nothing yet");
    // A two-row round: each row continues its own lane (lane 0 after 5 sees 0; lane 1 after 7 sees 3),
    // and each lane predicts from its own last token over the layer's shared counts: 0 -> 3, 3 -> 5.
    const std::int32_t routes[] = {0, 3};
    const std::int32_t lanes[]  = {0, 1};
    predictor.observe(routes, 2, 2, lanes, {});
    const auto keys = predictor.predict(0);
    check(std::vector<std::uint32_t>(keys.begin(), keys.end()) == std::vector<std::uint32_t>{3, 5},
          "rows learn and predict per lane");
    bool threw = false;
    try {
        RoutePredictor empty(1, 8, 1, 0);
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a predictor protects at least one expert");
}

int main() {
    test_route_guard();
    test_exchange();

    test_route_predictor();
    test_residency_entries();
    test_tier_gates();
    test_lfru_conformance();
    test_budgeted_admission();
    test_low_set();
    test_frame_epochs();
    test_agent_simulation();
    test_pool_resize();
    test_controller_resize();
    test_load_serials();
    test_lending();
    test_lend_step_faults();
    test_lending_prefers_host_copies();
    test_seed();
    test_prompt_credit();
    test_landing();
    test_state_file();
    test_state_duplicates();
    test_save_retry_after_failure();
    test_calibrated_order();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all expert cache checks passed\n");
    return 0;
}
