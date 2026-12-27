// The Program's host rules (CPU only): where a prompt's snapshots fall between its calls (place_taps) against a walk of
// the prompt.

#include "models/mistral5/program/program.h"
#include "models/mistral5/program/prompt_taps.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace m  = infernix::models::mistral5;
namespace pc = infernix::runtime::prefix_cache;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

pc::PlannedTap exact(std::uint32_t p) { return {.position = p, .placement = pc::TapPlacement::Exact}; }
pc::PlannedTap flexible(std::uint32_t p) { return {.position = p, .placement = pc::TapPlacement::Flexible}; }

std::vector<std::uint32_t> positions(const m::PlacedTaps& placed) {
    std::vector<std::uint32_t> out;
    for (const auto& tap : placed.taps) { out.push_back(tap.position); }
    return out;
}

// The calls of advance_prefill: each at most a chunk, ended early by the next tap.
std::vector<std::uint32_t> calls(std::span<const pc::PlannedTap> taps, std::uint32_t from, std::uint32_t prompt,
                                 std::uint32_t chunk) {
    std::vector<std::uint32_t> ends;
    std::size_t next = 0;
    for (auto at = from; at < prompt;) {
        auto end = std::min(prompt, at + chunk);
        if (next < taps.size()) { end = std::min(end, taps[next].position); }
        if (next < taps.size() && taps[next].position == end) { ++next; }
        require(end > at, "a tap that no call reaches");
        ends.push_back(at = end);
    }
    require(next == taps.size(), "a tap past the prompt's calls");
    return ends;
}

void test_taps() {
    const auto any = [](std::uint32_t) { return true; };
    using V = std::vector<std::uint32_t>;
    // A 16,000-token first turn: two history taps cut it into three long calls and a short one. Now one long call reaches
    // the tail, and nothing in between is kept.
    const std::vector<pc::PlannedTap> first{flexible(7808), flexible(11904), flexible(15999)};
    require(calls(first, 0, 16000, 16384).size() == 4, "the walk that cuts at every tap");
    auto placed = m::place_taps(first, 0, 16000, 16384, true, any);
    require(positions(placed) == V{15999} && placed.dropped == 0 && placed.moved == 2, "a one-call prompt keeps its tail alone");
    require(calls(placed.taps, 0, 16000, 16384) == V{15999, 16000}, "a one-call prompt's calls");
    // Past one chunk they share the call's own end, a token sooner where a snapshot may not end a page.
    const std::vector<pc::PlannedTap> longer{flexible(7232), flexible(23616), flexible(31808), flexible(35904), flexible(39999)};
    require(positions(m::place_taps(longer, 0, 40000, 16384, true, any)) == V{16383, 32767, 39999}, "history taps at call ends");
    require(positions(m::place_taps(longer, 0, 40000, 16384, false, any)) == V{16384, 32768, 39999}, "history taps on pages");
    require(calls(m::place_taps(longer, 0, 40000, 16384, true, any).taps, 0, 40000, 16384).size() == 4, "no extra long call");
    // The boundaries later prompts resume from still end their calls.
    const std::vector<pc::PlannedTap> mixed{exact(700), flexible(9000), exact(9010), flexible(20000), flexible(24999)};
    require(positions(m::place_taps(mixed, 0, 25000, 16384, true, any)) == V{700, 9010, 24999}, "exact taps stay");
    auto shared = flexible(5000);
    shared.boundary = true;
    require(positions(m::place_taps(std::vector{shared, flexible(9999)}, 0, 10000, 16384, true, any)) == V{5000, 9999}, "a shared boundary stays");
    // A position no prompt can resume from is not used.
    placed = m::place_taps(longer, 0, 40000, 16384, true, [](std::uint32_t p) { return p != 16383; });
    require(positions(placed) == V{32767, 39999} && placed.dropped == 1, "an image over a call's end");
    require(m::place_taps({}, 0, 40000, 16384, true, any).taps.empty(), "no taps");

    std::mt19937 rng(20261221);
    for (int trial = 0; trial < 20000; ++trial) {
        const std::uint32_t prompt = 2 + rng() % 60000, from = rng() % (prompt - 1), chunk = trial % 3 ? 16384 : 64 + rng() % 4096;
        const bool successors = rng() % 2;
        std::set<std::uint32_t> at;
        for (int i = static_cast<int>(rng() % 8); i > 0; --i) { at.insert(from + 1 + rng() % (prompt - from)); }
        at.erase(prompt);
        std::vector<pc::PlannedTap> planned;
        std::size_t fixed = 0;
        for (const auto p : at) {
            planned.push_back(rng() % 3 ? flexible(p) : exact(p));
            fixed += planned.back().placement == pc::TapPlacement::Exact || p + 2 >= prompt;
        }
        const auto result = m::place_taps(planned, from, prompt, chunk, successors, any);
        for (std::size_t i = 0; i < result.taps.size(); ++i) {
            const auto p = result.taps[i].position;
            require(p > (i ? result.taps[i - 1].position : from) && p < prompt, "taps out of order");
            require(at.contains(p) || !successors || p % pc::kBlockTokens, "a moved tap that ends a page");
        }
        for (const auto& tap : planned) {
            if (tap.placement == pc::TapPlacement::Exact || tap.position + 2 >= prompt) {
                require(std::any_of(result.taps.begin(), result.taps.end(), [&](const auto& t) { return t.position == tap.position; }),
                        "a lost boundary");
            }
        }
        // The optional taps add no call: at most the one token each such end gives up can.
        std::vector<pc::PlannedTap> only;
        for (const auto& tap : planned) {
            if (tap.placement == pc::TapPlacement::Exact || tap.position + 2 >= prompt) { only.push_back(tap); }
        }
        const auto moved = result.taps.size() - fixed;
        require(calls(result.taps, from, prompt, chunk).size() <= calls(only, from, prompt, chunk).size() + (moved * 1 + chunk - 1) / chunk + (chunk < 128 ? moved : 0),
                "an optional tap cost a call");
    }
}

// The budget counts the snapshots that are taken, not the history taps that share one.
void test_planned_taps() {
    using V = std::vector<std::uint32_t>;
    constexpr std::uint32_t kStep = 32768; // two chunks of a lone request
    const auto any = [](std::uint32_t) { return true; };
    const pc::CacheCostModel cost{.chunk_seconds = 0.75, .chunk_tokens = 16384, .token_seconds = 4.6e-5, .call_route_fraction = 10.0 / 512};
    const auto taken = [](const std::vector<pc::PlannedTap>& taps) {
        V at;
        for (const auto& tap : taps) { at.push_back(tap.position); }
        return at;
    };
    const auto hints = [](std::uint32_t n) {
        return std::vector<pc::TapHint>{{146, pc::TapHintKind::Structural}, {n - 7, pc::TapHintKind::GenerationOpener}};
    };
    const auto plan = [&](std::uint32_t n, std::uint32_t budget, std::uint32_t cached = 0) {
        return taken(m::plan_prompt_taps({.tokens = n, .cached = cached}, hints(n), {}, {.max_new_taps = budget}, cost, kStep, true, any));
    };
    const auto usual = [&](std::uint32_t n) { return taken(m::place_taps(pc::plan_taps(n, 0, hints(n), {}, {}, {}), 0, n, kStep, true, any).taps); };
    // Three of the eight planned share the last call's end: as many more snapshots go into the gaps before them.
    constexpr std::uint32_t n = 378669;
    const V before = usual(n), now = plan(n, 8);
    require(before.size() == 5 && now.size() == 8 && std::ranges::includes(now, before), "the default budget of a long prompt");
    require(std::ranges::none_of(now, [](std::uint32_t at) { return at % pc::kBlockTokens == 0; }), "a snapshot that ends a page");
    // More than the calls can take: one at each end, and no call more.
    const V all = plan(n, 64);
    require(all.size() == 13 && all[1] == 146 + kStep, "a snapshot at every call's end");
    for (const std::uint32_t shorter : {5000U, 40000U, 131071U}) { require(plan(shorter, 8) == usual(shorter), "a shorter prompt's snapshots changed"); }
    // The branch ends its call, one token before the page's end.
    const V parted = plan(n, 8, 156352);
    require(parted.size() == 8 && std::ranges::count(parted, 156351U) == 1, "the branch of a long prompt");
}

} // namespace

int main() {
    try {
        test_taps();
        test_planned_taps();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("PASS Mistral 5 program rules");
    return 0;
}
