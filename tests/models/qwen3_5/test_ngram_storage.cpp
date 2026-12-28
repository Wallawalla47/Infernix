// NgramProposer's lazy, recycled storage (the Qwen3.5 per-request index): it changes cost only, so every proposal,
// candidate list and ingest result must equal an eagerly written proposer's of the same history, through hash
// collisions, ring rollover and blocks another proposer released.
#include "runtime/speculative/ngram_proposer.h"

#include <chrono>
#include <cstdlib>
#include <new>
#include <cstdio>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

using infernix::runtime::speculative::NgramProposer;

namespace {

// While set on a thread, its every allocation fails (RX-1041's memory pressure).
thread_local bool t_allocation_fails = false;

void* allocate(std::size_t size) {
    if (t_allocation_fails) { throw std::bad_alloc(); }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (p == nullptr) { throw std::bad_alloc(); }
    return p;
}

} // namespace

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool same(const NgramProposer::Match& a, const NgramProposer::Match& b) {
    return a.tokens == b.tokens && a.matched == b.matched;
}

std::vector<int> random_tokens(std::mt19937& random, std::size_t count, int vocabulary) {
    std::vector<int> out(count);
    for (int& t : out) { t = static_cast<int>(random() % static_cast<unsigned>(vocabulary)); }
    return out;
}

// `base`, then a copy of base[from..] with every `edit_every`th token replaced (0: verbatim).
std::vector<int> copy_of(std::mt19937& random, const std::vector<int>& base, std::size_t from, std::size_t edit_every,
                         int vocabulary) {
    std::vector<int> out = base;
    for (std::size_t i = from; i < base.size(); ++i) {
        out.push_back(edit_every != 0 && (i - from) % edit_every == edit_every - 1
                          ? static_cast<int>(random() % static_cast<unsigned>(vocabulary))
                          : base[i]);
    }
    return out;
}

#if defined(_WIN32)
std::size_t working_set() {
    PROCESS_MEMORY_COUNTERS counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
    return counters.WorkingSetSize;
}
#else
std::size_t working_set() {
    std::FILE* file = std::fopen("/proc/self/statm", "r");
    unsigned long total = 0, resident = 0;
    if (file != nullptr) {
        if (std::fscanf(file, "%lu %lu", &total, &resident) != 2) { resident = 0; }
        std::fclose(file);
    }
    return static_cast<std::size_t>(resident) * 4096U;
}
#endif

// A lazy proposer and an eager one fed the same script, compared every third token (proposal and candidates).
std::size_t compare(NgramProposer& lazy, NgramProposer& eager, const std::vector<int>& script, const char* what,
                    std::size_t& hits) {
    lazy.set_boundaries({3});
    eager.set_boundaries({3});
    std::vector<int> history;
    std::size_t compared = 0;
    for (const int t : script) {
        history.push_back(t);
        lazy.append(t);
        eager.append(t);
        if (history.size() % 3 != 0) { continue; }
        const auto a = lazy.propose(history, 15, 4), b = eager.propose(history, 15, 4);
        require(same(a, b), std::string(what) + " proposes differently");
        hits += a.tokens.empty() ? 0U : 1U;
        const auto ca = lazy.propose_candidates(history, 15, 4, 16), cb = eager.propose_candidates(history, 15, 4, 16);
        require(ca.size() == cb.size(), std::string(what) + " finds other candidates");
        for (std::size_t i = 0; i < ca.size(); ++i) { require(same(ca[i], cb[i]), std::string(what) + " candidate differs"); }
        ++compared;
    }
    return compared;
}

} // namespace

// How much of a history an index holds, compared in blocks, against one with a boundary token that never occurs, which compares each token:
// histories that differ anywhere, from every length, in one piece and in several, and past the ring's end (IC-88).
void shared_length() {
    using infernix::runtime::speculative::NgramProposer;
    std::mt19937 random(5);
    for (int round = 0; round < 60; ++round) {
        // Its ring's end comes after a few turns: the history and what follows, 1,100 to 7,000 tokens, in 8,192.
        NgramProposer blocks(1U << 13U, 1U << 10U), each(1U << 13U, 1U << 10U);
        each.set_boundaries({-7});
        std::vector<NgramProposer::Token> history(1'100 + random() % 3'000);
        for (auto& token : history) { token = static_cast<int>(random() % 50'000); }
        for (NgramProposer* index : {&blocks, &each}) {
            index->append(std::span<const NgramProposer::Token>(history).first(history.size() / 2));
            index->append(std::span<const NgramProposer::Token>(history).subspan(history.size() / 2));
        }
        for (int turn = 0; turn < 40; ++turn) { // goes on in the same ring, past its end and from its start again
            if (history.size() > 4'000) { history.resize(1'100); }
            std::vector<NgramProposer::Token> next = history;
            if (turn % 2 == 0) { next[next.size() - 1 - random() % 70] ^= 1; }
            for (std::size_t i = random() % 300; i != 0; --i) { next.push_back(static_cast<int>(random() % 50'000)); }
            require(blocks.shared(next) == each.shared(next), "the block comparison found another length");
            const auto part = std::span<const NgramProposer::Token>(next).first(random() % next.size());
            require(blocks.shared(part) == each.shared(part), "the block comparison read past the history");
            const std::size_t kept = blocks.begin(next), same = each.begin(next);
            require(kept == same, "the histories went on from different places");
            blocks.append(std::span<const NgramProposer::Token>(next).subspan(kept));
            each.append(std::span<const NgramProposer::Token>(next).subspan(same));
            history = std::move(next);
        }
    }
}

int main() {
    try {
        shared_length();
        std::mt19937 random(666);

        // Lazy and eager storage give the same proposals and candidates, through collisions and ring rollover, and the
        // same ingest.
        for (const auto [capacity, buckets] :
             {std::pair<std::size_t, std::size_t>{1U << 12, 1U << 8}, {256, 8}, {1U << 20, 1U << 19}}) {
            const std::size_t base_size = capacity < 4096 ? 120 : capacity < (1U << 20) ? 400 : 2500;
            std::vector<int> script   = copy_of(random, random_tokens(random, base_size, 30), 20, 29, 30);
            // Repeat the copy so small tables see many hits through their collisions and ring rollover.
            for (int again = 0; again < 8; ++again) {
                const auto next = copy_of(random, std::vector<int>(script.end() - static_cast<std::ptrdiff_t>(base_size), script.end()), 5, 29, 30);
                script.insert(script.end(), next.begin() + static_cast<std::ptrdiff_t>(base_size), next.end());
            }
            NgramProposer lazy(capacity, buckets, true);
            NgramProposer eager(capacity, buckets);
            std::size_t hits = 0;
            const std::size_t compared = compare(lazy, eager, script, "lazy storage", hits);
            lazy.ingest(script);
            eager.ingest(script);
            require(same(lazy.propose(script, 15, 4), eager.propose(script, 15, 4)), "lazy storage ingest differs");
            std::cout << "lazy == eager: ring=" << capacity << " compared=" << compared << " hits=" << hits << '\n';
            require(hits > (capacity == 256 ? 0U : 100U), "the lazy-storage comparison reached few proposals");
        }

        // Recycled blocks carry the earlier owners' entries, which a later owner must never see. Requests with
        // different scripts take, in turn, a block another one released (two held at once, released in either order),
        // each compared with an eager proposer of the same history, through collisions and ring rollover.
        {
            std::size_t reused_blocks = 0, compared = 0, hits = 0;
            for (const auto [capacity, buckets] : {std::pair<std::size_t, std::size_t>{1U << 12, 1U << 8}, {512, 16}}) {
                std::vector<std::unique_ptr<NgramProposer>> alive;
                for (int request = 0; request < 14; ++request) {
                    const int vocabulary        = request % 3 == 0 ? 12 : 40;
                    const std::vector<int> base = random_tokens(random, 150 + static_cast<std::size_t>(request) * 7, vocabulary);
                    std::vector<int> script     = base;
                    for (int again = 0; again < 6; ++again) {
                        const auto next = copy_of(random, base, 5, 17 + static_cast<std::size_t>(request), vocabulary);
                        script.insert(script.end(), next.begin() + static_cast<std::ptrdiff_t>(base.size()), next.end());
                    }
                    auto recycled = std::make_unique<NgramProposer>(capacity, buckets, true);
                    NgramProposer eager(capacity, buckets);
                    reused_blocks += recycled->generation() > 1 ? 1U : 0U;
                    compared += compare(*recycled, eager, script, "recycled storage", hits);
                    alive.push_back(std::move(recycled));
                    // Release one or two of the live ones (oldest, or the newest pair) so the next request reuses them.
                    if (alive.size() >= 2) {
                        if (request % 2 == 0) { alive.erase(alive.begin()); } else { alive.pop_back(); alive.pop_back(); }
                    }
                }
            }
            std::cout << "recycled == eager: compared=" << compared << " blocks reused=" << reused_blocks << '\n';
            require(reused_blocks > 8 && compared > 500 && hits > 100, "the recycled-storage comparison did not reuse blocks");
        }

        // The pool keeps at most BlockPool::kPoolBlocks (8) blocks of a size: twelve proposers of a size no other part
        // uses are released together, so exactly eight of the next twelve take a recycled block.
        {
            constexpr std::size_t kCapacity = 1U << 13, kBuckets = 1U << 9;
            for (int round = 0; round < 2; ++round) {
                std::vector<std::unique_ptr<NgramProposer>> held;
                std::size_t recycled = 0;
                for (int i = 0; i < 12; ++i) {
                    held.push_back(std::make_unique<NgramProposer>(kCapacity, kBuckets, true));
                    recycled += held.back()->generation() > 1 ? 1U : 0U;
                }
                require(recycled == (round == 0 ? 0U : 8U), "the pool kept " + std::to_string(recycled) + " blocks after round " +
                                                              std::to_string(round) + ", expected 0 then 8");
            }
        }

        // RX-1041: blocks given back while no memory can be allocated (a request finishing, or unwinding, under memory
        // pressure). Proposers of many block sizes no other part uses grow the pool's list past its capacity; a pool that
        // cannot record a block frees it, and the proposers after the pressure still work and reuse blocks.
        {
            std::vector<std::unique_ptr<NgramProposer>> held;
            for (std::size_t capacity = 1U << 6; capacity <= (1U << 16); capacity <<= 1U) {
                for (std::size_t buckets = 1U << 3; buckets <= (1U << 12); buckets <<= 1U) {
                    held.push_back(std::make_unique<NgramProposer>(capacity, buckets, true));
                }
            }
            t_allocation_fails = true;
            held.clear(); // every block goes back, or is freed, without an allocation
            t_allocation_fails = false;
            NgramProposer after(1U << 6, 1U << 3, true);
            after.ingest(std::vector<int>{1, 2, 3, 1, 2, 3, 1, 2});
            require(after.generation() >= 1, "a proposer after the memory pressure does not work");
            std::cout << "blocks given back under allocation failure: no termination\n";
        }

        // Cost of a short request's proposer: construction plus a 512-token ingest, eight of them held at once (the
        // prepared requests of a short concurrent burst). Working set is what the OS has committed on touch.
        for (const bool lazy : {false, true, false, true}) {
            const std::vector<int> prompt = random_tokens(random, 512, 150000);
            std::vector<std::unique_ptr<NgramProposer>> held;
            const std::size_t before = working_set();
            const auto start         = std::chrono::steady_clock::now();
            for (int i = 0; i < 8; ++i) {
                held.push_back(std::make_unique<NgramProposer>(1U << 20, 1U << 19, lazy));
                held.back()->ingest(prompt);
            }
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const std::size_t grown = working_set() - std::min(before, working_set());
            std::printf("%s: 8 x (construct + 512-token ingest) %.2f ms, working set +%.1f MiB\n", lazy ? "lazy " : "eager", elapsed,
                        static_cast<double>(grown) / (1 << 20));
#ifndef INFERNIX_MEMORY_CHECKS // the checker touches a shadow of every page
            if (lazy) { require(grown < (std::size_t{48} << 20), "lazy storage touched most of its pages"); }
#endif
        }
        std::cout << "ngram storage tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
