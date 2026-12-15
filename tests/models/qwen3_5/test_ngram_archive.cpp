#include "runtime/speculative/ngram.h"
#include "runtime/speculative/ngram_proposer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <iostream>
#include <new>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

using namespace infernix::runtime::speculative;
using infernix::TokenId;

namespace {

// This binary's operator new keeps each block's requested size in a 16-byte header, so g_live_bytes is the bytes
// every live allocation asked for (RX-36's measure).
std::atomic<long long> g_live_bytes{0};
// When >= 0: the number of allocations to grant before one fails with bad_alloc; the failure disarms it (RX-37).
std::atomic<long long> g_fail_after{-1};

} // namespace

void* operator new(std::size_t bytes) {
    if (const long long left = g_fail_after.load(std::memory_order_relaxed); left >= 0) {
        g_fail_after.store(left - 1, std::memory_order_relaxed);
        if (left == 0) { throw std::bad_alloc(); }
    }
    void* block = std::malloc(bytes + 16);
    if (block == nullptr) { throw std::bad_alloc(); }
    *static_cast<std::size_t*>(block) = bytes;
    g_live_bytes.fetch_add(static_cast<long long>(bytes), std::memory_order_relaxed);
    return static_cast<char*>(block) + 16;
}
void operator delete(void* p) noexcept {
    if (p == nullptr) { return; }
    void* block = static_cast<char*>(p) - 16;
    g_live_bytes.fetch_sub(static_cast<long long>(*static_cast<std::size_t*>(block)), std::memory_order_relaxed);
    std::free(block);
}
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::vector<TokenId> text(std::size_t count, TokenId first) {
    std::vector<TokenId> out(count);
    std::iota(out.begin(), out.end(), first);
    return out;
}

std::unique_ptr<infernix::runtime::speculative::NgramArchive::Request> begin(infernix::runtime::speculative::NgramArchive& archive, std::string_view key,
                                             std::span<const TokenId> tokens,
                                             infernix::runtime::speculative::NgramSourceKind kind = infernix::runtime::speculative::NgramSourceKind::Tool) {
    const infernix::runtime::speculative::NgramSourceView source{tokens, kind};
    return archive.begin(key, std::span(&source, 1));
}

bool copied(const infernix::runtime::speculative::NgramSnapshot& snapshot, std::span<const TokenId> source, std::size_t offset = 64,
            std::uint32_t count = 63) {
    const auto history = source.subspan(offset - std::min<std::size_t>(64, offset),
                                        std::min<std::size_t>(64, offset));
    const auto match   = snapshot.propose(history, count);
    return match.archived && match.source != 0 && match.tokens.size() == count &&
           std::equal(match.tokens.begin(), match.tokens.end(), source.begin() + offset);
}

void lifecycle() {
    infernix::runtime::speculative::NgramArchive archive;
    const auto source = text(1000, 100), other = text(1000, 10000);
    auto seed = begin(archive, "root", source);
    require(seed && seed->snapshot()->source_count() == 0, "uncommitted input became visible");
    require(!archive.begin("root", {}), "overlapping owner accepted");
    require(archive.publish(std::move(seed)), "initial publication");
    auto resumed      = archive.begin("root", {});
    const auto frozen = resumed->snapshot();
    require(frozen->generation() == 1 && copied(*frozen, source), "compaction lost the source");
    require(archive.publish(std::move(resumed)), "empty continuation publication");

    auto fork = archive.begin("branch", {}, {}, "root", 2);
    require(fork && copied(*fork->snapshot(), source), "explicit ancestor was not inherited");
    const infernix::runtime::speculative::NgramSourceView addition{other, infernix::runtime::speculative::NgramSourceKind::Tool};
    require(archive.publish(std::move(fork), std::span(&addition, 1)), "fork publication");
    auto root = archive.begin("root", {});
    require(!copied(*root->snapshot(), other), "fork leaked into parent");
    root.reset();
    auto sibling = archive.begin("sibling", {}, {}, "root", 2);
    require(sibling && !copied(*sibling->snapshot(), other), "fork leaked into sibling");
    sibling.reset();
    require(!archive.begin("wrong-generation", {}, {}, "root", 1), "stale ancestor accepted");
    require(!archive.begin("branch", {}, {}, "root", 2), "existing branch silently merged");

    auto cancelled = begin(archive, "root", other);
    cancelled.reset();
    auto retry = archive.begin("root", {});
    require(!copied(*retry->snapshot(), other), "cancelled overlay published");
    archive.clear("root");
    require(!frozen->valid() && !copied(*frozen, source), "clear did not revoke old view");
    require(!archive.publish(std::move(retry)), "revoked request published");
    auto fresh = archive.begin("root", {});
    require(fresh && fresh->snapshot()->source_count() == 0, "clear resurrected source");
    fresh.reset();
    require(archive.publish(begin(archive, "root", other)), "reused identity publication");
    require(!archive.begin("stale-fork", {}, {}, "root", 1),
            "cleared identity recycled an old generation");
    auto current = archive.begin("current-fork", {}, {}, "root", archive.stats("root").generation);
    require(current && copied(*current->snapshot(), other) && !copied(*current->snapshot(), source),
            "new generation inherited the wrong incarnation");
    current.reset();
    auto branch = archive.begin("branch", {});
    require(copied(*branch->snapshot(), source) && copied(*branch->snapshot(), other),
            "parent clear invalidated independent branch");
    branch.reset();
    auto unrelated = archive.begin("unrelated", {});
    require(unrelated && !copied(*unrelated->snapshot(), source),
            "unrelated session shared corpus");
    require(!archive.begin("", {}) && !archive.begin(std::string(257, 'x'), {}),
            "unbounded identity");
}

void compaction_and_dedup() {
    infernix::runtime::speculative::NgramArchive archive;
    const auto source = text(2048, 1000);
    require(archive.publish(begin(archive, "coding", source)), "seed copy corpus");
    const auto stable = archive.bytes();
    for (int depth = 1; depth <= 25; ++depth) {
        auto turn = begin(archive, "coding", source);
        require(turn && copied(*turn->snapshot(), source), "source lost after compaction");
        require(archive.publish(std::move(turn)), "replayed request publication");
        require(archive.bytes() == stable, "repeated source inflated storage");
        auto compacted = archive.begin("coding", {});
        require(compacted && copied(*compacted->snapshot(), source),
                "source-absent request cannot copy");
        require(archive.publish(std::move(compacted)), "compacted request publication");
        require(archive.bytes() == stable, "empty compaction inflated storage");
    }
    infernix::runtime::speculative::NgramArchive restarted;
    auto request = restarted.begin("coding", {});
    require(request && !copied(*request->snapshot(), source), "archive survived engine restart");
}

void owner_lifetime() {
    std::shared_ptr<const infernix::runtime::speculative::NgramSnapshot> pinned;
    std::unique_ptr<infernix::runtime::speculative::NgramArchive::Request> pending;
    const auto source = text(1000, 100);
    {
        infernix::runtime::speculative::NgramArchive archive;
        require(archive.publish(begin(archive, "lifetime", source)), "owner lifetime seed");
        pending = archive.begin("lifetime", {});
        pinned  = pending->snapshot();
        require(copied(*pinned, source), "owner lifetime source missing");
    }
    require(!pinned->valid() && !copied(*pinned, source),
            "destroyed archive left a usable snapshot");
    pending.reset();
    pinned.reset();
}

void snapshot_readers() {
    infernix::runtime::speculative::NgramArchive archive;
    const auto source = text(4096, 1000);
    require(archive.publish(begin(archive, "readers", source)), "reader source seed");
    auto request  = archive.begin("readers", {});
    auto snapshot = request->snapshot();
    request.reset();
    std::barrier phase(5);
    std::atomic<bool> correct{true};
    std::vector<std::jthread> readers;
    for (int index = 0; index < 4; ++index) {
        readers.emplace_back([&, pinned = snapshot] {
            for (int offset = 64; offset < 256; ++offset) {
                if (!copied(*pinned, source, offset)) { correct = false; }
            }
            phase.arrive_and_wait();
            phase.arrive_and_wait();
            if (pinned->valid() || copied(*pinned, source)) { correct = false; }
        });
    }
    phase.arrive_and_wait();
    archive.clear("readers");
    snapshot.reset();
    phase.arrive_and_wait();
    readers.clear();
    require(correct, "immutable readers or cross-thread revocation failed");
    auto fresh = archive.begin("readers", {});
    require(fresh && fresh->snapshot()->source_count() == 0,
            "reader release resurrected cleared source");
}

void overlapping_clear() {
    const auto source = text(4096, 1000);
    for (int iteration = 0; iteration < 16; ++iteration) {
        infernix::runtime::speculative::NgramArchive archive;
        require(archive.publish(begin(archive, "overlap", source)), "overlap source seed");
        auto request  = archive.begin("overlap", {});
        auto snapshot = request->snapshot();
        request.reset();
        std::atomic<unsigned> started{0};
        std::atomic<bool> cleared{false}, correct{true};
        std::vector<std::jthread> readers;
        for (int index = 0; index < 4; ++index) {
            readers.emplace_back([&, pinned = snapshot] {
                if (!copied(*pinned, source)) { correct = false; }
                ++started;
                while (!cleared.load()) {
                    const auto match = pinned->propose(std::span(source).first(64), 63);
                    // A lookup racing revocation may complete its immutable read or miss.
                    if (!match.tokens.empty() &&
                        (match.tokens.size() != 63 || !match.archived ||
                         !std::equal(match.tokens.begin(), match.tokens.end(),
                                     source.begin() + 64))) {
                        correct = false;
                    }
                }
                if (pinned->valid() || copied(*pinned, source)) { correct = false; }
            });
        }
        while (started.load() != 4) { std::this_thread::yield(); }
        archive.clear("overlap");
        snapshot.reset();
        cleared = true;
        readers.clear();
        require(correct, "lookup overlapping clear or last-reader release failed");
        auto fresh = archive.begin("overlap", {});
        require(fresh && fresh->snapshot()->source_count() == 0,
                "overlapping readers resurrected cleared sources");
    }
}

void maximal_live_match() {
    using infernix::runtime::speculative::NgramProposer;
    for (std::uint32_t history = 4; history <= 64; history += 4) {
        for (std::uint32_t maximum = 3; maximum <= 65; ++maximum) {
            infernix::runtime::speculative::NgramMatch live{std::vector<TokenId>(maximum, 1), history};
            require(infernix::runtime::speculative::NgramProposer::maximal(live, history, maximum), "full live match not maximal");
            for (std::uint32_t matched = 0; matched <= history; ++matched) {
                for (std::uint32_t count = 0; count <= maximum; ++count) {
                    require(!(matched > live.matched ||
                              (matched == live.matched && count > live.tokens.size())),
                            "archive could improve a skipped live match");
                }
            }
            --live.matched;
            require(!infernix::runtime::speculative::NgramProposer::maximal(live, history, maximum),
                    "full draft hid a longer archive match");
            ++live.matched;
            live.tokens.pop_back();
            require(!infernix::runtime::speculative::NgramProposer::maximal(live, history, maximum),
                    "short draft hid a longer archive continuation");
        }
    }
}

void token_boundaries() {
    infernix::runtime::speculative::NgramArchive archive;
    auto source = text(512, 100);
    source[128] = -1;
    source[256] = 99999;
    const std::array<TokenId, 1> boundaries{99999};
    const infernix::runtime::speculative::NgramSourceView input{source, infernix::runtime::speculative::NgramSourceKind::Text};
    auto seed = archive.begin("boundaries", std::span(&input, 1), boundaries);
    require(archive.publish(std::move(seed)), "segmented source publication");
    auto request        = archive.begin("boundaries", {});
    const auto snapshot = request->snapshot();
    require(snapshot->propose(std::span(source).first(120), 63).tokens.size() == 8,
            "proposal crossed negative boundary");
    require(snapshot->propose(std::span(source).subspan(192, 60), 63).tokens.size() == 4,
            "proposal crossed special token");
    require(snapshot->propose(std::span(source).first(8), 63).tokens.empty(),
            "minimum match bypassed");
    require(snapshot->propose(source, 0).tokens.empty(), "zero output budget");
    for (const auto count : {4U, 8U, 12U, 16U, 32U, 64U}) {
        const auto match = snapshot->propose(std::span(source).subspan(300, count), 31, 4);
        require(match.matched == count && match.kind == infernix::runtime::speculative::NgramSourceKind::Text &&
                    match.tokens == std::vector<TokenId>(source.begin() + 300 + count,
                                                         source.begin() + 331 + count),
                "exact contiguous lookup or provenance");
    }

    // Drafts around storage chunk boundaries must still have a full history and
    // NG63's two-token handoff lookahead. Chunking is not a semantic source end.
    const auto large = text(70000, 200000);
    require(archive.publish(begin(archive, "large", large)), "large corpus publication");
    auto large_request = archive.begin("large", {});
    for (std::size_t offset = 16000; offset < 16640; ++offset) {
        require(copied(*large_request->snapshot(), large, offset, 65),
                "chunk boundary lost copy window");
    }
}

void pressure() {
    const infernix::runtime::speculative::NgramArchiveLimits limits{512 * 1024, 2 * 1024 * 1024, 4, 64};
    infernix::runtime::speculative::NgramArchive archive(limits);
    const auto code = text(16384, 100000);
    require(archive.publish(begin(archive, "coding", code)), "pressure seed");
    auto request = archive.begin("coding", {});
    auto pinned  = request->snapshot();
    require(archive.publish(std::move(request)), "pin publication");
    for (int i = 0; i < 60; ++i) {
        const auto noise = text(16384, 200000 + i * 20000);
        auto turn        = begin(archive, "coding", noise, infernix::runtime::speculative::NgramSourceKind::Reasoning);
        if (turn) { (void)archive.publish(std::move(turn)); }
        require(archive.bytes() <= limits.total_bytes, "pinned memory escaped global bound");
    }
    auto retained = archive.begin("coding", {});
    require(retained && copied(*retained->snapshot(), code),
            "reasoning pressure evicted tool code");
    require(retained->snapshot()->session_bytes() <= limits.session_bytes,
            "pinned session exceeded budget");
    retained.reset();
    require(copied(*pinned, code), "eviction mutated pinned snapshot");
    archive.clear("coding");
    const auto held = archive.bytes();
    require(held > 16384 * sizeof(TokenId) && !pinned->valid(), "clear hid pinned allocation");
    pinned.reset();
    require(archive.bytes() < held, "released pin did not release accounted storage");

    for (int i = 0; i < 30; ++i) {
        auto turn = begin(archive, "session-" + std::to_string(i), code);
        if (turn) { (void)archive.publish(std::move(turn)); }
        require(archive.bytes() <= limits.total_bytes, "session churn escaped memory bound");
    }
    auto oldest = archive.begin("session-0", {});
    require(oldest && !copied(*oldest->snapshot(), code), "evicted session resurrected source");
}

// RX-39: eviction passes over entries whose erasure frees nothing (a snapshot's copies keep their sources and
// charges) and erases nothing when it cannot make the room; released pins make the entries evictable again.
std::size_t retained_count(infernix::runtime::speculative::NgramArchive& archive, const std::string& key) {
    auto request = archive.begin(key, {});
    require(request != nullptr, "a retained-count bind was refused");
    const std::size_t count = request->snapshot()->source_count();
    require(archive.publish(std::move(request)), "a retained-count publication was refused");
    return count;
}

// Commits `tokens` as the output of a turn: publication, unlike the input a bind stages, may evict for its room.
bool commit_source(infernix::runtime::speculative::NgramArchive& archive, std::string_view key,
                   std::span<const TokenId> tokens) {
    auto request = archive.begin(key, {});
    if (!request) { return false; }
    const infernix::runtime::speculative::NgramSourceView output{tokens, infernix::runtime::speculative::NgramSourceKind::Tool};
    return archive.publish(std::move(request), std::span(&output, 1));
}

void pinned_entries_are_not_evicted_for_nothing() {
    using infernix::runtime::speculative::NgramSourceKind;
    const infernix::runtime::speculative::NgramArchiveLimits limits{1 << 20, 1 << 20, 4, 256};
    for (const bool pin : {true, false}) {
        infernix::runtime::speculative::NgramArchive archive(limits);
        for (TokenId i = 0; i < 64; ++i) {
            require(archive.publish(begin(archive, "small", text(32, 1000 + i * 100))), "small source publication");
        }
        std::shared_ptr<const infernix::runtime::speculative::NgramSnapshot> pinned;
        if (pin) {
            auto request = archive.begin("small", {});
            pinned       = request->snapshot();
            require(archive.publish(std::move(request)), "pin publication");
        }
        std::vector<TokenId> big = text(16384, 500000);
        for (int turn = 0; turn < 4; ++turn) {
            big[0] = static_cast<TokenId>(900000 + turn);
            (void)commit_source(archive, "big", big);
            require(archive.bytes() <= limits.total_bytes, "the archive escaped its bound");
        }
        const std::size_t small = retained_count(archive, "small");
        if (pin) {
            require(small == 64, "entries a pinned snapshot keeps alive were evicted for no room");
            require(retained_count(archive, "big") >= 1, "the big session kept no source");
            // Released, the pin's entries free their sources and the next admission may evict them.
            pinned.reset();
            big[0] = 999999;
            require(archive.publish(begin(archive, "big", big)), "a publication after the pin's release");
            require(archive.bytes() <= limits.total_bytes, "the archive escaped its bound after the release");
        } else {
            require(small < 64, "the unpinned control kept every entry under pressure");
        }
    }
    // An admission no eviction can satisfy erases nothing: every entry pinned, a source larger than what is left.
    infernix::runtime::speculative::NgramArchive archive(limits);
    for (TokenId i = 0; i < 32; ++i) {
        require(archive.publish(begin(archive, "small", text(32, 1000 + i * 100))), "small source publication");
    }
    require(archive.publish(begin(archive, "big", text(16384, 500000))), "big source publication");
    auto small_request = archive.begin("small", {});
    const auto small_pin = small_request->snapshot();
    require(archive.publish(std::move(small_request)), "small pin publication");
    auto big_request = archive.begin("big", {});
    const auto big_pin = big_request->snapshot();
    require(archive.publish(std::move(big_request)), "big pin publication");
    for (int turn = 0; turn < 3; ++turn) {
        std::vector<TokenId> bigger = text(32768, 2000000 + static_cast<TokenId>(turn) * 100000);
        (void)commit_source(archive, "big", bigger);
    }
    require(retained_count(archive, "small") == 32, "a refused admission erased pinned entries");
    require(copied(*big_pin, text(16384, 500000)), "the pinned snapshot lost its source");

    // A source a fork shares with its parent is freed by evicting both entries: an admission that needs its room
    // succeeds (each entry alone frees only its ownership charge).
    infernix::runtime::speculative::NgramArchive shared(limits);
    require(shared.publish(begin(shared, "parent", text(16384, 500000))), "parent publication");
    auto fork = shared.begin("fork", {}, {}, "parent", 1);
    require(fork != nullptr, "fork bind");
    require(shared.publish(std::move(fork)), "fork publication");
    require(shared.publish(begin(shared, "other", text(16384, 3000000))), "other publication");
    std::vector<TokenId> third = text(16384, 4000000);
    require(shared.publish(begin(shared, "other", third)), "third source publication");
    third[0] = 1;
    require(shared.publish(begin(shared, "other", third)), "fourth source publication");
    auto other = shared.begin("other", {});
    require(other && copied(*other->snapshot(), third), "an admission the shared source's room allowed was refused");
    require(shared.bytes() <= limits.total_bytes, "the fork case escaped its bound");
}

void cursor_handoff() {
    infernix::runtime::speculative::NgramArchive archive;
    for (std::uint32_t available = 0; available <= 65; ++available) {
        const auto source = text(64 + available, 1000);
        archive.clear("cursor");
        require(archive.publish(begin(archive, "cursor", source)), "cursor source publication");
        auto request        = archive.begin("cursor", {});
        const auto snapshot = request->snapshot();
        const auto start    = snapshot->propose(std::span(source).first(32), 1);
        require(!start.tokens.empty(), "cursor seed missing");
        const auto history = std::span(source).first(64);
        for (std::uint32_t maximum = 1; maximum <= 63; ++maximum) {
            for (const std::uint32_t neural : {1U, 3U, 5U, 7U, 15U}) {
                auto indexed = snapshot->propose(history, maximum + 2);
                auto cursor  = snapshot->continue_copy(start.source, 64, history, maximum + 2);
                indexed = infernix::runtime::speculative::NgramProposer::finish_round(std::move(indexed), maximum, neural);
                cursor  = infernix::runtime::speculative::NgramProposer::finish_round(std::move(cursor), maximum, neural);
                require(indexed.tokens == cursor.tokens, "cursor bypassed source-ending handoff");
                if (!cursor.tokens.empty()) {
                    require(cursor.tokens.size() <= maximum && cursor.tokens.size() + 1 < available,
                            "cursor used source-ending bonus");
                }
            }
        }
        auto correction = std::vector<TokenId>(history.begin(), history.end());
        correction.back() += 10000;
        require(snapshot->continue_copy(start.source, 64, correction, 63).tokens.empty(),
                "cursor ignored committed correction token");
        require(snapshot->continue_copy(start.source + 9999, 64, history, 63).tokens.empty(),
                "unknown cursor source accepted");
        archive.clear("cursor");
        require(snapshot->continue_copy(start.source, 64, history, 63).tokens.empty(),
                "clear did not revoke cursor");
    }
}

void randomized_sources() {
    infernix::runtime::speculative::NgramArchive archive;
    std::mt19937 random(91326);
    std::vector<std::vector<TokenId>> sources(24, std::vector<TokenId>(2048));
    for (auto& source : sources) {
        for (auto& token : source) { token = 100 + random() % 200000; }
        require(archive.publish(begin(archive, "oracle", source)), "random corpus publication");
    }
    auto request       = archive.begin("oracle", {});
    std::size_t checks = 0;
    for (const auto& source : sources) {
        for (std::size_t offset = 64; offset < 1984; offset += 13) {
            const auto match =
                request->snapshot()->propose(std::span(source).subspan(offset - 64, 64), 63);
            // Bucket collisions may reduce recall, never invent a continuation.
            if (match.tokens.empty()) { continue; }
            require(match.matched == 64 &&
                        match.tokens == std::vector<TokenId>(source.begin() + offset,
                                                             source.begin() + offset + 63),
                    "indexed proposal disagrees with exact source oracle");
            ++checks;
        }
    }
    require(checks > 3000, "unexpectedly low lookup coverage");
    std::cout << "archive exact-source checks=" << checks << '\n';
}

} // namespace

// RX-36: a pinned snapshot's charge covers what the view allocates (its copied entries and its lookup probes): bind an
// empty request over N published sources, keep its snapshot, drop the request, and compare the live bytes it left
// with the growth of archive.bytes(). Single-threaded, so the global live count is the view's alone.
void snapshot_charge_covers_its_allocations() {
    for (const std::uint32_t n : {16U, 128U, 1024U}) {
        NgramArchive archive(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 1024});
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto source = text(32, static_cast<TokenId>(1000 + 64 * i));
            require(archive.publish(begin(archive, "s", source)), "seed publication");
        }
        const long long live_before    = g_live_bytes.load();
        const std::size_t charge_before = archive.bytes();
        auto request = archive.begin("s", {});
        require(request != nullptr, "the bind was refused");
        auto snapshot = request->snapshot();
        request.reset();
        const long long live      = g_live_bytes.load() - live_before;
        const long long charged   = static_cast<long long>(archive.bytes()) - static_cast<long long>(charge_before);
        if (charged < live) {
            std::cerr << "sources " << n << ": the snapshot holds " << live << " bytes, charged " << charged << "\n";
        }
        require(charged >= live, "a pinned snapshot holds more bytes than it is charged");
        snapshot.reset();
        require(archive.bytes() == charge_before, "the released snapshot left a charge");
    }
}

// RX-37: a fork that fails at any allocation, or whose bound request is dropped before its publication, leaves the
// destination as if it had never been asked for: the identical fork then binds with all the parent's sources, a second
// bind of the key is refused while it is active, and only its publication advertises a generation.
void failed_fork_is_retryable() {
    NgramArchive archive(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
    std::vector<std::vector<TokenId>> sources;
    std::vector<NgramSourceView> views;
    for (int i = 0; i < 16; ++i) { sources.push_back(text(32, static_cast<TokenId>(1000 + 64 * i))); }
    for (const auto& source : sources) { views.push_back({source, NgramSourceKind::Tool}); }
    require(archive.publish(archive.begin("parent", views)), "parent publication");
    const std::uint64_t parent = archive.stats("parent").generation;
    bool bound = false;
    for (long long fail = 0; fail < 1000 && !bound; ++fail) {
        g_fail_after = fail;
        auto attempt = archive.begin("child", {}, {}, "parent", parent);
        g_fail_after = -1;
        bound        = attempt != nullptr; // the fault came after the bind's last allocation: drop it unpublished
        attempt.reset();
        require(archive.stats("child").generation == 0, "an unpublished fork advertised a generation");
        auto retry = archive.begin("child", {}, {}, "parent", parent);
        if (!retry) { std::cerr << "fault at allocation " << fail << "\n"; }
        require(retry != nullptr, "a failed or dropped fork blocked its retry");
        require(archive.stats("child").sources == sources.size(), "the retried fork lost inherited sources");
        require(!archive.begin("child", {}, {}, "parent", parent) && !archive.begin("child", {}),
                "a second bind of an active key was not refused");
        require(archive.publish(std::move(retry)) && archive.stats("child").generation > parent,
                "the retried fork's publication did not advertise a generation");
        require(!archive.begin("child", {}, {}, "parent", parent), "a fork merged into a published destination");
        archive.clear("child");
    }
    require(bound, "no fault position let the fork bind");
}

// RX-299: at the session limit a fork's destination never evicts the fork's own ancestor. With another inactive
// session it evicts that one, and a fork cancelled before its publication can be retried; with none, the fork is
// refused and the ancestor is untouched.
void fork_at_session_limit_keeps_its_ancestor() {
    const std::vector<TokenId> source = text(64, 5000);
    {
        NgramArchive archive(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 2, 64});
        require(archive.publish(begin(archive, "parent", source)), "parent publication");
        require(archive.publish(begin(archive, "other", text(64, 9000))), "other publication");
        const auto parent = archive.stats("parent");
        auto fork         = archive.begin("child", {}, {}, "parent", parent.generation);
        require(fork != nullptr, "a fork at the session limit was refused with an inactive non-ancestor to evict");
        fork.reset(); // cancelled before its publication
        require(archive.stats("parent").generation == parent.generation &&
                    archive.stats("parent").sources == parent.sources,
                "a fork at the session limit evicted its own ancestor");
        auto retry = archive.begin("child", {}, {}, "parent", parent.generation);
        require(retry != nullptr && archive.publish(std::move(retry)), "a cancelled fork could not be retried");
    }
    {
        NgramArchive archive(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 2, 64});
        require(archive.publish(begin(archive, "parent", source)), "parent publication");
        auto active       = begin(archive, "busy", text(64, 9000)); // active: it may not be evicted
        const auto parent = archive.stats("parent");
        require(archive.begin("child", {}, {}, "parent", parent.generation) == nullptr,
                "a fork whose only possible victim is its ancestor was bound");
        require(archive.stats("parent").generation == parent.generation &&
                    archive.stats("parent").sources == parent.sources,
                "a refused fork evicted its ancestor");
        require(archive.publish(std::move(active)), "the active session's publication");
    }
}

// RX-300: a staging reservation the Engine's budget cannot take, even after eviction, erases nothing, so a request
// bound and then cancelled leaves its session's committed sources as they were. Here a fork's entries and a pinned
// snapshot of it hold the session's sources, so erasing the session's own entries frees its budget but not the
// Engine's.
void impossible_reservation_keeps_committed_sources() {
    const std::vector<TokenId> first = text(16384, 100000), second = text(16384, 200000), third = text(16384, 300000);
    std::size_t base = 0, per = 0;
    {
        NgramArchive probe(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
        require(probe.publish(begin(probe, "a", first)), "probe publication");
        const std::size_t one = probe.bytes();
        require(probe.publish(begin(probe, "a", second)), "second probe publication");
        per  = probe.bytes() - one;
        base = one - per;
    }
    const std::size_t session = base + 2 * per + per / 2;
    NgramArchive archive(NgramArchiveLimits{session, session + base + per / 4, 4, 64});
    // Separate statements: a publish argument's request lives to the end of its full expression on some ABIs.
    require(archive.publish(begin(archive, "a", first)), "the first publication");
    require(archive.publish(begin(archive, "a", second)),
            "the session's publications");
    require(archive.stats("a").sources == 2, "the session did not keep both sources");
    auto fork = archive.begin("b", {}, {}, "a", archive.stats("a").generation);
    require(fork != nullptr && archive.publish(std::move(fork)), "the fork's publication");
    auto pin_request = archive.begin("b", {});
    require(pin_request != nullptr, "the pin's bind");
    const auto pin = pin_request->snapshot();
    require(archive.publish(std::move(pin_request)), "the pin's publication");
    auto request = begin(archive, "a", third);
    request.reset(); // cancelled before its publication
    require(archive.stats("a").sources == 2, "an impossible staging reservation erased the session's committed sources");
    require(copied(*pin, first) && copied(*pin, second), "the pinned snapshot lost a source");
}

// RX-407: staging a request's input never erases committed sources, so a turn cancelled after its bind leaves the
// session's generation, its sources and what they propose as they were. The session budget here holds two sources and
// the request's bookkeeping but not a third source.
void cancelled_turn_keeps_committed_sources() {
    const std::vector<TokenId> first = text(16384, 100000), second = text(16384, 200000), third = text(16384, 300000);
    std::size_t base = 0, per = 0;
    {
        NgramArchive probe(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
        require(probe.publish(begin(probe, "a", first)), "probe publication");
        const std::size_t one = probe.bytes();
        require(probe.publish(begin(probe, "a", second)), "second probe publication");
        per  = probe.bytes() - one;
        base = one - per;
    }
    NgramArchive archive(NgramArchiveLimits{base + 2 * per + per / 2, 512ULL << 20, 4, 64});
    // Separate statements: a publish argument's request lives to the end of its full expression on some ABIs.
    require(archive.publish(begin(archive, "a", first)), "the first publication");
    require(archive.publish(begin(archive, "a", second)),
            "the session's publications");
    const auto committed = archive.stats("a");
    require(committed.sources == 2, "the session did not keep both sources");
    auto request = begin(archive, "a", third);
    require(request != nullptr && request->snapshot()->source_count() == 2, "the second turn's bind");
    require(archive.stats("a").sources == 2, "binding a turn evicted a committed source");
    request.reset(); // cancelled before its publication
    const auto after = archive.stats("a");
    require(after.generation == committed.generation && after.sources == 2,
            "a cancelled turn removed a committed source");
    auto resumed = archive.begin("a", {});
    require(resumed && copied(*resumed->snapshot(), first) && copied(*resumed->snapshot(), second),
            "the original generation no longer proposes from its original tokens");
    require(archive.publish(std::move(resumed)), "the resumed turn's publication");

    // The input the bind declined is retained when the turn publishes (older committed sources yield, as for output)
    // and the next turn proposes from it.
    auto turn = begin(archive, "a", third);
    require(turn != nullptr && archive.stats("a").sources == 2, "the committing turn's bind");
    require(archive.publish(std::move(turn)), "the committing turn's publication");
    require(archive.stats("a").sources == 2, "the published turn exceeded the session's source room");
    auto next = archive.begin("a", {});
    require(next && copied(*next->snapshot(), third), "a declined input was not retained at publication");
}

// RX-453: binding a request to read (no input) reserves its request and view bookkeeping from free room only, so a
// bind the allowance cannot hold is declined and a bind dropped without publication leaves the committed source.
// The allowance is swept in 64-byte steps across the point where the committed source fills it, under a session cap
// and under an Engine cap; an allocation refusal at every failpoint likewise keeps the source.
void read_bind_keeps_committed_sources() {
    const std::vector<TokenId> first = text(16384, 100000);
    std::size_t used = 0;
    {
        NgramArchive probe(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
        require(probe.publish(begin(probe, "a", first)), "probe publication");
        used = probe.bytes();
    }
    for (const bool session_cap : {true, false}) {
        bool declined = false, bound = false;
        for (std::size_t allowance = 64; allowance <= used + 524288; allowance += 64) {
            std::unique_ptr<NgramArchive> owner;
            try {
                owner = std::make_unique<NgramArchive>(session_cap ? NgramArchiveLimits{allowance, 512ULL << 20, 4, 64}
                                                                   : NgramArchiveLimits{allowance, allowance, 4, 64});
            } catch (const std::invalid_argument&) { continue; } // an allowance below the archive's own base
            NgramArchive& archive = *owner;
            auto seed = begin(archive, "a", first);
            if (!seed || !archive.publish(std::move(seed)) || archive.stats("a").sources != 1) { continue; }
            const auto generation = archive.stats("a").generation;
            // Binds that only read: the session's own, a new session's, and one whose bookkeeping outgrows the
            // headroom a publication leaves free (declined under pressure). Each is dropped without publication.
            const std::vector<TokenId> boundaries(262144, 1);
            for (int kind = 0; kind < 3; ++kind) {
                auto reader = kind == 0   ? archive.begin("a", {})
                              : kind == 1 ? archive.begin("b", {})
                                          : archive.begin("a", {}, boundaries);
                if (kind == 0) {
                    require(reader != nullptr, "a publication left no room for the next read bind");
                    bound = true;
                }
                if (kind == 2 && !reader) { declined = true; }
                reader.reset();
                require(archive.stats("a").generation == generation && archive.stats("a").sources == 1,
                        "a read bind erased the committed source");
            }
            auto resumed = archive.begin("a", {});
            require(resumed && copied(*resumed->snapshot(), first), "the committed source no longer proposes");
        }
        require(declined && bound, "the allowance sweep did not cover a declined and an admitted bind");
    }
    for (long long fail = 0; fail < 64; ++fail) {
        NgramArchive archive(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
        require(archive.publish(begin(archive, "a", first)), "the committed publication");
        g_fail_after = fail;
        auto reader = archive.begin("a", {});
        g_fail_after = -1;
        reader.reset();
        require(archive.stats("a").sources == 1, "an allocation refusal erased the committed source");
    }
}

// RX-453: a fork inherits only into free room, so a fork dropped without publication (RX-37) has erased neither the
// parent's nor another session's committed source. The Engine's allowance is swept in 256-byte steps from where two
// sources fit; a fork bind is admitted with its inherited source where the room is free and without it where not.
void dropped_fork_keeps_committed_sources() {
    const std::vector<TokenId> first = text(16384, 100000), second = text(16384, 200000);
    std::size_t used = 0;
    {
        NgramArchive probe(NgramArchiveLimits{256ULL << 20, 512ULL << 20, 4, 64});
        require(probe.publish(begin(probe, "p", first)), "probe publication");
        used = probe.bytes();
    }
    bool inherited = false, declined = false;
    for (std::size_t allowance = used; allowance <= 2 * used + 524288; allowance += 256) {
        std::unique_ptr<NgramArchive> owner;
        try {
            owner = std::make_unique<NgramArchive>(NgramArchiveLimits{allowance, allowance, 4, 64});
        } catch (const std::invalid_argument&) { continue; }
        NgramArchive& archive = *owner;
        auto seed = begin(archive, "p", first);
        if (!seed || !archive.publish(std::move(seed)) || archive.stats("p").sources != 1) { continue; }
        seed = begin(archive, "o", second);
        if (!seed || !archive.publish(std::move(seed)) || archive.stats("o").sources != 1 ||
            archive.stats("p").sources != 1) {
            continue;
        }
        const auto parent = archive.stats("p"), other = archive.stats("o");
        auto fork = archive.begin("f", {}, {}, "p", parent.generation);
        if (fork) { (fork->snapshot()->source_count() == 1 ? inherited : declined) = true; }
        fork.reset(); // dropped without publication
        require(archive.stats("p").sources == 1 && archive.stats("p").generation == parent.generation,
                "a dropped fork erased the parent's committed source");
        require(archive.stats("o").sources == 1 && archive.stats("o").generation == other.generation,
                "a dropped fork erased another session's committed source");
        auto resumed = archive.begin("o", {});
        require(resumed && copied(*resumed->snapshot(), second), "the other session no longer proposes");
    }
    require(inherited && declined, "the sweep did not cover an inheriting and a declining fork");
}

// RX-408: at the session limit the least recently used inactive session leaves only when its replacement is bound.
// A replacement refused for its request bookkeeping (a session allowance it cannot meet) or by an allocation failure
// leaves the old session, its generation and (pinned or not) its view; a bound replacement revokes the old one.
void refused_replacement_keeps_the_old_session() {
    const std::vector<TokenId> source = text(64, 7000);
    const NgramArchiveLimits limits{24 * 1024, 64ULL << 20, 1, 64};
    const auto old_session = [&](NgramArchive& archive, bool pinned) {
        auto request = begin(archive, "old", source);
        require(request != nullptr, "the old session's bind");
        require(archive.publish(std::move(request)), "the old session's publication");
        require(archive.stats("old").sources == 1, "the old session did not retain its source");
        std::shared_ptr<const NgramSnapshot> view;
        if (pinned) {
            auto reader = archive.begin("old", {});
            require(reader && reader->snapshot()->source_count() == 1, "the old session's view");
            view = reader->snapshot();
        }
        return view;
    };
    for (const bool pinned : {false, true}) {
        {
            NgramArchive archive(limits);
            const auto view = old_session(archive, pinned);
            const auto generation = archive.stats("old").generation;
            const std::vector<TokenId> boundaries(262144, 1); // the request's bookkeeping alone exceeds the allowance
            require(archive.begin("new", {}, boundaries) == nullptr, "an oversized replacement was admitted");
            require(archive.stats("old").generation == generation && archive.stats("old").sources == 1,
                    "a refused replacement lost the old session");
            require(!pinned || (view->valid() && view->source_count() == 1), "a refused replacement revoked the view");
            auto resumed = archive.begin("old", {});
            require(resumed && resumed->snapshot()->source_count() == 1, "the old session did not resume");
        }
        bool refused = false, bound = false;
        for (long long fail = 0; fail < 1000 && !bound; ++fail) {
            NgramArchive archive(limits);
            const auto view = old_session(archive, pinned);
            const auto generation = archive.stats("old").generation;
            g_fail_after = fail;
            auto attempt = archive.begin("new", {});
            g_fail_after = -1;
            if (attempt == nullptr) {
                refused = true;
                if (archive.stats("old").generation != generation || archive.stats("old").sources != 1 ||
                    (pinned && !view->valid())) {
                    std::cerr << "fault at allocation " << fail << "\n";
                    require(false, "an allocation failure lost the old session");
                }
            } else {
                bound = true;
                require(archive.stats("old").sources == 0 && (!pinned || !view->valid()),
                        "a bound replacement left the old session");
            }
        }
        require(refused && bound, "the allocation failpoints did not cover refusal and success");
    }
}

// The victim is still the least recently used inactive session, and a replacement that binds revokes exactly it.
void bound_replacement_revokes_the_lru_session() {
    NgramArchive archive(NgramArchiveLimits{64ULL << 20, 256ULL << 20, 2, 64});
    const std::vector<TokenId> a = text(256, 1000), b = text(256, 5000);
    require(archive.publish(begin(archive, "a", a)), "a's publication");
    require(archive.publish(begin(archive, "b", b)), "b's publication");
    auto read_b = archive.begin("b", {});
    const auto pin_b = read_b->snapshot();
    require(archive.publish(std::move(read_b)), "b's resumed publication");
    auto read_a = archive.begin("a", {}); // a is now the more recent
    const auto pin_a = read_a->snapshot();
    require(archive.publish(std::move(read_a)), "a's resumed publication");
    auto replacement = archive.begin("c", {});
    require(replacement != nullptr, "the replacement was refused");
    require(!pin_b->valid() && archive.stats("b").sources == 0, "the least recently used session was not revoked");
    require(pin_a->valid() && archive.stats("a").sources == 1, "a more recent session was revoked");
    require(archive.publish(std::move(replacement)), "the replacement's publication");
}

int main() {
    try {
        cancelled_turn_keeps_committed_sources();
        read_bind_keeps_committed_sources();
        dropped_fork_keeps_committed_sources();
        refused_replacement_keeps_the_old_session();
        bound_replacement_revokes_the_lru_session();
        snapshot_charge_covers_its_allocations();
        failed_fork_is_retryable();
        fork_at_session_limit_keeps_its_ancestor();
        impossible_reservation_keeps_committed_sources();
        lifecycle();
        compaction_and_dedup();
        owner_lifetime();
        snapshot_readers();
        overlapping_clear();
        maximal_live_match();
        token_boundaries();
        pressure();
        pinned_entries_are_not_evicted_for_nothing();
        cursor_handoff();
        randomized_sources();
        std::cout << "ngram archive lifecycle, compaction, bounds and lookup passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
