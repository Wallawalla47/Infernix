#include "runtime/speculative/ngram.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace infernix::runtime::speculative {
namespace {

constexpr std::size_t allocation_overhead = 128;
constexpr std::size_t chunk_tokens        = 16'384;
constexpr std::size_t chunk_overlap       = 256;
constexpr std::array<std::uint32_t, 3> widths{16, 8, 4};

struct Budget {
    explicit Budget(std::size_t capacity) : capacity(capacity) {}

    std::size_t capacity;
    std::atomic<std::size_t> used{0};
};

// Charges follow shared ownership, including evicted sources still pinned by a
// request or fork. Local charges count a shared source once per owning session.
struct Charge {
    std::shared_ptr<Budget> global, local;
    std::size_t physical = 0, logical = 0;

    Charge() = default;

    Charge(Charge&& other) noexcept
        : global(std::move(other.global)), local(std::move(other.local)),
          physical(std::exchange(other.physical, 0)), logical(std::exchange(other.logical, 0)) {}

    Charge& operator=(Charge&&) = delete;

    ~Charge() {
        if (global) { global->used.fetch_sub(physical); }
        if (local) { local->used.fetch_sub(logical); }
    }

    static bool fits(const std::shared_ptr<Budget>& budget, std::size_t bytes) {
        if (!budget) { return true; }
        const auto used = budget->used.load();
        return used <= budget->capacity && bytes <= budget->capacity - used;
    }

    static std::optional<Charge> acquire(std::shared_ptr<Budget> global,
                                         std::shared_ptr<Budget> local, std::size_t physical,
                                         std::size_t logical) {
        if (!fits(global, physical) || !fits(local, logical)) { return std::nullopt; }
        Charge out;
        out.global   = std::move(global);
        out.local    = std::move(local);
        out.physical = physical;
        out.logical  = logical;
        if (out.global) { out.global->used.fetch_add(physical); }
        if (out.local) { out.local->used.fetch_add(logical); }
        return out;
    }
};

std::uint64_t hash(std::span<const TokenId> tokens, std::uint64_t salt) {
    std::uint64_t value = 1469598103934665603ULL ^ salt;
    for (const auto token : tokens) {
        value = (value ^ static_cast<std::uint32_t>(token)) * 1099511628211ULL;
    }
    // The index masks low bits; avalanche patterned token sequences before doing so.
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

void prefetch(const void* address) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address);
#else
    (void)address;
#endif
}

bool better(const NgramMatch& candidate, const NgramMatch& current) {
    return candidate.matched > current.matched || (candidate.matched == current.matched &&
                                                   candidate.tokens.size() > current.tokens.size());
}

struct Source {
    Charge charge;
    std::uint64_t id, digest;
    std::size_t size, buckets;
    std::unique_ptr<TokenId[]> tokens;
    std::unique_ptr<std::uint32_t[]> heads, next;
    std::unique_ptr<std::uint64_t[]> filter;

    static std::size_t filter_words(std::size_t size) {
        return std::bit_ceil(std::max<std::size_t>(1, size / 8));
    }

    static std::uint64_t filter_mask(std::uint64_t key) {
        return (1ULL << ((key >> 12) & 63)) | (1ULL << ((key >> 18) & 63)) |
               (1ULL << ((key >> 24) & 63)) | (1ULL << ((key >> 30) & 63));
    }

    static std::size_t bucket_count(std::size_t size) {
        return std::bit_ceil(std::max<std::size_t>(16, size / 2));
    }

    static std::size_t bytes(std::size_t size) {
        return sizeof(Source) + size * (sizeof(TokenId) + 3 * sizeof(std::uint32_t)) +
               bucket_count(size) * sizeof(std::uint32_t) +
               filter_words(size) * sizeof(std::uint64_t) + 5 * allocation_overhead;
    }

    Source(Charge charge, std::uint64_t id, std::span<const TokenId> input)
        : charge(std::move(charge)), id(id), digest(hash(input, input.size())), size(input.size()),
          buckets(bucket_count(size)), tokens(std::make_unique<TokenId[]>(size)),
          heads(std::make_unique<std::uint32_t[]>(buckets)),
          next(std::make_unique<std::uint32_t[]>(3 * size)),
          filter(std::make_unique<std::uint64_t[]>(filter_words(size))) {
        std::copy(input.begin(), input.end(), tokens.get());
        for (std::uint32_t end = 4; end <= size; ++end) {
            for (std::uint32_t w = 0; w < widths.size(); ++w) {
                const auto n = widths[w];
                if (end < n) { continue; }
                const auto key = hash(input.subspan(end - n, n), n);
                if (n == 8) { filter[key & (filter_words(size) - 1)] |= filter_mask(key); }
                auto& head      = heads[key & (buckets - 1)];
                const auto slot = 3 * (end - 1) + w;
                next[slot]      = head;
                head            = slot + 1;
            }
        }
    }

    NgramMatch propose(std::span<const TokenId> history, std::uint32_t maximum,
                       std::uint32_t minimum_match,
                       const std::array<std::uint64_t, 3>& hashes) const {
        NgramMatch best;
        // Any >=8-token exact match must contain this suffix. A blocked Bloom
        // lookup saves random index reads on misses; positive hits still compare tokens.
        if (minimum_match >= 8) {
            const auto mask = filter_mask(hashes[1]);
            if ((filter[hashes[1] & (filter_words(size) - 1)] & mask) != mask) { return best; }
        }
        const std::span<const TokenId> data(tokens.get(), size);
        for (std::uint32_t w = 0; w < widths.size(); ++w) {
            const auto n = widths[w];
            if (history.size() < n) { continue; }
            const auto tail      = history.last(n);
            auto entry           = heads[hashes[w] & (buckets - 1)];
            std::uint32_t probes = 0, candidates = 0;
            while (entry && probes++ < 64 && candidates < 4) {
                const auto slot         = entry - 1;
                entry                   = next[slot];
                const std::uint32_t end = slot / 3 + 1;
                if (slot % 3 != w || end < n || end >= size ||
                    !std::equal(tail.begin(), tail.end(), tokens.get() + end - n)) {
                    continue;
                }
                ++candidates;
                std::uint32_t matched = n;
                while (matched < history.size() && matched < end &&
                       tokens[end - matched - 1] == history[history.size() - matched - 1]) {
                    ++matched;
                }
                if (matched < minimum_match || matched < best.matched) { continue; }
                const auto draft = data.subspan(end, std::min<std::size_t>(maximum, size - end));
                if (matched > best.matched || draft.size() > best.tokens.size()) {
                    best = {{draft.begin(), draft.end()}, matched, id, end};
                }
            }
        }
        return best;
    }
};

struct Entry {
    std::shared_ptr<const Source> source;
    std::shared_ptr<const Charge> ownership;
    std::uint64_t seen   = 0;
    NgramSourceKind kind = NgramSourceKind::Text;
};

struct Session {
    Charge charge;
    std::shared_ptr<Budget> budget;
    std::array<char, 256> key{};
    std::size_t key_size = 0;
    std::vector<Entry> entries;
    std::atomic<std::uint64_t> epoch{1};
    std::uint64_t generation = 0, seen = 0;
    // Cleared by a Request released on a client thread, read by the Engine worker.
    std::atomic<bool> active{false};

    Session(Charge charge, std::shared_ptr<Budget> budget, std::string_view name,
            std::size_t capacity)
        : charge(std::move(charge)), budget(std::move(budget)), key_size(name.size()) {
        std::copy(name.begin(), name.end(), key.begin());
        entries.reserve(capacity);
    }

    bool named(std::string_view name) const {
        return std::string_view(key.data(), key_size) == name;
    }
};

// Runs `undo` when the scope ends unless disarmed.
template <typename Undo> struct Rollback {
    Undo undo;
    bool armed = true;
    ~Rollback() {
        if (armed) { undo(); }
    }
};

auto weakest(std::vector<Entry>& entries) {
    return std::min_element(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        if (a.kind != b.kind) { return a.kind < b.kind; }
        return a.seen < b.seen;
    });
}

// What erasing `entry` from its session releases (RX-39). A snapshot or a staged refresh holding a copy of the entry
// keeps its ownership charge and its source; another session's entry (a fork's) keeps the source. Erasing an entry
// that releases nothing loses retention and frees no room, so eviction passes over it. use_count may lag a reader's
// release on another thread: such an entry is passed over once more and is eligible at the next eviction.
std::size_t local_yield(const Entry& entry) noexcept {
    return entry.ownership.use_count() == 1 ? entry.ownership->logical : 0;
}

std::size_t global_yield(const Entry& entry) noexcept {
    std::size_t bytes = entry.ownership.use_count() == 1 ? entry.ownership->physical : 0;
    if (entry.source.use_count() == 1) { bytes += entry.source->charge.physical; }
    return bytes;
}

// The weakest entry of `entries` (kind, then age) whose erasure releases bytes by `yield` and whose kind is at most
// `priority`, or end().
template <typename Yield>
auto weakest_yielding(std::vector<Entry>& entries, NgramSourceKind priority, Yield yield) {
    auto best = entries.end();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->kind > priority || yield(*it) == 0) { continue; }
        if (best == entries.end() || it->kind < best->kind || (it->kind == best->kind && it->seen < best->seen)) {
            best = it;
        }
    }
    return best;
}

// Whether releasing `releasable` bytes of `budget` makes room for `bytes`.
bool fits_after(const std::shared_ptr<Budget>& budget, std::size_t releasable, std::size_t bytes) {
    const std::size_t used  = budget->used.load();
    const std::size_t after = used > releasable ? used - releasable : 0;
    return after <= budget->capacity && bytes <= budget->capacity - after;
}

// What erasing every entry of `session` eligible under `priority` releases of its own budget.
std::size_t local_releasable(const Session& session, NgramSourceKind priority) {
    std::size_t bytes = 0;
    for (const Entry& entry : session.entries) {
        if (entry.kind <= priority) { bytes += local_yield(entry); }
    }
    return bytes;
}

// What erasing every entry of `sessions` eligible under `priority` releases of the Engine's budget: each unshared
// ownership charge, and each source whose every reference is such an entry (a fork's and its parent's entries free
// a shared source together; a snapshot's or a higher kind's reference keeps it).
template <typename Sessions>
std::size_t global_releasable(const Sessions& sessions, NgramSourceKind priority) {
    std::size_t bytes = 0;
    std::unordered_map<const Source*, std::pair<long, long>> holders; // eligible references, use_count
    for (const auto& session : sessions) {
        for (const Entry& entry : session->entries) {
            if (entry.kind > priority) { continue; }
            if (entry.ownership.use_count() == 1) { bytes += entry.ownership->physical; }
            auto& [eligible, uses] = holders[entry.source.get()];
            ++eligible;
            uses = entry.source.use_count();
        }
    }
    for (const auto& [source, count] : holders) {
        if (count.first == count.second) { bytes += source->charge.physical; }
    }
    return bytes;
}

} // namespace

struct NgramSnapshot::Impl {
    // What a lookup reads of each source before touching it, kept contiguous: most sources miss
    // on their 8-gram filter, so a round costs one filter word per source, not a source object.
    struct Probe {
        const Source* source;
        const std::uint64_t* filter;
        std::uint64_t filter_mask;
        std::uint64_t id;
        NgramSourceKind kind;
    };

    Charge charge;
    std::shared_ptr<Session> session;
    std::uint64_t epoch, generation;
    std::vector<Entry> entries;
    std::vector<Probe> probes;

    Impl(Charge charge, std::shared_ptr<Session> session)
        : charge(std::move(charge)), session(std::move(session)), epoch(this->session->epoch),
          generation(this->session->generation), entries(this->session->entries) {
        probes.reserve(entries.size());
        for (const Entry& entry : entries) {
            const Source& source = *entry.source;
            probes.push_back({&source, source.filter.get(), Source::filter_words(source.size) - 1,
                              source.id, entry.kind});
        }
    }
};

NgramSnapshot::NgramSnapshot(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

NgramSnapshot::~NgramSnapshot() = default;

bool NgramSnapshot::valid() const noexcept { return impl_->session->epoch == impl_->epoch; }

std::size_t NgramSnapshot::source_count() const noexcept {
    return valid() ? impl_->entries.size() : 0;
}

std::uint64_t NgramSnapshot::generation() const noexcept { return impl_->generation; }

std::size_t NgramSnapshot::session_bytes() const noexcept { return impl_->session->budget->used; }

NgramMatch NgramSnapshot::continue_copy(std::uint64_t source_id, std::uint32_t offset,
                                        std::span<const TokenId> history, std::uint32_t maximum,
                                        std::uint32_t minimum_match) const {
    if (!valid() || maximum == 0) { return {}; }
    for (const Impl::Probe& probe : impl_->probes) {
        if (probe.id != source_id || offset >= probe.source->size) { continue; }
        const auto& source = *probe.source;
        const auto matched = std::min<std::size_t>(offset, history.size());
        if (matched < minimum_match || !std::equal(history.end() - matched, history.end(),
                                                   source.tokens.get() + offset - matched)) {
            return {};
        }
        const auto count = std::min<std::size_t>(maximum, source.size - offset);
        return {{source.tokens.get() + offset, source.tokens.get() + offset + count},
                static_cast<std::uint32_t>(matched),
                source.id,
                offset,
                probe.kind,
                true};
    }
    return {};
}

NgramMatch NgramSnapshot::propose(std::span<const TokenId> history, std::uint32_t maximum,
                                  std::uint32_t minimum_match) const {
    NgramMatch best;
    if (!valid() || maximum == 0 || history.size() < minimum_match) { return best; }
    std::array<std::uint64_t, 3> hashes{};
    for (std::size_t w = 0; w < widths.size(); ++w) {
        if (history.size() >= widths[w]) { hashes[w] = hash(history.last(widths[w]), widths[w]); }
    }
    // Any match of at least eight tokens contains the history's 8-gram suffix, so a source whose
    // filter lacks it is skipped from the probe array alone (the same test Source::propose makes);
    // filter words are fetched a few sources ahead because each lives in its own allocation.
    const bool filtered        = minimum_match >= 8;
    const std::uint64_t key    = hashes[1];
    const std::uint64_t needed = Source::filter_mask(key);
    const auto& probes         = impl_->probes;
    constexpr std::size_t kLookahead = 8;
    const auto word = [&](std::size_t index) {
        return probes[index].filter + (key & probes[index].filter_mask);
    };
    if (filtered) {
        for (std::size_t ahead = 0; ahead < std::min(kLookahead, probes.size()); ++ahead) {
            prefetch(word(probes.size() - 1 - ahead));
        }
    }
    // Most recently observed sources win otherwise equal matches, so the scan runs newest first
    // and stops once a match cannot be beaten: full history matched, full window drafted.
    for (std::size_t remaining = probes.size(); remaining != 0; --remaining) {
        const std::size_t index = remaining - 1;
        if (filtered) {
            if (index >= kLookahead) { prefetch(word(index - kLookahead)); }
            if ((*word(index) & needed) != needed) { continue; }
        }
        auto match = probes[index].source->propose(history, maximum, minimum_match, hashes);
        if (better(match, best)) {
            match.kind     = probes[index].kind;
            match.archived = true;
            best           = std::move(match);
            if (best.matched == history.size() && best.tokens.size() == maximum) { break; }
        }
    }
    return best;
}

struct NgramArchive::Request::Impl {
    Charge charge;
    std::shared_ptr<Session> session;
    std::uint64_t epoch;
    std::shared_ptr<const NgramSnapshot> snapshot;
    std::vector<Entry> staged;
    // Input chunks begin could not stage as sources without evicting; publication retries them.
    struct Held {
        std::optional<Charge> charge;
        std::vector<TokenId> tokens;
        NgramSourceKind kind;
    };
    std::vector<Held> held;
    std::vector<TokenId> boundaries;

    Impl(Charge charge, std::shared_ptr<Session> session, std::span<const TokenId> boundaries,
         std::size_t capacity)
        : charge(std::move(charge)), session(std::move(session)), epoch(this->session->epoch),
          boundaries(boundaries.begin(), boundaries.end()) {
        staged.reserve(capacity);
        std::sort(this->boundaries.begin(), this->boundaries.end());
    }

    ~Impl() {
        if (session->epoch == epoch) { session->active = false; }
    }
};

NgramArchive::Request::Request(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

NgramArchive::Request::~Request() = default;

std::shared_ptr<const NgramSnapshot> NgramArchive::Request::snapshot() const noexcept {
    return impl_->snapshot;
}

struct NgramArchive::Impl {
    NgramArchiveLimits limits;
    std::shared_ptr<Budget> budget;
    Charge charge;
    std::vector<std::shared_ptr<Session>> sessions;
    std::uint64_t clock = 0, next_source = 1, publication = 0;
    // Room every reservation but a bind's own leaves free (RX-453): a bind's session, request and view bookkeeping
    // (boundaries aside) for one session, and for every session the archive admits, so a full archive still admits a
    // read without erasing a committed source.
    std::size_t read_headroom_local = 0, read_headroom_global = 0;

    static std::size_t request_bytes(std::size_t sources) {
        return sizeof(Request) + sizeof(Request::Impl) + sources * sizeof(Entry) + 4 * allocation_overhead;
    }
    static std::size_t view_bytes(std::size_t entries) {
        return sizeof(NgramSnapshot) + sizeof(NgramSnapshot::Impl) +
               entries * (sizeof(Entry) + sizeof(NgramSnapshot::Impl::Probe)) + 5 * allocation_overhead;
    }
    static std::size_t session_bytes(std::size_t sources) {
        return sizeof(Session) + sizeof(Budget) + sources * sizeof(Entry) + 4 * allocation_overhead;
    }

    explicit Impl(NgramArchiveLimits limits)
        : limits(limits), budget(std::make_shared<Budget>(limits.total_bytes)) {
        if (!limits.sessions || !limits.sources || limits.sources > 65'536 ||
            limits.sessions > 1024 || limits.session_bytes > limits.total_bytes) {
            throw std::invalid_argument("invalid ngram archive bounds");
        }
        const auto base = sizeof(Impl) + sizeof(Budget) + (limits.sessions + 1) * sizeof(sessions[0]) +
                          kNgramRequestSourceCapacity * sizeof(NgramSourceView) +
                          3 * allocation_overhead;
        auto reserved = Charge::acquire(budget, {}, base, 0);
        if (!reserved) { throw std::invalid_argument("ngram archive budget is too small"); }
        // Charge is move-only so allocation accounting cannot be duplicated.
        charge.global   = std::move(reserved->global);
        charge.physical = std::exchange(reserved->physical, 0);
        sessions.reserve(limits.sessions + 1);
        read_headroom_local  = request_bytes(limits.sources) + view_bytes(limits.sources) +
                              limits.sources * sizeof(Entry) + allocation_overhead; // a fork's reference copy
        read_headroom_global =
            limits.sessions * (session_bytes(limits.sources) + read_headroom_local);
    }

    std::shared_ptr<Session> find(std::string_view key) const {
        for (const auto& session : sessions) {
            if (session->named(key)) { return session; }
        }
        return {};
    }

    // Makes room for `physical` bytes of the Engine's budget and `logical` of `owner`'s by erasing the weakest
    // entries (kind, then age; the owner's own for its budget, the least recently used session's for the Engine's) of
    // at most `priority`, passing over entries whose erasure releases nothing (RX-39). Erases nothing and returns
    // false when even every eligible entry would not make the room: both budgets are judged before the first erasure,
    // so a reservation the Engine's budget cannot take leaves the owner's committed sources alone (RX-300). The owner's
    // erasures count toward the Engine's room, which global_releasable already includes.
    // Without `evict` (optional staging for a request that may still be cancelled, RX-407; the bookkeeping of a bind
    // that only reads, RX-453) it only reports whether the room is free now: committed entries are erased only by a
    // reservation that commits. Every reservation but a bind's own leaves the read headroom free (`reserve`), so a full
    // archive can still admit a bind without erasing anything.
    bool room(const std::shared_ptr<Session>& owner, std::size_t physical, std::size_t logical,
              NgramSourceKind priority = NgramSourceKind::Tool, bool evict = true, bool reserve = true) {
        if (reserve) {
            physical += read_headroom_global;
            if (owner) { logical += read_headroom_local; }
        }
        if (!evict) { return (!owner || Charge::fits(owner->budget, logical)) && Charge::fits(budget, physical); }
        if (owner && !Charge::fits(owner->budget, logical) &&
            !fits_after(owner->budget, local_releasable(*owner, priority), logical)) {
            return false;
        }
        if (!Charge::fits(budget, physical) && !fits_after(budget, global_releasable(sessions, priority), physical)) {
            return false;
        }
        if (owner && !Charge::fits(owner->budget, logical)) {
            while (!Charge::fits(owner->budget, logical)) {
                const auto entry = weakest_yielding(owner->entries, priority, local_yield);
                if (entry == owner->entries.end()) { return false; }
                owner->entries.erase(entry);
            }
        }
        while (!Charge::fits(budget, physical)) {
            std::shared_ptr<Session> victim;
            for (const auto& session : sessions) {
                if (weakest_yielding(session->entries, priority, global_yield) == session->entries.end()) { continue; }
                if (!victim || session->seen < victim->seen) { victim = session; }
            }
            if (!victim) { return false; }
            victim->entries.erase(weakest_yielding(victim->entries, priority, global_yield));
        }
        return true;
    }

    // Removes a session as clear() does: its views and requests are revoked (the epoch) and its entries released.
    void drop(const std::shared_ptr<Session>& session) noexcept {
        const auto it = std::find(sessions.begin(), sessions.end(), session);
        if (it == sessions.end()) { return; }
        ++session->epoch;
        session->entries.clear();
        sessions.erase(it);
    }

    // A new session for `key`; at the session limit the least recently used inactive one is named in `victim`, never
    // `keep` (a fork's ancestor: evicting it would leave the fork nothing to retry against, RX-299). Null when none may
    // leave. The victim stays admitted and unrevoked: the caller drops it once the replacement is ready (RX-408), so a
    // refused replacement keeps it. The session list has one spare slot for the pair.
    std::shared_ptr<Session> create(std::string_view key, const std::shared_ptr<Session>& keep,
                                    std::shared_ptr<Session>& victim) {
        if (sessions.size() >= limits.sessions) {
            for (const auto& session : sessions) {
                if (!session->active && session != keep && (!victim || session->seen < victim->seen)) {
                    victim = session;
                }
            }
            if (!victim) { return {}; }
        }
        const auto bytes = session_bytes(limits.sources);
        if (bytes > limits.session_bytes || !room({}, bytes, 0, NgramSourceKind::Tool, false, false)) { return {}; }
        auto local    = std::make_shared<Budget>(limits.session_bytes);
        auto reserved = Charge::acquire(budget, local, bytes, bytes);
        if (!reserved) { return {}; }
        auto session =
            std::make_shared<Session>(std::move(*reserved), std::move(local), key, limits.sources);
        sessions.push_back(session);
        return session;
    }

    std::optional<Entry> own(const std::shared_ptr<Session>& session,
                             std::shared_ptr<const Source> source, NgramSourceKind kind, bool evict = true) {
        const auto bytes = Source::bytes(source->size) + allocation_overhead;
        if (!room(session, allocation_overhead, bytes, kind, evict)) { return std::nullopt; }
        auto reserved = Charge::acquire(budget, session->budget, allocation_overhead, bytes);
        if (!reserved) { return std::nullopt; }
        return Entry{std::move(source), std::make_shared<Charge>(std::move(*reserved)), ++clock,
                     kind};
    }

    // `evict` is false for a request's input at begin (it may be cancelled): a source that does not fit the free room
    // is not retained, and committed sources stay. Publication evicts as before (RX-407).
    void stage(Request::Impl& request, std::span<const TokenId> tokens, NgramSourceKind kind, bool evict) {
        if (tokens.size() < 4 || request.staged.size() == limits.sources) { return; }
        const auto digest = hash(tokens, tokens.size());
        auto find_source  = [&](std::vector<Entry>& entries) {
            return std::find_if(entries.begin(), entries.end(), [&](const Entry& entry) {
                return entry.source->digest == digest && entry.source->size == tokens.size() &&
                       std::equal(tokens.begin(), tokens.end(), entry.source->tokens.get());
            });
        };
        const auto pending = find_source(request.staged);
        if (pending != request.staged.end()) {
            pending->kind = std::max(pending->kind, kind);
            return;
        }
        const auto retained = find_source(request.session->entries);
        if (retained != request.session->entries.end()) {
            auto refreshed = *retained;
            refreshed.kind = std::max(refreshed.kind, kind);
            refreshed.seen = ++clock;
            request.staged.push_back(std::move(refreshed));
            return;
        }
        const auto bytes = Source::bytes(tokens.size());
        if (room(request.session, bytes + allocation_overhead, bytes + allocation_overhead, kind, evict)) {
            if (auto reserved = Charge::acquire(budget, {}, bytes, 0)) {
                auto source = std::make_shared<Source>(std::move(*reserved), next_source++, tokens);
                if (auto entry = own(request.session, std::move(source), kind, evict)) {
                    request.staged.push_back(std::move(*entry));
                    return;
                }
            }
        }
        if (!evict) { hold(request, tokens, kind); }
    }

    // Keeps a copy of an input chunk the free room could not take as a source, charged as plain tokens (about a fifth
    // of a source) and only if that fits without eviction: publication stages it again under its own eviction rules
    // (RX-407), a cancelled request releases it.
    void hold(Request::Impl& request, std::span<const TokenId> tokens, NgramSourceKind kind) {
        // A chunk already held (the same tool result repeated) is one source at publication: it keeps its slot and takes
        // the higher priority, so repeats do not fill the bounded slots a distinct chunk needs (RX-1355).
        for (auto& held : request.held) {
            if (held.tokens.size() == tokens.size() && std::equal(tokens.begin(), tokens.end(), held.tokens.begin())) {
                held.kind = std::max(held.kind, kind);
                return;
            }
        }
        if (request.staged.size() + request.held.size() >= limits.sources) { return; }
        const auto bytes = tokens.size_bytes() + allocation_overhead;
        if (!room(request.session, bytes, bytes, kind, false)) { return; }
        auto charge = Charge::acquire(budget, request.session->budget, bytes, bytes);
        if (!charge) { return; }
        request.held.push_back({std::move(charge), {tokens.begin(), tokens.end()}, kind});
    }

    void stage(Request::Impl& request, std::span<const NgramSourceView> sources, bool evict) {
        // Under pressure retain reusable tool/code before generated chatter.
        for (int priority = static_cast<int>(NgramSourceKind::Tool); priority >= 0; --priority) {
            for (const auto& source : sources) {
                if (static_cast<int>(source.kind) != priority) { continue; }
                std::size_t begin = 0;
                while (begin < source.tokens.size()) {
                    auto boundary = [&](TokenId token) {
                        return token < 0 || std::binary_search(request.boundaries.begin(),
                                                               request.boundaries.end(), token);
                    };
                    while (begin < source.tokens.size() && boundary(source.tokens[begin])) {
                        ++begin;
                    }
                    auto end = begin;
                    while (end < source.tokens.size() && !boundary(source.tokens[end])) { ++end; }
                    for (auto offset = begin; offset < end;) {
                        const auto count = std::min(chunk_tokens, end - offset);
                        stage(request, source.tokens.subspan(offset, count), source.kind, evict);
                        if (count == end - offset) { break; }
                        offset += count - chunk_overlap;
                    }
                    begin = end + (end < source.tokens.size());
                }
            }
        }
    }
};

NgramArchive::NgramArchive(NgramArchiveLimits limits) : impl_(std::make_unique<Impl>(limits)) {}

NgramArchive::~NgramArchive() {
    for (const auto& session : impl_->sessions) {
        ++session->epoch;
        session->entries.clear();
    }
}

std::unique_ptr<NgramArchive::Request> NgramArchive::begin(std::string_view key,
                                                           std::span<const NgramSourceView> input,
                                                           std::span<const TokenId> boundaries,
                                                           std::string_view parent,
                                                           std::uint64_t parent_generation) {
    if (key.empty() || key.size() > 256 || parent.size() > 256 || parent == key ||
        (parent.empty() != (parent_generation == 0))) {
        return {};
    }
    try {
        auto session = impl_->find(key);
        // Inheritance commits at publication (RX-37): a session no request has published (a fork that failed or was
        // dropped before its publication, or a plain bind dropped the same way) holds nothing committed, so it is
        // removed here, on the worker, and the key binds as new; its inherited references never outlive the fork.
        if (session && !session->active && session->generation == 0) {
            impl_->drop(session);
            session.reset();
        }
        if (session && (session->active || !parent.empty())) { return {}; }
        auto ancestor = impl_->find(parent);
        if (!parent.empty() && (!ancestor || ancestor->generation != parent_generation)) {
            return {};
        }
        const bool created = !session;
        std::shared_ptr<Session> victim; // the session a created one replaces at the session limit
        if (created) { session = impl_->create(key, ancestor, victim); }
        if (!session) { return {}; }
        // A session this call created leaves again unless the call returns its request: a failed bind (a refusal or
        // an allocation) leaves the key as it found it, so the same fork can be retried, and the victim untouched.
        Rollback undo{[&]() noexcept {
            if (created) { impl_->drop(session); }
        }};
        if (ancestor) {
            // A fixed copy of references is sufficient: sources themselves are immutable.
            const auto temporary_bytes =
                ancestor->entries.size() * sizeof(Entry) + allocation_overhead;
            if (!impl_->room(session, temporary_bytes, temporary_bytes, NgramSourceKind::Tool, false, false)) { return {}; }
            auto temporary_charge =
                Charge::acquire(impl_->budget, session->budget, temporary_bytes, temporary_bytes);
            if (!temporary_charge) { return {}; }
            const auto entries = ancestor->entries;
            for (const auto& entry : entries) {
                // Free room only (the headroom stays): a fork that never publishes is dropped, and must not have erased
                // another session's committed source. An entry that does not fit is not inherited.
                if (auto inherited = impl_->own(session, entry.source, entry.kind, false)) {
                    session->entries.push_back(std::move(*inherited));
                }
            }
        }
        // The request's and the view's bookkeeping reserve only free room (as staging does): merely binding to read
        // never erases a committed source, so a bind that does not fit is declined and the session is as it was
        // (RX-453). A request that publishes frees and evicts under the usual rules.
        const auto bytes = sizeof(Request) + sizeof(Request::Impl) +
                           impl_->limits.sources * sizeof(Entry) + boundaries.size_bytes() +
                           4 * allocation_overhead;
        if (!impl_->room(session, bytes, bytes, NgramSourceKind::Tool, false, false)) { return {}; }
        auto charge = Charge::acquire(impl_->budget, session->budget, bytes, bytes);
        if (!charge) { return {}; }
        auto request    = std::unique_ptr<Request>(new Request(std::make_unique<Request::Impl>(
            std::move(*charge), session, boundaries, impl_->limits.sources)));
        session->active = true;
        session->seen   = ++impl_->clock;
        // The view comes before the input is staged: staging reserves only free room and never changes the committed
        // entries, so a request cancelled after it leaves the session as it was (RX-407).
        // The view's five allocations (the snapshot, its Impl, the shared_ptr's control block and its two arrays) and
        // both arrays: a copied Entry and a lookup Probe a source (RX-36: the probes went uncharged, about 40 bytes a
        // source on top of the entry's 48).
        const auto view_bytes = sizeof(NgramSnapshot) + sizeof(NgramSnapshot::Impl) +
                                session->entries.size() * (sizeof(Entry) + sizeof(NgramSnapshot::Impl::Probe)) +
                                5 * allocation_overhead;
        if (!impl_->room(session, view_bytes, view_bytes, NgramSourceKind::Tool, false, false)) { return {}; }
        auto view_charge = Charge::acquire(impl_->budget, session->budget, view_bytes, view_bytes);
        if (!view_charge) { return {}; }
        request->impl_->snapshot = std::shared_ptr<const NgramSnapshot>(new NgramSnapshot(
            std::make_unique<NgramSnapshot::Impl>(std::move(*view_charge), session)));
        // Staging is optional: an allocation failure costs the retention, not the request.
        try {
            impl_->stage(*request->impl_, input, false);
        } catch (const std::bad_alloc&) {}
        undo.armed = false;
        if (victim) { impl_->drop(victim); } // the replacement is ready: only now is the old session revoked
        return request;
    } catch (const std::bad_alloc&) { return {}; }
}

bool NgramArchive::publish(std::unique_ptr<Request> request,
                           std::span<const NgramSourceView> output) {
    if (!request || impl_->publication == std::numeric_limits<std::uint64_t>::max()) {
        return false;
    }
    auto& pending = *request->impl_;
    auto& session = *pending.session;
    if (session.epoch != pending.epoch ||
        impl_->find(std::string_view(session.key.data(), session.key_size)) != pending.session) {
        return false;
    }
    pending.snapshot.reset();
    try {
        // The turn is committed: its declined input is retained under the same eviction rules as its output, oldest
        // first, each copy released before its source is staged.
        auto held = std::move(pending.held);
        pending.held.clear();
        for (auto& chunk : held) {
            chunk.charge.reset();
            impl_->stage(pending, chunk.tokens, chunk.kind, true);
        }
        held.clear();
        impl_->stage(pending, output, true);
    } catch (const std::bad_alloc&) {
        // Retention is optional; already staged validated sources can still commit.
    }
    for (auto& entry : pending.staged) {
        const auto old = std::find_if(
            session.entries.begin(), session.entries.end(),
            [&](const Entry& existing) { return existing.source->id == entry.source->id; });
        if (old != session.entries.end()) { session.entries.erase(old); }
        if (session.entries.size() == impl_->limits.sources) {
            const auto victim = weakest(session.entries);
            if (victim->kind > entry.kind) { continue; }
            session.entries.erase(victim);
        }
        session.entries.push_back(std::move(entry));
    }
    std::sort(session.entries.begin(), session.entries.end(),
              [](const Entry& a, const Entry& b) { return a.seen < b.seen; });
    session.generation = ++impl_->publication;
    session.seen       = ++impl_->clock;
    return true;
}

void NgramArchive::clear(std::string_view key) noexcept {
    for (auto it = impl_->sessions.begin(); it != impl_->sessions.end(); ++it) {
        if ((*it)->named(key)) {
            ++(*it)->epoch;
            (*it)->entries.clear();
            impl_->sessions.erase(it);
            return;
        }
    }
}

bool NgramArchive::publish(std::unique_ptr<Request> request, std::span<const TokenId> output,
                           std::uint32_t reasoning_tokens) {
    const auto split = std::min<std::size_t>(reasoning_tokens, output.size());
    const std::array<NgramSourceView, 2> sources{
        {{output.first(split), NgramSourceKind::Reasoning},
         {output.subspan(split), NgramSourceKind::Generated}}};
    return publish(std::move(request), sources);
}

std::size_t NgramArchive::bytes() const noexcept { return impl_->budget->used.load(); }

NgramArchiveStats NgramArchive::stats(std::string_view key) const noexcept {
    NgramArchiveStats out;
    out.enabled     = true;
    out.total_bytes = bytes();
    if (const auto session = impl_->find(key)) {
        out.generation    = session->generation;
        out.sources       = session->entries.size();
        out.session_bytes = session->budget->used;
    }
    return out;
}

} // namespace infernix::runtime::speculative
