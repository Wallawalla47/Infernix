#pragma once

#include "runtime/speculative/ngram.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace infernix::runtime::speculative {

// A bounded, position-indexed proposal corpus. It never owns target state.
// Absolute positions make overwritten ring entries rejectable before a read.
class NgramProposer {
public:
    using Token = std::int32_t;

    using Match = NgramMatch;

    [[nodiscard]] static bool maximal(const Match& match, std::size_t history_size,
                                      std::uint32_t maximum) {
        return match.matched == history_size && match.tokens.size() == maximum;
    }

    // lazy_storage (a caller whose proposers are many and short-lived says so: Qwen3.5's per-request index, built
    // before admission, and Qwen4's, built at a prompt's last call): the ring and the buckets are not written at construction. They are zero pages the OS commits
    // on first touch, taken from a process-wide pool of the blocks earlier lazy proposers released (BlockPool), so a
    // short history pays only for the pages it reaches and a later request reuses pages an earlier one already
    // touched. A recycled block still holds its earlier owners' bucket entries; every entry carries the generation of
    // the proposer that wrote it, and a lookup of another generation treats it as empty, exactly as it treats a zeroed
    // entry (width 0). Every ring read is of a live position, which a store of this proposer wrote first, so the ring
    // needs no -1 fill. Not lazy, both are written in full at construction and every generation is 0. Bucket indices,
    // replacement order and rollover are the same either way, so the proposals are.
    explicit NgramProposer(std::size_t token_capacity = 1U << 20,
                           std::size_t bucket_count   = 1U << 19, bool lazy_storage = false)
        : tokens_(power_of_two(token_capacity) && token_capacity >= 64 ? token_capacity : 0, lazy_storage, Token{-1}),
          buckets_(power_of_two(bucket_count) ? bucket_count : 0, lazy_storage, std::array<Entry, 4>{}),
          token_mask_(token_capacity - 1U) {
        if (tokens_.size() == 0 || buckets_.size() == 0) {
            throw std::invalid_argument("invalid ngram corpus capacity");
        }
        gen_ = buckets_.stamp();
    }

    void boundary() { write(Token{-1}); }

    // Empties the corpus for a new history over the same storage and boundaries, in O(1): everything before the
    // current end is no longer live (live_begin), so a lookup skips every older bucket entry and the new history's
    // windows never reach back past it. Its proposals equal a new proposer's: an insert puts its entry first and
    // shifts the others, so a bucket's new entries always lie ahead of its old ones, as they would in an empty bucket.
    void clear() {
        floor_         = end_;
        segment_start_ = end_;
        cursor_        = 0;
        indexed_       = 0;
        pieces_.clear();
        sources_.clear();
    }

    // How many tokens of `history`, from its beginning, this index holds: those of the last history (append()) that begin it.
    [[nodiscard]] std::size_t shared(std::span<const Token> history) const {
        const auto stored = [&](Token t) { return std::binary_search(boundaries_.begin(), boundaries_.end(), t) ? Token{-1} : t; };
        std::size_t n = 0;
        for (const Piece& piece : pieces_) {
            if (piece.from != n || piece.at < live_begin()) { return n; }
            for (std::size_t i = 0; i < piece.count; ++i, ++n) {
                if (n == history.size() || at(piece.at + i) != stored(history[n])) { return n; }
            }
        }
        return n;
    }

    // Starts a history over this index and returns how many of its tokens it need not be given: a conversation's next turn
    // begins with the last one's text, at 131,072 tokens some 400,000 inserts (3 to 4 ms; going on takes 0.2). What the last history held beyond that stays as a
    // source of its own. An index that shares less than kLeastShared tokens, or whose ring the rest and an answer would
    // overrun, is emptied (0).
    [[nodiscard]] std::size_t begin(std::span<const Token> history) {
        const std::size_t kept = shared(history);
        if (kept < kLeastShared || end_ - live_begin() + (history.size() - kept) + kOutputRoom > tokens_.size()) {
            clear();
            return 0;
        }
        while (pieces_.back().from >= kept) { pieces_.pop_back(); }
        pieces_.back().count = kept - pieces_.back().from;
        indexed_             = kept;
        cursor_              = 0;
        boundary(); // what follows here did not follow the last history's text
        return kept;
    }
    static constexpr std::size_t kLeastShared = 1'024, kOutputRoom = 8'192;

    // Every token written so far, boundaries and sources too: tests.
    [[nodiscard]] std::uint64_t written() const noexcept { return end_; }

    // The bucket generation this proposer writes (0 unless lazy; a lazy one's is 1 for the first owner of a block,
    // and an earlier owner's plus one for a recycled one): tests.
    [[nodiscard]] std::uint32_t generation() const noexcept { return gen_; }

    void set_boundaries(std::vector<Token> tokens) {
        boundaries_ = std::move(tokens);
        std::sort(boundaries_.begin(), boundaries_.end());
    }

    // The history's next token, or its next ones.
    void append(Token token) {
        extend_history(1);
        write(token);
    }
    void append(std::span<const Token> tokens) {
        if (tokens.empty()) { return; }
        extend_history(tokens.size());
        write(tokens);
    }

private:
    void write(Token token) {
        if (!store(token)) { return; }
        for (const auto n : widths_) {
            if (insertable(n)) { insert(hash_at(end_ - n, n), n); }
        }
    }

    // Writes a whole span: the index is the one token-by-token write() builds. Each window that lies in the span is
    // hashed once from it, a few tokens before its insert, so its bucket line is already on its way; an inserted window
    // never spans a boundary, so the input holds exactly the tokens the ring then holds. The first windows reach back
    // into the segment before the span: those are hashed from the ring.
    void write(std::span<const Token> tokens) {
        constexpr std::size_t kLookahead = 8;
        std::array<std::array<std::uint64_t, widths_.size()>, kLookahead> ahead{};
        const auto hash_windows = [&](std::size_t end) {
            auto& hashes = ahead[end % kLookahead];
            for (std::size_t w = 0; w < widths_.size(); ++w) {
                if (end < widths_[w]) { continue; }
                hashes[w] = hash(tokens.subspan(end - widths_[w], widths_[w]), widths_[w]);
                prefetch(&buckets_[hashes[w] & (buckets_.size() - 1)]);
            }
        };
        for (std::size_t end = 1; end <= std::min(kLookahead, tokens.size()); ++end) {
            hash_windows(end);
        }
        for (std::size_t end = 1; end <= tokens.size(); ++end) {
            const std::array<std::uint64_t, widths_.size()> hashes = ahead[end % kLookahead];
            if (end + kLookahead <= tokens.size()) { hash_windows(end + kLookahead); }
            if (!store(tokens[end - 1])) { continue; }
            for (std::size_t w = 0; w < widths_.size(); ++w) {
                const std::uint32_t n = widths_[w];
                if (insertable(n)) { insert(end < n ? hash_at(end_ - n, n) : hashes[w], n); }
            }
        }
    }

public:
    // Indexes a whole span between boundaries: a source beside the history.
    void ingest(std::span<const Token> tokens) {
        boundary();
        write(tokens);
        boundary();
    }

    // Indexes the latest of `sources` that leave the ring room for a history of `history` tokens and kOutputRoom of output, in
    // their order, equal ones once. Those an earlier turn brought are still there (begin()).
    void ingest_latest(std::span<const std::vector<Token>> sources, std::size_t history) {
        const std::size_t used = std::max(history, static_cast<std::size_t>(end_ - live_begin()));
        std::size_t room  = tokens_.size() - std::min(tokens_.size(), used + kOutputRoom);
        std::size_t first = sources.size();
        std::vector<char> held(sources.size(), 0);
        while (first > 0) {
            const std::vector<Token>& source = sources[first - 1];
            const std::uint64_t key          = hash(source, static_cast<std::uint32_t>(source.size()));
            const bool here = std::find(sources_.begin(), sources_.end(), key) != sources_.end() ||
                              std::find(sources.begin() + static_cast<std::ptrdiff_t>(first), sources.end(), source) != sources.end();
            if (!here && source.size() + 2 > room) { break; }
            if (!here) { room -= source.size() + 2; }
            held[--first] = here ? 1 : 0;
        }
        for (; first < sources.size(); ++first) {
            if (held[first] != 0) { continue; }
            sources_.push_back(hash(sources[first], static_cast<std::uint32_t>(sources[first].size())));
            ingest(sources[first]);
        }
    }

    [[nodiscard]] Match propose_for_round(std::span<const Token> history, std::uint32_t maximum,
                                          std::uint32_t neural_drafts,
                                          std::uint32_t minimum_match = 12) const {
        if (maximum == 0) { return {}; }
        if (maximum > std::numeric_limits<std::uint32_t>::max() - 2U) {
            throw std::invalid_argument("ngram proposal lookahead overflows");
        }
        return finish_round(propose(history, maximum + 2U, minimum_match), maximum, neural_drafts);
    }

    // `beside_drafter`: the round drafts for its other rows too, at neural_drafts, and verifies every row at one width: a
    // copy the window cuts below that gains nothing and has no width of its own there (IC-D217).
    [[nodiscard]] static Match finish_round(Match match, std::uint32_t maximum,
                                            std::uint32_t neural_drafts, bool beside_drafter = false) {
        if (maximum == 0) { return {}; }
        if (maximum > std::numeric_limits<std::uint32_t>::max() - 2U) {
            throw std::invalid_argument("ngram proposal lookahead overflows");
        }
        const auto available = static_cast<std::uint32_t>(match.tokens.size());
        // The target emits a bonus after the drafts. Leave one source token beyond it
        // for neural completion; source endings may need different surrounding text.
        const auto drafts = std::min(maximum, available > 2U ? available - 2U : 0U);
        if (available < maximum + 2U && drafts <= neural_drafts) { return {}; }
        if (beside_drafter && drafts < neural_drafts) { return {}; }
        match.tokens.resize(drafts);
        return match;
    }

    // Every source whose suffix match qualifies, best first by propose()'s order (longer match, then
    // longer draft; the first found among equals), at most `limit`, each with its own continuation of
    // up to `maximum` tokens. Sources are told apart by their end position, so a window found at
    // several widths counts once. The first is propose()'s choice: an n-gram tree's main chain (with no
    // qualifying source, the last one resumed: resume()).
    [[nodiscard]] std::vector<Match> propose_candidates(std::span<const Token> history, std::uint32_t maximum,
                                                        std::uint32_t minimum_match, std::size_t limit) const {
        std::vector<Match> found;
        if (maximum == 0 || limit == 0) { return found; }
        std::uint32_t longest = 0; // the first choice's match, its draft's length and its source's end
        std::size_t most      = 0;
        std::uint64_t source  = 0;
        std::array<std::uint64_t, widths_.size() * 4> ends{};
        std::size_t seen = 0;
        for (const auto n : widths_) {
            if (history.size() < n) { continue; }
            const auto tail = history.last(n);
            if (std::find_if(tail.begin(), tail.end(), [](Token t) { return t < 0; }) != tail.end()) {
                continue;
            }
            const auto& bucket = buckets_[hash(tail, n) & (buckets_.size() - 1)];
            for (const auto entry : bucket) {
                if (entry.width != n || entry.gen != gen_ || entry.end < n || entry.end - n < live_begin() ||
                    entry.end >= end_) {
                    continue;
                }
                if (std::find(ends.begin(), ends.begin() + static_cast<std::ptrdiff_t>(seen), entry.end) !=
                    ends.begin() + static_cast<std::ptrdiff_t>(seen)) {
                    continue;
                }
                bool equal = true;
                for (std::uint32_t j = 0; j < n; ++j) {
                    if (at(entry.end - n + j) != tail[j]) {
                        equal = false;
                        break;
                    }
                }
                if (!equal) { continue; }
                ends[seen++] = entry.end;
                std::uint32_t matched = n;
                while (matched < history.size() && entry.end - matched > live_begin()) {
                    const auto token = at(entry.end - matched - 1);
                    if (token < 0 || token != history[history.size() - matched - 1]) { break; }
                    ++matched;
                }
                if (matched < minimum_match) { continue; }
                std::vector<Token> draft;
                for (std::uint64_t p = entry.end; p < end_ && draft.size() < maximum; ++p) {
                    const auto token = at(p);
                    if (token < 0) { break; }
                    draft.push_back(token);
                }
                if (draft.empty()) { continue; }
                if (matched > longest || (matched == longest && draft.size() > most)) {
                    longest = matched, most = draft.size(), source = entry.end;
                }
                found.push_back({std::move(draft), matched});
            }
        }
        if (found.empty()) {
            if (Match again = resume(history, maximum); !again.tokens.empty()) { found.push_back(std::move(again)); }
            return found;
        }
        cursor_ = source;
        // propose() keeps the first of equals unless a later one is strictly better: a stable sort
        // by (matched, then draft length) descending puts its choice first.
        std::stable_sort(found.begin(), found.end(), [](const Match& a, const Match& b) {
            return a.matched != b.matched ? a.matched > b.matched : a.tokens.size() > b.tokens.size();
        });
        if (found.size() > limit) { found.resize(limit); }
        return found;
    }

    // The longest suffix match's continuation; without one of `minimum_match` tokens, the last source's where the history has
    // come back to it (resume()).
    [[nodiscard]] Match propose(std::span<const Token> history, std::uint32_t maximum,
                                std::uint32_t minimum_match = 12) const {
        Match best;
        if (maximum == 0) { return best; }
        std::uint64_t source = 0;
        for (const auto n : widths_) {
            if (history.size() < n) { continue; }
            const auto tail = history.last(n);
            if (std::find_if(tail.begin(), tail.end(), [](Token t) { return t < 0; }) !=
                tail.end()) {
                continue;
            }
            const auto& bucket = buckets_[hash(tail, n) & (buckets_.size() - 1)];
            for (const auto entry : bucket) {
                if (entry.width != n || entry.gen != gen_ || entry.end < n || entry.end - n < live_begin() ||
                    entry.end >= end_) {
                    continue;
                }
                bool equal = true;
                for (std::uint32_t j = 0; j < n; ++j) {
                    if (at(entry.end - n + j) != tail[j]) {
                        equal = false;
                        break;
                    }
                }
                if (!equal) { continue; }
                std::uint32_t matched = n;
                while (matched < history.size() && entry.end - matched > live_begin()) {
                    const auto token = at(entry.end - matched - 1);
                    if (token < 0 || token != history[history.size() - matched - 1]) { break; }
                    ++matched;
                }
                if (matched < minimum_match || matched < best.matched) { continue; }
                std::vector<Token> draft;
                for (std::uint64_t p = entry.end; p < end_ && draft.size() < maximum; ++p) {
                    const auto token = at(p);
                    if (token < 0) { break; }
                    draft.push_back(token);
                }
                if (!draft.empty() &&
                    (matched > best.matched || draft.size() > best.tokens.size())) {
                    best   = {std::move(draft), matched};
                    source = entry.end;
                }
            }
        }
        if (best.tokens.empty()) { return resume(history, maximum); }
        cursor_ = source;
        return best;
    }

    // A resumed copy's match (counted up to kResumeCounted) and how far from the last source's place it is looked for, ahead and back.
    static constexpr std::uint32_t kResumeMatch = 4, kResumeCounted = 64;
    static constexpr std::uint64_t kResumeAhead = 64, kResumeBack = 32;

private:
    // `gen` (the entry's former padding) is the generation of the proposer that wrote it: see the constructor.
    struct Entry {
        std::uint64_t end   = 0;
        std::uint32_t width = 0;
        std::uint32_t gen   = 0;
    };
    static_assert(sizeof(Entry) == 16, "the generation stamp takes the entry's padding: a bucket stays four entries of 16 bytes");

    // Process-wide blocks released by lazy proposers: a block keeps the pages its earlier owners touched, so the next
    // owner pays neither a fill nor first-touch page faults. The bound: at most kPoolBlocks blocks are kept per block
    // size and the rest are freed. A process takes one size: Qwen3.5's per-request index a 4 MiB ring (2^20 tokens of
    // 4 bytes) and a 32 MiB bucket array (2^19 buckets of 64 bytes), so the pool holds at most 8 x (4 + 32) = 288 MiB
    // of host memory, of the pages the released owners touched (a short request touches a small part of a block);
    // Qwen4's half of that at a 262,144-token context, and no more blocks than it has lanes. Another lazy size would
    // add its own 8 blocks. The pool is never emptied while the process runs.
    class BlockPool {
    public:
        struct Block {
            void* data               = nullptr;
            std::size_t bytes        = 0;
            std::size_t element      = 0; // sizeof of its element type: a ring block is never taken for buckets, nor the reverse
            std::uint32_t generation = 0; // the last owner's stamp
        };
        static constexpr std::size_t kPoolBlocks = 8;
        // Never destroyed: a proposer that outlives static destruction (a late Engine teardown) can still give its block back.
        [[nodiscard]] static BlockPool& instance() {
            static BlockPool* const pool = new BlockPool;
            return *pool;
        }
        [[nodiscard]] bool take(std::size_t bytes, std::size_t element, Block& out) {
            const std::lock_guard<std::mutex> lock(mutex_);
            for (std::size_t i = free_.size(); i-- > 0;) {
                if (free_[i].bytes == bytes && free_[i].element == element) {
                    out = free_[i];
                    free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
                    return true;
                }
            }
            return false;
        }
        // Whether the pool kept the block (otherwise the caller frees it). It never throws: a Storage gives its block back
        // from its destructor, also while a request unwinds, and a pool that cannot record the block (no memory for its
        // list) refuses it instead of ending the process (RX-1041).
        [[nodiscard]] bool give(const Block& block) noexcept {
            try {
                const std::lock_guard<std::mutex> lock(mutex_);
                std::size_t same = 0;
                for (const Block& held : free_) { same += held.bytes == block.bytes && held.element == block.element ? 1U : 0U; }
                if (same >= kPoolBlocks) { return false; }
                free_.push_back(block);
                return true;
            } catch (...) {
                return false;
            }
        }

    private:
        std::mutex mutex_;
        std::vector<Block> free_;
    };

    // Fixed-size storage. Not lazy, it is written in full with `value`. Lazy, the block comes from the BlockPool when it
    // holds one of this size, stale content and all (else it is zeroed by calloc, committed on first touch), and goes
    // back to the pool at destruction; stamp() is then the generation this owner writes: an earlier owner's plus one,
    // and 1 for a fresh block, so its zero entries (generation 0) are stale too. A block whose stamp would wrap is freed.
    template <class T>
    class Storage {
    public:
        Storage() = default;
        Storage(std::size_t count, bool lazy, const T& value) : count_(count) {
            if (count_ == 0) { return; }
            if (lazy) {
                BlockPool::Block block;
                if (BlockPool::instance().take(count_ * sizeof(T), sizeof(T), block)) {
                    data_  = static_cast<T*>(block.data);
                    stamp_ = block.generation + 1U;
                } else {
                    data_ = static_cast<T*>(std::calloc(count_, sizeof(T)));
                    if (data_ == nullptr) { throw std::bad_alloc(); }
                    stamp_ = 1U;
                }
                pooled_ = true;
            } else {
                data_ = static_cast<T*>(std::malloc(count_ * sizeof(T)));
                if (data_ == nullptr) { throw std::bad_alloc(); }
                std::fill(data_, data_ + count_, value);
            }
        }
        Storage(const Storage& other) : count_(other.count_), stamp_(other.stamp_) {
            if (count_ == 0) { return; }
            data_ = static_cast<T*>(std::malloc(count_ * sizeof(T)));
            if (data_ == nullptr) { throw std::bad_alloc(); }
            std::memcpy(data_, other.data_, count_ * sizeof(T));
        }
        Storage(Storage&& other) noexcept
            : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)),
              stamp_(other.stamp_), pooled_(std::exchange(other.pooled_, false)) {}
        Storage& operator=(Storage other) noexcept {
            std::swap(data_, other.data_);
            std::swap(count_, other.count_);
            std::swap(stamp_, other.stamp_);
            std::swap(pooled_, other.pooled_);
            return *this;
        }
        ~Storage() {
            if (data_ == nullptr) { return; }
            if (pooled_ && stamp_ != std::numeric_limits<std::uint32_t>::max() &&
                BlockPool::instance().give({data_, count_ * sizeof(T), sizeof(T), stamp_})) {
                return;
            }
            std::free(data_);
        }
        [[nodiscard]] std::size_t size() const noexcept { return count_; }
        // The generation a proposer owning this block writes and accepts (0 unless lazy).
        [[nodiscard]] std::uint32_t stamp() const noexcept { return stamp_; }
        [[nodiscard]] T& operator[](std::size_t i) noexcept { return data_[i]; }
        [[nodiscard]] const T& operator[](std::size_t i) const noexcept { return data_[i]; }

    private:
        T* data_             = nullptr;
        std::size_t count_   = 0;
        std::uint32_t stamp_ = 0;
        bool pooled_         = false;
    };

    static constexpr std::array<std::uint32_t, 3> widths_{16, 8, 4};
    Storage<Token> tokens_;
    std::vector<Token> boundaries_;
    Storage<std::array<Entry, 4>> buckets_;
    std::uint64_t token_mask_    = 0;
    std::uint64_t end_           = 0;
    std::uint64_t segment_start_ = 0;
    std::uint64_t floor_         = 0; // the first live position (clear)
    std::uint32_t gen_           = 0; // the bucket generation this proposer writes and accepts
    // Where the last proposed source goes on: the token behind the last one the history took from it (0: none). A lookup sets it,
    // store() moves it.
    mutable std::uint64_t cursor_ = 0;
    // The history's tokens (append()) as they lie in the ring: `count` from token `from` on at `at`. Sources lie between them.
    struct Piece {
        std::size_t from = 0;
        std::uint64_t at = 0;
        std::size_t count = 0;
    };
    std::vector<Piece> pieces_;
    std::size_t indexed_ = 0;
    std::vector<std::uint64_t> sources_; // the hashes of ingest_latest()'s: one the ring has written over left it full, without room for any

    void extend_history(std::size_t count) {
        if (pieces_.empty() || pieces_.back().at + pieces_.back().count != end_) { pieces_.push_back({indexed_, end_, 0}); }
        pieces_.back().count += count;
        indexed_ += count;
    }

    [[nodiscard]] static bool power_of_two(std::size_t value) {
        return value != 0 && (value & (value - 1)) == 0;
    }

    static void prefetch(const void* address) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(address, 1);
#else
        (void)address;
#endif
    }

    // The last source's continuation once the history has come back to it. A text copied with changes (an edit's new text, a
    // renamed call) leaves its source for a few tokens and goes on close to where it left; a lookup alone waits for
    // `minimum_match` equal tokens after every change, some two rounds. Four tokens are enough there, and only there: as a rule for
    // every source they cost ordinary code 3.6 % through wrong copies. Seven edits of files (2026-12-22): 13.7 -> 15.0 tokens a round
    // on the 27B, 15.1 -> 15.4 on Muse, the replies on Qwen4-35B-A3B 0 to 2.5 % faster.
    [[nodiscard]] Match resume(std::span<const Token> history, std::uint32_t maximum) const {
        if (cursor_ == 0 || history.size() < kResumeMatch) { return {}; }
        const auto tail = history.last(kResumeMatch);
        if (std::find_if(tail.begin(), tail.end(), [](Token t) { return t < 0; }) != tail.end()) { return {}; }
        const auto continued = [&](std::uint64_t end) {
            Match match;
            if (end >= end_ || end < live_begin() + kResumeMatch) { return match; }
            for (std::uint32_t j = 0; j < kResumeMatch; ++j) {
                if (at(end - kResumeMatch + j) != tail[j]) { return match; }
            }
            match.matched = kResumeMatch;
            while (match.matched < std::min<std::size_t>(history.size(), kResumeCounted) && end - match.matched > live_begin() &&
                   at(end - match.matched - 1) >= 0 && at(end - match.matched - 1) == history[history.size() - match.matched - 1]) {
                ++match.matched;
            }
            for (std::uint64_t p = end; p < end_ && match.tokens.size() < maximum && at(p) >= 0; ++p) { match.tokens.push_back(at(p)); }
            return match;
        };
        const std::uint64_t from = cursor_;
        for (std::uint64_t step = 0; step <= kResumeAhead + kResumeBack; ++step) {
            const bool ahead = step <= kResumeAhead;
            if (!ahead && step - kResumeAhead >= from) { break; }
            const std::uint64_t end = ahead ? from + step : from - (step - kResumeAhead);
            if (Match match = continued(end); !match.tokens.empty()) {
                cursor_ = end;
                return match;
            }
        }
        return {};
    }

    // Writes the next ring token; false when it is a boundary, which starts a new segment.
    bool store(Token token) {
        if (std::binary_search(boundaries_.begin(), boundaries_.end(), token)) { token = -1; }
        if (cursor_ != 0 && token >= 0 && cursor_ < end_ && cursor_ >= live_begin() && at(cursor_) == token) { ++cursor_; }
        tokens_[end_ & token_mask_] = token;
        ++end_;
        if (token < 0) {
            segment_start_ = end_;
            return false;
        }
        return true;
    }

    // Whether the width-n window ending at the ring end lies in one live segment.
    [[nodiscard]] bool insertable(std::uint32_t n) const {
        return end_ - segment_start_ >= n && end_ - live_begin() >= n;
    }

    void insert(std::uint64_t window_hash, std::uint32_t n) {
        auto& bucket = buckets_[window_hash & (buckets_.size() - 1)];
        for (std::size_t i = bucket.size() - 1; i > 0; --i) { bucket[i] = bucket[i - 1]; }
        bucket[0] = {end_, n, gen_};
    }

    [[nodiscard]] std::uint64_t live_begin() const {
        return std::max(floor_, end_ > tokens_.size() ? end_ - tokens_.size() : std::uint64_t{0});
    }

    [[nodiscard]] Token at(std::uint64_t p) const { return tokens_[p & token_mask_]; }

    static std::uint64_t mix(std::uint64_t h, Token token) {
        return (h ^ static_cast<std::uint32_t>(token)) * 1099511628211ULL;
    }

    static std::uint64_t finalize_hash(std::uint64_t value) {
        // Buckets mask low bits; avalanche patterned IDs before selecting a bucket.
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    static std::uint64_t hash(std::span<const Token> tokens, std::uint32_t n) {
        std::uint64_t h = 1469598103934665603ULL ^ n;
        for (auto token : tokens) { h = mix(h, token); }
        return finalize_hash(h);
    }

    [[nodiscard]] std::uint64_t hash_at(std::uint64_t p, std::uint32_t n) const {
        std::uint64_t h = 1469598103934665603ULL ^ n;
        for (std::uint32_t j = 0; j < n; ++j) { h = mix(h, at(p + j)); }
        return finalize_hash(h);
    }
};

// The index of lane `lane` for a new history: its own, or a free lane's that holds more of it (the conversation's last turn ran
// there), which changes places with it. Returns how many of the history's tokens it holds (NgramProposer::begin).
template <class Free>
[[nodiscard]] std::size_t begin_history(std::span<std::unique_ptr<NgramProposer>> indexes, std::size_t lane,
                                        std::span<const NgramProposer::Token> history, Free&& free) {
    std::size_t best = lane, most = indexes[lane]->shared(history);
    for (std::size_t i = 0; i < indexes.size(); ++i) {
        if (i == lane || !free(i)) { continue; }
        if (const std::size_t n = indexes[i]->shared(history); n > most) { best = i, most = n; }
    }
    if (best != lane) { std::swap(indexes[lane], indexes[best]); }
    return indexes[lane]->begin(history);
}

} // namespace infernix::runtime::speculative
