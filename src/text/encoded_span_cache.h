#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::text {

// The end of a pre-tokenized word: its byte offset in the normalized text and the tokens before it.
struct EncodedWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

// The complete encoding of one ordinary-text span: the text between two added tokens, or a whole literal text.
struct EncodedSpan {
    std::string text;
    std::vector<int> ids;
    // Whether the ends below were recorded (only a span with a marker inside it needs them).
    bool has_ends = false;
    std::vector<std::size_t> token_ends; // each token's end in the normalized text
    std::vector<EncodedWordEnd> word_ends;
};

// Encoded spans of one Tokenizer, so a prompt that repeats an earlier one's messages encodes only the changed ones.
//
// An added token ends the normalizer's, the pre-tokenizer's and the merges' reach, so a span's tokens depend on its own
// bytes alone: an entry is found by its whole text (the hash only selects; equality is a byte comparison), and the ids
// are those a cold encode gives. Entries are immutable and shared; the least recently used go first once the texts, ids
// and ends exceed the budget. Every method may run on several preparation threads at once.
class EncodedSpanCache {
public:
    // Shorter spans encode in about the time a lookup takes.
    static constexpr std::size_t kMinimumTextBytes = 64;

    explicit EncodedSpanCache(std::size_t capacity_bytes) : capacity_bytes_(capacity_bytes) {}

    [[nodiscard]] bool accepts(std::string_view text) const noexcept {
        return text.size() >= kMinimumTextBytes && text.size() <= capacity_bytes_ / 8U;
    }

    // The entry of `text`, or null. With `need_ends`, an entry without them is a miss (insert then replaces it).
    [[nodiscard]] std::shared_ptr<const EncodedSpan> find(std::string_view text, bool need_ends);

    void insert(std::shared_ptr<const EncodedSpan> span);

    struct Stats {
        std::uint64_t hits = 0, misses = 0, hit_bytes = 0, miss_bytes = 0;
        std::size_t entries = 0, bytes = 0;
    };
    [[nodiscard]] Stats stats() const;

private:
    struct Slot {
        std::uint64_t hash = 0;
        std::size_t bytes  = 0;
        std::shared_ptr<const EncodedSpan> span;
    };
    using Order = std::list<Slot>; // most recently used first

    [[nodiscard]] Order::iterator locate(std::uint64_t hash, std::string_view text);
    void erase(Order::iterator slot);

    const std::size_t capacity_bytes_;
    mutable std::mutex mutex_;
    Order order_;
    std::unordered_multimap<std::uint64_t, Order::iterator> index_;
    std::size_t bytes_ = 0;
    Stats stats_;
};

} // namespace infernix::text
