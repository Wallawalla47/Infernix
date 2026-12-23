#include "text/encoded_span_cache.h"

#include <cstring>
#include <utility>

namespace infernix::text {
namespace {

std::uint64_t hash_text(std::string_view text) noexcept {
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ text.size();
    const auto absorb   = [&state](std::uint64_t word) {
        state = (state ^ word) * 0xbf58476d1ce4e5b9ULL;
        state ^= state >> 29U;
    };
    std::size_t at = 0;
    for (; at + sizeof(std::uint64_t) <= text.size(); at += sizeof(std::uint64_t)) {
        std::uint64_t word = 0;
        std::memcpy(&word, text.data() + at, sizeof(word));
        absorb(word);
    }
    if (at < text.size()) {
        std::uint64_t word = 0;
        std::memcpy(&word, text.data() + at, text.size() - at);
        absorb(word);
    }
    state *= 0x94d049bb133111ebULL;
    return state ^ (state >> 32U);
}

std::size_t span_bytes(const EncodedSpan& span) noexcept {
    // The entry, its list node and its index node, roughly.
    constexpr std::size_t kOverhead = sizeof(EncodedSpan) + 160U;
    return kOverhead + span.text.capacity() + span.ids.capacity() * sizeof(int) +
           span.token_ends.capacity() * sizeof(std::size_t) + span.word_ends.capacity() * sizeof(EncodedWordEnd);
}

} // namespace

EncodedSpanCache::Order::iterator EncodedSpanCache::locate(std::uint64_t hash, std::string_view text) {
    const auto [begin, end] = index_.equal_range(hash);
    for (auto at = begin; at != end; ++at) {
        if (at->second->span->text == text) { return at->second; }
    }
    return order_.end();
}

void EncodedSpanCache::erase(Order::iterator slot) {
    const auto [begin, end] = index_.equal_range(slot->hash);
    for (auto at = begin; at != end; ++at) {
        if (at->second == slot) {
            index_.erase(at);
            break;
        }
    }
    bytes_ -= slot->bytes;
    order_.erase(slot);
}

std::shared_ptr<const EncodedSpan> EncodedSpanCache::find(std::string_view text, bool need_ends) {
    const std::uint64_t hash = hash_text(text);
    const std::lock_guard lock(mutex_);
    const auto slot = locate(hash, text);
    if (slot == order_.end() || (need_ends && !slot->span->has_ends)) {
        ++stats_.misses;
        stats_.miss_bytes += text.size();
        return nullptr;
    }
    ++stats_.hits;
    stats_.hit_bytes += text.size();
    order_.splice(order_.begin(), order_, slot);
    return slot->span;
}

void EncodedSpanCache::insert(std::shared_ptr<const EncodedSpan> span) {
    const std::uint64_t hash = hash_text(span->text);
    const std::size_t bytes  = span_bytes(*span);
    if (bytes > capacity_bytes_) { return; }
    // Released outside the lock.
    std::vector<std::shared_ptr<const EncodedSpan>> dropped;
    const std::lock_guard lock(mutex_);
    if (const auto known = locate(hash, span->text); known != order_.end()) {
        // Another thread encoded the same span meanwhile: keep the entry that knows more.
        if (known->span->has_ends || !span->has_ends) { return; }
        dropped.push_back(known->span);
        erase(known);
    }
    while (bytes_ + bytes > capacity_bytes_) {
        const auto last = std::prev(order_.end());
        dropped.push_back(last->span);
        erase(last);
    }
    order_.push_front(Slot{.hash = hash, .bytes = bytes, .span = std::move(span)});
    try {
        index_.emplace(hash, order_.begin());
    } catch (...) {
        order_.pop_front();
        throw;
    }
    bytes_ += bytes;
}

EncodedSpanCache::Stats EncodedSpanCache::stats() const {
    const std::lock_guard lock(mutex_);
    Stats out   = stats_;
    out.entries = order_.size();
    out.bytes   = bytes_;
    return out;
}

} // namespace infernix::text
