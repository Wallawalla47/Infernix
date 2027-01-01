#pragma once

// A file read through an agent's tool usually comes back with its lines numbered, and what the model then writes (an edit's
// old and new text) copies the lines without the numbers: a copy from the prompt ends at every line. The listings without
// their numbers are copy sources of their own, never part of the prompt. Where a call's arguments are JSON, the text of a
// plain result (cat, grep, a diff) is spelled otherwise in them, a line break as `\n`: it is a source in that spelling.

#include "infernix/types/basic.h"
#include "infernix/types/prompt.h"
#include "runtime/speculative/record_predictor.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::runtime::speculative {

// Called only for tool-result text. Recognize consecutive numbered runs, never
// rewrite target messages. Preserve code indentation after exactly one separator.
// `plain`, when given, receives the lines outside those runs, as they stand.
std::vector<std::string> ngram_numbered_sources(std::string_view text, std::string* plain = nullptr);

// How the model writes a tool call's text arguments, which the sources must spell alike.
enum class ListingText : std::uint8_t { Raw, JsonString };

struct ListingOptions {
    bool emphasis = true;
    bool speakers = true;
};
std::vector<std::string> listing_sources(std::string_view text, ChatRole role, ListingText spelling,
                                         ListingOptions options = {});

// Per frontend (one tokenizer). Consecutive tool turns resend most
// messages unchanged. Memoize only complete, ordinary-text encodings.
// The caller still chooses the suffix that fits this request's budget.
class ListingCache {
public:
    using Tokens = std::vector<std::vector<TokenId>>;
    struct Entry {
        ChatRole role;
        ListingText spelling;
        std::string text;
        Tokens tokens;
        std::size_t count;
    };
    std::shared_ptr<const Entry> find(std::string_view text, ChatRole role, ListingText spelling) const;
    void remember(std::string_view text, ChatRole role, ListingText spelling, const Tokens& tokens, std::size_t count);

private:
    static constexpr std::size_t kSlots = 256, kBytes = 32 * 1024;
    std::array<std::shared_ptr<const Entry>, kSlots> slots_;
    mutable std::mutex mutex_;
};

// Tokenize at most 'most' tokens across messages. Prefer recent messages
// when space is short, then return the sources in conversation order.
template <class Encode>
[[nodiscard]] std::vector<std::vector<TokenId>> message_listings(std::span<const ChatMessage> messages, std::size_t most,
                                                                 ListingText spelling, Encode&& encode, ListingCache* cache = nullptr) {
    std::vector<std::vector<std::vector<TokenId>>> results;
    for (const ChatMessage& message : std::views::reverse(messages)) {
        if (!most) { break; }
        if (message.role != ChatRole::Tool && message.role != ChatRole::User) { continue; }
        for (const MessagePart& part : std::views::reverse(message.parts)) {
            if (!most) { break; }
            if (part.kind != MessagePartKind::Text) { continue; }
            if (cache) {
                const auto hit = cache->find(part.text, message.role, spelling);
                if (hit && hit->count <= most) {
                    if (hit->count) { results.push_back(hit->tokens); }
                    most -= hit->count;
                    continue;
                }
            }
            auto sources = listing_sources(part.text, message.role, spelling);
            if (sources.empty() && !cache) { continue; }
            const auto before = most;
            auto& result = results.emplace_back();
            for (std::string& text : sources) {
                if (most == 0) { break; }
                std::vector<TokenId> tokens = encode(std::string_view(text), most);
                if (tokens.empty()) { continue; }
                most -= tokens.size();
                result.push_back(std::move(tokens));
            }
            // An exhausted budget may have truncated a source.
            if (cache && most) { cache->remember(part.text, message.role, spelling, result, before - most); }
            if (result.empty()) { results.pop_back(); }
        }
    }
    std::vector<std::vector<TokenId>> out;
    for (auto& result : std::views::reverse(results)) { std::ranges::move(result, std::back_inserter(out)); }
    return out;
}

// A tool may return tabular data in an escaped JSON string.
void append_record_text(RecordSources& sources, std::string_view text, std::size_t& remaining);

// What the record predictor (record_predictor.h) needs: the conversation's texts that may hold lists of records, the latest last, at
// most `most` bytes, and the tokenizer.
template <class Tokenizer>
[[nodiscard]] std::shared_ptr<const RecordSources> record_sources(std::span<const std::string_view> texts, std::shared_ptr<const Tokenizer> tokenizer,
                                                                  std::size_t most = std::size_t{4} << 20U) {
    auto out    = std::make_shared<RecordSources>();
    out->bytes  = [tokenizer](TokenId token) { return tokenizer->is_special_token(token) ? std::string_view{} : tokenizer->decode_token_bytes(token); };
    out->encode = [tokenizer](std::string_view text) { return tokenizer->encode(text, {.parse_added_tokens = false}); };
    for (const std::string_view text : std::views::reverse(texts)) {
        append_record_text(*out, text, most);
    }
    std::ranges::reverse(out->texts);
    return out;
}
template <class Tokenizer>
[[nodiscard]] std::shared_ptr<const RecordSources> record_sources(std::span<const ChatMessage> messages, std::shared_ptr<const Tokenizer> tokenizer) {
    std::vector<std::string_view> texts;
    for (const ChatMessage& message : messages) {
        for (const MessagePart& part : message.parts) {
            if (part.kind == MessagePartKind::Text) { texts.emplace_back(part.text); }
        }
    }
    return record_sources<Tokenizer>(texts, std::move(tokenizer));
}

} // namespace infernix::runtime::speculative
