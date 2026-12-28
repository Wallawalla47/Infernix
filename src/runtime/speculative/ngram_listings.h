#pragma once

// A file read through an agent's tool usually comes back with its lines numbered, and what the model then writes (an edit's
// old and new text) copies the lines without the numbers: a copy from the prompt ends at every line. The listings without
// their numbers are copy sources of their own, never part of the prompt. Where a call's arguments are JSON, the text of a
// plain result (cat, grep, a diff) is spelled otherwise in them, a line break as `\n`: it is a source in that spelling.

#include "infernix/types/basic.h"
#include "infernix/types/prompt.h"
#include "runtime/speculative/record_predictor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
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
inline std::vector<std::string> ngram_numbered_sources(std::string_view text, std::string* plain = nullptr) {
    struct Line {
        std::uint64_t number;
        std::string_view body;
        std::string_view style;
    };

    const auto parse = [](std::string_view line) -> std::optional<Line> {
        while (!line.empty() && line.front() == ' ') { line.remove_prefix(1); }
        if (!line.empty() && line.front() == 'L') { line.remove_prefix(1); }
        std::uint64_t number = 0;
        const auto parsed    = std::from_chars(line.data(), line.data() + line.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr == line.data()) { return std::nullopt; }
        auto rest = line.substr(static_cast<std::size_t>(parsed.ptr - line.data()));
        for (std::string_view delimiter : {": ", "\t", "\xe2\x86\x92", " | ", "| "}) {
            if (rest.starts_with(delimiter)) {
                return Line{number, rest.substr(delimiter.size()), delimiter};
            }
        }
        return std::nullopt;
    };
    std::vector<std::string> sources;
    std::string run;
    std::string_view lines; // the run's lines as they stand
    std::uint64_t previous = 0;
    std::string_view style;
    std::size_t count = 0;
    const auto flush  = [&] {
        if (count >= 3) {
            sources.push_back(std::move(run));
        } else if (count != 0 && plain != nullptr) {
            plain->append(lines);
        }
        run.clear();
        lines = {};
        count = 0;
    };
    while (!text.empty()) {
        auto length        = text.find('\n');
        const bool newline = length != std::string_view::npos;
        if (!newline) { length = text.size(); }
        const auto parsed           = parse(text.substr(0, length));
        const std::string_view line = text.substr(0, length + (newline ? 1 : 0));
        if (!parsed) {
            flush();
            if (plain != nullptr) { plain->append(line); }
        } else {
            if (count != 0 && (previous == std::numeric_limits<std::uint64_t>::max() ||
                               parsed->number != previous + 1 || parsed->style != style)) {
                flush();
            }
            run.append(parsed->body);
            if (newline) { run.push_back('\n'); }
            previous = parsed->number;
            style    = parsed->style;
            lines    = count == 0 ? line : std::string_view(lines.data(), lines.size() + line.size());
            ++count;
        }
        text.remove_prefix(length + (newline ? 1 : 0));
    }
    flush();
    return sources;
}

// How the model writes a tool call's text arguments, which the sources must spell alike.
enum class ListingText : std::uint8_t { Raw, JsonString };

// The copy sources of a conversation's tool messages: the numbered listings and, for JsonString, the rest of each result
// where its spelling differs. Tokenized by `encode(text, most)` (at most `most` tokens), at most `most` tokens in all: where that
// is too few for every result, the oldest are left out. In the conversation's order.
template <class Encode>
[[nodiscard]] std::vector<std::vector<TokenId>> tool_listings(std::span<const ChatMessage> messages, std::size_t most,
                                                              ListingText spelling, Encode&& encode) {
    std::vector<std::vector<std::vector<TokenId>>> results; // the newest first
    for (const ChatMessage& message : std::views::reverse(messages)) {
        if (message.role != ChatRole::Tool) { continue; }
        for (const MessagePart& part : std::views::reverse(message.parts)) {
            if (part.kind != MessagePartKind::Text) { continue; }
            std::string plain;
            std::vector<std::string> sources = ngram_numbered_sources(part.text, spelling == ListingText::JsonString ? &plain : nullptr);
            // A copy starts behind a match of some tokens: a listing's heading or a one-line answer is too short for one.
            constexpr std::size_t kPlainSource = 64;
            if (plain.size() >= kPlainSource && plain.find_first_of("\n\"\\\t") != std::string::npos) {
                sources.insert(sources.begin(), std::move(plain));
            }
            auto& result = results.emplace_back();
            for (std::string& text : sources) {
                if (most == 0) { break; }
                if (spelling == ListingText::JsonString) {
                    // The string's inside; bytes that are not UTF-8 have no JSON spelling to copy.
                    text = nlohmann::json(std::move(text)).dump(-1, ' ', false, nlohmann::json::error_handler_t::ignore);
                    text = text.substr(1, text.size() - 2);
                }
                std::vector<TokenId> tokens = encode(std::string_view(text), most);
                if (tokens.empty()) { continue; }
                most -= tokens.size();
                result.push_back(std::move(tokens));
            }
        }
    }
    std::vector<std::vector<TokenId>> out;
    for (auto& result : std::views::reverse(results)) { std::ranges::move(result, std::back_inserter(out)); }
    return out;
}

// What the record predictor (record_predictor.h) needs: the conversation's texts that may hold lists of records, the latest last, at
// most `most` bytes, and the tokenizer.
template <class Tokenizer>
[[nodiscard]] std::shared_ptr<const RecordSources> record_sources(std::span<const std::string_view> texts, std::shared_ptr<const Tokenizer> tokenizer,
                                                                  std::size_t most = std::size_t{4} << 20U) {
    auto out    = std::make_shared<RecordSources>();
    out->bytes  = [tokenizer](TokenId token) { return tokenizer->is_special_token(token) ? std::string_view{} : tokenizer->decode_token_bytes(token); };
    out->encode = [tokenizer](std::string_view text) { return tokenizer->encode(text, {.parse_added_tokens = false}); };
    for (const std::string_view text : std::views::reverse(texts)) {
        if (text.size() > most || !may_hold_records(text)) { continue; }
        most -= text.size();
        out->texts.emplace_back(text);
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
