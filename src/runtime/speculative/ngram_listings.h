#pragma once

// A file read through an agent's tool usually comes back with its lines numbered, and what the model then writes (an edit's
// old and new text) copies the lines without the numbers: a copy from the prompt ends at every line. The listings without
// their numbers are copy sources of their own, never part of the prompt.

#include "infernix/types/basic.h"
#include "infernix/types/prompt.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::runtime::speculative {

// Called only for tool-result text. Recognize consecutive numbered runs, never
// rewrite target messages. Preserve code indentation after exactly one separator.
inline std::vector<std::string> ngram_numbered_sources(std::string_view text) {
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
    std::uint64_t previous = 0;
    std::string_view style;
    std::size_t count = 0;
    const auto flush  = [&] {
        if (count >= 3) { sources.push_back(std::move(run)); }
        run.clear();
        count = 0;
    };
    while (!text.empty()) {
        auto length        = text.find('\n');
        const bool newline = length != std::string_view::npos;
        if (!newline) { length = text.size(); }
        const auto parsed = parse(text.substr(0, length));
        if (!parsed) {
            flush();
        } else {
            if (count != 0 && (previous == std::numeric_limits<std::uint64_t>::max() ||
                               parsed->number != previous + 1 || parsed->style != style)) {
                flush();
            }
            run.append(parsed->body);
            if (newline) { run.push_back('\n'); }
            previous = parsed->number;
            style    = parsed->style;
            ++count;
        }
        text.remove_prefix(length + (newline ? 1 : 0));
    }
    flush();
    return sources;
}

// How the model writes a tool call's text arguments, which the sources must spell alike.
enum class ListingText : std::uint8_t { Raw, JsonString };

// The numbered listings of a conversation's tool messages, tokenized by `encode(text, most)` (at most `most` tokens), at
// most `most` tokens in all.
template <class Encode>
[[nodiscard]] std::vector<std::vector<TokenId>> tool_listings(std::span<const ChatMessage> messages, std::size_t most,
                                                              ListingText spelling, Encode&& encode) {
    std::vector<std::vector<TokenId>> out;
    for (const ChatMessage& message : messages) {
        if (message.role != ChatRole::Tool) { continue; }
        for (const MessagePart& part : message.parts) {
            if (part.kind != MessagePartKind::Text) { continue; }
            for (std::string& text : ngram_numbered_sources(part.text)) {
                if (most == 0) { return out; }
                if (spelling == ListingText::JsonString) {
                    // The string's inside; bytes that are not UTF-8 have no JSON spelling to copy.
                    text = nlohmann::json(std::move(text)).dump(-1, ' ', false, nlohmann::json::error_handler_t::ignore);
                    text = text.substr(1, text.size() - 2);
                }
                std::vector<TokenId> tokens = encode(std::string_view(text), most);
                if (tokens.empty()) { continue; }
                most -= tokens.size();
                out.push_back(std::move(tokens));
            }
        }
    }
    return out;
}

} // namespace infernix::runtime::speculative
