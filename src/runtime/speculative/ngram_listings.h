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

// Offer the new side of each complete unified diff hunk. Keep the
// original context, remove only the patch markers and never join hunks.
inline void patch_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find("@@ -") == text.npos) { return; }
    const auto range = [](std::string_view& line, std::size_t& count) {
        const auto number = [&](std::size_t& value) {
            const auto parsed = std::from_chars(line.data(), line.data() + line.size(), value);
            if (parsed.ec != std::errc{}) { return false; }
            line.remove_prefix(static_cast<std::size_t>(parsed.ptr - line.data()));
            return true;
        };
        std::size_t first = 0;
        if (!number(first)) { return false; }
        count = 1;
        if (!line.starts_with(',')) { return true; }
        line.remove_prefix(1);
        return number(count);
    };
    std::size_t before = 0, after = 0;
    std::string body;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end == text.npos ? text.size() : end + 1);
        text.remove_prefix(line.size());
        if (line.starts_with("@@ -")) {
            body.clear();
            line.remove_prefix(4);
            before = after = 0;
            std::size_t old = 0, added = 0;
            if (!range(line, old) || !line.starts_with(" +")) { continue; }
            line.remove_prefix(2);
            if (!range(line, added) || !line.starts_with(" @@") || added < 3) { continue; }
            before = old;
            after = added;
        } else if (before || after) {
            if (line.starts_with("\\ No newline at end of file")) { continue; }
            const auto mark = line.front();
            const bool take = mark == '+' || mark == ' ';
            const bool drop = mark == '-' || mark == ' ';
            if ((!take && !drop) || (take && !after) || (drop && !before)) {
                before = after = 0;
                continue;
            }
            if (take) {
                body += line.substr(1);
                --after;
            }
            if (drop) { --before; }
            if (!before && !after && body.size() >= 64) { out.push_back(std::move(body)); }
        }
    }
}

// A tool can wrap a file or command's output in JSON. Decode individual
// multiline strings only, leaving the enclosing document to the model.
inline void multiline_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find("\\n") == text.npos) { return; }
    // An instruction can precede the response on another line.
    while (!text.empty()) {
        const auto start = text.find_first_not_of(" \t\r\n");
        if (start == text.npos) { return; }
        text.remove_prefix(start);
        if (text.front() == '{' || text.front() == '[') { break; }
        const auto next = text.find('\n');
        if (next == text.npos) { return; }
        text.remove_prefix(next + 1);
    }
    for (auto at = text.find('"'); at != text.npos;) {
        auto end = at + 1;
        int lines = 0;
        for (; end < text.size() && text[end] != '"'; ++end) {
            if (text[end] == '\\' && ++end < text.size() && text[end] == 'n') { ++lines; }
        }
        if (end >= text.size()) { break; }
        if (lines >= 2 && end - at >= 64) {
            auto value = nlohmann::json::parse(text.substr(at, end - at + 1), nullptr, false);
            if (value.is_string()) { out.push_back(std::move(value.get_ref<std::string&>())); }
        }
        at = text.find('"', end + 1);
    }
}

// Keep the exact spelling and order of JSON values. Only indentation
// and whitespace outside quoted strings may disappear from this source.
inline void compact_source(std::string_view text, std::vector<std::string>& out) {
    if (text.size() < 128 || text.find('\n') == text.npos) { return; }
    const auto at = text.find_first_of("{[");
    if (at == text.npos) { return; }
    text.remove_prefix(at);
    if (std::ranges::count(text, '\n') < 3 || !nlohmann::json::accept(text)) { return; }
    std::string compact;
    bool quoted = false, escaped = false;
    for (const auto c : text) {
        if (escaped) {
            escaped = false;
        } else if (c == '"') {
            quoted = !quoted;
        } else if (quoted) {
            escaped = c == '\\';
        } else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            continue;
        }
        compact += c;
    }
    if (compact.size() >= 64) { out.push_back(std::move(compact)); }
}

// A fenced snippet copied out of a surrounding block often loses a
// common indent. Keep relative indentation, tabs and terminal newlines.
inline void dedented_sources(std::string_view text, std::vector<std::string>& out) {
    while (true) {
        const auto fence = text.find("```");
        if (fence == text.npos) { return; }
        const auto first = text.find('\n', fence + 3);
        if (first == text.npos) { return; }
        text.remove_prefix(first + 1);
        const auto end = text.find("\n```");
        if (end == text.npos) { return; }
        const auto block = text.substr(0, end + 1);
        text.remove_prefix(end + 4);
        if (block.size() < 64 || std::ranges::count(block, '\n') < 3) { continue; }
        const auto lines = [&](auto visit) {
            auto rest = block;
            while (!rest.empty()) {
                const auto width = rest.find('\n') + 1;
                visit(rest.substr(0, width));
                rest.remove_prefix(width);
            }
        };
        std::optional<std::string_view> indent;
        lines([&](std::string_view line) {
            const auto width = line.find_first_not_of(" \t\r\n");
            if (width == line.npos) { return; }
            const auto here = line.substr(0, width);
            if (!indent) { indent = here; }
            else {
                const auto common = std::ranges::mismatch(*indent, here).in1;
                *indent = indent->substr(0, static_cast<std::size_t>(common - indent->begin()));
            }
        });
        if (!indent || indent->empty()) { continue; }
        std::string body;
        lines([&](std::string_view line) {
            body += line.starts_with(*indent) ? line.substr(indent->size()) : line;
        });
        out.push_back(std::move(body));
    }
}

// Generate the optional sources in their reply spellings. A JSON result
// already contains the escaped form of its multiline strings.
inline std::vector<std::string> listing_sources(std::string_view text, ChatRole role, ListingText spelling) {
    std::vector<std::string> out;
    if (role == ChatRole::Tool) {
        std::string plain;
        out = ngram_numbered_sources(text, spelling == ListingText::JsonString ? &plain : nullptr);
        if (plain.size() >= 64 && plain.find_first_of("\n\"\\\t") != std::string::npos) {
            out.insert(out.begin(), std::move(plain));
        }
    }
    if (spelling == ListingText::JsonString) {
        for (auto& source : out) {
            source = nlohmann::json(std::move(source)).dump(-1, ' ', false, nlohmann::json::error_handler_t::ignore);
            source = source.substr(1, source.size() - 2);
        }
    }
    if (role == ChatRole::User || role == ChatRole::Tool) {
        patch_sources(text, out);
        multiline_sources(text, out);
        compact_source(text, out);
        dedented_sources(text, out);
    }
    return out;
}

// Tokenize at most 'most' tokens across messages. Prefer recent messages
// when space is short, then return the sources in conversation order.
template <class Encode>
[[nodiscard]] std::vector<std::vector<TokenId>> message_listings(std::span<const ChatMessage> messages, std::size_t most,
                                                                 ListingText spelling, Encode&& encode) {
    std::vector<std::vector<std::vector<TokenId>>> results;
    for (const ChatMessage& message : std::views::reverse(messages)) {
        if (!most) { break; }
        if (message.role != ChatRole::Tool && message.role != ChatRole::User) { continue; }
        for (const MessagePart& part : std::views::reverse(message.parts)) {
            if (!most) { break; }
            if (part.kind != MessagePartKind::Text) { continue; }
            auto sources = listing_sources(part.text, message.role, spelling);
            if (sources.empty()) { continue; }
            auto& result = results.emplace_back();
            for (std::string& text : sources) {
                if (most == 0) { break; }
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
