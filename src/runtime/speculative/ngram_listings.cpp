#include "runtime/speculative/ngram_listings.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <limits>
#include <optional>

namespace infernix::runtime::speculative {

std::vector<std::string> ngram_numbered_sources(std::string_view text, std::string* plain) {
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

namespace {

// Offer both sides of each complete unified diff hunk. Keep the
// original context, remove only the patch markers and never join hunks.
void patch_sources(std::string_view text, std::vector<std::string>& out) {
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
    std::string body, original;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end == text.npos ? text.size() : end + 1);
        text.remove_prefix(line.size());
        if (line.starts_with("@@ -")) {
            body.clear();
            original.clear();
            line.remove_prefix(4);
            before = after = 0;
            std::size_t old = 0, added = 0;
            if (!range(line, old) || !line.starts_with(" +")) { continue; }
            line.remove_prefix(2);
            if (!range(line, added) || !line.starts_with(" @@") || (added < 3 && old < 3)) { continue; }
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
            if (drop) {
                original += line.substr(1);
                --before;
            }
            if (!before && !after) {
                const bool changed = body != original;
                if (body.size() >= 64) { out.push_back(std::move(body)); }
                if (changed && original.size() >= 64) { out.push_back(std::move(original)); }
            }
        }
    }
}

// A tool can wrap a file or command's output in JSON. Decode individual
// multiline strings only, leaving the enclosing document to the model.
void multiline_sources(std::string_view text, std::vector<std::string>& out) {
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
void compact_source(std::string_view text, std::vector<std::string>& out) {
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
void dedented_sources(std::string_view text, std::vector<std::string>& out) {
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
        std::string body, original;
        lines([&](std::string_view line) {
            body += line.starts_with(*indent) ? line.substr(indent->size()) : line;
        });
        out.push_back(std::move(body));
    }
}

// Only propose a second spelling of a small single-line document.
// A line array often represents a file. For a JSON object, keep every
// lexeme (including escapes, exponents and duplicate keys) intact.
void document_source(std::string_view text, std::vector<std::string>& out) {
    const auto at = text.find_first_of("[{");
    if (at == text.npos) { return; }
    text.remove_prefix(at);
    text = text.substr(0, text.find_last_not_of(" \t\r\n") + 1);
    if (text.find('\n') != text.npos) { return; }
    if (text.front() == '[') {
        if (text.find("\",") == text.npos || text.find('{') != text.npos) { return; }
        const auto list = nlohmann::json::parse(text, nullptr, false);
        if (!list.is_array() || list.size() < 4) { return; }
        std::string lines;
        for (const auto& line : list) {
            if (!line.is_string()) { return; }
            lines += line.get_ref<const std::string&>();
            lines += '\n';
        }
        if (lines.size() >= 96) { out.push_back(std::move(lines)); }
        return;
    }
    if (std::ranges::count(text, ':') < 4 || !nlohmann::json::accept(text)) { return; }
    std::string formatted;
    int depth = 0;
    const auto newline = [&] {
        formatted += '\n';
        formatted.append(2 * depth, ' ');
    };
    bool quoted = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quoted) {
            formatted += c;
            if (c == '\\') { formatted += text[++i]; }
            else if (c == '"') { quoted = false; }
        } else if (c == '[' || c == '{') {
            formatted += c;
            const auto next = text.find_first_not_of(" \t\r", i + 1);
            if (text[next] == ']' || text[next] == '}') {
                formatted += text[next];
                i = next;
            } else {
                if (++depth > 16) { return; }
                newline();
            }
        } else if (c == ']' || c == '}') {
            --depth;
            newline();
            formatted += c;
        } else if (c == ',') {
            formatted += c;
            newline();
        } else if (c == ':') {
            formatted += ": ";
        } else if (c != ' ' && c != '\t' && c != '\r') {
            formatted += c;
            quoted = c == '"';
        }
        if (formatted.size() > 65536) { return; }
    }
    out.push_back(std::move(formatted));
}

// Copy contiguous runs of quoted mail or search results. Keep file
// boundaries, nesting, indentation and the presence of a final newline.
void excerpt_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find("> ") == text.npos && text.find(':') == text.npos) { return; }
    std::string run;
    std::string_view key;
    int count = 0;
    const auto flush = [&] {
        if (count >= 3 && run.size() >= 96) { out.push_back(std::move(run)); }
        run.clear();
        count = 0;
    };
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end == text.npos ? end : end + 1);
        text.remove_prefix(line.size());
        std::string_view prefix;
        if (line.starts_with("> ")) {
            prefix = line.substr(0, 2);
            line.remove_prefix(2);
        } else {
            const auto colon = line.find(':');
            if (colon && colon != line.npos && line.substr(0, colon).find_first_of("./\\") != line.npos) {
                std::uint32_t number = 0;
                const auto last = line.data() + line.size();
                const auto [ptr, error] = std::from_chars(line.data() + colon + 1, last, number);
                if (error == std::errc{} && ptr != last && *ptr == ':') {
                    prefix = line.substr(0, colon);
                    line.remove_prefix(ptr + 1 - line.data());
                }
            }
        }
        if (prefix != key) { flush(); }
        key = prefix;
        if (!key.empty()) {
            ++count;
            run += line;
        }
    }
    flush();
}

// Paragraphs copied from mail or fixed-width documents. Join soft
// breaks within a run, never across a blank line or a new block.
void paragraph_sources(std::string_view text, std::vector<std::string>& out) {
    std::string run;
    int count = 0;
    const auto flush = [&] {
        if (count >= 4 && run.size() >= 192) { out.push_back(std::move(run)); }
        run.clear();
        count = 0;
    };
    while (!text.empty()) {
        const auto n = std::min(text.find('\n'), text.size());
        auto line = text.substr(0, n);
        text.remove_prefix(n < text.size() ? n + 1 : n);
        if (line.ends_with('\r')) { line.remove_suffix(1); }
        if (line.empty() || line.size() > 100 || line.find_first_of("\t<>[]{}|=") != line.npos ||
            (line.front() >= '0' && line.front() <= '9') || line.front() == ' ' || line.front() == '#' || line.starts_with("- ") || line.ends_with("  ")) {
            flush();
            continue;
        }
        if (!run.empty()) { run += ' '; }
        run += line;
        ++count;
        if (line.size() < 40 || line.find(' ') == line.npos) { flush(); }
    }
    flush();
}

// A timestamped log, optionally including a fraction of a second.
// Require the entire prefix, including the level, before removing it.
std::string_view log_message(std::string_view line) {
    if (line.size() < 25) { return {}; }
    constexpr std::string_view pattern = "0000-00-00T00:00:00";
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '0' ? line[i] < '0' || line[i] > '9' : line[i] != pattern[i]) { return {}; }
    }
    line.remove_prefix(pattern.size());
    if (line.starts_with('.')) {
        const auto end = line.find_first_not_of("0123456789", 1);
        if (end < 2 || end > 10) { return {}; }
        line.remove_prefix(end);
    }
    if (!line.starts_with("Z ")) { return {}; }
    line.remove_prefix(2);
    for (std::string_view level : {"INFO ", "DEBUG ", "ERROR ", "WARN ", "TRACE ", "WARNING "}) {
        if (line.starts_with(level)) { return line.substr(level.size()); }
    }
    return {};
}

// Source lines from project notes and diagnostics. Each run supplies a
// single spelling. A checked item is omitted from a pending work list.
void line_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find('\n') == text.npos) { return; }
    paragraph_sources(text, out);
    enum class Kind { None, Log, Tasks, Links };
    Kind active = Kind::None;
    std::string run;
    int rows = 0;
    const auto flush = [&] {
        if (rows >= 4 && run.size() >= 96) { out.push_back(std::move(run)); }
        run.clear();
        rows = 0;
    };
    while (!text.empty()) {
        const auto n = std::min(text.size(), text.find('\n'));
        auto line = text.substr(0, n);
        text.remove_prefix(n == text.size() ? n : n + 1);
        if (line.ends_with('\r')) { line.remove_suffix(1); }
        Kind kind = Kind::None;
        std::string_view take;
        if (line.starts_with("- [ ] ") || line.starts_with("- [x] ") || line.starts_with("- [X] ")) {
            kind = Kind::Tasks;
            if (line[3] == ' ') { take = line.substr(6); }
        } else if (const auto message = log_message(line); !message.empty()) {
            kind = Kind::Log;
            take = message;
        } else {
            if (line.starts_with("- ") || line.starts_with("* ")) { line.remove_prefix(2); }
            const auto at = line.find("](");
            if (line.starts_with('[') && line.ends_with(')') && at != line.npos && at + 2 < line.size()) {
                const auto url = line.substr(at + 2, line.size() - at - 3);
                if ((url.starts_with("https://") || url.starts_with("http://")) && url.find_first_of(" \t") == url.npos) {
                    kind = Kind::Links;
                    take = url;
                }
            }
        }
        if (active != kind) { flush(); }
        active = kind;
        if (!take.empty()) {
            run += take;
            run += '\n';
            ++rows;
        }
    }
    flush();
}

// Strip only well-formed SGR style controls, never cursor motion.
void terminal_source(std::string_view text, std::vector<std::string>& out) {
    auto at = text.find("\x1b[");
    if (at == text.npos) { return; }
    int styles = 0;
    std::string plain;
    do {
        const auto stop = text.find_first_not_of("0123456789;:", at + 2);
        if (stop == text.npos || text[stop] != 'm') { return; }
        plain += text.substr(0, at);
        text.remove_prefix(stop + 1);
        ++styles;
        at = text.find("\x1b[");
    } while (at != text.npos);
    plain += text;
    if (styles >= 4 && plain.size() >= 96) { out.push_back(std::move(plain)); }
}

} // namespace

// Generate the optional sources in their reply spellings. A JSON result
// already contains the escaped form of its multiline strings.
std::vector<std::string> listing_sources(std::string_view text, ChatRole role, ListingText spelling) {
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
        if (text.size() >= 128 && text.size() <= 65536) {
            document_source(text, out);
            excerpt_sources(text, out);
            terminal_source(text, out);
            line_sources(text, out);
        }
    }
    return out;
}

} // namespace infernix::runtime::speculative
