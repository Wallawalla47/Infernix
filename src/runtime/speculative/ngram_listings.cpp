#include "runtime/speculative/ngram_listings.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <functional>
#include <limits>
#include <new>
#include <optional>

namespace infernix::runtime::speculative {

std::shared_ptr<const ListingCache::Entry> ListingCache::find(std::string_view text, ChatRole role, ListingText spelling) const {
    if (text.size() < 128 || text.size() > kBytes) { return {}; }
    const auto slot = std::hash<std::string_view>{}(text) % kSlots;
    std::shared_ptr<const Entry> hit;
    {
        const std::lock_guard lock(mutex_);
        hit = slots_[slot];
    }
    return hit && hit->role == role && hit->spelling == spelling && hit->text == text ? hit : nullptr;
}

void ListingCache::remember(std::string_view text, ChatRole role, ListingText spelling, const Tokens& tokens, std::size_t count) {
    if (text.size() < 128 || text.size() + count * sizeof(TokenId) + tokens.size() * sizeof(Tokens::value_type) > kBytes) { return; }
    const auto slot = std::hash<std::string_view>{}(text) % kSlots;
    std::shared_ptr<const Entry> entry;
    try {
        entry = std::make_shared<const Entry>(Entry{role, spelling, std::string(text), tokens, count});
    } catch (const std::bad_alloc&) {
        // Publication is optional. The caller has already encoded the sources.
        return;
    }
    const std::lock_guard lock(mutex_);
    slots_[slot].swap(entry);
}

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
// multiline strings and embedded JSON documents for optional proposals.
void embedded_sources(std::string_view text, std::vector<std::string>& out) {
    const bool nested = text.size() <= 65536 && text.find("\\\"") != text.npos;
    if (!nested && text.find("\\n") == text.npos) { return; }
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
        const bool document = nested && (text[at + 1] == '{' || text[at + 1] == '[');
        if ((lines >= 2 || document) && end - at >= 64) {
            auto value = nlohmann::json::parse(text.substr(at, end - at + 1), nullptr, false);
            if (value.is_string()) {
                auto& bytes = value.get_ref<std::string&>();
                if (lines >= 2 || nlohmann::json::accept(bytes)) { out.push_back(std::move(bytes)); }
            }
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
void fenced_sources(std::string_view text, std::vector<std::string>& out, bool escape) {
    const bool small = text.size() <= 65536;
    std::string_view language;
    std::string combined;
    int blocks = 0;
    const auto finish = [&] {
        if (blocks >= 2 && combined.size() >= 128) { out.push_back(std::move(combined)); }
        combined.clear();
        blocks = 0;
    };
    while (true) {
        const auto fence = text.find("```");
        if (fence == text.npos) { finish(); return; }
        const auto first = text.find('\n', fence + 3);
        if (first == text.npos) { return; }
        const auto tag = text.substr(fence + 3, first - fence - 3);
        text.remove_prefix(first + 1);
        const auto end = text.find("\n```");
        if (end == text.npos) { return; }
        const auto block = text.substr(0, end + 1);
        text.remove_prefix(end + 4);
        if (small && !tag.empty()) {
            if (tag != language) { finish(); }
            language = tag;
            combined += block;
            ++blocks;
        } else if (blocks) {
            finish();
        }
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
        if (escape && small && block.find_first_of("\"\\") != block.npos) {
            auto body = block;
            body.remove_suffix(1);
            auto quoted = nlohmann::json(std::string(body)).dump(-1, ' ', false, nlohmann::json::error_handler_t::ignore);
            out.emplace_back(quoted, 1, quoted.size() - 2);
        }
        if (!indent || indent->empty()) { continue; }
        std::string body;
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

// These are alternate spellings for speculative copying only. Keep
// punctuation and line endings outside the recognized spans intact.
std::string_view next_line(std::string_view& text) noexcept {
    const auto end = text.find('\n');
    const auto line = text.substr(0, end == text.npos ? end : end + 1);
    text.remove_prefix(line.size());
    return line;
}

// A file shared by a Windows editor can be reproduced with Unix
// line breaks. Isolated carriage returns stay in place.
void unix_source(std::string_view text, std::vector<std::string>& out) {
    auto at = text.find("\r\n");
    if (at == text.npos) { return; }
    std::string normalized;
    int count = 0;
    do {
        normalized += text.substr(0, at);
        normalized += '\n';
        text.remove_prefix(at + 2);
        ++count;
        at = text.find("\r\n");
    } while (at != text.npos);
    if (count >= 4) {
        normalized += text;
        out.push_back(std::move(normalized));
    }
}

// Expand only leading tabs, respecting the current column. An
// embedded tab in a literal is not part of the indentation.
void tab_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find('\t') == text.npos) { return; }
    std::string spaces;
    int count = 0;
    while (!text.empty()) {
        auto line = next_line(text);
        std::size_t column = 0;
        bool tab = false;
        while (!line.empty() && (line.front() == '\t' || line.front() == ' ')) {
            if (line.front() == '\t') { tab = true; column += 4 - column % 4; }
            else { ++column; }
            line.remove_prefix(1);
        }
        count += tab;
        if (spaces.size() + column + line.size() > 65536) { return; }
        spaces.append(column, ' ');
        spaces += line;
    }
    if (count >= 3) { out.push_back(std::move(spaces)); }
}

// Python's primary and continuation prompts mark the input of a
// session. Omit the expression values printed between commands.
void interpreter_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find(">>> ") == text.npos) { return; }
    int count = 0;
    bool continuation = false;
    std::string commands;
    while (!text.empty()) {
        const auto line = next_line(text);
        if (line.starts_with(">>> ")) {
            ++count;
            continuation = true;
        } else if (!continuation || !line.starts_with("... ")) {
            continuation = false;
            continue;
        }
        commands += line.substr(4);
    }
    if (count >= 3 && commands.size() >= 96) { out.push_back(std::move(commands)); }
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

void uncommented_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find(" //") == text.npos && text.find(" #") == text.npos) { return; }
    std::string code;
    int removed = 0;
    while (!text.empty()) {
        const auto line = next_line(text);
        char quote = 0;
        std::size_t end = line.size();
        for (std::size_t i = 0; i < line.size(); ++i) {
            const auto c = line[i];
            if (quote) {
                if (c == '\\') { ++i; }
                else if (c == quote) { quote = 0; }
            } else if (c == '"' || c == '\'') {
                quote = c;
            } else if (i && (line[i - 1] == ' ' || line[i - 1] == '\t') &&
                       (c == '#' || line.substr(i).starts_with("//"))) {
                const auto last = line.substr(0, i).find_last_not_of(" \t");
                if (last != line.npos) { end = last + 1; }
                break;
            }
        }
        code += line.substr(0, end);
        if (end < line.size()) {
            ++removed;
            if (line.ends_with("\r\n")) { code += '\r'; }
            if (line.ends_with('\n')) { code += '\n'; }
        }
    }
    if (removed >= 3 && code.size() >= 96) { out.push_back(std::move(code)); }
}

// Preserve running prose, including whitespace between inline links.
void link_text_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find("](http") == text.npos) { return; }
    std::string prose;
    int links = 0;
    for (auto pos = text.find('['); pos != text.npos; pos = text.find('[')) {
        prose += text.substr(0, pos);
        text.remove_prefix(pos + 1);
        const auto end = text.find_first_of("[]\n");
        if (end == text.npos) { return; }
        auto target = text.substr(end);
        if (target.starts_with("](https://") || target.starts_with("](http://")) {
            const auto stop = target.find_first_of(") \t\n", 2);
            if (stop != target.npos && target[stop] == ')') {
                prose += text.substr(0, end);
                text.remove_prefix(end + stop + 1);
                ++links;
                continue;
            }
        }
        prose += '[';
    }
    if (links >= 3) {
        prose += text;
        if (prose.size() >= 96) { out.push_back(std::move(prose)); }
    }
}

void entity_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find('&') == text.npos) { return; }
    std::string decoded;
    int changes = 0;
    for (auto pos = text.find('&'); pos != text.npos; pos = text.find('&')) {
        decoded += text.substr(0, pos);
        text.remove_prefix(pos + 1);
        const auto stop = text.substr(0, 8).find(';');
        const auto name = text.substr(0, stop);
        char plain = 0;
        if (stop != text.npos) {
            if (name == "lt") { plain = '<'; }
            if (name == "gt") { plain = '>'; }
            if (name == "amp") { plain = '&'; }
            if (name == "quot") { plain = '"'; }
            if (name == "apos" || name == "#39" || name == "#x27") { plain = '\''; }
        }
        if (plain) {
            decoded += plain;
            text.remove_prefix(stop + 1);
            ++changes;
        } else {
            decoded += '&';
        }
    }
    if (changes >= 4) {
        decoded += text;
        out.push_back(std::move(decoded));
    }
}

// A complete two-way conflict gives two candidate files. Never mix
// sections or guess the missing side of an incomplete hunk.
void conflict_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find("<<<<<<< ") == text.npos) { return; }
    enum class Side { Both, Left, Right };
    Side side = Side::Both;
    std::string left, right;
    int resolved = 0;
    while (!text.empty()) {
        const auto line = next_line(text);
        if (line.starts_with("<<<<<<< ")) {
            if (side != Side::Both) { return; }
            side = Side::Left;
        } else if (line == "=======\n" || line == "=======\r\n") {
            if (side != Side::Left) { return; }
            side = Side::Right;
        } else if (line.starts_with(">>>>>>> ")) {
            if (side != Side::Right) { return; }
            side = Side::Both;
            ++resolved;
        } else {
            if (line.starts_with("||||||| ")) { return; }
            if (side != Side::Right) { left += line; }
            if (side != Side::Left) { right += line; }
        }
    }
    if (!resolved || side != Side::Both) { return; }
    if (left.size() >= 96) { out.push_back(std::move(left)); }
    if (right.size() >= 96) { out.push_back(std::move(right)); }
}

// SubRip transcript, preserving the line breaks inside every cue.
void subtitle_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find(" --> ") == text.npos) { return; }
    auto clean = [](std::string_view line) {
        while (line.ends_with('\n') || line.ends_with('\r')) { line.remove_suffix(1); }
        return line;
    };
    std::string body;
    int cues = 0;
    while (!text.empty()) {
        const auto number = clean(next_line(text));
        if (number.empty()) { continue; }
        if (number.find_first_not_of("0123456789") != number.npos) {
            if (cues) { return; }
            continue;
        }
        const auto stamp = clean(next_line(text));
        constexpr std::string_view form = "00:00:00,000 --> 00:00:00,000";
        if (stamp.size() != form.size()) { return; }
        for (std::size_t j = 0; j < form.size(); ++j) {
            if (form[j] == '0' ? stamp[j] < '0' || stamp[j] > '9' : stamp[j] != form[j]) { return; }
        }
        const auto before = body.size();
        while (!text.empty()) {
            const auto line = next_line(text);
            if (clean(line).empty()) { break; }
            body += line;
        }
        if (body.size() == before) { return; }
        ++cues;
    }
    if (cues >= 3 && body.size() >= 96) { out.push_back(std::move(body)); }
}

// Pasted prose and documents can turn up again in a reply with
// formatting removed. Keep the original spellings between markers.
void inline_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find("**") == text.npos && text.find('`') == text.npos) { return; }
    std::string body;
    int pairs = 0;
    while (!text.empty()) {
        const auto at = text.find_first_of("*`");
        if (at == text.npos) { break; }
        body += text.substr(0, at);
        text.remove_prefix(at);
        const auto width = text.starts_with("**") ? 2U : 1U;
        const auto marker = text.substr(0, width);
        text.remove_prefix(width);
        if (text.empty() || text.front() == ' ' || text.starts_with(marker)) { return; }
        const auto end = text.find_first_of("*`\n");
        if (end == text.npos || !end || !text.substr(end).starts_with(marker)) { return; }
        body += text.substr(0, end);
        text.remove_prefix(end + width);
        ++pairs;
    }
    if (pairs >= 3) { body += text; out.push_back(std::move(body)); }
}

void paragraph_text_source(std::string_view text, std::vector<std::string>& out) {
    std::string body;
    int paragraphs = 0;
    for (auto pos = text.find("<p>"); pos != text.npos; pos = text.find("<p>")) {
        text.remove_prefix(pos + 3);
        const auto end = text.find("</p>");
        if (end == text.npos) { return; }
        auto line = text.substr(0, end);
        text.remove_prefix(end + 4);
        if (paragraphs++) { body += "\n\n"; }
        for (auto at = line.find('<'); at != line.npos; at = line.find('<')) {
            const auto close = line.find('>', at);
            if (close == line.npos) { return; }
            auto tag = line.substr(at + 1, close - at - 1);
            if (tag.starts_with('/')) { tag.remove_prefix(1); }
            if (tag != "b" && tag != "i" && tag != "strong" && tag != "em" && tag != "span" && tag != "code") { return; }
            body += line.substr(0, at);
            line.remove_prefix(close + 1);
        }
        body += line;
    }
    if (paragraphs >= 2 && body.size() >= 96) { out.push_back(std::move(body)); }
}

void citation_source(std::string_view text, std::vector<std::string>& out) {
    std::string body;
    int citations = 0;
    for (auto pos = text.find(" ["); pos != text.npos; pos = text.find(" [")) {
        body += text.substr(0, pos);
        text.remove_prefix(pos + 2);
        const auto end = text.find_first_not_of("0123456789");
        if (end == text.npos || end == 0 || end > 4 || text[end] != ']' || text.substr(end + 1).starts_with('(')) { return; }
        text.remove_prefix(end + 1);
        ++citations;
    }
    if (citations >= 3) { body += text; out.push_back(std::move(body)); }
}

void heading_source(std::string_view text, std::vector<std::string>& out) {
    if (text.find("\n#") == text.npos) { return; }
    std::string titles;
    int headings = 0;
    bool fenced = false;
    while (!text.empty()) {
        const auto line = next_line(text);
        if (line.starts_with("```")) { fenced = !fenced; }
        if (fenced || !line.starts_with('#')) { continue; }
        const auto at = line.find_first_not_of('#');
        if (at <= 6 && line[at] == ' ' && at + 2 < line.size()) {
            titles += line.substr(at + 1);
            ++headings;
        }
    }
    if (headings >= 4 && titles.size() >= 64) { out.push_back(std::move(titles)); }
}

void spaced_source(std::string_view text, std::vector<std::string>& out) {
    constexpr std::string_view nbsp = "\xc2\xa0";
    if (text.find(nbsp) == text.npos && text.find("  ") == text.npos) { return; }
    std::string body;
    int gaps = 0;
    bool leading = true;
    while (!text.empty()) {
        const auto space = text.starts_with(nbsp) ? 2U : text.front() == ' ' ? 1U : 0U;
        if (space) {
            if (space == 2 || (!leading && body.back() == ' ')) { ++gaps; }
            if (leading || body.back() != ' ') { body += ' '; }
            text.remove_prefix(space);
        } else {
            leading = text.front() == '\n';
            body += text.front();
            text.remove_prefix(1);
        }
    }
    if (gaps >= 6) { out.push_back(std::move(body)); }
}

void speaker_sources(std::string_view text, std::vector<std::string>& out) {
    if (text.find(": ") == text.npos || text.find('\n') == text.npos) { return; }
    struct Speaker { std::string_view name; std::string lines; int turns = 0; };
    std::vector<Speaker> speakers;
    while (!text.empty()) {
        const auto line = next_line(text);
        const auto at = line.find(": ");
        if (at < 2 || at > 24 || at + 3 >= line.size()) { continue; }
        const auto name = line.substr(0, at);
        if (name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ") != name.npos) { continue; }
        auto it = std::ranges::find(speakers, name, &Speaker::name);
        if (it == speakers.end()) {
            if (speakers.size() == 8) { return; }
            speakers.push_back({name, {}});
            it = speakers.end() - 1;
        }
        it->lines += line.substr(at + 2);
        ++it->turns;
    }
    if (speakers.size() < 2) { return; }
    for (auto& s : speakers) {
        if (s.turns >= 4 && s.lines.size() >= 96) { out.push_back(std::move(s.lines)); }
    }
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

void append_record_text(RecordSources& sources, std::string_view text, std::size_t& remaining) {
    if (text.size() > remaining) { return; }
    if (may_hold_records(text)) {
        remaining -= text.size();
        sources.texts.emplace_back(text);
    }
    if (remaining < 64 || text.find("\\n") == text.npos) { return; }
    std::vector<std::string> blocks;
    embedded_sources(text, blocks);
    for (auto& block : std::views::reverse(blocks)) {
        if (block.size() <= remaining && may_hold_records(block)) {
            remaining -= block.size();
            sources.texts.push_back(std::move(block));
        }
    }
}

// Generate the optional sources in their reply spellings. A JSON result
// already contains the escaped form of its multiline strings.
std::vector<std::string> listing_sources(std::string_view text, ChatRole role, ListingText spelling, ListingOptions options) {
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
        embedded_sources(text, out);
        compact_source(text, out);
        fenced_sources(text, out, role == ChatRole::User || spelling == ListingText::Raw);
        if (text.size() >= 128 && text.size() <= 65536) {
            document_source(text, out);
            excerpt_sources(text, out);
            terminal_source(text, out);
            line_sources(text, out);
            uncommented_source(text, out);
            link_text_source(text, out);
            entity_source(text, out);
            conflict_sources(text, out);
            subtitle_source(text, out);
            unix_source(text, out);
            tab_source(text, out);
            interpreter_source(text, out);
            if (options.emphasis) { inline_source(text, out); }
            paragraph_text_source(text, out);
            citation_source(text, out);
            heading_source(text, out);
            spaced_source(text, out);
            if (options.speakers) { speaker_sources(text, out); }
        }
    }
    return out;
}

} // namespace infernix::runtime::speculative
