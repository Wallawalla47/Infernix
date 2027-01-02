#include "runtime/speculative/record_predictor.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <limits>
#include <map>
#include <utility>

namespace infernix::runtime::speculative {
namespace {

bool valid_utf8(std::string_view text) noexcept {
    while (!text.empty()) {
        if (static_cast<unsigned char>(text.front()) < 0x80) {
            text.remove_prefix(1);
            continue;
        }
        utf8proc_int32_t cp{};
        const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                        static_cast<utf8proc_ssize_t>(text.size()), &cp);
        if (n <= 0) { return false; }
        text.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

constexpr std::size_t kLeastPieces = 3, kMostPieces = 512; // a record's
constexpr std::size_t kMostRecords = 20;                   // looked back
constexpr std::size_t kMostText    = std::size_t{1} << 20U; // of a reply before the reading begins anew
constexpr std::size_t kMostString  = 4096;
constexpr std::uint32_t kMostMatched = 64, kLeastMatched = 8;

constexpr std::uint64_t mix(std::uint64_t hash, std::uint64_t value) noexcept {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    hash *= 0xbf58476d1ce4e5b9ULL;
    return hash ^ (hash >> 31U);
}

std::uint64_t hash_of(std::string_view text) noexcept {
    std::uint64_t hash = 0x7265636f72647331ULL;
    for (const char c : text) { hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL; }
    return mix(hash, text.size());
}

constexpr bool digit(char c) noexcept { return c >= '0' && c <= '9'; }
constexpr bool blank(char c) noexcept { return c == ' ' || c == '\t'; }
constexpr bool letter(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || (static_cast<unsigned char>(c) & 0x80U) != 0;
}

// The end of the quoted string that begins at `at`, behind its closing quote; 0: not closed in this text, npos: it is none.
std::size_t string_end(std::string_view text, std::size_t at, std::size_t& i) noexcept {
    for (; i < text.size(); ++i) {
        if (text[i] == '\\') {
            ++i;
        } else if (text[i] == text[at]) {
            return i + 1;
        } else if (text[i] == '\n' || i - at > kMostString) {
            return std::string_view::npos;
        }
    }
    return 0;
}

// How often a line has `delimiter` outside quotes.
std::size_t cells(std::string_view line, char delimiter) noexcept {
    std::size_t count = 0;
    bool quoted       = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') { quoted = !quoted; }
        if (quoted) { continue; }
        count += c == delimiter ? 1U : 0U;
        // Commas of a sentence, or of an object, divide no cells.
        if (delimiter == ',' && (c == '{' || c == '}' || c == '[' || c == ']' || (c == ',' && i + 1 < line.size() && line[i + 1] == ' '))) { return 0; }
    }
    return count;
}

// Compare a field's words and counters in place. A cursor always points into the
// original field so a dot preceding a number still distinguishes a version.
struct Number {
    std::int64_t value = 0;
    int width = 0, decimals = 0;
    bool padded = false;
};

struct CounterReader {
    std::string_view text;
    std::size_t at = 0;

    std::string_view word() {
        const std::size_t begin = at;
        while (at < text.size() && !digit(text[at])) { ++at; }
        return text.substr(begin, at - begin);
    }

    std::optional<Number> number() {
        if (at == text.size()) { return std::nullopt; }
        const std::size_t begin = at;
        while (at < text.size() && digit(text[at])) { ++at; }
        const std::size_t end = at;
        // One point with digits on both sides makes a fraction. More are a version or an address.
        if (at + 1 < text.size() && text[at] == '.' && digit(text[at + 1]) && (begin == 0 || text[begin - 1] != '.')) {
            ++at;
            while (at < text.size() && digit(text[at])) { ++at; }
            if (at + 1 < text.size() && text[at] == '.' && digit(text[at + 1])) { at = end; }
        }
        if (at - begin > 18) { return std::nullopt; }
        Number n;
        n.width    = static_cast<int>(end - begin);
        n.decimals = at == end ? 0 : static_cast<int>(at - end - 1);
        n.padded   = n.width > 1 && text[begin] == '0';
        for (std::size_t i = begin; i < at; ++i) {
            if (digit(text[i])) { n.value = n.value * 10 + (text[i] - '0'); }
        }
        return n;
    }
};

// Ordinary decimal counting cannot carry minutes, cross month boundaries
// or roll from Z to AA. Require two identical steps in the appropriate unit.
std::optional<std::string> sequence(std::span<const std::string_view> last) {
    std::array<std::string_view, 3> values;
    const char quote = !last.front().empty() && (last.front().front() == '"' || last.front().front() == '\'') ? last.front().front() : 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto v = last[i];
        if (quote) {
            if (v.size() < 2 || v.front() != quote || v.back() != quote) { return std::nullopt; }
            v = v.substr(1, v.size() - 2);
        }
        values[i] = v;
    }
    const auto advance = [&](auto read) {
        const int a = read(values[0]), b = read(values[1]), c = read(values[2]);
        return a >= 0 && b >= 0 && c >= 0 && a - b == b - c ? a + (a - b) : -1;
    };
    const auto decimal = [](std::string_view digits) {
        int n = 0;
        for (char ch : digits) {
            if (!digit(ch)) { return -1; }
            n = 10 * n + (ch - '0');
        }
        return n;
    };
    const auto two = [](unsigned n) { return std::to_string(100U + n).substr(1); };
    std::string out;
    if (values[0].size() == 5 && values[0][2] == ':') {
        const int minutes = advance([&](std::string_view v) {
            if (v.size() != 5 || v[2] != ':') { return -1; }
            const int h = decimal(v.substr(0, 2)), m = decimal(v.substr(3));
            return h >= 0 && h < 24 && m >= 0 && m < 60 ? h * 60 + m : -1;
        });
        if (minutes < 0 || minutes >= 1440) { return std::nullopt; }
        out = two(static_cast<unsigned>(minutes / 60)) + ":" + two(static_cast<unsigned>(minutes % 60));
    } else if (values[0].size() == 10 && values[0][4] == '-') {
        using namespace std::chrono;
        constexpr sys_days origin = year{1000}/1/1;
        const int days_after = advance([&](std::string_view v) {
            if (v.size() != 10 || v[4] != '-' || v[7] != '-') { return -1; }
            const int y = decimal(v.substr(0, 4)), m = decimal(v.substr(5, 2)), d = decimal(v.substr(8));
            if (y < 1000 || m < 1 || d < 1) { return -1; }
            const auto date = year{y}/m/d;
            return date.ok() ? static_cast<int>((sys_days{date} - origin).count()) : -1;
        });
        if (days_after < 0 || days_after > (sys_days{year{9999}/12/31} - origin).count()) { return std::nullopt; }
        const year_month_day date{origin + days{days_after}};
        out = std::to_string(int(date.year())) + "-" + two(unsigned(date.month())) + "-" + two(unsigned(date.day()));
    } else if (!values[0].empty() && values[0].size() <= 3 && values[0].front() >= 'A' && values[0].front() <= 'Z') {
        int column = advance([](std::string_view v) {
            if (v.empty() || v.size() > 3) { return -1; }
            int n = 0;
            for (char c : v) {
                if (c < 'A' || c > 'Z') { return -1; }
                n = n * 26 + (c - 'A' + 1);
            }
            return n;
        });
        if (column <= 0 || column > 18278) { return std::nullopt; } // ZZZ
        while (column > 0) {
            --column;
            out.push_back(static_cast<char>('A' + column % 26));
            column /= 26;
        }
        std::ranges::reverse(out);
    } else {
        return std::nullopt;
    }
    return quote ? quote + out + quote : out;
}

// The next value where the last ones' numbers go on by equal steps and all else in them stays.
std::optional<std::string> counting(std::span<const std::string_view> before) {
    const bool three = before.size() > 2;
    CounterReader a{before[0]}, b{before[1]}, c{three ? before[2] : std::string_view{}};
    std::string out;
    bool moves = false;
    for (;;) {
        const auto word = a.word();
        if (word != b.word() || (three && word != c.word())) { return std::nullopt; }
        if (a.at == a.text.size()) {
            if (!moves || b.at != b.text.size() || c.at != c.text.size()) { return std::nullopt; }
            out += word;
            return out;
        }
        const auto x = a.number(), y = b.number();
        if (!x || !y || x->decimals != y->decimals) { return std::nullopt; }
        const std::int64_t step = x->value - y->value;
        if (three) {
            const auto z = c.number();
            if (!z || z->decimals != x->decimals || y->value - z->value != step) { return std::nullopt; }
        }
        if (x->value + step < 0) { return std::nullopt; }
        moves = moves || step != 0;
        const bool padded = x->width == y->width && (x->padded || y->padded);
        const auto least = static_cast<std::size_t>(x->decimals + (padded ? x->width : 1));
        std::string digits = std::to_string(x->value + step);
        if (digits.size() < least) { digits.insert(0, least - digits.size(), '0'); }
        if (x->decimals != 0) { digits.insert(digits.size() - static_cast<std::size_t>(x->decimals), 1, '.'); }
        out += word;
        out += digits;
    }
}

// The next value where the last ones come round: each stood `round` records before as well.
std::optional<std::string> round_again(std::span<const std::string_view> before) {
    for (std::size_t round = 2; round + 2 <= before.size(); ++round) {
        bool holds = true;
        for (std::size_t k = 0; holds && k + round < before.size(); ++k) { holds = before[k] == before[k + round]; }
        if (holds) { return std::string(before[round - 1]); }
    }
    return std::nullopt;
}

// A string of the prompt's JSON as plain text; nullopt where that needs more than the simple escapes.
std::optional<std::string> plain(std::string_view escaped) {
    std::string out;
    for (std::size_t i = 0; i < escaped.size(); ++i) {
        if (escaped[i] != '\\') {
            out += escaped[i];
            continue;
        }
        if (++i == escaped.size()) { return std::nullopt; }
        switch (escaped[i]) {
        case '"':
        case '\\':
        case '/': out += escaped[i]; break;
        default: return std::nullopt; // a line break, a tab or a code point stands otherwise in a table
        }
    }
    return out;
}

// Reads one JSON value; the plain ones it holds go to `take` with their paths. False: it is none.
class ValueReader {
public:
    using Take = std::function<void(const std::string& path, std::string_view value)>;
    ValueReader(std::string_view text, std::size_t at, const Take& take) : text_(text), at_(at), take_(take) {}

    [[nodiscard]] bool read() { return value(0); }
    [[nodiscard]] std::size_t end() const noexcept { return at_; }

private:
    void space() {
        while (at_ < text_.size() && (blank(text_[at_]) || text_[at_] == '\n' || text_[at_] == '\r')) { ++at_; }
    }
    [[nodiscard]] bool next(char c) {
        space();
        if (at_ >= text_.size() || text_[at_] != c) { return false; }
        ++at_;
        return true;
    }
    [[nodiscard]] std::optional<std::string_view> string() {
        std::size_t scan = at_ + 1;
        const std::size_t end = string_end(text_, at_, scan);
        if (end == 0 || end == std::string_view::npos) { return std::nullopt; }
        const std::string_view inside = text_.substr(at_ + 1, end - at_ - 2);
        at_                           = end;
        return inside;
    }
    [[nodiscard]] bool value(int depth) {
        space();
        if (at_ >= text_.size() || depth > 8) { return false; }
        const char c = text_[at_];
        if (c == '"' || c == '\'') {
            const auto inside = string();
            if (inside) { take_(path_, *inside); }
            return inside.has_value();
        }
        if (c == '{' || c == '[') {
            const char close = c == '{' ? '}' : ']';
            ++at_;
            if (next(close)) { return true; }
            const std::size_t outer = path_.size();
            for (int i = 0;; ++i) {
                space();
                if (c == '{') {
                    if (at_ >= text_.size() || (text_[at_] != '"' && text_[at_] != '\'')) { return false; }
                    const auto name = string();
                    if (!name || !next(':')) { return false; }
                    path_ += '\x1f';
                    path_ += *name;
                } else {
                    path_ += '\x1f' + std::to_string(i);
                }
                if (!value(depth + 1)) { return false; }
                path_.resize(outer);
                if (next(close)) { return true; }
                if (!next(',')) { return false; }
            }
        }
        const std::size_t begin = at_;
        while (at_ < text_.size() && (digit(text_[at_]) || letter(text_[at_]) || text_[at_] == '-' || text_[at_] == '+' || text_[at_] == '.')) { ++at_; }
        if (at_ == begin) { return false; }
        take_(path_, text_.substr(begin, at_ - begin));
        return true;
    }

    std::string_view text_;
    std::size_t at_;
    const Take& take_;
    std::string path_;
};

// Table proposals use the same field matching as JSON. Recognize only single-line
// records, with stable column counts. A malformed row ends this candidate source.
constexpr std::size_t kTableColumns = 64;
struct TableRow {
    std::array<std::string_view, kTableColumns> fields;
    std::array<std::string_view, kTableColumns> keys; // named rows
    std::size_t count = 0;
    char delimiter = 0;
    std::string_view tag;
};

std::string_view trim_cell(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\r')) { s.remove_prefix(1); }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) { s.remove_suffix(1); }
    return s;
}

// A logfmt source can change the order of its fields. Keep the names
// until matching rows have been found. Quoted values use JSON spelling.
bool log_row(std::string_view line, TableRow& row) noexcept {
    row.delimiter = '=';
    while (!line.empty()) {
        if (row.count == kTableColumns || !letter(line.front())) { return false; }
        std::size_t i = 1;
        while (i < line.size() && (letter(line[i]) || digit(line[i]) || line[i] == '.' || line[i] == '-')) { ++i; }
        if (i > 128 || i == line.size() || line[i] != '=') { return false; }
        const auto key = line.substr(0, i);
        for (std::size_t j = 0; j < row.count; ++j) {
            if (row.keys[j] == key) { return false; }
        }
        row.keys[row.count] = key;
        line.remove_prefix(i + 1);
        if (line.empty()) { return false; }
        if (line.front() == '"') {
            std::size_t scan = 1;
            const auto end = string_end(line, 0, scan);
            if (end == 0 || end == line.npos || end == 2 || (end < line.size() && !blank(line[end]))) { return false; }
            row.fields[row.count++] = line.substr(1, end - 2);
            line.remove_prefix(end);
        } else {
            const auto end = std::min(line.size(), line.find_first_of(" \t"));
            const auto value = line.substr(0, end);
            if (end == 0 || end > kMostString || value.find_first_of("\"\\") != value.npos) { return false; }
            row.fields[row.count++] = value;
            line.remove_prefix(end);
        }
        while (!line.empty() && blank(line.front())) { line.remove_prefix(1); }
    }
    return row.count >= 2;
}

// A VALUES export has one tuple per line. Keep commas inside quoted
// literals, including SQL's doubled apostrophe.
bool tuple_row(std::string_view line, TableRow& row) noexcept {
    if (line.ends_with(',') || line.ends_with(';')) { line.remove_suffix(1); }
    if (!line.ends_with(')')) { return false; }
    line = line.substr(1, line.size() - 2);
    row.delimiter = '(';
    while (!line.empty()) {
        if (row.count == kTableColumns) { return false; }
        line = trim_cell(line);
        if (line.empty()) { return false; }
        std::size_t end = 0;
        if (line.front() == '\'') {
            for (;;) {
                const auto quote = line.find('\'', end + 1);
                if (quote == line.npos) { return false; }
                end = quote + 1;
                if (end == line.size() || line[end] != '\'') { break; }
            }
        } else {
            end = std::min(line.size(), line.find(','));
            if (line.substr(0, end).find_first_of("()'\"") != line.npos) { return false; }
        }
        auto cell = trim_cell(line.substr(0, end));
        if (cell.empty() || cell.size() > kMostString) { return false; }
        row.fields[row.count++] = cell;
        line = trim_cell(line.substr(end));
        if (line.empty()) { break; }
        if (!line.starts_with(',') || line.size() == 1) { return false; }
        line.remove_prefix(1);
    }
    return row.count >= 2;
}

// Column boundaries on a console need at least two spaces. Single
// spaces can belong to a displayed value, e.g. a city name.
bool aligned_row(std::string_view line, TableRow& row) noexcept {
    row.delimiter = ' ';
    while (!line.empty()) {
        if (row.count == kTableColumns) { return false; }
        const auto split = line.find("  ");
        auto cell = line.substr(0, split);
        if (cell.empty() || cell.size() > kMostString) { return false; }
        row.fields[row.count++] = cell;
        if (split == line.npos) { break; }
        line = trim_cell(line.substr(split));
    }
    return row.count >= 3;
}

// A simple HTML table with a row per line. Skip the header and
// reject nested markup instead of guessing the visible cell text.
bool html_row(std::string_view line, TableRow& row) noexcept {
    if (!line.ends_with("</tr>")) { return false; }
    line = trim_cell(line.substr(4, line.size() - 9));
    row.delimiter = '>';
    while (!line.empty()) {
        if (row.count == kTableColumns || !line.starts_with("<td>")) { return false; }
        line.remove_prefix(4);
        const auto end = line.find('<');
        if (end > kMostString || !line.substr(end).starts_with("</td>")) { return false; }
        row.fields[row.count++] = trim_cell(line.substr(0, end));
        line = trim_cell(line.substr(end + 5));
    }
    return row.count >= 2;
}

// In INI data a section name is another field. A blank, the next
// section or end of input terminates each run of assignments.
bool section_row(std::string_view heading, std::string_view& rest, TableRow& row) noexcept {
    if (!heading.starts_with('[')) { return false; }
    heading = trim_cell(heading);
    if (heading.size() < 3 || heading.size() > 130 || !heading.ends_with(']') ||
        heading.find_first_of(",[]", 1) != heading.size() - 1) { return false; }
    row.delimiter = '[';
    row.tag = {};
    row.keys[0] = {};
    row.fields[0] = heading.substr(1, heading.size() - 2);
    row.count = 1;
    auto tail = rest;
    while (!tail.empty() && !tail.starts_with('[')) {
        const auto n = std::min(tail.find('\n'), tail.size());
        const auto line = trim_cell(tail.substr(0, n));
        tail.remove_prefix(n + (n < tail.size()));
        if (line.empty()) { break; }
        if (line.starts_with(';') || line.starts_with('#')) { continue; }
        const auto eq = line.find('=');
        if (!eq || eq > 128 || row.count == kTableColumns) { return false; }
        const auto key = trim_cell(line.substr(0, eq));
        auto value = trim_cell(line.substr(eq + 1));
        if (value.empty() || value.size() > kMostString) { return false; }
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') { value = value.substr(1, value.size() - 2); }
        for (std::size_t i = 0; i < row.count; ++i) {
            if (row.keys[i] == key) { return false; }
        }
        row.keys[row.count] = key;
        row.fields[row.count++] = value;
    }
    if (row.count < 2) { return false; }
    rest = tail;
    return true;
}

bool csv_separator(char delimiter) noexcept { return delimiter == ',' || delimiter == ';'; }

bool table_row(std::string_view line, TableRow& row) noexcept {
    line = trim_cell(line);
    if (line.empty() || line.front() == '{' || line.front() == '[') { return false; }
    row.count = 0;
    row.tag = {};
    if (line.front() == '(' && line.find('\'') != line.npos) { return tuple_row(line, row); }
    if (line.starts_with("<tr>")) { return html_row(line, row); }
    if (line.front() == '<' && line.ends_with("/>")) {
        const auto space = line.find(' ');
        if (space == line.npos || space < 2) { return false; }
        if (!log_row(trim_cell(line.substr(space, line.size() - space - 2)), row)) { return false; }
        row.delimiter = '<';
        row.tag = line.substr(1, space - 1);
        return true;
    }
    if ((line.starts_with("- ") || line.starts_with("* ")) && line.size() <= 4098) {
        row.delimiter = line.front();
        row.fields[0] = line.substr(2);
        row.count = 1;
        return true;
    }
    if (line.front() == '|' && line.back() == '|' && line.size() > 2) {
        row.delimiter = '|';
        line = line.substr(1, line.size() - 2);
    } else if (line.find('=') != line.npos && log_row(line, row)) {
        return true;
    } else if (line.find('\t') != line.npos) {
        row.delimiter = '\t';
    } else if (line.find_first_of(",;") != line.npos) {
        // Pick the first separator outside a quoted first field.
        auto at = line.find_first_of(",;");
        if (line.starts_with('"')) {
            std::size_t i = 1;
            while (i < line.size()) {
                if (line[i++] != '"') { continue; }
                if (i == line.size() || line[i] != '"') { break; }
                ++i;
            }
            if (i == line.size() || !csv_separator(line[i])) { return false; }
            at = i;
        }
        row.delimiter = line[at];
    } else {
        return line.find("  ") != line.npos && aligned_row(line, row);
    }

    row.count = 0;
    std::size_t filled = 0;
    for (;;) {
        if (row.count == kTableColumns) { return false; }
        std::size_t end = 0;
        if (csv_separator(row.delimiter) && line.starts_with('"')) {
            // A doubled quote belongs to the cell, a single one closes it.
            for (;;) {
                end = line.find('"', end + 1);
                if (end == line.npos) { return false; }
                ++end;
                if (end == line.size() || line[end] != '"') { break; }
            }
            if (end < line.size() && line[end] != row.delimiter) { return false; }
        } else {
            end = std::min(line.find(row.delimiter), line.size());
            if (csv_separator(row.delimiter) && line.substr(0, end).find('"') != line.npos) { return false; }
        }
        const auto field = trim_cell(line.substr(0, end));
        if (field.size() > kMostString) { return false; }
        row.fields[row.count++] = field;
        if (!field.empty() && (!csv_separator(row.delimiter) || field != "\"\"")) { ++filled; }
        if (end == line.size()) { break; }
        line.remove_prefix(end + 1);
    }
    return filled >= 2;
}

// Hold only views of two rows until a third agrees. The frontend can stop at the
// first table. The predictor materializes values only if the reply repeats a record.
// A flat YAML sequence with one scalar per line. Look ahead over the
// indented members only when a complete record can be consumed.
bool yaml_row(std::string_view first, std::string_view& rest, TableRow& row) noexcept {
    if (!first.starts_with("- ")) { return false; }
    auto line = first.substr(2);
    auto tail = rest;
    row.count = 0;
    row.tag = {};
    row.delimiter = ':';
    for (;;) {
        const auto at = line.find(": ");
        if (row.count == kTableColumns || !at || at > 128) { return false; }
        const auto name = line.substr(0, at);
        if (name.find_first_of(" \t") != name.npos) { return false; }
        for (std::size_t i = 0; i < row.count; ++i) {
            if (name == row.keys[i]) { return false; }
        }
        auto value = trim_cell(line.substr(at + 2));
        if (value.empty() || value.size() > kMostString || value.find_first_of("#{}[]") != value.npos) { return false; }
        if (value.front() == '"' || value.front() == '\'') {
            if (value.size() < 2 || value.back() != value.front()) { return false; }
            value = value.substr(1, value.size() - 2);
        }
        row.keys[row.count] = name;
        row.fields[row.count++] = value;
        if (!tail.starts_with("  ")) { break; }
        const auto length = std::min(tail.size(), tail.find('\n'));
        line = tail.substr(2, length - 2);
        tail.remove_prefix(length == tail.size() ? length : length + 1);
    }
    if (row.count < 2) { return false; }
    rest = tail;
    return true;
}

template <class Take>
bool read_tables(std::string_view text, Take take) {
    if (text.find('\n') == text.npos) { return false; }
    std::array<TableRow, 3> rows;
    std::size_t run = 0;
    while (!text.empty()) {
        const std::size_t length = std::min(text.size(), text.find('\n'));
        const auto line = text.substr(0, length);
        text.remove_prefix(length == text.size() ? length : length + 1);
        TableRow& row = rows[std::min<std::size_t>(run, 2)];
        if (!section_row(line, text, row) && !yaml_row(line, text, row) && !table_row(line, row)) {
            run = 0;
            continue;
        }
        if (run != 0 && (row.delimiter != rows[0].delimiter || row.tag != rows[0].tag || row.count != rows[0].count)) {
            rows[0] = row;
            run = 0;
        }
        ++run;
        if (run == 3 && (take(rows[0], true) || take(rows[1], false))) { return true; }
        if (run >= 3 && take(rows[2], false)) { return true; }
    }
    return false;
}

// Lists keep string values in the spelling between JSON quotes.
std::string table_value(std::string_view field, char delimiter) {
    const bool sql = delimiter == '(' && field.starts_with(static_cast<char>(39));
    const bool quoted = csv_separator(delimiter) && field.starts_with('"');
    if (quoted || sql) { field = field.substr(1, field.size() - 2); }
    std::string out;
    for (std::size_t i = 0; i < field.size(); ++i) {
        const char c = field[i];
        if (c == '"' || c == '\\') { out += '\\'; }
        if ((quoted && c == '"') || (sql && c == '\'')) { ++i; }
        out += c;
    }
    return out;
}

} // namespace

bool may_hold_records(std::string_view text) noexcept {
    int objects = 0;
    for (std::size_t at = text.find('{'); at != std::string_view::npos && objects < 3; at = text.find('{', at + 1)) {
        std::size_t next = at + 1;
        while (next < text.size() && (blank(text[next]) || text[next] == '\n' || text[next] == '\r')) { ++next; }
        objects += next < text.size() && (text[next] == '"' || text[next] == '\'') ? 1 : 0;
    }
    if (objects == 3) { return true; }
    // Two or more parallel columns in a JSON object.
    if (objects) {
        if (std::ranges::count(text, ':') >= 4) { return true; }
        int arrays = 0;
        for (auto at = text.find(':'); at != text.npos; at = text.find(':', at + 1)) {
            const auto first = text.find_first_not_of(" \t\r\n", at + 1);
            if (first != text.npos && text[first] == '[' && ++arrays == 2) { return true; }
        }
    }
    // A flat array of strings may be one column.
    if (text.find("[\"") != text.npos && std::ranges::count(text, '"') >= 8) { return true; }
    // Positional rows in an API result, e.g. [[...], [...], [...]].
    // A bracket alone is common in prose and code. Require two joins.
    int joins = 0;
    for (auto at = text.find(']'); at != text.npos; at = text.find(']', at + 1)) {
        auto next = text.find_first_not_of(" \t\r\n", at + 1);
        if (next == text.npos || text[next] != ',') { continue; }
        next = text.find_first_not_of(" \t\r\n", next + 1);
        if (next != text.npos && text[next] == '[' && ++joins == 2) { return true; }
    }
    return read_tables(text, [](const TableRow&, bool) { return true; });
}

void RecordPredictor::restart() {
    text_.clear();
    token_ends_.clear();
    pieces_.clear();
    lines_.clear();
    ends_.clear();
    columns_.clear();
    ahead_.clear();
    scan_ = read_ = last_end_ = period_ = ahead_from_ = 0;
    quoted_ = fraction_ = closed_ = false;
    delimiter_ = 0;
    came_ = 0;
}

void RecordPredictor::append(TokenId token) {
    const std::string_view bytes = sources_->bytes(token);
    if (bytes.empty() || text_.size() + bytes.size() > kMostText) {
        restart();
        if (bytes.empty()) { return; }
    }
    if (!ahead_.empty()) {
        const std::size_t behind = text_.size() - ahead_from_;
        if (behind + bytes.size() > ahead_.size()) {
            ahead_.clear();
        } else if (std::string_view(ahead_).substr(behind, bytes.size()) == bytes) {
            ++came_;
        } else {
            ahead_.clear();
            came_ = 0;
        }
    }
    text_ += bytes;
    token_ends_.push_back(static_cast<std::uint32_t>(text_.size()));
    read_pieces();
}

void RecordPredictor::read_pieces() {
    if (lines_.empty()) { lines_.push_back(0); }
    while (const std::optional<Piece> piece = next_piece()) {
        pieces_.push_back(*piece);
        read_ = piece->end;
        piece_done();
        if (text_[piece->begin] == '\n') { begin_line(); }
    }
}

void RecordPredictor::begin_line() {
    lines_.push_back(static_cast<std::uint32_t>(read_));
    delimiter_ = 0;
    if (lines_.size() < 3) { return; }
    const std::size_t n = lines_.size();
    const auto line     = [&](std::size_t i) { return std::string_view(text_).substr(lines_[i], lines_[i + 1] - lines_[i] - 1); };
    for (const char delimiter : {'|', '\t', ';', ','}) {
        const std::size_t count = cells(line(n - 2), delimiter);
        if (count >= (delimiter == '\t' ? 1U : 2U) && count == cells(line(n - 3), delimiter)) {
            delimiter_ = delimiter;
            return;
        }
    }
}

std::optional<RecordPredictor::Piece> RecordPredictor::next_piece() {
    const std::string_view text(text_);
    const std::size_t at = read_, size = text.size();
    if (at >= size) { return std::nullopt; }
    const char c     = text[at];
    const auto piece = [&](std::size_t end, Kind kind) {
        scan_ = end;
        quoted_ = fraction_ = closed_ = false;
        const std::uint64_t shape = kind == Kind::Mark ? hash_of(text.substr(at, end - at)) : mix(0x6b696e64ULL, static_cast<std::uint64_t>(kind) + 1U);
        return Piece{static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(end), kind, shape};
    };
    if (c == '\n' || c == '\r') { return piece(at + 1, Kind::Mark); }
    if (delimiter_ != 0 && c == delimiter_) { return piece(at + 1, Kind::Mark); }
    if (blank(c)) {
        while (scan_ < size && blank(text[scan_]) && text[scan_] != delimiter_) { ++scan_; }
        if (scan_ == size) { return std::nullopt; }
        const bool pad = delimiter_ != 0 && !pieces_.empty() && pieces_.back().kind == Kind::Cell;
        return piece(scan_, pad ? Kind::Pad : Kind::Mark);
    }
    if (delimiter_ != 0) {
        for (; scan_ < size && text[scan_] != '\n' && (quoted_ || text[scan_] != delimiter_); ++scan_) {
            if (text[scan_] == '"' && delimiter_ != '|') { quoted_ = !quoted_; }
        }
        if (scan_ == size) { return std::nullopt; }
        std::size_t end = scan_;
        while (blank(text[end - 1]) || text[end - 1] == '\r') { --end; }
        return piece(end, Kind::Cell);
    }
    // What a name belongs to is told by the character behind it.
    const auto named = [&](std::size_t end, Kind kind) -> std::optional<Piece> {
        if (end >= size) { return std::nullopt; }
        return piece(end, text[end] == ':' || text[end] == '=' || text[end] == '(' ? Kind::Mark : kind);
    };
    if (c == '"') {
        // Leave the cursor on a closing quote until the following byte decides whether this is a key.
        // A trailing backslash skips the first byte of the next append.
        if (scan_ == at) { ++scan_; }
        const std::size_t end = string_end(text, at, scan_);
        if (end == 0) { return std::nullopt; }
        closed_ = end == size;
        return end == std::string_view::npos ? std::optional(piece(at + 1, Kind::Mark)) : named(end, Kind::String);
    }
    const bool sign = c == '-' && (pieces_.empty() || (pieces_.back().kind != Kind::Number && pieces_.back().kind != Kind::Text));
    if (sign && at + 1 == size) { return std::nullopt; }
    if (digit(c) || (sign && digit(text[at + 1]))) {
        if (sign && scan_ == at) { ++scan_; }
        while (scan_ < size && digit(text[scan_])) { ++scan_; }
        if (!fraction_ && scan_ < size && text[scan_] == '.') {
            if (scan_ + 1 == size) { return std::nullopt; }
            if (digit(text[scan_ + 1])) {
                fraction_ = true;
                ++scan_;
                while (scan_ < size && digit(text[scan_])) { ++scan_; }
            }
        }
        if (scan_ == size) { return std::nullopt; }
        return piece(scan_, Kind::Number);
    }
    if (letter(c)) {
        for (;;) {
            while (scan_ < size && (letter(text[scan_]) || digit(text[scan_]))) { ++scan_; }
            if (scan_ == size || (text[scan_] == ' ' && scan_ + 1 == size)) { return std::nullopt; }
            if (text[scan_] != ' ' || !letter(text[scan_ + 1])) { break; }
            ++scan_;
        }
        return named(scan_, Kind::Text);
    }
    return piece(at + 1, Kind::Mark);
}

void RecordPredictor::piece_done() {
    const std::size_t last = pieces_.size() - 1;
    if (period_ != 0 && pieces_[last].shape != pieces_[last - period_].shape) {
        period_ = 0;
        columns_.clear();
    }
    if (period_ != 0 && !columns_.empty()) {
        // A value that the list does not have there: the column is made from another field, or from none.
        if (Source& source = columns_[last % period_]; source.field >= 0) {
            if (const auto said = from_list(last, pieces_[last].kind); !said || *said != text(pieces_[last])) { source.field = -1; }
        }
    }
    const std::string_view mark = text(pieces_[last]);
    if (pieces_[last].kind != Kind::Mark || (mark != "\n" && mark != "}" && mark != "]" && mark != ")")) { return; }
    // A line or an object ends here: where the last one of its form did, a record ago, the records repeat.
    std::uint64_t form = 0;
    for (std::size_t i = last_end_; i <= last; ++i) { form = mix(form, pieces_[i].shape); }
    last_end_        = last + 1;
    const auto known = ends_.find(form);
    if (known != ends_.end()) {
        const std::size_t period = last + 1 - known->second;
        if (period_ == 0 && period >= kLeastPieces && period <= kMostPieces && pieces_.size() >= 2 * period) {
            bool same = true;
            for (std::size_t i = pieces_.size() - period; same && i < pieces_.size(); ++i) { same = pieces_[i].shape == pieces_[i - period].shape; }
            if (same) { period_ = period; }
        }
        known->second = static_cast<std::uint32_t>(last + 1);
    } else {
        ends_.emplace(form, static_cast<std::uint32_t>(last + 1));
    }
    if (period_ != 0) { find_sources(); }
}

std::optional<std::string> RecordPredictor::value(std::size_t index, std::string_view draft, std::span<const std::size_t> ends) const {
    const auto at = [&](std::size_t i) {
        if (i < pieces_.size()) { return text(pieces_[i]); }
        const std::size_t j = i - pieces_.size();
        const std::size_t begin = j == 0 ? 0 : ends[j - 1];
        return draft.substr(begin, ends[j] - begin);
    };
    // The piece this one repeats, among the ones that stand in the text.
    std::size_t held = index;
    while (held >= pieces_.size()) { held -= period_; }
    const Kind kind = pieces_[held].kind;
    if (kind == Kind::Mark) { return std::string(at(index - period_)); }
    if (kind == Kind::Pad) {
        const auto width = [&](std::size_t i) { return at(i).size() + at(i - 1).size(); };
        if (at(index - period_) == at(index - 2 * period_)) { return std::string(at(index - period_)); }
        const std::size_t cell = at(index - 1).size();
        if (width(index - period_) != width(index - 2 * period_) || cell >= width(index - period_)) { return std::nullopt; }
        return std::string(width(index - period_) - cell, ' ');
    }
    if (auto said = from_list(index, kind)) { return said; }
    std::array<std::string_view, kMostRecords> before;
    std::size_t count = 0;
    std::size_t i = index;
    const auto look_back = [&](std::size_t limit) {
        while (count < limit && i >= period_) {
            const std::size_t earlier = i - period_;
            if (earlier < pieces_.size() && pieces_[earlier].shape != pieces_[held].shape) { break; }
            i = earlier;
            before[count++] = at(i);
        }
        return std::span<const std::string_view>(before.data(), count);
    };
    const auto last = look_back(3);
    if (count < 2) { return std::nullopt; }
    if (last[0] == last[1] && (count < 3 || last[1] == last[2])) { return std::string(last[0]); }
    if (last.size() == 3 && (kind == Kind::String || kind == Kind::Cell)) {
        if (auto next = sequence(last)) { return next; }
    }
    if (auto next = counting(last)) { return next; }
    return round_again(look_back(before.size()));
}

std::string RecordPredictor::predict(std::size_t most) const {
    if (period_ == 0) { return {}; }
    std::string out;
    // Store each field once. Offsets survive growth of the draft string.
    std::array<std::size_t, kMostPieces> ends;
    std::size_t count = 0;
    const std::string_view begun = std::string_view(text_).substr(read_);
    while (count < kMostPieces && (count == 0 ? 0 : out.size() - begun.size()) < most) {
        // A closed string can only be a key or a complete field.
        auto next = count == 0 && closed_ && pieces_[pieces_.size() - period_].kind == Kind::String
                        ? std::optional(std::string(begun))
                        : value(pieces_.size() + count, out, {ends.data(), count});
        if (!next || (count == 0 && !next->starts_with(begun))) { break; }
        out += *next;
        ends[count++] = out.size();
    }
    if (!begun.empty()) { out.erase(0, begun.size()); }
    return out;
}

NgramMatch RecordPredictor::propose(std::size_t most) {
    NgramMatch out;
    if (period_ == 0 || most == 0 || token_ends_.empty()) { return out; }
    // Some tokens of two bytes and more; those of a table's marks are single ones.
    std::string ahead = predict(4 * (most + 2));
    if (ahead.empty()) { return out; }
    // The tokens of a text depend on what stands before it: the reply's last ones are encoded with it, and the draft is what follows
    // them. Where no token ends at the reply's end, the model has cut its text otherwise, and nothing is known.
    constexpr std::size_t kContext = 48;
    std::size_t begin              = 0;
    for (std::size_t i = token_ends_.size(); i-- > 0;) {
        // A byte token can end inside a scalar. Keep both boundaries aligned.
        if (text_.size() - token_ends_[i] >= kContext && (text_[token_ends_[i]] & 0xc0) != 0x80) {
            begin = token_ends_[i];
            break;
        }
    }
    const std::size_t context = text_.size() - begin;
    // A prediction may complete a partial scalar, or itself end in a fragment.
    // Decline only this draft when the combined input cannot be tokenized.
    const std::string input = text_.substr(begin) + ahead;
    if (!valid_utf8(input)) { return out; }
    std::vector<TokenId> ids = sources_->encode(input);
    std::size_t bytes = 0, first = 0;
    for (; first < ids.size() && bytes < context; ++first) { bytes += sources_->bytes(ids[first]).size(); }
    if (bytes != context) { return out; }
    // The last token may be cut otherwise by the text that follows.
    if (ids.size() <= first + 1) { return out; }
    ids.pop_back();
    ids.erase(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(first));
    if (ids.size() > most) { ids.resize(most); }
    ahead_      = std::move(ahead);
    ahead_from_ = text_.size();
    out.tokens  = std::move(ids);
    out.matched = std::min(kMostMatched, kLeastMatched + came_);
    out.record  = true;
    return out;
}

// Render only spelled values. A failed projection ends the proposal,
// leaving the next token to the ordinary drafter or target.
std::optional<std::string> RecordPredictor::Source::render(const List& list, std::ptrdiff_t row, std::string_view pattern) const {
    const auto* cell = list.value(row, static_cast<std::uint32_t>(field));
    if (!cell || cell->size() > 256) { return std::nullopt; }
    const std::string_view v = *cell;
    switch (projection) {
    case Projection::Filename:
    case Projection::Stem: {
        auto name = v.substr(v.find_last_of("/\\") + 1);
        if (projection == Projection::Stem) {
            const auto dot = name.rfind('.');
            if (dot != 0) { name = name.substr(0, dot); }
        }
        if (name.empty()) { return std::nullopt; }
        return std::string(name);
    }
    case Projection::Join: {
        const auto* second = list.value(row, other);
        if (!second || second->size() > 256) { return std::nullopt; }
        std::string out(v);
        if (separator) { out += separator; }
        out += *second;
        return out;
    }
    case Projection::Decimal: {
        auto digits = v;
        if (digits.starts_with('-')) { digits.remove_prefix(1); }
        if (digits.empty() || !std::ranges::all_of(digits, digit)) { return std::nullopt; }
        const auto scale = static_cast<std::size_t>(separator);
        std::string out(digits);
        if (out.size() <= scale) { out.insert(0, scale + 1 - out.size(), '0'); }
        out.insert(out.size() - scale, 1, '.');
        if (v.starts_with('-')) { out.insert(out.begin(), '-'); }
        return out;
    }
    case Projection::DayFirst:
    case Projection::MonthFirst: {
        if (v.size() != 10 || v[4] != '-' || v[7] != '-') { return std::nullopt; }
        const auto year = v.substr(0, 4), month = v.substr(5, 2), day = v.substr(8);
        if (!std::ranges::all_of(year, digit) || !std::ranges::all_of(month, digit) || !std::ranges::all_of(day, digit)) {
            return std::nullopt;
        }
        const bool dmy = projection == Projection::DayFirst;
        std::string date(dmy ? day : month);
        date += separator;
        date += dmy ? month : day;
        date += separator;
        date += year;
        return date;
    }
    case Projection::Pair: {
        const auto* original = list.value(record, static_cast<std::uint32_t>(field));
        const auto* second = list.value(row, other);
        if (!original || !second || second->size() > 256) { return std::nullopt; }
        const auto middle = prefix + original->size();
        if (middle + separator + suffix > pattern.size()) { return std::nullopt; }
        std::string out(pattern.substr(0, prefix));
        out += v;
        out += pattern.substr(middle, separator);
        out += *second;
        out += pattern.substr(pattern.size() - suffix);
        return out;
    }
    case Projection::Slice:
        if (v.size() <= static_cast<std::size_t>(prefix) + suffix) { return std::nullopt; }
        return std::string(v.substr(prefix, v.size() - prefix - suffix));
    case Projection::Grouped: {
        if (!std::ranges::all_of(v, digit)) { return std::nullopt; }
        std::string out;
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i && (v.size() - i) % 3 == 0) { out += separator; }
            out += v[i];
        }
        return out;
    }
    case Projection::Arithmetic: {
        const auto* second = list.value(row, other);
        if (!second || v.size() > 9 || second->size() > 9 ||
            !std::ranges::all_of(v, digit) || !std::ranges::all_of(*second, digit)) { return std::nullopt; }
        std::int64_t a = 0, b = 0;
        std::from_chars(v.data(), v.data() + v.size(), a);
        std::from_chars(second->data(), second->data() + second->size(), b);
        return std::to_string(separator == '+' ? a + b : separator == '-' ? a - b : a * b);
    }
    case Projection::Csv: {
        const auto decoded = plain(v);
        if (!decoded) { return std::nullopt; }
        std::string out = "\"";
        for (char c : *decoded) {
            if (c == '"') { out += '"'; }
            out += c;
        }
        out += '"';
        return out;
    }
    case Projection::Direct: break;
    }
    return std::nullopt;
}

// Try derived cells only after exact matches and templates, with an
// independent alignment. Never extrapolate a single example.
bool RecordPredictor::Source::infer(const List& list, std::ptrdiff_t row, std::ptrdiff_t step,
                                    std::string_view now, std::string_view before) {
    if (now.empty() || now == before || now.size() > 256 || before.size() > 256) { return false; }
    const auto& cells = list.records[static_cast<std::size_t>(row)];
    if (cells.size() > kTableColumns) { return false; }
    const auto test = [&](std::uint32_t id, Projection kind, char sep = 0, std::uint16_t second = 0,
                          std::size_t left = 0, std::size_t right = 0) {
        Source candidate{.field = static_cast<std::int32_t>(id),
                         .prefix = static_cast<std::uint16_t>(left), .suffix = static_cast<std::uint16_t>(right),
                         .record = static_cast<std::uint32_t>(row), .projection = kind, .separator = sep, .other = second};
        if (candidate.render(list, row, now) != now || candidate.render(list, row - step, now) != before) { return false; }
        *this = candidate;
        return true;
    };
    for (const auto& [id, value] : cells) {
        if (value.empty() || value.size() > 256 || id >= kTableColumns) { continue; }
        if (value.size() == now.size() && value != now) {
            if (now.size() == 10 && now[2] == now[5] && value[4] == '-' &&
                (test(id, Projection::DayFirst, now[2]) || test(id, Projection::MonthFirst, now[2]))) { return true; }
        }
        if (value.size() > now.size() && value.find_first_of("./\\") != value.npos &&
            (test(id, Projection::Filename) || test(id, Projection::Stem))) { return true; }
        const auto dot = now.find('.');
        if (dot != now.npos && dot + 1 < now.size() && now.size() - dot <= 7 &&
            test(id, Projection::Decimal, static_cast<char>(now.size() - dot - 1))) { return true; }
        if (now.size() <= value.size() || !now.starts_with(value)) { continue; }
        const auto tail = now.substr(value.size());
        for (const auto& [other_id, part] : cells) {
            if (other_id >= kTableColumns || other_id == id || part.empty()) { continue; }
            if (tail == part || tail.substr(1) == part) {
                if (test(id, Projection::Join, tail == part ? 0 : tail.front(), static_cast<std::uint16_t>(other_id))) {
                    return true;
                }
            }
        }
    }
    // More expensive projections only after simple fields have failed.
    // Bound pair search even when a table has many columns.
    const bool number = now.size() <= 18 && std::ranges::all_of(now, digit);
    for (const auto& [id, value] : cells) {
        if (id >= 16 || value.empty() || value.size() > 256) { continue; }
        if (now.front() == '"' && now.back() == '"' && test(id, Projection::Csv)) { return true; }
        if (value.size() > now.size() && now.size() >= 2) {
            const auto pos = value.find(now);
            if (pos != value.npos && test(id, Projection::Slice, 0, 0, pos, value.size() - pos - now.size())) { return true; }
        }
        if (now.size() > 4 && now[now.size() - 4] == ',' && test(id, Projection::Grouped, ',')) { return true; }
        const auto start = value.size() >= 2 ? now.find(value) : now.npos;
        if (start == now.npos && !number) { continue; }
        for (const auto& [second, part] : cells) {
            if (second >= 16 || second == id || part.empty()) { continue; }
            const auto other_id = static_cast<std::uint16_t>(second);
            if (number && value.size() <= 9 && part.size() <= 9) {
                for (char op : {'+', '-', '*'}) {
                    if (test(id, Projection::Arithmetic, op, other_id)) { return true; }
                }
            }
            if (start == now.npos || part.size() < 2) { continue; }
            const auto after = start + value.size();
            const auto stop = now.find(part, after);
            if (stop != now.npos && stop - after <= 32 &&
                test(id, Projection::Pair, static_cast<char>(stop - after), other_id, start,
                     now.size() - stop - part.size())) { return true; }
        }
    }
    return false;
}

std::optional<std::string> RecordPredictor::from_list(std::size_t index, Kind kind) const {
    if (columns_.empty()) { return std::nullopt; }
    const Source& source = columns_[index % period_];
    if (source.field < 0) { return std::nullopt; }
    const List& list  = lists_[list_];
    const auto record = static_cast<std::ptrdiff_t>(source.record) + step_ * static_cast<std::ptrdiff_t>((index - source.at) / period_);
    if (source.projection != Projection::Direct) {
        auto pattern = text(pieces_[source.at]);
        if (pieces_[source.at].kind == Kind::String) { pattern = pattern.substr(1, pattern.size() - 2); }
        const auto rendered = source.render(list, record, pattern);
        if (source.projection == Projection::Csv) { return rendered; }
        if (!rendered) { return std::nullopt; }
        return kind == Kind::String ? std::optional('"' + *rendered + '"') : plain(*rendered);
    }
    const std::string* value = list.value(record, static_cast<std::uint32_t>(source.field));
    if (value == nullptr) { return std::nullopt; }
    if (source.prefix || source.suffix) {
        const auto pattern = text(pieces_[source.at]);
        std::string out(pattern.substr(0, source.prefix));
        out += *value;
        out += pattern.substr(pattern.size() - source.suffix);
        return out;
    }
    return kind == Kind::String ? std::optional('"' + *value + '"') : plain(*value);
}

const std::string* RecordPredictor::List::value(std::ptrdiff_t record, std::uint32_t field) const {
    if (record < 0 || record >= static_cast<std::ptrdiff_t>(records.size())) { return nullptr; }
    const auto& values = records[static_cast<std::size_t>(record)];
    const auto found   = std::ranges::lower_bound(values, field, {}, &Value::field);
    return found == values.end() || found->field != field || found->text.empty() ? nullptr
                                                                                 : &found->text;
}

// Which fields of a list in the prompt the last records are made from. Two records that follow each other there, and whose values the
// last two of the reply have, tell the place; every column then takes a field that gives all of its last values.
void RecordPredictor::find_sources() {
    const std::size_t n = pieces_.size();
    if (!columns_.empty() && std::ranges::none_of(columns_, [](const Source& s) { return s.field < 0; })) { return; }
    if (!parsed_) { parse_lists(); }
    if (lists_.empty()) { return; }
    const auto inside = [&](std::size_t i) {
        std::string_view value = text(pieces_[i]);
        return pieces_[i].kind == Kind::String ? value.substr(1, value.size() - 2) : value;
    };
    const auto is = [&](const std::string* value, std::size_t i) {
        return value != nullptr &&
               (*value == inside(i) ||
                (value->find('\\') != std::string::npos && pieces_[i].kind != Kind::String &&
                 plain(*value) == inside(i)));
    };
    const auto varies = [&](std::size_t i) { return pieces_[i].kind != Kind::Mark && pieces_[i].kind != Kind::Pad; };
    // A filtered list may initially agree with a contiguous run. If
    // that alignment failed, let later records establish a new one.
    if (std::ranges::none_of(columns_, [](const Source& s) { return s.field >= 0; })) {
        columns_.clear();
        std::map<std::array<std::ptrdiff_t, 3>, std::pair<int, int>> votes; // list, record, step
        for (std::size_t i = n - period_; i < n; ++i) {
            if (!varies(i) || text(pieces_[i]) == text(pieces_[i - period_])) { continue; }
            for (std::size_t l = 0; l < lists_.size(); ++l) {
                const List& list      = lists_[l];
                const auto [from, to] = list.places.equal_range(hash_of(inside(i)));
                int looked            = 0;
                for (auto place = from; place != to && looked < 64; ++place, ++looked) {
                    const auto [record, field] = place->second;
                    // Subsampling needs a third witness. Prefer contiguous
                    // alignments in a tie on repeated data.
                    for (const std::ptrdiff_t step : {1, -1, 2, -2, 3, -3, 4, -4}) {
                        const auto other = static_cast<std::ptrdiff_t>(record) - step;
                        const bool adjacent = step == 1 || step == -1;
                        if (is(list.value(other, field), i - period_) &&
                            (adjacent || (i >= 2 * period_ && is(list.value(other - step, field), i - 2 * period_)))) {
                            // A repeated source row can make two alignments
                            // look alike. Break equal votes by how much
                            // preceding output each one also explains.
                            auto& score = votes[{static_cast<std::ptrdiff_t>(l), static_cast<std::ptrdiff_t>(record), step}];
                            ++score.first;
                            if (lists_.size() > 1) {
                                for (std::ptrdiff_t back = 2; back <= 4; ++back) {
                                    const auto pieces_back = static_cast<std::size_t>(back) * period_;
                                    if (i < pieces_back || !is(list.value(record - step * back, field), i - pieces_back)) { break; }
                                    ++score.second;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (votes.empty()) { return; }
        const auto best = std::ranges::max_element(votes, {}, [](const auto& vote) {
            return std::pair{vote.second, vote.first[2] == 1 || vote.first[2] == -1};
        });
        list_           = static_cast<std::size_t>(best->first[0]);
        step_           = best->first[2];
        columns_.assign(period_, Source{});
        for (std::size_t i = n - period_; i < n; ++i) { columns_[i % period_] = {.field = -1, .at = i, .record = static_cast<std::uint32_t>(best->first[1])}; }
    }
    const List& list = lists_[list_];
    for (std::size_t i = n - period_; i < n; ++i) {
        Source& source = columns_[i % period_];
        if (source.field >= 0 || !varies(i)) { continue; }
        // The records may begin inside one of the list's: a column behind that place is one record further or back.
        const auto here = static_cast<std::ptrdiff_t>(source.record) + step_ * static_cast<std::ptrdiff_t>((i - source.at) / period_);
        for (const std::ptrdiff_t shift : {0, -1, 1}) {
            const std::ptrdiff_t record = here + shift;
            if (record < 0 || record >= static_cast<std::ptrdiff_t>(list.records.size())) {
                continue;
            }
            for (const auto& [field, field_text] : list.records[static_cast<std::size_t>(record)]) {
                // A field can be embedded in a repeated template, for
                // example the identifier in a URL. Require two different
                // values in the same place with identical surrounding text.
                const auto current = text(pieces_[i]);
                if ((pieces_[i].kind == Kind::String || pieces_[i].kind == Kind::Cell) &&
                    current.size() <= kMostString && field_text.size() >= 2 && field_text.size() < inside(i).size()) {
                    const auto pos = current.find(field_text);
                    if (pos != current.npos) {
                        const auto* previous = list.value(record - step_, field);
                        const auto prior = text(pieces_[i - period_]);
                        const auto tail = current.size() - pos - field_text.size();
                        if (previous && *previous != field_text && prior.size() == pos + previous->size() + tail &&
                            prior.starts_with(current.substr(0, pos)) && prior.substr(pos, previous->size()) == *previous &&
                            prior.ends_with(current.substr(current.size() - tail))) {
                            source = {.field = static_cast<std::int32_t>(field),
                                      .prefix = static_cast<std::uint16_t>(pos), .suffix = static_cast<std::uint16_t>(tail),
                                      .at = i, .record = static_cast<std::uint32_t>(record)};
                            break;
                        }
                    }
                }
                std::size_t held = 0;
                for (; held < 4 && i >= held * period_; ++held) {
                    const std::ptrdiff_t back = record - step_ * static_cast<std::ptrdiff_t>(held);
                    const std::size_t at      = i - held * period_;
                    if (back < 0 || back >= static_cast<std::ptrdiff_t>(list.records.size()) || pieces_[at].shape != pieces_[i].shape) { break; }
                    if (!is(list.value(back, field), at)) {
                        held = 0;
                        break;
                    }
                }
                if (held >= 2) {
                    source = {.field  = static_cast<std::int32_t>(field),
                              .at     = i,
                              .record = static_cast<std::uint32_t>(record)};
                    break;
                }
            }
            if (source.field >= 0) { break; }
        }
        if (source.field < 0 && here >= 0 && here < static_cast<std::ptrdiff_t>(list.records.size()) &&
            source.infer(list, here, step_, inside(i), inside(i - period_))) {
            source.at = i;
            source.record = static_cast<std::uint32_t>(here);
        }
    }
}

void RecordPredictor::parse_lists() {
    parsed_ = true;
    const auto keep = [&](List list) {
        for (std::uint32_t r = 0; r < list.records.size(); ++r) {
            for (const auto& [field, value] : list.records[r]) {
                if (value.empty()) { continue; }
                list.places.emplace(hash_of(value), std::array{r, field});
                if (value.find('\\') != std::string::npos) {
                    if (const auto shown = plain(value)) {
                        list.places.emplace(hash_of(*shown), std::array{r, field});
                    }
                }
            }
        }
        lists_.push_back(std::move(list));
    };
    // A single object may itself be a table. ValueReader already
    // retained its scalar spellings and their two-component paths.
    const auto object_table = [&](const auto& paths, const auto& cells, bool columns) {
        if (cells.size() < 6 || cells.size() > 16384) { return; }
        List table;
        std::vector<std::string_view> names(paths.size());
        for (const auto& [path, index] : paths) { names[index] = path; }
        std::map<std::string_view, std::uint32_t> fields;
        std::string_view key;
        std::size_t length = 0;
        for (const auto& cell : cells) {
            auto path = names[cell.field].substr(1);
            const auto at = path.find('\x1f');
            if (at == path.npos || !at) { return; }
            const auto outer = path.substr(0, at), inner = path.substr(at + 1);
            if (inner.find('\x1f') != inner.npos) { return; }
            if (columns) {
                // Each member supplies one value per row in order.
                if (key != outer) {
                    if (!key.empty() && length != table.records.size()) { return; }
                    key = outer;
                    length = 0;
                    if (fields.size() == kTableColumns || !fields.emplace(outer, 0).second) { return; }
                }
                if (inner != std::to_string(length)) { return; }
                if (fields.size() == 1) { table.records.emplace_back(); }
                if (length >= table.records.size()) { return; }
                table.records[length++].push_back({static_cast<std::uint32_t>(fields.size() - 1), cell.text});
            } else {
                // The outer key is the record's ID. Member order can vary.
                if (key != outer) {
                    key = outer;
                    table.records.push_back({{0, std::string(key)}});
                }
                const auto field = fields.try_emplace(inner, static_cast<std::uint32_t>(fields.size() + 1)).first->second;
                if (field >= kTableColumns) { return; }
                table.records.back().push_back({field, cell.text});
            }
        }
        if (table.records.size() < 3 || (columns && (fields.size() < 2 || length != table.records.size()))) { return; }
        if (!columns) {
            for (auto& record : table.records) { std::ranges::sort(record, {}, &List::Value::field); }
        }
        keep(std::move(table));
    };
    for (const std::string& source : sources_->texts) {
        const std::string_view text(source);
        for (std::size_t at = text.find_first_of("{["); at != text.npos;) {
            // A JSON array of rows is a container. Its elements are the
            // records. ValueReader already gives array cells positional paths.
            if (text[at] == '[') {
                const auto first = text.find_first_not_of(" \t\r\n", at + 1);
                if (first == text.npos) { break; }
                if (text[first] == '{' || text[first] == '[') {
                    at = first;
                    continue;
                }
            }
            List list;
            std::unordered_map<std::string, std::uint32_t> paths;
            std::vector<std::array<std::size_t, 2>>
                latest; // of each path: the record, counted from one, that has it last, and its
                        // place there
            std::size_t next = at, end = at;
            for (;;) {
                std::vector<List::Value> record;
                const ValueReader::Take take = [&](const std::string& path,
                                                   std::string_view value) {
                    const auto [known, added] =
                        paths.try_emplace(path, static_cast<std::uint32_t>(paths.size()));
                    if (added) { latest.emplace_back(); }
                    auto& [in, place] = latest[known->second];
                    if (in != list.records.size() + 1) { // not a name that this record has twice
                        in = list.records.size() + 1, place = record.size();
                        record.push_back({.field = known->second, .text = {}});
                    }
                    record[place].text = value;
                };
                ValueReader reader(text, next, take);
                if (!reader.read()) { break; }
                std::ranges::sort(record, {}, &List::Value::field);
                list.records.push_back(std::move(record));
                end = next = reader.end();
                while (next < text.size() && (blank(text[next]) || text[next] == '\n' || text[next] == '\r' || text[next] == ',')) { ++next; }
                if (next >= text.size() || text[next] != text[at]) { break; }
            }
            if (list.records.size() >= 3 && !paths.empty()) {
                keep(std::move(list));
            } else if (end > at) {
                if (text[at] == '[' && list.records.size() == 1 && paths.size() >= 4 && paths.size() <= 4096 &&
                    paths.size() == list.records.front().size() && text.substr(at).starts_with("[\"") &&
                    std::ranges::all_of(paths, [](const auto& item) { return item.first.find('\x1f', 1) == std::string::npos; })) {
                    List column;
                    for (auto& v : list.records.front()) { column.records.push_back({{0, std::move(v.text)}}); }
                    keep(std::move(column));
                }
                // A single response envelope can hold a complete list. Look
                // inside it before advancing past the closing brace.
                const auto inside = text.substr(at + 1, end - at - 1);
                if (text[at] == '{' && list.records.size() == 1) {
                    const auto nested = inside.find_first_of("[{");
                    if (nested != inside.npos) {
                        object_table(paths, list.records.front(), inside[nested] == '[');
                    } else if (paths.size() >= 4 && paths.size() <= 4096 && paths.size() == list.records.front().size()) {
                        // A lookup table written as a JSON object: the
                        // property name itself supplies the first field.
                        List pairs;
                        pairs.records.resize(paths.size());
                        for (const auto& [path, field] : paths) {
                            pairs.records[field] = {{0, path.substr(1)}, {1, list.records.front()[field].text}};
                        }
                        keep(std::move(pairs));
                    }
                }
                if (const auto array = inside.find('['); array != inside.npos) { end = at + 1 + array; }
            }
            at = text.find_first_of("{[", std::max(end, at + 1));
        }
    }

    // Cap both the extra index and the number of tables searched for each field.
    std::size_t remaining = 16384, tables = 0;
    for (const std::string& source : sources_->texts) {
        List table;
        std::map<std::string_view, std::uint32_t> names;
        const bool full = read_tables(source, [&](const TableRow& row, bool first) {
            if (first) {
                if (tables == 64 || remaining < 3 * row.count) { return true; }
                if (!table.records.empty()) { keep(std::move(table)); }
                table = {};
                names.clear();
                ++tables;
            }
            if (remaining < row.count) { return true; }
            remaining -= row.count;
            auto& record = table.records.emplace_back();
            record.reserve(row.count);
            if (row.delimiter == '=' || row.delimiter == '<' || row.delimiter == ':' || row.delimiter == '[') {
                for (std::size_t i = 0; i < row.count; ++i) {
                    const auto id = names.try_emplace(row.keys[i], static_cast<std::uint32_t>(names.size())).first->second;
                    record.push_back({id, std::string(row.fields[i])});
                }
                std::ranges::sort(record, {}, &List::Value::field);
                return false;
            }
            for (std::uint32_t i = 0; i < row.count; ++i) {
                if (!row.fields[i].empty()) { record.push_back({i, table_value(row.fields[i], row.delimiter)}); }
            }
            return false;
        });
        if (!table.records.empty()) { keep(std::move(table)); }
        if (full) { break; }
    }

    // Equal values of a low-cardinality field can pick out the records
    // in a filtered reply. Offer those subsequences in source order,
    // after the original lists, with a separate budget for their index.
    std::size_t fields = 4096, bytes = 256 * 1024, groups = 16;
    const auto offer = [&](std::size_t l, const std::vector<std::size_t>& rows) {
        List selection;
        for (const auto r : rows) {
            const auto& source = lists_[l].records[r];
            if (source.size() > fields) { return false; }
            fields -= source.size();
            for (const auto& cell : source) {
                if (cell.text.size() > bytes) { return false; }
                bytes -= cell.text.size();
            }
            selection.records.push_back(source);
        }
        keep(std::move(selection));
        return true;
    };
    const auto originals = lists_.size();
    for (std::size_t l = 0; l < originals && groups; ++l) {
        const auto count = lists_[l].records.size();
        if (count < 5 || count > fields) { continue; }
        for (std::uint32_t column = 0; column < 16 && groups; ++column) {
            std::map<std::string_view, std::vector<std::size_t>> by_value;
            for (std::size_t r = 0; r < count && by_value.size() <= 8; ++r) {
                const auto* value = lists_[l].value(static_cast<std::ptrdiff_t>(r), column);
                if (value && value->size() <= 64) { by_value[*value].push_back(r); }
            }
            if (by_value.size() < 2 || by_value.size() > 8) { continue; }
            for (const auto& [unused, rows] : by_value) {
                if (rows.size() < 3 || rows.back() - rows.front() + 1 == rows.size()) { continue; }
                if (!offer(l, rows)) { return; }
                if (--groups == 0) { return; }
            }
        }
    }

    // A small rectangular source can be read down columns. Two
    // adjacent tables can instead supply parts of the same row.
    // Consume only the budget left by the original filtered lists.
    const auto width = [&](std::size_t l) -> std::size_t {
        const auto& rows = lists_[l].records;
        if (rows.size() < 3 || rows.size() > 256 || rows.front().empty()) { return 0; }
        const auto w = rows.front().size();
        if (w > 64 || w * rows.size() > fields) { return 0; }
        for (const auto& row : rows) {
            if (row.size() != w) { return 0; }
            for (std::size_t j = 0; j < w; ++j) {
                if (row[j].field != j || row[j].text.size() > 256) { return 0; }
            }
        }
        return w;
    };
    for (std::size_t l = 0; l < originals && groups; ++l) {
        const auto w = width(l);
        if (!w) { continue; }
        const auto count = lists_[l].records.size();
        if (w >= 6 && w > count) {
            List columns;
            columns.records.resize(w);
            for (std::uint32_t r = 0; r < count; ++r) {
                for (const auto& v : lists_[l].records[r]) {
                    if (v.text.size() > bytes) { return; }
                    bytes -= v.text.size();
                    --fields;
                    columns.records[v.field].push_back({r, v.text});
                }
            }
            keep(std::move(columns));
            if (--groups == 0) { return; }
        }
        if (l && lists_[l - 1].records.size() == count) {
            const auto left = width(l - 1);
            if (!left || left + w > 64 || (left + w) * count > fields) { continue; }
            // Match a unique first column when the two key sets
            // agree. Otherwise align by position, with no reordering.
            std::map<std::string_view, std::size_t> index;
            for (std::size_t i = 0; i < count; ++i) { index.emplace(lists_[l].records[i][0].text, i); }
            std::vector<std::size_t> order;
            if (index.size() == count) {
                for (const auto& row : lists_[l - 1].records) {
                    const auto it = index.find(row[0].text);
                    if (it == index.end()) { break; }
                    order.push_back(it->second);
                    index.erase(it);
                }
            }
            List joined;
            for (std::size_t i = 0; i < count; ++i) {
                auto& row = joined.records.emplace_back();
                const auto j = order.size() == count ? order[i] : i;
                for (const auto* part : {&lists_[l - 1].records[i], &lists_[l].records[j]}) {
                    for (const auto& v : *part) {
                        if (v.text.size() > bytes) { return; }
                        bytes -= v.text.size();
                        --fields;
                        row.push_back({static_cast<std::uint32_t>(row.size()), v.text});
                    }
                }
            }
            keep(std::move(joined));
            if (--groups == 0) { return; }
        }
        if (count >= 8 && w * count <= fields) {
            std::map<std::string_view, std::size_t> seen;
            std::vector<std::size_t> distinct;
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = lists_[l].records[i];
                const auto [it, added] = seen.emplace(row[0].text, i);
                if (added) { distinct.push_back(i); }
                else if (!std::ranges::equal(row, lists_[l].records[it->second], {}, &List::Value::text, &List::Value::text)) {
                    distinct.clear();
                    break;
                }
            }
            if (distinct.size() >= 4 && distinct.size() + 2 <= count) {
                if (!offer(l, distinct)) { return; }
                --groups;
            }
        }
    }
}

} // namespace infernix::runtime::speculative
