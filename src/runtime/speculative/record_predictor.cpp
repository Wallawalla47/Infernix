#include "runtime/speculative/record_predictor.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <map>
#include <utility>

namespace infernix::runtime::speculative {
namespace {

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
std::size_t string_end(std::string_view text, std::size_t at) noexcept {
    for (std::size_t i = at + 1; i < text.size(); ++i) {
        if (text[i] == '\\') {
            ++i;
        } else if (text[i] == '"') {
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

// A text with its numbers apart: `words` stand before, between and behind them.
struct Counted {
    struct Number {
        std::int64_t value = 0;
        int width = 0, decimals = 0; // its digits, and those behind a point
    };
    std::vector<std::string_view> words;
    std::vector<Number> numbers;
};

Counted counted(std::string_view text) {
    Counted out;
    std::size_t word = 0;
    for (std::size_t i = 0; i < text.size();) {
        if (!digit(text[i])) {
            ++i;
            continue;
        }
        std::size_t end = i;
        while (end < text.size() && digit(text[end])) { ++end; }
        Counted::Number number{.width = static_cast<int>(end - i)};
        // One point with digits on both sides makes a fraction; more are a version or an address.
        std::size_t last = end;
        if (end + 1 < text.size() && text[end] == '.' && digit(text[end + 1]) && (i == 0 || text[i - 1] != '.')) {
            last = end + 1;
            while (last < text.size() && digit(text[last])) { ++last; }
            if (last + 1 < text.size() && text[last] == '.' && digit(text[last + 1])) { last = end; }
        }
        if (last - i > 18) { return {}; }
        for (std::size_t j = i; j < last; ++j) {
            if (digit(text[j])) { number.value = number.value * 10 + (text[j] - '0'); }
        }
        number.decimals = last == end ? 0 : static_cast<int>(last - end - 1);
        out.words.push_back(text.substr(word, i - word));
        out.numbers.push_back(number);
        i = word = last;
    }
    out.words.push_back(text.substr(word));
    return out;
}

std::string spelled(std::int64_t value, const Counted::Number& like, bool padded) {
    std::string digits = std::to_string(value);
    const auto least   = static_cast<std::size_t>(like.decimals + (padded ? like.width : 1));
    if (digits.size() < least) { digits.insert(0, least - digits.size(), '0'); }
    if (like.decimals != 0) { digits.insert(digits.size() - static_cast<std::size_t>(like.decimals), 1, '.'); }
    return digits;
}

// The next value where the last ones' numbers go on by equal steps and all else in them stays.
std::optional<std::string> counting(std::span<const std::string_view> before) {
    const Counted a = counted(before[0]), b = counted(before[1]);
    if (a.numbers.empty() || a.words != b.words || a.numbers.size() != b.numbers.size()) { return std::nullopt; }
    const Counted c = before.size() > 2 ? counted(before[2]) : Counted{};
    if (before.size() > 2 && (c.words != b.words || c.numbers.size() != b.numbers.size())) { return std::nullopt; }
    std::string out;
    bool moves = false;
    for (std::size_t i = 0; i < a.numbers.size(); ++i) {
        const Counted::Number &x = a.numbers[i], &y = b.numbers[i];
        if (x.decimals != y.decimals) { return std::nullopt; }
        const std::int64_t step = x.value - y.value;
        if (before.size() > 2 && (c.numbers[i].decimals != x.decimals || y.value - c.numbers[i].value != step)) { return std::nullopt; }
        if (x.value + step < 0) { return std::nullopt; }
        moves = moves || step != 0;
        // A number written with leading zeros keeps its width.
        const auto zeros  = [](const Counted::Number& n) { return n.width > 1 && std::to_string(n.value).size() < static_cast<std::size_t>(n.width + n.decimals); };
        const bool padded = x.width == y.width && (zeros(x) || zeros(y));
        out += a.words[i];
        out += spelled(x.value + step, x, padded);
    }
    out += a.words.back();
    return moves ? std::optional(std::move(out)) : std::nullopt;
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
        const std::size_t end = string_end(text_, at_);
        if (end == 0 || end == std::string_view::npos) { return std::nullopt; }
        const std::string_view inside = text_.substr(at_ + 1, end - at_ - 2);
        at_                           = end;
        return inside;
    }
    [[nodiscard]] bool value(int depth) {
        space();
        if (at_ >= text_.size() || depth > 8) { return false; }
        const char c = text_[at_];
        if (c == '"') {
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
                    if (at_ >= text_.size() || text_[at_] != '"') { return false; }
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

} // namespace

bool may_hold_records(std::string_view text) noexcept {
    int objects = 0;
    for (std::size_t at = text.find('{'); at != std::string_view::npos && objects < 3; at = text.find('{', at + 1)) {
        std::size_t next = at + 1;
        while (next < text.size() && (blank(text[next]) || text[next] == '\n' || text[next] == '\r')) { ++next; }
        objects += next < text.size() && text[next] == '"' ? 1 : 0;
    }
    return objects == 3;
}

void RecordPredictor::restart() {
    text_.clear();
    token_ends_.clear();
    pieces_.clear();
    lines_.clear();
    ends_.clear();
    columns_.clear();
    ahead_.clear();
    read_ = last_end_ = period_ = ahead_from_ = 0;
    delimiter_                                = 0;
    came_                                     = 0;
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

std::optional<RecordPredictor::Piece> RecordPredictor::next_piece() const {
    const std::string_view text(text_);
    const std::size_t at = read_, size = text.size();
    if (at >= size) { return std::nullopt; }
    const char c     = text[at];
    const auto piece = [&](std::size_t end, Kind kind) {
        const std::uint64_t shape = kind == Kind::Mark ? hash_of(text.substr(at, end - at)) : mix(0x6b696e64ULL, static_cast<std::uint64_t>(kind) + 1U);
        return Piece{static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(end), kind, shape};
    };
    if (c == '\n' || c == '\r') { return piece(at + 1, Kind::Mark); }
    if (delimiter_ != 0) {
        if (c == delimiter_) { return piece(at + 1, Kind::Mark); }
        const bool in_cell = !pieces_.empty() && pieces_.back().kind == Kind::Cell;
        if (blank(c)) {
            std::size_t end = at;
            while (end < size && blank(text[end]) && text[end] != delimiter_) { ++end; }
            if (end == size) { return std::nullopt; }
            return piece(end, in_cell ? Kind::Pad : Kind::Mark);
        }
        std::size_t end = at;
        bool quoted     = false;
        for (; end < size && text[end] != '\n' && (quoted || text[end] != delimiter_); ++end) { quoted = quoted != (text[end] == '"' && delimiter_ != '|'); }
        if (end == size) { return std::nullopt; }
        while (blank(text[end - 1]) || text[end - 1] == '\r') { --end; }
        return piece(end, Kind::Cell);
    }
    if (blank(c)) {
        std::size_t end = at;
        while (end < size && blank(text[end])) { ++end; }
        return end == size ? std::nullopt : std::optional(piece(end, Kind::Mark));
    }
    // What a name belongs to is told by the character behind it.
    const auto named = [&](std::size_t end, Kind kind) -> std::optional<Piece> {
        if (end >= size) { return std::nullopt; }
        return piece(end, text[end] == ':' || text[end] == '=' || text[end] == '(' ? Kind::Mark : kind);
    };
    if (c == '"') {
        const std::size_t end = string_end(text, at);
        if (end == 0) { return std::nullopt; }
        return end == std::string_view::npos ? std::optional(piece(at + 1, Kind::Mark)) : named(end, Kind::String);
    }
    const bool sign = c == '-' && (pieces_.empty() || (pieces_.back().kind != Kind::Number && pieces_.back().kind != Kind::Text));
    if (sign && at + 1 == size) { return std::nullopt; }
    if (digit(c) || (sign && digit(text[at + 1]))) {
        std::size_t end = at + (sign ? 1U : 0U);
        while (end < size && digit(text[end])) { ++end; }
        if (end < size && text[end] == '.') {
            if (end + 1 == size) { return std::nullopt; }
            if (digit(text[end + 1])) {
                ++end;
                while (end < size && digit(text[end])) { ++end; }
            }
        }
        return end == size ? std::nullopt : std::optional(piece(end, Kind::Number));
    }
    if (letter(c)) {
        std::size_t end = at;
        for (;;) {
            while (end < size && (letter(text[end]) || digit(text[end]))) { ++end; }
            if (end == size || (text[end] == ' ' && end + 1 == size)) { return std::nullopt; }
            if (text[end] != ' ' || !letter(text[end + 1])) { break; }
            ++end;
        }
        return named(end, Kind::Text);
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

std::optional<std::string> RecordPredictor::value(std::size_t index, const std::vector<std::string>& predicted) const {
    const auto at = [&](std::size_t i) { return i < pieces_.size() ? text(pieces_[i]) : std::string_view(predicted[i - pieces_.size()]); };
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
    for (std::size_t i = index; count < before.size() && i >= period_; ++count) {
        i -= period_;
        if (i < pieces_.size() && pieces_[i].shape != pieces_[held].shape) { break; }
        before[count] = at(i);
    }
    const std::span<const std::string_view> last(before.data(), count);
    if (count < 2) { return std::nullopt; }
    if (last[0] == last[1] && (count < 3 || last[1] == last[2])) { return std::string(last[0]); }
    if (auto next = counting(last)) { return next; }
    return round_again(last);
}

std::string RecordPredictor::predict(std::size_t most) const {
    if (period_ == 0) { return {}; }
    std::string out;
    std::vector<std::string> predicted;
    const std::string_view begun = std::string_view(text_).substr(read_); // of a piece that is not whole yet
    while (out.size() < most && predicted.size() < kMostPieces) {
        auto next = value(pieces_.size() + predicted.size(), predicted);
        // A quoted string that has just closed ends here, unless it is a name; whatever it says, what follows it is known.
        if (predicted.empty() && begun.size() > 1 && begun.front() == '"' && string_end(begun, 0) == begun.size() && delimiter_ == 0 &&
            pieces_[pieces_.size() - period_].kind == Kind::String) {
            next = begun;
        }
        if (!next) { break; }
        if (predicted.empty() && !begun.empty()) {
            if (!next->starts_with(begun)) { break; }
            out.append(*next, begun.size());
        } else {
            out += *next;
        }
        predicted.push_back(std::move(*next));
    }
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
        if (text_.size() - token_ends_[i] >= kContext) {
            begin = token_ends_[i];
            break;
        }
    }
    const std::size_t context = text_.size() - begin;
    std::vector<TokenId> ids  = sources_->encode(text_.substr(begin) + ahead);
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

std::optional<std::string> RecordPredictor::from_list(std::size_t index, Kind kind) const {
    if (columns_.empty()) { return std::nullopt; }
    const Source& source = columns_[index % period_];
    if (source.field < 0) { return std::nullopt; }
    const List& list  = lists_[list_];
    const auto record = static_cast<std::ptrdiff_t>(source.record) + step_ * static_cast<std::ptrdiff_t>((index - source.at) / period_);
    const std::string* value = list.value(record, static_cast<std::uint32_t>(source.field));
    if (value == nullptr) { return std::nullopt; }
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
    if (columns_.empty()) {
        std::map<std::array<std::ptrdiff_t, 3>, int> votes; // list, record, step
        for (std::size_t i = n - period_; i < n; ++i) {
            if (!varies(i) || text(pieces_[i]) == text(pieces_[i - period_])) { continue; }
            for (std::size_t l = 0; l < lists_.size(); ++l) {
                const List& list      = lists_[l];
                const auto [from, to] = list.places.equal_range(hash_of(inside(i)));
                int looked            = 0;
                for (auto place = from; place != to && looked < 64; ++place, ++looked) {
                    const auto [record, field] = place->second;
                    for (const std::ptrdiff_t step : {1, -1}) {
                        const auto other = static_cast<std::ptrdiff_t>(record) - step;
                        if (is(list.value(other, field), i - period_)) {
                            ++votes[{static_cast<std::ptrdiff_t>(l), static_cast<std::ptrdiff_t>(record), step}];
                        }
                    }
                }
            }
        }
        if (votes.empty()) { return; }
        const auto best = std::ranges::max_element(votes, {}, [](const auto& vote) { return vote.second; });
        list_           = static_cast<std::size_t>(best->first[0]);
        step_           = best->first[2];
        columns_.assign(period_, Source{});
        for (std::size_t i = n - period_; i < n; ++i) { columns_[i % period_] = {.field = -1, .at = i, .record = static_cast<std::size_t>(best->first[1])}; }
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
            for (const auto& [field, unused] : list.records[static_cast<std::size_t>(record)]) {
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
                              .record = static_cast<std::size_t>(record)};
                    break;
                }
            }
            if (source.field >= 0) { break; }
        }
    }
}

void RecordPredictor::parse_lists() {
    parsed_ = true;
    for (const std::string& source : sources_->texts) {
        const std::string_view text(source);
        for (std::size_t at = text.find('{'); at != std::string_view::npos;) {
            // Objects one after another, with commas or line breaks between them.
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
                if (next >= text.size() || text[next] != '{') { break; }
            }
            if (list.records.size() >= 3 && !paths.empty()) {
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
            }
            at = text.find('{', std::max(end, at + 1));
        }
    }
}

} // namespace infernix::runtime::speculative
