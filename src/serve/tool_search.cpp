#include "serve/tool_search.h"

#include "serve/request_json.h"
#include "text/unicode.h"
#include "text/json_input.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

namespace unicode = infernix::text::unicode_internal;

using Field = ToolSearchIndex::Field;

// Instructions a compiled pattern may hold, and simulation steps one search may take. A step is
// one live NFA state at one input position, so the budget bounds the search's time directly.
constexpr std::size_t kMaximumProgram     = 10000;
constexpr std::size_t kMaximumCompileWork = 1'000'000;
constexpr std::uint64_t kMaximumSteps     = 200'000'000;
constexpr std::int32_t kInfiniteRepeat    = -1;
constexpr std::int32_t kMaximumCodePoint  = 0x10ffff;

[[noreturn]] void invalid_pattern(const std::string& message, std::size_t position) {
    throw ToolSearchInputError("Invalid regular expression pattern: " + message + " at position " +
                               std::to_string(position));
}

[[noreturn]] void unsupported_pattern(const std::string& construct, std::size_t position) {
    throw ToolSearchInputError("Unsupported regular expression pattern: " + construct +
                               " at position " + std::to_string(position) +
                               " needs backtracking, which tool search does not run");
}

std::vector<std::int32_t> code_points(std::string_view text) {
    std::vector<std::int32_t> result;
    result.reserve(text.size());
    for (const unicode::CodepointSpan span : unicode::utf8_codepoints(text, "tool search text")) {
        result.push_back(span.value);
    }
    return result;
}

Field make_field(std::string_view text) {
    Field field;
    field.text = code_points(text);
    field.folded.reserve(field.text.size());
    for (const std::int32_t value : field.text) {
        field.folded.push_back(unicode::simple_lowercase(value));
    }
    return field;
}

// Python's str.isspace() set: the Unicode White_Space property (Zs/Zl/Zp, \t..\r, U+0085) and
// \x1c-\x1f.
bool python_space(std::int32_t value) {
    return unicode::is_whitespace(value) || (value >= 0x1c && value <= 0x1f);
}

// Unicode ID_Start (letters, Nl, Other_ID_Start) and ID_Continue (adds marks, Nd, Pc, Other_ID_Continue),
// the characters str.isidentifier() accepts in a group name. Nl is listed by range: no predicate exists.
bool identifier_start(std::int32_t value) {
    if (value == '_' || unicode::is_letter(value)) { return true; }
    constexpr std::pair<std::int32_t, std::int32_t> kStartRanges[] = {
        {0x1885, 0x1886}, {0x2118, 0x2118}, {0x212e, 0x212e}, {0x309b, 0x309c}, {0x16ee, 0x16f0},
        {0x2160, 0x2182}, {0x2185, 0x2188}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303a},
        {0xa6e6, 0xa6ef}, {0x10140, 0x10174}, {0x10341, 0x10341}, {0x1034a, 0x1034a},
        {0x103d1, 0x103d5}, {0x12400, 0x1246e},
    };
    for (const auto& [low, high] : kStartRanges) {
        if (value >= low && value <= high) { return true; }
    }
    return false;
}

bool identifier_continue(std::int32_t value) {
    if (identifier_start(value) || unicode::is_decimal_digit(value) || unicode::is_mark(value)) { return true; }
    constexpr std::pair<std::int32_t, std::int32_t> kContinueRanges[] = {
        {0xb7, 0xb7},     {0x387, 0x387},   {0x1369, 0x1371}, {0x19da, 0x19da}, {0x203f, 0x2040},
        {0x2054, 0x2054}, {0xfe33, 0xfe34}, {0xfe4d, 0xfe4f}, {0xff3f, 0xff3f},
    };
    for (const auto& [low, high] : kContinueRanges) {
        if (value >= low && value <= high) { return true; }
    }
    return false;
}

bool python_word(std::int32_t value, bool ascii) {
    if (ascii || value < 0x80) {
        return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
               (value >= '0' && value <= '9') || value == '_';
    }
    return unicode::is_letter(value) || unicode::is_number(value);
}

bool python_digit(std::int32_t value, bool ascii) {
    if (ascii || value < 0x80) { return value >= '0' && value <= '9'; }
    return unicode::is_decimal_digit(value);
}

bool python_class_space(std::int32_t value, bool ascii) {
    if (ascii || value < 0x80) {
        return value == ' ' || (value >= '\t' && value <= '\r') || (!ascii && value >= 0x1c && value <= 0x1f);
    }
    return python_space(value);
}

// ---------------------------------------------------------------------------------------------
// Case-insensitive matching as Python's re does it. ASCII mode folds only A-Z. Unicode mode compares
// simple lowercase mappings, plus the extra equivalences of re._casefix (3.13) that lowercasing alone
// misses (i/dotless i, s/long s, sigma/final sigma, mu/micro, ...), listed by lowercase code point.

constexpr std::pair<std::int32_t, std::int32_t> kExtraCases[] = {
    {0x69, 0x131},   {0x73, 0x17f},   {0xb5, 0x3bc},   {0x131, 0x69},   {0x17f, 0x73},   {0x345, 0x3b9},
    {0x345, 0x1fbe}, {0x390, 0x1fd3}, {0x3b0, 0x1fe3}, {0x3b2, 0x3d0},  {0x3b5, 0x3f5},  {0x3b8, 0x3d1},
    {0x3b9, 0x345},  {0x3b9, 0x1fbe}, {0x3ba, 0x3f0},  {0x3bc, 0xb5},   {0x3c0, 0x3d6},  {0x3c1, 0x3f1},
    {0x3c2, 0x3c3},  {0x3c3, 0x3c2},  {0x3c6, 0x3d5},  {0x3d0, 0x3b2},  {0x3d1, 0x3b8},  {0x3d5, 0x3c6},
    {0x3d6, 0x3c0},  {0x3f0, 0x3ba},  {0x3f1, 0x3c1},  {0x3f5, 0x3b5},  {0x432, 0x1c80}, {0x434, 0x1c81},
    {0x43e, 0x1c82}, {0x441, 0x1c83}, {0x442, 0x1c84}, {0x442, 0x1c85}, {0x44a, 0x1c86}, {0x463, 0x1c87},
    {0x1c80, 0x432}, {0x1c81, 0x434}, {0x1c82, 0x43e}, {0x1c83, 0x441}, {0x1c84, 0x442}, {0x1c84, 0x1c85},
    {0x1c85, 0x442}, {0x1c85, 0x1c84}, {0x1c86, 0x44a}, {0x1c87, 0x463}, {0x1c88, 0xa64b}, {0x1e61, 0x1e9b},
    {0x1e9b, 0x1e61}, {0x1fbe, 0x345}, {0x1fbe, 0x3b9}, {0x1fd3, 0x390}, {0x1fe3, 0x3b0}, {0xa64b, 0x1c88},
    {0xfb05, 0xfb06}, {0xfb06, 0xfb05},
};

std::int32_t ascii_lowercase(std::int32_t value) {
    return value >= 'A' && value <= 'Z' ? value + ('a' - 'A') : value;
}

// The extra equivalents of the lowercase code point `lower` (a contiguous run of kExtraCases).
std::pair<const std::pair<std::int32_t, std::int32_t>*, const std::pair<std::int32_t, std::int32_t>*>
extra_cases(std::int32_t lower) {
    const auto* first = std::begin(kExtraCases);
    const auto* last  = std::end(kExtraCases);
    const auto* begin = std::lower_bound(first, last, lower,
                                         [](const auto& item, std::int32_t key) { return item.first < key; });
    const auto* end   = begin;
    while (end != last && end->first == lower) { ++end; }
    return {begin, end};
}

bool has_extra_cases(std::int32_t lower) {
    const auto [begin, end] = extra_cases(lower);
    return begin != end;
}

// Whether text code point `lower` (already lowercased) matches the pattern literal `pattern_lower`.
bool extra_case_equivalent(std::int32_t pattern_lower, std::int32_t lower) {
    const auto [begin, end] = extra_cases(pattern_lower);
    return std::any_of(begin, end, [&](const auto& item) { return item.second == lower; });
}

// Every code point whose simple lowercase is `lower`, as sorted (lower, source) pairs. Cased characters
// all lie below U+20000.
const std::vector<std::pair<std::int32_t, std::int32_t>>& lowercase_sources() {
    static const std::vector<std::pair<std::int32_t, std::int32_t>> sources = [] {
        std::vector<std::pair<std::int32_t, std::int32_t>> result;
        for (std::int32_t value = 0; value < 0x20000; ++value) {
            const std::int32_t lower = unicode::simple_lowercase(value);
            if (lower != value) { result.emplace_back(lower, value); }
        }
        std::sort(result.begin(), result.end());
        return result;
    }();
    return sources;
}

// ---------------------------------------------------------------------------------------------
// Pattern representation

enum class Category : std::uint8_t {
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
};

struct CharClass {
    std::vector<std::pair<std::int32_t, std::int32_t>> ranges;
    std::vector<Category> categories;
    bool negated = false;
    bool fold    = false;
    bool ascii   = false;

    [[nodiscard]] bool in_ranges(std::int32_t value) const {
        for (const auto& [low, high] : ranges) {
            if (value >= low && value <= high) { return true; }
        }
        return false;
    }

    // Python lowercases the character and tests it against the lowercased members (plus their extra
    // equivalents): some member must lowercase to the character or to one of its equivalents.
    [[nodiscard]] bool in_ranges_folded(std::int32_t value) const {
        if (ascii) {
            const std::int32_t lower = ascii_lowercase(value);
            return in_ranges(lower) || (lower >= 'a' && lower <= 'z' && in_ranges(lower - ('a' - 'A')));
        }
        const std::int32_t lower = unicode::simple_lowercase(value);
        const auto member        = [&](std::int32_t target) {
            if (in_ranges(target)) { return true; }
            const auto& sources = lowercase_sources();
            auto at             = std::lower_bound(sources.begin(), sources.end(), std::pair{target, std::int32_t{0}});
            for (; at != sources.end() && at->first == target; ++at) {
                if (in_ranges(at->second)) { return true; }
            }
            return false;
        };
        if (member(lower)) { return true; }
        const auto [begin, end] = extra_cases(lower);
        return std::any_of(begin, end, [&](const auto& item) { return member(item.second); });
    }

    [[nodiscard]] bool contains_exact(std::int32_t value) const {
        if (in_ranges(value)) { return true; }
        return in_categories(value);
    }

    [[nodiscard]] bool in_categories(std::int32_t value) const {
        for (const Category category : categories) {
            switch (category) {
            case Category::Digit:
                if (python_digit(value, ascii)) { return true; }
                break;
            case Category::NotDigit:
                if (!python_digit(value, ascii)) { return true; }
                break;
            case Category::Word:
                if (python_word(value, ascii)) { return true; }
                break;
            case Category::NotWord:
                if (!python_word(value, ascii)) { return true; }
                break;
            case Category::Space:
                if (python_class_space(value, ascii)) { return true; }
                break;
            case Category::NotSpace:
                if (!python_class_space(value, ascii)) { return true; }
                break;
            }
        }
        return false;
    }

    [[nodiscard]] bool matches(std::int32_t value) const {
        bool inside = contains_exact(value);
        if (!inside && fold) {
            const std::int32_t lower = ascii ? ascii_lowercase(value) : unicode::simple_lowercase(value);
            inside = in_ranges_folded(value) || (lower != value && in_categories(lower));
        }
        return inside != negated;
    }
};

enum class Assertion : std::uint8_t {
    Start,          // \A, and ^ without MULTILINE
    LineStart,      // ^ with MULTILINE
    End,            // \Z
    EndOrFinalLine, // $ without MULTILINE: the end, or before a final newline
    LineEnd,        // $ with MULTILINE
    WordBoundary,
    NotWordBoundary,
};

enum class NodeKind : std::uint8_t {
    Empty,
    Literal,
    Any,
    Class,
    Assert,
    Concat,
    Alternate,
    Repeat,
};

struct Node {
    NodeKind kind = NodeKind::Empty;
    std::int32_t value = 0; // Literal code point
    bool fold          = false;
    bool dotall        = false;
    bool ascii         = false; // word boundaries under the ASCII flag
    std::size_t klass  = 0;     // Class index
    Assertion assertion = Assertion::Start;
    std::vector<std::size_t> children;
    std::int32_t minimum = 0;
    std::int32_t maximum = 0;
};

struct Flags {
    bool ignore_case = true; // the API searches case-insensitively
    bool dotall      = false;
    bool multiline   = false;
    bool verbose     = false;
    bool ascii       = false;
};

class PatternParser {
public:
    explicit PatternParser(std::vector<std::int32_t> pattern) : pattern_(std::move(pattern)) {}

    std::size_t parse() {
        parse_global_flags();
        const std::size_t root = parse_alternation(0);
        if (position_ < pattern_.size()) {
            // Only an unmatched ')' stops the top-level alternation early.
            invalid_pattern("unbalanced parenthesis", position_);
        }
        return root;
    }

    std::vector<Node> nodes;
    std::vector<CharClass> classes;

private:
    std::size_t add(Node node) {
        nodes.push_back(std::move(node));
        return nodes.size() - 1U;
    }

    [[nodiscard]] bool at_end() const { return position_ >= pattern_.size(); }
    [[nodiscard]] std::int32_t peek(std::size_t ahead = 0) const {
        return position_ + ahead < pattern_.size() ? pattern_[position_ + ahead] : -1;
    }

    void skip_verbose() {
        if (!flags_.verbose) { return; }
        while (!at_end()) {
            const std::int32_t value = peek();
            // Python skips only its ASCII whitespace set here, and a backslash pair (an escaped
            // newline included) is one token of a comment.
            if (value == ' ' || (value >= '\t' && value <= '\r')) {
                ++position_;
            } else if (value == '#') {
                while (!at_end() && peek() != '\n') { position_ += peek() == '\\' && position_ + 1U < pattern_.size() ? 2U : 1U; }
            } else {
                return;
            }
        }
    }

    // Verbose whitespace and comment groups (?#...): a comment is no item, so a quantifier after it
    // repeats the item before it, as Python's parser skips it.
    void skip_ignored() {
        for (;;) {
            skip_verbose();
            if (peek() != '(' || peek(1) != '?' || peek(2) != '#') { return; }
            const std::size_t start = position_;
            position_ += 3U;
            while (!at_end() && peek() != ')') { position_ += peek() == '\\' && position_ + 1U < pattern_.size() ? 2U : 1U; }
            if (at_end()) { invalid_pattern("missing ), unterminated comment", start); }
            ++position_;
        }
    }

    static bool flag_letter(std::int32_t value) {
        return value == 'a' || value == 'i' || value == 'L' || value == 'm' || value == 's' ||
               value == 'u' || value == 'x';
    }

    void apply_flag(Flags& flags, std::int32_t value, bool enable, std::size_t at) {
        switch (value) {
        case 'i':
            flags.ignore_case = enable;
            break;
        case 's':
            flags.dotall = enable;
            break;
        case 'm':
            flags.multiline = enable;
            break;
        case 'x':
            flags.verbose = enable;
            break;
        case 'a':
            if (!enable) { invalid_pattern("bad inline flag: cannot turn off flags 'a'", at); }
            flags.ascii = true;
            break;
        case 'u':
            if (!enable) { invalid_pattern("bad inline flag: cannot turn off flags 'u'", at); }
            flags.ascii = false;
            break;
        case 'L':
            invalid_pattern("bad inline flag: cannot use 'locale' flag with a str pattern", at);
        default:
            invalid_pattern("unknown flag", at);
        }
    }

    // Python accepts global flags `(?aiLmsux)` only at the start of the expression.
    void parse_global_flags() {
        // Comments are no item, so global flags may follow them; the a/u conflict spans every group.
        bool seen_ascii   = false;
        bool seen_unicode = false;
        for (;;) {
            skip_ignored();
            if (peek() != '(' || peek(1) != '?' || !flag_letter(peek(2))) { return; }
            std::size_t scan = position_ + 2U;
            while (scan < pattern_.size() && flag_letter(pattern_[scan])) { ++scan; }
            if (scan >= pattern_.size() || pattern_[scan] != ')') { return; }
            const auto holds = [&](std::int32_t letter) {
                return std::find(pattern_.begin() + static_cast<std::ptrdiff_t>(position_ + 2U),
                                 pattern_.begin() + static_cast<std::ptrdiff_t>(scan), letter) !=
                       pattern_.begin() + static_cast<std::ptrdiff_t>(scan);
            };
            seen_ascii   = seen_ascii || holds('a');
            seen_unicode = seen_unicode || holds('u');
            if (seen_ascii && seen_unicode) {
                invalid_pattern("bad inline flags: flags 'a', 'u' and 'L' are incompatible", scan);
            }
            for (std::size_t index = position_ + 2U; index < scan; ++index) {
                apply_flag(flags_, pattern_[index], true, index);
            }
            position_ = scan + 1U;
            skip_verbose();
        }
    }

    std::size_t parse_alternation(std::size_t depth) {
        if (depth > 200) { invalid_pattern("too many nested groups", position_); }
        std::vector<std::size_t> branches{parse_concatenation(depth)};
        while (peek() == '|') {
            ++position_;
            branches.push_back(parse_concatenation(depth));
        }
        if (branches.size() == 1U) { return branches.front(); }
        Node node;
        node.kind     = NodeKind::Alternate;
        node.children = std::move(branches);
        return add(std::move(node));
    }

    std::size_t parse_concatenation(std::size_t depth) {
        std::vector<std::size_t> items;
        for (;;) {
            skip_ignored();
            if (at_end() || peek() == '|' || peek() == ')') { break; }
            items.push_back(parse_repeat(depth));
        }
        if (items.size() == 1U) { return items.front(); }
        Node node;
        node.kind     = items.empty() ? NodeKind::Empty : NodeKind::Concat;
        node.children = std::move(items);
        return add(std::move(node));
    }

    std::optional<std::int32_t> parse_count() {
        std::optional<std::int32_t> count;
        while (!at_end() && peek() >= '0' && peek() <= '9') {
            const std::int64_t next =
                static_cast<std::int64_t>(count.value_or(0)) * 10 + (peek() - '0');
            // An oversized count is an error only once the brace proves to be a real repeat.
            if (next > std::numeric_limits<std::int32_t>::max()) {
                count_overflow_ = true;
                ++position_;
                continue;
            }
            count = static_cast<std::int32_t>(next);
            ++position_;
        }
        return count;
    }

    // `{m}`, `{m,}`, `{,n}`, `{m,n}`; anything else is a literal '{', as in Python.
    bool parse_braces(std::int32_t& minimum, std::int32_t& maximum) {
        const std::size_t start = position_;
        ++position_;
        count_overflow_ = false;
        const std::optional<std::int32_t> low = parse_count();
        std::optional<std::int32_t> high      = low;
        bool comma                             = false;
        if (peek() == ',') {
            comma = true;
            ++position_;
            high = parse_count();
        }
        if (peek() != '}' || (!low && !comma)) {
            position_ = start;
            return false;
        }
        ++position_;
        if (count_overflow_) { invalid_pattern("the repetition number is too large", start + 1U); }
        minimum = low.value_or(0);
        maximum = comma && !high ? kInfiniteRepeat : *high;
        if (maximum != kInfiniteRepeat && maximum < minimum) {
            invalid_pattern("min repeat greater than max repeat", start + 1U);
        }
        return true;
    }

    std::size_t parse_repeat(std::size_t depth) {
        const std::size_t atom_start = position_;
        std::size_t atom             = parse_atom(depth);
        bool repeated                = false;
        for (;;) {
            skip_ignored();
            const std::size_t at = position_;
            std::int32_t minimum = 0;
            std::int32_t maximum = 0;
            const std::int32_t value = peek();
            if (value == '*') {
                minimum = 0;
                maximum = kInfiniteRepeat;
                ++position_;
            } else if (value == '+') {
                minimum = 1;
                maximum = kInfiniteRepeat;
                ++position_;
            } else if (value == '?') {
                minimum = 0;
                maximum = 1;
                ++position_;
            } else if (value == '{') {
                if (!parse_braces(minimum, maximum)) { break; }
            } else {
                break;
            }
            if (repeated) { invalid_pattern("multiple repeat", at); }
            const NodeKind kind = nodes[atom].kind;
            if (kind == NodeKind::Assert) { invalid_pattern("nothing to repeat", atom_start); }
            if (peek() == '+') { unsupported_pattern("possessive repeat", position_); }
            if (peek() == '?') { ++position_; } // lazy: the same matches exist
            if (kind == NodeKind::Empty) {
                // An empty group repeated is still empty (Python accepts (?:){5}): no repeat node.
                repeated = true;
                continue;
            }
            Node node;
            node.kind     = NodeKind::Repeat;
            node.children = {atom};
            node.minimum  = minimum;
            node.maximum  = maximum;
            atom          = add(std::move(node));
            repeated      = true;
        }
        return atom;
    }

    std::size_t literal(std::int32_t value) {
        Node node;
        node.kind  = NodeKind::Literal;
        node.value = !flags_.ignore_case ? value
                     : flags_.ascii      ? ascii_lowercase(value)
                                         : unicode::simple_lowercase(value);
        node.fold  = flags_.ignore_case;
        node.ascii = flags_.ascii;
        return add(std::move(node));
    }

    std::size_t assertion(Assertion kind) {
        Node node;
        node.kind      = NodeKind::Assert;
        node.assertion = kind;
        node.ascii     = flags_.ascii;
        return add(std::move(node));
    }

    std::size_t category_class(Category category) {
        CharClass klass;
        klass.categories.push_back(category);
        klass.ascii = flags_.ascii;
        return class_node(std::move(klass));
    }

    std::size_t class_node(CharClass klass) {
        classes.push_back(std::move(klass));
        Node node;
        node.kind  = NodeKind::Class;
        node.klass = classes.size() - 1U;
        return add(std::move(node));
    }

    std::size_t parse_atom(std::size_t depth) {
        const std::size_t start  = position_;
        const std::int32_t value = peek();
        switch (value) {
        case '*':
        case '+':
        case '?':
            invalid_pattern("nothing to repeat", start);
        case '(':
            return parse_group(depth);
        case '[':
            return parse_class();
        case '.': {
            ++position_;
            Node node;
            node.kind   = NodeKind::Any;
            node.dotall = flags_.dotall;
            return add(std::move(node));
        }
        case '^':
            ++position_;
            return assertion(flags_.multiline ? Assertion::LineStart : Assertion::Start);
        case '$':
            ++position_;
            return assertion(flags_.multiline ? Assertion::LineEnd : Assertion::EndOrFinalLine);
        case '\\':
            return parse_escape();
        default:
            ++position_;
            return literal(value);
        }
    }

    std::size_t parse_group(std::size_t depth) {
        const std::size_t start = position_;
        ++position_; // '('
        Flags saved = flags_;
        if (peek() == '?') {
            ++position_;
            const std::int32_t kind = peek();
            if (kind == ':') {
                ++position_;
            } else if (kind == 'P' && peek(1) == '<') {
                position_ += 2U;
                parse_group_name(start);
            } else if (kind == 'P' && peek(1) == '=') {
                unsupported_pattern("backreference", start);
            } else if (kind == '<' && (peek(1) == '=' || peek(1) == '!')) {
                unsupported_pattern("lookbehind", start);
            } else if (kind == '=' || kind == '!') {
                unsupported_pattern("lookahead", start);
            } else if (kind == '>') {
                unsupported_pattern("atomic group", start);
            } else if (kind == '(') {
                unsupported_pattern("conditional group", start);
            } else if (flag_letter(kind) || kind == '-') {
                parse_scoped_flags(start);
            } else {
                std::string extension = kind >= 0 ? unicode::codepoint_to_utf8(kind) : std::string();
                if (kind == '<' && peek(1) >= 0) { extension += unicode::codepoint_to_utf8(peek(1)); }
                invalid_pattern("unknown extension ?" + extension, start + 1U);
            }
        }
        const std::size_t inner = parse_alternation(depth + 1U);
        if (peek() != ')') { invalid_pattern("missing ), unterminated subpattern", start); }
        ++position_;
        flags_ = saved;
        if (nodes[inner].kind == NodeKind::Assert) {
            // A group around one assertion can be repeated (Python: (?:^)?); a bare assertion cannot.
            Node group;
            group.kind     = NodeKind::Concat;
            group.children = {inner};
            return add(std::move(group));
        }
        return inner;
    }

    void parse_group_name(std::size_t start) {
        const std::size_t name_start = position_;
        while (!at_end() && peek() != '>') { ++position_; }
        if (at_end()) { invalid_pattern("missing >, unterminated name", name_start); }
        if (position_ == name_start) { invalid_pattern("missing group name", name_start); }
        // A Python identifier: XID_Start, then XID_Continue.
        for (std::size_t index = name_start; index < position_; ++index) {
            const std::int32_t value = pattern_[index];
            if (!(index == name_start ? identifier_start(value) : identifier_continue(value))) {
                invalid_pattern("bad character in group name", name_start);
            }
        }
        std::vector<std::int32_t> name(pattern_.begin() + static_cast<std::ptrdiff_t>(name_start),
                                       pattern_.begin() + static_cast<std::ptrdiff_t>(position_));
        if (std::find(group_names_.begin(), group_names_.end(), name) != group_names_.end()) {
            invalid_pattern("redefinition of group name", name_start);
        }
        group_names_.push_back(std::move(name));
        (void)start;
        ++position_; // '>'
    }

    // `(?flags-flags:...)`. A flag group without ':' after the start is a misplaced global flag.
    void parse_scoped_flags(std::size_t start) {
        bool enable = true;
        std::vector<std::int32_t> turned_on;
        std::vector<std::int32_t> turned_off;
        while (!at_end() && peek() != ':' && peek() != ')') {
            const std::int32_t value = peek();
            if (value == '-') {
                if (!enable) { invalid_pattern("bad inline flag", position_); }
                enable = false;
                if (peek(1) == ':' || peek(1) == ')') { invalid_pattern("missing flag", position_ + 1U); }
            } else if (flag_letter(value)) {
                if (!enable && (value == 'a' || value == 'u' || value == 'L')) {
                    invalid_pattern("bad inline flag: cannot turn off flags 'a', 'u' and 'L'",
                                    position_);
                }
                if (!enable && std::find(turned_on.begin(), turned_on.end(), value) != turned_on.end()) {
                    invalid_pattern("bad inline flags: flag turned on and off", position_ + 1U);
                }
                (enable ? turned_on : turned_off).push_back(value);
                apply_flag(flags_, value, enable, position_);
            } else {
                invalid_pattern("unknown flag", position_);
            }
            ++position_;
        }
        if (peek() != ':') { invalid_pattern("global flags not at the start of the expression", start); }
        if (std::find(turned_on.begin(), turned_on.end(), 'a') != turned_on.end() &&
            std::find(turned_on.begin(), turned_on.end(), 'u') != turned_on.end()) {
            invalid_pattern("bad inline flags: flags 'a', 'u' and 'L' are incompatible", position_);
        }
        ++position_;
    }

    std::int32_t parse_hex(std::size_t digits, std::size_t start, char letter) {
        std::int32_t value = 0;
        for (std::size_t index = 0; index < digits; ++index) {
            const std::int32_t digit = peek();
            int nibble               = -1;
            if (digit >= '0' && digit <= '9') {
                nibble = digit - '0';
            } else if (digit >= 'a' && digit <= 'f') {
                nibble = digit - 'a' + 10;
            } else if (digit >= 'A' && digit <= 'F') {
                nibble = digit - 'A' + 10;
            }
            if (nibble < 0) {
                invalid_pattern(std::string("incomplete escape \\") + letter, start);
            }
            // Checked before the step, so an eighth digit cannot overflow (\U80000000 and up).
            if (value > (kMaximumCodePoint - nibble) / 16) {
                invalid_pattern(std::string("bad escape \\") + letter, start);
            }
            value = value * 16 + nibble;
            ++position_;
        }
        return value;
    }

    // An escape that denotes one code point, shared by atoms and classes; nullopt otherwise.
    std::optional<std::int32_t> character_escape(std::int32_t value, std::size_t start,
                                                 bool in_class) {
        switch (value) {
        case 'n':
            return '\n';
        case 't':
            return '\t';
        case 'r':
            return '\r';
        case 'f':
            return '\f';
        case 'v':
            return '\v';
        case 'a':
            return 0x07;
        case 'b':
            if (in_class) { return 0x08; }
            return std::nullopt;
        case 'x':
            return parse_hex(2, start, 'x');
        case 'u':
            return parse_hex(4, start, 'u');
        case 'U':
            return parse_hex(8, start, 'U');
        case 'N':
            unsupported_pattern("named character escape \\N", start);
        default:
            break;
        }
        if (value == '0' || (in_class && value >= '1' && value <= '7')) {
            // Octal: up to three digits.
            std::int32_t result = value - '0';
            for (int count = 1; count < 3 && peek() >= '0' && peek() <= '7'; ++count) {
                result = result * 8 + (peek() - '0');
                ++position_;
            }
            if (result > 0377) { invalid_pattern("octal escape value outside of range 0-0o377", start); }
            return result;
        }
        if (!in_class && value >= '1' && value <= '7' && peek() >= '0' && peek() <= '7' && peek(1) >= '0' &&
            peek(1) <= '7') {
            // Three octal digits are an octal escape, not a group reference (Python's rule).
            const std::int32_t result = (value - '0') * 64 + (peek() - '0') * 8 + (peek(1) - '0');
            position_ += 2U;
            if (result > 0377) { invalid_pattern("octal escape value outside of range 0-0o377", start); }
            return result;
        }
        if (value >= '1' && value <= '9') { unsupported_pattern("backreference", start); }
        if ((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z')) {
            invalid_pattern("bad escape \\" + std::string(1, static_cast<char>(value)), start);
        }
        return value; // escaped punctuation or a non-ASCII character stands for itself
    }

    std::optional<Category> category_escape(std::int32_t value) const {
        switch (value) {
        case 'd':
            return Category::Digit;
        case 'D':
            return Category::NotDigit;
        case 'w':
            return Category::Word;
        case 'W':
            return Category::NotWord;
        case 's':
            return Category::Space;
        case 'S':
            return Category::NotSpace;
        default:
            return std::nullopt;
        }
    }

    std::size_t parse_escape() {
        const std::size_t start = position_;
        ++position_;
        if (at_end()) { invalid_pattern("bad escape (end of pattern)", start); }
        const std::int32_t value = peek();
        ++position_;
        if (const std::optional<Category> category = category_escape(value)) {
            return category_class(*category);
        }
        switch (value) {
        case 'A':
            return assertion(Assertion::Start);
        case 'Z':
            return assertion(Assertion::End);
        case 'b':
            return assertion(Assertion::WordBoundary);
        case 'B':
            return assertion(Assertion::NotWordBoundary);
        default:
            break;
        }
        return literal(*character_escape(value, start, false));
    }

    std::size_t parse_class() {
        const std::size_t start = position_;
        ++position_; // '['
        CharClass klass;
        klass.fold  = flags_.ignore_case;
        klass.ascii = flags_.ascii;
        if (peek() == '^') {
            klass.negated = true;
            ++position_;
        }
        bool first = true;
        for (;;) {
            if (at_end()) { invalid_pattern("unterminated character set", start); }
            const std::size_t item_start = position_;
            std::int32_t value           = peek();
            if (value == ']' && !first) {
                ++position_;
                break;
            }
            first = false;
            // One class member: a code point, or a category escape that cannot bound a range.
            std::optional<std::int32_t> low;
            ++position_;
            if (value == '\\') {
                if (at_end()) { invalid_pattern("unterminated character set", start); }
                const std::int32_t escaped = peek();
                ++position_;
                if (const std::optional<Category> category = category_escape(escaped)) {
                    klass.categories.push_back(*category);
                    if (peek() == '-' && peek(1) != ']' && peek(1) != -1) {
                        invalid_pattern("bad character range", item_start);
                    }
                    continue;
                }
                low = character_escape(escaped, item_start, true);
            } else {
                low = value;
            }
            if (peek() == '-' && peek(1) != ']' && peek(1) != -1) {
                ++position_; // '-'
                const std::size_t high_start = position_;
                std::int32_t high            = peek();
                ++position_;
                if (high == '\\') {
                    if (at_end()) { invalid_pattern("unterminated character set", start); }
                    const std::int32_t escaped = peek();
                    ++position_;
                    if (category_escape(escaped)) {
                        invalid_pattern("bad character range", item_start);
                    }
                    high = *character_escape(escaped, high_start, true);
                }
                if (high < *low) { invalid_pattern("bad character range", item_start); }
                klass.ranges.emplace_back(*low, high);
            } else {
                klass.ranges.emplace_back(*low, *low);
            }
        }
        return class_node(std::move(klass));
    }

    std::vector<std::int32_t> pattern_;
    std::vector<std::vector<std::int32_t>> group_names_;
    std::size_t position_ = 0;
    bool count_overflow_  = false;
    Flags flags_;
};

// ---------------------------------------------------------------------------------------------
// Thompson-NFA program and simulation

enum class Op : std::uint8_t {
    Literal,
    FoldedLiteral,      // Unicode case-insensitive; x is nonzero when the literal has extra equivalents
    AsciiFoldedLiteral, // ASCII case-insensitive
    Any,
    AnyNewline,
    Class,
    Assert,
    Split,
    Jump,
    Match,
};

struct Instruction {
    Op op               = Op::Match;
    std::int32_t value  = 0;
    bool ascii          = false;
    Assertion assertion = Assertion::Start;
    std::uint32_t x     = 0;
    std::uint32_t y     = 0;
};

class Compiler {
public:
    Compiler(const std::vector<Node>& nodes) : nodes_(nodes) {}

    std::vector<Instruction> compile(std::size_t root) {
        emit_node(root);
        emit({.op = Op::Match});
        return std::move(program_);
    }

private:
    std::uint32_t here() const { return static_cast<std::uint32_t>(program_.size()); }

    std::uint32_t emit(Instruction instruction) {
        if (program_.size() >= kMaximumProgram) {
            throw ToolSearchInputError("Invalid regular expression pattern: the pattern expands "
                                       "to more than " +
                                       std::to_string(kMaximumProgram) + " NFA states");
        }
        program_.push_back(instruction);
        return here() - 1U;
    }

    void emit_node(std::size_t index) {
        // Repeats of subpatterns that emit nothing (`(?:a{0}){1000000}`) cost work, not states.
        if (++work_ > kMaximumCompileWork) {
            throw ToolSearchInputError("Invalid regular expression pattern: the pattern's "
                                       "repetitions are too large to compile");
        }
        const Node& node = nodes_[index];
        switch (node.kind) {
        case NodeKind::Empty:
            return;
        case NodeKind::Literal:
            if (!node.fold) {
                emit({.op = Op::Literal, .value = node.value});
            } else if (node.ascii) {
                emit({.op = Op::AsciiFoldedLiteral, .value = node.value});
            } else {
                emit({.op = Op::FoldedLiteral, .value = node.value, .x = has_extra_cases(node.value) ? 1U : 0U});
            }
            return;
        case NodeKind::Any:
            emit({.op = node.dotall ? Op::AnyNewline : Op::Any});
            return;
        case NodeKind::Class:
            emit({.op = Op::Class, .value = static_cast<std::int32_t>(node.klass)});
            return;
        case NodeKind::Assert:
            emit({.op = Op::Assert, .ascii = node.ascii, .assertion = node.assertion});
            return;
        case NodeKind::Concat:
            for (const std::size_t child : node.children) { emit_node(child); }
            return;
        case NodeKind::Alternate: {
            std::vector<std::uint32_t> exits;
            for (std::size_t branch = 0; branch < node.children.size(); ++branch) {
                if (branch + 1U == node.children.size()) {
                    emit_node(node.children[branch]);
                    break;
                }
                const std::uint32_t split = emit({.op = Op::Split});
                program_[split].x         = here();
                emit_node(node.children[branch]);
                exits.push_back(emit({.op = Op::Jump}));
                program_[split].y = here();
            }
            for (const std::uint32_t jump : exits) { program_[jump].x = here(); }
            return;
        }
        case NodeKind::Repeat:
            emit_repeat(node);
            return;
        }
    }

    void emit_repeat(const Node& node) {
        const std::size_t child = node.children.front();
        for (std::int32_t count = 0; count < node.minimum; ++count) { emit_node(child); }
        if (node.maximum == kInfiniteRepeat) {
            const std::uint32_t loop = emit({.op = Op::Split});
            program_[loop].x         = here();
            emit_node(child);
            emit({.op = Op::Jump, .x = loop});
            program_[loop].y = here();
            return;
        }
        std::vector<std::uint32_t> skips;
        for (std::int32_t count = node.minimum; count < node.maximum; ++count) {
            const std::uint32_t split = emit({.op = Op::Split});
            program_[split].x         = here();
            skips.push_back(split);
            emit_node(child);
        }
        for (const std::uint32_t split : skips) { program_[split].y = here(); }
    }

    const std::vector<Node>& nodes_;
    std::vector<Instruction> program_;
    std::size_t work_ = 0;
};

class SparseSet {
public:
    explicit SparseSet(std::size_t capacity) : dense_(capacity), sparse_(capacity) {}

    bool insert(std::uint32_t value) {
        if (contains(value)) { return false; }
        sparse_[value]  = static_cast<std::uint32_t>(size_);
        dense_[size_++] = value;
        return true;
    }

    [[nodiscard]] bool contains(std::uint32_t value) const {
        const std::uint32_t slot = sparse_[value];
        return slot < size_ && dense_[slot] == value;
    }

    void clear() noexcept { size_ = 0; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::uint32_t operator[](std::size_t index) const { return dense_[index]; }

private:
    std::vector<std::uint32_t> dense_;
    std::vector<std::uint32_t> sparse_;
    std::size_t size_ = 0;
};

class Matcher {
public:
    Matcher(const std::vector<Instruction>& program, const std::vector<CharClass>& classes)
        : program_(program), classes_(classes), current_(program.size()), next_(program.size()) {
        stack_.reserve(program.size());
    }

    // Whether `field` contains a match anywhere (re.search).
    bool search(const Field& field, std::uint64_t& steps) {
        const std::size_t length = field.text.size();
        current_.clear();
        for (std::size_t position = 0;; ++position) {
            if (add(current_, 0, field, position)) { return true; }
            if (position == length) { return false; }
            steps += current_.size();
            if (steps > kMaximumSteps) {
                throw ToolSearchBudgetExceeded("tool search exceeded its execution budget");
            }
            next_.clear();
            const std::int32_t text   = field.text[position];
            const std::int32_t folded = field.folded[position];
            for (std::size_t index = 0; index < current_.size(); ++index) {
                const std::uint32_t pc         = current_[index];
                const Instruction& instruction = program_[pc];
                bool advance                   = false;
                switch (instruction.op) {
                case Op::Literal:
                    advance = text == instruction.value;
                    break;
                case Op::FoldedLiteral:
                    advance = folded == instruction.value ||
                              (instruction.x != 0 && extra_case_equivalent(instruction.value, folded));
                    break;
                case Op::AsciiFoldedLiteral:
                    advance = ascii_lowercase(text) == instruction.value;
                    break;
                case Op::Any:
                    advance = text != '\n';
                    break;
                case Op::AnyNewline:
                    advance = true;
                    break;
                case Op::Class:
                    advance = classes_[static_cast<std::size_t>(instruction.value)].matches(text);
                    break;
                default:
                    break;
                }
                if (advance && add(next_, pc + 1U, field, position + 1U)) { return true; }
            }
            std::swap(current_, next_);
        }
    }

private:
    static bool holds(const Instruction& instruction, const Field& field, std::size_t position) {
        const std::size_t length = field.text.size();
        const auto word          = [&](std::size_t at) {
            return python_word(field.text[at], instruction.ascii);
        };
        switch (instruction.assertion) {
        case Assertion::Start:
            return position == 0;
        case Assertion::LineStart:
            return position == 0 || field.text[position - 1U] == '\n';
        case Assertion::End:
            return position == length;
        case Assertion::EndOrFinalLine:
            return position == length ||
                   (position + 1U == length && field.text[position] == '\n');
        case Assertion::LineEnd:
            return position == length || field.text[position] == '\n';
        case Assertion::WordBoundary:
        case Assertion::NotWordBoundary: {
            const bool before   = position > 0 && word(position - 1U);
            const bool after    = position < length && word(position);
            const bool boundary = before != after;
            return instruction.assertion == Assertion::WordBoundary ? boundary : !boundary;
        }
        }
        return false;
    }

    // Follows the empty transitions from `start`; true when a Match state is reached.
    bool add(SparseSet& set, std::uint32_t start, const Field& field, std::size_t position) {
        stack_.clear();
        stack_.push_back(start);
        while (!stack_.empty()) {
            const std::uint32_t pc = stack_.back();
            stack_.pop_back();
            if (!set.insert(pc)) { continue; }
            const Instruction& instruction = program_[pc];
            switch (instruction.op) {
            case Op::Match:
                return true;
            case Op::Jump:
                stack_.push_back(instruction.x);
                break;
            case Op::Split:
                stack_.push_back(instruction.y);
                stack_.push_back(instruction.x);
                break;
            case Op::Assert:
                if (holds(instruction, field, position)) { stack_.push_back(pc + 1U); }
                break;
            default:
                break;
            }
        }
        return false;
    }

    const std::vector<Instruction>& program_;
    const std::vector<CharClass>& classes_;
    SparseSet current_;
    SparseSet next_;
    std::vector<std::uint32_t> stack_;
};

// ---------------------------------------------------------------------------------------------
// BM25 tokens

bool lowercase_letter(std::int32_t value) {
    return unicode::simple_uppercase(value) != value && unicode::simple_lowercase(value) == value;
}

bool uppercase_letter(std::int32_t value) {
    return unicode::simple_lowercase(value) != value && unicode::simple_uppercase(value) == value;
}

std::string normalize_token(const std::vector<std::int32_t>& token) {
    std::size_t length = token.size();
    // A final plural "s" (not "ss") is removed from tokens longer than three characters.
    if (length > 3U && token[length - 1U] == 's' && token[length - 2U] != 's') { --length; }
    std::string result;
    for (std::size_t index = 0; index < length; ++index) {
        result += unicode::codepoint_to_utf8(token[index]);
    }
    return result;
}

std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> token;
    std::int32_t previous = 0;
    const auto flush      = [&] {
        if (!token.empty()) { tokens.push_back(normalize_token(token)); }
        token.clear();
    };
    // Canonically equivalent spellings (composed or decomposed) are one term.
    const std::string normalized = unicode::normalize_nfc(text);
    for (const unicode::CodepointSpan span : unicode::utf8_codepoints(normalized, "tool search text")) {
        const std::int32_t value = span.value;
        const bool part =
            unicode::is_letter(value) || unicode::is_number(value) || unicode::is_mark(value);
        if (!part) {
            flush();
            previous = 0;
            continue;
        }
        if (!token.empty() && lowercase_letter(previous) && uppercase_letter(value)) { flush(); }
        token.push_back(unicode::simple_lowercase(value));
        previous = value;
    }
    flush();
    return tokens;
}

// The searched fields of one declaration: its name, description, and the names and descriptions
// of its input schema's top-level properties.
std::vector<std::string> searched_fields(const ToolDefinition& tool) {
    std::vector<std::string> fields{tool.name};
    if (!tool.description.empty()) { fields.push_back(tool.description); }
    const RequestJson schema = text::parse_ordered_json(tool.input_schema_json, false);
    if (!schema.is_object() || !schema.contains("properties") ||
        !schema.at("properties").is_object()) {
        return fields;
    }
    for (const auto& [name, property] : schema.at("properties").items()) {
        fields.push_back(name);
        if (property.is_object() && property.contains("description") &&
            property.at("description").is_string()) {
            fields.push_back(property.at("description").get<std::string>());
        }
    }
    return fields;
}

} // namespace

ToolSearchIndex::ToolSearchIndex(std::span<const ToolDefinition> tools) {
    documents_.reserve(tools.size());
    double total_length = 0.0;
    for (std::size_t index = 0; index < tools.size(); ++index) {
        Document document;
        std::unordered_map<std::uint32_t, std::uint32_t> counts;
        const std::vector<std::string> fields = searched_fields(tools[index]);
        for (std::size_t field = 0; field < fields.size(); ++field) {
            document.fields.push_back(make_field(fields[field]));
            const std::uint32_t weight = field == 0 ? 2U : 1U;
            for (const std::string& token : tokenize(fields[field])) {
                const auto [position, inserted] =
                    term_ids_.emplace(token, static_cast<std::uint32_t>(term_ids_.size()));
                if (inserted) { postings_.emplace_back(); }
                counts[position->second] += weight;
                document.length += weight;
            }
        }
        for (const auto& [term, count] : counts) {
            postings_[term].push_back(
                Posting{.document = static_cast<std::uint32_t>(index), .count = count});
        }
        total_length += document.length;
        documents_.push_back(std::move(document));
    }
    average_length_ = documents_.empty() ? 0.0 : total_length / static_cast<double>(documents_.size());
}

std::vector<std::size_t> ToolSearchIndex::regex(std::string_view pattern, std::size_t limit) const {
    std::vector<std::int32_t> points;
    try {
        points = code_points(pattern);
    } catch (const std::invalid_argument& error) { throw ToolSearchInputError(error.what()); }
    if (points.size() > kToolSearchMaximumPattern) {
        throw ToolSearchInputError("Invalid regular expression pattern: the pattern has " +
                                   std::to_string(points.size()) + " characters, more than " +
                                   std::to_string(kToolSearchMaximumPattern));
    }
    PatternParser parser(std::move(points));
    const std::size_t root                 = parser.parse();
    const std::vector<Instruction> program = Compiler(parser.nodes).compile(root);
    Matcher matcher(program, parser.classes);

    std::vector<std::size_t> by_name;
    std::vector<std::size_t> by_other;
    std::uint64_t steps = 0;
    for (std::size_t index = 0; index < documents_.size(); ++index) {
        const std::vector<Field>& fields = documents_[index].fields;
        if (matcher.search(fields.front(), steps)) {
            by_name.push_back(index);
            continue;
        }
        for (std::size_t field = 1; field < fields.size(); ++field) {
            if (matcher.search(fields[field], steps)) {
                by_other.push_back(index);
                break;
            }
        }
    }
    by_name.insert(by_name.end(), by_other.begin(), by_other.end());
    if (by_name.size() > limit) { by_name.resize(limit); }
    return by_name;
}

std::vector<std::size_t> ToolSearchIndex::bm25(std::string_view query, std::size_t limit) const {
    std::vector<std::string> terms;
    try {
        // The limit counts the characters of the NFC form the search reads, so a decomposed spelling is as long as
        // its composed one (and the request body's own byte limit bounds the raw text).
        const std::string normalized = unicode::normalize_nfc(query);
        if (code_points(normalized).size() > kToolSearchMaximumQuery) {
            throw ToolSearchInputError("the query has more than " +
                                       std::to_string(kToolSearchMaximumQuery) + " characters");
        }
        terms = tokenize(normalized);
    } catch (const ToolSearchInputError&) { throw; } catch (const std::invalid_argument& error) {
        throw ToolSearchInputError(error.what());
    }
    if (terms.empty()) { throw ToolSearchInputError("the query contains no searchable words"); }
    std::sort(terms.begin(), terms.end());
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());

    constexpr double k1 = 1.2;
    constexpr double b  = 0.75;
    const double count  = static_cast<double>(documents_.size());
    std::vector<double> scores(documents_.size(), 0.0);
    for (const std::string& term : terms) {
        const auto found = term_ids_.find(term);
        if (found == term_ids_.end()) { continue; }
        const std::vector<Posting>& postings = postings_[found->second];
        const double frequency               = static_cast<double>(postings.size());
        const double idf = std::log(1.0 + (count - frequency + 0.5) / (frequency + 0.5));
        for (const Posting& posting : postings) {
            const double tf     = static_cast<double>(posting.count);
            const double length = documents_[posting.document].length;
            const double norm =
                average_length_ > 0.0 ? 1.0 - b + b * length / average_length_ : 1.0;
            scores[posting.document] += idf * tf * (k1 + 1.0) / (tf + k1 * norm);
        }
    }
    std::vector<std::size_t> ranked;
    for (std::size_t index = 0; index < scores.size(); ++index) {
        if (scores[index] > 0.0) { ranked.push_back(index); }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](std::size_t left, std::size_t right) { return scores[left] > scores[right]; });
    if (ranked.size() > limit) { ranked.resize(limit); }
    return ranked;
}

} // namespace infernix::serve
