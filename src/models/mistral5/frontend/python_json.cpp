#include "models/mistral5/frontend/python_json.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace infernix::models::mistral5::python_json {
namespace {

// CPython's int_max_str_digits default: a longer integer literal raises ValueError.
constexpr std::size_t kMaxIntDigits = 4300;

bool is_digit(char c) { return c >= '0' && c <= '9'; }

int hex_value(char c) {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
    if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
    return -1;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// CPython's _json scanner over UTF-8 text (every structural character is ASCII, so bytes stand for code points).
class Parser {
public:
    explicit Parser(std::string_view text) : s_(text) {}

    std::optional<Value> document() {
        if (s_.size() >= 3 && s_.substr(0, 3) == "\xEF\xBB\xBF") { return std::nullopt; } // "Unexpected UTF-8 BOM"
        skip_ws();
        Value v;
        if (!value(v, 0)) { return std::nullopt; }
        skip_ws();
        if (i_ != s_.size()) { return std::nullopt; } // "Extra data"
        return v;
    }

private:
    std::string_view s_;
    std::size_t i_ = 0;

    [[nodiscard]] bool at(char c) const { return i_ < s_.size() && s_[i_] == c; }
    [[nodiscard]] bool starts(std::string_view word) const { return s_.substr(i_, word.size()) == word; }

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) { ++i_; }
    }

    bool value(Value& v, std::size_t depth) {
        if (i_ >= s_.size()) { return false; }
        const char c = s_[i_];
        if (c == '"') {
            ++i_;
            v.kind = Value::Kind::String;
            return string(v.text);
        }
        if (c == '{' || c == '[') {
            if (depth + 1 > kMaxDepth) { return false; } // RecursionError
            return c == '{' ? object(v, depth + 1) : array(v, depth + 1);
        }
        if (starts("null")) { return literal(v, Value::Kind::Null, "", 4); }
        if (starts("true")) { return literal(v, Value::Kind::True, "", 4); }
        if (starts("false")) { return literal(v, Value::Kind::False, "", 5); }
        if (starts("NaN")) { return literal(v, Value::Kind::Float, "NaN", 3); }
        if (starts("Infinity")) { return literal(v, Value::Kind::Float, "Infinity", 8); }
        if (starts("-Infinity")) { return literal(v, Value::Kind::Float, "-Infinity", 9); }
        if (c == '-' || is_digit(c)) { return number(v); }
        return false;
    }

    bool literal(Value& v, Value::Kind kind, const char* text, std::size_t length) {
        v.kind = kind;
        v.text = text;
        i_ += length;
        return true;
    }

    bool string(std::string& out) {
        out.clear();
        while (true) {
            if (i_ >= s_.size()) { return false; } // "Unterminated string"
            const auto c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') {
                ++i_;
                return true;
            }
            if (c < 0x20) { return false; } // "Invalid control character" (strict)
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                ++i_;
                continue;
            }
            ++i_;
            if (i_ >= s_.size()) { return false; }
            const char e = s_[i_++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                std::uint32_t cp = 0;
                if (!hex4(cp)) { return false; }
                if (cp >= 0xD800 && cp <= 0xDBFF && starts("\\u")) {
                    const std::size_t save = i_;
                    i_ += 2;
                    std::uint32_t low = 0;
                    if (!hex4(low)) { return false; }
                    if (low >= 0xDC00 && low <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else {
                        i_ = save; // CPython keeps the high surrogate alone and reads the next escape on its own
                    }
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) {
                    throw std::invalid_argument("JSON text holds a lone surrogate escape, which no UTF-8 text can carry");
                }
                append_utf8(out, cp);
                break;
            }
            default: return false; // "Invalid \\escape"
            }
        }
    }

    bool hex4(std::uint32_t& cp) {
        if (i_ + 4 > s_.size()) { return false; }
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const int h = hex_value(s_[i_ + k]);
            if (h < 0) { return false; }
            cp = cp * 16 + static_cast<std::uint32_t>(h);
        }
        i_ += 4;
        return true;
    }

    bool number(Value& v) {
        const std::size_t start = i_;
        if (at('-')) { ++i_; }
        if (i_ >= s_.size()) { return false; }
        if (s_[i_] == '0') {
            ++i_;
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && is_digit(s_[i_])) { ++i_; }
        } else {
            return false;
        }
        bool is_float = false;
        if (i_ + 1 < s_.size() && s_[i_] == '.' && is_digit(s_[i_ + 1])) {
            is_float = true;
            i_ += 2;
            while (i_ < s_.size() && is_digit(s_[i_])) { ++i_; }
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            const std::size_t e_start = i_;
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+')) { ++i_; }
            const std::size_t digits = i_;
            while (i_ < s_.size() && is_digit(s_[i_])) { ++i_; }
            if (i_ > digits) {
                is_float = true;
            } else {
                i_ = e_start; // no exponent digits: the number ends before the 'e'
            }
        }
        const std::string_view literal = s_.substr(start, i_ - start);
        if (!is_float) {
            const bool negative          = literal.front() == '-';
            const std::string_view digits = negative ? literal.substr(1) : literal;
            if (digits.size() > kMaxIntDigits) { return false; }
            v.kind = Value::Kind::Int;
            v.text = digits == "0" ? std::string("0") : std::string(literal);
            return true;
        }
        v.kind = Value::Kind::Float;
        v.text = float_text(parse_float(literal));
        return true;
    }

    // float(literal): correctly rounded, an overflow +-inf and an underflow +-0 (Python's float() raises for neither).
    static double parse_float(std::string_view literal) {
        double out          = 0.0;
        const auto result   = std::from_chars(literal.data(), literal.data() + literal.size(), out);
        const bool negative = literal.front() == '-';
        if (result.ec == std::errc::result_out_of_range) {
            // value = 0.d1d2... x 10^(order + exponent), d1 the first nonzero digit: the sign of order + exponent tells
            // an overflow from an underflow (either is hundreds of decades from 0).
            long long order = 0, exponent = 0;
            bool seen = false, after_point = false;
            std::size_t k = negative ? 1 : 0;
            for (; k < literal.size() && literal[k] != 'e' && literal[k] != 'E'; ++k) {
                const char c = literal[k];
                if (c == '.') {
                    after_point = true;
                } else if (!seen && c != '0') {
                    seen = true;
                    if (!after_point) { order = 1; }
                } else if (!seen) {
                    if (after_point) { --order; } // a zero between the point and the first nonzero digit
                } else if (!after_point) {
                    ++order;
                }
            }
            if (k < literal.size()) {
                const std::string_view e = literal.substr(k + 1);
                const bool e_negative     = !e.empty() && e.front() == '-';
                const std::string_view d  = e.substr(!e.empty() && (e.front() == '-' || e.front() == '+') ? 1 : 0);
                for (const char c : d) {
                    exponent = exponent * 10 + (c - '0');
                    if (exponent > 1'000'000'000LL) { break; }
                }
                if (e_negative) { exponent = -exponent; }
            }
            out = order + exponent > 0 ? HUGE_VAL : 0.0;
            if (negative) { out = -out; }
        }
        return out;
    }

    bool object(Value& v, std::size_t depth) {
        ++i_; // '{'
        v.kind = Value::Kind::Object;
        skip_ws();
        if (at('}')) {
            ++i_;
            return true;
        }
        while (true) {
            if (!at('"')) { return false; } // "Expecting property name enclosed in double quotes"
            ++i_;
            std::string key;
            if (!string(key)) { return false; }
            skip_ws();
            if (!at(':')) { return false; }
            ++i_;
            skip_ws();
            Value member;
            if (!value(member, depth)) { return false; }
            bool replaced = false;
            for (auto& [k, existing] : v.members) {
                if (k == key) {
                    existing = std::move(member);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) { v.members.emplace_back(std::move(key), std::move(member)); }
            skip_ws();
            if (at('}')) {
                ++i_;
                return true;
            }
            if (!at(',')) { return false; }
            ++i_;
            skip_ws();
        }
    }

    bool array(Value& v, std::size_t depth) {
        ++i_; // '['
        v.kind = Value::Kind::Array;
        skip_ws();
        if (at(']')) {
            ++i_;
            return true;
        }
        while (true) {
            Value item;
            if (!value(item, depth)) { return false; }
            v.items.push_back(std::move(item));
            skip_ws();
            if (at(']')) {
                ++i_;
                return true;
            }
            if (!at(',')) { return false; }
            ++i_;
            skip_ws();
        }
    }
};

void dump(const Value& v, std::string& out) {
    switch (v.kind) {
    case Value::Kind::Null: out += "null"; return;
    case Value::Kind::False: out += "false"; return;
    case Value::Kind::True: out += "true"; return;
    case Value::Kind::Int:
    case Value::Kind::Float: out += v.text; return;
    case Value::Kind::String: out += dumps_string(v.text); return;
    case Value::Kind::Array:
        out.push_back('[');
        for (std::size_t k = 0; k < v.items.size(); ++k) {
            if (k > 0) { out += ", "; }
            dump(v.items[k], out);
        }
        out.push_back(']');
        return;
    case Value::Kind::Object:
        out.push_back('{');
        for (std::size_t k = 0; k < v.members.size(); ++k) {
            if (k > 0) { out += ", "; }
            out += dumps_string(v.members[k].first);
            out += ": ";
            dump(v.members[k].second, out);
        }
        out.push_back('}');
        return;
    }
}

} // namespace

std::optional<Value> loads(std::string_view text) { return Parser(text).document(); }

std::string dumps(const Value& value) {
    std::string out;
    dump(value, out);
    return out;
}

std::string dumps_string(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char escape[8];
                std::snprintf(escape, sizeof escape, "\\u%04x", static_cast<unsigned>(c));
                out += escape;
            } else {
                out.push_back(ch);
            }
        }
    }
    out.push_back('"');
    return out;
}

std::string float_text(double value) {
    if (std::isnan(value)) { return "NaN"; }
    if (std::isinf(value)) { return value > 0 ? "Infinity" : "-Infinity"; }
    // The shortest round-trip digits d1.d2d3...e±E (to_chars' shortest scientific form, as repr's).
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
    const std::string_view sci(buffer, static_cast<std::size_t>(result.ptr - buffer));
    const bool negative     = sci.front() == '-';
    const std::size_t e_pos = sci.find('e');
    std::string digits;
    for (std::size_t k = negative ? 1 : 0; k < e_pos; ++k) {
        if (sci[k] != '.') { digits.push_back(sci[k]); }
    }
    int exponent = 0;
    std::from_chars(sci.data() + e_pos + (sci[e_pos + 1] == '+' ? 2 : 1), sci.data() + sci.size(), exponent);
    // Python's repr: decpt is the decimal point's place after the first digit's (value = 0.d1d2... x 10^decpt).
    const int decpt = exponent + 1;
    const int n     = static_cast<int>(digits.size());
    std::string out = negative ? "-" : "";
    if (decpt <= -4 || decpt > 16) {
        out += digits.substr(0, 1);
        if (n > 1) {
            out.push_back('.');
            out += digits.substr(1);
        }
        char e[16];
        std::snprintf(e, sizeof e, "e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
        out += e;
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-decpt), '0');
        out += digits;
    } else if (decpt >= n) {
        out += digits;
        out.append(static_cast<std::size_t>(decpt - n), '0');
        out += ".0";
    } else {
        out += digits.substr(0, static_cast<std::size_t>(decpt));
        out.push_back('.');
        out += digits.substr(static_cast<std::size_t>(decpt));
    }
    return out;
}

} // namespace infernix::models::mistral5::python_json
