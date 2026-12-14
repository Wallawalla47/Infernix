#include "runtime.h"
#include "unicode.h"
#include "value.h"

#include <sstream>
#include <string>
#include <cctype>
#include <vector>
#include <optional>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>

#ifdef _WIN32
#include <time.h>
namespace {
// localtime_r is a POSIX extension not provided by MSVC; emulate it with the
// thread-safe localtime_s (note the reversed argument order).
std::tm* localtime_r(const std::time_t* time, std::tm* result) {
    return ::localtime_s(result, time) == 0 ? result : nullptr;
}
} // namespace
#endif

namespace jinja {

// func_args method implementations

value func_args::get_kwarg(const std::string& key, value default_val) const {
    for (const auto& arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto* kwarg = cast_val<value_kwarg>(arg);
            if (kwarg->key == key) { return kwarg->val; }
        }
    }
    return default_val;
}

value func_args::get_kwarg_or_pos(const std::string& key, size_t pos) const {
    value val = get_kwarg(key, mk_val<value_undefined>());

    if (val->is_undefined() && pos < count() && !is_val<value_kwarg>(args[pos])) {
        return args[pos];
    }

    return val;
}

value func_args::get_pos(size_t pos) const {
    if (count() > pos) { return args[pos]; }
    throw raised_exception("Function '" + func_name + "' expected at least " +
                           std::to_string(pos + 1) + " arguments, got " + std::to_string(count()));
}

value func_args::get_pos(size_t pos, value default_val) const {
    if (count() > pos) { return args[pos]; }
    return default_val;
}

void func_args::push_back(const value& val) { args.push_back(val); }

void func_args::push_front(const value& val) { args.insert(args.begin(), val); }

const std::vector<value>& func_args::get_args() const { return args; }

static std::optional<int64_t> slice_bound(const value& val) {
    if (val->is_undefined() || val->is_none()) return std::nullopt;
    return val->as_int();
}

static value slice_value(const func_args& args) {
    args.ensure_count(4, 4);
    const auto input = args.get_pos(0);
    const auto start = slice_bound(args.get_pos(1));
    const auto stop  = slice_bound(args.get_pos(2));
    const auto step  = slice_bound(args.get_pos(3)).value_or(1);
    if (is_val<value_string>(input)) {
        return mk_val<value_string>(input->as_string().slice(start, stop, step));
    }
    const auto& array = input->as_array();
    const auto bounds = unicode::slice_indices(array.size(), start, stop, step);
    auto result       = mk_val<value_array>();
    for (int64_t i = bounds.start; step > 0 ? i < bounds.stop : i > bounds.stop;) {
        args.ctx.checkpoint();
        result->push_back(array[static_cast<size_t>(i)]);
        if ((step > 0 && i > INT64_MAX - step) || (step < 0 && i < INT64_MIN - step)) break;
        i += step;
    }
    return result;
}

static value split_string(const func_args& args, bool reverse) {
    args.ensure_count(1, 3);
    const auto separator = args.get_kwarg_or_pos("sep", 1);
    const auto count     = args.get_kwarg_or_pos("maxsplit", 2);
    const auto source    = args.get_pos(0)->as_string();
    std::optional<std::string> delimiter;
    if (!separator->is_undefined() && !separator->is_none())
        delimiter = separator->as_string().str();
    auto result = mk_val<value_array>();
    for (const auto& part :
         source.split(delimiter, count->is_undefined() ? -1 : count->as_int(), reverse)) {
        result->push_back(mk_val<value_string>(part));
    }
    return result;
}

template <typename T>
static value empty_value_fn(const func_args&) {
    if constexpr (std::is_same_v<T, value_int>) {
        return mk_val<T>(0);
    } else if constexpr (std::is_same_v<T, value_float>) {
        return mk_val<T>(0.0);
    } else if constexpr (std::is_same_v<T, value_bool>) {
        return mk_val<T>(false);
    } else {
        return mk_val<T>();
    }
}

template <typename T>
static value test_type_fn(const func_args& args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0));
    return mk_val<value_bool>(is_type);
}

template <typename T, typename U>
static value test_type_fn(const func_args& args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0));
    return mk_val<value_bool>(is_type);
}

template <typename T, typename U, typename V>
static value test_type_fn(const func_args& args) {
    args.ensure_count(1);
    bool is_type =
        is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0)) || is_val<V>(args.get_pos(0));
    return mk_val<value_bool>(is_type);
}

template <value_compare_op op>
static value test_compare_fn(const func_args& args) {
    args.ensure_count(2, 2);
    return mk_val<value_bool>(value_compare(args.get_pos(0), args.get_pos(1), op));
}

static value tojson(const func_args& args) {
    args.ensure_count(1, 5);
    value val_ascii      = args.get_kwarg_or_pos("ensure_ascii", 1);
    value val_indent     = args.get_kwarg_or_pos("indent", 2);
    value val_separators = args.get_kwarg_or_pos("separators", 3);
    value val_sort       = args.get_kwarg_or_pos("sort_keys", 4);
    int indent           = -1;

    if (is_val<value_int>(val_indent)) { indent = static_cast<int>(val_indent->as_int()); }
    const bool ensure_ascii = val_ascii->as_bool(); // undefined == false
    auto separators =
        (is_val<value_array>(val_separators) ? val_separators : mk_val<value_array>())->as_array();
    std::string item_sep =
        separators.size() > 0 ? separators[0]->as_string().str() : (indent < 0 ? ", " : ",");
    std::string key_sep  = separators.size() > 1 ? separators[1]->as_string().str() : ": ";
    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, ensure_ascii,
                                         val_sort->as_bool());
    // Serialization produces data, including nested keys and values.
    auto result = mk_val<value_string>(string(json_str, 0, true));
    if (args.get_pos(0)->origin)
        result->val_str.tag(args.get_pos(0)->origin, false);
    else if (is_val<value_string>(args.get_pos(0))) {
        const auto& parts = args.get_pos(0)->val_str.parts;
        const string_part* source = nullptr;
        for (const auto& part : parts) {
            if (part.collapsed_source_end) continue;
            if (source) {
                source = nullptr;
                break;
            }
            source = &part;
        }
        if (source) result->val_str.tag(source->origin, false);
    }
    return result;
}

// An attribute path as Jinja2's make_attrgetter reads it: dotted parts, digit-only parts are
// integer indexes. A comma list (sort only) holds several paths.
using attr_path = std::vector<value>;

static value attr_path_part(std::string_view part) {
    int64_t index = 0;
    bool digits   = !part.empty();
    for (const char c : part) {
        if (c < '0' || c > '9' || index > (INT64_MAX - (c - '0')) / 10) {
            digits = false;
            break;
        }
        index = index * 10 + (c - '0');
    }
    if (digits) return mk_val<value_int>(index);
    return mk_val<value_string>(std::string(part));
}

static attr_path parse_attr_path(std::string_view text) {
    attr_path path;
    for (size_t begin = 0;;) {
        const size_t dot = text.find('.', begin);
        path.push_back(attr_path_part(text.substr(begin, dot == std::string_view::npos
                                                             ? std::string_view::npos
                                                             : dot - begin)));
        if (dot == std::string_view::npos) return path;
        begin = dot + 1;
    }
}

// The paths of an attribute argument: none and undefined give no path (the item itself).
static std::vector<attr_path> parse_attr_paths(const value& attribute, bool allow_list,
                                               const char* filter) {
    std::vector<attr_path> paths;
    if (attribute->is_undefined() || attribute->is_none()) return paths;
    if (is_val<value_int>(attribute)) {
        paths.push_back({mk_val<value_int>(attribute->as_int())});
    } else if (is_val<value_string>(attribute)) {
        const std::string text = attribute->as_string().str();
        for (size_t begin = 0;;) {
            const size_t comma = allow_list ? text.find(',', begin) : std::string::npos;
            paths.push_back(parse_attr_path(std::string_view(text).substr(
                begin, comma == std::string::npos ? std::string::npos : comma - begin)));
            if (comma == std::string::npos) break;
            begin = comma + 1;
        }
    } else {
        throw raised_exception(std::string(filter) + ": attribute must be string or integer");
    }
    return paths;
}

// One step of Jinja2's Environment.getitem: an object's key or an array's index, else undefined.
static value attr_step(const value& current, const value& part, value& undef) {
    if (is_val<value_object>(current)) return current->at(part, undef);
    if (is_val<value_array>(current) && is_val<value_int>(part)) {
        const auto& arr = current->as_array();
        int64_t index   = part->val_int;
        if (index < 0) index += static_cast<int64_t>(arr.size());
        if (index < 0 || index >= static_cast<int64_t>(arr.size())) return undef;
        return arr[static_cast<size_t>(index)];
    }
    return undef;
}

// The value at a path below an item. A path into an undefined value is an error, as in Jinja2;
// with a default (null for none) an undefined step becomes the default.
static value attr_lookup(const attr_path& path, const value& item, value& undef,
                         const value& fallback) {
    value current = item;
    for (const auto& part : path) {
        if (current->is_undefined()) {
            throw raised_exception("attribute lookup on an undefined value");
        }
        current = attr_step(current, part, undef);
        if (fallback && current->is_undefined()) current = fallback;
    }
    return current;
}

// select/reject (items) and selectattr/rejectattr (an attribute of each item), with an optional
// test: filter(args) is filter(test, test_args...) or filter(attribute, test, test_args...).
template <bool is_reject, bool lookup_attr>
static value select_items(const func_args& args) {
    constexpr size_t off = lookup_attr ? 1 : 0;
    const char* name     = lookup_attr ? (is_reject ? "rejectattr" : "selectattr")
                                       : (is_reject ? "reject" : "select");
    args.ensure_count(1 + off, 3 + off);
    if (!is_val<value_array>(args.get_pos(0))) {
        throw raised_exception(std::string(name) + ": first argument must be an array");
    }
    const size_t user = args.count() - 1;
    attr_path path;
    if constexpr (lookup_attr) {
        const auto paths = parse_attr_paths(args.get_pos(1), false, name);
        if (paths.empty()) throw raised_exception(std::string(name) + ": missing attribute");
        path = paths.front();
    }
    func_handler test_fn;
    value extra;
    if (user > off) {
        if (!is_val<value_string>(args.get_pos(1 + off))) {
            throw raised_exception(std::string(name) + ": test name must be a string");
        }
        const std::string test_name = args.get_pos(1 + off)->as_string().str();
        const auto& builtins        = global_builtins();
        const auto it               = builtins.find("test_is_" + test_name);
        if (it == builtins.end()) {
            throw raised_exception(std::string(name) + ": unknown test '" + test_name + "'");
        }
        test_fn = it->second;
        if (user > off + 1) extra = args.get_pos(2 + off);
    }
    value undef = mk_val<value_undefined>();
    auto out    = mk_val<value_array>();
    for (const auto& item : args.get_pos(0)->as_array()) {
        const value subject = lookup_attr ? attr_lookup(path, item, undef, nullptr) : item;
        bool is_selected    = false;
        if (test_fn) {
            func_args test_args(args.ctx);
            test_args.push_back(subject);
            if (extra) test_args.push_back(extra);
            is_selected = test_fn(test_args)->as_bool();
        } else {
            is_selected = subject->as_bool();
        }
        if (is_selected != is_reject) out->push_back(item);
    }
    return out;
}

// Jinja2's ignore_case key postprocess: a string compares lower-cased.
static value fold_case(const value& key, bool case_sensitive) {
    if (case_sensitive || !is_val<value_string>(key)) return key;
    return mk_val<value_string>(key->as_string().lowercase());
}

// The indexes 0..count-1 stably ordered by their key rows (width values each, compared as
// Python compares lists), descending when reverse; equal rows keep their order either way.
static std::vector<size_t> order_by_keys(const std::vector<value>& keys, size_t width,
                                         size_t count, bool reverse) {
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        for (size_t k = 0; k < width; ++k) {
            const value& ka = keys[a * width + k];
            const value& kb = keys[b * width + k];
            if (*ka == *kb) continue;
            return value_compare(ka, kb, reverse ? value_compare_op::gt : value_compare_op::lt);
        }
        return false;
    });
    return order;
}

// The key rows of the items for sort: width is the number of paths, or 1 for the item itself.
static std::vector<value> key_rows(const std::vector<value>& items,
                                   const std::vector<attr_path>& paths, bool case_sensitive,
                                   size_t& width) {
    width = paths.empty() ? 1 : paths.size();
    std::vector<value> keys;
    keys.reserve(items.size() * width);
    value undef = mk_val<value_undefined>();
    for (const auto& item : items) {
        if (paths.empty()) {
            keys.push_back(fold_case(item, case_sensitive));
        } else {
            for (const auto& path : paths) {
                keys.push_back(fold_case(attr_lookup(path, item, undef, nullptr), case_sensitive));
            }
        }
    }
    return keys;
}

// min and max: the first item whose key is smallest (or largest).
template <bool is_max>
static value extremum(const func_args& args) {
    const char* name = is_max ? "max" : "min";
    args.ensure_count(1, 3);
    args.ensure_vals<value_array>();
    const bool case_sensitive = args.get_kwarg_or_pos("case_sensitive", 1)->as_bool();
    const auto paths = parse_attr_paths(args.get_kwarg_or_pos("attribute", 2), false, name);
    const auto& arr  = args.get_pos(0)->as_array();
    if (arr.empty()) return mk_val<value_undefined>();
    size_t width = 0;
    const auto keys = key_rows(arr, paths, case_sensitive, width);
    size_t best     = 0;
    for (size_t i = 1; i < arr.size(); ++i) {
        if (value_compare(keys[i], keys[best],
                          is_max ? value_compare_op::gt : value_compare_op::lt)) {
            best = i;
        }
    }
    return arr[best];
}

// Numeric text as Python reads it for int() and float(): the whole text (surrounding
// whitespace aside) must be one number; single underscores may separate digits.
static std::string_view trim_number_text(std::string_view text) {
    const auto blank = [](char c) {
        return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
    };
    while (!text.empty() && blank(text.front())) text.remove_prefix(1);
    while (!text.empty() && blank(text.back())) text.remove_suffix(1);
    return text;
}

static int digit_of(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return 36;
}

// int(text, base) for base 0 or 2..36; false when the text is no integer or leaves int64.
static bool parse_int_text(std::string_view text, int base, int64_t& out) {
    text = trim_number_text(text);
    size_t i = 0;
    bool negative = false;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) negative = text[i++] == '-';
    bool prefixed = false;
    if (i + 1 < text.size() && text[i] == '0') {
        const char c       = static_cast<char>(text[i + 1] | 0x20);
        const int prefix_base = c == 'x' ? 16 : c == 'o' ? 8 : c == 'b' ? 2 : 0;
        if (prefix_base != 0 && (base == 0 || base == prefix_base)) {
            base     = prefix_base;
            prefixed = true;
            i += 2;
            if (i < text.size() && text[i] == '_') ++i;
        }
    }
    const bool decimal_zero_rule = base == 0; // an unprefixed base 0 reads decimal, no leading 0s
    if (base == 0) base = 10;
    const uint64_t limit = negative ? uint64_t{1} << 63 : (uint64_t{1} << 63) - 1;
    uint64_t magnitude   = 0;
    bool any_digit       = false;
    bool nonzero         = false;
    bool leading_zero    = false;
    bool after_digit     = false;
    for (; i < text.size(); ++i) {
        if (text[i] == '_') {
            if (!after_digit) return false;
            after_digit = false;
            continue;
        }
        const int digit = digit_of(text[i]);
        if (digit >= base) return false;
        if (magnitude > (limit - static_cast<uint64_t>(digit)) / static_cast<uint64_t>(base)) {
            return false;
        }
        magnitude = magnitude * static_cast<uint64_t>(base) + static_cast<uint64_t>(digit);
        if (!any_digit) leading_zero = digit == 0;
        nonzero |= digit != 0;
        any_digit = after_digit = true;
    }
    if (!any_digit || !after_digit) return false;
    // "010" is not a base 0 integer: a nonzero number may not start with 0
    if (decimal_zero_rule && !prefixed && leading_zero && nonzero) return false;
    out = negative ? static_cast<int64_t>(0 - magnitude) : static_cast<int64_t>(magnitude);
    return true;
}

// float(text): a finite or infinite number, or nan; false when the text is no float.
static bool parse_float_text(std::string_view text, double& out) {
    text = trim_number_text(text);
    size_t i = 0;
    bool negative = false;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) negative = text[i++] == '-';
    const auto word = [&](std::string_view expected) {
        if (text.size() - i != expected.size()) return false;
        for (size_t k = 0; k < expected.size(); ++k) {
            if ((text[i + k] | 0x20) != expected[k]) return false;
        }
        return true;
    };
    if (word("inf") || word("infinity")) {
        out = negative ? -INFINITY : INFINITY;
        return true;
    }
    if (word("nan")) {
        out = std::nan("");
        return true;
    }
    std::string clean;
    clean.reserve(text.size() - i);
    // digits [. digits] [e [sign] digits], with underscores only between digits
    const auto digits = [&](bool& any) {
        bool after_digit = false;
        for (; i < text.size(); ++i) {
            if (text[i] == '_') {
                if (!after_digit || i + 1 >= text.size() || text[i + 1] < '0' || text[i + 1] > '9') {
                    return false;
                }
                after_digit = false;
                continue;
            }
            if (text[i] < '0' || text[i] > '9') break;
            clean.push_back(text[i]);
            any = after_digit = true;
        }
        return true;
    };
    bool int_digits = false, frac_digits = false;
    if (!digits(int_digits)) return false;
    if (i < text.size() && text[i] == '.') {
        clean.push_back('.');
        ++i;
        if (!digits(frac_digits)) return false;
    }
    if (!int_digits && !frac_digits) return false;
    if (i < text.size() && (text[i] | 0x20) == 'e') {
        clean.push_back('e');
        ++i;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) clean.push_back(text[i++]);
        bool exp_digits = false;
        if (!digits(exp_digits) || !exp_digits) return false;
    }
    if (i != text.size()) return false;
    double magnitude = 0;
    const auto result = std::from_chars(clean.data(), clean.data() + clean.size(), magnitude);
    if (result.ec == std::errc::result_out_of_range) {
        magnitude = std::strtod(clean.c_str(), nullptr); // inf on overflow, 0 or denormal below
    } else if (result.ec != std::errc() || result.ptr != clean.data() + clean.size()) {
        return false;
    }
    out = negative ? -magnitude : magnitude;
    return true;
}

// The integer of a float for the int filter; false for NaN, infinities and values outside int64.
static bool float_to_int_exact(double v, int64_t& out) {
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) return false;
    out = static_cast<int64_t>(v);
    return true;
}

static value default_value(const func_args& args) {
    args.ensure_count(1, 3);
    const auto input       = args.get_pos(0);
    const bool use_default = input->is_undefined() ||
                             (args.get_kwarg_or_pos("boolean", 2)->as_bool() && !input->as_bool());
    return use_default ? args.get_pos(1, mk_val<value_string>("")) : input;
}

const func_builtins& global_builtins() {
    static const func_builtins builtins = {
        {"raise_exception",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             std::string msg = args.get_pos(0)->as_string().str();
             throw raised_exception("Jinja Exception: " + msg);
         }},
        {"namespace",
         [](const func_args& args) -> value {
             auto out = mk_val<value_object>();
             for (const auto& arg : args.get_args()) {
                 if (!is_val<value_kwarg>(arg)) {
                     throw raised_exception("namespace() arguments must be kwargs");
                 }
                 auto kwarg = cast_val<value_kwarg>(arg);
                 out->insert(kwarg->key, kwarg->val);
             }
             return out;
         }},
        {"strftime_now",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             std::string format = args.get_pos(0)->as_string().str();
             std::tm local{};
             if (!localtime_r(&args.ctx.state().current_time, &local)) {
                 throw raised_exception("strftime_now: invalid time");
             }
             if (format.empty()) return mk_val<value_string>("");
             for (size_t capacity = 128; capacity <= 65536; capacity *= 2) {
                 std::string buffer(capacity, '\0');
                 const auto size =
                     std::strftime(buffer.data(), buffer.size(), format.c_str(), &local);
                 if (size) {
                     buffer.resize(size);
                     return mk_val<value_string>(string(buffer, 0, true));
                 }
             }
             throw raised_exception("strftime_now: failed to format time");
         }},
        {"range",
         [](const func_args& args) -> value {
             args.ensure_count(1, 3);
             args.ensure_vals<value_int, value_int, value_int>(true, false, false);

             auto arg0 = args.get_pos(0);
             auto arg1 = args.get_pos(1, mk_val<value_undefined>());
             auto arg2 = args.get_pos(2, mk_val<value_undefined>());

             int64_t start, stop, step;
             if (args.count() == 1) {
                 start = 0;
                 stop  = arg0->as_int();
                 step  = 1;
             } else if (args.count() == 2) {
                 start = arg0->as_int();
                 stop  = arg1->as_int();
                 step  = 1;
             } else {
                 start = arg0->as_int();
                 stop  = arg1->as_int();
                 step  = arg2->as_int();
             }

             auto out = mk_val<value_array>();
             if (step == 0) { throw raised_exception("range() step argument must not be zero"); }
             for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
                 args.ctx.checkpoint();
                 out->push_back(mk_val<value_int>(i));
                 if ((step > 0 && i > INT64_MAX - step) || (step < 0 && i < INT64_MIN - step))
                     break;
                 i += step;
             }
             return out;
         }},
        {"tojson", tojson},

        // tests
        {"test_is_boolean", test_type_fn<value_bool>},
        {"test_is_callable", test_type_fn<value_func>},
        {"test_is_odd",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int>();
             int64_t val = args.get_pos(0)->as_int();
             return mk_val<value_bool>(val % 2 != 0);
         }},
        {"test_is_even",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int>();
             int64_t val = args.get_pos(0)->as_int();
             return mk_val<value_bool>(val % 2 == 0);
         }},
        {"test_is_false",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool val = is_val<value_bool>(args.get_pos(0)) && !args.get_pos(0)->as_bool();
             return mk_val<value_bool>(val);
         }},
        {"test_is_true",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool val = is_val<value_bool>(args.get_pos(0)) && args.get_pos(0)->as_bool();
             return mk_val<value_bool>(val);
         }},
        {"test_is_divisibleby",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int, value_int>();
             const int64_t divisor = args.get_pos(1)->val_int;
             // A zero divisor is a template error, as in Jinja2, not an integer fault.
             if (divisor == 0) throw raised_exception("divisibleby: integer modulo by zero");
             // Every integer is divisible by -1; INT64_MIN % -1 itself overflows.
             const bool res = divisor == -1 || args.get_pos(0)->val_int % divisor == 0;
             return mk_val<value_bool>(res);
         }},
        {"test_is_string", test_type_fn<value_string>},
        {"test_is_integer", test_type_fn<value_int>},
        {"test_is_float", test_type_fn<value_float>},
        {"test_is_number", test_type_fn<value_int, value_float>},
        {"test_is_iterable", test_type_fn<value_array, value_string, value_undefined>},
        {"test_is_sequence", test_type_fn<value_array, value_string, value_undefined>},
        {"test_is_mapping", test_type_fn<value_object>},
        {"test_is_lower",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_bool>(args.get_pos(0)->val_str.is_lowercase());
         }},
        {"test_is_upper",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_bool>(args.get_pos(0)->val_str.is_uppercase());
         }},
        {"test_is_none", test_type_fn<value_none>},
        {"test_is_defined",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool res = !args.get_pos(0)->is_undefined();
             return mk_val<value_bool>(res);
         }},
        {"test_is_undefined", test_type_fn<value_undefined>},
        {"test_is_eq", test_compare_fn<value_compare_op::eq>},
        {"test_is_equalto", test_compare_fn<value_compare_op::eq>},
        {"test_is_ge", test_compare_fn<value_compare_op::ge>},
        {"test_is_gt", test_compare_fn<value_compare_op::gt>},
        {"test_is_greaterthan", test_compare_fn<value_compare_op::gt>},
        {"test_is_lt", test_compare_fn<value_compare_op::lt>},
        {"test_is_lessthan", test_compare_fn<value_compare_op::lt>},
        {"test_is_ne", test_compare_fn<value_compare_op::ne>},
        {"test_is_in",
         [](const func_args& args) -> value {
             args.ensure_count(2);
             auto needle   = args.get_pos(0);
             auto haystack = args.get_pos(1);
             if (is_val<value_undefined>(haystack)) { return mk_val<value_bool>(false); }
             if (is_val<value_array>(haystack)) {
                 for (const auto& item : haystack->as_array()) {
                     if (*needle == *item) { return mk_val<value_bool>(true); }
                 }
                 return mk_val<value_bool>(false);
             }
             if (is_val<value_string>(haystack)) {
                 if (!is_val<value_string>(needle)) {
                     throw raised_exception("'in' test expects args[1] as string when args[0] is "
                                            "string, got args[1] as " +
                                            needle->type());
                 }
                 return mk_val<value_bool>(haystack->as_string().str().find(
                                               needle->as_string().str()) != std::string::npos);
             }
             if (is_val<value_object>(haystack)) {
                 return mk_val<value_bool>(haystack->has_key(needle));
             }
             throw raised_exception("'in' test expects iterable as first argument, got " +
                                    haystack->type());
         }},
        {"test_is_test",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             auto& builtins        = global_builtins();
             std::string test_name = args.get_pos(0)->val_str.str();
             auto it               = builtins.find("test_is_" + test_name);
             bool res              = it != builtins.end();
             return mk_val<value_bool>(res);
         }},
        {"test_is_sameas",
         [](const func_args& args) -> value {
             // Check if an object points to the same memory address as another object
             (void)args;
             throw not_implemented_exception("sameas test not implemented");
         }},
        {"test_is_escaped",
         [](const func_args& args) -> value {
             (void)args;
             throw not_implemented_exception("escaped test not implemented");
         }},
        {"test_is_filter",
         [](const func_args& args) -> value {
             (void)args;
             throw not_implemented_exception("filter test not implemented");
         }},
    };
    return builtins;
}

const func_builtins& value_int_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int>();
             int64_t val = args.get_pos(0)->as_int();
             if (val == INT64_MIN) throw raised_exception("abs: integer overflow");
             return mk_val<value_int>(val < 0 ? -val : val);
         }},
        {"int",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int>();
             return mk_val<value_int>(args.get_pos(0)->as_int());
         }},
        {"float",
         [](const func_args& args) -> value {
             args.ensure_vals<value_int>();
             double val = static_cast<double>(args.get_pos(0)->as_int());
             return mk_val<value_float>(val);
         }},
        {"safe", tojson},
        {"string", tojson},
        {"tojson", tojson},
    };
    return builtins;
}

const func_builtins& value_float_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs",
         [](const func_args& args) -> value {
             args.ensure_vals<value_float>();
             double val = args.get_pos(0)->as_float();
             return mk_val<value_float>(val < 0.0 ? -val : val);
         }},
        {"int",
         [](const func_args& args) -> value {
             args.ensure_vals<value_float>();
             // NaN, infinities and values outside int64 take the default, as Jinja2's do_int
             int64_t val = 0;
             if (float_to_int_exact(args.get_pos(0)->as_float(), val)) {
                 return mk_val<value_int>(val);
             }
             const value val_default = args.get_kwarg_or_pos("default", 1);
             return mk_val<value_int>(val_default->is_undefined() ? 0 : val_default->as_int());
         }},
        {"float",
         [](const func_args& args) -> value {
             args.ensure_vals<value_float>();
             return mk_val<value_float>(args.get_pos(0)->as_float());
         }},
        {"safe", tojson},
        {"string", tojson},
        {"tojson", tojson},
    };
    return builtins;
}

static bool string_startswith(const std::string& str, const std::string& prefix) {
    if (str.length() < prefix.length()) return false;
    return str.compare(0, prefix.length(), prefix) == 0;
}

static bool string_endswith(const std::string& str, const std::string& suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

[[noreturn]] static value string_join_not_implemented(const func_args&) {
    throw not_implemented_exception("String join builtin not implemented");
}

const func_builtins& value_string_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"upper",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().uppercase();
             return mk_val<value_string>(str);
         }},
        {"lower",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().lowercase();
             return mk_val<value_string>(str);
         }},
        {"strip",
         [](const func_args& args) -> value {
             value val_input = args.get_pos(0);
             if (!is_val<value_string>(val_input)) {
                 throw raised_exception("strip() first argument must be a string");
             }
             value val_chars = args.get_kwarg_or_pos("chars", 1);
             if (val_chars->is_undefined()) {
                 return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, true));
             } else {
                 return mk_val<value_string>(
                     args.get_pos(0)->as_string().strip(true, true, val_chars->as_string().str()));
             }
         }},
        {"rstrip",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             value val_chars = args.get_kwarg_or_pos("chars", 1);
             if (val_chars->is_undefined()) {
                 return mk_val<value_string>(args.get_pos(0)->as_string().strip(false, true));
             } else {
                 return mk_val<value_string>(
                     args.get_pos(0)->as_string().strip(false, true, val_chars->as_string().str()));
             }
         }},
        {"lstrip",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             value val_chars = args.get_kwarg_or_pos("chars", 1);
             if (val_chars->is_undefined()) {
                 return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, false));
             } else {
                 return mk_val<value_string>(
                     args.get_pos(0)->as_string().strip(true, false, val_chars->as_string().str()));
             }
         }},
        {"title",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().titlecase();
             return mk_val<value_string>(str);
         }},
        {"capitalize",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().capitalize();
             return mk_val<value_string>(str);
         }},
        {"length",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string();
             return mk_val<value_int>(str.length());
         }},
        {"startswith",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string, value_string>();
             std::string str    = args.get_pos(0)->as_string().str();
             std::string prefix = args.get_pos(1)->as_string().str();
             return mk_val<value_bool>(string_startswith(str, prefix));
         }},
        {"endswith",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string, value_string>();
             std::string str    = args.get_pos(0)->as_string().str();
             std::string suffix = args.get_pos(1)->as_string().str();
             return mk_val<value_bool>(string_endswith(str, suffix));
         }},
        {"split", [](const func_args& args) { return split_string(args, false); }},
        {"rsplit", [](const func_args& args) { return split_string(args, true); }},
        {"replace",
         [](const func_args& args) -> value {
             args.ensure_count(3, 4);
             const auto source  = args.get_pos(0)->as_string();
             const auto old_str = args.get_pos(1)->as_string().str();
             const auto new_str = args.get_pos(2)->as_string();
             const auto limit   = args.get_kwarg_or_pos("count", 3);
             int64_t remaining  = limit->is_undefined() || limit->is_none() ? -1 : limit->as_int();
             if (!remaining) return mk_val<value_string>(source);
             const auto text = source.str();
             string result;
             size_t cursor = 0;
             if (old_str.empty()) {
                 result.append(new_str);
                 if (remaining > 0) --remaining;
                 for (const auto& ch : unicode::characters(text)) {
                     result.append(source.cut_bytes(ch.begin, ch.end));
                     cursor = ch.end;
                     if (remaining == 0) break;
                     result.append(new_str);
                     if (remaining > 0) --remaining;
                 }
             } else {
                 while (remaining != 0) {
                     args.ctx.checkpoint();
                     const auto pos = text.find(old_str, cursor);
                     if (pos == std::string::npos) break;
                     result.append(source.cut_bytes(cursor, pos)).append(new_str);
                     cursor = pos + old_str.size();
                     if (remaining > 0) --remaining;
                 }
             }
             result.append(source.cut_bytes(cursor, text.size()));
             return mk_val<value_string>(result);
         }},
        {"format",
         [](const func_args& args) -> value {
             value val_input = args.get_pos(0);
             if (!is_val<value_string>(val_input)) {
                 throw raised_exception("format() first argument must be a string");
             }
             const jinja::string& fmt = val_input->as_string();

             const std::string str = fmt.str();
             jinja::string result;
             size_t begin   = 0;
             size_t arg_idx = 1; // positional args follow the format string
             for (size_t i = 0; i < str.size(); ++i) {
                 if (str[i] != '{') continue;
                 if (i + 1 >= str.size() || str[i + 1] != '}') {
                     throw not_implemented_exception(
                         "format() only supports simple '{}' placeholders");
                 }
                 result.append(fmt.cut_bytes(begin, i));
                 result.append(args.get_pos(arg_idx++)->as_string());
                 begin = ++i + 1;
             }
             result.append(fmt.cut_bytes(begin, str.size()));
             return mk_val<value_string>(result);
         }},
        {"int",
         [](const func_args& args) -> value {
             value val_input   = args.get_pos(0);
             value val_default = args.get_kwarg_or_pos("default", 1);
             value val_base    = args.get_kwarg_or_pos("base", 2);
             const int base    = val_base->is_undefined() ? 10 : val_base->as_int();
             if (base != 0 && (base < 2 || base > 36)) {
                 // an out-of-range base makes std::stoi fail fast on the MSVC CRT instead of
                 // throwing
                 throw raised_exception("int() base must be 0 or between 2 and 36");
             }
             if (is_val<value_string>(val_input) == false) {
                 throw raised_exception("int() first argument must be a string");
             }
             // Jinja2: int(text, base), else int(float(text)); the renderer's integers are int64,
             // so a number outside it takes the default
             const std::string str = val_input->as_string().str();
             int64_t number        = 0;
             double as_float       = 0;
             if (parse_int_text(str, base, number)) return mk_val<value_int>(number);
             if (parse_float_text(str, as_float) && float_to_int_exact(as_float, number)) {
                 return mk_val<value_int>(number);
             }
             return mk_val<value_int>(val_default->is_undefined() ? 0 : val_default->as_int());
         }},
        {"float",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             value val_default = args.get_kwarg_or_pos("default", 1);
             const std::string str = args.get_pos(0)->as_string().str();
             double number         = 0;
             if (parse_float_text(str, number)) return mk_val<value_float>(number);
             return mk_val<value_float>(val_default->is_undefined() ? 0.0
                                                                    : val_default->as_float());
         }},
        {"string",
         [](const func_args& args) -> value {
             // no-op
             args.ensure_vals<value_string>();
             return mk_val<value_string>(args.get_pos(0)->as_string());
         }},
        {"default", default_value},
        {"slice", slice_value},
        {"safe",
         [](const func_args& args) -> value {
             // no-op for now
             args.ensure_vals<value_string>();
             return args.get_pos(0);
         }},
        {"tojson", tojson},
        {"indent",
         [](const func_args& args) -> value {
             args.ensure_count(1, 4);
             value val_input  = args.get_pos(0);
             value val_width  = args.get_kwarg_or_pos("width", 1);
             const bool first = args.get_kwarg_or_pos("first", 2)->as_bool(); // undefined == false
             const bool blank = args.get_kwarg_or_pos("blank", 3)->as_bool(); // undefined == false
             if (!is_val<value_string>(val_input)) {
                 throw raised_exception("indent() first argument must be a string");
             }
             jinja::string indent;
             if (is_val<value_int>(val_width)) {
                 indent = string(std::string(val_width->as_int(), ' '));
             } else if (is_val<value_string>(val_width)) {
                 indent = val_width->as_string();
             } else {
                 indent = string("    ");
             }
             jinja::string result;
             const auto source = val_input->as_string();
             const auto input  = source.str();
             for (size_t begin = 0; begin < input.size();) {
                 const auto newline = input.find('\n', begin);
                 const auto end     = newline == std::string::npos ? input.size() : newline;
                 if (begin == 0 ? first : (begin != end || blank)) result.append(indent);
                 const auto next = newline == std::string::npos ? end : end + 1;
                 result.append(source.cut_bytes(begin, next));
                 begin = next;
             }
             if (!input.empty() && input.back() == '\n' && blank) result.append(indent);
             return mk_val<value_string>(result);
         }},
        {"join", string_join_not_implemented},
    };
    return builtins;
}

const func_builtins& value_bool_t::get_builtins() const {
    static const func_handler tostring = [](const func_args& args) -> value {
        args.ensure_vals<value_bool>();
        bool val = args.get_pos(0)->as_bool();
        return mk_val<value_string>(val ? "True" : "False");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"int",
         [](const func_args& args) -> value {
             args.ensure_vals<value_bool>();
             bool val = args.get_pos(0)->as_bool();
             return mk_val<value_int>(val ? 1 : 0);
         }},
        {"float",
         [](const func_args& args) -> value {
             args.ensure_vals<value_bool>();
             bool val = args.get_pos(0)->as_bool();
             return mk_val<value_float>(val ? 1.0 : 0.0);
         }},
        {"safe", tostring},
        {"string", tostring},
        {"tojson", tojson},
    };
    return builtins;
}

[[noreturn]] static value array_unique_not_implemented(const func_args&) {
    throw not_implemented_exception("Array unique builtin not implemented");
}

const func_builtins& value_array_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"list",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();
             const auto& arr = args.get_pos(0)->as_array();
             auto result     = mk_val<value_array>();
             for (const auto& v : arr) { result->push_back(v); }
             return result;
         }},
        {"first",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();
             const auto& arr = args.get_pos(0)->as_array();
             if (arr.empty()) { return mk_val<value_undefined>(); }
             return arr[0];
         }},
        {"last",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();
             const auto& arr = args.get_pos(0)->as_array();
             if (arr.empty()) { return mk_val<value_undefined>(); }
             return arr[arr.size() - 1];
         }},
        {"length",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();
             const auto& arr = args.get_pos(0)->as_array();
             return mk_val<value_int>(static_cast<int64_t>(arr.size()));
         }},
        {"slice", slice_value},
        {"selectattr", select_items<false, true>},
        {"select", select_items<false, false>},
        {"rejectattr", select_items<true, true>},
        {"reject", select_items<true, false>},
        {"join",
         [](const func_args& args) -> value {
             args.ensure_count(1, 3);
             if (!is_val<value_array>(args.get_pos(0))) {
                 throw raised_exception("join() first argument must be an array");
             }
             value val_delim        = args.get_kwarg_or_pos("d", 1);
             value attribute        = args.get_kwarg_or_pos("attribute", 2);
             const auto& arr        = args.get_pos(0)->as_array();
             const bool attr_is_int = is_val<value_int>(attribute);
             if (!attribute->is_undefined() && !is_val<value_string>(attribute) && !attr_is_int) {
                 throw raised_exception("join() attribute must be string or integer");
             }
             const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
             const auto delim       = val_delim->is_undefined() ? string() : val_delim->as_string();
             jinja::string result;
             for (size_t i = 0; i < arr.size(); ++i) {
                 value val_arr = arr[i];
                 if (!attribute->is_undefined()) {
                     if (attr_is_int && is_val<value_array>(val_arr)) {
                         val_arr = val_arr->at(attr_int);
                     } else if (!attr_is_int && is_val<value_object>(val_arr)) {
                         val_arr = val_arr->at(attribute);
                     }
                 }
                 if (!is_val<value_string>(val_arr) && !is_val<value_int>(val_arr) &&
                     !is_val<value_float>(val_arr)) {
                     throw raised_exception("join() can only join arrays of strings or numerics");
                 }
                 result.append(val_arr->as_string());
                 if (i < arr.size() - 1) result.append(delim);
             }
             return mk_val<value_string>(result);
         }},
        {"string",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();

             return mk_val<value_string>(args.get_pos(0)->as_string());
         }},
        {"tojson", tojson},
        {"map",
         [](const func_args& args) -> value {
             args.ensure_count(2);
             if (!is_val<value_array>(args.get_pos(0))) {
                 throw raised_exception("map: first argument must be an array");
             }
             if (!is_val<value_kwarg>(args.get_args().at(1))) {
                 throw not_implemented_exception("map: filter-mapping not implemented");
             }
             value val       = args.get_pos(0);
             value attribute = args.get_kwarg_or_pos("attribute", 1);
             if (!is_val<value_string>(attribute) && !is_val<value_int>(attribute)) {
                 throw raised_exception("map: attribute must be string or integer");
             }
             const auto paths = parse_attr_paths(attribute, false, "map");
             // an undefined step takes the default (none counts as no default, as in Jinja2)
             value fallback = args.get_kwarg("default", mk_val<value_undefined>());
             if (fallback->is_undefined() || fallback->is_none()) fallback = nullptr;
             value undef = mk_val<value_undefined>();
             auto out    = mk_val<value_array>();
             for (const auto& item : val->as_array()) {
                 out->push_back(attr_lookup(paths.front(), item, undef, fallback));
             }
             return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(out->as_array()))
                                             : out;
         }},
        {"append",
         [](const func_args& args) -> value {
             args.ensure_count(2);
             if (!is_val<value_array>(args.get_pos(0))) {
                 throw raised_exception("append: first argument must be an array");
             }
             const value_array_t* arr = cast_val<value_array>(args.get_pos(0));
             // need to use const_cast here to modify the array
             value_array_t* arr_editable = const_cast<value_array_t*>(arr);
             arr_editable->push_back(args.get_pos(1));
             return args.get_pos(0);
         }},
        {"pop",
         [](const func_args& args) -> value {
             args.ensure_count(1, 2);
             args.ensure_vals<value_array, value_int>(true, false);
             int64_t index            = args.count() == 2 ? args.get_pos(1)->as_int() : -1;
             const value_array_t* arr = cast_val<value_array>(args.get_pos(0));
             // need to use const_cast here to modify the array
             value_array_t* arr_editable = const_cast<value_array_t*>(arr);
             return arr_editable->pop_at(index);
         }},
        {"sort",
         [](const func_args& args) -> value {
             args.ensure_count(1, 4);
             if (!is_val<value_array>(args.get_pos(0))) {
                 throw raised_exception("sort: first argument must be an array");
             }
             value val         = args.get_pos(0);
             value val_reverse = args.get_kwarg_or_pos("reverse", 1);
             value val_case    = args.get_kwarg_or_pos("case_sensitive", 2);
             value attribute   = args.get_kwarg_or_pos("attribute", 3);
             const bool reverse        = val_reverse->as_bool(); // undefined == false
             const bool case_sensitive = val_case->as_bool();    // undefined == false
             const auto paths          = parse_attr_paths(attribute, true, "sort");
             const auto& items         = val->as_array();
             size_t width              = 0;
             const auto keys           = key_rows(items, paths, case_sensitive, width);
             std::vector<value> arr;
             arr.reserve(items.size());
             for (const size_t i : order_by_keys(keys, width, items.size(), reverse)) {
                 arr.push_back(items[i]);
             }
             return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr))
                                             : mk_val<value_array>(std::move(arr));
         }},
        {"reverse",
         [](const func_args& args) -> value {
             args.ensure_vals<value_array>();
             value val              = args.get_pos(0);
             std::vector<value> arr = val->as_array(); // copy
             std::reverse(arr.begin(), arr.end());
             return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr))
                                             : mk_val<value_array>(std::move(arr));
         }},
        {"min", extremum<false>},
        {"max", extremum<true>},
        {"unique", array_unique_not_implemented},
    };
    return builtins;
}

[[noreturn]] static value object_join_not_implemented(const func_args&) {
    throw not_implemented_exception("object join not implemented");
}

const func_builtins& value_object_t::get_builtins() const {
    if (!has_builtins) {
        static const func_builtins no_builtins = {};
        return no_builtins;
    }

    static const func_builtins builtins = {
        // {"default", default_value}, // cause issue with gpt-oss
        {"get",
         [](const func_args& args) -> value {
             args.ensure_count(2, 3);
             if (!is_val<value_object>(args.get_pos(0))) {
                 throw raised_exception("get: first argument must be an object");
             }
             if (!is_val<value_string>(args.get_pos(1))) {
                 throw raised_exception("get: second argument must be a string (key)");
             }
             value default_val = mk_val<value_none>();
             if (args.count() == 3) { default_val = args.get_pos(2); }
             const value obj = args.get_pos(0);
             const value key = args.get_pos(1);
             return obj->at(key, default_val);
         }},
        {"keys",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             const auto& obj = args.get_pos(0)->as_ordered_object();
             auto result     = mk_val<value_array>();
             for (const auto& pair : obj) { result->push_back(pair.first); }
             return result;
         }},
        {"values",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             const auto& obj = args.get_pos(0)->as_ordered_object();
             auto result     = mk_val<value_array>();
             for (const auto& pair : obj) { result->push_back(pair.second); }
             return result;
         }},
        {"items",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             const auto& obj = args.get_pos(0)->as_ordered_object();
             auto result     = mk_val<value_array>();
             for (const auto& pair : obj) {
                 auto item = mk_val<value_tuple>(pair);
                 result->push_back(std::move(item));
             }
             return result;
         }},
        {"tojson", tojson},
        {"string",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();

             return mk_val<value_string>(args.get_pos(0)->as_string());
         }},
        {"length",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             const auto& obj = args.get_pos(0)->as_ordered_object();
             return mk_val<value_int>(static_cast<int64_t>(obj.size()));
         }},
        {"tojson",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             // use global to_json
             return global_builtins().at("tojson")(args);
         }},
        {"dictsort",
         [](const func_args& args) -> value {
             value val_input   = args.get_pos(0);
             value val_case    = args.get_kwarg_or_pos("case_sensitive", 1);
             value val_by      = args.get_kwarg_or_pos("by", 2);
             value val_reverse = args.get_kwarg_or_pos("reverse", 3);
             const bool reverse        = val_reverse->as_bool();  // undefined == false
             const bool case_sensitive = val_case->as_bool();     // undefined == false
             const bool by_value =
                 is_val<value_string>(val_by) && val_by->as_string().str() == "value" ? true
                                                                                      : false;
             auto result = mk_val<value_object>(val_input); // copy
             std::vector<value> keys;
             keys.reserve(result->val_obj.size());
             for (const auto& pair : result->val_obj) {
                 keys.push_back(fold_case(by_value ? pair.second : pair.first, case_sensitive));
             }
             const auto order = order_by_keys(keys, 1, keys.size(), reverse);
             std::vector<std::pair<value, value>> sorted;
             sorted.reserve(order.size());
             for (const size_t i : order) sorted.push_back(result->val_obj[i]);
             result->val_obj = std::move(sorted);
             return result;
         }},
        {"join", object_join_not_implemented},
    };
    return builtins;
}

const func_builtins& value_none_t::get_builtins() const {
    static const func_handler tostring = [](const func_args&) -> value {
        return mk_val<value_string>("None");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"tojson", tojson},
        {"string", tostring},
        {"safe", tostring},
        {"items", empty_value_fn<value_array>},
        {"map", empty_value_fn<value_array>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"unique", empty_value_fn<value_array>},
    };
    return builtins;
}

const func_builtins& value_undefined_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"capitalize", empty_value_fn<value_string>},
        {"first", empty_value_fn<value_undefined>},
        {"items", empty_value_fn<value_array>},
        {"join", empty_value_fn<value_string>},
        {"last", empty_value_fn<value_undefined>},
        {"length", empty_value_fn<value_int>},
        {"list", empty_value_fn<value_array>},
        {"lower", empty_value_fn<value_string>},
        {"map", empty_value_fn<value_array>},
        {"max", empty_value_fn<value_undefined>},
        {"min", empty_value_fn<value_undefined>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"replace", empty_value_fn<value_string>},
        {"reverse", empty_value_fn<value_array>},
        {"safe", empty_value_fn<value_string>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"sort", empty_value_fn<value_array>},
        {"string", empty_value_fn<value_string>},
        {"strip", empty_value_fn<value_string>},
        {"sum", empty_value_fn<value_int>},
        {"title", empty_value_fn<value_string>},
        {"truncate", empty_value_fn<value_string>},
        {"unique", empty_value_fn<value_array>},
        {"upper", empty_value_fn<value_string>},
        {"wordcount", empty_value_fn<value_int>},
    };
    return builtins;
}

//////////////////////////////////


bool value_compare(const value& a, const value& b, value_compare_op op) {
    if (op == eq) return *a == *b;
    if (op == ne) return !(*a == *b);
    auto compare = [op](const auto& lhs, const auto& rhs) {
        if (op == ge) return lhs >= rhs;
        if (op == gt) return lhs > rhs;
        return lhs < rhs;
    };
    if (a->is_numeric() && b->is_numeric()) {
        const int order = numeric_order(*a, *b); // exact over int64; a NaN orders as nothing
        if (op == ge) return order == 0 || order == 1;
        if (op == gt) return order == 1;
        return order == -1;
    }
    if (is_val<value_string>(a) && is_val<value_string>(b))
        return compare(a->as_string().str(), b->as_string().str());
    throw raised_exception("Cannot order " + a->type() + " and " + b->type());
}

// TODO: avoid circular references
std::string value_to_string_repr(const value& val) {
    if (is_val<value_string>(val)) {
        const std::string val_str = val->as_string().str();

        if (val_str.find('\'') != std::string::npos) {
            return value_to_json(val);
        } else {
            return "'" + val_str + "'";
        }
    } else {
        return val->as_repr();
    }
}

} // namespace jinja
