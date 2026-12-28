#include "models/tool_parameter_types.h"

#include "text/json_input.h"
#include "text/schema_reference.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <utility>
#include <vector>

namespace infernix::models {
namespace {

using Json = nlohmann::ordered_json;

// What a local reference names; null for any other, and for one that leads nowhere.
const Json* target(const Json& reference, const Json& document) {
    if (!reference.is_string()) { return nullptr; }
    const auto& pointer = reference.get_ref<const std::string&>();
    if (pointer != "#" && !pointer.starts_with("#/")) { return nullptr; }
    // Percent-decoded, as the schema's preparation reads it, else as it is spelled.
    for (const auto& path : {text::decode_reference_pointer(std::string_view(pointer).substr(1)), std::optional(pointer.substr(1))}) {
        try {
            if (path) { return &document.at(Json::json_pointer(*path)); }
        } catch (const Json::exception&) {} // it leads nowhere
    }
    return nullptr;
}

unsigned named(const Json& type) {
    static constexpr std::pair<std::string_view, unsigned> kNames[] = {
        {"string", ParameterTypes::kString},   {"null", ParameterTypes::kNull},
        {"boolean", ParameterTypes::kBoolean}, {"integer", ParameterTypes::kInteger},
        {"object", ParameterTypes::kObject},   {"number", ParameterTypes::kNumber | ParameterTypes::kInteger},
        {"array", ParameterTypes::kArray}};
    if (type.is_string()) {
        for (const auto& [name, bits] : kNames) {
            if (type.get_ref<const std::string&>() == name) { return bits; }
        }
    }
    return ParameterTypes::kForeign;
}

ParameterTypes of_value(const Json& value) {
    if (value.is_string()) { return {ParameterTypes::kString, true, {value.get<std::string>()}, {}}; }
    if (value.is_null()) { return {ParameterTypes::kNull, true}; }
    if (value.is_boolean()) { return {ParameterTypes::kBoolean, true}; }
    if (value.is_number()) { return {ParameterTypes::kNumber | ParameterTypes::kInteger, true}; }
    return {value.is_object() ? ParameterTypes::kObject : ParameterTypes::kArray, true};
}

// `open`: the schemas being read. One that leads back to itself says nothing.
ParameterTypes admitted(const Json& schema, const Json& document, std::vector<const Json*>& open) {
    if (schema.is_boolean() && !schema.get<bool>()) { return {0U, true}; }
    ParameterTypes out;
    if (!schema.is_object() || std::ranges::find(open, &schema) != open.end()) { return out; }
    open.push_back(&schema);
    if (const auto reference = schema.find("$ref"); reference != schema.end()) {
        if (const Json* named_schema = target(*reference, document)) { out.narrow(admitted(*named_schema, document, open)); }
    }
    if (const auto type = schema.find("type"); type != schema.end() && (type->is_string() || (type->is_array() && !type->empty()))) {
        unsigned bits = type->is_string() ? named(*type) : 0U;
        if (type->is_array()) {
            for (const Json& name : *type) { bits |= named(name); }
        }
        if (const auto nullable = schema.find("nullable"); nullable != schema.end() && *nullable == true) { bits |= ParameterTypes::kNull; }
        out.narrow({bits, true});
    }
    const auto length = [&](const char* key) -> std::optional<std::size_t> {
        const auto bound = schema.find(key);
        if (bound == schema.end() || !bound->is_number() || *bound < 0) { return std::nullopt; }
        return static_cast<std::size_t>(std::min(bound->get<double>(), 1e15));
    };
    ParameterTypes strings; // any type: these rules are for strings alone
    strings.lengths.assign(1, StringLengths{length("minLength").value_or(0), length("maxLength").value_or(StringLengths::kAny), schema.contains("pattern")});
    out.narrow(strings);
    if (const auto value = schema.find("const"); value != schema.end()) { out.narrow(of_value(*value)); }
    if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
        ParameterTypes members{0U, true};
        for (const Json& value : *values) { members.widen(of_value(value)); }
        out.narrow(members);
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array() || branches->empty()) { continue; }
        ParameterTypes either{0U, true};
        for (const Json& branch : *branches) { either.widen(admitted(branch, document, open)); }
        out.narrow(either);
    }
    if (const auto branches = schema.find("allOf"); branches != schema.end() && branches->is_array()) {
        for (const Json& branch : *branches) { out.narrow(admitted(branch, document, open)); }
    }
    open.pop_back();
    return out;
}

using Parameters = std::map<std::string, ParameterTypes>;

void narrow(Parameters& parameters, const std::string& name, const ParameterTypes& types) {
    if (const auto [entry, added] = parameters.emplace(name, types); !added) { entry->second.narrow(types); }
}

void narrow(Parameters& parameters, const Parameters& others) {
    for (const auto& [name, types] : others) { narrow(parameters, name, types); }
}

// The parameters an object schema declares; none when it cannot be read: it is no object, or its reference leads nowhere or back to it.
std::optional<Parameters> declared(const Json& schema, const Json& document, std::vector<const Json*>& open) {
    if (!schema.is_object() || std::ranges::find(open, &schema) != open.end()) { return std::nullopt; }
    Parameters out;
    open.push_back(&schema);
    bool readable = true;
    if (const auto reference = schema.find("$ref"); reference != schema.end()) {
        const Json* const named_schema = target(*reference, document);
        const auto parameters          = named_schema != nullptr ? declared(*named_schema, document, open) : std::nullopt;
        readable                       = parameters.has_value();
        if (parameters) { narrow(out, *parameters); }
    }
    if (const auto listed = schema.find("properties"); listed != schema.end() && listed->is_object()) {
        for (const auto& [name, property] : listed->items()) {
            std::vector<const Json*> read;
            narrow(out, name, admitted(property, document, read));
        }
    }
    if (const auto parts = schema.find("allOf"); parts != schema.end() && parts->is_array()) {
        for (const Json& part : *parts) {
            if (const auto parameters = declared(part, document, open)) { narrow(out, *parameters); }
        }
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array()) { continue; }
        Parameters united;
        bool known = true; // a branch that cannot be read may give a name any type
        for (const Json& branch : *branches) {
            const auto parameters = declared(branch, document, open);
            known                 = known && parameters.has_value();
            if (!known) { break; }
            for (const auto& [name, types] : *parameters) {
                if (const auto [entry, added] = united.emplace(name, types); !added) { entry->second.widen(types); }
            }
        }
        if (known) { narrow(out, united); }
    }
    open.pop_back();
    if (!readable && !open.empty()) { return std::nullopt; } // the tool's own schema still has what stands beside the reference
    return out;
}

// The same lengths in ranges with a gap between any two: those a pattern limits apart, and only where the others do not hold them.
std::vector<StringLengths> united(std::vector<StringLengths> ranges) {
    std::ranges::sort(ranges, {}, [](const StringLengths& range) { return std::pair(range.patterned, range.shortest); });
    std::vector<StringLengths> out;
    for (const StringLengths& range : ranges) {
        const auto holds = [&](const StringLengths& other) {
            return !other.patterned && other.shortest <= range.shortest && other.longest >= range.longest;
        };
        if (range.patterned && std::ranges::any_of(out, holds)) { continue; }
        if (!out.empty() && out.back().patterned == range.patterned &&
            (out.back().longest == StringLengths::kAny || range.shortest <= out.back().longest + 1)) {
            out.back().longest = std::max(out.back().longest, range.longest);
        } else {
            out.push_back(range);
        }
    }
    return out;
}

} // namespace

ParameterTypes::Admits ParameterTypes::admits_string(std::string_view text) const {
    if (std::ranges::find(listed, text) != listed.end()) { return Admits::Yes; }
    const auto length = static_cast<std::size_t>(std::ranges::count_if(text, [](char c) { return (c & 0xC0) != 0x80; }));
    Admits out        = Admits::No;
    for (const StringLengths& range : lengths) {
        if (length < range.shortest || length > range.longest) { continue; }
        if (!range.patterned) { return Admits::Yes; }
        out = Admits::Perhaps;
    }
    return out;
}

void ParameterTypes::narrow(const ParameterTypes& other) {
    bits &= other.bits;
    known = known || other.known;
    std::vector<std::string> both;
    for (const std::string& text : listed) {
        if (other.admits_string(text) != Admits::No) { both.push_back(text); }
    }
    for (const std::string& text : other.listed) {
        if (admits_string(text) != Admits::No && std::ranges::find(both, text) == both.end()) { both.push_back(text); }
    }
    std::vector<StringLengths> shared;
    for (const StringLengths& a : lengths) {
        for (const StringLengths& b : other.lengths) {
            const StringLengths range{std::max(a.shortest, b.shortest), std::min(a.longest, b.longest), a.patterned || b.patterned};
            if (range.shortest <= range.longest) { shared.push_back(range); }
        }
    }
    listed  = std::move(both);
    lengths = united(std::move(shared));
}

void ParameterTypes::widen(const ParameterTypes& other) {
    if ((bits & kString) == 0) {
        listed  = other.listed;
        lengths = other.lengths;
    } else if ((other.bits & kString) != 0) {
        listed.insert(listed.end(), other.listed.begin(), other.listed.end());
        lengths.insert(lengths.end(), other.lengths.begin(), other.lengths.end());
        lengths = united(std::move(lengths));
    }
    bits |= other.bits;
    known = known && other.known;
}

// The significand's digits times 10^(exponent - fraction digits) is an integer exactly when the significand is zero or its trailing zeros
// cover the fraction digits that the exponent leaves (RX-52).
bool integral_number(std::string_view token) {
    std::size_t at = token.starts_with('-') ? 1 : 0;
    std::string digits; // the significand's digits, integer part then fraction
    std::int64_t fraction = 0;
    while (at < token.size() && std::isdigit(static_cast<unsigned char>(token[at]))) { digits.push_back(token[at++]); }
    if (at < token.size() && token[at] == '.') {
        ++at;
        while (at < token.size() && std::isdigit(static_cast<unsigned char>(token[at]))) {
            digits.push_back(token[at++]);
            ++fraction;
        }
    }
    std::int64_t exponent = 0;
    if (at < token.size() && (token[at] == 'e' || token[at] == 'E')) {
        ++at;
        const bool negative = at < token.size() && token[at] == '-';
        if (at < token.size() && (token[at] == '+' || token[at] == '-')) { ++at; }
        const auto bound = static_cast<std::int64_t>(token.size()) + 1; // past the token's length it decides alone: no overflow
        while (at < token.size() && std::isdigit(static_cast<unsigned char>(token[at]))) {
            exponent = std::min(exponent * 10 + (token[at++] - '0'), bound);
        }
        if (negative) { exponent = -exponent; }
    }
    const std::size_t nonzero = digits.find_last_not_of('0');
    if (nonzero == std::string::npos) { return true; } // zero
    const auto trailing = static_cast<std::int64_t>(digits.size() - 1 - nonzero);
    return fraction - exponent <= trailing;
}

ToolParameterTypes::ToolParameterTypes(std::string_view schema) {
    const Json document = text::parse_ordered_json(schema, false);
    std::vector<const Json*> open;
    if (auto parameters = declared(document, document, open)) { types_ = std::move(*parameters); }
}

ParameterTypes ToolParameterTypes::of(const std::string& name) const {
    const auto found = types_.find(name);
    return found == types_.end() ? ParameterTypes{} : found->second;
}

} // namespace infernix::models
