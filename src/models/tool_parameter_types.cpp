#include "models/tool_parameter_types.h"

#include <nlohmann/json.hpp>

#include <algorithm>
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
    try {
        return &document.at(Json::json_pointer(pointer.substr(1)));
    } catch (const Json::exception&) { return nullptr; }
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
    if (value.is_string()) { return {ParameterTypes::kString, true, std::vector<std::string>{value.get<std::string>()}}; }
    if (value.is_null()) { return {ParameterTypes::kNull, true}; }
    if (value.is_boolean()) { return {ParameterTypes::kBoolean, true}; }
    if (value.is_number()) { return {ParameterTypes::kNumber | ParameterTypes::kInteger, true}; }
    return {value.is_object() ? ParameterTypes::kObject : ParameterTypes::kArray, true};
}

// `open`: the schemas being read. One that leads back to itself says nothing.
ParameterTypes admitted(const Json& schema, const Json& document, std::vector<const Json*>& open) {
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
    // A text of another type has a character or more, so a shortest length of one leaves none out.
    const auto shortest = schema.find("minLength");
    out.limited         = out.limited || schema.contains("pattern") || schema.contains("maxLength") ||
                  (shortest != schema.end() && shortest->is_number() && *shortest > 1);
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

// A root union's branch as the object schema it names, through local references; null when it cannot be read.
const Json* variant_object(const Json& branch, const Json& document) {
    const Json* node = &branch;
    std::vector<const Json*> seen;
    while (node != nullptr && node->is_object() && node->contains("$ref")) {
        if (std::ranges::find(seen, node) != seen.end()) { return nullptr; }
        seen.push_back(node);
        node = target(*node->find("$ref"), document);
    }
    return node != nullptr && node->is_object() ? node : nullptr;
}

const Json* properties(const Json& object) {
    const auto found = object.find("properties");
    return found != object.end() && found->is_object() ? &*found : nullptr;
}

} // namespace

void ParameterTypes::narrow(const ParameterTypes& other) {
    bits &= other.bits;
    known   = known || other.known;
    limited = limited || other.limited;
    if (!listed) {
        listed = other.listed;
    } else if (other.listed) {
        std::erase_if(*listed, [&](const std::string& text) { return std::ranges::find(*other.listed, text) == other.listed->end(); });
    }
}

void ParameterTypes::widen(const ParameterTypes& other) {
    if ((bits & kString) == 0) {
        listed  = other.listed;
        limited = other.limited;
    } else if ((other.bits & kString) != 0) {
        const bool any = (!listed && !limited) || (!other.listed && !other.limited);
        if (listed && other.listed) {
            listed->insert(listed->end(), other.listed->begin(), other.listed->end());
        } else {
            listed.reset();
            limited = !any;
        }
    }
    bits |= other.bits;
    known = known && other.known;
}

ToolParameterTypes::ToolParameterTypes(std::string_view schema) {
    const Json document = Json::parse(schema, nullptr, false);
    if (!document.is_object()) { return; }
    const auto types_of = [&](const Json& property) {
        std::vector<const Json*> open;
        return admitted(property, document, open);
    };
    if (const Json* const listed = properties(document)) {
        for (const auto& [name, property] : listed->items()) { types_.emplace(name, types_of(property)); }
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = document.find(key);
        if (branches == document.end() || !branches->is_array()) { continue; }
        std::map<std::string, ParameterTypes> united;
        bool readable = true; // a branch that is not may give a name any type
        for (const Json& branch : *branches) {
            const Json* const object = variant_object(branch, document);
            readable                 = readable && object != nullptr;
            if (!readable) { break; }
            const Json* const listed = properties(*object);
            if (listed == nullptr) { continue; }
            for (const auto& [name, property] : listed->items()) {
                const ParameterTypes types = types_of(property);
                if (const auto [entry, added] = united.emplace(name, types); !added) { entry->second.widen(types); }
            }
        }
        if (!readable) { continue; }
        for (const auto& [name, types] : united) {
            if (const auto [entry, added] = types_.emplace(name, types); !added) { entry->second.narrow(types); }
        }
    }
}

ParameterTypes ToolParameterTypes::of(const std::string& name) const {
    const auto found = types_.find(name);
    return found == types_.end() ? ParameterTypes{} : found->second;
}

} // namespace infernix::models
