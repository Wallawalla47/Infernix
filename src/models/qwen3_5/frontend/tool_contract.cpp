#include "models/qwen3_5/frontend/tool_contract.h"
#include "infernix/types/prompt.h"
#include "models/output_text.h"
#include "text/json_schema.h"
#include "text/json_input.h"
#include "text/schema_reference.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Json                = nlohmann::ordered_json;
using Contract            = ToolCallOutputContract;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;
using NormalizationPolicy = Contract::NormalizationPolicy;

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

[[noreturn]] void fail(std::string message, std::string path = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, std::move(message),
                       std::move(path));
}

std::string parameter_path(const Contract::Tool& tool) {
    return "/" + std::to_string(tool.declaration_index) + "/parameters";
}

bool valid_parameter_name(std::string_view name) {
    return !name.empty() && name.find_first_of("<>\r\n") == std::string_view::npos;
}

bool schema_type(std::string_view name, SchemaType& type) {
    if (name == "null") {
        type = SchemaType::Null;
    } else if (name == "boolean") {
        type = SchemaType::Boolean;
    } else if (name == "integer") {
        type = SchemaType::Integer;
    } else if (name == "number") {
        type = SchemaType::Number;
    } else if (name == "string") {
        type = SchemaType::String;
    } else if (name == "object") {
        type = SchemaType::Object;
    } else if (name == "array") {
        type = SchemaType::Array;
    } else {
        return false;
    }
    return true;
}

bool compile_direct_types(const Json& type_definition, TypeSet& types) {
    types = {};
    if (type_definition.is_string()) {
        SchemaType type;
        if (!schema_type(type_definition.get_ref<const std::string&>(), type)) { return false; }
        types.bits = type_bit(type);
        return true;
    }
    if (!type_definition.is_array() || type_definition.empty()) { return false; }
    for (const Json& member : type_definition) {
        if (!member.is_string()) { return false; }
        SchemaType type;
        if (!schema_type(member.get_ref<const std::string&>(), type)) { return false; }
        types.bits |= type_bit(type);
    }
    return types.bits != 0;
}

// What a local reference ("#" or "#/...") names: its pointer percent-decoded, as the schema's preparation reads it, else as it is
// spelled. Throws as `at` does where it leads nowhere.
const Json& referenced(const Json& document, const std::string& reference) {
    const std::string spelled = reference.substr(1);
    if (const auto decoded = text::decode_reference_pointer(spelled); decoded && *decoded != spelled) {
        try {
            return document.at(Json::json_pointer(*decoded));
        } catch (const Json::exception&) {} // a key that holds the escape itself
    }
    return document.at(Json::json_pointer(spelled));
}

const Json& resolve(const Json& node, const Json& document, std::set<std::string>& seen) {
    if (!node.is_object()) return node;
    if (node.contains("$ref") && node["$ref"].is_string()) {
        const auto ref = node["$ref"].get<std::string>();
        if ((ref != "#" && !ref.starts_with("#/")) || !seen.insert(ref).second)
            fail("tool schema requires resolvable local references");
        return resolve(referenced(document, ref), document, seen);
    }
    if (node.contains("allOf") && node["allOf"].is_array() && node["allOf"].size() == 1)
        return resolve(node["allOf"][0], document, seen);
    return node;
}

std::uint8_t value_type(const Json& value) {
    if (value.is_string()) return type_bit(SchemaType::String);
    if (value.is_boolean()) return type_bit(SchemaType::Boolean);
    if (value.is_null()) return type_bit(SchemaType::Null);
    if (value.is_object()) return type_bit(SchemaType::Object);
    if (value.is_array()) return type_bit(SchemaType::Array);
    // JSON Schema classifies numbers by value: 1.0 belongs to the integer domain too.
    const bool integer =
        value.is_number_integer() ||
        (value.is_number_float() && std::floor(value.get<double>()) == value.get<double>());
    return type_bit(integer ? SchemaType::Integer : SchemaType::Number);
}

constexpr std::uint8_t kAnyType = 0x7f;

// The JSON types a schema admits, read from its type-bearing keywords alone: `type`, `const`,
// `enum`, a local `$ref`, `allOf` (each branch narrows them) and `anyOf` / `oneOf` (the union of
// their branches). It validates nothing: a keyword it cannot read (an invalid type, a remote or
// missing reference, a reference cycle) narrows nothing, and `known` stays false when nothing
// narrowed the types.
struct TypeDomain {
    std::uint8_t bits = kAnyType;
    bool known        = false;

    void narrow(TypeDomain other) {
        bits &= other.bits;
        known = known || other.known;
    }
};

// `open` holds the schemas being read, so a reference cycle reads as unknown.
TypeDomain type_domain(const Json& schema, const Json& document, std::set<const Json*>& open) {
    if (schema.is_boolean()) return schema.get<bool>() ? TypeDomain{} : TypeDomain{0, true};
    if (!schema.is_object() || !open.insert(&schema).second) return {};
    TypeDomain result;
    if (const auto ref = schema.find("$ref"); ref != schema.end() && ref->is_string()) {
        const auto& pointer = ref->get_ref<const std::string&>();
        const Json* target  = nullptr;
        if (pointer == "#" || pointer.starts_with("#/")) {
            try {
                target = &referenced(document, pointer);
            } catch (const Json::exception&) {
                // A missing target narrows nothing.
            }
        }
        if (target != nullptr) result.narrow(type_domain(*target, document, open));
    }
    if (const auto type = schema.find("type"); type != schema.end()) {
        TypeSet direct;
        if (compile_direct_types(*type, direct)) {
            // A number type admits the integers too.
            if (direct.bits & type_bit(SchemaType::Number))
                direct.bits |= type_bit(SchemaType::Integer);
            result.narrow({direct.bits, true});
        }
    }
    if (const auto value = schema.find("const"); value != schema.end())
        result.narrow({value_type(*value), true});
    if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
        std::uint8_t bits = 0;
        for (const Json& value : *values) bits |= value_type(value);
        result.narrow({bits, true});
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array() || branches->empty()) continue;
        // An unknown branch admits every type: the union is known only when every branch is.
        TypeDomain combined{0, true};
        for (const Json& branch : *branches) {
            const TypeDomain domain = type_domain(branch, document, open);
            combined.bits |= domain.bits;
            combined.known = combined.known && domain.known;
        }
        result.narrow(combined);
    }
    if (const auto branches = schema.find("allOf");
        branches != schema.end() && branches->is_array())
        for (const Json& branch : *branches) result.narrow(type_domain(branch, document, open));
    open.erase(&schema);
    return result;
}

TypeDomain type_domain(const Json& schema, const Json& document) {
    std::set<const Json*> open;
    return type_domain(schema, document, open);
}

// A root union's branch as the object schema it names, through local references; nullptr when it
// cannot be read (not an object, or a remote, missing or cyclic reference).
const Json* variant_object(const Json& branch, const Json& document) {
    const Json* node = &branch;
    std::set<const Json*> seen;
    while (node->is_object() && node->contains("$ref")) {
        const Json& ref = (*node)["$ref"];
        if (!ref.is_string() || !seen.insert(node).second) return nullptr;
        const auto& pointer = ref.get_ref<const std::string&>();
        if (pointer != "#" && !pointer.starts_with("#/")) return nullptr;
        try {
            node = &referenced(document, pointer);
        } catch (const Json::exception&) { return nullptr; }
    }
    return node->is_object() ? node : nullptr;
}

// A non-strict tool's parameters, whose types guide their value text: the root's `properties`, and
// those of the object variants of a root `anyOf` / `oneOf` (a zod or Pydantic discriminated union,
// Codex's `automation_update`), each name once. A variant property's types are the union of the
// types its declaring variants give it, known only when each of them is; a root property of the same
// name narrows them. A union with a branch that cannot be read declares nothing.
std::vector<Contract::Parameter> non_strict_parameters(const Json& schema) {
    struct Declared {
        std::string name;
        TypeDomain types;
    };
    const auto named = [](std::vector<Declared>& list, const std::string& name) {
        return std::find_if(list.begin(), list.end(), [&](const Declared& entry) { return entry.name == name; });
    };
    std::vector<Declared> declared;
    if (const auto properties = schema.find("properties"); properties != schema.end() && properties->is_object())
        for (const auto& [name, property] : properties->items()) declared.push_back({name, type_domain(property, schema)});
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array()) continue;
        std::vector<Declared> united;
        bool readable = true;
        for (const Json& branch : *branches) {
            const Json* variant = variant_object(branch, schema);
            if (variant == nullptr) {
                readable = false;
                break;
            }
            const auto properties = variant->find("properties");
            if (properties == variant->end() || !properties->is_object()) continue;
            for (const auto& [name, property] : properties->items()) {
                const TypeDomain types = type_domain(property, schema);
                if (const auto entry = named(united, name); entry != united.end()) {
                    entry->types.bits |= types.bits;
                    entry->types.known = entry->types.known && types.known;
                } else {
                    united.push_back({name, types});
                }
            }
        }
        if (!readable) continue;
        for (Declared& entry : united) {
            if (const auto root = named(declared, entry.name); root != declared.end())
                root->types.narrow(entry.types);
            else
                declared.push_back(std::move(entry));
        }
    }
    std::vector<Contract::Parameter> parameters;
    for (const Declared& entry : declared) {
        Contract::Parameter parameter;
        parameter.name = entry.name;
        if (entry.types.known) {
            parameter.policy     = NormalizationPolicy::DeclaredTypes;
            parameter.types.bits = entry.types.bits;
        }
        parameters.push_back(std::move(parameter));
    }
    return parameters;
}

// The raw-text branches of a nullable string, as the grammar takes them: the open string schemas,
// the members of the finite (enum / const) ones, and whether null is one of the values.
struct TextBranches {
    Json open     = Json::array();
    Json members  = Json::array();
    bool nullable = false;
};

// Adds a branch without structure: type "string" ("null" in a type list makes it nullable), type
// "null", or an enum / const of strings and null (prepare_json_schema has dropped the members its
// type refuses). False when the schema is none of these.
bool add_text_branch(const Json& node, TextBranches& text) {
    if (!node.is_object()) return false;
    for (const char* key : {"anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
        if (node.contains(key)) return false;
    bool string = false;
    bool null   = false;
    if (const auto type = node.find("type"); type != node.end()) {
        const Json names = type->is_array() ? *type : Json::array({*type});
        if (names.empty()) return false;
        for (const Json& name : names) {
            if (name == "string") {
                string = true;
            } else if (name == "null") {
                null = true;
            } else {
                return false;
            }
        }
    }
    const auto constant = node.find("const");
    const auto values   = node.find("enum");
    if (constant == node.end() && values == node.end()) {
        if (string) {
            Json branch    = node;
            branch["type"] = "string";
            text.open.push_back(std::move(branch));
        } else if (!null) {
            return false;
        }
        text.nullable = text.nullable || null;
        return true;
    }
    // A finite branch's values are its members, whatever its type list names.
    const Json members = constant != node.end() ? Json::array({*constant}) : *values;
    if (!members.is_array()) return false;
    for (const Json& member : members) {
        if (member.is_null()) {
            text.nullable = true;
        } else if (!member.is_string()) {
            return false;
        } else if (std::find(text.members.begin(), text.members.end(), member) ==
                   text.members.end()) {
            text.members.push_back(member);
        }
    }
    return true;
}

// A nullable string parameter (BX-06: OpenAI strict mode writes every optional field as one): a
// type list of "string" and "null", an enum or const of strings and null (NU-01), or an anyOf /
// oneOf whose branches are such strings or null (at least one string). Its model text is raw, as a
// string's: the grammar takes the string branches, their members, and the text `null`, which reads
// back as JSON null. Empty when the schema is not one; `null_member` is set when a finite branch
// lists the string "null", which that text cannot tell apart from null.
std::optional<Json> nullable_text_branches(const Json& source, const Json& document,
                                           bool& null_member) {
    std::set<std::string> seen;
    const Json& node = resolve(source, document, seen);
    if (!node.is_object()) return std::nullopt;
    TextBranches text;
    const bool any_of = node.contains("anyOf");
    if (any_of || node.contains("oneOf")) {
        for (const char* key : {"type", "enum", "const", "properties", "items", "allOf"})
            if (node.contains(key)) return std::nullopt;
        if (any_of == node.contains("oneOf")) return std::nullopt;
        const Json& alternatives = node[any_of ? "anyOf" : "oneOf"];
        if (!alternatives.is_array() || alternatives.empty()) return std::nullopt;
        for (const Json& alternative : alternatives) {
            std::set<std::string> branch_seen;
            if (!add_text_branch(resolve(alternative, document, branch_seen), text))
                return std::nullopt;
        }
    } else if (!add_text_branch(node, text)) {
        return std::nullopt;
    }
    if (!text.nullable || (text.open.empty() && text.members.empty())) return std::nullopt;
    if (std::find(text.members.begin(), text.members.end(), Json("null")) != text.members.end()) {
        null_member = true;
        return std::nullopt;
    }
    // An open branch without a pattern whose length bounds admit four characters takes the text
    // `null` already; otherwise it is one more member.
    const bool admits_null =
        std::any_of(text.open.begin(), text.open.end(), [](const Json& branch) {
            return !branch.contains("pattern") && branch.value("minLength", 0) <= 4 &&
                   branch.value("maxLength", 4) >= 4;
        });
    if (!admits_null) text.members.push_back(Json("null"));
    Json branches = std::move(text.open);
    if (!text.members.empty())
        branches.push_back(Json{{"type", "string"}, {"enum", std::move(text.members)}});
    return branches.size() == 1 ? branches[0] : Json{{"anyOf", std::move(branches)}};
}

// Whether the grammar reads a raw string parameter of this schema as free text: the converter's Qwen XML string
// (type string, no pattern, no length bound but a minLength of 0, no members or composition) rather than a
// constrained string. Keywords of other types do not change a string's rule.
bool free_text(const Json& source, const Json& document) {
    std::set<std::string> seen;
    const Json& node = resolve(source, document, seen);
    if (!node.is_object()) return false;
    const auto type = node.find("type");
    if (type == node.end() || (*type != "string" && *type != Json::array({"string"}))) return false;
    for (const char* key : {"pattern", "maxLength", "enum", "const", "anyOf", "oneOf", "allOf", "$ref"})
        if (node.contains(key)) return false;
    const auto minimum = node.find("minLength");
    return minimum == node.end() || *minimum == 0;
}

// The grammar's schema document: `document` with its parameter object replaced by `object` (that object
// with its nullable strings rewritten as raw text). The object is the document's root, or a location the
// root reaches through a reference or a single allOf: prepare_json_schema's normalized composition makes
// the root a reference to a definition, which a recursive value can share. Then `object` goes to a
// definition of its own, which the root names, and every other location keeps the original.
Json grammar_document(const Json& document, const Json& root, Json object) {
    if (&root == &document) return object;
    Json result = document;
    Json& definitions = result["$defs"];
    std::string name  = "tool_parameters";
    while (definitions.is_object() && definitions.contains(name)) name += '_';
    definitions[name]     = std::move(object);
    const std::string ref = "#/$defs/" + name;
    if (result.contains("$ref")) {
        result["$ref"] = ref;
    } else {
        result["allOf"] = Json::array({Json{{"$ref", ref}}});
    }
    return result;
}

void read_strict_parameters(Contract::Tool& tool) {
    const Json document = text::parse_ordered_json(text::prepare_json_schema(tool.schema_json));
    std::set<std::string> seen;
    const Json& root = resolve(document, document, seen);
    if (!root.is_object() || root.value("type", std::string("object")) != "object")
        fail("tool '" + tool.name + "' requires an object parameter schema", parameter_path(tool));
    if (!root.contains("type") || !root.contains("additionalProperties") ||
        root["additionalProperties"] != false)
        fail("strict tool '" + tool.name + "' requires type object and additionalProperties=false",
             parameter_path(tool));
    for (const char* assertion : {"const", "enum", "anyOf", "oneOf"})
        if (root.contains(assertion))
            fail("tool '" + tool.name + "' requires a single declared object parameter list",
                 parameter_path(tool) + "/" + assertion);
    // The required properties the grammar enforces, through the root's references: the declaration's own `required`
    // (build_tool_call_output_contract) is empty on a root that is a $ref (required_arguments_missing).
    tool.required = required_properties(root);
    tool.parameters.clear();
    tool.grammar_schema_json.clear();
    tool.values_schema_json.clear();
    if (!root.contains("properties")) return;
    if (!root["properties"].is_object())
        fail("tool properties must be an object", parameter_path(tool));
    Json grammar_object = root;
    bool rewritten      = false;
    for (const auto& [name, schema] : root["properties"].items()) {
        if (!valid_parameter_name(name))
            fail("parameter name cannot be represented in Qwen tool format: " + name,
                 parameter_path(tool));
        Contract::Parameter parameter;
        parameter.name = name;
        // The grammar admits values of these types alone, so the decoder reads them as such.
        const auto types     = type_domain(schema, document).bits;
        parameter.policy     = NormalizationPolicy::DeclaredTypes;
        parameter.types.bits = types;
        const bool string    = (types & type_bit(SchemaType::String)) != 0;
        if (string && types == (type_bit(SchemaType::String) | type_bit(SchemaType::Null))) {
            // Raw text with null as one of its values: the grammar takes the string branches.
            bool null_member               = false;
            const std::optional<Json> text = nullable_text_branches(schema, document, null_member);
            if (null_member)
                fail("strict tool '" + tool.name + "' parameter '" + name +
                         "' lists the string \"null\" beside null, which its raw text cannot "
                         "tell apart",
                     parameter_path(tool));
            if (!text)
                fail("strict tool '" + tool.name + "' parameter '" + name +
                         "' mixes raw string and JSON value types beyond a nullable string",
                     parameter_path(tool));
            grammar_object["properties"][name] = *text;
            rewritten                          = true;
            parameter.nullable                 = true;
            parameter.plain                    = free_text(*text, document);
        } else if (string && types != type_bit(SchemaType::String)) {
            fail("strict tool '" + tool.name + "' parameter '" + name +
                     "' mixes raw string and JSON value types",
                 parameter_path(tool));
        } else {
            parameter.plain = string && free_text(schema, document);
        }
        if (string && !parameter.plain) {
            parameter.bounds = length_bounds(schema, document);
            if (parameter.bounds) {
                grammar_object["properties"][name] = Json{{"type", "string"}};
                rewritten                          = true;
            }
        }
        parameter.encoding = string ? Contract::Encoding::RawString : Contract::Encoding::Json;
        tool.parameters.push_back(std::move(parameter));
    }
    if (const auto required = root.find("required"); required != root.end() && required->is_array()) {
        for (Contract::Parameter& parameter : tool.parameters)
            parameter.required =
                std::find(required->begin(), required->end(), Json(parameter.name)) != required->end();
    }
    Json values_object = grammar_object;
    values_object.erase("required");
    tool.values_schema_json = grammar_document(document, root, std::move(values_object)).dump();
    if (rewritten)
        tool.grammar_schema_json = grammar_document(document, root, std::move(grammar_object)).dump();
}

// What the schemas of the latest strict tools were made into: a client sends the same ones with every request. A schema that is refused
// is read again each time, as the message names its tool.
class StrictTools {
    struct Prepared {
        std::vector<Contract::Parameter> parameters;
        std::string grammar_schema_json, values_schema_json;
        std::vector<std::string> required;
    };
    using Entry = std::pair<std::string, std::shared_ptr<const Prepared>>; // by the schema's text
    static constexpr std::size_t kEntries = 512, kBytes = std::size_t{16} << 20U;

    std::mutex mutex_;
    std::list<Entry> entries_; // the latest first
    std::unordered_map<std::string_view, std::list<Entry>::iterator> places_;
    std::size_t bytes_ = 0; // of the texts

public:
    void prepare(Contract::Tool& tool) {
        std::shared_ptr<const Prepared> known;
        {
            const std::lock_guard lock(mutex_);
            if (const auto place = places_.find(tool.schema_json); place != places_.end()) {
                entries_.splice(entries_.begin(), entries_, place->second);
                known = place->second->second;
            }
        }
        if (known) {
            tool.parameters          = known->parameters;
            tool.grammar_schema_json = known->grammar_schema_json;
            tool.values_schema_json  = known->values_schema_json;
            tool.required            = known->required;
            return;
        }
        read_strict_parameters(tool);
        if (tool.schema_json.size() > kBytes / 8) { return; }
        auto made = std::make_shared<const Prepared>(
            Prepared{tool.parameters, tool.grammar_schema_json, tool.values_schema_json, tool.required});
        const std::lock_guard lock(mutex_);
        if (places_.contains(tool.schema_json)) { return; }
        entries_.emplace_front(tool.schema_json, std::move(made));
        places_.emplace(entries_.front().first, entries_.begin());
        bytes_ += tool.schema_json.size();
        while (entries_.size() > kEntries || bytes_ > kBytes) {
            bytes_ -= entries_.back().first.size();
            places_.erase(entries_.back().first);
            entries_.pop_back();
        }
    }
};

StrictTools& strict_tools() {
    static StrictTools kept;
    return kept;
}
} // namespace

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons,
                                std::span<const std::string> deferred_tool_jsons, bool open_names,
                                bool declared_parameter_names,
                                std::span<const std::string> withdrawn_tool_names, bool joined_calls) {
    const std::size_t count = tool_jsons.size() + deferred_tool_jsons.size();
    if (count == 0) return {};
    auto result                      = std::make_shared<Contract>();
    result->open_names               = open_names;
    result->declared_parameter_names = declared_parameter_names;
    result->joined_calls             = joined_calls;
    std::set<std::string> names;
    for (std::size_t i = 0; i < count; ++i) {
        const std::string& source = i < tool_jsons.size() ? tool_jsons[i]
                                                          : deferred_tool_jsons[i - tool_jsons.size()];
        try {
            const auto parsed       = text::parse_json_numbers(source);
            const auto& declaration = parsed.value;
            const auto& function    = declaration.at("function");
            Contract::Tool tool;
            tool.name = function.at("name").get<std::string>();
            // A listed declaration the conversation withdrew or redefined leaves the contract (its index still
            // counts, so error paths keep naming the request's own declaration).
            if (i < tool_jsons.size() &&
                std::find(withdrawn_tool_names.begin(), withdrawn_tool_names.end(), tool.name) !=
                    withdrawn_tool_names.end())
                continue;
            if (tool.name.empty() || !names.insert(tool.name).second)
                fail("tool names must be nonempty and unique", "/" + std::to_string(i));
            // The client's own tool object reaches here (MN-01): only a boolean true makes it strict, as on Inkling.
            const auto strict = function.find("strict");
            tool.strict       = strict != function.end() && strict->is_boolean() && strict->get<bool>();
            if (tool.strict) {
                if (const auto pointer =
                        text::inexact_schema_number(parsed, "/function/parameters"))
                    throw RequestError(
                        RequestErrorKind::UnsupportedJsonSchema,
                        "numeric schema value cannot be preserved by the JSON number "
                        "representation",
                        "/" + std::to_string(i) + "/parameters" +
                            pointer->substr(std::string_view("/function/parameters").size()),
                        RequestErrorSource::Tools);
            }
            const Json schema = function.value(
                "parameters", Json{{"type", "object"}, {"properties", Json::object()}});
            tool.schema_json       = schema.dump();
            tool.required          = required_properties(schema);
            tool.declaration_index = i;
            // Non-strict output keeps the established best-effort normalization contract: the
            // types its schema names, through local references and enum / const values, guide
            // the value text (a constrained strict tool's are replaced at selection by its strict list).
            if (schema.is_object()) tool.parameters = non_strict_parameters(schema);
            result->tools.push_back(std::move(tool));
        } catch (const Json::exception& error) {
            fail(std::string("invalid tool declaration: ") + error.what(), "/" + std::to_string(i));
        }
    }
    if (result->tools.empty()) return {}; // every declaration was withdrawn
    return result;
}

std::shared_ptr<const ToolCallOutputContract>
select_tool_call_contract(const std::shared_ptr<const ToolCallOutputContract>& declarations,
                          const ToolChoice& choice) {
    if (choice.allowed_names) {
        for (const auto& name : *choice.allowed_names) {
            if (!declarations ||
                std::none_of(declarations->tools.begin(), declarations->tools.end(),
                             [&](const auto& tool) { return tool.name == name; }))
                fail("tool choice refers to undeclared tool: " + name);
        }
    }
    if (declarations && choice.mode == ToolChoiceMode::Auto && choice.parallel &&
        !choice.allowed_names && choice.constraints == ToolConstraintMode::Automatic &&
        std::none_of(declarations->tools.begin(), declarations->tools.end(),
                     [](const auto& tool) { return tool.strict; }))
        return declarations;
    auto selected        = std::make_shared<Contract>();
    selected->required   = choice.mode == ToolChoiceMode::Required;
    selected->parallel   = choice.parallel;
    // A choice that names its tools, or allows none, leaves no other to call.
    selected->open_names = declarations && declarations->open_names && !choice.allowed_names &&
                           choice.mode != ToolChoiceMode::None;
    selected->declared_parameter_names = declarations && declarations->declared_parameter_names;
    selected->joined_calls             = declarations && declarations->joined_calls;
    if (declarations && choice.mode != ToolChoiceMode::None) {
        for (const auto& tool : declarations->tools) {
            if (!choice.allowed_names ||
                std::find(choice.allowed_names->begin(), choice.allowed_names->end(), tool.name) !=
                    choice.allowed_names->end())
                selected->tools.push_back(tool);
        }
    }
    if (selected->tools.empty()) {
        if (selected->required) fail("required tool choice has no callable tools");
        if (!declarations || declarations->tools.empty()) return {};
        selected->constrained = true;
        return selected;
    }
    selected->constrained = selected->required || !selected->parallel ||
                            choice.allowed_names.has_value() ||
                            choice.constraints == ToolConstraintMode::Basic ||
                            std::any_of(selected->tools.begin(), selected->tools.end(),
                                        [](const auto& tool) { return tool.strict; });
    if (selected->constrained) {
        for (auto& tool : selected->tools) {
            if (!tool.strict) continue;
            try {
                strict_tools().prepare(tool);
            } catch (const RequestError& error) {
                if (error.kind() == RequestErrorKind::InvalidToolConstraint ||
                    error.source() == RequestErrorSource::Tools)
                    throw;
                throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                                   parameter_path(tool) + error.pointer(),
                                   RequestErrorSource::Tools);
            } catch (const Json::exception& error) {
                fail("invalid parameters for tool '" + tool.name + "': " + error.what(),
                     parameter_path(tool));
            }
        }
    }
    return selected;
}
} // namespace infernix::models::qwen3_5::frontend
