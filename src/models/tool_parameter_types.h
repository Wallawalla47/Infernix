#pragma once

// The JSON types of a tool's parameters, read from its schema, for the formats that write a value as bare text: `123` alone does not
// say whether it is a number. Used by Inkling 2's XML notation and Muse Glimmer's tags; the Qwen frontend reads its tools' types by the
// same rules (qwen3_5/frontend/tool_contract.cpp).

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models {

// The strings of `shortest` to `longest` characters; where a pattern limits them too, `patterned`.
struct StringLengths {
    static constexpr std::size_t kAny = static_cast<std::size_t>(-1);
    std::size_t shortest = 0, longest = kAny;
    bool patterned = false;
};

// The types a schema admits. `type` (with `nullable`), `const`, `enum`, a local `$ref` and `allOf` narrow them; `anyOf` and `oneOf` admit
// what one of their branches does. `known` stays false where nothing names a type: then they are any.
struct ParameterTypes {
    static constexpr unsigned kString = 1, kNull = 2, kBoolean = 4, kInteger = 8, kNumber = 16, kObject = 32, kArray = 64;
    static constexpr unsigned kForeign = 128; // a type name that JSON Schema does not have
    static constexpr unsigned kAny     = 255;
    unsigned bits = kAny; // `number` admits the integers too
    bool known    = false;
    // The strings among them: those that `const` or `enum` lists, and those with a length that one of `lengths` holds.
    std::vector<std::string> listed;
    std::vector<StringLengths> lengths{StringLengths{}};
    enum class Admits { No, Perhaps, Yes }; // Perhaps: a pattern decides, which is not tried
    [[nodiscard]] Admits admits_string(std::string_view text) const;

    // Whether a text may be a string or a value of another type but null.
    [[nodiscard]] bool mixes_strings() const { return known && (bits & kString) != 0 && (bits & ~(kString | kNull)) != 0; }
    void narrow(const ParameterTypes& other);
    void widen(const ParameterTypes& other); // known only when both are
};

class ToolParameterTypes {
public:
    // `schema`: the tool's parameter schema as JSON text; empty, or not an object: it declares nothing. Declared are its `properties`,
    // those that a root `$ref` or `allOf` adds, and those of the variants of a root `anyOf` or `oneOf`, whose types are what any variant
    // that has the name gives it.
    explicit ToolParameterTypes(std::string_view schema);

    [[nodiscard]] bool declares(const std::string& name) const { return types_.contains(name); }
    [[nodiscard]] ParameterTypes of(const std::string& name) const; // any for a name it does not declare
    [[nodiscard]] const std::map<std::string, ParameterTypes>& all() const noexcept { return types_; }

private:
    std::map<std::string, ParameterTypes> types_;
};

// Whether a JSON number, without space around it, is a mathematical integer: 42, 1.0, 10e-1 and 1e400 are, 1.5, 1e-1 and 0.01 are not.
// Read from its decimals, so no number is too large or too long for it.
[[nodiscard]] bool integral_number(std::string_view token);

} // namespace infernix::models
