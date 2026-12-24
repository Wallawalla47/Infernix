#pragma once

// The JSON types of a tool's parameters, read from its schema, for the formats that write a value as bare text: `123` alone does not
// say whether it is a number. Used by Inkling 2's XML notation and Muse Glimmer's tags; the Qwen frontend reads its tools' types by the
// same rules (qwen3_5/frontend/tool_contract.cpp).

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models {

// The types a schema admits. `type` (with `nullable`), `const`, `enum`, a local `$ref` and `allOf` narrow them; `anyOf` and `oneOf` admit
// what one of their branches does. `known` stays false where nothing names a type: then they are any.
struct ParameterTypes {
    static constexpr unsigned kString = 1, kNull = 2, kBoolean = 4, kInteger = 8, kNumber = 16, kObject = 32, kArray = 64;
    static constexpr unsigned kForeign = 128; // a type name that JSON Schema does not have
    static constexpr unsigned kAny     = 255;
    unsigned bits = kAny; // `number` admits the integers too
    bool known    = false;
    // The strings among them: these alone where `const` or `enum` lists them, else those of `shortest` to `longest` characters that,
    // with `patterned`, a pattern or another rule that is not read here allows as well.
    std::optional<std::vector<std::string>> listed;
    static constexpr std::size_t kAnyLength = static_cast<std::size_t>(-1);
    std::size_t shortest = 0, longest = kAnyLength;
    bool patterned = false;
    // Whether some text may be none of them. A text of another type has a character or more, so a shortest length of one leaves none out.
    [[nodiscard]] bool limited() const { return patterned || shortest > 1 || longest != kAnyLength; }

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

} // namespace infernix::models
