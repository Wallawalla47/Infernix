#pragma once

#include "infernix/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

// Immutable declarations and parameter codecs shared by the grammar builder and output decoder.
struct ToolCallOutputContract {
    enum class SchemaType : std::uint8_t {
        Null    = 1U << 0U,
        Boolean = 1U << 1U,
        Integer = 1U << 2U,
        Number  = 1U << 3U,
        String  = 1U << 4U,
        Object  = 1U << 5U,
        Array   = 1U << 6U,
    };

    struct TypeSet {
        std::uint8_t bits = 0;
    };

    enum class NormalizationPolicy : std::uint8_t {
        InferredTypes,
        DeclaredTypes,
    };

    enum class Encoding : std::uint8_t { NonStrict, RawString, Json };

    struct Parameter {
        std::string name;
        NormalizationPolicy policy = NormalizationPolicy::InferredTypes;
        TypeSet types;
        Encoding encoding = Encoding::NonStrict;
        // A strict nullable string (RawString with null as a value): the raw text `null` reads as JSON null.
        bool nullable = false;
        // A strict tool's parameter its prepared schema's root requires (the constrained route names it before the
        // call closes, and names no later parameter before it).
        bool required = false;
        // A raw value read as free text, which the values grammar leaves alone (a string without a pattern, length
        // bound or members; every non-strict value): the only kind the whole call's quoted closing lines may continue.
        bool plain = true;
    };

    struct Tool {
        std::string name;
        std::vector<Parameter> parameters;
        std::string schema_json;
        // A strict tool's grammar schema when it differs from schema_json: each nullable string parameter
        // as its string branches and members with the text `null` (its value is raw text; `null` reads
        // back as JSON null). Empty otherwise.
        std::string grammar_schema_json;
        // A strict tool's grammar schema with nothing required: the values grammar's object, whose matcher reads
        // one value from any parameter on (the companion keeps the order and the required ones).
        std::string values_schema_json;
        // The properties the schema's root requires (a published call that leaves one out is counted, not refused).
        std::vector<std::string> required;
        std::size_t declaration_index = 0;
        bool strict                   = false;
    };

    std::vector<Tool> tools;
    bool constrained = false;
    bool required    = false;
    bool parallel    = true;
    // The client knows tools the request does not declare (PromptOptions::open_tool_names): a
    // well-formed call to an undeclared name is the client's to judge, so the parser keeps it a call.
    bool open_names  = false;
    // PromptOptions::declared_parameter_names: on the constrained route a non-strict tool that declares
    // parameters names only those, each once and in any order, and a raw value keeps a
    // `\n</parameter>\n<parameter=NAME>` whose NAME the call cannot take as its text (declared_names()).
    bool declared_parameter_names = false;
    // The release's reference parser reads the calls (FrontendOptions::qwen4_reference_tool_calls: Qwen4-35B-A3B's
    // qwen4_detector.py, qwen4_reference_calls.h) unless the request's output is tolerant (OutputOptions::
    // tolerant_tool_calls; infernix-serve's --tolerant-tool-calls, on for this model unless given).
    bool reference_qwen4 = false;

    // Whether a call of `tool` names only its declared parameters (declared_parameter_names).
    [[nodiscard]] bool declared_names(const Tool& tool) const noexcept {
        return declared_parameter_names && !tool.strict && !tool.parameters.empty();
    }
};

// Listed declarations come first, then deferred ones (declared but absent from the prompt's tool
// section); declaration_index counts across both.
[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons,
                                std::span<const std::string> deferred_tool_jsons = {},
                                bool open_names = false, bool declared_parameter_names = false,
                                std::span<const std::string> withdrawn_tool_names = {},
                                bool reference_qwen4 = false);

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
select_tool_call_contract(const std::shared_ptr<const ToolCallOutputContract>& declarations,
                          const ToolChoice& choice);

} // namespace infernix::models::qwen3_5::frontend
