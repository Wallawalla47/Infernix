#include "models/tool_policy.h"

#include "text/json_input.h"
#include "text/json_schema.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "support/logging.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models {

void refuse_tools(const std::string& message, std::string pointer) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer), RequestErrorSource::Tools);
}

std::unique_ptr<text::GrammarCompiler> make_marker_grammar_compiler(const text::Tokenizer& tokenizer, std::vector<TokenId> markers,
                                                                  std::vector<TokenId> eos, std::size_t cache_bytes) {
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<TokenId>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<TokenId>(id));
        if (!decoded.special) { vocabulary[id] = decoded.bytes; }
    }
    for (const TokenId id : markers) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocabulary.size()) {
            throw std::invalid_argument("turn grammar: a marker is outside the vocabulary");
        }
        vocabulary[static_cast<std::size_t>(id)] = "\xff";
    }
    return std::make_unique<text::GrammarCompiler>(std::move(vocabulary), std::move(eos), cache_bytes, std::move(markers));
}

std::string strict_tool_schema(const std::string& name, const std::string& parameters, const std::string& pointer) {
    using Json          = nlohmann::ordered_json;
    std::string schema  = text::prepare_json_schema(parameters);
    const Json document = text::parse_ordered_json(schema);
    // The parameters' own schema: the document, or what its reference or its only `allOf` branch leads to. The preparation gives every schema
    // it had to reduce (a numeric bound, a oneOf, assertions beside a reference) a root that refers to a definition.
    const Json* root = &document;
    for (std::vector<const Json*> seen; std::ranges::find(seen, root) == seen.end();) {
        seen.push_back(root);
        if (!root->is_object()) { break; }
        if (const auto reference = root->find("$ref"); reference != root->end()) {
            root = &document.at(Json::json_pointer(reference->get_ref<const std::string&>().substr(1)));
        } else if (const auto parts = root->find("allOf"); parts != root->end() && parts->size() == 1) {
            root = &parts->front();
        }
    }
    if (!root->is_object() || root->value("type", Json()) != Json("object")) {
        refuse_tools("tool '" + name + "': a strict tool's parameters must be an object schema", pointer);
    }
    if (root == &document) { return schema; }
    Json object = *root;
    for (const char* definitions : {"$defs", "definitions"}) { // what the references in it name
        if (const auto found = document.find(definitions); found != document.end()) { object[definitions] = *found; }
    }
    return object.dump();
}

xgrammar::Grammar tool_grammar(const std::string& name, std::size_t index,
                               const std::function<xgrammar::Grammar(const std::string& pointer)>& build) {
    const std::string pointer = "/" + std::to_string(index) + "/parameters";
    const std::string prefix  = "tool '" + name + "': ";
    try {
        return build(pointer);
    } catch (const RequestError& error) {
        if (error.source() == RequestErrorSource::Tools) { throw; }
        throw RequestError(error.kind(), prefix + error.what(), pointer + error.pointer(), RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, prefix + error.what(), pointer + error.pointer, RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        refuse_tools(prefix + error.what(), pointer);
    } catch (const nlohmann::json::exception& error) { refuse_tools(prefix + error.what(), pointer); }
}

void check_answer_beside_calls(const OutputConstraint& content) {
    if (content.kind != OutputConstraintKind::JsonObject && content.kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(content.kind), "active tools can be combined with JSON output constraints");
    }
}

} // namespace infernix::models
