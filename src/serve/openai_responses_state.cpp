#include "serve/openai_responses.h"
#include "serve/request_validation.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

[[noreturn]] void invalid_tool_history(std::string message) {
    bad_request(std::move(message), "input", "invalid_tool_history");
}

[[noreturn]] void invalid_input(std::string message) {
    bad_request(std::move(message), "input", "invalid_value");
}

[[noreturn]] void response_not_found(const std::string& id) {
    ApiError error{.status  = 404,
                   .type    = "invalid_request_error",
                   .message = "response '" + id + "' not found",
                   .param   = "previous_response_id",
                   .code    = "response_not_found"};
    throw ApiException(std::move(error));
}

bool has_user_query(const std::vector<ChatTurn>& turns) {
    return std::any_of(turns.begin(), turns.end(), [](const ChatTurn& turn) {
        if (turn.role != ChatRole::User) { return false; }
        return std::any_of(turn.content.begin(), turn.content.end(), [](const ContentPart& part) {
            return part.kind != ContentKind::Text || !part.text.empty();
        });
    });
}

// A result that names its call's flattened function in another namespace is refused as one request refuses it, where
// the call and the result share one set of identities: judged against the call itself, before a later request's
// declarations can give the name another namespace. A different flattened name is normalize_call_graph's to refuse.
void check_result_namespaces(const std::vector<ChatTurn>& turns) {
    std::unordered_map<std::string_view, const ToolCall*> calls;
    for (const ChatTurn& turn : turns) {
        for (const ToolCall& call : turn.tool_calls) { calls.emplace(call.id, &call); }
        if (turn.role != ChatRole::Tool || !turn.tool_result_name) { continue; }
        const auto found = calls.find(turn.tool_call_id);
        if (found != calls.end() && found->second->name == *turn.tool_result_name &&
            found->second->wire_namespace != turn.tool_result_wire_namespace) {
            bad_request("function identity collision after namespace translation: '" + *turn.tool_result_name + "'",
                        "input", "duplicate_tool_name");
        }
    }
}

std::vector<ChatTurn> normalize_call_graph(std::vector<ChatTurn> turns) {
    std::unordered_map<std::string, std::size_t> call_owner;
    for (std::size_t turn_index = 0; turn_index < turns.size(); ++turn_index) {
        const ChatTurn& turn = turns[turn_index];
        if (!turn.tool_calls.empty() && turn.role != ChatRole::Assistant) {
            invalid_tool_history("function calls must belong to an assistant Item");
        }
        for (const ToolCall& call : turn.tool_calls) {
            if (call.id.empty()) { invalid_tool_history("function call_id must not be empty"); }
            if (!call_owner.emplace(call.id, turn_index).second) {
                invalid_tool_history("duplicate function call_id '" + call.id + "'");
            }
        }
        if (turn.role == ChatRole::Tool && turn.tool_call_id.empty()) {
            invalid_tool_history("function_call_output call_id must not be empty");
        }
    }

    std::vector<ChatTurn> normalized;
    normalized.reserve(turns.size());
    for (std::size_t index = 0; index < turns.size();) {
        ChatTurn& turn = turns[index];
        if (turn.role == ChatRole::Tool) {
            invalid_tool_history("function_call_output call_id '" + turn.tool_call_id +
                                 "' does not immediately follow its assistant function_call");
        }
        if (turn.tool_calls.empty()) {
            normalized.push_back(std::move(turn));
            ++index;
            continue;
        }

        std::unordered_map<std::string, std::size_t> positions;
        positions.reserve(turn.tool_calls.size());
        for (std::size_t call_index = 0; call_index < turn.tool_calls.size(); ++call_index) {
            positions.emplace(turn.tool_calls[call_index].id, call_index);
        }
        normalized.push_back(std::move(turn));

        std::vector<std::optional<ChatTurn>> results(positions.size());
        std::size_t result_count = 0;
        std::size_t cursor       = index + 1;
        while (cursor < turns.size() && turns[cursor].role == ChatRole::Tool) {
            ChatTurn& result    = turns[cursor];
            const auto position = positions.find(result.tool_call_id);
            if (position == positions.end()) {
                const auto owner = call_owner.find(result.tool_call_id);
                if (owner == call_owner.end()) {
                    invalid_tool_history("function_call_output references unknown call_id '" +
                                         result.tool_call_id + "'");
                }
                invalid_tool_history("function_call_output call_id '" + result.tool_call_id +
                                     "' does not immediately follow its assistant call group");
            }
            const ToolCall& call = normalized.back().tool_calls[position->second];
            if (result.tool_result_name && *result.tool_result_name != call.name) {
                invalid_tool_history("function_call_output identity does not match call_id '" +
                                     result.tool_call_id + "'");
            }
            // A custom output for a function call (or the reverse), or a search output of the other execution owner,
            // is not that call's result, with or without an asserted name (DR-034, DR-164).
            if (result.tool_result_wire_kind && call.wire_kind && *result.tool_result_wire_kind != *call.wire_kind) {
                invalid_tool_history("the output for call_id '" + result.tool_call_id +
                                     "' is of another kind than its call");
            }
            if (results[position->second]) {
                invalid_tool_history("duplicate function_call_output for call_id '" +
                                     result.tool_call_id + "'");
            }
            results[position->second] = std::move(result);
            ++result_count;
            ++cursor;
        }

        for (std::size_t result_index = 0; result_index < result_count; ++result_index) {
            if (!results[result_index]) {
                invalid_tool_history(
                    "partial function results must cover a prefix of the assistant call group");
            }
        }
        for (std::size_t result_index = result_count; result_index < results.size();
             ++result_index) {
            if (results[result_index]) {
                invalid_tool_history(
                    "partial function results must cover a prefix of the assistant call group");
            }
        }
        for (std::size_t result_index = 0; result_index < result_count; ++result_index) {
            normalized.push_back(std::move(*results[result_index]));
        }
        index = cursor;
    }
    return normalized;
}

ChatTurn instruction_turn(const std::string& text) {
    ChatTurn turn;
    turn.role = ChatRole::Developer;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = "input_text";
    part.text     = text;
    turn.content.push_back(std::move(part));
    return turn;
}

} // namespace

void resolve_item_references(RequestJson& body, const OpenAIResponsesStore& store) {
    const auto input = body.is_object() ? body.find("input") : body.end();
    if (!body.is_object() || input == body.end() || !input->is_array()) { return; }
    const auto refers = [](const RequestJson& item) {
        return item.is_object() && item.contains("type") && item.at("type") == "item_reference" && item.contains("id") && item.at("id").is_string();
    };
    std::vector<std::string> ids;
    for (const RequestJson& item : *input) {
        if (refers(item)) { ids.push_back(item.at("id").get<std::string>()); }
    }
    if (ids.empty()) { return; }
    const std::unordered_map<std::string, nlohmann::json> stored = store.items(ids);
    std::unordered_set<std::string> expanded;
    for (RequestJson& item : *input) {
        if (!refers(item)) { continue; }
        const std::string id = item.at("id").get<std::string>();
        const auto found     = stored.find(id);
        if (found == stored.end()) {
            ApiError error;
            error.status  = 404;
            error.param   = "input";
            error.code    = "item_not_found";
            error.message = "Item with id '" + id + "' not found: it was not stored, or its response has left the store";
            throw ApiException(std::move(error));
        }
        if (!expanded.insert(id).second) {
            ApiError error;
            error.status = 400;
            error.param = "input";
            error.message = "duplicate input Item id: " + id;
            throw ApiException(std::move(error));
        }
        item = RequestJson(found->second);
    }
}

OpenAIResponsesResolvedPrompt
resolve_openai_responses_prompt(const OpenAIResponsesPromptRequest& request,
                                OpenAIResponsesStore& store) {
    OpenAIResponsesResolvedPrompt resolved;
    resolved.generation = request.generation;

    std::shared_ptr<const StoredOpenAIResponse> parent_record;
    if (request.previous_response_id) {
        // Without refreshing its recency: a continuation this request may still refuse must not promote its parent
        // over a newer valid response (RX-764); the route that accepts the continuation refreshes it.
        parent_record = store.peek(*request.previous_response_id);
        if (!parent_record) { response_not_found(*request.previous_response_id); }
        resolved.parent               = parent_record->context;
        resolved.inherited_identities = parent_record->tool_identities;
    }

    const std::optional<bool> parent_preserve =
        parent_record ? parent_record->preserve_thinking : std::nullopt;
    if (resolved.generation.preserve_thinking) {
        // The parent's stored value is its effective one (the server's default applied); unset is the templates' own
        // default, off. An explicit false after an unset parent changes nothing (DR-688).
        resolved.preserve_thinking_semantic_change =
            parent_record && *resolved.generation.preserve_thinking != parent_preserve.value_or(false);
    } else if (parent_record) {
        resolved.generation.preserve_thinking = parent_preserve;
    }

    std::vector<ChatTurn> context = flatten_openai_response_context(resolved.parent);
    context.insert(context.end(), request.input_turns.begin(), request.input_turns.end());
    check_result_namespaces(context);
    if (!has_user_query(context)) {
        invalid_input("input must provide a user query when no previous response contains one");
    }
    context = normalize_call_graph(std::move(context));

    resolved.generation.messages.reserve(context.size() + (request.instructions ? 1U : 0U));
    if (request.instructions) {
        resolved.generation.messages.push_back(instruction_turn(*request.instructions));
    }
    resolved.generation.messages.insert(resolved.generation.messages.end(),
                                        std::make_move_iterator(context.begin()),
                                        std::make_move_iterator(context.end()));
    // A tool that a tool_search_output or additional_tools Item loaded stays callable in later
    // turns: it is declared for parsing and constraints without a place in the tool list.
    std::vector<ToolDefinition>& tools = resolved.generation.tools;
    // The first definition each name was loaded with, whether or not the request also declares the name.
    std::unordered_map<std::string, const ToolDefinition*> first_loaded;
    std::unordered_map<std::string, std::size_t> places; // of each name in `tools`, the first one
    for (std::size_t i = 0; i < tools.size(); ++i) { places.emplace(tools[i].name, i); }
    for (const ChatTurn& turn : resolved.generation.messages) {
        for (const ToolDefinition& loaded : turn.loaded_tools) {
            const auto earlier = first_loaded.find(loaded.name);
            if (earlier != first_loaded.end()) {
                // Every loaded block stays in the prompt, so a later different declaration of
                // the name would show the model a schema the constraint does not enforce.
                if (!same_loaded_tool_definition(*earlier->second, loaded)) {
                    invalid_tool_history("tool '" + loaded.name +
                                         "' is loaded with different definitions in the input");
                }
                continue;
            }
            first_loaded.emplace(loaded.name, &loaded);
            if (const auto [declared, added] = places.emplace(loaded.name, tools.size()); added) {
                ToolDefinition declaration = loaded;
                declaration.deferred       = true;
                declaration.cache_boundary_after.reset();
                tools.push_back(std::move(declaration));
            } else if (!same_loaded_tool_definition(tools[declared->second], loaded)) {
                // The prompt carries the loaded block's schema while only the request's own declaration is
                // enforced: two different ones would show the model a schema the constraint does not enforce
                // (RX-765).
                invalid_tool_history("tool '" + loaded.name +
                                     "' is declared in tools and loaded in the input with different definitions");
            }
        }
    }
    // The named or required tool choice, now that the history has loaded its tools (RX-568).
    validate_declared_tool_choice(resolved.generation);
    apply_openai_prompt_cache_policy(resolved.generation, request.cache_policy);
    return resolved;
}

void inherit_tool_identities(OpenAIResponsesCreateRequest& request, const OpenAIResponsesResolvedPrompt& resolved) {
    for (const auto& [name, identity] : resolved.inherited_identities) { request.tool_identities.try_emplace(name, identity); }
}

void check_openai_response_capacity(const OpenAIResponsesStore& store, const OpenAIResponsesCreateRequest& request,
                                    const OpenAIResponseContext& previous) {
    if (!request.store) { return; }
    const nlohmann::json instructions = request.prompt.instructions ? nlohmann::json(*request.prompt.instructions)
                                                                    : nlohmann::json(nullptr);
    // The request's own values that response_common copies into the body.
    const std::array<const nlohmann::json*, 5> echoed{&instructions, &request.tools, &request.tool_choice,
                                                      &request.metadata, &request.text_format};
    store.check_input_capacity(previous, request.prompt.input_turns, request.prompt.input_items,
                               request.tool_identities, echoed);
}

} // namespace infernix::serve
