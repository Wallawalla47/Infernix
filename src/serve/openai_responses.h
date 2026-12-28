#pragma once

// OpenAI Responses protocol adapter. Request parsing, state normalization, response encoding and
// HTTP transport live in separate translation units; only wire-independent GenerationRequest is
// passed to GenerationService.

#include "serve/openai_common.h"
#include "serve/openai_responses_store.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::serve {

struct GenerationOutcome;

// OpenAIResponsesFunctionIdentity: serve/openai_responses_store.h (stored Responses keep their identities, DR-013).

// A function's wire identity in a request's canonical item or a response Item: its client-side name, and its
// namespace when it has one.
template <class JsonObject>
void add_wire_function_identity(JsonObject& object, const OpenAIResponsesFunctionIdentity& identity) {
    object["name"] = identity.name;
    if (identity.wire_namespace) { object["namespace"] = *identity.wire_namespace; }
}

// The Engine-side parameter that carries a custom tool's free-form input.
inline constexpr const char* kCustomToolInputParameter = "input";
// The Engine-side function name of the `tool_search` tool.
inline constexpr const char* kToolSearchFunctionName = "tool_search";
// What a reasoning Item's encrypted_content starts with here; the raw reasoning follows it.
inline constexpr std::string_view kReasoningMirrorMark = "infernix-reasoning:";

// One thing a hosted tool search loads: the deferred functions of a namespace, or one top-level
// deferred function or custom tool.
struct OpenAIResponsesSearchPath {
    std::string path;
    nlohmann::json wire; // its tool_search_output `tools` entry (deferred members only)
};

// The request's `tool_search` tool. A hosted search (execution "server", the default) runs in
// Infernix: the model names paths from the catalog in the tool's description, the loaded
// definitions follow in a tool_search_output Item, and the response continues. A client search
// ends the response with a tool_search_call Item; the client answers with a tool_search_output.
struct OpenAIResponsesToolSearch {
    bool server = true;
    std::vector<OpenAIResponsesSearchPath> paths;
};

struct OpenAIResponsesPromptRequest {
    std::string model;
    GenerationRequest generation;
    OpenAIPromptCachePolicy cache_policy;
    std::vector<ChatTurn> input_turns;
    std::vector<nlohmann::json> input_items;
    std::optional<std::string> instructions;
    std::optional<std::string> previous_response_id;
    std::optional<std::string> reasoning_summary;
    std::optional<OpenAIResponsesToolSearch> tool_search;
};

struct OpenAIResponsesCreateRequest {
    OpenAIResponsesPromptRequest prompt;
    nlohmann::json text_format = {{"type", "text"}};
    nlohmann::json metadata    = nlohmann::json::object();
    nlohmann::json tools       = nlohmann::json::array();
    nlohmann::json tool_choice = "auto";
    // Responses beta namespace tools are flattened for the Engine and restored only at the wire
    // boundary. Never infer a namespace by splitting an Engine function name.
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> tool_identities;
    std::optional<int> requested_max_output_tokens;
    std::optional<int> max_tool_calls;
    bool parallel_tool_calls                 = true;
    bool store                               = true;
    bool stream                              = false;
    bool include_reasoning_encrypted_content = false;
};

struct OpenAIResponsesResolvedPrompt {
    GenerationRequest generation;
    OpenAIResponseContext parent;
    // The wire identities of the tools its stored ancestors declared or loaded (DR-013): the request takes those of
    // names it does not declare itself, so a call of a tool an ancestor loaded keeps its Item type and namespace.
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> inherited_identities;
    bool preserve_thinking_semantic_change = false;
};

struct OpenAIResponsesRuntimeValues {
    float temperature       = 1.0F;
    float top_p             = 1.0F;
    int cached_input_tokens = 0;
};

struct BuiltOpenAIResponse {
    nlohmann::json body;
    std::vector<nlohmann::json> output_items;
    std::vector<ChatTurn> output_history;
};

// A tool a stored ancestor declared or loaded keeps its wire identity (Item type and namespace) in this Response's
// Items (DR-013): `request` takes the ancestors' identities of the names it does not declare itself.
void inherit_tool_identities(OpenAIResponsesCreateRequest& request, const OpenAIResponsesResolvedPrompt& resolved);

// Before a stored request runs: refuses one the store could never hold, its input and what its body echoes counted
// (OpenAIResponsesStore::check_input_capacity). A request with store:false passes. `previous` is the context it extends.
void check_openai_response_capacity(const OpenAIResponsesStore& store, const OpenAIResponsesCreateRequest& request,
                                    const OpenAIResponseContext& previous);

// Puts the stored Items in the place of the `item_reference` Items that name them in `body`'s input, before it is parsed. An id the store
// does not hold (never stored, or evicted since) refuses the request (item_not_found).
void resolve_item_references(RequestJson& body, const OpenAIResponsesStore& store);

OpenAIResponsesCreateRequest parse_openai_responses_create_request(const RequestJson& body,
                                                                   const RequestLimits& limits);

// Whether two loaded declarations of one tool name are the same definition: what the model sees
// (description, schema, strictness, rendered tool object) and what constrains its calls.
bool same_loaded_tool_definition(const ToolDefinition& a, const ToolDefinition& b);

// The result turn of a tool_search_output: the `tools` it carries are loaded (rendered after the
// turn's content) and parsed as request tools would be, registering their identities. History
// replay and a hosted search build it the same way, so both render the same tokens.
ChatTurn lower_openai_tool_search_output(
    const RequestJson& tools, std::string call_id,
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& identities);

// A hosted tool search the server ran for one model call. The result turn is lowered from `tools`
// exactly as the response serializes it, so a client that replays the Item renders the same tokens.
struct OpenAIToolSearchExecution {
    nlohmann::json arguments; // the call's arguments, as its tool_search_call Item shows them
    nlohmann::json tools;     // the tool_search_output `tools`
    ChatTurn turn;            // the result turn the model reads
};

// Loads the catalog paths a hosted `tool_search` call names (`paths`: namespace or deferred
// function names); unknown names load nothing.
OpenAIToolSearchExecution execute_openai_tool_search(const OpenAIResponsesCreateRequest& request,
                                                     const ToolCall& call);

OpenAIResponsesPromptRequest
parse_openai_responses_input_tokens_request(const RequestJson& body, const RequestLimits& limits);

OpenAIResponsesResolvedPrompt
resolve_openai_responses_prompt(const OpenAIResponsesPromptRequest& request,
                                OpenAIResponsesStore& store);

BuiltOpenAIResponse make_openai_response_object(const std::string& id, std::int64_t created_at,
                                                const OpenAIResponsesCreateRequest& request,
                                                const OpenAIResponsesRuntimeValues& runtime,
                                                const GenerationOutcome& outcome);

// One generation of a Responses response. A response whose model calls a hosted tool_search has
// several: each but the last ended in hosted searches, and the server continued after their
// tool_search_output Items.
struct OpenAIResponsesRound {
    const GenerationOutcome* outcome = nullptr;
    // Per call: the call identifier the server used (a hosted search's is its tool_search_call
    // Item id); empty lets the response assign one.
    std::vector<std::string> call_ids;
    // Per call: the hosted search the server ran for it.
    std::vector<std::optional<OpenAIToolSearchExecution>> searches;
};

// A response of several generations; `totals` carries the summed usage (combine_round_outcomes).
// `finish` replaces the final generation's finish reason for the status: the output budget or the
// context ran out after a hosted search.
BuiltOpenAIResponse make_openai_response_object(const std::string& id, std::int64_t created_at,
                                                const OpenAIResponsesCreateRequest& request,
                                                const OpenAIResponsesRuntimeValues& runtime,
                                                std::span<const OpenAIResponsesRound> rounds,
                                                const GenerationOutcome& totals,
                                                std::optional<infernix::FinishReason> finish);

std::string make_openai_response_input_tokens_body(int input_tokens);

struct OpenAIResponsesStreamFinish {
    BuiltOpenAIResponse response;
    std::vector<std::string> events_before_terminal;
};

class OpenAIResponsesEventStream {
public:
    OpenAIResponsesEventStream(std::string response_id, std::int64_t created_at,
                               OpenAIResponsesCreateRequest request,
                               OpenAIResponsesRuntimeValues runtime);
    ~OpenAIResponsesEventStream();
    OpenAIResponsesEventStream(OpenAIResponsesEventStream&&) noexcept;
    OpenAIResponsesEventStream& operator=(OpenAIResponsesEventStream&&) noexcept;

    OpenAIResponsesEventStream(const OpenAIResponsesEventStream&)            = delete;
    OpenAIResponsesEventStream& operator=(const OpenAIResponsesEventStream&) = delete;

    std::vector<std::string> start();
    // A quiet stream's heartbeat (SseTransport::set_heartbeat): `response.in_progress` again, with the next sequence
    // number, which a client whose idle timer counts events (Codex) takes as one; empty before start and after the
    // finish.
    [[nodiscard]] std::string keep_alive();
    std::vector<std::string> reasoning_delta(const std::string& text);
    std::vector<std::string> content_delta(const std::string& text);
    // A constrained call's step: its first adds the call's Item; a function call streams its
    // arguments and completes with its last step, other calls complete when their round ends.
    std::vector<std::string> tool_call_delta(const infernix::ToolCallDelta& delta);
    // The identifier of the current generation's call `index` when it is a hosted search: the Item id
    // it streamed with, or a new one.
    [[nodiscard]] std::string hosted_search_id(std::size_t index) const;
    // Ends a generation the server continues after its hosted searches: closes its Items and
    // emits the rest of its calls and its tool_search_output Items. The next deltas open new Items.
    std::vector<std::string> round(const OpenAIResponsesRound& round);
    OpenAIResponsesStreamFinish finish(const GenerationOutcome& outcome);
    // `rounds` holds every generation, the final one last; earlier ones were passed to round().
    OpenAIResponsesStreamFinish finish(std::span<const OpenAIResponsesRound> rounds,
                                       const GenerationOutcome& totals,
                                       std::optional<infernix::FinishReason> finish_reason);
    // Prepares the success terminal event; nothing is committed until it is built, so failed() still follows when
    // building it, or what the caller does before sending it (storing the Response), fails.
    std::string terminal(const BuiltOpenAIResponse& response);
    // The failure terminal. After finish() the frames finish() and terminal() prepared are discarded and their
    // sequence numbers reused, so the delivered stream stays contiguous.
    std::string failed(const ApiError& error);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// The whole event stream of a streamed Response that fails before its generation starts:
// response.created, response.in_progress, then response.failed carrying `error`. A prompt over the
// context limit answers so, since Codex compacts its conversation on that failure only in the stream.
std::string make_openai_failed_response_stream(const std::string& id, std::int64_t created_at,
                                               OpenAIResponsesCreateRequest request,
                                               const OpenAIResponsesRuntimeValues& runtime,
                                               const ApiError& error);

} // namespace infernix::serve
