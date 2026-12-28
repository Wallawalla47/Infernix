#pragma once

// Anthropic Messages wire adapter. Request parsing lowers executable semantics into the common
// GenerationRequest; response construction owns Anthropic aggregate, SSE, usage, and error shapes.
// Visible Thinking text owns prompt semantics. With `thinking.display:"summarized"` its wire
// signature is response metadata and never enters common request or Engine state. With
// `display:"omitted"` (or the beta `"updates"`) the block's `thinking` is empty and the signature carries the reasoning
// itself, so request lowering restores it from the returned block. A signature without the Infernix
// marker stays non-semantic transport metadata.

#include "infernix/types/generation.h"
#include "serve/citations.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

struct GenerationOutcome;
class ToolSearchIndex;

enum class AnthropicToolSearchVariant : std::uint8_t {
    Regex, // tool_search_tool_regex_20251119: `pattern`, a Python regular expression
    Bm25,  // tool_search_tool_bm25_20251119: `query`, natural language
};

// A declared server-side tool search tool. The model sees it as an ordinary function; Infernix
// runs the search when the model calls it and continues the response after the result.
struct AnthropicToolSearch {
    std::string name;
    AnthropicToolSearchVariant variant = AnthropicToolSearchVariant::Regex;
};

struct AnthropicMessagesRequest {
    std::string model;
    GenerationRequest generation;
    bool stream                 = false;
    bool output_tokens_explicit = false;
    // `thinking.display:"omitted"` or `"updates"`: reasoning travels only inside the block signature.
    bool hide_thinking = false;
    // `max_tokens:0`, cache pre-warming: generation.max_tokens is 1 (the Engine samples one token after the
    // prefill that publishes the breakpoints' snapshots) and the response (make_anthropic_prewarm_response) has
    // no content and reports no output tokens.
    bool prewarm = false;
    std::vector<AnthropicToolSearch> tool_searches;
};

// Hidden-reasoning signature: a marker followed by the Base64 reasoning text.
std::string encode_thinking_signature(std::string_view reasoning);
// The reasoning carried by a signature, or nullopt when the signature is not an Infernix one.
// Throws std::invalid_argument when the marker is present but the payload is malformed.
std::optional<std::string> decode_thinking_signature(std::string_view signature);

struct AnthropicCountTokensRequest {
    std::string model;
    GenerationRequest generation;
};

// limits.claude_code_prompt selects the Claude Code System rewrite (--claude-code-prompt): with
// Local, a System array whose consumed first block is Claude Code's attribution header and whose
// next block opens with its identity line is rewritten for a local model; anything else is lowered
// as sent. Count Tokens takes the same setting, so it counts the prompt Messages would run.
AnthropicMessagesRequest parse_anthropic_messages_request(const RequestJson& body,
                                                          const RequestLimits& limits);
AnthropicCountTokensRequest parse_anthropic_count_tokens_request(const RequestJson& body,
                                                                 const RequestLimits& limits = {});

// Tool search (deferred tools). The model reads a search result as a tool result: no text when it
// loads tools (the loaded definitions follow, ChatTurn::loaded_tools), a fixed sentence when it
// matched nothing, and the error code and message when it failed. Lowering depends on the wire
// content and the request's tool definitions alone, so the continuation Infernix runs after a
// search and a later request that replays the response as history render the same tokens.
//
// Lowers one `tool_search_tool_result` content object; throws ApiException for a malformed object
// or a tool_reference to a tool `find_tool` does not resolve. `find_tool` gives the definition a
// reference loads as it stands where the result stands (nullptr: unknown): the declared one, or the
// one a mid-conversation system message defined or redefined before it.
using AnthropicToolLookup = std::function<const ToolDefinition*(const std::string& name)>;
ChatTurn lower_anthropic_tool_search_result(const RequestJson& content, std::string tool_use_id,
                                            const AnthropicToolLookup& find_tool);

// One executed search: the `tool_search_tool_result` content and the result turn the model reads.
struct AnthropicToolSearchResult {
    RequestJson content;
    ChatTurn turn;
};

// Runs the model's calls of the request's tool search tools over its deferred tools. The search
// index is built on the first call. The request must outlive the executor.
class AnthropicToolSearchExecutor {
public:
    explicit AnthropicToolSearchExecutor(const AnthropicMessagesRequest& request);
    ~AnthropicToolSearchExecutor();
    AnthropicToolSearchExecutor(const AnthropicToolSearchExecutor&)            = delete;
    AnthropicToolSearchExecutor& operator=(const AnthropicToolSearchExecutor&) = delete;

    // The declared search tool called `name`, or nullptr for a client-executed tool.
    [[nodiscard]] const AnthropicToolSearch* search_tool(std::string_view name) const;
    // Runs `call` of a search tool. Invalid input and an exhausted search budget become error
    // results the model reads, as Anthropic returns them with HTTP 200.
    [[nodiscard]] AnthropicToolSearchResult execute(const ToolCall& call);
    // The search tools' names, for lifting a tool choice that a search satisfied.
    [[nodiscard]] const std::vector<std::string>& names() const noexcept { return names_; }

private:
    const AnthropicMessagesRequest& request_;
    std::vector<std::string> names_;
    std::vector<ToolDefinition> deferred_;
    std::unique_ptr<ToolSearchIndex> index_;
};

struct AnthropicResponseIdentity {
    std::string request_id;
    std::string message_id;
    std::string model;
};

std::string new_anthropic_request_id();
AnthropicResponseIdentity make_anthropic_response_identity(std::string request_id,
                                                           std::string model);

// A generation's calls with wire identifiers: `srvtoolu_` for the request's search tools, which
// Infernix executes, and `toolu_` for client tools.
std::vector<ToolCall> identify_anthropic_tool_calls(const GenerationOutcome& outcome,
                                                    std::span<const AnthropicToolSearch> searches);

// One generation of a response. A response that ran tool searches has several: each but the last
// ended in searches the server executed, and the next continued after their results.
struct AnthropicResponseSegment {
    const GenerationOutcome* outcome = nullptr;
    std::vector<ToolCall> calls; // the generation's calls with wire identifiers, in call order
    // Per call: the executed search's `tool_search_tool_result` content; nullopt for client tools.
    std::vector<std::optional<RequestJson>> search_results;
};

ApiError normalize_anthropic_error(ApiError error);
std::string make_anthropic_error_body(const ApiError& error, const std::string& request_id);
std::string make_anthropic_sse_error(const ApiError& error, const std::string& request_id);

// With `citations` (the request's citable sources, PreparedRequest::citations), the text's cite tags become text
// blocks of their own carrying `citations` (CiteParser); without, the text is one block as generated.
std::string make_anthropic_messages_response(const AnthropicResponseIdentity& identity,
                                             const GenerationOutcome& outcome,
                                             bool hide_thinking = false,
                                             const CitationRegistry* citations = nullptr);
// A response of several generations. `totals` carries the summed usage and timings (see
// combine_round_outcomes); `stop_reason` replaces the final generation's (`pause_turn`, or
// `max_tokens` when the budget ran out after a search).
std::string make_anthropic_messages_response(const AnthropicResponseIdentity& identity,
                                             std::span<const AnthropicResponseSegment> segments,
                                             const GenerationOutcome& totals,
                                             std::optional<std::string_view> stop_reason,
                                             bool hide_thinking = false,
                                             const CitationRegistry* citations = nullptr);
// A cache pre-warm's response (`max_tokens:0`): no content, `stop_reason:"max_tokens"`, the prompt's usage with
// its cache reads and writes, and no output tokens (the one token the Engine sampled is left out).
std::string make_anthropic_prewarm_response(const AnthropicResponseIdentity& identity, const GenerationOutcome& totals);
std::string make_anthropic_count_tokens_response(int input_tokens);

class AnthropicMessagesStream {
public:
    // `searches` are the request's search tools: their calls stream as `server_tool_use` blocks.
    // `claude_code_usage_compat` (--claude-code-usage-compat) reports the stream's one
    // `message_start` usage with a provisional 0 `input_tokens` (its cache-read split stays exact);
    // see ServeOptions. No other event changes, the terminal cumulative usage least of all.
    // `citations` as for make_anthropic_messages_response: a cited span streams as its own text block, whose
    // `citations_delta` events follow its content_block_start; text that may begin a tag is held until decided.
    AnthropicMessagesStream(AnthropicResponseIdentity identity, int input_tokens,
                            bool hide_thinking = false, std::vector<AnthropicToolSearch> searches = {},
                            bool claude_code_usage_compat = false,
                            std::shared_ptr<const CitationRegistry> citations = {});
    ~AnthropicMessagesStream();
    AnthropicMessagesStream(AnthropicMessagesStream&&) noexcept;
    AnthropicMessagesStream& operator=(AnthropicMessagesStream&&) noexcept;

    // The Engine start event is exact for normal streams; with the compat mode above, its
    // `input_tokens` is the provisional 0 there too, including on this no-argument form. The route
    // that reaches it admitted the request already and then failed before the Engine's start
    // observation, so it reports no cache-read split (a refusal before admission is a plain HTTP
    // answer and never starts a stream); an Anthropic error event still has a valid stream prefix.
    std::string start();
    std::string start(const infernix::GenerationStart& generation);

    [[nodiscard]] bool started() const noexcept { return started_; }

    // A quiet stream's heartbeat (SseTransport::set_heartbeat): the protocol's `ping` event, which a client whose idle
    // timer counts events takes as one; empty before message_start and after the stop.
    [[nodiscard]] std::string ping() const;

    std::vector<std::string> reasoning_delta(const std::string& text);
    std::vector<std::string> content_delta(const std::string& text);
    // A constrained call's step: its first opens the call's block, every one extends its input, the
    // complete one closes the block.
    std::vector<std::string> tool_call_delta(const infernix::ToolCallDelta& delta);
    // The current generation's calls with wire identifiers: those it streamed keep theirs. A
    // segment of the generation carries them.
    [[nodiscard]] std::vector<ToolCall> identify_calls(const GenerationOutcome& outcome) const;
    // Ends a generation that the server continues: closes its blocks, then emits the calls it did
    // not stream and its search results. The next generation's deltas open new blocks in the same
    // message.
    std::vector<std::string> segment(const AnthropicResponseSegment& segment);
    std::vector<std::string> finish(const GenerationOutcome& outcome);
    std::vector<std::string> finish(const AnthropicResponseSegment& final_segment,
                                    const GenerationOutcome& totals,
                                    std::optional<std::string_view> stop_reason);
    std::string error(const ApiError& api_error) const;

private:
    std::string start_with_cache(std::optional<int> cache_read_input_tokens);
    std::vector<std::string> close_thinking();
    std::vector<std::string> close_text();
    std::vector<std::string> open_text(bool cited);
    std::vector<std::string> cite_events(const std::vector<CiteParser::Event>& parsed);
    // Releases the cite parser's held text and closes a cited span (the generation's end, a tool call).
    std::vector<std::string> flush_citations();
    std::vector<std::string> close_generation(const GenerationOutcome& outcome);
    std::vector<std::string> call_blocks(const AnthropicResponseSegment& segment);

    struct StreamedCall {
        ToolCall call;
        int index     = 0;
        bool complete = false;
        bool closed   = false; // its block has stopped
    };
    // Stops the last call's block, if it is open.
    std::vector<std::string> close_call();

    AnthropicResponseIdentity identity_;
    std::vector<AnthropicToolSearch> searches_;
    std::shared_ptr<const CitationRegistry> citations_;
    std::unique_ptr<CiteParser> cite_parser_; // the current generation's, with citations
    std::string reasoning_;      // the generation's reasoning so far, every thinking block's
    std::string thinking_block_; // the open (or last) thinking block's text: its signature's
    std::string content_; // the generated text as the Engine gave it (cite tags included)
    std::string held_;    // text that waits for the open call's block to close; not in content_ yet
    std::vector<StreamedCall> calls_; // the current generation's streamed calls
    int input_tokens_   = 0;
    bool hide_thinking_ = false;
    // --claude-code-usage-compat: this stream's message_start carries a provisional 0 input_tokens.
    bool claude_code_usage_compat_ = false;
    int next_index_     = 0;
    int thinking_index_ = -1;
    int text_index_     = -1;
    bool started_       = false;
    bool finished_      = false;
    bool thinking_open_ = false;
    bool text_open_     = false;
};

} // namespace infernix::serve
