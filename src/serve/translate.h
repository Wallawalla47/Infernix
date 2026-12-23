#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

// Media acquisition is a product-layer concern. Translation preserves part order
// and asks the caller to turn each wire source into owning bytes before the
// target frontend sees it.
using MediaAcquirer = std::function<infernix::OwnedMedia(const ContentPart&)>;

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<infernix::ReasoningEffort> reasoning_effort;
    bool server_effort = false; // reasoning_effort is the server's --reasoning-effort, not the request's
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    // --tool-parameter-names declared (infernix::PromptOptions::declared_parameter_names).
    bool declared_parameter_names = false;

    // The effort the client asked for: what the request log records.
    [[nodiscard]] std::optional<infernix::ReasoningEffort> requested_effort() const noexcept {
        return server_effort ? std::nullopt : reasoning_effort;
    }
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server);

infernix::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media);

// For a server without vision: the request with every image or video inside a tool result (an Anthropic
// `tool_result`, a Chat `tool` message, a Responses `function_call_output`) replaced by a fixed text note, or nothing
// when no tool result holds media. An agent client keeps a tool result in its history and sends it again on every
// turn, so failing it would fail the rest of the session (candidates WD-41; TensorRT-LLM #21449); media a user sends
// still answers vision_disabled. The note is fixed, so the prompt, and its prefix-cache identity, repeat each turn.
inline constexpr std::string_view kToolImageOmittedNote = "[image omitted: this server has no vision input]";
inline constexpr std::string_view kToolVideoOmittedNote = "[video omitted: this server has no vision input]";
std::optional<GenerationRequest> omit_tool_result_media(const GenerationRequest& req);

// The part a turn that loads tools ends with (MessagePartKind::LoadedTools): the definitions in the function form of
// the listed tools, which the model's frontend words as its own declarations. It depends on the definitions alone, so
// a history replayed by a later request renders the same tokens.
infernix::MessagePart loaded_tools_part(std::span<const ToolDefinition> tools);

// The output contract's declarations in Engine declaration order: the listed tools in request order (each also
// renders in the prompt's tool section; `withdrawn` names those the conversation withdrew or redefined, which the
// contract leaves out), then the contract-only ones: deferred declarations in request order (a withdrawn one left
// out, a redefined one as its newer definition), then the newer definitions of redefined listed tools.
struct ContractDeclarations {
    std::vector<const ToolDefinition*> listed;
    std::vector<std::string> withdrawn;
    std::vector<const ToolDefinition*> deferred;
};
ContractDeclarations contract_declarations(const GenerationRequest& req);

// Each declaration's protocol schema path in Engine declaration order (contract_declarations), for mapping an
// Engine tool-schema error back to the request.
std::vector<std::string> tool_declaration_params(const GenerationRequest& req);

// The sampler's candidates: the largest top_k the Engine takes, and what it cuts to on the models whose top_k 0 is
// not the whole vocabulary.
inline constexpr int kMaximumTopK = 20;

// Whether a request's top_k is above the sampler's candidates, so it samples among kMaximumTopK. Clients set values
// such as 40, 50 or 64 as a matter of course; they are narrowed rather than refused.
[[nodiscard]] inline bool narrows_top_k(const SamplingParams& sampling) {
    return sampling.top_k && *sampling.top_k > kMaximumTopK;
}

// Build public request options (output budget, thinking, stop policy, sampler). The
// sampler is resolved from the request's SamplingParams over the server defaults;
// --greedy on the server forces exact argmax regardless of the request. Prefix-reuse
// participation is resolved by GenerationService and supplied explicitly because
// operational requests do not inherit the external-traffic policy.
infernix::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse);

// The output tokens a request can emit: its requested limit, or the room its prompt leaves in
// max_context when that is less (the last output token needs no context position). Engine
// enforces the same limit; 0 for a prompt past max_context, which Engine rejects.
std::uint32_t effective_output_limit(std::uint32_t requested_output_tokens,
                                     std::uint32_t max_context, std::uint32_t prompt_tokens);

// The answer room's thinking budget (ServeOptions::thinking_answer_room): thinking closes early
// enough to leave the answer a quarter of output_limit (at least kThinkingAnswerRoomMinReserve, at
// most half), from kThinkingAnswerRoomMinTokens. output_limit is the effective limit, not
// max_tokens: a prompt that leaves less room than max_tokens still gets its answer room. Empty
// below the threshold or with the room off.
std::optional<std::uint32_t> thinking_answer_room_budget(const ServeOptions& server,
                                                         std::uint32_t output_limit);

// The budget a thinking request runs with once its effective output limit is known. The answer
// room is the budget of a request with none, caps --default-thinking-budget, and replaces a
// request's own budget that reaches output_limit: one at or above it (the limit would end thinking
// first, with no answer) or one that leaves fewer than close_tokens (PromptSummary::
// thinking_close_tokens) before it, where thinking could not close; any other budget of the
// request's own stands. Where the answer room is empty, the budget is the request's own, else the
// server default, else none. At most --max-thinking-budget when that is set. A budget that would
// leave fewer than close_tokens comes down to output_limit - close_tokens; where output_limit is
// not above close_tokens no budget can close, so it stays (never above the client's or the
// ceiling) and thinking_output_cap stops the output there.
std::optional<std::uint32_t> settle_thinking_budget(const ServeOptions& server,
                                                    std::optional<std::uint32_t> request_budget,
                                                    std::uint32_t output_limit, std::uint32_t close_tokens);

// The output limit a settled budget needs when thinking cannot close before output_limit: the budget itself (the
// request then ends at it, still thinking); none where it can close or the limit ends thinking first.
std::optional<std::uint32_t> thinking_output_cap(std::optional<std::uint32_t> budget, std::uint32_t output_limit,
                                                 std::uint32_t close_tokens);

// The thinking controls a thinking request runs with (before its budget is settled): the request's budget or the
// server's default, the reasoning-loop guard (not under a token constraint) and --end-in-thinking.
infernix::ThinkingControlOptions thinking_controls(const GenerationRequest& req, const ServeOptions& server);

// What a request's thinking is once its prompt is prepared (GenerationService): `requested` is what
// to_request_options set. A prompt that cannot think (one that neither starts in reasoning nor lets the model open
// it, PromptSummary) runs without a budget; a thinking request's budget is settled against its effective output
// limit (settle_thinking_budget). A model that opens reasoning in its output (Inkling 2) thinks at its lowest effort
// too, so a request sent with thinking off gets a thinking request's controls and runs at effort `none`.
struct SettledThinking {
    bool enabled = false; // the request may think (the request logs' thinking)
    infernix::ThinkingControlOptions controls;
    std::optional<infernix::ReasoningEffort> effort; // the effort it runs at, when known
    // An output limit too short to close thinking at any budget: the output stops at the budget instead, so thinking
    // stays within it (thinking_output_cap).
    std::optional<std::uint32_t> output_cap;
};
SettledThinking settle_thinking(const GenerationRequest& req, const ServeOptions& server,
                                const ResolvedPromptSemantics& semantics, const infernix::PromptSummary& prompt,
                                infernix::ThinkingControlOptions requested, std::uint32_t requested_output_tokens,
                                std::uint32_t max_context);

} // namespace infernix::serve
