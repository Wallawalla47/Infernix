#pragma once

// One request's prompt: messages, media, tools and cache hints, what preparing it found, and how it can fail. A part of infernix/types.h.

#include "infernix/types/basic.h"
#include "infernix/types/request.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix {

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
    // An image's longest side is scaled to at most this many pixels, aspect kept, before the model's
    // own resize (OpenAI's detail 'low' = 512); 0 = the model's native geometry.
    std::uint32_t image_max_long_side = 0;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// Diagnostics for model-origin tool-call markup. Free generation uses schema-guided value
// normalization and can return malformed markup as text. Constrained calls use the model's
// parameter encoding contract and publish only complete calls.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
    // Tolerant recovery discarded a trailing suffix after an otherwise complete call, or kept a
    // call whose closing tags were cut off at the region end. A structured response was still
    // produced, so this is surfaced for transparency, not as a fallback-to-text failure.
    TruncatedTail,
    // A complete call inside a code span the model never closed, where the tool constraint did not hold, to a strict
    // tool or beyond the one call the request allows: text, as nothing checked it.
    UnconstrainedCall,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    case ToolCallParseFallbackReason::TruncatedTail:
        return "truncated_tail";
    case ToolCallParseFallbackReason::UnconstrainedCall:
        return "unconstrained_call";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                              = false;
    std::uint32_t structured_call_count           = 0;
    std::uint32_t empty_arguments_omitted         = 0;
    std::uint32_t schema_mismatch_arguments       = 0;
    std::uint32_t duplicate_parameters_repaired   = 0;
    // Calls whose only parameter, `arguments`, which their tool does not declare, held the whole argument
    // object and was unwrapped.
    std::uint32_t arguments_unwrapped             = 0;
    // Published calls whose arguments leave out a property their declared tool's schema requires (counted, never
    // completed: Basic protection keeps a call's form, not its schema).
    std::uint32_t required_arguments_missing      = 0;
    // Calls read from an XML notation the model was not given (Inkling 2: `<invoke name="NAME">` calls that make up a
    // whole text block).
    std::uint32_t notation_calls                  = 0;
    ToolCallParseFallbackReason fallback_reason   = ToolCallParseFallbackReason::None;
    // The text of a call only repeated itself, so the turn was ended there as at its output limit (models/call_loop.h).
    bool repeated_call_text = false;
    // The same inside a string of a JSON answer (the turn's output constraint, not a call).
    bool repeated_answer_text = false;
    // Tolerant tool-call mode turned output the strict parser rejects into structured calls.
    bool tolerant_recovered = false;
    // Tolerant tool-call mode took the structured calls from a turn that ended inside its thinking.
    bool recovered_from_reasoning = false;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

// Whether the active chat template renders an instruction role at each conversation position,
// found by rendering each position once while the template loads. Agent clients legitimately send
// instructions where a checkpoint template refuses them: Claude Code appends a mid-conversation
// system entry, and OpenAI clients carry a leading `developer` turn. Preparation then renders the
// turn's text under a role the template does render, never changing text, part count or position.
//
// The two instruction roles are treated differently on purpose. `system` is the role the Qwen
// templates themselves use for instructions, so a template that refuses it at every position is
// stating its own rule and the request fails as that template asks; only a positional rule (the
// checkpoint guard, which allows a system turn first and nowhere else) is worked around.
// `developer` is an instruction alias from the client protocols that many Qwen checkpoint
// templates have no branch for at all, so it is always rendered under a role the template has.
struct ChatTemplateRoleSupport {
    // Renders a System turn as the first message. False together with a false late_system is a
    // template's own rule about instructions, which preparation leaves alone.
    bool leading_system = true;
    // Renders a System turn after the first message. Otherwise, and only while it does render one
    // first, preparation renders that turn as a User turn.
    bool late_system = true;
    // Renders a developer turn after the first message. Otherwise preparation renders it as a User
    // turn.
    bool late_developer = true;
    // Renders a developer turn as the first message. Otherwise preparation renders it as a System
    // turn when the template opens with one, and as a User turn otherwise.
    bool leading_developer = true;

    // True when preparation lowers a System turn that arrived after the first message.
    [[nodiscard]] constexpr bool lowers_late_system() const noexcept {
        return !late_system && leading_system;
    }

    [[nodiscard]] friend constexpr bool
    operator==(const ChatTemplateRoleSupport&, const ChatTemplateRoleSupport&) noexcept = default;
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
    // Tool declarations a message makes available mid-conversation (a tool search's result, an Anthropic tool
    // addition): `tool_jsons`, in the OpenAI function form PromptOptions::tool_jsons uses. Each model renders them in
    // its own wording; the names become callable through PromptOptions::deferred_tool_jsons.
    LoadedTools,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
    std::vector<std::string> tool_jsons; // MessagePartKind::LoadedTools
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "none";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
    // The conversation's history as its next request will render it: the messages end with the
    // finished assistant reply, which renders as history before the next turn (a tool result when
    // the reply calls tools, else a user turn), and the prompt ends with that turn's <|im_start|>.
    // Prefilled by the Engine's idle-time pass (Engine::prefill_next_turn); text only.
    NextTurnHistory,
};

struct PromptOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    // A model with a loop adapter: the passes over its core this request runs (1 .. EngineOptions::loop_passes); unset
    // runs the Engine's default depth (EngineOptions::loop_default_passes).
    std::optional<std::uint32_t> loop_passes;
    std::optional<bool> preserve_thinking;
    // JSON object of template parameters. Unset typed fields leave template defaults intact.
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    // Declarations the prompt does not list (deferred tools). Tool-call parsing, selection and
    // constraints cover them after tool_jsons, in this order, while the template's tool section
    // omits them; a message that loads one carries its definition in its own content.
    std::vector<std::string> deferred_tool_jsons;
    // Names of listed declarations (tool_jsons) the output contract leaves out: tools the conversation withdrew or
    // redefined after the tool section listed them (Anthropic tool_removal / tool_addition in a mid-conversation
    // system message). The tool section still lists them as the conversation first saw them; a redefinition's newer
    // declaration is in deferred_tool_jsons under the same name.
    std::vector<std::string> withdrawn_tool_names;
    // The client knows tools the request does not declare (it defers tools behind its own search, as
    // Claude Code does with its MCP tools): a well-formed call to an undeclared name stays a call for
    // the client to judge instead of turning into text. The prompt does not change.
    bool open_tool_names = false;
    // On the constrained tool route, a non-strict tool that declares parameters may name only those
    // (each once, in any order), and a value keeps a quoted `\n</parameter>\n<parameter=NAME>` whose
    // NAME the call cannot take as its text (infernix-serve --tool-parameter-names declared). Off: names
    // stay open. The prompt does not change.
    bool declared_parameter_names = false;
    // The prompt ends inside the reply's answer, so its next token is the answer's first (/v1/decide reads a decision
    // there and generates a primitive from there). A Qwen template's generation prompt with thinking off already ends
    // there, so Qwen requires enable_thinking false and renders nothing more; Inkling 2, whose lowest effort still
    // thinks, ends the prompt with the answer's opener `<|message_model|><|content_text|>`. With a new assistant turn
    // only (both refuse another); Inkling 2 also refuses an output constraint or a tool policy beside it (its output
    // session would have to start inside the answer), where Qwen's answer region takes them as a thinking-off turn does.
    bool open_answer = false;
    // The request takes one token at most (a decision read off the prompt's end): nothing is prepared for drafting. The prompt does not
    // change.
    bool one_token = false;
    // The request's JSON output format (OutputConstraintKind::JsonObject or JsonSchema, as RequestOptions::constraint
    // carries it; unset for text and for other constraints), for a model whose prompt states it: Mistral 5 renders it
    // as its json_schema model setting. The Qwen and Inkling prompts do not change.
    std::optional<OutputConstraint> response_format;
};

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    // Byte count within the untrimmed leading System/Developer message.
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    // For MessagePartBoundary, after_message_count identifies the containing message using a
    // one-based count and this value identifies the number of serialized parts within it.
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

// Where the rendered prompt has reusable structure: the prefix cache places state snapshots
// (taps) at these frontiers.
struct ContextCacheHints {
    std::vector<PromptCacheMarker> markers;
    // Protocols with their own automatic/explicit write policy disable the Engine's structural
    // candidates (the tool-definition boundary).
    bool allow_engine_automatic_shared_prefixes = true;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    ContextCacheHints context_cache;
};

// A chat rendered with the artifact's template and tokenized. generated[i] is 1 when token i belongs to an
// assistant message (after its "<|im_start|>assistant" header, through its "<|im_end|>"), the tokens the model
// itself writes, and 0 for the system prompt, tool schemas, user turns and tool responses: text the model is
// never trained to predict and whose predictions are meaningless (and numerically fragile).
struct ChatTokens {
    std::vector<TokenId> ids;
    std::vector<std::uint8_t> generated;
    // False when the template's assistant turns could not all be located in the rendered chat (a custom template
    // without the family's turn delimiters): generated is then all 0 and attributes nothing, and a consumer that
    // scores the model's own tokens must refuse the chat rather than score none of it (DR-780).
    bool generated_marked = true;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidToolConstraint,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

enum class RequestErrorSource : std::uint8_t { OutputConstraint, Tools };

// A prompt longer than the Engine's max_context. Counting stops at a bound past the limit, so
// prompt_tokens is exact only when `exact`; otherwise the prompt has more than prompt_tokens.
// With `vision`, the counts are the prompt's images and videos together (their vision tokens)
// against the processor's per-prompt vision budget: an aggregate overflow a client recovers from by
// compacting, as from a long prompt (a single item over Vision capacity stays MediaBudgetExceeded).
struct ContextLengthDetails {
    std::uint64_t prompt_tokens = 0;
    std::uint32_t max_context   = 0;
    bool exact                  = true;
    bool vision                 = false;
};

// The Engine is stopping and refuses a call it had not yet accepted (offline scoring): the shutdown, not a fault of
// the request or the model. Callers answer it as unavailable.
class EngineStopping final : public std::runtime_error {
public:
    explicit EngineStopping(const std::string& message) : std::runtime_error(message) {}
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : std::invalid_argument(std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    // RequestErrorKind::ContextLengthExceeded with its counts.
    explicit RequestError(ContextLengthDetails details)
        : std::invalid_argument("prepared prompt has " + std::string(details.exact ? "" : "more than ") +
                                std::to_string(details.prompt_tokens) +
                                (details.vision ? " vision tokens, exceeding the prompt vision budget "
                                                : " tokens, exceeding Engine max_context ") +
                                std::to_string(details.max_context)),
          kind_(RequestErrorKind::ContextLengthExceeded), source_(RequestErrorSource::OutputConstraint),
          context_length_(details) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }

    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

    [[nodiscard]] const std::optional<ContextLengthDetails>& context_length() const noexcept {
        return context_length_;
    }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
    std::optional<ContextLengthDetails> context_length_;
};

// A submitted image's or video's display size in pixels, before any Vision resizing.
struct MediaGeometry {
    std::int32_t width  = 0;
    std::int32_t height = 0;

    [[nodiscard]] friend bool operator==(MediaGeometry, MediaGeometry) noexcept = default;
};

// How Vision sizes an image, for a caller that renders images itself (PDF pages): an image whose sides are
// multiples of token_edge and whose area lies within [min_pixels, max_pixels] enters unresized, as
// (width / token_edge) * (height / token_edge) vision tokens. One prompt's images and videos hold at most
// prompt_tokens together. All zero without vision.
struct VisionImageBudget {
    std::uint64_t prompt_tokens = 0;
    std::uint32_t token_edge    = 0;
    std::uint64_t min_pixels    = 0;
    std::uint64_t max_pixels    = 0;
    // The most vision tokens one image or video may take; 0 where the model states none here.
    std::uint64_t item_tokens = 0;
    // The model's own sizing rule: the vision tokens an image of width x height takes under this budget
    // (`max_long_side`: OwnedMedia::image_max_long_side), 0 for one it refuses. Null where prompt_tokens is the whole
    // context, so that images and videos have no limit of their own.
    std::uint64_t (*image_tokens)(const VisionImageBudget& budget, int width, int height,
                                  std::uint32_t max_long_side) = nullptr;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    // The model may open reasoning in its output although the prompt does not start in it, whatever the request's
    // thinking options (Inkling 2: its thinking blocks open mid-turn, and its lowest effort still thinks), so the
    // turn's thinking controls (ThinkingControlOptions) apply to every request. False for the Qwen families, whose
    // prompts start in reasoning exactly when they think.
    bool opens_reasoning        = false;
    // Output positions a thinking budget needs past itself: what closes a thinking block the budget ends (the
    // frontend's control, --thinking-budget-message or its canonical one, and Inkling 2's block header) and one model
    // token after it. A budget that leaves the output limit fewer cannot be honoured: OutputSession's
    // validate_generation_capacity refuses it, so a server settles budgets with it (settle_thinking_budget).
    std::uint32_t thinking_close_tokens = 0;
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
    // One entry per media item, in prompt order.
    std::vector<MediaGeometry> media;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    // Instruction turns whose role preparation lowered because the active chat template cannot
    // render them where they arrived (see ChatTemplateRoleSupport). 0 when the template renders
    // every instruction position it received.
    std::size_t instruction_role_lowerings = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    // Built media not retained: larger than the cache, or (rarely) its retention failed to allocate.
    std::uint64_t oversize_bypasses  = 0;
};

} // namespace infernix
