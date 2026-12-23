#pragma once

// Mistral 5's chat encoding (docs/maintainer/mistral5_nano-design.md §15): a native port of mistral-common's v15
// instruct encoding of a chat request, as MistralTokenizer.encode_chat_completion runs it in serving mode:
// InstructRequestNormalizerV15, then MistralRequestValidatorV15, then InstructTokenizerV15. Control tokens come only
// from this encoder; every text run is encoded as ordinary text (a literal "[INST]" in a message stays text).
//
// The request in Infernix's terms (generate_chat_golden.py records the reference's ids for the same conversations):
//   - system and developer messages are system messages; user, system and tool text parts are text chunks;
//   - an assistant message's reasoning is a thinking chunk before its text, closed unless the final assistant message
//     is continued with reasoning alone (its thinking then stays open);
//   - tool calls keep their ids, names and argument text; a tool message its tool_call_id;
//   - PromptOptions::tool_jsons declarations ({"type": "function", "function": {...}}) are rendered as the reference's
//     Tool(Function(name, description, parameters)) dumps them (strict dropped; a declaration without parameters gets
//     {}, which the reference's Function cannot express).
// The encoding:
//   <s>, then each normalized message in order: [SYSTEM_PROMPT]text[/SYSTEM_PROMPT];
//   before the first user message [AVAILABLE_TOOLS]json[/AVAILABLE_TOOLS] (with tools) and
//   [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]; [INST]text[/INST];
//   assistant: [THINK]reasoning[/THINK], text, [TOOL_CALLS]name[ARGS]arguments per call, </s> (none when continued);
//   tool: [TOOL_RESULTS]text[/TOOL_RESULTS].
// Images (user and tool messages' media parts, ChatRequest::images giving their grids) are image chunks: rows of [IMG]
// ending [IMG_BREAK], the last [IMG_END] (image.h). A user or tool content of text chunks then one image puts the image
// first (the reference's force_img_first); each chunk is encoded on its own.
// Normalization merges consecutive user (and assistant) messages with "\n\n", keeps system and tool messages one by
// one, orders a turn's tool results by its calls and renders tool-call arguments through Python's json
// (python_json.h). A request the reference refuses throws ChatEncodingError with the reference's reason. Not ported:
// the Draft 7 validation of tool parameter and response schemas (an invalid schema is rendered here, refused there).

#include "infernix/types/prompt.h"
#include "models/mistral5/frontend/image.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::mistral5 {

class ChatEncodingError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// The tekken control tokens the encoding writes, found by name in the tokenizer's special tokens.
struct ChatTokens {
    int bos = 0, eos = 0, inst = 0, inst_end = 0, tools = 0, tools_end = 0, tool_results = 0, tool_results_end = 0,
        tool_calls = 0, args = 0, think = 0, think_end = 0, system = 0, system_end = 0, settings = 0, settings_end = 0,
        img = 0, img_break = 0, img_end = 0;
    // Throws std::invalid_argument when a control token is missing.
    [[nodiscard]] static ChatTokens of(const text::Tokenizer& tokenizer);
};

// The reasoning efforts the checkpoint's model settings accept (tekken.json's builder: low, high, max; unset is
// high). "none" is not among them, so a request without reasoning has no native encoding.
enum class Effort : std::uint8_t { Low, High, Max };

[[nodiscard]] constexpr std::string_view effort_name(Effort effort) noexcept {
    return effort == Effort::Low ? "low" : effort == Effort::Max ? "max" : "high";
}

// The model setting of a request's reasoning_effort name: low, high or max; any other name ("none", "medium", ...)
// throws ChatEncodingError, as the reference's settings builder refuses it.
[[nodiscard]] Effort effort_from_name(std::string_view name);

// The `json_schema` model setting of a JSON object response format (the reference's _JSON_OBJECT_OR_ARRAY_SCHEMA): any
// object or array.
inline constexpr std::string_view kJsonObjectSchema = R"({"anyOf": [{"type": "object"}, {"type": "array"}]})";

// The JSON [AVAILABLE_TOOLS] holds for these declarations (the reference's dump).
[[nodiscard]] std::string available_tools_json(std::span<const std::string> tool_jsons);

struct ChatRequest {
    std::span<const ChatMessage> messages;
    std::span<const std::string> tool_jsons;
    Effort effort = Effort::High;
    // The final message is an assistant message the reply continues (the reference's prefix=True).
    bool continue_final = false;
    // A whole chat (tokenize_chat: what the model wrote, for scoring), validated as the reference's agnostic mode does:
    // it may end with a finished assistant message, its calls unanswered. Serving mode otherwise.
    bool whole_chat = false;
    // The `json_schema` model setting, as JSON text: a json_schema response format's schema (strict or not: the
    // setting always carries the client's schema), kJsonObjectSchema for json_object, none for text. Rendered by Python's
    // json (its key order and number spellings); it must be a JSON object. Not validated as Draft 7 (as tool schemas).
    std::optional<std::string> json_schema;
    // The grids of the messages' image parts, in message and part order (image.h's image_grid of each image's size).
    std::span<const ImageGrid> images;
};

// An image's tokens in the encoding: its index in ChatRequest::images and its [begin, begin + length) ids. Spans come in
// encoded order, which need not be the request's: a turn's tool results are ordered by its calls.
struct ImageSpan {
    std::size_t source = 0;
    std::size_t begin  = 0;
    std::size_t length = 0;
};

// `generated`, when given, receives one flag an id: 1 for the tokens of assistant messages (what the model writes:
// its [THINK] block, text, calls and </s>), 0 for the rest. `images`, when given, receives the images' spans.
[[nodiscard]] std::vector<int> encode_chat(const text::Tokenizer& tokenizer, const ChatTokens& tokens,
                                           const ChatRequest& request, std::vector<std::uint8_t>* generated = nullptr,
                                           std::vector<ImageSpan>* images = nullptr);

} // namespace infernix::models::mistral5
