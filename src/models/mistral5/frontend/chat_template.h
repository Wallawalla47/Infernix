#pragma once

// --chat-template FILE for Mistral 5 Nano: a local Jinja template in place of the native encoder (chat_encoding.h), which
// stays the default and the reference's own encoding. The template sees the Hugging Face context:
//   messages: {"role", "content" (a string, or a list of {"type": "text", "text"} and {"type": "image"} items)}, an
//     assistant's "reasoning_content" and "tool_calls" ({"id", "type": "function", "function": {"name", "arguments"}},
//     the arguments an object where they parse as one), a tool message's "tool_call_id";
//   tools, add_generation_prompt, continue_final_message, reasoning_effort, json_schema, bos_token, eos_token.
// A control token is one only where the template itself writes its spelling: the same spelling inside a message stays
// text, as with the native encoder. [IMG] stands for one whole image and is expanded to its grid.

#include "models/mistral5/frontend/chat_encoding.h"
#include "text/jinja.h"

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::mistral5 {

class ChatTemplate {
public:
    // Throws std::invalid_argument when the source does not parse or the tokenizer lacks a control token.
    ChatTemplate(const text::Tokenizer& tokenizer, const ChatTokens& tokens, std::string source);

    // encode_chat's contract: the ids, which of them assistant messages hold, and the images' spans. ChatEncodingError
    // carries the template's own refusal. `checkpoint` runs during the render.
    [[nodiscard]] std::vector<int> encode(const ChatRequest& request, std::vector<std::uint8_t>* generated,
                                          std::vector<ImageSpan>* images, const std::function<void()>& checkpoint) const;

private:
    const text::Tokenizer& tokenizer_;
    ChatTokens tokens_;
    std::vector<std::pair<std::string, int>> controls_; // spelling and id, longest first
    text::JinjaTemplate template_;
};

} // namespace infernix::models::mistral5
