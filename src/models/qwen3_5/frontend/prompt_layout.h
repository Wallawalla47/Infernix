#pragma once

#include "models/qwen3_5/frontend/chat_template.h"

namespace infernix::models::qwen3_5::frontend {

struct MessageLayout {
    ChatRole role             = ChatRole::User;
    std::size_t begin         = 0;
    std::size_t content_begin = 0;
    std::size_t content_end   = 0;
    std::size_t end           = 0;
    bool closed               = false;
};

struct PromptLayout {
    std::vector<MessageLayout> messages;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<std::size_t> execution_boundaries;
    bool starts_in_reasoning = false;
};

// `reasoning`: the template's reasoning framing (CompiledChatTemplate::reasoning_format); the ends of its open and
// close in an assistant turn are execution boundaries.
[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& rendered,
                                                 std::span<const Modality> media,
                                                 const ReasoningFormat& reasoning);
[[nodiscard]] std::optional<text::ByteSpan>
unique_output_region(const text::TemplateOutput& rendered, std::uint32_t tag);
[[nodiscard]] std::optional<std::size_t> source_boundary(const text::TemplateOutput& rendered,
                                                         std::uint32_t tag, std::size_t offset);

} // namespace infernix::models::qwen3_5::frontend
