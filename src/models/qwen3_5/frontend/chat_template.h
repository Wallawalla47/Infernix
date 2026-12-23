#pragma once

#include "text/tokenizer.h"
#include "text/jinja.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct MediaPlaceholderByteSpec {
    text::ByteSpan bytes;
    Modality modality      = Modality::Image;
    std::size_t item_index = 0;
};

struct MediaTokenRunByteSpec {
    text::ByteSpan bytes;
    Modality modality       = Modality::Image;
    std::size_t item_index  = 0;
    std::size_t frame_index = 0;
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
    std::uint32_t image_max_long_side = 0; // OwnedMedia::image_max_long_side
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
};

struct ChatRenderOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    // Internal renderer control used by frontend qualification. Product PromptInput always
    // selects either a new assistant turn or continuation of the final assistant.
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    std::vector<PromptCacheMarker> cache_markers;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::size_t offset         = 0;
    // A proven earlier content boundary may share the input recovery state with Shared.
    // offset remains the typed rewrite boundary in the serialized conversation.
    std::size_t recovery_offset = 0;
};

struct RenderedChat {
    std::string text;
    std::string continuation_content;
    std::vector<text::ByteSpan> literal_spans;
    bool starts_in_reasoning = false;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<MediaTokenRunByteSpec> media_token_runs;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> rewrite_execution_boundaries;
    // Index n is the exact byte frontier after serializing the first n input messages. A missing
    // value means the template has no independent boundary there (for example, before a leading
    // instruction message folded into the system preamble).
    std::vector<std::optional<std::size_t>> message_boundaries;
    // One rendered byte boundary per requested cache marker.
    std::vector<std::optional<std::size_t>> cache_boundaries;
    // Ascending bytes where an earlier reply's generated ids began: right after this request's own
    // generation opener, at the start of each closed assistant block that begins with that opener. The
    // text is encoded in one pass, as the reference tokenizer encodes it, so a token may span such a byte
    // (the "\n\n" of a past turn whose reasoning is empty or was not sent back).
    std::vector<std::size_t> reply_starts;
};

class CompiledChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string source_name = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object());
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      ChatRenderOptions options         = {},
                                      const PreparationControl& control = {}) const;
    // Which conversation positions this template renders instruction roles in, measured by
    // rendering each position once while the template loads. A front-end lowers an unsupported turn
    // to a role the template does render instead of failing the request, so an agent client that
    // appends a mid-conversation system entry, or carries a leading developer turn, is served
    // rather than rejected. A template that renders no System turn anywhere keeps its own rule:
    // see ChatTemplateRoleSupport in the public types.
    [[nodiscard]] ChatTemplateRoleSupport role_support() const noexcept { return role_support_; }
    // How this template frames a turn's reasoning, measured by rendering one assistant turn while the template loads
    // (ReasoningFormat). The output reads and constrains the close it generates by it, so a prompt that re-renders
    // the turn repeats the generated tokens and the prefix cache resumes from the reply's end.
    [[nodiscard]] const ReasoningFormat& reasoning_format() const noexcept { return reasoning_format_; }
    // Whether this template joins a turn's consecutive tool calls directly (`</tool_call><tool_call>`, Qwen4's) rather
    // than with a `\n` (Qwen3.5's, Qwen3.6's and Qwen3.8's), measured by rendering one two-call turn while the template
    // loads. The constrained route's call framing reads the next call by it (CallFraming's `joined`).
    [[nodiscard]] bool calls_joined() const noexcept { return calls_joined_; }

private:
    CompiledChatTemplate(text::JinjaTemplate compiled, nlohmann::ordered_json special_tokens)
        : compiled_(std::move(compiled)), special_tokens_(std::move(special_tokens)), turns_(std::make_shared<OpenTurns>()) {}

    // Whether a next user turn leaves the messages from `query` on as they are written now, or rewrites them (a template that
    // drops an answered turn's reasoning). It depends on the template, the request's options and the shape of those messages,
    // not on their text, so it is read from a conversation of one short message a shape and remembered. None where the
    // template does not render that conversation.
    struct OpenTurns {
        std::mutex mutex;
        std::unordered_map<std::string, std::optional<bool>> retained;
    };
    [[nodiscard]] std::optional<bool> open_turn_retained(const nlohmann::ordered_json& context, std::span<const ChatMessage> tail) const;

    text::JinjaTemplate compiled_;
    nlohmann::ordered_json special_tokens_;
    // One bit per thinking effort, minimal through max, that the template renders without
    // raising, found by rendering each once at resolve, and a seventh for 'none' beside thinking off.
    // A rejected effort renders as the nearest accepted one, a rejected 'none' as thinking off alone.
    // Every bit is set until probing ends and whenever the probe cannot render.
    std::uint8_t accepted_efforts_ = 0x7f;
    // Measured by rendering each instruction position once at resolve; see role_support().
    ChatTemplateRoleSupport role_support_;
    // Measured by rendering one assistant turn at resolve; see reasoning_format().
    ReasoningFormat reasoning_format_;
    // Measured by rendering one two-call turn at resolve; see calls_joined().
    bool calls_joined_ = false;
    std::shared_ptr<OpenTurns> turns_;
};

// Rewrites the instruction roles the active template cannot render where they arrived: a leading
// developer turn becomes System, the role the same instructions occupy on templates without a
// developer branch, and a System or developer turn after the first message becomes User. Text,
// part count and position never change. A pure function so callers apply it only for the positions
// the active template actually rejects.
std::size_t lower_unsupported_instruction_roles(ChatTemplateRoleSupport support,
                                                std::vector<ChatMessage>& messages);

} // namespace infernix::models::qwen3_5::frontend
