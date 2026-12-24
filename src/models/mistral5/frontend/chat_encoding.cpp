#include "models/mistral5/frontend/chat_encoding.h"

#include "models/mistral5/frontend/python_json.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

namespace pyjson = python_json;

enum class Role { System, User, Assistant, Tool };

// A content chunk of the reference: text, thinking (closed: followed by [/THINK]), or an image (its grid).
struct Chunk {
    bool think  = false;
    std::string text;
    bool closed = true;
    bool image  = false;
    ImageGrid grid;
    std::size_t source = 0; // an image's index in ChatRequest::images

    [[nodiscard]] bool is_text() const noexcept { return !think && !image; }
};

// A message's content: none, a string, or a list of chunks (the reference's three forms).
struct Content {
    enum class Form { None, String, List };
    Form form = Form::None;
    std::string text;
    std::vector<Chunk> chunks;
    // Python's bool(content): a non-empty string or list.
    [[nodiscard]] bool truthy() const {
        return form == Form::String ? !text.empty() : form == Form::List && !chunks.empty();
    }
};

struct Message {
    Role role = Role::User;
    Content content;
    std::vector<ToolCall> calls;
    std::string tool_call_id;
    bool prefix = false;
};

[[noreturn]] void refuse(const std::string& why) { throw ChatEncodingError("mistral5 chat encoding: " + why); }

const char* role_name(Role role) {
    switch (role) {
    case Role::System: return "system";
    case Role::User: return "user";
    case Role::Assistant: return "assistant";
    case Role::Tool: return "tool";
    }
    return "?";
}

// The request's messages in the reference's terms.
std::vector<Message> convert(const ChatRequest& request) {
    std::vector<Message> out;
    const std::size_t n = request.messages.size();
    std::size_t image = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const ChatMessage& m = request.messages[i];
        Message msg;
        // The parts in order: text chunks and image chunks.
        std::vector<Chunk> parts;
        bool images = false;
        for (const MessagePart& part : m.parts) {
            if (part.kind == MessagePartKind::Media) {
                if (part.media.kind != MediaKind::Image) { refuse("Mistral 5 takes images, not video"); }
                if (image >= request.images.size()) {
                    throw std::logic_error("mistral5 chat encoding: an image part without its grid");
                }
                parts.push_back(Chunk{.image = true, .grid = request.images[image], .source = image});
                ++image;
                images = true;
            } else if (part.kind == MessagePartKind::Text) {
                parts.push_back(Chunk{.text = part.text});
            } else {
                refuse("only text and image message parts are supported");
            }
        }
        if (images && m.role != ChatRole::User && m.role != ChatRole::Tool) {
            refuse(m.role == ChatRole::Assistant ? "Assistant messages cannot contain images."
                                                 : "System messages cannot contain images.");
        }
        switch (m.role) {
        case ChatRole::System:
        case ChatRole::Developer: msg.role = Role::System; break;
        case ChatRole::User: msg.role = Role::User; break;
        case ChatRole::Assistant: msg.role = Role::Assistant; break;
        case ChatRole::Tool: msg.role = Role::Tool; break;
        }
        const bool last = i + 1 == n;
        if (msg.role == Role::Assistant) {
            msg.prefix = request.continue_final && last;
            std::vector<Chunk> chunks;
            if (!m.reasoning_content.empty()) {
                // A continued final message with reasoning alone continues its thinking.
                const bool open = msg.prefix && parts.empty() && m.tool_calls.empty();
                chunks.push_back(Chunk{.think = true, .text = m.reasoning_content, .closed = !open});
            }
            for (auto& t : parts) { chunks.push_back(std::move(t)); }
            if (chunks.size() == 1 && !chunks.front().think) {
                msg.content = {.form = Content::Form::String, .text = std::move(chunks.front().text)};
            } else if (!chunks.empty()) {
                msg.content = {.form = Content::Form::List, .chunks = std::move(chunks)};
            }
            msg.calls = m.tool_calls;
        } else {
            if (parts.size() == 1 && parts.front().is_text()) {
                msg.content = {.form = Content::Form::String, .text = std::move(parts.front().text)};
            } else if (parts.empty()) {
                msg.content = {.form = Content::Form::String};
            } else {
                msg.content.form   = Content::Form::List;
                msg.content.chunks = std::move(parts);
            }
            if (msg.role == Role::Tool) { msg.tool_call_id = m.tool_call_id; }
        }
        if (request.continue_final && last && msg.role != Role::Assistant) {
            refuse("only a final assistant message can be continued");
        }
        out.push_back(std::move(msg));
    }
    if (image != request.images.size()) {
        throw std::logic_error("mistral5 chat encoding: more image grids than image parts");
    }
    return out;
}

// _aggregate_content_chunks_impl with V15's joins: text from different messages joined by "\n\n", adjacent text
// chunks of one message by "". A string when only text was seen.
Content aggregate(const std::vector<const Content*>& contents) {
    constexpr std::string_view kMessageJoin = "\n\n";
    std::vector<Chunk> all;
    std::vector<std::string> current;
    const auto flush = [&] {
        if (!current.empty()) {
            std::string joined;
            for (const auto& part : current) { joined += part; }
            all.push_back(Chunk{.think = false, .text = std::move(joined)});
            current.clear();
        }
    };
    for (const Content* content : contents) {
        bool needs_separator = !current.empty();
        if (!content->truthy()) { continue; }
        if (content->form == Content::Form::String) {
            current.push_back((needs_separator ? std::string(kMessageJoin) : std::string()) + content->text);
            continue;
        }
        for (const Chunk& chunk : content->chunks) {
            if (chunk.is_text()) {
                if (chunk.text.empty()) { continue; }
                const std::string_view join = current.empty() ? std::string_view() : needs_separator ? kMessageJoin : "";
                current.push_back(std::string(join) + chunk.text);
                needs_separator = false;
            } else {
                flush();
                all.push_back(chunk);
            }
        }
    }
    if (all.empty()) {
        Content out{.form = Content::Form::String};
        for (const auto& part : current) { out.text += part; }
        return out;
    }
    flush();
    return Content{.form = Content::Form::List, .chunks = std::move(all)};
}

// _normalize_json_content: "" becomes "{}"; JSON text is re-rendered by Python's json; other text stays.
std::string normalize_json(const std::string& text) {
    if (text.empty()) { return "{}"; }
    const auto parsed = pyjson::loads(text);
    return parsed ? pyjson::dumps(*parsed) : text;
}

// _aggregate_messages (InstructRequestNormalizerV15).
std::vector<Message> normalize(std::vector<Message> messages) {
    std::vector<Message> out;
    std::vector<std::string> latest_call_ids;
    std::size_t begin = 0;
    const auto aggregate_group = [&](std::size_t first, std::size_t end) {
        if (first == end) { return; }
        const Role role = messages[first].role;
        if (role == Role::System) {
            for (std::size_t i = first; i < end; ++i) {
                Message m{.role = Role::System, .content = aggregate({&messages[i].content})};
                out.push_back(std::move(m));
            }
        } else if (role == Role::User) {
            std::vector<const Content*> contents;
            for (std::size_t i = first; i < end; ++i) { contents.push_back(&messages[i].content); }
            out.push_back(Message{.role = Role::User, .content = aggregate(contents)});
        } else if (role == Role::Assistant) {
            std::vector<const Content*> contents;
            Message m{.role = Role::Assistant};
            for (std::size_t i = first; i < end; ++i) {
                contents.push_back(&messages[i].content);
                for (const ToolCall& call : messages[i].calls) {
                    m.calls.push_back(ToolCall{.id = call.id, .name = call.name,
                                               .arguments_json = normalize_json(call.arguments_json)});
                }
                m.prefix = m.prefix || messages[i].prefix;
            }
            m.content = aggregate(contents);
            // The reference's Content of an aggregated assistant message is never None: "" when nothing was seen.
            out.push_back(std::move(m));
        } else {
            std::vector<Message> tools;
            for (std::size_t i = first; i < end; ++i) {
                tools.push_back(Message{.role = Role::Tool, .content = aggregate({&messages[i].content}),
                                        .tool_call_id = messages[i].tool_call_id});
            }
            // _inplace_sort_tool_messages: by the latest assistant turn's call order (unknown ids last), then by the
            // result's own (last) position among the tool messages of its id.
            std::unordered_map<std::string, std::size_t> call_index, result_index;
            for (std::size_t k = 0; k < latest_call_ids.size(); ++k) { call_index[latest_call_ids[k]] = k; }
            for (std::size_t k = 0; k < tools.size(); ++k) { result_index[tools[k].tool_call_id] = k; }
            const auto key = [&](const Message& m) {
                const auto found = call_index.find(m.tool_call_id.empty() ? std::string("null") : m.tool_call_id);
                return std::pair{found == call_index.end() ? std::numeric_limits<std::size_t>::max() : found->second,
                                 result_index.at(m.tool_call_id)};
            };
            std::stable_sort(tools.begin(), tools.end(),
                             [&](const Message& a, const Message& b) { return key(a) < key(b); });
            for (auto& t : tools) { out.push_back(std::move(t)); }
        }
        if (role == Role::Assistant) {
            for (const ToolCall& call : out.back().calls) { latest_call_ids.push_back(call.id); }
        } else if (role == Role::Tool) {
            latest_call_ids.clear();
        }
    };
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role != messages[begin].role) {
            aggregate_group(begin, i);
            begin = i;
        }
    }
    aggregate_group(begin, messages.size());
    return out;
}

// The publisher's validator stops at 64 characters. The APIs take 256 (serve/request.h's kMaximumToolNameLength), clients send
// longer ones than 64, and the encoding writes a name as text, so Nano takes what the APIs take.
constexpr std::size_t kMaximumNameLength = 256;

bool function_name_ok(std::string_view name) {
    if (name.empty() || name.size() > kMaximumNameLength) { return false; }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

// MistralRequestValidatorV15 in serving mode, or in agnostic mode for a whole chat (no rule for the last message's role
// and no unanswered-call rule at the end), on the normalized messages.
void validate(const std::vector<Message>& messages, bool whole_chat) {
    if (messages.empty()) { refuse("Conversation must have at least one message"); }
    if (messages.size() == 1) {
        if (messages[0].role != Role::User && messages[0].role != Role::System) {
            refuse("Conversation must start with a user message or system message");
        }
    } else if (messages[0].role == Role::Tool) {
        refuse("Conversation must start with a user message or system message");
    }
    if (messages.size() > 1 && !whole_chat) {
        const Message& last = messages.back();
        if (last.role == Role::Assistant && !last.prefix) {
            refuse("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant");
        }
    }
    for (std::size_t i = 1; i < messages.size(); ++i) {
        const Role previous = messages[i - 1].role, current = messages[i].role;
        const bool ok = previous == Role::System    ? current != Role::Tool
                        : previous == Role::User    ? current != Role::Tool
                        : previous == Role::Assistant ? current != Role::System
                                                      : current != Role::System;
        if (!ok) {
            refuse(std::string("Unexpected role '") + role_name(current) + "' after role '" + role_name(previous) + "'");
        }
    }
    // Tool calls and results pair by id (V13).
    std::unordered_set<std::string> expected, observed;
    for (const Message& m : messages) {
        if (m.role == Role::Tool) {
            if (observed.contains(m.tool_call_id)) { refuse("Duplicate tool call id in tool results"); }
            if (!expected.contains(m.tool_call_id)) { refuse("Unexpected tool call id in tool results"); }
            observed.insert(m.tool_call_id);
        } else if (m.role == Role::Assistant) {
            if (expected.size() != observed.size()) { refuse("Not the same number of function calls and responses"); }
            expected.clear();
            observed.clear();
            for (const ToolCall& call : m.calls) {
                if (!expected.insert(call.id).second) { refuse("Duplicate tool call id in assistant message"); }
            }
        }
    }
    if (expected.size() != observed.size() && !whole_chat) {
        refuse("Not the same number of function calls and responses");
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Message& m = messages[i];
        if (m.role == Role::Assistant) {
            if (!m.content.truthy() && m.calls.empty()) {
                refuse("Assistant message must have either content or tool_calls, but not none.");
            }
            for (const ToolCall& call : m.calls) {
                if (call.id.empty() || call.id == "null") { refuse("tool call ids must be non-empty and not 'null'"); }
                if (!function_name_ok(call.name)) {
                    refuse("Function name '" + std::string(call.name) + "' must be a-z, A-Z, 0-9, or contain underscores and dashes, with a "
                           "maximum length of " + std::to_string(kMaximumNameLength) + ".");
                }
            }
            if (m.prefix && i + 1 != messages.size()) { refuse("Assistant message with prefix True must be last message"); }
        } else if (m.role == Role::Tool) {
            if (m.tool_call_id.empty() || m.tool_call_id == "null") {
                refuse("tool call ids must be non-empty and not 'null'");
            }
        }
    }
}

// The declarations as the reference dumps them: [{"type": "function", "function": {"name", "description",
// "parameters"}}, ...].
std::string tools_json(std::span<const std::string> tool_jsons) {
    pyjson::Value list;
    list.kind = pyjson::Value::Kind::Array;
    for (const std::string& text : tool_jsons) {
        const auto parsed = pyjson::loads(text);
        if (!parsed || parsed->kind != pyjson::Value::Kind::Object) { refuse("a tool declaration is not a JSON object"); }
        const auto member = [](const pyjson::Value& object, std::string_view name) -> const pyjson::Value* {
            for (const auto& [key, value] : object.members) {
                // OpenAI clients write null for a member they leave out.
                if (key == name) { return value.kind == pyjson::Value::Kind::Null ? nullptr : &value; }
            }
            return nullptr;
        };
        const pyjson::Value* function = member(*parsed, "function");
        if (function == nullptr || function->kind != pyjson::Value::Kind::Object) {
            refuse("a tool declaration needs a \"function\" object");
        }
        const pyjson::Value* name        = member(*function, "name");
        const pyjson::Value* description = member(*function, "description");
        const pyjson::Value* parameters  = member(*function, "parameters");
        if (name == nullptr || name->kind != pyjson::Value::Kind::String || !function_name_ok(name->text)) {
            refuse("Function name '" + (name != nullptr && name->kind == pyjson::Value::Kind::String ? std::string(name->text) : std::string()) +
                   "' must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of " + std::to_string(kMaximumNameLength) + ".");
        }
        if (description != nullptr && description->kind != pyjson::Value::Kind::String) {
            refuse("a tool's description must be a string");
        }
        if (parameters != nullptr && parameters->kind != pyjson::Value::Kind::Object) {
            refuse("a tool's parameters must be a JSON object");
        }
        pyjson::Value fn;
        fn.kind = pyjson::Value::Kind::Object;
        fn.members.emplace_back("name", *name);
        fn.members.emplace_back("description", description != nullptr ? *description : pyjson::string_value(""));
        pyjson::Value empty;
        empty.kind = pyjson::Value::Kind::Object;
        fn.members.emplace_back("parameters", parameters != nullptr ? *parameters : empty);
        pyjson::Value tool;
        tool.kind = pyjson::Value::Kind::Object;
        tool.members.emplace_back("type", pyjson::string_value("function"));
        tool.members.emplace_back("function", std::move(fn));
        list.items.push_back(std::move(tool));
    }
    return pyjson::dumps(list);
}

class Encoder {
public:
    Encoder(const text::Tokenizer& tokenizer, const ChatTokens& tokens) : tokenizer_(tokenizer), t_(tokens) {}

    std::vector<int> run(const std::vector<Message>& messages, std::span<const std::string> tool_jsons, Effort effort,
                         const std::optional<std::string>& json_schema) {
        // The settings object, its keys sorted ("json_schema" before "reasoning_effort"), by Python's json.
        std::string settings = "{";
        if (json_schema) {
            const auto schema = python_json::loads(*json_schema);
            if (!schema || schema->kind != python_json::Value::Kind::Object) {
                refuse("the response format's schema must be a JSON object");
            }
            settings += "\"json_schema\": " + python_json::dumps(*schema) + ", ";
        }
        settings += "\"reasoning_effort\": \"" + std::string(effort_name(effort)) + "\"}";
        out_ = {t_.bos};
        std::size_t first_user = messages.size();
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == Role::User) {
                first_user = i;
                break;
            }
        }
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const Message& m = messages[i];
            switch (m.role) {
            case Role::User:
                if (i == first_user) {
                    if (!tool_jsons.empty()) {
                        out_.push_back(t_.tools);
                        text(tools_json(tool_jsons));
                        out_.push_back(t_.tools_end);
                    }
                    out_.push_back(t_.settings);
                    text(settings);
                    out_.push_back(t_.settings_end);
                }
                out_.push_back(t_.inst);
                content(m.content, false);
                out_.push_back(t_.inst_end);
                break;
            case Role::System:
                out_.push_back(t_.system);
                content(m.content, false);
                out_.push_back(t_.system_end);
                break;
            case Role::Assistant:
                assistant_start = out_.size();
                content(m.content, m.prefix);
                for (const ToolCall& call : m.calls) {
                    out_.push_back(t_.tool_calls);
                    text(call.name);
                    out_.push_back(t_.args);
                    // _prepare_function_call: the arguments' JSON value, or their text as a JSON string.
                    const auto parsed = python_json::loads(call.arguments_json);
                    text(parsed ? python_json::dumps(*parsed) : python_json::dumps_string(call.arguments_json));
                }
                if (!m.prefix) { out_.push_back(t_.eos); }
                spans_.emplace_back(assistant_start, out_.size());
                break;
            case Role::Tool:
                out_.push_back(t_.tool_results);
                content(m.content, false);
                out_.push_back(t_.tool_results_end);
                break;
            }
        }
        return std::move(out_);
    }

    // The assistant messages' [begin, end) token spans, in order.
    [[nodiscard]] const std::vector<std::pair<std::size_t, std::size_t>>& assistant_spans() const noexcept {
        return spans_;
    }

    // The images' token spans, in encoded order.
    [[nodiscard]] std::vector<ImageSpan>& image_spans() noexcept { return image_spans_; }

private:
    const text::Tokenizer& tokenizer_;
    const ChatTokens& t_;
    std::vector<int> out_;
    std::vector<std::pair<std::size_t, std::size_t>> spans_;
    std::vector<ImageSpan> image_spans_;
    std::size_t assistant_start = 0;

    void text(std::string_view s) {
        if (s.empty()) { return; }
        const std::vector<int> ids = tokenizer_.encode(s);
        out_.insert(out_.end(), ids.begin(), ids.end());
    }

    // A string (an assistant prefix's trailing spaces stripped: only a continued string is), or its chunks in order,
    // each encoded on its own. A user or tool content of text chunks then one image puts the image first (the
    // reference's _maybe_put_image_first under force_img_first).
    void content(const Content& c, bool prefix) {
        if (c.form == Content::Form::String) {
            std::string_view s = c.text;
            if (prefix) {
                while (!s.empty() && s.back() == ' ') { s.remove_suffix(1); }
            }
            text(s);
            return;
        }
        std::vector<const Chunk*> order;
        for (const Chunk& chunk : c.chunks) { order.push_back(&chunk); }
        if (order.size() >= 2 && order.back()->image &&
            std::all_of(order.begin(), order.end() - 1, [](const Chunk* chunk) { return chunk->is_text(); })) {
            std::rotate(order.begin(), order.end() - 1, order.end());
        }
        for (const Chunk* chunk : order) {
            if (chunk->think) {
                out_.push_back(t_.think);
                text(chunk->text);
                if (chunk->closed) { out_.push_back(t_.think_end); }
            } else if (chunk->image) {
                image_spans_.push_back({.source = chunk->source, .begin = out_.size(), .length = chunk->grid.tokens()});
                append_image_tokens(chunk->grid, ImageTokens{t_.img, t_.img_break, t_.img_end}, out_);
            } else {
                text(chunk->text);
            }
        }
    }
};

int control(const text::Tokenizer& tokenizer, std::string_view name) {
    const text::AddedToken* token = tokenizer.find_added_token(name);
    if (token == nullptr || !token->special) {
        throw std::invalid_argument("mistral5 chat encoding: the tokenizer has no " + std::string(name) + " token");
    }
    return token->id;
}

} // namespace

ChatTokens ChatTokens::of(const text::Tokenizer& tokenizer) {
    return {.bos              = control(tokenizer, "<s>"),
            .eos              = control(tokenizer, "</s>"),
            .inst             = control(tokenizer, "[INST]"),
            .inst_end         = control(tokenizer, "[/INST]"),
            .tools            = control(tokenizer, "[AVAILABLE_TOOLS]"),
            .tools_end        = control(tokenizer, "[/AVAILABLE_TOOLS]"),
            .tool_results     = control(tokenizer, "[TOOL_RESULTS]"),
            .tool_results_end = control(tokenizer, "[/TOOL_RESULTS]"),
            .tool_calls       = control(tokenizer, "[TOOL_CALLS]"),
            .args             = control(tokenizer, "[ARGS]"),
            .think            = control(tokenizer, "[THINK]"),
            .think_end        = control(tokenizer, "[/THINK]"),
            .system           = control(tokenizer, "[SYSTEM_PROMPT]"),
            .system_end       = control(tokenizer, "[/SYSTEM_PROMPT]"),
            .settings         = control(tokenizer, "[MODEL_SETTINGS]"),
            .settings_end     = control(tokenizer, "[/MODEL_SETTINGS]"),
            .img              = control(tokenizer, "[IMG]"),
            .img_break        = control(tokenizer, "[IMG_BREAK]"),
            .img_end          = control(tokenizer, "[IMG_END]")};
}

Effort effort_from_name(std::string_view name) {
    if (name == "low") { return Effort::Low; }
    if (name == "high") { return Effort::High; }
    if (name == "max") { return Effort::Max; }
    refuse("reasoning_effort should be one of ['low', 'high', 'max'].");
}

std::string available_tools_json(std::span<const std::string> tool_jsons) { return tools_json(tool_jsons); }

std::vector<int> encode_chat(const text::Tokenizer& tokenizer, const ChatTokens& tokens, const ChatRequest& request,
                             std::vector<std::uint8_t>* generated, std::vector<ImageSpan>* images) {
    const std::vector<Message> messages = normalize(convert(request));
    validate(messages, request.whole_chat);
    Encoder encoder(tokenizer, tokens);
    std::vector<int> ids = encoder.run(messages, request.tool_jsons, request.effort, request.json_schema);
    if (generated != nullptr) {
        generated->assign(ids.size(), 0);
        for (const auto& [begin, end] : encoder.assistant_spans()) {
            std::fill(generated->begin() + static_cast<std::ptrdiff_t>(begin),
                      generated->begin() + static_cast<std::ptrdiff_t>(end), std::uint8_t{1});
        }
    }
    if (images != nullptr) { *images = std::move(encoder.image_spans()); }
    return ids;
}

} // namespace infernix::models::mistral5
