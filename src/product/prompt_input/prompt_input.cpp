#include "product/prompt_input/prompt_input.h"

#include "product/media_acquire/acquire.h"
#include "product/tool_result_order.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace infernix::product {
namespace {

using Json = nlohmann::ordered_json;

ChatRole parse_chat_role(std::string_view role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    throw std::invalid_argument("unsupported chat role: " + std::string(role));
}

std::string media_value(const Json& part, MediaKind kind) {
    const char* direct = kind == MediaKind::Image ? "image" : "video";
    const char* url    = kind == MediaKind::Image ? "image_url" : "video_url";
    if (part.contains(direct) && part.at(direct).is_string()) {
        return part.at(direct).get<std::string>();
    }
    if (part.contains(url)) {
        const Json& value = part.at(url);
        if (value.is_string()) { return value.get<std::string>(); }
        if (value.is_object() && value.contains("url") && value.at("url").is_string()) {
            return value.at("url").get<std::string>();
        }
    }
    return {};
}

// A URI scheme is case-insensitive (RFC 3986 3.1): `prefix` is lowercase.
bool has_scheme(std::string_view value, std::string_view prefix) {
    if (value.size() < prefix.size()) { return false; }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const char c = value[i];
        if ((c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c) != prefix[i]) { return false; }
    }
    return true;
}

// The local path a `file:` URI names (RFC 8089): an empty or `localhost` authority, a percent-encoded path, and on
// Windows `/C:/dir/file` for drive C. A host that is not this machine's is refused.
std::string file_uri_path(std::string_view uri) {
    std::string_view rest = uri.substr(5); // after "file:"
    std::string_view authority;
    // `file:/dir/file` (no authority) names the same file as `file:///dir/file` (RFC 8089, RX-919).
    if (!rest.starts_with("//")) {
        if (rest.empty() || rest.front() != '/') {
            throw std::invalid_argument("a file URI must name an absolute path: " + std::string(uri));
        }
    } else {
        rest.remove_prefix(2);
    }
    if (!rest.empty() && rest.front() != '/') {
        const std::size_t slash = rest.find('/');
        authority               = rest.substr(0, slash == std::string_view::npos ? rest.size() : slash);
        // `file://C:/dir/file`, written without the third slash, names the drive, not a host.
        const bool drive = authority.size() == 2 && authority[1] == ':' &&
                           ((authority[0] >= 'A' && authority[0] <= 'Z') || (authority[0] >= 'a' && authority[0] <= 'z'));
        if (drive) {
            authority = {};
        } else {
            rest = slash == std::string_view::npos ? std::string_view{} : rest.substr(slash);
            // A host name is case-insensitive.
            if (!authority.empty() && !(authority.size() == 9 && has_scheme(authority, "localhost"))) {
                throw std::invalid_argument("a file URI must name this machine: " + std::string(uri));
            }
            authority = {};
        }
    }
    std::string path;
    path.reserve(rest.size());
    const auto hex = [](char c) {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
        if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
        return -1;
    };
    for (std::size_t i = 0; i < rest.size(); ++i) {
        if (rest[i] != '%') {
            path += rest[i];
            continue;
        }
        if (i + 2 >= rest.size() || hex(rest[i + 1]) < 0 || hex(rest[i + 2]) < 0) {
            path += rest[i]; // not an escape: a literal percent sign in the file name
            continue;
        }
        path += static_cast<char>(hex(rest[i + 1]) * 16 + hex(rest[i + 2]));
        i += 2;
    }
#ifdef _WIN32
    if (path.size() >= 3 && path[0] == '/' && path[2] == ':' &&
        ((path[1] >= 'A' && path[1] <= 'Z') || (path[1] >= 'a' && path[1] <= 'z'))) {
        path.erase(0, 1);
    }
#endif
    if (path.empty()) { throw std::invalid_argument("a file URI names no path: " + std::string(uri)); }
    return path;
}

std::string data_media_type(std::string_view value) {
    if (!has_scheme(value, "data:")) { return {}; }
    const std::size_t separator = value.find(';', 5);
    const std::size_t comma     = value.find(',', 5);
    const std::size_t end       = separator == std::string_view::npos ? comma : separator;
    if (end == std::string_view::npos || end == 5) { return {}; }
    return std::string(value.substr(5, end - 5));
}

// OpenAI's image detail on an `image_url` object, as Serve reads it (RX-900): 'low' scales the image's longest side
// to at most 512 pixels before the model's own resize (serve/request.h kLowDetailLongSide), 'auto' and 'high' take the
// native geometry, and any other value is a profile the frontends cannot apply.
std::uint32_t image_detail_long_side(const Json& part, MediaKind kind) {
    constexpr std::uint32_t kLowDetailLongSide = 512;
    if (kind != MediaKind::Image || !part.contains("image_url") || !part.at("image_url").is_object()) { return 0; }
    const Json& value = part.at("image_url");
    if (!value.contains("detail") || value.at("detail").is_null()) { return 0; }
    if (!value.at("detail").is_string()) { throw std::invalid_argument("image_url.detail must be a string"); }
    const std::string& detail = value.at("detail").get_ref<const std::string&>();
    if (detail != "auto" && detail != "high" && detail != "low") {
        throw std::invalid_argument("image_url.detail='" + detail + "' requests a preprocessing profile Infernix's Vision "
                                    "frontends cannot apply; use 'auto', 'high' or 'low'");
    }
    return detail == "low" ? kLowDetailLongSide : 0U;
}

OwnedMedia acquire_media(const Json& part, MediaKind kind, std::size_t& remaining_media_bytes, std::size_t message_index,
                         std::size_t part_index) {
    const std::uint32_t max_long_side = image_detail_long_side(part, kind);
    std::string value = media_value(part, kind);
    std::string media_type;
    if (part.contains("media_type") && part.at("media_type").is_string()) {
        media_type = part.at("media_type").get<std::string>();
    }
    if (value.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) + " content part " +
                                    std::to_string(part_index) + " has no media source");
    }

    media_acquire::Source source;
    source.media_type = media_type;
    if (has_scheme(value, "http://") || has_scheme(value, "https://")) {
        source.kind = media_acquire::SourceKind::Url;
    } else if (has_scheme(value, "data:")) {
        source.kind = media_acquire::SourceKind::Data;
        if (media_type.empty()) { media_type = data_media_type(value); }
    } else {
        source.kind = media_acquire::SourceKind::Path;
        if (has_scheme(value, "file:")) { value = file_uri_path(value); }
    }
    source.value = value;

    media_acquire::Policy policy;
    // Local product inputs include loopback URLs just as naturally as filesystem paths.
    policy.allow_private_network = true;
    // The prompt's media share one byte budget: each attachment may take what the earlier ones left, so an
    // over-limit batch is refused while it is read, not after all of it is held.
    if (remaining_media_bytes == 0) {
        throw std::invalid_argument("message " + std::to_string(message_index) + " content part " +
                                    std::to_string(part_index) + ": the prompt's media exceed the byte budget");
    }
    policy.max_bytes                = remaining_media_bytes;
    std::vector<std::uint8_t> bytes = media_acquire::acquire_bytes(source, policy);
    remaining_media_bytes -= bytes.size();

    OwnedMedia result;
    result.kind       = kind;
    result.media_type = std::move(media_type);
    result.source_name =
        source.kind == media_acquire::SourceKind::Data ? "inline data URI" : source.value;
    result.bytes               = std::move(bytes);
    result.image_max_long_side = max_long_side;
    return result;
}

std::vector<MessagePart> parse_content(const Json& content, std::size_t& remaining_media_bytes, std::size_t message_index,
                                       bool vision_enabled) {
    if (content.is_null()) { return {}; }
    if (content.is_string()) {
        MessagePart part;
        part.text = content.get<std::string>();
        return {std::move(part)};
    }
    if (!content.is_array() || content.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) +
                                    " content must be a string or non-empty array");
    }

    std::vector<MessagePart> result;
    result.reserve(content.size());
    for (std::size_t i = 0; i < content.size(); ++i) {
        const Json& item = content.at(i);
        if (!item.is_object()) {
            throw std::invalid_argument("message " + std::to_string(message_index) +
                                        " content parts must be objects");
        }
        const std::string where =
            "message " + std::to_string(message_index) + " content part " + std::to_string(i);
        std::string type;
        if (item.contains("type")) {
            if (!item.at("type").is_string()) {
                throw std::invalid_argument(where + " type must be a string");
            }
            type = item.at("type").get<std::string>();
        }
        // The fields present name the part's kind; an explicit type must agree with them, and a part
        // that carries the fields of two kinds (a caption beside an image) is refused, not half sent.
        const bool has_text  = item.contains("text");
        const bool has_image = item.contains("image") || item.contains("image_url");
        const bool has_video = item.contains("video") || item.contains("video_url");
        if (int(has_text) + int(has_image) + int(has_video) > 1) {
            throw std::invalid_argument(where + " mixes text, image and video fields");
        }
        enum class Kind { None, Text, Image, Video } from_fields = Kind::None, from_type = Kind::None;
        if (has_text) { from_fields = Kind::Text; }
        if (has_image) { from_fields = Kind::Image; }
        if (has_video) { from_fields = Kind::Video; }
        if (type == "text") { from_type = Kind::Text; }
        if (type == "image" || type == "image_url") { from_type = Kind::Image; }
        if (type == "video" || type == "video_url") { from_type = Kind::Video; }
        if (!type.empty() && from_type == Kind::None) {
            throw std::invalid_argument("message " + std::to_string(message_index) +
                                        " has unsupported content part type: " + type);
        }
        if (from_type != Kind::None && from_fields != Kind::None && from_type != from_fields) {
            throw std::invalid_argument(where + " has fields that do not match its type " + type);
        }
        const Kind kind = from_type != Kind::None ? from_type : from_fields;
        MessagePart part;
        if (kind == Kind::Text) {
            if (!has_text || !item.at("text").is_string()) {
                throw std::invalid_argument("text content part must contain string text");
            }
            part.text = item.at("text").get<std::string>();
        } else if (kind == Kind::Image || kind == Kind::Video) {
            if (!vision_enabled) {
                throw std::invalid_argument("Vision is disabled for this Engine");
            }
            part.kind  = MessagePartKind::Media;
            part.media = acquire_media(item, kind == Kind::Image ? MediaKind::Image : MediaKind::Video, remaining_media_bytes,
                                       message_index, i);
        } else {
            throw std::invalid_argument("message " + std::to_string(message_index) +
                                        " has unsupported content part type: " + type);
        }
        result.push_back(std::move(part));
    }
    return result;
}

std::vector<ToolCall> parse_tool_calls(const Json& value, std::size_t message_index) {
    if (!value.is_array() || value.empty()) {
        throw std::invalid_argument("message " + std::to_string(message_index) +
                                    " tool_calls must be a non-empty array");
    }
    std::vector<ToolCall> result;
    result.reserve(value.size());
    for (const Json& item : value) {
        if (!item.is_object()) { throw std::invalid_argument("tool call must be an object"); }
        const Json& function = item.contains("function") ? item.at("function") : item;
        if (!function.is_object() || !function.contains("name") ||
            !function.at("name").is_string() || !function.contains("arguments")) {
            throw std::invalid_argument("tool call must contain name and arguments");
        }
        ToolCall call;
        if (item.contains("id") && item.at("id").is_string()) {
            call.id = item.at("id").get<std::string>();
        }
        call.name             = function.at("name").get<std::string>();
        const Json& arguments = function.at("arguments");
        if (arguments.is_object()) {
            call.arguments_json = arguments.dump();
        } else if (arguments.is_string()) {
            call.arguments_json = arguments.get<std::string>();
            const Json parsed   = Json::parse(call.arguments_json, nullptr, false);
            if (parsed.is_discarded() || !parsed.is_object()) {
                throw std::invalid_argument("tool call arguments string must contain an object");
            }
        } else {
            throw std::invalid_argument("tool call arguments must be an object or JSON string");
        }
        // One id names one call: a result could not otherwise be bound to the call it answers.
        if (!call.id.empty() && std::any_of(result.begin(), result.end(),
                                            [&](const ToolCall& earlier) { return earlier.id == call.id; })) {
            throw std::invalid_argument("message " + std::to_string(message_index) + " repeats tool call id \"" +
                                        call.id + "\"");
        }
        result.push_back(std::move(call));
    }
    return result;
}

ChatMessage parse_message(const Json& item, std::size_t index, bool vision_enabled, std::size_t& remaining_media_bytes) {
    if (!item.is_object() || !item.contains("role") || !item.contains("content")) {
        throw std::invalid_argument("message " + std::to_string(index) +
                                    " must be an object containing role and content");
    }
    for (auto field = item.begin(); field != item.end(); ++field) {
        if (field.key() != "role" && field.key() != "content" &&
            field.key() != "reasoning_content" && field.key() != "tool_calls" &&
            field.key() != "tool_call_id") {
            throw std::invalid_argument("message " + std::to_string(index) +
                                        " contains unsupported field: " + field.key());
        }
    }
    if (!item.at("role").is_string()) {
        throw std::invalid_argument("message " + std::to_string(index) + " role must be a string");
    }

    ChatMessage message;
    message.role  = parse_chat_role(item.at("role").get_ref<const std::string&>());
    message.parts = parse_content(item.at("content"), remaining_media_bytes, index, vision_enabled);

    if (item.contains("reasoning_content")) {
        if (!item.at("reasoning_content").is_string()) {
            throw std::invalid_argument("reasoning_content must be a string");
        }
        message.reasoning_content = item.at("reasoning_content").get<std::string>();
    }
    if (item.contains("tool_calls")) {
        if (message.role != ChatRole::Assistant) {
            throw std::invalid_argument("only assistant messages may contain tool_calls");
        }
        message.tool_calls = parse_tool_calls(item.at("tool_calls"), index);
    }
    if (item.contains("tool_call_id")) {
        if (message.role != ChatRole::Tool || !item.at("tool_call_id").is_string()) {
            throw std::invalid_argument("tool_call_id must be a string on a tool message");
        }
        message.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    if (message.role == ChatRole::Tool && message.tool_call_id.empty()) {
        throw std::invalid_argument("message " + std::to_string(index) +
                                    " is a tool result without a tool_call_id");
    }
    if (message.parts.empty() && message.tool_calls.empty()) {
        throw std::invalid_argument("message " + std::to_string(index) + " has empty content");
    }
    return message;
}

// Each run of tool results answers the calls of the assistant message before it: every result names
// one of those calls, once. A result that names no call would read as an answer to the wrong one.
void validate_tool_results(const std::vector<ChatMessage>& messages) {
    std::size_t first = 0;                                   // of the run of results
    std::unordered_set<std::string_view> called, answered;   // of that run
    for (std::size_t index = 0; index < messages.size(); ++index) {
        if (messages[index].role != ChatRole::Tool) { continue; }
        const bool begins = index == 0 || messages[index - 1].role != ChatRole::Tool;
        if (begins) { first = index; }
        if (first == 0 || messages[first - 1].role != ChatRole::Assistant ||
            messages[first - 1].tool_calls.empty()) {
            throw std::invalid_argument("message " + std::to_string(index) +
                                        " is a tool result that does not follow an assistant message with tool_calls");
        }
        if (begins) {
            called.clear();
            answered.clear();
            for (const ToolCall& call : messages[first - 1].tool_calls) { called.insert(call.id); }
        }
        const std::string& id = messages[index].tool_call_id;
        if (!called.contains(id)) {
            throw std::invalid_argument("message " + std::to_string(index) + " answers tool_call_id \"" +
                                        id + "\", which the preceding assistant message did not call");
        }
        if (!answered.insert(id).second) {
            throw std::invalid_argument("message " + std::to_string(index) + " repeats the result of tool_call_id \"" + id + "\"");
        }
    }
}

} // namespace

PromptInput prompt_from_text(std::string text, std::optional<bool> enable_thinking) {
    if (text.empty()) { throw std::invalid_argument("--prompt text is empty"); }
    MessagePart part;
    part.text = std::move(text);
    ChatMessage message;
    message.role = ChatRole::User;
    message.parts.push_back(std::move(part));
    PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = enable_thinking;
    return input;
}

PromptInput prompt_from_messages(const std::filesystem::path& path,
                                 std::optional<bool> enable_thinking, bool vision_enabled) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("failed to open messages JSON: " + path.string()); }
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());

    // The whole file is one JSON value: a second value or trailing text is an error, not ignored.
    Json root;
    try {
        root = Json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string("failed to parse messages JSON: ") + error.what());
    }

    PromptInput input;
    input.options.enable_thinking = enable_thinking;
    if (root.is_object()) {
        if (root.contains("tools")) {
            if (!root.at("tools").is_array()) {
                throw std::invalid_argument("messages JSON tools must be an array");
            }
            for (const Json& tool : root.at("tools")) {
                input.options.tool_jsons.push_back(tool.dump());
            }
        }
        if (!root.contains("messages")) {
            throw std::invalid_argument("messages JSON object must contain messages");
        }
        root = root.at("messages");
    }
    if (!root.is_array() || root.empty()) {
        throw std::invalid_argument("messages JSON must be a non-empty array");
    }
    input.messages.reserve(root.size());
    std::size_t remaining_media_bytes = kMaximumPromptMediaBytes;
    for (std::size_t i = 0; i < root.size(); ++i) {
        input.messages.push_back(parse_message(root.at(i), i, vision_enabled, remaining_media_bytes));
    }
    validate_tool_results(input.messages);
    if (const std::string refusal = order_tool_results(input.messages); !refusal.empty()) {
        throw std::invalid_argument(refusal);
    }
    return input;
}

} // namespace infernix::product
