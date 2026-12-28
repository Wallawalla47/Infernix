#include "models/qwen3_5/frontend/chat_template.h"

#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/prompt_layout.h"
#include "text/json_input.h"
#include "text/template_media.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iterator>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

// A history tool call's arguments as the template reads them: an object, whose members it renders
// as the call's parameters (empty arguments are none). A client's string that is not one fails the
// request as invalid input (HTTP 400 invalid_prompt) rather than escaping as a parse or template
// error (NInfer #446); the model's own calls are always objects. The parsed value is converted
// recursively, so one nested past the body's bound is refused before the parse rather than
// overflowing the stack (the serve parsers refuse it first; candidates WF-01).
Json history_arguments(const ToolCall& call) {
    if (call.arguments_json.empty()) return Json::object();
    const std::string subject = "the arguments of history tool call '" + call.name + "'";
    if (text::json_text_nesting(call.arguments_json) > text::kMaxJsonNesting) {
        throw std::invalid_argument(subject + " nest arrays or objects deeper than " +
                                    std::to_string(text::kMaxJsonNesting) + " levels");
    }
    text::ParsedJsonNumbers parsed;
    try {
        // A number whose spelling a double or an int64 cannot keep (a 20-digit ID, a 30-digit decimal) is rendered as it is
        // written, not as another value: the model wrote some of them itself, and its next prompt then repeats its tokens.
        parsed = text::parse_json_numbers(call.arguments_json, /*spelled=*/true);
    } catch (const Json::exception&) {
        // The SAX parse reports its error as the base exception, without the byte: the ordinary parse names it.
        try {
            [[maybe_unused]] const auto unused = text::parse_ordered_json(call.arguments_json); // GCC ignores a (void) cast here
        } catch (const Json::parse_error& error) {
            throw std::invalid_argument(subject + " are not valid JSON (byte " + std::to_string(error.byte) + ")");
        } catch (const Json::exception&) {
            throw std::invalid_argument(subject + " hold a number past the range of a double; send it as a string");
        }
        throw std::invalid_argument(subject + " are not valid JSON");
    }
    if (!parsed.value.is_object()) throw std::invalid_argument(subject + " are not a JSON object");
    return std::move(parsed.value);
}

struct ContentSource {
    std::uint32_t tag = 0;
    std::vector<std::size_t> part_ends;
    std::vector<std::uint32_t> part_tags;
    std::vector<std::optional<std::size_t>> part_media;
    std::uint32_t reasoning_tag = 0;
};

// Thinking efforts in ascending order; bit i of an accepted-effort mask stands for entry i.
constexpr std::array<std::string_view, 6> kThinkingEfforts = {"minimal", "low",   "medium",
                                                             "high",    "xhigh", "max"};
// The mask's next bit: the template renders reasoning_effort 'none' (with thinking off).
constexpr std::uint8_t kNoneEffortAccepted = 1U << kThinkingEfforts.size();

// Templates accept different effort sets (the official Qwen3.8 template only low, medium and
// xhigh), while clients send the standard values. A rejected effort becomes the nearest accepted
// one, and a tie rounds up so the request thinks at least as much as it asked: high and max
// become xhigh there. A template that accepts none keeps the request's value and its error.
std::string_view accepted_effort(std::string_view requested, std::uint8_t accepted) {
    const auto found = std::find(kThinkingEfforts.begin(), kThinkingEfforts.end(), requested);
    if (found == kThinkingEfforts.end() || accepted == 0) return requested;
    const auto index = static_cast<std::size_t>(found - kThinkingEfforts.begin());
    const auto has   = [&](std::size_t i) { return ((accepted >> i) & 1U) != 0; };
    if (has(index)) return requested;
    for (std::size_t distance = 1; distance < kThinkingEfforts.size(); ++distance) {
        if (index + distance < kThinkingEfforts.size() && has(index + distance))
            return kThinkingEfforts[index + distance];
        if (index >= distance && has(index - distance)) return kThinkingEfforts[index - distance];
    }
    return requested;
}

std::uint8_t probe_accepted_efforts(const text::JinjaTemplate& compiled,
                                    const Json& special_tokens) {
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    // An effort counts as accepted only if the template renders it with and without tool declarations: a custom template
    // may enforce its effort constraints inside its tool branch (DR-648).
    const Json tools = Json::array({Json{{"type", "function"},
                                         {"function", {{"name", "probe_tool"}, {"description", ""},
                                                      {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}}});
    const auto renders  = [&](std::optional<std::string_view> effort, bool thinking = true) {
        for (const bool with_tools : {false, true}) {
            Json context               = Json::object();
            context["enable_thinking"] = thinking;
            if (effort) context["reasoning_effort"] = *effort;
            context["continue_final_message"] = false;
            context["messages"]               = Json::array({Json{{"role", "user"}, {"content", "probe"}}});
            context["add_generation_prompt"]  = true;
            if (with_tools) context["tools"] = tools;
            context.update(special_tokens);
            try {
                (void)compiled.render(context, execution);
            } catch (const std::exception&) {
                return false;
            }
        }
        return true;
    };
    constexpr std::uint8_t kAll = (kNoneEffortAccepted << 1U) - 1U;
    // A template that cannot render the probe at all says nothing about its efforts.
    if (!renders(std::nullopt)) return kAll;
    std::uint8_t accepted = 0;
    for (std::size_t i = 0; i < kThinkingEfforts.size(); ++i) {
        if (renders(kThinkingEfforts[i])) accepted |= static_cast<std::uint8_t>(1U << i);
    }
    // The protocol's 'none' beside thinking off: Qwen4's template raises on it (its efforts are xhigh, high, low and
    // off) and reads thinking off from enable_thinking alone.
    if (renders("none", false)) accepted |= kNoneEffortAccepted;
    return accepted;
}

// Which instruction positions the template renders, measured the same way the thinking efforts
// above are: render the position, and treat a raise as "this template cannot do that". A template
// that cannot render the plain probe says nothing about its roles, so every position stays
// supported and the request keeps failing loudly instead of being rewritten.
ChatTemplateRoleSupport probe_role_support(const text::JinjaTemplate& compiled,
                                           const Json& special_tokens) {
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    // Every message carries its own marker, and a role counts as rendered only when its content reaches the output: a
    // template that skips a role without raising does not support it (DR-890).
    const auto conversation = [](std::initializer_list<std::string_view> roles) {
        Json messages = Json::array();
        for (const std::string_view role : roles) {
            messages.push_back(Json{{"role", std::string(role)}, {"content", "probe-" + std::to_string(messages.size())}});
        }
        return messages;
    };
    const auto renders = [&](const Json& messages) {
        Json context               = Json::object();
        context["enable_thinking"] = true;
        context["continue_final_message"] = false;
        context["messages"]               = messages;
        context["add_generation_prompt"]  = true;
        context.update(special_tokens);
        try {
            const std::string text = compiled.render(context, execution).text;
            for (const Json& message : messages) {
                if (text.find(message.at("content").get<std::string>()) == std::string::npos) { return false; }
            }
            return true;
        } catch (const std::exception&) {
            return false;
        }
    };
    ChatTemplateRoleSupport support;
    if (!renders(conversation({"user"}))) return support;
    support.leading_system    = renders(conversation({"system", "user"}));
    support.late_system       = renders(conversation({"user", "assistant", "system"}));
    support.late_developer    = renders(conversation({"user", "assistant", "developer"}));
    support.leading_developer = renders(conversation({"developer", "user"}));
    return support;
}

// How the template frames a turn's reasoning (ReasoningFormat), read from the last assistant turn of a conversation
// it renders with reasoning and an answer, where every template keeps the reasoning: the open between the turn's
// header and the reasoning, and the close between the reasoning and the answer. A template that cannot render the
// probe, or frames the reasoning in a way ReasoningFormat::read does not take, keeps the default framing.
ReasoningFormat probe_reasoning_format(const text::JinjaTemplate& compiled, const Json& special_tokens) {
    constexpr std::string_view kReasoning = "reasoning probe";
    constexpr std::string_view kAnswer    = "answer probe";
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    Json context                      = Json::object();
    context["enable_thinking"]        = true;
    context["continue_final_message"] = false;
    context["add_generation_prompt"]  = false;
    context["messages"]               = Json::array(
        {Json{{"role", "user"}, {"content", "probe"}},
                       Json{{"role", "assistant"}, {"content", std::string(kAnswer)}, {"reasoning_content", std::string(kReasoning)}}});
    context.update(special_tokens);
    std::string text;
    try {
        text = compiled.render(context, execution).text;
    } catch (const std::exception&) {
        return {};
    }
    const std::size_t reasoning = text.find(kReasoning);
    const std::size_t answer    = text.find(kAnswer);
    if (reasoning == std::string::npos || answer == std::string::npos || answer < reasoning + kReasoning.size() ||
        text.find(kReasoning, reasoning + 1) != std::string::npos) {
        return {};
    }
    const std::size_t open = text.rfind(kReasoningOpenMarker, reasoning);
    if (open == std::string::npos) return {};
    const std::size_t reasoning_end = reasoning + kReasoning.size();
    const std::optional<ReasoningFormat> format = ReasoningFormat::read(
        std::string_view(text).substr(open, reasoning - open),
        std::string_view(text).substr(reasoning_end, answer - reasoning_end));
    return format ? *format : ReasoningFormat{};
}

// Whether the template joins an assistant turn's consecutive tool calls directly (Qwen4's) rather than with a `\n`
// (Qwen3.5's, Qwen3.6's and Qwen3.8's), read from a turn it renders with two calls. A template that cannot render the
// probe, or puts anything else between them, keeps the `\n`.
bool probe_calls_joined(const text::JinjaTemplate& compiled, const Json& special_tokens) {
    constexpr std::string_view kOpen  = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    const auto call = [](std::string_view id, std::string_view name) {
        return Json{{"id", std::string(id)},
                    {"type", "function"},
                    {"function", {{"name", std::string(name)}, {"arguments", Json::object()}}}};
    };
    Json context                      = Json::object();
    context["enable_thinking"]        = true;
    context["continue_final_message"] = false;
    context["add_generation_prompt"]  = false;
    // The calls are framed for a request that declares tools, the only one the constrained call grammar serves: a template
    // may join calls differently with and without them (DR-961).
    const auto declaration = [](std::string_view name) {
        return Json{{"type", "function"},
                    {"function",
                     {{"name", std::string(name)},
                      {"description", ""},
                      {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}};
    };
    context["tools"] = Json::array({declaration("first_probe"), declaration("second_probe")});
    context["messages"]               = Json::array(
        {Json{{"role", "user"}, {"content", "probe"}},
                       Json{{"role", "assistant"},
                            {"content", ""},
                            {"tool_calls", Json::array({call("probe-1", "first_probe"), call("probe-2", "second_probe")})}}});
    context.update(special_tokens);
    std::string text;
    try {
        text = compiled.render(context, execution).text;
    } catch (const std::exception&) {
        return false;
    }
    // The calls come after any tool declaration in the text, so the last mention is the first call's.
    const std::size_t first = text.rfind("first_probe");
    if (first == std::string::npos) return false;
    const std::size_t close = text.find(kClose, first);
    if (close == std::string::npos) return false;
    const std::size_t join = close + kClose.size();
    return text.compare(join, kOpen.size(), kOpen) == 0 && text.find("second_probe", join) != std::string::npos;
}

void merge_option(Json& context, std::string_view key, const Json& value) {
    const std::string name(key);
    if (context.contains(name) && !context[name].is_null() && context[name] != value) {
        throw std::invalid_argument("conflicting chat template parameter: " + name);
    }
    context[name] = value;
}

Json template_parameters(const ChatRenderOptions& options, const Json& special_tokens,
                         std::uint8_t accepted_efforts) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : text::parse_ordered_json(options.chat_template_kwargs_json);
    if (!context.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    if (context.contains("reasoning_effort") && context.at("reasoning_effort").is_number()) {
        throw std::invalid_argument("this model takes a reasoning_effort by name, not as a number");
    }
    for (const auto& item : context.items()) {
        const auto& key = item.key();
        if (key == "messages" || key == "tools" || key == "add_generation_prompt" ||
            key == "continue_final_message" || key == "bos_token" || key == "eos_token" ||
            key == "pad_token" || key == "unk_token" || key == "sep_token" || key == "cls_token" ||
            key == "mask_token" || key == "additional_special_tokens" ||
            special_tokens.contains(key)) {
            throw std::invalid_argument("chat_template_kwargs cannot override " + key);
        }
    }
    for (const char* name :
         {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
        if (context.contains(name) && context[name].is_null()) context.erase(name);
    }
    if (options.enable_thinking) merge_option(context, "enable_thinking", *options.enable_thinking);
    if (options.preserve_thinking)
        merge_option(context, "preserve_thinking", *options.preserve_thinking);
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        merge_option(context, "reasoning_effort", name);
    }
    if (options.add_vision_id) merge_option(context, "add_vision_id", true);
    for (const char* name : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
        if (context.contains(name) && !context[name].is_boolean()) {
            throw std::invalid_argument(std::string(name) + " must be a boolean");
        }
    }
    if (context.contains("reasoning_effort")) {
        const auto& effort = context["reasoning_effort"];
        if (!effort.is_string() ||
            (effort != "none" && effort != "minimal" && effort != "low" && effort != "medium" &&
             effort != "high" && effort != "xhigh" && effort != "max")) {
            throw std::invalid_argument("invalid reasoning_effort template parameter");
        }
        const bool thinking = effort != "none";
        if (context.contains("enable_thinking") && context["enable_thinking"] != thinking) {
            throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
        }
        // The protocol's 'none' is an explicit disable. Other efforts retain template defaults and
        // render as the nearest effort the template accepts.
        if (!thinking) {
            context["enable_thinking"] = false;
            // A template that rejects 'none' (Qwen4's) reads thinking off from enable_thinking alone.
            if ((accepted_efforts & kNoneEffortAccepted) == 0) { context.erase("reasoning_effort"); }
        } else {
            const std::string requested = effort.get<std::string>();
            context["reasoning_effort"] = accepted_effort(requested, accepted_efforts);
        }
    }
    context.update(special_tokens);
    return context;
}

// `from`: where the last region was found; the regions come in the messages' order, so the next one lies there or behind it. No two
// messages hold the same bytes: where the search begins does not matter to its result.
std::optional<std::size_t> containing_message(const PromptLayout& layout, text::ByteSpan region, std::size_t& from) {
    const std::size_t count = layout.messages.size();
    for (std::size_t step = 0; step < count; ++step) {
        const std::size_t i = (from + step) % count;
        const auto& message = layout.messages[i];
        if (region.begin >= message.content_begin && region.end <= message.content_end) {
            from = i;
            return i;
        }
    }
    return std::nullopt;
}

// Equal text alone does not prove equal control-token interpretation.
bool same_prefix(const text::TemplateOutput& lhs, const text::TemplateOutput& rhs,
                 std::size_t size) {
    if (lhs.text.size() < size || rhs.text.size() < size ||
        std::string_view(lhs.text).substr(0, size) != std::string_view(rhs.text).substr(0, size))
        return false;
    for (std::size_t i = 0;; ++i) {
        const bool left  = i < lhs.literal_spans.size() && lhs.literal_spans[i].begin < size;
        const bool right = i < rhs.literal_spans.size() && rhs.literal_spans[i].begin < size;
        if (!left || !right) return left == right;
        const auto a = lhs.literal_spans[i];
        const auto b = rhs.literal_spans[i];
        if (a.begin != b.begin || std::min(a.end, size) != std::min(b.end, size)) return false;
    }
}

// One boundary probe's edit of the request's own template context, undone when the probe ends: the
// probe renders the first messages only, or one message more, without the generation prompt. The
// edit moves the cut messages out and back, so a probe never copies the conversation.
class ProbeContext {
public:
    explicit ProbeContext(Json& context)
        : context_(context),
          add_generation_prompt_(std::exchange(context["add_generation_prompt"], false)),
          messages_(context["messages"].get_ref<Json::array_t&>()) {}
    ProbeContext(const ProbeContext&)            = delete;
    ProbeContext& operator=(const ProbeContext&) = delete;

    // Restoring needs no allocation: the message list keeps its capacity.
    ~ProbeContext() {
        if (appended_) messages_.pop_back();
        for (auto& message : cut_) messages_.push_back(std::move(message));
        context_["add_generation_prompt"] = std::move(add_generation_prompt_);
    }

    void keep(std::size_t count) {
        const auto first = messages_.begin() + static_cast<std::ptrdiff_t>(count);
        cut_.assign(std::make_move_iterator(first), std::make_move_iterator(messages_.end()));
        messages_.erase(first, messages_.end());
    }

    void append(Json message) {
        messages_.push_back(std::move(message));
        appended_ = true;
    }

    const Json& context() const noexcept { return context_; }

private:
    Json& context_;
    Json add_generation_prompt_;
    Json::array_t& messages_;
    std::vector<Json> cut_;
    bool appended_ = false;
};

bool real_user(const ChatMessage& message) {
    if (message.role != ChatRole::User) return false;
    if (message.has_media()) return true;
    std::string content;
    for (const auto& part : message.parts) content += part.text;
    const auto bytes = text::unicode_internal::trim_utf8(
        content, true, true, text::unicode_internal::is_whitespace, "message content");
    const auto body = std::string_view(content).substr(bytes.begin, bytes.end - bytes.begin);
    return !(body.starts_with("<tool_response>") && body.ends_with("</tool_response>"));
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    return std::any_of(parts.begin(), parts.end(),
                       [](const ChatPart& part) { return part.kind != ChatPartKind::Text; });
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source, std::string source_name,
                                                   Json special_tokens) {
    CompiledChatTemplate result(text::JinjaTemplate(std::string(source), std::move(source_name)),
                                std::move(special_tokens));
    result.accepted_efforts_ = probe_accepted_efforts(result.compiled_, result.special_tokens_);
    result.role_support_     = probe_role_support(result.compiled_, result.special_tokens_);
    result.reasoning_format_ = probe_reasoning_format(result.compiled_, result.special_tokens_);
    result.calls_joined_     = probe_calls_joined(result.compiled_, result.special_tokens_);
    return result;
}

std::size_t lower_unsupported_instruction_roles(ChatTemplateRoleSupport support,
                                                std::vector<ChatMessage>& messages) {
    std::size_t lowered = 0;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatRole role = messages[i].role;
        if (i == 0) {
            // The first message is the conversation's prefix-cache anchor, so it is only ever
            // rewritten when the template cannot render that role there at all. A leading
            // developer turn takes the System role, which is where the same instructions sit on a
            // template without a developer branch. On a template that renders no leading System
            // turn either, the turn takes the User role every template renders.
            if (role == ChatRole::Developer && !support.leading_developer) {
                messages[i].role = support.leading_system ? ChatRole::System : ChatRole::User;
                ++lowered;
            }
        } else if (role == ChatRole::Developer && !support.late_developer) {
            messages[i].role = ChatRole::User;
            ++lowered;
        } else if (role == ChatRole::System && support.lowers_late_system()) {
            // A template that refuses System at every position is stating its own rule about
            // instructions, and the request fails as that template asks instead of being rewritten
            // around it. Only the checkpoint guard's positional rule is worked around here.
            messages[i].role = ChatRole::User;
            ++lowered;
        }
    }
    return lowered;
}

std::optional<bool> CompiledChatTemplate::open_turn_retained(const Json& context, std::span<const ChatMessage> tail) const {
    // The shape of a message is what the family's templates tell apart in it: whether a string is empty, blank or neither,
    // whether the content carries reasoning markers or is a wrapped tool result, how many calls it makes and which roles
    // stand beside it. What lies between two messages of one shape, the second included, adds nothing where each of its shapes
    // stands elsewhere too, and without it every message has the neighbours it had: a long tool loop comes down to one round.
    const auto blankness = [](std::string_view text) {
        std::size_t at = 0;
        while (at < text.size()) {
            const auto cp = text::unicode_internal::utf8_codepoint_at(text, at, "message content");
            if (!text::unicode_internal::is_whitespace(cp.value)) return '2';
            at += cp.length;
        }
        return text.empty() ? '0' : '1';
    };
    constexpr std::array<std::string_view, 3> kText{"", "\n", "x"};
    struct Kept {
        std::size_t index = 0;
        std::string shape;
        bool opens = false, closes = false;
    };
    std::vector<Kept> kept;
    std::unordered_map<std::string, int> count; // of a shape among the kept
    for (std::size_t i = 0; i < tail.size(); ++i) {
        const ChatMessage& message = tail[i];
        if (message.has_media()) return std::nullopt;
        std::string joined;
        if (message.parts.size() > 1) {
            for (const auto& part : message.parts) joined += part.text;
        }
        const std::string_view content = message.parts.size() == 1 ? std::string_view(message.parts.front().text) : std::string_view(joined);
        // What a template reads as the content's reasoning (up to the first closing marker) and as its answer (behind the last).
        const std::size_t closed      = content.rfind("</think>");
        const bool closes             = closed != std::string_view::npos;
        const std::string_view before = content.substr(0, content.find("</think>"));
        const std::size_t opened      = before.rfind("<think>");
        const bool opens              = opened != std::string_view::npos;
        const std::string_view thought = closes ? before.substr(opens ? opened + std::string_view("<think>").size() : 0) : std::string_view{};
        const std::string_view answer  = closes ? content.substr(closed + std::string_view("</think>").size()) : content;
        std::string shape;
        shape += static_cast<char>('a' + static_cast<int>(message.role));
        shape += blankness(answer);
        shape += blankness(message.reasoning_content);
        shape += blankness(thought);
        shape += static_cast<char>('0' + (opens ? 1 : 0) + (closes ? 2 : 0));
        shape += static_cast<char>('0' + std::min<std::size_t>(message.tool_calls.size(), 2));
        shape += i == 0 ? '-' : static_cast<char>('a' + static_cast<int>(tail[i - 1].role));
        shape += i + 1 == tail.size() ? '-' : static_cast<char>('a' + static_cast<int>(tail[i + 1].role));
        kept.push_back({i, shape, opens, closes});
        if (++count[shape] < 2) continue;
        std::size_t from = kept.size() - 1; // behind the last one of the shape
        while (kept[from - 1].shape != shape) --from;
        std::unordered_map<std::string_view, int> inside;
        bool repeated = true;
        for (std::size_t k = from; k < kept.size(); ++k) repeated = repeated && ++inside[kept[k].shape] < count[kept[k].shape];
        if (!repeated) continue;
        for (std::size_t k = from; k < kept.size(); ++k) --count[kept[k].shape];
        kept.resize(from);
    }
    std::string key;
    Json conversation = Json::array({Json{{"role", "user"}, {"content", "x"}}});
    for (const auto& [index, shape, opens, closes] : kept) {
        const ChatMessage& message = tail[index];
        key += shape;
        Json value{{"role", role_name(message.role)}};
        // A user message of the tail is a wrapped tool result: a real user turn would be the query, before the tail.
        value["content"] = message.role == ChatRole::User
                               ? std::string("<tool_response>x</tool_response>")
                               : std::string(opens ? "<think>\n" : "") +
                                     (closes ? std::string(kText[static_cast<std::size_t>(shape[3] - '0')]) + "\n</think>\n\n" : "") +
                                     std::string(kText[static_cast<std::size_t>(shape[1] - '0')]);
        if (!message.reasoning_content.empty()) value["reasoning_content"] = kText[static_cast<std::size_t>(shape[2] - '0')];
        for (std::size_t c = 0; c < std::min<std::size_t>(message.tool_calls.size(), 2); ++c) {
            value["tool_calls"].push_back(Json{{"id", "call"}, {"type", "function"}, {"function", {{"name", "x"}, {"arguments", {{"x", "x"}}}}}});
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = "call";
        conversation.push_back(std::move(value));
    }
    const bool tools = context.contains("tools");
    Json small = Json::object();
    for (const auto& item : context.items()) {
        if (item.key() != "messages" && item.key() != "tools") small[item.key()] = item.value();
    }
    key += tools ? "|t" : "|";
    key += small.dump();
    {
        const std::lock_guard lock(turns_->mutex);
        if (const auto it = turns_->retained.find(key); it != turns_->retained.end()) return it->second;
    }
    if (tools) {
        small["tools"] = Json::array({Json{{"type", "function"},
                                           {"function", {{"name", "x"}, {"description", ""},
                                                        {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}}});
    }
    small["messages"]              = std::move(conversation);
    small["add_generation_prompt"] = false;
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    std::optional<bool> retained;
    try {
        const auto now = compiled_.render(small, execution);
        small["messages"].push_back({{"role", "user"}, {"content", ""}});
        try {
            retained = same_prefix(compiled_.render(small, execution), now, now.text.size());
        } catch (const std::invalid_argument&) {
            retained = false; // as the whole conversation's probe would find
        }
    } catch (const std::invalid_argument&) { /* asked of the request's own conversation */
    }
    constexpr std::size_t kRemembered = 256;
    const std::lock_guard lock(turns_->mutex);
    if (turns_->retained.size() >= kRemembered) turns_->retained.clear();
    turns_->retained.emplace(std::move(key), retained);
    return retained;
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          ChatRenderOptions options,
                                          const PreparationControl& control) const {
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");
    check_preparation_control(control, "chat template");
    const bool continuation =
        options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    // The next-turn prefill's prompt (hybrid-prefix-cache-spec §7.9): the finished reply rendered
    // as history before the next turn. Text only: media would take the Vision path.
    const bool history_only = options.continuation == PromptContinuationMode::NextTurnHistory;
    if (history_only && (messages.back().role != ChatRole::Assistant ||
                         std::any_of(messages.begin(), messages.end(),
                                     [](const ChatMessage& message) { return message.has_media(); }))) {
        throw std::invalid_argument(
            "next-turn history requires text messages ending with an assistant reply");
    }
    Json context = template_parameters(options, special_tokens_, accepted_efforts_);
    if (continuation) {
        const auto& final = messages.back();
        // A final assistant turn may carry reasoning or tool calls: an agent client hands back the
        // turn the output limit cut, and either part can be present. Thinking cannot be continued,
        // because the template places the content inside an ambiguous reasoning opener, and media
        // has no continuation position at all.
        // The family's templates take an absent enable_thinking as enabled (serve resolves it concretely).
        if (final.role != ChatRole::Assistant || final.has_media() ||
            context.value("enable_thinking", true)) {
            throw std::invalid_argument("assistant continuation requires a final assistant message "
                                        "without media and with thinking disabled");
        }
        // A structured call is a completed one, and the template renders it after the content the continuation
        // resumes from, where the prefix ends: it would vanish from the prompt (DR-689). A completed call in a
        // continuation prefix is refused, as one written in the content is.
        if (!final.tool_calls.empty()) {
            throw std::invalid_argument("assistant continuation cannot continue a final assistant message "
                                        "that has completed tool calls");
        }
    }
    context["continue_final_message"] = continuation;
    context["messages"]               = Json::array();
    context["add_generation_prompt"]  = !continuation && !history_only && options.add_generation_prompt;
    std::vector<text::TemplateInputRegion> regions;
    std::uint32_t next_tag = 1;
    const auto tag         = [&](std::string pointer) {
        const auto id = next_tag++;
        regions.push_back({std::move(pointer), id});
        return id;
    };
    std::vector<ContentSource> sources(messages.size());
    std::vector<Modality> media;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        if (instruction(message.role) &&
            (message.has_media() || !message.reasoning_content.empty() ||
             !message.tool_calls.empty() || !message.tool_call_id.empty())) {
            throw std::invalid_argument("system and developer messages may contain only text");
        }
        Json value{{"role", role_name(message.role)}};
        const auto pointer = "/messages/" + std::to_string(i);
        auto& origin       = sources[i];
        if (!message.has_media()) {
            std::string content;
            for (const auto& part : message.parts) {
                content += part.text;
                origin.part_ends.push_back(content.size());
            }
            value["content"] = std::move(content);
            origin.tag       = tag(pointer + "/content");
        } else {
            value["content"] = Json::array();
            for (std::size_t j = 0; j < message.parts.size(); ++j) {
                const auto& part = message.parts[j];
                const auto item  = pointer + "/content/" + std::to_string(j);
                if (part.kind == ChatPartKind::Text) {
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    origin.part_tags.push_back(tag(item + "/text"));
                    origin.part_media.push_back(std::nullopt);
                } else {
                    const bool image = part.kind == ChatPartKind::Image;
                    value["content"].push_back({{"type", image ? "image" : "video"}});
                    origin.part_media.push_back(media.size());
                    media.push_back(image ? Modality::Image : Modality::Video);
                    origin.part_tags.push_back(0);
                }
            }
        }
        if (!message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            origin.reasoning_tag       = tag(pointer + "/reasoning_content");
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (const auto& call : message.tool_calls) {
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function", {{"name", call.name}, {"arguments", history_arguments(call)}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
    }
    if (history_only) {
        // The next request's first message, rendered only to place the reply in history as that
        // request will: a tool result when the reply calls tools (the reply stays after the last
        // user turn), else a user turn (a template that keeps reasoning only after the last user
        // turn drops the tail's reasoning, as that request will). Cut at its opener below.
        const ChatMessage& reply = messages.back();
        Json probe{{"role", reply.tool_calls.empty() ? "user" : "tool"}, {"content", ""}};
        if (!reply.tool_calls.empty()) probe["tool_call_id"] = reply.tool_calls.front().id;
        context["messages"].push_back(std::move(probe));
    }
    std::vector<std::uint32_t> tool_tags;
    if (!options.tool_jsons.empty()) {
        context["tools"] = Json::array();
        for (std::size_t i = 0; i < options.tool_jsons.size(); ++i) {
            context["tools"].push_back(text::parse_ordered_json(options.tool_jsons[i]));
            tool_tags.push_back(tag("/tools/" + std::to_string(i)));
        }
    }
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    text::TemplateRenderOptions execution{
        .checkpoint        = [&] { check_preparation_control(control, "chat template"); },
        .regions           = regions,
        .control_variables = control_variables};
    // Two or more items of one modality bind to placeholders by position: the template must be shown to render them in
    // the request's order (text/template_media.h, RX-1057). One render more, only for such requests.
    const bool by_position = std::count(media.begin(), media.end(), Modality::Image) > 1 ||
                             std::count(media.begin(), media.end(), Modality::Video) > 1;
    std::vector<std::string> media_items;
    if (by_position) media_items = text::media_item_pointers(context["messages"]);
    execution.items = media_items;
    auto output     = compiled_.render(context, execution);
    execution.items = {}; // the boundary probes below track nothing
    auto layout     = inspect_prompt_layout(output, media, reasoning_format_);
    if (by_position) {
        std::vector<text::ByteSpan> written;
        for (const auto& placeholder : layout.media_placeholders) written.push_back(placeholder.bytes);
        if (text::media_shown_out_of_order(output, media_items.size(), written)) {
            throw std::invalid_argument(text::media_order_refusal());
        }
        Json probe = context;
        const std::size_t marked = text::mark_media_items(probe["messages"]);
        bool ordered             = false;
        try {
            text::TemplateRenderOptions plain;
            plain.checkpoint     = execution.checkpoint;
            const auto rendered  = compiled_.render(probe, plain);
            const auto placed    = inspect_prompt_layout(rendered, media, reasoning_format_);
            std::vector<std::size_t> offsets;
            for (const auto& placeholder : placed.media_placeholders) offsets.push_back(placeholder.bytes.begin);
            ordered = text::media_in_input_order(rendered.text, marked, offsets);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception&) { /* unprovable: refused below */
        }
        if (!ordered) throw std::invalid_argument(text::media_order_refusal());
    }
    const auto truncate = [&](std::size_t size) {
        output.text.resize(size);
        std::erase_if(output.regions,
                      [&](const auto& region) { return region.begin > output.text.size(); });
        for (auto& region : output.regions) region.end = std::min(region.end, output.text.size());
        std::erase_if(output.literal_spans,
                      [&](auto span) { return span.begin >= output.text.size(); });
        if (!output.literal_spans.empty())
            output.literal_spans.back().end =
                std::min(output.literal_spans.back().end, output.text.size());
        layout = inspect_prompt_layout(output, media, reasoning_format_);
    };
    std::string continuation_content;
    if (continuation) {
        const auto content = unique_output_region(output, sources.back().tag);
        if (!content || layout.messages.empty())
            throw std::invalid_argument(
                "chat template does not expose the final assistant content for continuation");
        const auto& final = layout.messages.back();
        if (final.role != ChatRole::Assistant || content->begin < final.content_begin ||
            content->end > final.content_end) {
            throw std::invalid_argument(
                "chat template cannot continue the final assistant content unambiguously");
        }
        continuation_content = output.text.substr(content->begin, content->end - content->begin);
        truncate(content->end);
        // A template that does not know continue_final_message trims the message (those of the first Qwen3.8-27B files, and Qwen's own). The white space it took
        // off the end is text to go on from too: without it the model writes a line's indentation once more.
        std::string given;
        for (const auto& part : messages.back().parts) { given += part.text; }
        const std::size_t kept = given.find_last_not_of(" \t\n\r\f\v") + 1;
        if (kept < given.size() && std::string_view(given).substr(0, kept).ends_with(continuation_content)) {
            const std::string_view tail = std::string_view(given).substr(kept);
            const std::size_t end       = output.text.size();
            output.text += tail;
            for (auto& region : output.regions) {
                if (region.tag == sources.back().tag && region.end == end) { region.end = output.text.size(); }
            }
            if (!output.literal_spans.empty() && output.literal_spans.back().end == end) { output.literal_spans.back().end = output.text.size(); }
            continuation_content += tail;
            layout = inspect_prompt_layout(output, media, reasoning_format_);
        }
    }
    // Next-turn history: the reply's block must end exactly where the next turn's begins. The prompt
    // keeps that block's <|im_start|>, a control token whatever role the next request opens with, so
    // the pass's last state (one token before its end, where the opener tap lands) is a frontier the
    // next request can resume from.
    std::optional<std::size_t> history_end;
    if (history_only) {
        constexpr std::string_view open = "<|im_start|>";
        if (layout.messages.size() < 2) {
            throw std::invalid_argument("chat template does not render a turn after the reply");
        }
        const auto& next  = layout.messages.back();
        const auto& reply = layout.messages[layout.messages.size() - 2];
        if (reply.role != ChatRole::Assistant || !reply.closed || reply.end != next.begin ||
            output.text.compare(next.begin, open.size(), open) != 0) {
            throw std::invalid_argument(
                "chat template does not close the reply where the next turn begins");
        }
        history_end = next.begin;
        truncate(next.begin + open.size());
    }
    RenderedChat result;
    result.continuation_content         = std::move(continuation_content);
    result.starts_in_reasoning          = layout.starts_in_reasoning;
    result.media_placeholders           = layout.media_placeholders;
    result.rewrite_execution_boundaries = layout.execution_boundaries;
    result.message_boundaries.resize(messages.size() + 1);
    result.cache_boundaries.resize(options.cache_markers.size());

    // Only requested/structural boundaries need proof, independent of history length.
    const bool prompted = options.add_generation_prompt && !continuation && !history_only; // `output` ends in a generation prompt
    std::map<std::size_t, std::optional<std::size_t>> prefix_cache;
    auto prefix = [&](std::size_t count) -> std::optional<std::size_t> {
        if (count > messages.size()) return std::nullopt;
        if (const auto it = prefix_cache.find(count); it != prefix_cache.end()) return it->second;
        std::optional<std::size_t> boundary;
        if (count == messages.size() && prompted && compiled_.final_condition() == "add_generation_prompt") {
            boundary = output.before_last_statement; // the whole history without its generation prompt, already rendered
        } else {
            ProbeContext probe(context);
            probe.keep(count);
            try {
                const auto rendered = compiled_.render(probe.context(), execution);
                if (same_prefix(output, rendered, rendered.text.size()))
                    boundary = rendered.text.size();
            } catch (const RequestError&) {
                throw;
            } catch (const std::invalid_argument&) { /* This subset has no independent serialization. */
            }
        }
        prefix_cache.emplace(count, boundary);
        result.message_boundaries[count] = boundary;
        return boundary;
    };
    // Associate actual input regions with complete ChatML blocks. Several tool results may
    // share one user block; their individual closing tags provide the intermediate boundaries.
    std::vector<std::optional<std::size_t>> message_blocks(messages.size());
    std::vector<std::optional<text::ByteSpan>> content_regions(messages.size());
    std::vector<std::size_t> block_users(layout.messages.size());
    std::size_t last_block = 0;
    std::vector<std::optional<text::ByteSpan>> extents(next_tag); // each input's output, from its first byte to its last
    for (const auto& region : output.regions) {
        auto& extent = extents.at(region.tag);
        if (!extent) {
            extent = text::ByteSpan{region.begin, region.end};
        } else {
            extent->begin = std::min(extent->begin, region.begin);
            extent->end   = std::max(extent->end, region.end);
        }
    }
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& origin = sources[i];
        std::optional<text::ByteSpan> extent;
        const auto include = [&](text::ByteSpan bytes) {
            if (!extent)
                extent = bytes;
            else {
                extent->begin = std::min(extent->begin, bytes.begin);
                extent->end   = std::max(extent->end, bytes.end);
            }
        };
        const auto include_input = [&](std::uint32_t input) { // tag 0: no such input
            if (extents[input]) include(*extents[input]);
        };
        include_input(origin.tag);
        include_input(origin.reasoning_tag);
        for (const auto part : origin.part_tags) include_input(part);
        for (const auto index : origin.part_media) {
            if (index) include(layout.media_placeholders[*index].bytes);
        }
        content_regions[i] = extent;
        if (extent) message_blocks[i] = containing_message(layout, *extent, last_block);
        if (message_blocks[i]) ++block_users[*message_blocks[i]];
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (!message_blocks[i]) continue;
        const auto& block = layout.messages[*message_blocks[i]];
        if (block.closed && block_users[*message_blocks[i]] == 1)
            result.message_boundaries[i + 1] = block.end;
        if (messages[i].role == ChatRole::Tool && content_regions[i]) {
            constexpr std::string_view close = "\n</tool_response>";
            const auto pos                   = output.text.find(close, content_regions[i]->end);
            if (pos != std::string::npos && pos + close.size() <= block.content_end) {
                const auto end = pos + close.size();
                const bool sourced =
                    text::overlaps(output.literal_spans, content_regions[i]->end, end);
                if (!sourced)
                    result.message_boundaries[i + 1] =
                        end == block.content_end && block.closed ? block.end : end;
            }
        }
    }
    if (instruction(messages.front().role) && !result.message_boundaries[1]) (void)prefix(1);

    const auto generation_begin = continuation
                                      ? std::optional<std::size_t>(layout.messages.back().begin)
                                  : options.add_generation_prompt && !history_only ? prefix(messages.size())
                                                                                : std::nullopt;
    if (history_only)
        result.message_boundaries.back() = *history_end;
    else if (!options.add_generation_prompt && !continuation)
        result.message_boundaries.back() = output.text.size();
    std::optional<std::size_t> first_tail_assistant, query_message;
    if (!continuation && !history_only) {
        for (std::size_t i = messages.size(); i > 0; --i) {
            if (real_user(messages[i - 1])) {
                query_message = i - 1;
                break;
            }
            // Imported history may begin with a tool result after its user turn was removed.
            if (!query_message && messages[i - 1].role == ChatRole::Tool) query_message = i - 1;
        }
        if (query_message && message_blocks[*query_message]) {
            for (std::size_t j = *message_blocks[*query_message] + 1; j < layout.messages.size();
                 ++j) {
                if (layout.messages[j].role == ChatRole::Assistant) {
                    first_tail_assistant = j;
                    break;
                }
            }
        }
    }
    // Select a recovery point from the template's observed serialization. A single ordinary
    // next-turn probe distinguishes retained history from a rewritten open turn, including
    // templates whose defaults or aliases differ from the typed request hint. This only chooses
    // the checkpoint to retain: subsequent requests still require exact token/state identity.
    bool retain_open_turn = context.value("preserve_thinking", false);
    std::optional<bool> known;
    if (first_tail_assistant && layout.messages[*first_tail_assistant].closed && real_user(messages[*query_message]) &&
        (generation_begin || !options.add_generation_prompt)) {
        known = open_turn_retained(context, std::span(messages).subspan(*query_message + 1));
    }
    if (known) {
        retain_open_turn = *known;
    } else if (first_tail_assistant && layout.messages[*first_tail_assistant].closed) {
        ProbeContext probe(context);
        probe.append({{"role", "user"}, {"content", ""}});
        auto probe_options    = execution;
        probe_options.regions = {};
        try {
            const auto next_turn     = compiled_.render(probe.context(), probe_options);
            const auto history_bytes = generation_begin.value_or(output.text.size());
            retain_open_turn         = same_prefix(next_turn, output, history_bytes);
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument&) {
            retain_open_turn = false;
        }
    }
    if (generation_begin && *generation_begin > 0) {
        result.rewrite_checkpoint = RewriteCheckpointByteSpec{
            .kind   = continuation || retain_open_turn ? RewriteCheckpointKind::ResponseReplay
                                                       : RewriteCheckpointKind::TurnClosure,
            .offset = *generation_begin,
            .recovery_offset = *generation_begin};
    }
    if (!continuation && !retain_open_turn && first_tail_assistant) {
        const auto begin = layout.messages[*first_tail_assistant].begin;
        if (begin > 0)
            result.rewrite_checkpoint =
                RewriteCheckpointByteSpec{.kind            = RewriteCheckpointKind::TurnClosure,
                                          .offset          = begin,
                                          .recovery_offset = begin};
    }
    // The history's end is where the next request departs from this prompt: its exact opener tap.
    if (history_only)
        result.rewrite_checkpoint = RewriteCheckpointByteSpec{.kind = RewriteCheckpointKind::TurnClosure,
                                                              .offset          = *history_end,
                                                              .recovery_offset = *history_end};
    const auto part_boundary = [&](std::size_t message,
                                   std::size_t part) -> std::optional<std::size_t> {
        const auto& origin = sources[message];
        if (part < origin.part_ends.size())
            return source_boundary(output, origin.tag, origin.part_ends[part]);
        if (part < origin.part_tags.size()) {
            if (origin.part_tags[part]) {
                if (const auto region = unique_output_region(output, origin.part_tags[part]))
                    return region->end;
            } else if (origin.part_media[part]) {
                return layout.media_placeholders[*origin.part_media[part]].bytes.end +
                       std::string_view("<|vision_end|>").size();
            }
        }
        return std::nullopt;
    };
    if (result.rewrite_checkpoint) {
        auto& checkpoint = *result.rewrite_checkpoint;
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& message = messages[i];
            if ((message.role != ChatRole::User && !instruction(message.role)) ||
                message.parts.empty() || !message_blocks[i]) {
                continue;
            }
            const auto block_index = *message_blocks[i];
            const auto& block      = layout.messages[block_index];
            if (!block.closed || block_users[block_index] != 1 || block.end != checkpoint.offset) {
                continue;
            }
            const auto content_end = part_boundary(i, message.parts.size() - 1U);
            if (content_end && *content_end > block.content_begin &&
                *content_end == block.content_end &&
                !text::overlaps(output.literal_spans, *content_end, block.end)) {
                checkpoint.recovery_offset = *content_end;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < options.cache_markers.size(); ++i) {
        const auto& marker = options.cache_markers[i];
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count < result.message_boundaries.size()) {
                auto& boundary = result.message_boundaries[marker.after_message_count];
                if (!boundary) boundary = prefix(marker.after_message_count);
                result.cache_boundaries[i] = boundary;
                const bool automatic =
                    has_shared_candidate_evidence(
                        marker.evidence, SharedCandidateEvidence::DefaultAutomatic |
                                             SharedCandidateEvidence::RequestedAutomatic) &&
                    !has_shared_candidate_evidence(marker.evidence,
                                                   SharedCandidateEvidence::ExplicitBoundary);
                if (!boundary && automatic && marker.after_message_count) {
                    // Some templates have no independently serializable message closing.
                    // An automatic hint can still retain the proven content prefix.
                    const auto message = marker.after_message_count - 1U;
                    if (!messages[message].parts.empty())
                        result.cache_boundaries[i] =
                            part_boundary(message, messages[message].parts.size() - 1U);
                }
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (instruction(messages.front().role))
                result.cache_boundaries[i] =
                    source_boundary(output, sources.front().tag, marker.leading_instruction_bytes);
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_tool_count && marker.after_tool_count <= tool_tags.size()) {
                if (const auto region =
                        unique_output_region(output, tool_tags[marker.after_tool_count - 1]))
                    result.cache_boundaries[i] = region->end;
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count && marker.after_message_count <= sources.size() &&
                marker.after_message_part_count) {
                result.cache_boundaries[i] = part_boundary(marker.after_message_count - 1U,
                                                           marker.after_message_part_count - 1U);
            }
            break;
        }
    }
    // Where each earlier reply's generated ids began (RenderedChat::reply_starts). The generation prompt is
    // this request's opener (`<|im_start|>assistant\n<think>\n` with thinking on); a past reply that begins
    // with it continued from the opener's last byte. A history that switched thinking modes records only
    // the turns whose opener still matches.
    if (generation_begin && !continuation && !history_only) {
        const std::string_view opener = std::string_view(output.text).substr(*generation_begin);
        for (const MessageLayout& block : layout.messages) {
            if (opener.empty() || block.role != ChatRole::Assistant || !block.closed ||
                block.end > *generation_begin || block.begin + opener.size() >= block.end ||
                output.text.compare(block.begin, opener.size(), opener) != 0) {
                continue;
            }
            result.reply_starts.push_back(block.begin + opener.size());
        }
    }
    result.text          = std::move(output.text);
    result.literal_spans = std::move(output.literal_spans);
    return result;
}

} // namespace infernix::models::qwen3_5::frontend
