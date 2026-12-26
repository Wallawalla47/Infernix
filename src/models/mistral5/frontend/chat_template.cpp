#include "models/mistral5/frontend/chat_template.h"

#include "infernix/types.h"
#include "text/template_media.h"

#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Json = nlohmann::ordered_json;

std::string role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System: return "system";
    case ChatRole::Developer: return "developer";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    throw ChatEncodingError("a message has no role");
}

Json parsed(const std::string& source, const char* what) {
    Json value = text::parse_ordered_json(source, /*allow_exceptions=*/false);
    if (!value.is_object()) { throw ChatEncodingError(std::string(what) + " must be a JSON object"); }
    return value;
}

Json content_json(const ChatMessage& message) {
    const bool media = std::any_of(message.parts.begin(), message.parts.end(),
                                   [](const MessagePart& part) { return part.kind == MessagePartKind::Media; });
    if (!media) {
        std::string text;
        for (const auto& part : message.parts) { text += part.text; }
        return text;
    }
    Json items = Json::array();
    for (const auto& part : message.parts) {
        if (part.kind == MessagePartKind::Media) { items.push_back({{"type", "image"}}); }
        else { items.push_back({{"type", "text"}, {"text", part.text}}); }
    }
    return items;
}

Json message_json(const ChatMessage& message) {
    Json out{{"role", role_name(message.role)}, {"content", content_json(message)}};
    if (!message.reasoning_content.empty()) { out["reasoning_content"] = message.reasoning_content; }
    if (!message.tool_calls.empty()) {
        Json calls = Json::array();
        for (const auto& call : message.tool_calls) {
            Json arguments = text::parse_ordered_json(call.arguments_json, /*allow_exceptions=*/false);
            if (!arguments.is_object()) { arguments = call.arguments_json; }
            calls.push_back({{"id", call.id},
                             {"type", "function"},
                             {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
        }
        out["tool_calls"] = std::move(calls);
    }
    if (!message.tool_call_id.empty()) { out["tool_call_id"] = message.tool_call_id; }
    return out;
}

// A control token the template wrote, at its byte offset.
struct Control {
    std::size_t begin = 0, end = 0;
    int id = 0;
};

// Input text is literal: a spelling that touches it is text.
std::vector<Control> find_controls(const text::TemplateOutput& rendered,
                                   const std::vector<std::pair<std::string, int>>& spellings) {
    std::vector<Control> out;
    const std::string_view text = rendered.text;
    std::size_t literal = 0;
    for (std::size_t at = text.find_first_of("<["); at != std::string_view::npos;) {
        const auto found = std::find_if(spellings.begin(), spellings.end(),
                                        [&](const auto& s) { return text.substr(at).starts_with(s.first); });
        std::size_t next = at + 1;
        if (found != spellings.end()) {
            const std::size_t end = at + found->first.size();
            while (literal < rendered.literal_spans.size() && rendered.literal_spans[literal].end <= at) { ++literal; }
            if (literal == rendered.literal_spans.size() || rendered.literal_spans[literal].begin >= end) {
                out.push_back({at, end, found->second});
                next = end;
            }
        }
        at = text.find_first_of("<[", next);
    }
    return out;
}

} // namespace

ChatTemplate::ChatTemplate(const text::Tokenizer& tokenizer, const ChatTokens& tokens, std::string source)
    : tokenizer_(tokenizer), tokens_(tokens), template_(std::move(source), "chat_template.jinja") {
    const ChatTokens& t = tokens_;
    for (const int id : {t.bos, t.eos, t.inst, t.inst_end, t.tools, t.tools_end, t.tool_results, t.tool_results_end,
                         t.tool_calls, t.args, t.think, t.think_end, t.system, t.system_end, t.settings, t.settings_end,
                         t.img, t.img_break, t.img_end}) {
        controls_.emplace_back(std::string(tokenizer.decoded_token(id).bytes), id);
        if (controls_.back().first.empty() ||
            std::string_view("<[").find(controls_.back().first.front()) == std::string_view::npos) {
            throw std::invalid_argument("mistral5 chat template: a control token has no spelling");
        }
    }
    std::stable_sort(controls_.begin(), controls_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

std::vector<int> ChatTemplate::encode(const ChatRequest& request, std::vector<std::uint8_t>* generated,
                                      std::vector<ImageSpan>* images, const std::function<void()>& checkpoint) const {
    Json context;
    Json messages = Json::array();
    for (const auto& message : request.messages) { messages.push_back(message_json(message)); }
    context["messages"] = std::move(messages);
    if (!request.tool_jsons.empty()) {
        Json tools = Json::array();
        for (const auto& tool : request.tool_jsons) { tools.push_back(parsed(tool, "a tool declaration")); }
        context["tools"] = std::move(tools);
    }
    const auto spelling = [&](int id) {
        return std::find_if(controls_.begin(), controls_.end(), [&](const auto& c) { return c.second == id; })->first;
    };
    context["add_generation_prompt"]  = !request.continue_final && !request.whole_chat;
    context["continue_final_message"] = request.continue_final;
    context["reasoning_effort"]       = std::string(effort_name(request.effort));
    if (request.json_schema) { context["json_schema"] = parsed(*request.json_schema, "the response schema"); }
    context["bos_token"] = spelling(tokens_.bos);
    context["eos_token"] = spelling(tokens_.eos);

    const std::vector<std::string> control_variables{"bos_token", "eos_token"};
    const auto render = [&](const Json& input, std::span<const std::string> items = {}) {
        text::TemplateRenderOptions options;
        options.checkpoint        = checkpoint;
        options.control_variables = control_variables;
        options.items             = items;
        try {
            return template_.render(input, options);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& error) {
            throw ChatEncodingError(std::string("chat template: ") + error.what());
        }
    };
    const auto image_offsets = [&](const std::vector<Control>& controls) {
        std::vector<std::size_t> out;
        for (const auto& c : controls) {
            if (c.id == tokens_.img) { out.push_back(c.begin); }
        }
        return out;
    };
    std::vector<std::string> image_items; // two or more images: which one each placeholder was written for
    if (request.images.size() > 1) { image_items = text::media_item_pointers(context["messages"]); }
    const text::TemplateOutput rendered = render(context, image_items);
    const auto controls = find_controls(rendered, controls_);
    const auto placed = image_offsets(controls);
    if (placed.size() != request.images.size()) {
        throw ChatEncodingError("chat template rendered " + std::to_string(placed.size()) + " image placeholders for " +
                                std::to_string(request.images.size()) + " images");
    }
    if (placed.size() > 1) {
        // Placeholder k must be image k (template_media.h): not shown otherwise by this render, and shown by a render with
        // a marker before each image.
        std::vector<text::ByteSpan> written;
        for (const auto& c : controls) {
            if (c.id == tokens_.img) { written.push_back({c.begin, c.end}); }
        }
        if (text::media_shown_out_of_order(rendered, image_items.size(), written)) {
            throw ChatEncodingError(text::media_order_refusal());
        }
        Json probe = context;
        const std::size_t marked = text::mark_media_items(probe["messages"]);
        bool ordered = false;
        try {
            const auto output = render(probe);
            ordered = text::media_in_input_order(output.text, marked, image_offsets(find_controls(output, controls_)));
        } catch (const ChatEncodingError&) { /* not shown: refused below */ }
        if (!ordered) { throw ChatEncodingError(text::media_order_refusal()); }
    }

    std::vector<int> ids;
    std::vector<std::uint8_t> written;
    // The model writes what follows a request or tool result, through its </s>.
    bool reply = false;
    const auto append = [&](int id) {
        ids.push_back(id);
        written.push_back(reply);
    };
    const auto text_run = [&](std::size_t begin, std::size_t end) {
        if (begin == end) { return; }
        for (const int id : tokenizer_.encode(std::string_view(rendered.text).substr(begin, end - begin),
                                              {.parse_added_tokens = false})) {
            append(id);
        }
    };
    std::size_t at = 0, image = 0;
    for (const auto& c : controls) {
        text_run(at, c.begin);
        at = c.end;
        if (c.id == tokens_.inst || c.id == tokens_.tool_results || c.id == tokens_.system || c.id == tokens_.tools ||
            c.id == tokens_.settings) {
            reply = false;
        }
        if (c.id == tokens_.img) {
            const auto& grid = request.images[image];
            if (images != nullptr) {
                images->push_back({.source = image, .begin = ids.size(),
                                   .length = static_cast<std::size_t>(grid.rows) * (grid.cols + 1)});
            }
            for (int row = 0; row < grid.rows; ++row) {
                for (int col = 0; col < grid.cols; ++col) { append(tokens_.img); }
                append(row + 1 == grid.rows ? tokens_.img_end : tokens_.img_break);
            }
            ++image;
            continue;
        }
        append(c.id);
        if (c.id == tokens_.inst_end || c.id == tokens_.tool_results_end) { reply = true; }
        if (c.id == tokens_.eos) { reply = false; }
    }
    text_run(at, rendered.text.size());
    if (request.continue_final) {
        // A template that closes every assistant message closes the one the reply continues.
        if (!ids.empty() && ids.back() == tokens_.eos) {
            ids.pop_back();
            written.pop_back();
        }
        if (written.empty() || !written.back()) {
            throw ChatEncodingError("the chat template does not end with the assistant message to continue");
        }
    }
    if (ids.empty()) { throw ChatEncodingError("the chat template rendered nothing"); }
    if (generated != nullptr) { *generated = std::move(written); }
    return ids;
}

} // namespace infernix::models::mistral5
