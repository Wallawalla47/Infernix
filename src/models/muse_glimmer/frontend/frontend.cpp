#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/frontend/constraints.h"
#include "models/muse_glimmer/vision/media_preparation.h"
#include "models/muse_glimmer/vision/media_tokens.h"
#include "models/muse_glimmer/vision/video_codec.h"

#include "models/digest.h"
#include "models/media_cache.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/speculative/ngram_listings.h"
#include "models/tool_drafts.h"
#include "models/output_text.h"
#include "text/jinja.h"
#include "text/json_input.h"
#include "text/template_media.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

constexpr SamplingPreset kPreset{.temperature = 1.0F, .top_k = 64, .top_p = 0.95F};
constexpr ModelSamplingDefaults kSampling{.thinking = kPreset, .non_thinking = kPreset, .full_vocabulary = true};

[[noreturn]] void unsupported(std::string_view what) {
    throw std::invalid_argument("Muse Glimmer text frontend does not yet support " + std::string(what));
}

// A cancelled or expired request stops at the next stage boundary with its own error kind, as in every frontend.
void checkpoint(const PreparationControl& control) { check_preparation_control(control, "prompt preparation"); }

// `spelled`: numbers no int64 or double holds keep their digits (text::parse_json_numbers), for the chat template alone.
Json object(std::string_view source, std::string_view context, bool spelled = false) {
    if (!text::json_object_text(source)) { throw std::invalid_argument(std::string(context) + " must be a JSON object"); }
    try {
        return text::parse_json_numbers(source, spelled).value;
    } catch (const Json::exception&) {
        throw std::invalid_argument(std::string(context) + " must hold no number past the range of a double; send it as a string");
    }
}

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System: return "system";
    case ChatRole::Developer: return "developer";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    throw std::invalid_argument("unknown Muse Glimmer chat role");
}

// The template's effort for one the client may name: the nearest it takes (docs/serving.md; it raises for any other). It always
// reasons, so no reasoning is its lowest effort, as enable_thinking false is.
std::string template_effort(std::string_view effort) {
    if (effort == "none" || effort == "minimal") { return "low"; }
    if (effort == "max") { return "xhigh"; }
    if (effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh") {
        throw std::invalid_argument("Muse supports low, medium, high, xhigh reasoning effort");
    }
    return std::string(effort);
}

// JSON as the template's tojson writes it: a space after each comma and colon.
std::string spaced_json(const Json& value) {
    if (!value.is_structured() || value.empty()) { return value.dump(); }
    std::string out;
    for (const auto& [key, item] : value.items()) {
        out += out.empty() ? "" : ", ";
        if (value.is_object()) { out += Json(key).dump() + ": "; }
        out += spaced_json(item);
    }
    return value.is_object() ? "{" + out + "}" : "[" + out + "]";
}

// The declarations a message loads (MessagePartKind::LoadedTools), a line each as the template's own tool section writes one
// (fn_line). That section stands in the system turn alone, so tools that arrive later are declared in the message that brings them.
std::string loaded_tools(const MessagePart& part) {
    std::string out = "These functions are now also available, in JSONSchema format:";
    for (const std::string& raw : part.tool_jsons) {
        const Json tool = object(raw, "Muse Glimmer tool declaration");
        const Json& fn  = tool.contains("function") ? tool["function"] : tool;
        const auto given = [&](const char* key, Json otherwise) {
            const auto at = fn.find(key);
            return at == fn.end() || at->is_null() ? std::move(otherwise) : *at;
        };
        Json line{{"name", given("name", "")}, {"description", given("description", "")}, {"parameters", given("parameters", Json::object())}};
        Json& parameters = line["parameters"];
        if (parameters.is_object() && parameters.empty()) { parameters = {{"type", "object"}, {"properties", Json::object()}}; }
        if (parameters.is_object() && !parameters.contains("additionalProperties")) { parameters["additionalProperties"] = false; }
        out += "\n" + spaced_json(line);
    }
    return out;
}

bool valid_date(std::string_view value) {
    if (value.size() != 10 || value[4] != '-' || value[7] != '-') { return false; }
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (i != 4 && i != 7 && (value[i] < '0' || value[i] > '9')) { return false; }
    }
    const auto pair = [&](std::size_t i) { return (value[i] - '0') * 10 + value[i + 1] - '0'; };
    const auto year = (value[0] - '0') * 1000 + (value[1] - '0') * 100 + pair(2);
    return std::chrono::year_month_day{std::chrono::year(year), std::chrono::month(unsigned(pair(5))),
                                       std::chrono::day(unsigned(pair(8)))}.ok();
}

// Where a message's parts go in the template's variables.
struct MessageSource {
    std::size_t rendered = 0;       // its index there: tool results follow their calls' order
    bool typed           = false;   // a list of parts, or one string
    std::vector<std::size_t> ends;  // of a string: where each part ends
    std::vector<std::optional<std::size_t>> media; // of a list: the prompt's media item a part is
};

struct Document {
    Json context;
    std::vector<MessageSource> sources; // by input message
    std::shared_ptr<ToolDeclarations> declarations = std::make_shared<ToolDeclarations>();
};

Json tool_definition(std::string_view raw, bool deferred) {
    auto tool = object(raw, "Muse Glimmer tool declaration");
    const std::string type = tool.value("type", std::string("function"));
    if (type != "function" && type != "namespace") {
        unsupported("non-function and non-namespace tools");
    }
    if (deferred) { tool["defer_loading"] = true; }
    return tool;
}

// `withdrawn`: the callable names this declaration no longer offers.
void register_tool(ToolDeclarations& out, const Json& entry, std::size_t index, std::span<const std::string> withdrawn = {},
                   std::string_view prefix = {}) {
    const std::string type = entry.value("type", std::string("function"));
    if (type == "namespace") {
        const auto ns = entry.value("name", std::string{});
        if (ns.empty() || !entry.contains("tools") || !entry["tools"].is_array() || !prefix.empty()) {
            throw std::invalid_argument("invalid Muse Glimmer tool namespace");
        }
        for (const auto& fn : entry["tools"]) { register_tool(out, fn, index, withdrawn, ns + "."); }
        return;
    }
    if (type != "function") { unsupported("nested non-function tools"); }
    const auto& fn = entry.contains("function") ? entry["function"] : entry;
    const auto short_name = fn.value("name", std::string{});
    if (short_name.empty() || short_name.find_first_of(" \t\r\n<>&\"") != short_name.npos) {
        throw std::invalid_argument("invalid Muse Glimmer tool name");
    }
    const auto name = std::string(prefix) + short_name;
    if (std::ranges::find(withdrawn, name) != withdrawn.end()) { return; }
    // A null member is an absent one: the API takes such tools and passes the client's own object on.
    const auto schema = fn.contains("parameters") && !fn["parameters"].is_null() ? fn["parameters"].dump() : std::string{};
    if (!out.schemas.emplace(name, schema).second) {
        throw std::invalid_argument("duplicate Muse Glimmer callable tool " + name);
    }
    if (!schema.empty()) { out.required.emplace(name, required_properties(fn["parameters"])); }
    const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
    out.tools.push_back({name, schema, strict, index});
}

// `answered`: the call a tool result answers, null for one whose call the conversation no longer holds. `reasoning`: a reply shows its own.
Json rendered_message(const ChatMessage& message, bool reasoning, const ToolCall* answered,
                      std::vector<const OwnedMedia*>* media, MessageSource& source) {
    const bool typed = media && std::any_of(message.parts.begin(), message.parts.end(),
        [](const MessagePart& part) { return part.kind == MessagePartKind::Media; });
    std::string content;
    Json typed_content;
    source.typed = typed;
    if (typed) { typed_content = Json::array(); }
    for (const auto& part : message.parts) {
        if (part.kind == MessagePartKind::Media) {
            if (!typed) {
                throw RequestError(RequestErrorKind::InvalidMedia, "Muse Glimmer: image and video input needs --vision");
            }
            if (message.role != ChatRole::User && message.role != ChatRole::Tool) {
                throw RequestError(RequestErrorKind::InvalidMedia, "Muse Glimmer takes media in user and tool messages");
            }
            std::string_view type;
            switch (part.media.kind) {
            case MediaKind::Image: type = "image"; break;
            case MediaKind::Video: type = "video"; break;
            default: unsupported("unknown media kind");
            }
            source.media.push_back(media->size());
            media->push_back(&part.media);
            typed_content.push_back({{"type", type}});
            continue;
        }
        std::string loaded;
        if (part.kind == MessagePartKind::LoadedTools) {
            loaded = (typed ? !typed_content.empty() : !content.empty()) ? "\n\n" : ""; // apart from what the message already says
            loaded += loaded_tools(part);
        }
        const std::string& text = part.kind == MessagePartKind::LoadedTools ? loaded : part.text;
        if (typed) {
            typed_content.push_back({{"type", "text"}, {"text", text}});
            source.media.emplace_back();
        } else {
            content += text;
            source.ends.push_back(content.size());
        }
    }
    Json out{{"role", role_name(message.role)}, {"content", typed ? std::move(typed_content) : Json(std::move(content))}};
    if (message.role == ChatRole::Assistant && reasoning && !message.reasoning_content.empty()) {
        out["reasoning_content"] = message.reasoning_content;
    }
    if (!message.tool_calls.empty()) {
        if (message.role != ChatRole::Assistant) { throw std::invalid_argument("Muse tool calls require assistant role"); }
        out["tool_calls"] = Json::array();
        for (const auto& call : message.tool_calls) {
            // Empty arguments are a call without parameters.
            out["tool_calls"].push_back({{"id", call.id},
                {"function", {{"name", call.name},
                              {"arguments", call.arguments_json.empty() ? Json::object() : object(call.arguments_json, "Muse ATEM arguments", /*spelled=*/true)}}}});
        }
    }
    if (message.role == ChatRole::Tool) {
        out["tool_call_id"] = message.tool_call_id;
        if (answered != nullptr) {
            out["name"] = answered->name;
        } else if (message.tool_call_id.empty()) { // else the template names the result by its id
            out["name"] = "tool";
        }
    }
    return out;
}

Document context(const PromptInput& input, bool add_generation, std::vector<const OwnedMedia*>* media = nullptr) {
    const auto& opts = input.options;
    const bool continued = opts.continuation == PromptContinuationMode::ContinueFinalAssistant;
    if (opts.open_answer && opts.continuation != PromptContinuationMode::NewAssistantTurn) {
        throw std::invalid_argument("an open answer needs a new assistant turn");
    }
    if (continued) {
        const auto* last = input.messages.empty() ? nullptr : &input.messages.back();
        if (last == nullptr || last->role != ChatRole::Assistant || !last->tool_calls.empty() ||
                std::none_of(last->parts.begin(), last->parts.end(), [](const MessagePart& p) { return !p.text.empty(); })) {
            throw std::invalid_argument("a continued assistant message must be the last one and hold answer text alone");
        }
    }
    if (opts.add_vision_id || opts.declared_parameter_names) { // loop_passes: ignored without a loop adapter, as on every model
        unsupported("media ids or declared tool parameter names");
    }
    Document doc;
    Json variables = opts.chat_template_kwargs_json.empty() ? Json::object() :
        object(opts.chat_template_kwargs_json, "Muse chat_template_kwargs");
    for (const auto& [key, value] : variables.items()) {
        if (key != "current_date" && key != "reasoning_effort" && key != "deferred_render_mode" &&
                key != "response_format") { unsupported("template variable " + key); }
        if (key == "current_date" && (!value.is_string() || !valid_date(value.get_ref<const std::string&>()))) {
            throw std::invalid_argument("Muse current_date must be a valid YYYY-MM-DD");
        }
        if (key == "deferred_render_mode" &&
                (value != "tool_name_and_description" && value != "tool_name_only")) {
            throw std::invalid_argument("invalid Muse deferred_render_mode");
        }
        if (key == "response_format" && !value.is_object()) {
            throw std::invalid_argument("Muse response_format must be an object");
        }
    }
    if (opts.reasoning_effort) {
        variables["reasoning_effort"] = reasoning_effort_name(*opts.reasoning_effort);
    } else if (opts.enable_thinking == false && !variables.contains("reasoning_effort")) {
        variables["reasoning_effort"] = "none";
    }
    if (variables.contains("reasoning_effort")) {
        auto& effort = variables["reasoning_effort"];
        if (effort.is_number()) { throw std::invalid_argument("this model takes a reasoning_effort by name, not as a number"); }
        effort       = template_effort(effort.is_string() ? effort.get<std::string>() : std::string());
    }
    variables["bos_token"] = "<|begin_of_text|>";
    variables["add_generation_prompt"] = add_generation && opts.continuation == PromptContinuationMode::NewAssistantTurn;
    variables["tools"] = Json::array();
    doc.declarations->allow_undeclared = opts.open_tool_names;
    // A tool the conversation withdrew or redefined (PromptOptions::withdrawn_tool_names) stays listed as it was first seen,
    // so the prompt's beginning does not change, and is not callable. Its newer definition, when there is one, is among the
    // deferred declarations: callable, and shown by the message that carries it, not by the tool section.
    const auto redefines = [&](const Json& tool) {
        const auto& fn = tool.contains("function") ? tool["function"] : tool;
        return fn.is_object() && std::ranges::find(opts.withdrawn_tool_names, fn.value("name", std::string{})) != opts.withdrawn_tool_names.end();
    };
    std::size_t declaration = 0;
    for (const bool deferred : {false, true}) {
        const auto& defs = deferred ? opts.deferred_tool_jsons : opts.tool_jsons;
        for (const auto& raw : defs) {
            auto tool = tool_definition(raw, deferred);
            register_tool(*doc.declarations, tool, declaration++,
                          deferred ? std::span<const std::string>{} : std::span<const std::string>(opts.withdrawn_tool_names));
            if (!deferred || !redefines(tool)) { variables["tools"].push_back(std::move(tool)); }
        }
    }

    variables["messages"] = Json::array();
    doc.sources.resize(input.messages.size());
    // preserve_thinking false leaves out the reasoning of the turns that are over: before the last user message, or all of a next turn's
    // history whose reply calls no tool, as a user message will follow it. The template itself has no such option.
    std::size_t over = 0;
    if (opts.preserve_thinking == false) {
        const auto user = std::find_if(input.messages.rbegin(), input.messages.rend(), [](const ChatMessage& m) { return m.role == ChatRole::User; });
        const bool ends = opts.continuation == PromptContinuationMode::NextTurnHistory && !input.messages.empty() && input.messages.back().tool_calls.empty();
        over            = ends ? input.messages.size() : static_cast<std::size_t>(input.messages.rend() - user);
    }
    const auto add = [&](const ChatMessage& message, const ToolCall* answered = nullptr) {
        const auto index      = static_cast<std::size_t>(&message - input.messages.data());
        MessageSource& source = doc.sources[index];
        source.rendered       = variables["messages"].size();
        variables["messages"].push_back(rendered_message(message, index >= over, answered, media, source));
    };
    bool begun = false; // a user message or a reply came
    for (std::size_t i = 0; i < input.messages.size();) {
        const auto& msg = input.messages[i++];
        // A trimmed conversation may begin with results whose calls are gone.
        if (msg.role == ChatRole::Tool && begun) { throw std::invalid_argument("Muse tool result without a preceding call"); }
        begun = begun || msg.role == ChatRole::User || msg.role == ChatRole::Assistant;
        add(msg);
        if (msg.tool_calls.empty()) { continue; }
        if (std::ranges::any_of(msg.tool_calls, [](const ToolCall& call) { return call.name.empty(); })) {
            throw std::invalid_argument("Muse assistant calls need names");
        }
        // Each result answers the first call of its id that has none yet: calls without an id (the legacy function calls) in their order.
        std::vector<const ChatMessage*> replies(msg.tool_calls.size());
        while (i < input.messages.size() && input.messages[i].role == ChatRole::Tool) {
            const auto& tool = input.messages[i++];
            std::size_t call = 0;
            while (call < replies.size() && (replies[call] != nullptr || msg.tool_calls[call].id != tool.tool_call_id)) { ++call; }
            if (call == replies.size()) { throw std::invalid_argument("Muse tool result does not identify exactly one call in this turn"); }
            replies[call] = &tool;
        }
        for (std::size_t call = 0; call < replies.size(); ++call) {
            if (replies[call] != nullptr) { add(*replies[call], &msg.tool_calls[call]); }
        }
    }
    doc.context = std::move(variables);
    return doc;
}

constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state = (state ^ value) * 0x9e3779b97f4a7c15ULL;
    return state ^ (state >> 32);
}

// The prefix cache's key of the media through `item`: its place, its size and its patches (`patches`: their patch_key).
std::uint64_t media_key(std::uint64_t through, const PromptMedia& item, std::uint64_t patches) {
    std::uint64_t key = mix64(through == 0 ? 0x6d757365676c696dULL : through, item.positions.front());
    for (const std::uint32_t side : {item.layout.grid_t, item.layout.grid_h, item.layout.grid_w,
                                     static_cast<std::uint32_t>(item.layout.kind)}) {
        key = mix64(key, side);
    }
    return mix64(key, patches);
}

std::uint64_t patch_key(std::span<const std::uint8_t> bytes) {
    std::uint64_t key = bytes.size();
    std::size_t i     = 0;
    for (; i + 8 <= bytes.size(); i += 8) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data() + i, 8);
        key = mix64(key, word);
    }
    for (; i < bytes.size(); ++i) { key = mix64(key, bytes[i]); }
    return key;
}

constexpr std::uint64_t kTokenEdge = vision::kPatchEdge * vision::kMerge;

// A decoded size after the request's long-side cap.
MediaGeometry capped(MediaGeometry g, std::uint32_t long_side) {
    const auto longest = static_cast<std::uint32_t>(std::max(g.width, g.height));
    if (long_side == 0 || longest <= long_side) { return g; }
    const auto scaled = [&](std::int32_t v) {
        return static_cast<std::int32_t>(std::max<std::uint64_t>(1, (std::uint64_t(v) * long_side + longest / 2) / longest));
    };
    return {scaled(g.width), scaled(g.height)};
}

vision::Layout image_layout(const OwnedMedia& media, MediaGeometry g) {
    if (g.width <= 0 || g.height <= 0) { throw RequestError(RequestErrorKind::InvalidMedia, "Muse Glimmer: an empty image"); }
    if (media.image_resize_policy == ImageResizePolicy::RejectOversized &&
            std::uint64_t(g.width) * std::uint64_t(g.height) > vision::kMaxImageTokens * kTokenEdge * kTokenEdge) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "Muse Glimmer image: " + std::to_string(g.width) + " x " + std::to_string(g.height) +
                               " pixels take more than 4096 image tokens, and the request refuses downsizing");
    }
    return vision::plan(vision::Kind::Image, static_cast<std::uint32_t>(g.height), static_cast<std::uint32_t>(g.width));
}

// The decoders' and the processor's refusals, as the request's error.
template <class F>
auto media_step(F&& step) {
    try {
        return step();
    } catch (const RequestError&) {
        throw;
    } catch (const media::decode::Error& error) {
        throw RequestError(error.kind() == media::decode::ErrorKind::BudgetExceeded ? RequestErrorKind::MediaBudgetExceeded
                                                                                    : RequestErrorKind::InvalidMedia,
                           std::string("Muse Glimmer media: ") + error.what());
    } catch (const std::length_error& error) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, std::string("Muse Glimmer media: ") + error.what());
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::InvalidMedia, std::string("Muse Glimmer media: ") + error.what());
    }
}

// An image or a video, ready for a prompt: what the media cache keeps of it.
struct Processed {
    vision::Layout layout{};
    std::vector<std::uint8_t> patches;
    std::vector<TokenId> tokens; // its expansion
    MediaGeometry source;
    std::uint64_t key = 0; // patch_key
};

struct MediaTraits {
    // The encoded bytes, how they are read, and the request's long side where it shrinks an image (0: it does not).
    struct Key {
        Sha256Digest digest{};
        MediaKind kind          = MediaKind::Image;
        std::uint32_t long_side = 0;
        [[nodiscard]] bool operator==(const Key&) const noexcept = default;
    };
    struct KeyHash {
        [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
            std::uint64_t head = 0;
            std::memcpy(&head, key.digest.data(), sizeof(head));
            return static_cast<std::size_t>(mix64(head, std::uint64_t{key.long_side} << 8 | static_cast<std::uint64_t>(key.kind)));
        }
    };
    using Media = std::shared_ptr<const Processed>;
    [[nodiscard]] static std::size_t bytes(const Media& item) {
        if (!item) { throw std::logic_error("Muse Glimmer: prepared media without patches"); }
        return item->patches.size();
    }
    // A video over what the request's other media left of the budget: another request may have room for it.
    [[nodiscard]] static bool producer_error(const std::exception_ptr& error) noexcept {
        try {
            std::rethrow_exception(error);
        } catch (const RequestError& e) {
            return e.kind() == RequestErrorKind::MediaBudgetExceeded;
        } catch (...) { return false; }
    }
};
using PreparedMediaCache = MediaCache<MediaTraits>;

struct Prepared {
    vision::PreparedMedia media;
    MediaGeometry source;
};

Prepared process(const OwnedMedia& item, std::size_t patch_budget, const std::function<void()>& checkpoint) {
    const media::decode::Policy policy{.checkpoint = checkpoint};
    const vision::CpuMediaLimits limits{.max_patch_bytes = patch_budget};
    if (item.kind == MediaKind::Video) { return {vision::prepare_encoded_video(item.bytes, policy, limits), {}}; }
    auto image = media::decode::decode_image(item.bytes, policy);
    const MediaGeometry source{image.width, image.height}, size = capped(source, item.image_max_long_side);
    (void)image_layout(item, size);
    if (size != source) {
        image.rgb    = vision::resize_lanczos_rgb24(image.rgb, static_cast<std::uint32_t>(source.height),
                                                    static_cast<std::uint32_t>(source.width), static_cast<std::uint32_t>(size.height),
                                                    static_cast<std::uint32_t>(size.width), limits.resize, checkpoint);
        image.width  = size.width;
        image.height = size.height;
    }
    return {vision::prepare_rgb_image(image, limits, checkpoint), source};
}

} // namespace

struct Frontend::Impl {
    std::shared_ptr<const text::Tokenizer> tokenizer;
    text::JinjaTemplate prompt_template;
    std::uint32_t max_context;
    StopPolicy defaults{{kEos, kEndTurn}, {}, true, false};
    std::shared_ptr<const std::vector<TokenId>> thinking_close, thinking_answer;
    std::vector<TokenId> system_role, developer_role; // their headers
    std::uint32_t thinking_open_tokens = 0, reasoning_opener_tokens = 0;
    std::vector<TokenId> answer_header;
    std::vector<TokenId> reasoning_header; // PreparedPromptData::reply_header
    std::uint32_t recipient_window = 3;
    bool exact_budget;
    std::size_t grammar_cache_bytes;
    bool vision;
    std::shared_ptr<PreparedMediaCache> media_cache; // with `vision`
    bool ngram_archive;
    bool listings;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    // Built at its first use (warm_constraints builds it beside the Engine's startup).
    text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler = make_grammar_compiler(*tokenizer, defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }

    explicit Impl(const FrontendResources& source, FrontendOptions options)
        : tokenizer(std::make_shared<text::Tokenizer>(text::TokenizerResources{
              source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json,
              text::TokenizerPipeline::MuseGlimmer})),
          prompt_template(source.chat_template, "Muse Glimmer 1.5 chat_template.jinja"),
          max_context(options.max_context), exact_budget(options.exact_budget), grammar_cache_bytes(options.grammar_cache_bytes),
          vision(options.vision),
          ngram_archive(options.ngram_archive), listings(options.listings) {
        if (max_context == 0 || max_context > 1048576 || !tokenizer->has_exact_token_domain(202048)) {
            throw std::invalid_argument("Muse frontend context/token domain differs from the release");
        }
        if (vision) {
            // The most one prompt's media take, a context full of video rows: requests prepare together only while theirs fit the live
            // bytes side by side, so none waits for bytes another one preparing holds.
            constexpr std::uint64_t kTokenBytes = std::uint64_t{vision::kVideoPoolEdge * vision::kVideoPoolEdge * vision::kMerge * vision::kMerge} * vision::kPatchElements;
            media_cache = std::make_shared<PreparedMediaCache>(
                options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads,
                static_cast<std::size_t>(std::min<std::uint64_t>(max_context * kTokenBytes, options.media_live_bytes)));
        }
        const auto marker = [&](std::string_view spelling, TokenId expected) {
            const auto* tok = tokenizer->find_added_token(spelling);
            if (tok == nullptr || tok->id != expected || !tok->special) {
                throw std::invalid_argument("Muse control-token map differs from release");
            }
        };
        marker("<|begin_of_text|>", kBos); marker("<|end_of_text|>", kEos);
        marker("<|eom|>", kEndMessage); marker("<|eot|>", kEndTurn);
        marker("<|finetune_right_pad|>", 200018);
        marker("<|start|>", kMessageStart); marker("<|message|>", kMessageBody);
        if (vision) {
            marker("<|patch|>", vision::kImagePatch); marker("<|video|>", vision::kVideoPatch);
            marker("<|image_start|>", vision::kImageStart); marker("<|image_end|>", vision::kImageEnd);
            marker("<|vid_start|>", vision::kVideoStart); marker("<|vid_end|>", vision::kVideoEnd);
            marker("<|vid_frame_separator|>", vision::kVideoSeparator);
        }
        if (tokenizer->default_stop_token_ids() != defaults.token_ids) {
            throw std::invalid_argument("Muse generation stop ids differ from the release");
        }
        auto settings = object(source.generation_config_json, "Muse generation_config.json");
        if (settings.value("do_sample", false) != true || settings.value("temperature", 0.0) != 1.0 ||
                settings.value("top_k", 0) != 64 || settings.value("top_p", 0.0) != 0.95) {
            throw std::invalid_argument("Muse sampling defaults differ from the release");
        }
        const auto plain = [&](std::string_view text) { return tokenizer->encode(text, {.parse_added_tokens = false}); };
        std::vector<TokenId> next{kEndMessage, kMessageStart};
        for (const TokenId id : plain("assistant")) { next.push_back(id); }
        std::vector<TokenId> close, answer = next;
        if (!options.thinking_budget_message.empty()) { close = plain(options.thinking_budget_message); }
        close.insert(close.end(), next.begin(), next.end());
        answer_header = plain(" to=user");
        answer.insert(answer.end(), answer_header.begin(), answer_header.end());
        answer.push_back(kMessageBody);
        thinking_close       = std::make_shared<const std::vector<TokenId>>(std::move(close));
        thinking_answer      = std::make_shared<const std::vector<TokenId>>(std::move(answer));
        // The parser accepts any tokenization. A single token spelling the
        // entire recipient would let the model reopen reasoning one step sooner.
        for (int id = 0; id < static_cast<int>(tokenizer->vocab_size()); ++id) {
            if (tokenizer->is_valid_token(id) && tokenizer->decode_token_bytes(id) == " to=self") {
                recipient_window = 2;
                break;
            }
        }
        reasoning_header = plain(" to=self");
        reasoning_header.push_back(kMessageBody);
        if (reasoning_header.size() > kMostReplyHeader) { throw std::invalid_argument("Muse tokenizer splits a message header finer than the release"); }
        thinking_open_tokens = static_cast<std::uint32_t>(plain(" to=self").size()) + 1;
        reasoning_opener_tokens = static_cast<std::uint32_t>(plain("assistant to=self").size()) + 3; // and <|eom|>, <|start|>, <|message|>
        system_role          = plain("system");
        developer_role       = plain("developer");
    }

    // The bodies of a prompt's messages, by who wrote them.
    std::vector<PreparedPromptData::CopySource> copy_sources(std::span<const TokenId> ids) const {
        using Kind = runtime::speculative::NgramSourceKind;
        std::vector<PreparedPromptData::CopySource> out;
        for (std::size_t p = 0; p < ids.size(); ++p) {
            if (ids[p] != kMessageStart) { continue; }
            const std::size_t header = p + 1;
            while (++p < ids.size() && ids[p] != kMessageBody) {}
            if (p == ids.size()) { break; } // the generation opener
            const std::string role = tokenizer->decode_bytes(ids.subspan(header, p - header));
            const std::size_t begin = p + 1;
            while (p + 1 < ids.size() && ids[p + 1] != kEndMessage && ids[p + 1] != kEndTurn && ids[p + 1] != kMessageStart) { ++p; }
            if (p + 1 - begin < 4) { continue; } // shorter than any match
            const Kind kind = role.starts_with("assistant to=self") ? Kind::Reasoning
                              : role.starts_with("assistant")       ? Kind::Generated
                              : role.starts_with("user") || role.starts_with("system") || role.starts_with("developer") ? Kind::Text
                                                                                                                    : Kind::Tool;
            out.push_back({static_cast<std::uint32_t>(begin), static_cast<std::uint32_t>(p + 1), kind});
        }
        return out;
    }

    // Ends a rendered prompt inside the reply's answer: opened after the generation prompt, or the last message left open.
    void open_answer(Rendered& out, const PromptOptions& options, std::size_t most) const {
        if (options.open_answer) {
            for (const int id : tokenizer->encode(" to=user", {.parse_added_tokens = false})) { out.ids.push_back(id); }
            out.ids.push_back(kMessageBody);
            out.text += " to=user<|message|>";
        } else if (options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
            constexpr std::string_view end = "<|eot|>";
            if (out.ids.back() != kEndTurn || !out.text.ends_with(end)) {
                throw std::invalid_argument("Muse chat template does not end the continued message");
            }
            out.ids.pop_back();
            out.text.resize(out.text.size() - end.size());
        }
        if (out.ids.size() > most) {
            throw RequestError(ContextLengthDetails{.prompt_tokens = out.ids.size(), .max_context = max_context});
        }
    }

    // Where in the text the template wrote its media markers: their spellings outside the input's own text.
    std::vector<text::ByteSpan> written_markers(const text::TemplateOutput& rendered) const {
        std::vector<text::ByteSpan> out;
        for (const TokenId marker : {vision::kImagePatch, vision::kVideoPatch}) {
            const std::string spelling = tokenizer->decode_bytes(std::span(&marker, 1), {.skip_special_tokens = false});
            for (std::size_t at = rendered.text.find(spelling); at != std::string::npos; at = rendered.text.find(spelling, at + spelling.size())) {
                if (!text::overlaps(rendered.literal_spans, at, at + spelling.size())) { out.push_back({at, at + spelling.size()}); }
            }
        }
        std::ranges::sort(out, {}, &text::ByteSpan::begin);
        return out;
    }

    // Two or more items of a kind bind to the template's markers by position: refuses a template that cannot be shown to write them in the
    // items' order (text/template_media.h). One render more, for such prompts alone.
    void check_media_order(const Document& doc, const text::TemplateOutput& own, std::size_t items, const PreparationControl& control) const {
        if (text::media_shown_out_of_order(own, items, written_markers(own))) { throw std::invalid_argument(text::media_order_refusal()); }
        Json probe               = doc.context;
        const std::size_t marked = text::mark_media_items(probe["messages"]);
        bool ordered             = false;
        try {
            const auto rendered = prompt_template.render(probe, {.checkpoint = [&] { checkpoint(control); }});
            std::vector<std::size_t> offsets;
            for (const text::ByteSpan& marker : written_markers(rendered)) { offsets.push_back(marker.begin); }
            ordered = text::media_in_input_order(rendered.text, marked, offsets);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception&) {} // not shown: refused below
        if (!ordered) { throw std::invalid_argument(text::media_order_refusal()); }
    }

    // Where the template wrote each item's one marker.
    std::vector<std::size_t> media_slots(std::span<const TokenId> ids, std::span<const OwnedMedia* const> media) const {
        std::vector<std::size_t> slots;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != vision::kImagePatch && ids[i] != vision::kVideoPatch) { continue; }
            const auto kind = ids[i] == vision::kImagePatch ? MediaKind::Image : MediaKind::Video;
            if (slots.size() == media.size() || media[slots.size()]->kind != kind) {
                throw std::invalid_argument("Muse chat template emits unexpected media markers");
            }
            slots.push_back(i);
        }
        if (slots.size() != media.size()) { throw std::invalid_argument("Muse chat template is missing media markers"); }
        return slots;
    }

    // The prompt's media, in its order, each built once or taken from the cache; one that comes again takes the first one's, whether the
    // cache kept it or not. Images build side by side. A video's size is known only once it is decoded, so videos build one after the
    // other, each with what the rest leave of the live bytes: a request never waits for bytes it holds itself.
    std::vector<MediaTraits::Media> prepare_media(std::span<const OwnedMedia* const> media, const PreparationControl& control,
                                                  PromptPreparationStats& stats) const {
        const auto check = std::function<void()>([&] { checkpoint(control); });
        std::vector<MediaTraits::Key> keys;
        std::vector<std::size_t> first; // the first item that is the same: itself, unless it comes again
        std::uint64_t taken = 0; // by the images, then by the videos built so far, a repeated one once
        std::vector<std::span<const std::uint8_t>> sources;
        for (const OwnedMedia* item : media) { sources.emplace_back(item->bytes); }
        const std::vector<Sha256Digest> digests = sha256_each(sources, check);
        for (const OwnedMedia* item : media) {
            MediaTraits::Key key{.digest = digests[keys.size()], .kind = item->kind};
            std::uint64_t bytes = 0;
            if (item->kind == MediaKind::Image) {
                const auto [layout, shrunk] = image_geometry(*item, check, true);
                key.long_side               = shrunk ? item->image_max_long_side : 0;
                bytes                       = layout.packed_bytes();
            }
            first.push_back(static_cast<std::size_t>(std::ranges::find(keys, key) - keys.begin()));
            taken += first.back() == keys.size() ? bytes : 0;
            keys.push_back(key);
        }
        const std::uint64_t most = media_cache->live_capacity_bytes();
        const auto over          = [&] {
            return RequestError(RequestErrorKind::MediaBudgetExceeded,
                                "Muse Glimmer media: the prompt's images and videos take more than " + std::to_string(most >> 20U) +
                                    " MiB once processed, the server's limit (--media-live-mib)");
        };
        if (taken > most) { throw over(); }
        const MediaPreparationPermit permit = media_cache->acquire_request(control);
        // The builds read this frame and the request's media: on every exit those this request started are stopped and waited for.
        std::atomic<bool> stop{false};
        PreparationControl worker = control;
        worker.cancellation = CancellationView([&] { return stop.load(std::memory_order_relaxed) || control.cancellation.requested(); });
        std::vector<PreparedMediaCache::Pending> pending(media.size());
        struct Owned {
            const PreparedMediaCache& cache;
            std::atomic<bool>& stop;
            const std::vector<PreparedMediaCache::Pending>& pending;
            ~Owned() {
                stop.store(true, std::memory_order_relaxed);
                for (const auto& item : pending) { cache.settle(item); }
            }
        } const owned{*media_cache, stop, pending};
        const auto begin = [&](std::size_t i) {
            const std::size_t budget = static_cast<std::size_t>(media[i]->kind == MediaKind::Image ? most : most - taken);
            pending[i] = media_cache->begin_prepare(keys[i], worker, [this, &worker, item = media[i], budget] {
                return build(*item, budget, worker);
            });
        };
        MediaCacheRequestStats cached;
        std::vector<MediaTraits::Media> out(media.size());
        const auto finish = [&](std::size_t i) { // after the items before it
            if (first[i] != i && !out[i]) {
                out[i] = out[first[i]];
                ++cached.hits;
                cached.reused_patch_bytes += out[i]->patches.size();
            }
            while (!out[i]) {
                try {
                    out[i] = media_cache->await(pending[i], control, cached);
                } catch (const MediaFlightAbandoned&) { begin(i); } // the request it waited on gave up: built here
            }
        };
        for (std::size_t i = 0; i < media.size(); ++i) {
            if (media[i]->kind == MediaKind::Image && first[i] == i) { begin(i); }
        }
        for (std::size_t i = 0; i < media.size(); ++i) {
            if (media[i]->kind == MediaKind::Image || first[i] != i) { continue; }
            begin(i);
            finish(i);
            taken += out[i]->patches.size();
            if (taken > most) { throw over(); } // one the cache held
        }
        for (std::size_t i = 0; i < media.size(); ++i) { finish(i); }
        stats.media_cache_hits              = cached.hits;
        stats.media_cache_misses            = cached.misses;
        stats.media_singleflight_waits      = cached.singleflight_waits;
        stats.built_patch_bytes             = cached.built_patch_bytes;
        stats.reused_patch_bytes            = cached.reused_patch_bytes;
        stats.media_preprocess_work_seconds = cached.build_seconds;
        return out;
    }

    // On a worker thread of the cache.
    MediaTraits::Media build(const OwnedMedia& item, std::size_t budget, const PreparationControl& control) const {
        const auto check = std::function<void()>([&] { checkpoint(control); });
        return media_step([&]() -> MediaTraits::Media {
            Prepared done = process(item, budget, check);
            auto out      = media_cache->allocate<Processed>(done.media.patches.size(), control, [] { return std::make_unique<Processed>(); });
            out->layout   = done.media.layout;
            out->patches  = std::move(done.media.patches);
            out->tokens   = tokenizer->encode(done.media.expansion, {.parse_added_tokens = true});
            out->source   = done.source != MediaGeometry{} ? done.source
                                                           : MediaGeometry{static_cast<std::int32_t>(out->layout.target_width),
                                                                           static_cast<std::int32_t>(out->layout.target_height)};
            out->key      = patch_key(out->patches);
            return out;
        });
    }

    // Processes the prompt's media and expands its markers, moving `marks` with them.
    void expand(PreparedPromptData& data, std::span<const OwnedMedia* const> media, std::span<std::optional<std::size_t>> marks,
                const PreparationControl& control) const {
        const auto started = Clock::now();
        const auto slots   = media_slots(data.token_ids, media);
        const auto check   = std::function<void()>([&] { checkpoint(control); });
        // The images' sizes first: an overlong prompt fails before any pixel is resized.
        std::uint64_t length = data.token_ids.size();
        for (const OwnedMedia* item : media) {
            if (item->kind == MediaKind::Image) { length += 1 + image_geometry(*item, check, true).layout.projected_tokens(); }
        }
        if (length > max_context) {
            throw RequestError(ContextLengthDetails{.prompt_tokens = length, .max_context = max_context, .exact = false});
        }
        const std::vector<MediaTraits::Media> built = prepare_media(media, control, data.stats);
        std::vector<vision::MediaTokenSlot> placed;
        auto items = std::make_shared<std::vector<PromptMedia>>();
        for (std::size_t i = 0; i < media.size(); ++i) {
            const Processed& done = *built[i];
            data.stats.media_bytes += media[i]->bytes.size();
            data.stats.raw_patches += done.layout.patch_rows();
            data.stats.vision_tokens += done.layout.projected_tokens();
            data.stats.patch_bytes += done.patches.size();
            items->push_back({.layout = done.layout, .patches = {built[i], &done.patches}, .source = done.source});
            placed.push_back({slots[i], done.layout, done.tokens});
        }
        for (auto& mark : marks) {
            for (std::size_t i = slots.size(); mark && i-- > 0;) { // from the last one, whose marker every earlier one's tokens leave in place
                if (slots[i] < *mark) { *mark += built[i]->tokens.size() - 1; }
            }
        }
        auto joined = vision::associate_media_tokens(data.token_ids, placed, max_context);
        for (const auto& row : joined.projected) { (*items)[row.input_media].positions.push_back(row.token_position); }
        data.token_ids = std::move(joined.ids);
        // Each full block's key holds every item begun before the block's end.
        data.block_extras.resize(data.token_ids.size() / runtime::prefix_cache::kBlockTokens);
        std::uint64_t through = 0;
        for (std::size_t i = 0; i < items->size(); ++i) {
            const PromptMedia& item = (*items)[i];
            data.media_keys.push_back(through = media_key(through, item, built[i]->key));
            data.media_exclusions.push_back(
                runtime::prefix_cache::media_exclusion(item.positions.front(), item.positions.back() + 1));
        }
        std::size_t next = 0;
        for (std::size_t block = 0; block < data.block_extras.size(); ++block) {
            while (next < items->size() &&
                   (*items)[next].positions.front() < (block + 1) * runtime::prefix_cache::kBlockTokens) {
                ++next;
            }
            data.block_extras[block] = next == 0 ? 0 : data.media_keys[next - 1];
        }
        data.media                          = std::move(items);
        data.stats.media_items              = media.size();
        data.stats.media_preprocess_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    }

    // `shrunk`: by the request's long side, before the processor's own resize. `decoded`: the picture is decoded next or was before, so its
    // header is enough.
    struct ImageGeometry {
        vision::Layout layout;
        bool shrunk = false;
    };
    ImageGeometry image_geometry(const OwnedMedia& item, const std::function<void()>& check, bool decoded = false) const {
        return media_step([&]() -> ImageGeometry {
            const media::decode::Policy policy{.checkpoint = check};
            const auto info = decoded ? media::decode::size_before_decode(item.bytes, policy) : media::decode::inspect_image(item.bytes, policy);
            const MediaGeometry source{info.width, info.height}, size = capped(source, item.image_max_long_side);
            return {image_layout(item, size), size != source};
        });
    }

    // Where in the rendered text each of the client's cache markers lies. A marker after tools or at a message's end is found among the
    // tokens (prepare); here one inside a message, whose text the template may have changed: then it has no place.
    struct Mark {
        std::uint32_t tag = 0;                 // of the message's string or part
        std::optional<std::size_t> offset;     // in that string; none: its end
        std::optional<std::size_t> media_item; // instead: behind this item's marker
    };
    static std::vector<std::optional<Mark>> place_markers(const Document& doc, std::span<const PromptCacheMarker> markers,
                                                          std::vector<text::TemplateInputRegion>& regions) {
        std::vector<std::optional<Mark>> marks(markers.size());
        for (std::size_t i = 0; i < markers.size(); ++i) {
            const auto& marker = markers[i];
            const bool leading = marker.location == PromptCacheMarkerLocation::LeadingInstructionBoundary;
            if (!leading && marker.location != PromptCacheMarkerLocation::MessagePartBoundary) { continue; }
            const std::size_t message = leading ? 0 : std::size_t{marker.after_message_count} - 1, part = std::size_t{marker.after_message_part_count} - 1;
            if (message >= doc.sources.size()) { continue; }
            const MessageSource& source = doc.sources[message];
            Mark mark{.tag = static_cast<std::uint32_t>(i) + 1};
            std::string pointer = "/messages/" + std::to_string(source.rendered) + "/content";
            if (source.typed) {
                if (leading || part >= source.media.size()) { continue; }
                mark.media_item = source.media[part];
                pointer += "/" + std::to_string(part) + "/text";
            } else {
                if (!leading && part >= source.ends.size()) { continue; }
                mark.offset = leading ? std::size_t{marker.leading_instruction_bytes} : source.ends[part];
            }
            if (!mark.media_item) { regions.push_back({std::move(pointer), mark.tag}); }
            marks[i] = mark;
        }
        return marks;
    }

    // `most`: the longest prompt taken.
    Rendered render(const Document& doc, const PreparationControl& control, std::size_t most, std::span<const PromptCacheMarker> markers = {}) const {
        static const std::array<std::string, 1> controls{"bos_token"};
        checkpoint(control);
        std::vector<text::TemplateInputRegion> regions;
        const auto marks = place_markers(doc, markers, regions);
        std::vector<std::string> items = text::media_item_pointers(doc.context["messages"]);
        const auto images = static_cast<std::size_t>(std::ranges::count_if(items, [&](const std::string& item) { return doc.context.at(Json::json_pointer(item))["type"] == "image"; }));
        if (images < 2 && items.size() - images < 2) { items.clear(); } // each is told by its kind
        text::TemplateRenderOptions render_options{
            .checkpoint = [&] { checkpoint(control); }, .regions = regions, .control_variables = controls, .items = items};
        auto out = prompt_template.render(doc.context, render_options);
        if (!items.empty()) { check_media_order(doc, out, items.size(), control); }
        std::vector<std::size_t> bytes, of; // the marks with a place in the text, and which they are
        for (std::size_t i = 0; i < marks.size(); ++i) {
            if (!marks[i] || marks[i]->media_item) { continue; }
            std::optional<std::size_t> at = marks[i]->offset ? text::source_boundary(out, marks[i]->tag, *marks[i]->offset) : std::nullopt;
            if (const auto region = text::unique_output_region(out, marks[i]->tag); !at && region && !marks[i]->offset) { at = region->end; }
            if (at) { bytes.push_back(*at), of.push_back(i); }
        }
        // The template writes the BOS. The generic BPE never invokes tokenizer.json's postprocessor.
        auto encoded = tokenizer->encode_with_boundaries(out.text, bytes, {.max_tokens = most + 1}, out.literal_spans);
        auto& ids    = encoded.input_ids;
        std::vector<std::optional<std::size_t>> placed(marks.size());
        for (std::size_t i = 0; i < of.size(); ++i) { placed[of[i]] = encoded.boundaries[i].stable_frontier; }
        for (std::size_t i = 0; i < marks.size(); ++i) {
            if (!marks[i] || !marks[i]->media_item) { continue; }
            std::size_t before = 0; // the items' markers up to its own
            for (std::size_t at = 0; at < ids.size() && !placed[i]; ++at) {
                if ((ids[at] == vision::kImagePatch || ids[at] == vision::kVideoPatch) && before++ == *marks[i]->media_item) { placed[i] = at + 1; }
            }
        }
        checkpoint(control);
        if (ids.size() > most) {
            throw RequestError(ContextLengthDetails{.prompt_tokens = ids.size(), .max_context = max_context, .exact = false});
        }
        if (ids.empty() || ids.front() != kBos || std::count(ids.begin(), ids.end(), kBos) != 1) {
            throw std::invalid_argument("Muse chat template must emit exactly one BOS");
        }
        return {std::move(out.text), std::move(ids), std::move(placed)};
    }

    // The ends later prompts are likely to share: the leading system messages' (with the tools), the last media item's, and the client's
    // breakpoints. `marks`: Rendered's, in the prompt's own tokens.
    void find_shared_ends(PreparedPromptData& data, const Document& doc, std::span<const PromptCacheMarker> markers,
                          std::span<const std::optional<std::size_t>> marks) const {
        namespace pc     = runtime::prefix_cache;
        const auto& ids  = data.token_ids;
        const auto next  = [&](std::size_t from) { return static_cast<std::size_t>(std::find(ids.begin() + static_cast<std::ptrdiff_t>(std::min(from, ids.size())), ids.end(), kMessageStart) - ids.begin()); };
        const auto hint  = [&](std::size_t at, pc::TapHintKind kind) {
            if (at != 0 && at < ids.size()) { data.shared_ends.push_back({static_cast<std::uint32_t>(at), kind}); }
        };
        std::vector<std::size_t> frames; // each message start
        for (std::size_t at = next(0); at < ids.size(); at = next(at + 1)) { frames.push_back(at); }
        std::size_t system = 0; // the frames of the leading system and developer messages
        const auto is = [&](std::size_t frame, std::span<const TokenId> role) {
            const std::size_t at = frames[frame] + 1;
            return at + role.size() < ids.size() && std::equal(role.begin(), role.end(), ids.begin() + static_cast<std::ptrdiff_t>(at)) && ids[at + role.size()] == kMessageBody;
        };
        while (system < frames.size() && (is(system, system_role) || is(system, developer_role))) { ++system; }
        const std::size_t instructions = system != 0 && system < frames.size() ? frames[system] : 0;
        // A cut costs its prompt a call more, about 11 ms, once: the prompts after it resume there, also the many that begin with
        // the template's own system text of about 150 tokens.
        constexpr std::size_t kSharedTokens = pc::kBlockTokens;
        if (instructions >= kSharedTokens) { hint(instructions, pc::TapHintKind::Structural); }
        if (data.media) { hint(data.media->back().positions.back() + std::size_t{1}, pc::TapHintKind::Structural); }
        for (std::size_t i = 0; i < markers.size(); ++i) {
            const auto& marker = markers[i];
            const auto kind    = has_shared_candidate_evidence(marker.evidence, SharedCandidateEvidence::ExplicitBoundary) ? pc::TapHintKind::Explicit : pc::TapHintKind::Automatic;
            if (marks[i]) {
                hint(*marks[i], kind);
            } else if (marker.location == PromptCacheMarkerLocation::ToolBoundary) {
                hint(instructions, kind); // the tools end the system turn but for lines that every prompt has
            } else if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
                hint(message_end(doc, marker.after_message_count, frames, system), kind);
            }
        }
    }

    // Where the first `count` messages end: the start of the frame after theirs. Counted from the prompt's end, where every message that
    // is not a reply has one frame; 0 where a reply, of one frame or several, lies there too.
    static std::size_t message_end(const Document& doc, std::uint32_t count, std::span<const std::size_t> frames, std::size_t system) {
        if (count == 0 || count > doc.sources.size() || frames.empty()) { return 0; }
        const auto& messages    = doc.context["messages"];
        std::size_t rendered    = 0; // the template's messages up to the last of these
        for (std::uint32_t m = 0; m < count; ++m) { rendered = std::max(rendered, doc.sources[m].rendered + 1); }
        const auto leading = [&](const Json& message) { return message["role"] == "system" || message["role"] == "developer"; };
        if (std::all_of(messages.begin(), messages.begin() + static_cast<std::ptrdiff_t>(rendered), leading)) { return system < frames.size() ? frames[system] : 0; }
        std::size_t after = doc.context["add_generation_prompt"].get<bool>() ? 1 : 0;
        for (std::size_t m = rendered; m < messages.size(); ++m) {
            if (messages[m]["role"] == "assistant") { return 0; }
            ++after;
        }
        return after != 0 && after <= frames.size() ? frames[frames.size() - after] : 0;
    }
};

PromptSummary PreparedPrompt::summary() const {
    if (!data_) { return {}; }
    PromptSummary out{.opens_reasoning = !data_->raw_prompt && !data_->answer_opened,
                      .prompt_tokens   = static_cast<std::uint32_t>(data_->token_ids.size()),
                      .has_media       = data_->media != nullptr};
    if (data_->media) {
        for (const PromptMedia& item : *data_->media) { out.media.push_back(item.source); }
    }
    return out;
}
PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept { return data_ ? data_->stats : PromptPreparationStats{}; }
std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
}

std::unique_ptr<runtime::speculative::NgramArchive::Request> PreparedPrompt::bind_ngram(runtime::speculative::NgramArchive& archive,
                                                                                       const NgramSessionHints& hints) {
    namespace rs = runtime::speculative;
    if (!data_) { return nullptr; }
    data_->copy_snapshot.reset();
    if (hints.key.empty()) { return nullptr; }
    if (hints.reset) { archive.clear(hints.key); }
    // Tool results first, then replies, text and reasoning, as many as a request may stage.
    std::vector<PreparedPromptData::CopySource> order = data_->copy_sources;
    std::ranges::stable_sort(order, std::ranges::greater{}, [](const auto& source) { return static_cast<int>(source.kind); });
    order.resize(std::min<std::size_t>(order.size(), rs::kNgramRequestSourceCapacity));
    std::vector<rs::NgramSourceView> views;
    for (const auto& source : order) {
        views.push_back({std::span<const TokenId>(data_->token_ids).subspan(source.begin, source.end - source.begin), source.kind});
    }
    auto request          = archive.begin(hints.key, views, {}, hints.parent, hints.parent_generation);
    data_->copy_snapshot = request ? request->snapshot() : nullptr;
    return request;
}

Frontend::Frontend(const FrontendResources& source, FrontendOptions options)
    : impl_(std::make_shared<Impl>(source, options)) {}

Frontend::Rendered Frontend::render(const PromptInput& input, bool gen, const PreparationControl& control) const {
    checkpoint(control);
    std::vector<const OwnedMedia*> media;
    auto out = impl_->render(context(input, gen, impl_->vision ? &media : nullptr), control, impl_->max_context);
    if (!media.empty()) { (void)impl_->media_slots(out.ids, media); }
    if (gen) { impl_->open_answer(out, input.options, impl_->max_context); }
    return out;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto started = Clock::now();
    checkpoint(control);
    std::vector<const OwnedMedia*> media;
    auto doc = context(input, true, impl_->vision ? &media : nullptr);
    const auto prepared = Clock::now();
    const std::vector<PromptCacheMarker> markers = std::move(input.context_cache.markers);
    if (markers.size() > kMaximumExplicitPromptCacheMarkers) { throw std::invalid_argument("PromptInput supports at most four explicit cache markers"); }
    auto out = impl_->render(doc, control, impl_->max_context, markers);
    impl_->open_answer(out, input.options, impl_->max_context);
    const auto now = Clock::now();
    auto data = std::make_unique<PreparedPromptData>();
    data->answer_opened = input.options.open_answer ||
                          input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    data->token_ids = std::move(out.ids);
    if (!data->answer_opened) {
        data->reply_header = impl_->reasoning_header;
        data->answer_header = impl_->answer_header;
    }
    if (doc.declarations->allow_undeclared || !doc.declarations->schemas.empty()) {
        data->tools = std::move(doc.declarations);
    }
    if (!media.empty()) { impl_->expand(*data, media, out.marks, control); }
    impl_->find_shared_ends(*data, doc, markers, out.marks);
    if (impl_->ngram_archive) { data->copy_sources = impl_->copy_sources(data->token_ids); }
    if (impl_->listings) {
        checkpoint(control);
        data->listings = runtime::speculative::message_listings(
            input.messages, impl_->max_context, runtime::speculative::ListingText::Raw, [&](std::string_view text, std::size_t most) {
                return impl_->tokenizer->encode(text, {.parse_added_tokens = false, .max_tokens = most});
            });
        if (data->tools && data->listings.empty()) {
            const auto call = tool_drafts::last_call(input.messages, data->tools->tools,
                                                      [](const auto& tool) -> std::string_view { return tool.parameters; },
                                                      {.bare_paths = true, .infer_by_fields = true, .update_call = true,
                                                       .query_fields = true});
            if (call) {
                std::string body = "<atem:function_calls>\n<atem:invoke name=\"" + call->name + "\">\n";
                for (const auto& [name, value] : call->arguments.items()) {
                    body += "<atem:parameter name=\"" + name + "\">" + tool_drafts::scalar_text(value) + "</atem:parameter>\n";
                }
                body += "</atem:invoke>\n</atem:function_calls>";
                data->listings.push_back(impl_->tokenizer->encode(body, {.parse_added_tokens = false, .max_tokens = impl_->max_context}));
            }
        }
        data->records = runtime::speculative::record_sources<text::Tokenizer>(input.messages, impl_->tokenizer);
    }
    data->identify();
    data->stats.seconds = std::chrono::duration<double>(Clock::now() - started).count();
    data->stats.tokenize_seconds = std::chrono::duration<double>(now - prepared).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    // Measured whatever the generation context, as the other families do: a client counts a conversation it means to shorten. An image's
    // tokens follow from its header; a video's only from its frames.
    constexpr std::size_t kNoLimit = std::numeric_limits<std::uint32_t>::max();
    checkpoint(control);
    std::vector<const OwnedMedia*> media;
    auto out = impl_->render(context(input, true, impl_->vision ? &media : nullptr), control, kNoLimit);
    impl_->open_answer(out, input.options, kNoLimit);
    std::size_t total = out.ids.size();
    if (!media.empty()) { (void)impl_->media_slots(out.ids, media); }
    PromptPreparationStats unused;
    for (const OwnedMedia* const& item : media) {
        if (item->kind == MediaKind::Image) {
            total += 1 + impl_->image_geometry(*item, [&] { checkpoint(control); }).layout.projected_tokens();
        } else {
            total += impl_->prepare_media(std::span(&item, 1), control, unused).front()->tokens.size() - 1;
        }
    }
    return static_cast<std::uint32_t>(std::min(total, kNoLimit));
}

void PreparedPromptData::identify() {
    namespace pc = runtime::prefix_cache;
    block_hashes = pc::block_lookup_hashes(token_ids, block_extras);
    tap_hints = shared_ends;
    std::optional<std::size_t> last;
    for (std::size_t at = 1; at < token_ids.size(); ++at) {
        if (token_ids[at] != kMessageStart) { continue; }
        last = tap_hints.size();
        tap_hints.push_back({static_cast<std::uint32_t>(at), pc::TapHintKind::MessageBoundary});
    }
    if (last && !raw_prompt) { tap_hints[*last].kind = pc::TapHintKind::GenerationOpener; }
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> ids, bool allow_prefix_identity) const {
    if (ids.size() > impl_->max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = ids.size(), .max_context = impl_->max_context});
    }
    if (ids.empty() || !std::all_of(ids.begin(), ids.end(),
            [&](TokenId id) { return impl_->tokenizer->is_valid_token(id); })) {
        throw std::invalid_argument("Muse raw prompt must contain at least one valid token");
    }
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(ids);
    data->raw_prompt = true;
    data->reusable   = allow_prefix_identity;
    if (impl_->ngram_archive) {
        data->copy_sources = {{0, static_cast<std::uint32_t>(data->token_ids.size()), runtime::speculative::NgramSourceKind::Text}};
    }
    if (data->reusable) { data->identify(); }
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    // Low-level tokenization deliberately stays unprocessed: a caller that chooses exact
    // prompt ids owns BOS, and a literal user string cannot manufacture control tokens.
    return impl_->tokenizer->encode(text, {.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> ids) const { return impl_->tokenizer->decode(ids); }
std::string Frontend::detokenize_bytes(std::span<const TokenId> ids) const { return impl_->tokenizer->decode_bytes(ids); }

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    for (const auto& message : input.messages) {
        if (std::ranges::any_of(message.parts, [](const auto& part) { return part.kind == MessagePartKind::Media; })) {
            throw RequestError(RequestErrorKind::InvalidMedia, "Muse Glimmer scores text conversations only");
        }
    }
    auto out = render(input, false);
    ChatTokens result{.ids = std::move(out.ids)};
    result.generated.resize(result.ids.size());
    std::size_t count = 0;
    bool engine_opener = true;
    const auto assistant = impl_->tokenizer->encode("assistant", {.parse_added_tokens = false});
    for (std::size_t p = 0; p < result.ids.size(); ++p) {
        if (result.ids[p] != kMessageStart) { continue; }
        auto start = p;
        while (++p < result.ids.size() && result.ids[p] != kMessageBody) {}
        if (p == result.ids.size()) { result.generated_marked = false; break; }
        const auto header = impl_->tokenizer->decode_bytes(std::span(result.ids).subspan(start + 1, p - start - 1));
        if (!header.starts_with("assistant to=")) { engine_opener = true; continue; }
        auto first_generated = start;
        if (engine_opener) {
            // The Jinja generation suffix already owns <|start|>assistant. A continuation
            // frame after EOM starts wholly in generation. Never guess across a split token.
            if (p - start - 1 < assistant.size() ||
                    !std::equal(assistant.begin(), assistant.end(), result.ids.begin() + start + 1)) {
                result.generated_marked = false;
                break;
            }
            first_generated += 1 + assistant.size();
        }
        while (++p < result.ids.size() && result.ids[p] != kEndMessage && result.ids[p] != kEndTurn) {}
        if (p == result.ids.size()) { result.generated_marked = false; break; }
        std::fill(result.generated.begin() + first_generated, result.generated.begin() + p + 1, 1);
        engine_opener = result.ids[p] == kEndTurn;
        ++count;
    }
    const auto assistants = std::count_if(input.messages.begin(), input.messages.end(),
        [](const ChatMessage& m) { return m.role == ChatRole::Assistant; });
    if (count < static_cast<std::size_t>(assistants) || !result.generated_marked) {
        result.generated_marked = false;
        std::fill(result.generated.begin(), result.generated.end(), 0);
    }
    return result;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller,
        const OutputOptions& output, const ThinkingControlOptions& thinking,
        const std::optional<OutputConstraint>& constraint, const ToolChoice& tool_choice) const {
    const auto& data = prompt.data();
    const auto tools = data.raw_prompt ? std::nullopt : select_tool_policy(data.tools.get(), tool_choice, constraint.has_value());
    if (data.answer_opened && (constraint || tools)) {
        // The grammars frame a whole turn; a prompt that opened the answer takes token constraints only.
        throw std::invalid_argument("a prompt that opens the answer takes no output constraint or tool policy");
    }
    std::shared_ptr<text::GrammarSession> matcher;
    if (constraint || tools) {
        const auto kind   = tools ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const auto source = tools ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        // The grammar's end is the model's stop token, and its language the decoded text.
        if (!caller.token_ids.empty() || !caller.strings.empty() || !caller.include_model_defaults ||
                caller.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(kind, "constraints require default EOS, text output, no custom stops, and one output language",
                               {}, source);
        }
        try {
            // A new grammar's token-mask compile runs beside the prefill. A raw prompt's output has no framing.
            constexpr auto deferred = text::GrammarCompiler::Compile::Deferred;
            matcher = data.raw_prompt ? impl_->grammars().compile(*constraint, text::ReasoningFraming{}, {}, deferred)
                                      : compile_turn_grammar(impl_->grammars(), constraint, tools ? &*tools : nullptr, deferred);
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what(), {}, source);
        }
    }
    if (output.raw && std::any_of(caller.strings.begin(), caller.strings.end(),
            [](const StopString& s) { return s.channel == OutputChannel::Reasoning; })) {
        unsupported("reasoning stop strings in raw output");
    }
    if (std::ranges::any_of(caller.strings, [](const StopString& s) { return s.text.empty(); })) { throw std::invalid_argument("stop string must not be empty"); }
    for (const TokenId id : caller.token_ids) {
        if (!impl_->tokenizer->is_valid_token(id)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " + std::to_string(id));
        }
    }
    auto stop = caller;
    if (stop.include_model_defaults) {
        for (const auto id : impl_->defaults.token_ids) {
            if (std::find(stop.token_ids.begin(), stop.token_ids.end(), id) == stop.token_ids.end()) { stop.token_ids.push_back(id); }
        }
    }
    return OutputSession({.tokenizer            = impl_->tokenizer,
                          .declarations         = tool_choice.mode == ToolChoiceMode::None ? nullptr : data.tools,
                          .stop                 = std::move(stop),
                          .output               = output,
                          .raw_prompt           = data.raw_prompt,
                          .answer_opened        = data.answer_opened,
                          .thinking             = thinking,
                          .thinking_close       = impl_->thinking_close,
                          .thinking_answer      = impl_->thinking_answer,
                          .thinking_open_tokens = impl_->thinking_open_tokens,
                          .reasoning_opener_tokens = impl_->reasoning_opener_tokens,
                          .recipient_window     = impl_->recipient_window,
                          .exact_budget         = impl_->exact_budget,
                          .grammar              = std::move(matcher),
                          .json_answer          = constraint && text::is_json(constraint->kind)});
}

std::uint32_t Frontend::thinking_close_tokens() const noexcept {
    return impl_->thinking_open_tokens + static_cast<std::uint32_t>(impl_->thinking_close->size()) + 1;
}
void Frontend::warm_constraints() const { (void)impl_->grammars(); }

MediaCacheSummary Frontend::media_cache_summary() const {
    return impl_->media_cache ? models::media_cache_summary(impl_->media_cache->stats()) : MediaCacheSummary{};
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->vision) { return {}; }
    return {.prompt_tokens = impl_->max_context,
            .token_edge    = static_cast<std::uint32_t>(kTokenEdge),
            .min_pixels    = kTokenEdge * kTokenEdge,
            .max_pixels    = vision::kMaxImageTokens * kTokenEdge * kTokenEdge};
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }
const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return kSampling; }

} // namespace infernix::models::muse_glimmer
