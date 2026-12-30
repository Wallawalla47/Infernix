#include "models/inkling2/frontend/frontend.h"

#include "models/digest.h"
#include "models/inkling2/frontend/constraints.h"
#include "models/media_cache.h"
#include "models/output_text.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/speculative/ngram_listings.h"
#include "text/grammar.h"
#include "text/jinja.h"
#include "text/json_input.h"
#include "text/template_media.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace infernix::models::inkling2 {
namespace {

using Json  = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer: // the template has no developer role: an instruction renders as a system turn
        return "system";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("unknown chat role");
}

// `spelled`: numbers no int64 or double holds keep their digits (text::parse_json_numbers), for the chat template alone.
Json parse_object(std::string_view json, std::string_view what, bool spelled = false) {
    if (json.empty()) { return Json::object(); }
    Json value;
    try {
        value = spelled ? text::parse_json_numbers(json, true).value : text::parse_ordered_json(json);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string(what) + " is not valid JSON: " + error.what());
    }
    if (!value.is_object()) { throw std::invalid_argument(std::string(what) + " must be a JSON object"); }
    return value;
}

// A text part's text; a LoadedTools part's declarations in Inkling's own declaration form: the template's tool_declare
// specs ({description, name, parameters, type}, sorted keys, compact), after a line that says they are now available.
// The official template emits its tool_declare block only before the conversation, so tools that arrive later are
// declared in the message that brings them.
std::string part_text(const MessagePart& part) {
    if (part.kind != MessagePartKind::LoadedTools) { return part.text; }
    nlohmann::json specs = nlohmann::json::array();
    for (const std::string& tool : part.tool_jsons) {
        const Json declaration = parse_object(tool, "a loaded tool declaration");
        const Json& fn         = declaration.contains("function") ? declaration.at("function") : declaration;
        nlohmann::json spec    = nlohmann::json::object();
        spec["description"]    = fn.contains("description") && fn.at("description").is_string()
                                     ? fn.at("description").get<std::string>()
                                     : std::string();
        spec["name"]           = fn.value("name", std::string());
        spec["parameters"]     = fn.contains("parameters") && !fn.at("parameters").is_null()
                                     ? nlohmann::json::parse(fn.at("parameters").dump())
                                     : nlohmann::json::object();
        spec["type"]           = declaration.value("type", std::string("function"));
        specs.push_back(std::move(spec));
    }
    return "These tools are now also available:\n" + specs.dump();
}

// One message as the template reads it (its OpenAI-shaped fields); its images, in order, appended to `media` (null:
// images are refused, the Engine runs without --vision).
Json message_json(const ChatMessage& message, std::vector<const OwnedMedia*>* media) {
    Json out    = Json::object();
    out["role"] = role_name(message.role);
    bool images = false;
    for (const MessagePart& part : message.parts) {
        if (part.kind != MessagePartKind::Media) { continue; }
        if (media == nullptr) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "Inkling 2 takes images with --vision (an artifact converted with the vision component)");
        }
        if (part.media.kind != MediaKind::Image) {
            throw RequestError(RequestErrorKind::InvalidMedia, "Inkling 2 takes images, not video");
        }
        images = true;
    }
    if (message.parts.size() == 1 && !images) {
        out["content"] = part_text(message.parts.front());
    } else if (message.parts.empty()) {
        out["content"] = "";
    } else {
        Json parts = Json::array();
        for (const MessagePart& part : message.parts) {
            if (part.kind == MessagePartKind::Media) {
                parts.push_back({{"type", "image"}});
                media->push_back(&part.media);
            } else {
                parts.push_back({{"type", "text"}, {"text", part_text(part)}});
            }
        }
        out["content"] = std::move(parts);
    }
    if (!message.reasoning_content.empty()) { out["reasoning_content"] = message.reasoning_content; }
    if (!message.tool_calls.empty()) {
        Json calls = Json::array();
        for (const ToolCall& call : message.tool_calls) {
            Json entry = Json::object();
            if (!call.id.empty()) { entry["id"] = call.id; }
            entry["type"]     = "function";
            entry["function"] = {{"name", call.name},
                                 {"arguments", parse_object(call.arguments_json, "tool call arguments", /*spelled=*/true)}};
            calls.push_back(std::move(entry));
        }
        out["tool_calls"] = std::move(calls);
    }
    if (!message.tool_call_id.empty()) { out["tool_call_id"] = message.tool_call_id; }
    return out;
}

std::string tool_name(const Json& tool) {
    const Json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) {
        throw std::invalid_argument("a tool declaration needs a string name");
    }
    return fn.at("name").get<std::string>();
}

// A declaration as the constrained route reads it: its name, its parameter schema and whether it is strict (a strict
// tool's calls must satisfy that schema; strict false or absent is the default).
DeclaredTool declared_tool(const Json& tool, std::size_t index) {
    const Json& fn = tool.contains("function") ? tool.at("function") : tool;
    DeclaredTool out{.name = tool_name(tool), .declaration_index = index};
    if (fn.contains("parameters") && !fn.at("parameters").is_null()) {
        out.parameters = fn.at("parameters").dump();
        out.required   = required_properties(fn.at("parameters"));
    }
    out.strict = fn.contains("strict") && fn.at("strict").is_boolean() && fn.at("strict").get<bool>();
    return out;
}

// The prefix key `cumulative` extended by an image (the blocks from its first token's on carry it): its placement,
// its cells and the key of its processed patches' words, which are all the model reads of it.
std::uint64_t image_prefix_key(std::uint64_t cumulative, const PromptImage& image) {
    std::uint64_t key = mix64(cumulative == 0 ? 0x696e6b6c696e6732ULL : cumulative, image.first_token);
    key               = mix64(key, static_cast<std::uint32_t>(image.image.rows));
    key               = mix64(key, static_cast<std::uint32_t>(image.image.cols));
    return mix64(key, image.image.patch_key);
}

// The media cache's images (models/media_cache.h): an image's encoded bytes and the cells it takes decide its patches, whatever cap or
// budget chose those cells.
struct ImageCacheTraits {
    struct Key {
        Sha256Digest digest{};
        std::int32_t rows = 0, cols = 0;
        bool resized = false;
        [[nodiscard]] bool operator==(const Key&) const noexcept = default;
    };
    struct KeyHash {
        [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
            std::uint64_t head = 0;
            std::memcpy(&head, key.digest.data(), sizeof(head));
            return static_cast<std::size_t>(
                mix64(head, std::uint64_t{static_cast<std::uint32_t>(key.rows)} << 32U | static_cast<std::uint32_t>(key.cols)));
        }
    };
    using Media = ProcessedImage; // its patches are shared
    [[nodiscard]] static std::size_t bytes(const Media& image) {
        if (image.patches == nullptr) { throw std::logic_error("a prepared image has no patches"); }
        return image.patches->size() * sizeof(std::uint16_t);
    }
    // An image's errors are its own: each request's size limits are judged on the geometry, before any build.
    [[nodiscard]] static bool producer_error(const std::exception_ptr&) noexcept { return false; }
};
using ImageCache = MediaCache<ImageCacheTraits>;

// A cancelled or expired request stops at the next stage boundary: on entry, after the template is rendered, after
// tokenization, between images and an image's cell rows, and before the prefix keys (candidates EA-15). Null: none.
void check_control(const PreparationControl* control, std::string_view stage) {
    if (control == nullptr) { return; }
    if (control->cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled during " + std::string(stage));
    }
    if (control->deadline != Clock::time_point{} && Clock::now() >= control->deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "inference request expired during " + std::string(stage));
    }
}

} // namespace

struct Frontend::Impl {
    std::shared_ptr<const text::Tokenizer> tokenizer;
    text::JinjaTemplate tmpl;
    OutputMarkers markers;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::uint32_t max_context = 0;
    std::optional<VisionConfig> vision; // --vision
    std::uint32_t max_cells = 0;
    TokenId image_token     = -1;       // one per image cell (the template renders one an image part)
    TokenId message_system  = -1;
    std::array<TokenId, 4> message_starts{}; // <|message_{user,model,system,tool}|>: each message's first token

    // The prompt's tap hints (prepared_prompt's tap_hints): each message start; the leading system block's last
    // message (the template's thinking effort, which differs between requests that share the system prompt and the
    // tools before it) and the block's end; and the generation opener when the prompt ends inside the last model
    // message (the next turn's history departs there when its client re-renders the reply).
    [[nodiscard]] std::vector<runtime::prefix_cache::TapHint> tap_hints(std::span<const TokenId> ids) const {
        using runtime::prefix_cache::TapHint;
        using runtime::prefix_cache::TapHintKind;
        std::vector<TapHint> out;
        std::vector<std::uint32_t> starts;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (std::find(message_starts.begin(), message_starts.end(), ids[i]) != message_starts.end()) {
                starts.push_back(static_cast<std::uint32_t>(i));
            }
        }
        for (const std::uint32_t s : starts) {
            if (s != 0) { out.push_back(TapHint{s, TapHintKind::MessageBoundary}); }
        }
        std::size_t leading = 0; // the leading system messages
        while (leading < starts.size() && ids[starts[leading]] == message_system) { ++leading; }
        if (leading > 0 && leading < starts.size()) {
            if (starts[leading - 1] != 0) { out.push_back(TapHint{starts[leading - 1], TapHintKind::Structural}); }
            out.push_back(TapHint{starts[leading], TapHintKind::Structural});
        }
        if (!starts.empty() && ids[starts.back()] == markers.message_model && starts.back() != 0 &&
            std::find(ids.begin() + starts.back(), ids.end(), markers.end_message) == ids.end()) {
            out.push_back(TapHint{starts.back(), TapHintKind::GenerationOpener});
        }
        std::sort(out.begin(), out.end(), [](const TapHint& a, const TapHint& b) { return a.position < b.position; });
        return out;
    }

    // The first token of the model's message that ends `ids`: behind the end of a turn, or the first of its blocks in a row.
    [[nodiscard]] std::uint32_t last_reply(std::span<const TokenId> ids) const {
        std::size_t begin = ids.size();
        for (std::size_t i = ids.size(); i-- > 0 && ids[i] != markers.end_of_turn;) {
            if (ids[i] == markers.message_model) {
                begin = i;
            } else if (std::find(message_starts.begin(), message_starts.end(), ids[i]) != message_starts.end()) {
                break;
            }
        }
        if (begin == ids.size()) { throw std::invalid_argument("chat template does not show the continued message"); }
        return static_cast<std::uint32_t>(begin);
    }

    Impl(const FrontendResources& resources, const FrontendOptions& options)
        : tokenizer(resources.tokenizer),
          tmpl(std::string(resources.chat_template_jinja), "chat_template.jinja"),
          max_context(options.max_context), vision(options.vision), max_cells(options.vision_max_cells),
          grammar_cache_bytes(options.grammar_cache_bytes), listings(options.listings) {
        if (tokenizer == nullptr) { throw std::invalid_argument("inkling2 frontend: no tokenizer"); }
        if (max_context == 0) { throw std::invalid_argument("frontend max_context must be nonzero"); }
        if (vision) {
            // The most one request's images take: a context full of cells. Requests prepare together only while their images fit
            // the live bytes side by side, so none waits for bytes another preparing one holds.
            image_cache = std::make_shared<ImageCache>(
                options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads,
                static_cast<std::size_t>(std::min<std::uint64_t>(ProcessedImage::patch_bytes(max_context, *vision), options.media_live_bytes)));
        }
        const auto id = [&](const char* spelling) {
            const auto* token = tokenizer->find_added_token(spelling);
            if (token == nullptr) { throw std::invalid_argument(std::string("inkling2 tokenizer lacks ") + spelling); }
            return static_cast<TokenId>(token->id);
        };
        markers.message_model = id("<|message_model|>");
        message_system        = id("<|message_system|>");
        message_starts        = {id("<|message_user|>"), markers.message_model, message_system, id("<|message_tool|>")};
        markers.thinking      = id("<|content_thinking|>");
        markers.content       = {id("<|content_text|>"), id("<|content_tool_error|>"), id("<|content_invoke_tool_text|>")};
        markers.tool_call     = id("<|content_invoke_tool_json|>");
        markers.end_message   = id("<|end_message|>");
        markers.end_of_turn   = id("<|content_model_end_sampling|>");
        for (const int token : tokenizer->default_stop_token_ids()) { defaults.token_ids.push_back(token); }
        if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), markers.end_of_turn) ==
            defaults.token_ids.end()) {
            throw std::invalid_argument("inkling2 generation_config.json must stop at <|content_model_end_sampling|>");
        }
        // generation_config.json sets temperature 1 alone (the whole vocabulary). The preset keeps top-k 20 (the
        // shipped default); top_k 0 samples the whole vocabulary (ModelSamplingDefaults::full_vocabulary: every draw,
        // DSpark's verify columns included, goes through ops::sample).
        const SamplingPreset preset{.temperature = 1.0F, .top_k = 20, .top_p = 1.0F};
        sampling = {.thinking = preset, .non_thinking = preset, .full_vocabulary = true};
        std::vector<TokenId> control;
        if (!options.thinking_budget_message.empty()) {
            for (const int token : tokenizer->encode(options.thinking_budget_message, {.parse_added_tokens = false})) {
                control.push_back(token);
            }
        }
        control.push_back(markers.end_message);
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));
        if (vision) {
            if (max_cells == 0) { throw std::invalid_argument("inkling2 frontend: the image-token budget must be positive"); }
            image_token = id(vision->image_token.c_str());
            (void)id(vision->image_start_token.c_str());
        }
    }

    // The template's image placeholders expanded to each image's cells: the ids, and each image's first token.
    struct Expanded {
        std::vector<TokenId> ids;
        std::vector<std::uint32_t> first;
    };
    [[nodiscard]] Expanded expand(std::span<const TokenId> ids, std::span<const std::int32_t> cells) const {
        Expanded out;
        std::size_t image = 0;
        for (const TokenId token : ids) {
            if (token != image_token || image_token < 0) {
                out.ids.push_back(token);
                continue;
            }
            if (image >= cells.size()) { throw std::logic_error("inkling2 frontend: more image placeholders than images"); }
            out.first.push_back(static_cast<std::uint32_t>(out.ids.size()));
            out.ids.insert(out.ids.end(), static_cast<std::size_t>(cells[image++]), token);
        }
        if (image != cells.size()) { throw std::logic_error("inkling2 frontend: fewer image placeholders than images"); }
        return out;
    }

    // A render whose image placeholders are not one an image (a custom template that suppresses or repeats them) cannot
    // be expanded: refused before any geometry or pixel work, by count and prepare alike, so the count never reports a
    // length the generation refuses (RX-934). `ids` is a complete render, not one cut at a token limit.
    void check_placeholders(std::span<const TokenId> ids, std::size_t images) const {
        if (images == 0 || image_token < 0) { return; }
        const auto placeholders = static_cast<std::size_t>(std::count(ids.begin(), ids.end(), image_token));
        if (placeholders != images) {
            throw std::invalid_argument("chat template rendered " + std::to_string(placeholders) + " image placeholders for " +
                                        std::to_string(images) + " images");
        }
    }

    // The tokens a render takes once its images are expanded (the context check), from the images' geometry.
    [[nodiscard]] std::vector<std::int32_t> geometry_cells(std::span<const OwnedMedia* const> media,
                                                           const PreparationControl* control = nullptr,
                                                           std::vector<ImageCells>* sizes    = nullptr) const {
        std::vector<std::int32_t> out;
        for (const OwnedMedia* item : media) {
            check_control(control, "image geometry");
            const MediaGeometry g = image_geometry(
                *item, control == nullptr ? std::function<void()>{}
                                          : std::function<void()>([control] { check_control(control, "image geometry"); }),
                sizes != nullptr); // prepare_images follows
            const ImageCells c    = image_cells(g.width, g.height, *vision, max_cells, item->image_max_long_side);
            if (c.over_budget && item->image_resize_policy == ImageResizePolicy::RejectOversized) {
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                   "Inkling 2 image: " + std::to_string(g.width) + " x " + std::to_string(g.height) +
                                       " pixels take more than the " + std::to_string(max_cells) +
                                       " image tokens --vision-max-merged allows, and the request refuses downsizing");
            }
            out.push_back(c.rows * c.cols);
            if (sizes != nullptr) { sizes->push_back(c); }
        }
        return out;
    }

    // The prompt's images in prompt order (first_token unset), prepared in parallel or taken from the cache.
    [[nodiscard]] std::vector<PromptImage> prepare_images(std::span<const OwnedMedia* const> media, std::span<const ImageCells> sizes,
                                                          const PreparationControl& control, PromptPreparationStats& stats) const {
        const auto start = Clock::now();
        std::vector<std::span<const std::uint8_t>> sources;
        for (const OwnedMedia* item : media) { sources.emplace_back(item->bytes); }
        const std::vector<Sha256Digest> digests = sha256_each(sources, [&] { check_control(&control, "image preparation"); });
        std::vector<ImageCacheTraits::Key> keys;
        std::vector<std::size_t> first; // the first image that is the same: itself, unless it comes again
        std::uint64_t needed = 0;
        for (std::size_t i = 0; i < media.size(); ++i) {
            const ImageCells& c = sizes[i];
            const ImageCacheTraits::Key key{.digest = digests[i], .rows = c.rows, .cols = c.cols, .resized = c.resized};
            // A repeated image is held once, whether the cache keeps it or not: the request never waits for bytes it holds itself.
            first.push_back(static_cast<std::size_t>(std::find(keys.begin(), keys.end(), key) - keys.begin()));
            if (first.back() == keys.size()) { needed += ProcessedImage::patch_bytes(static_cast<std::uint64_t>(c.rows) * c.cols, *vision); }
            keys.push_back(key);
        }
        if (needed > image_cache->live_capacity_bytes()) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "the request's images take " + std::to_string(needed >> 20U) +
                                   " MiB once processed, more than the server's limit of " +
                                   std::to_string(image_cache->live_capacity_bytes() >> 20U) + " MiB (--media-live-mib)");
        }
        const MediaPreparationPermit permit = image_cache->acquire_request(control);
        // The builds read this frame and the request's media: on every exit the ones this request started are stopped and waited
        // for. Another request's are left alone.
        std::atomic<bool> stop{false};
        PreparationControl worker = control;
        worker.cancellation = CancellationView([&] { return stop.load(std::memory_order_relaxed) || control.cancellation.requested(); });
        std::vector<ImageCache::Pending> pending(media.size());
        struct Owned {
            const ImageCache& cache;
            std::atomic<bool>& stop;
            const std::vector<ImageCache::Pending>& pending;
            ~Owned() {
                stop.store(true, std::memory_order_relaxed);
                for (const auto& item : pending) { cache.settle(item); }
            }
        } const owned{*image_cache, stop, pending};
        const auto begin = [&](std::size_t i) {
            pending[i] = image_cache->begin_prepare(keys[i], worker, [this, &worker, &item = *media[i], &key = keys[i]] {
                auto patches = image_cache->allocate<std::vector<std::uint16_t>>(
                    static_cast<std::size_t>(ProcessedImage::patch_bytes(static_cast<std::uint64_t>(key.rows) * key.cols, *vision)), worker,
                    [] { return std::make_unique<std::vector<std::uint16_t>>(); });
                ProcessedImage image = process_image(item, *vision, max_cells, [&] { check_control(&worker, "image preparation"); }, std::move(patches));
                if (image.rows != key.rows || image.cols != key.cols) {
                    throw std::logic_error("inkling2 frontend: an image's decoded size differs from its probe's");
                }
                return image;
            });
        };
        for (std::size_t i = 0; i < media.size(); ++i) {
            if (first[i] == i) { begin(i); }
        }
        MediaCacheRequestStats cached;
        std::vector<PromptImage> out(media.size());
        for (std::size_t i = 0; i < media.size(); ++i) {
            ProcessedImage& image = out[i].image;
            if (first[i] != i) {
                image = out[first[i]].image;
                ++cached.hits;
                cached.reused_patch_bytes += ImageCacheTraits::bytes(image);
            }
            while (image.patches == nullptr) {
                try {
                    image = image_cache->await(pending[i], control, cached);
                } catch (const MediaFlightAbandoned&) { begin(i); } // the request it waited on gave up: built here
            }
            stats.media_bytes += media[i]->bytes.size();
            stats.raw_patches += static_cast<std::uint64_t>(image.cells()) * vision->merge * vision->merge;
            stats.vision_tokens += static_cast<std::uint64_t>(image.cells());
            stats.patch_bytes += ImageCacheTraits::bytes(image);
        }
        stats.media_items                   = media.size();
        stats.media_cache_hits              = cached.hits;
        stats.media_cache_misses            = cached.misses;
        stats.media_singleflight_waits      = cached.singleflight_waits;
        stats.built_patch_bytes             = cached.built_patch_bytes;
        stats.reused_patch_bytes            = cached.reused_patch_bytes;
        stats.media_preprocess_work_seconds = cached.build_seconds;
        stats.media_preprocess_seconds      = std::chrono::duration<double>(Clock::now() - start).count();
        return out;
    }

    // The template's context: messages, the declared tools and the thinking effort; the images, in order, into `media`.
    // Next-turn history (the Engine's idle prefill of a finished turn, hybrid-prefix-cache-spec §7.9): the conversation
    // ends with the reply, and a probe message follows it so the template places the reply as the next request will
    // (a tool result when the reply calls tools, else a user turn); render() cuts after the probe's first token.
    [[nodiscard]] Json context(const PromptInput& input, std::vector<const OwnedMedia*>& media) const {
        const PromptOptions& options = input.options;
        const bool history_only      = options.continuation == PromptContinuationMode::NextTurnHistory;
        const auto has_media = [](const ChatMessage& message) {
            return std::any_of(message.parts.begin(), message.parts.end(),
                               [](const MessagePart& part) { return part.kind == MessagePartKind::Media; });
        };
        if (history_only && (input.messages.empty() || input.messages.back().role != ChatRole::Assistant ||
                             std::any_of(input.messages.begin(), input.messages.end(), has_media))) {
            throw std::invalid_argument("next-turn history requires text messages ending with an assistant reply");
        }
        if (options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
            const ChatMessage* last = input.messages.empty() ? nullptr : &input.messages.back();
            if (options.open_answer) { throw std::invalid_argument("an open answer needs a new assistant turn"); }
            if (last == nullptr || last->role != ChatRole::Assistant || !last->tool_calls.empty() || has_media(*last) ||
                std::all_of(last->parts.begin(), last->parts.end(), [](const MessagePart& part) { return part_text(part).empty(); })) {
                throw std::invalid_argument("a continued assistant message must be the last one and hold answer text alone");
            }
        }
        Json out = parse_object(options.chat_template_kwargs_json, "chat_template_kwargs");
        if (options.reasoning_effort) {
            out["reasoning_effort"] = reasoning_effort_name(*options.reasoning_effort);
        } else if (options.enable_thinking == false) {
            out["reasoning_effort"] = "none"; // the template's lowest effort (it does not turn thinking off)
        }
        Json messages = Json::array();
        // The template looks for each result's function through the whole conversation, unless the result names it. The names as it would
        // write them: of every call with the result's id, one behind the other.
        std::unordered_map<std::string_view, std::string> called;
        for (const ChatMessage& message : input.messages) {
            for (const ToolCall& call : message.tool_calls) {
                if (!call.id.empty()) { called[call.id] += call.name; }
            }
        }
        const auto name_result = [&](Json& message, std::string_view id) {
            if (const auto found = called.find(id); found != called.end() && !found->second.empty()) { message["name"] = found->second; }
        };
        for (const ChatMessage& message : input.messages) {
            messages.push_back(message_json(message, vision ? &media : nullptr));
            if (message.role == ChatRole::Tool) { name_result(messages.back(), message.tool_call_id); }
        }
        if (history_only) {
            const ChatMessage& reply = input.messages.back();
            Json probe{{"role", reply.tool_calls.empty() ? "user" : "tool"}, {"content", ""}};
            if (!reply.tool_calls.empty()) {
                probe["tool_call_id"] = reply.tool_calls.front().id;
                name_result(probe, reply.tool_calls.front().id);
            }
            messages.push_back(std::move(probe));
        }
        out["messages"] = std::move(messages);
        if (!options.tool_jsons.empty()) {
            Json tools = Json::array();
            for (const std::string& tool : options.tool_jsons) { tools.push_back(parse_object(tool, "a tool declaration")); }
            out["tools"] = std::move(tools);
        } else {
            out.erase("tools");
        }
        return out;
    }

    // Where the template wrote its image placeholders: the image token's text outside the input's text.
    [[nodiscard]] std::vector<text::ByteSpan> written_placeholders(const text::TemplateOutput& rendered) const {
        std::vector<text::ByteSpan> out;
        const std::string_view placeholder = vision->image_token;
        for (std::size_t at = rendered.text.find(placeholder); at != std::string::npos;
             at = rendered.text.find(placeholder, at + placeholder.size())) {
            // Input text is literal (its special-token spellings stay text): a placeholder is the template's own.
            const bool literal = std::any_of(rendered.literal_spans.begin(), rendered.literal_spans.end(),
                                             [&](const auto& span) { return span.begin <= at && at < span.end; });
            if (!literal) { out.push_back({at, at + placeholder.size()}); }
        }
        return out;
    }

    // Refuses a template whose image placeholders cannot be shown to follow the images' order (RX-1057): the request's own
    // render of its `items` shows another order, or a probe render with a marker before each image item does not show it.
    void check_media_order(const Json& ctx, const text::TemplateOutput& own, std::span<const std::string> items,
                           const PreparationControl* control) const {
        if (text::media_shown_out_of_order(own, items.size(), written_placeholders(own))) {
            throw std::invalid_argument(text::media_order_refusal());
        }
        Json probe               = ctx;
        const std::size_t marked = text::mark_media_items(probe["messages"]);
        bool ordered             = false;
        try {
            text::TemplateRenderOptions plain;
            if (control != nullptr) { plain.checkpoint = [control] { check_control(control, "chat template"); }; }
            const text::TemplateOutput rendered = tmpl.render(probe, plain);
            std::vector<std::size_t> offsets;
            for (const text::ByteSpan& placeholder : written_placeholders(rendered)) { offsets.push_back(placeholder.begin); }
            ordered = text::media_in_input_order(rendered.text, marked, offsets);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception&) { /* unprovable: refused below */
        }
        if (!ordered) { throw std::invalid_argument(text::media_order_refusal()); }
    }

    // The render before image expansion (one placeholder an image), its images in `media`.
    [[nodiscard]] Rendered render(const PromptInput& input, std::size_t max_tokens,
                                  std::vector<const OwnedMedia*>& media,
                                  const PreparationControl* control = nullptr) const {
        check_control(control, "prompt preparation");
        const Json ctx = context(input, media);
        // Two or more images bind to placeholders by position: the template must be shown to render them in the
        // request's order (text/template_media.h, RX-1057). One render more, only for such requests.
        const bool by_position = media.size() > 1 && vision;
        std::vector<std::string> image_items;
        if (by_position) { image_items = text::media_item_pointers(ctx.at("messages")); }
        text::TemplateOutput rendered;
        try {
            // The caller's control is polled inside the render (DR-814), as the Qwen renderer does.
            text::TemplateRenderOptions render_options;
            if (control != nullptr) { render_options.checkpoint = [control] { check_control(control, "chat template"); }; }
            render_options.items = image_items;
            rendered             = tmpl.render(ctx, render_options);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& error) {
            throw std::invalid_argument(std::string("chat template: ") + error.what());
        }
        if (by_position) { check_media_order(ctx, rendered, image_items, control); }
        check_control(control, "tokenization");
        Rendered out;
        // The answer's opener's two tokens follow the rendered text: its encoding takes the rest of `max_tokens`. The two that end a
        // continued message are taken off again.
        const std::size_t opener = input.options.open_answer ? 2U : 0U;
        const bool continued     = input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
        const std::size_t most   = !continued ? (max_tokens > opener ? max_tokens - opener : 0U)
                                              : max_tokens + std::min<std::size_t>(2U, std::numeric_limits<std::size_t>::max() - max_tokens);
        out.ids = tokenizer
                      ->encode_with_boundaries(rendered.text, {}, {.parse_added_tokens = true, .max_tokens = most},
                                               rendered.literal_spans)
                      .input_ids;
        out.text = std::move(rendered.text);
        if (continued) {
            // The model goes on behind the message's text: its last block and its turn stay open.
            constexpr std::string_view end = "<|end_message|><|content_model_end_sampling|>";
            const std::size_t n            = out.ids.size();
            if (n >= most) { // cut: longer than the caller takes
                out.ids.resize(std::min(n, max_tokens));
                return out;
            }
            if (n < 2 || out.ids[n - 2] != markers.end_message || out.ids[n - 1] != markers.end_of_turn || !out.text.ends_with(end)) {
                throw std::invalid_argument("chat template does not end the continued message");
            }
            out.ids.resize(n - 2);
            out.text.resize(out.text.size() - end.size());
            return out;
        }
        if (input.options.continuation == PromptContinuationMode::NextTurnHistory) {
            // The reply's block ends its turn (<|content_model_end_sampling|>) and the probe's opener follows it: the
            // prompt keeps that opener, a control token whatever the next request opens with, so the pass's last state
            // (one token before its end, the opener's message-boundary tap) is where the next request departs.
            const bool tool  = !input.messages.back().tool_calls.empty();
            const TokenId op = message_starts[tool ? 3 : 0];
            const std::string_view spelling = tool ? "<|message_tool|>" : "<|message_user|>";
            const auto at   = std::find(out.ids.rbegin(), out.ids.rend(), op);
            const auto text = out.text.rfind(spelling);
            if (at == out.ids.rend() || at + 1 == out.ids.rend() || *(at + 1) != markers.end_of_turn ||
                text == std::string::npos) {
                throw std::invalid_argument("chat template does not close the reply where the next turn begins");
            }
            out.ids.resize(static_cast<std::size_t>(out.ids.rend() - at));
            out.text.resize(text + spelling.size());
            return out;
        }
        // PromptOptions::open_answer: the reply's answer opener ends the prompt (the model writes no thinking block
        // first), so the next token is the answer's first.
        if (input.options.open_answer) {
            out.ids.push_back(markers.message_model);
            out.ids.push_back(markers.content[0]);
            out.text += "<|message_model|><|content_text|>";
        }
        return out;
    }

    // The calls a turn may make: the listed tools the conversation did not withdraw, then the deferred ones; any name
    // when the client keeps its own. withdrawn_tool_names names listed declarations only (PromptOptions): a tool the
    // conversation redefined is withdrawn as listed and callable through its newer declaration among the deferred
    // ones, so the withdrawal never reaches them (as Qwen's tool contract).
    [[nodiscard]] std::shared_ptr<const ToolNames> tool_names(const PromptOptions& options) const {
        auto names  = std::make_shared<ToolNames>();
        names->open = options.open_tool_names;
        const auto withdrawn = [&](const std::string& name) {
            return std::find(options.withdrawn_tool_names.begin(), options.withdrawn_tool_names.end(), name) !=
                   options.withdrawn_tool_names.end();
        };
        std::size_t index = 0;
        for (const auto* list : {&options.tool_jsons, &options.deferred_tool_jsons}) {
            const bool listed = list == &options.tool_jsons;
            for (const std::string& tool : *list) {
                DeclaredTool declared = declared_tool(parse_object(tool, "a tool declaration"), index++);
                if (listed && withdrawn(declared.name)) { continue; }
                if (!names->declared.insert(declared.name).second) { throw std::invalid_argument("two tools are named " + declared.name); }
                names->tools.push_back(std::move(declared));
            }
        }
        if (names->declared.empty() && !names->open) { return nullptr; }
        return names;
    }

    // The constraint compiler, built at its first use (warm_constraints builds it beside the Engine's startup).
    [[nodiscard]] text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler = make_grammar_compiler(*tokenizer, markers, defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
    std::size_t grammar_cache_bytes = 0;
    bool listings                   = false; // FrontendOptions::listings
    std::shared_ptr<ImageCache> image_cache; // with `vision`
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    [[nodiscard]] StopPolicy merge(const StopPolicy& caller) const {
        StopPolicy result;
        result.publish_stop_token = caller.publish_stop_token;
        const auto append_token   = [&](TokenId token) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " + std::to_string(token));
            }
            if (std::find(result.token_ids.begin(), result.token_ids.end(), token) == result.token_ids.end()) {
                result.token_ids.push_back(token);
            }
        };
        if (caller.include_model_defaults) {
            for (const TokenId token : defaults.token_ids) { append_token(token); }
        }
        for (const TokenId token : caller.token_ids) { append_token(token); }
        for (const StopString& stop : caller.strings) {
            if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
            (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
            const auto duplicate = std::find_if(result.strings.begin(), result.strings.end(), [&](const StopString& s) {
                return s.text == stop.text && s.channel == stop.channel && s.include_in_output == stop.include_in_output;
            });
            if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
        }
        return result;
    }
};

PromptSummary PreparedPrompt::summary() const {
    if (!data_) { throw std::logic_error("prepared prompt is empty"); }
    // The model opens its thinking blocks in its output, at every effort (none included), unless the prompt opened
    // the answer (PromptOptions::open_answer).
    PromptSummary out{.starts_in_reasoning = false,
                      .opens_reasoning     = !data_->answer_opened,
                      .prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size())};
    out.has_media = !data_->images.empty();
    for (const PromptImage& image : data_->images) { out.media.push_back(image.image.source); }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    return data_ ? data_->stats : PromptPreparationStats{};
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
}

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options)
    : impl_(std::make_shared<const Impl>(resources, options)) {}

MediaCacheSummary Frontend::media_cache_summary() const {
    return impl_->image_cache ? models::media_cache_summary(impl_->image_cache->stats()) : MediaCacheSummary{};
}

Frontend::Rendered Frontend::render(const PromptInput& input, std::size_t max_tokens) const {
    std::vector<const OwnedMedia*> media;
    Rendered rendered = impl_->render(input, max_tokens, media);
    if (!media.empty()) {
        if (rendered.ids.size() < max_tokens) { impl_->check_placeholders(rendered.ids, media.size()); }
        rendered.ids = impl_->expand(rendered.ids, impl_->geometry_cells(media)).ids;
    }
    return rendered;
}

namespace {

// The prompt's length past the context limit, as the Engine reports it (`limit` = max_context + 1 bounds the
// tokenization: a render that reached it is "more than").
[[noreturn]] void context_exceeded(std::size_t tokens, std::uint32_t max_context, bool exact) {
    throw RequestError(ContextLengthDetails{.prompt_tokens = tokens, .max_context = max_context, .exact = exact});
}

} // namespace

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto start  = Clock::now();
    const auto limit  = static_cast<std::size_t>(impl_->max_context) + 1U;
    std::vector<const OwnedMedia*> media;
    Rendered rendered = impl_->render(input, limit, media, &control);
    const auto encoded = Clock::now();
    check_control(&control, "prompt preparation");
    const bool exact   = rendered.ids.size() < limit;
    if (rendered.ids.size() > impl_->max_context) { context_exceeded(rendered.ids.size(), impl_->max_context, exact); }
    auto data = std::make_unique<PreparedPromptData>();
    if (!media.empty()) {
        impl_->check_placeholders(rendered.ids, media.size()); // exact here: the context check above passed
        // The expanded length from the images' geometry first (an overlong prompt fails before any pixel decode).
        std::vector<ImageCells> sizes;
        const std::vector<std::int32_t> cells = impl_->geometry_cells(media, &control, &sizes);
        std::size_t total                      = rendered.ids.size() - media.size();
        for (const std::int32_t c : cells) { total += static_cast<std::size_t>(c); }
        if (total > impl_->max_context) { context_exceeded(total, impl_->max_context, exact); }
        data->images            = impl_->prepare_images(media, sizes, control, data->stats);
        Impl::Expanded expanded = impl_->expand(rendered.ids, cells);
        for (std::size_t i = 0; i < data->images.size(); ++i) { data->images[i].first_token = expanded.first[i]; }
        rendered.ids = std::move(expanded.ids);
    }
    data->token_ids     = std::move(rendered.ids);
    data->tools         = impl_->tool_names(input.options);
    const bool continued = input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    data->answer_opened  = input.options.open_answer || continued;
    if (continued) { data->continued_from = impl_->last_reply(data->token_ids); }
    data->gateable      = input.options.continuation != PromptContinuationMode::NextTurnHistory;
    // The rendered effort (context()): "none" for an explicit none, or thinking turned off without an effort.
    data->gate_thinking = input.options.reasoning_effort ? *input.options.reasoning_effort != ReasoningEffort::None
                                                         : input.options.enable_thinking != false;
    check_control(&control, "prefix preparation");
    // The prefix cache's keys: each image's content key accumulated into every block at or past its first token's.
    {
        namespace pc         = runtime::prefix_cache;
        const std::size_t blocks = data->token_ids.size() / pc::kBlockTokens;
        if (!data->images.empty()) {
            // The cumulative key of the images through each one, and then each block's: the last image begun before its end.
            std::uint64_t through = 0;
            for (const PromptImage& image : data->images) {
                check_control(&control, "prefix preparation");
                through = image_prefix_key(through, image);
                data->image_prefix_keys.push_back(through);
            }
            data->block_extras.resize(blocks);
            std::size_t next = 0;
            for (std::size_t block = 0; block < blocks; ++block) {
                const std::uint64_t end = static_cast<std::uint64_t>(block + 1) * pc::kBlockTokens;
                while (next < data->images.size() && data->images[next].first_token < end) { ++next; }
                data->block_extras[block] = next == 0 ? 0 : data->image_prefix_keys[next - 1];
            }
        }
        data->block_hashes = pc::block_lookup_hashes(data->token_ids, data->block_extras);
        data->tap_hints    = impl_->tap_hints(data->token_ids);
    }
    if (impl_->listings) {
        check_control(&control, "copy sources");
        data->listings = runtime::speculative::message_listings(
            input.messages, impl_->max_context, runtime::speculative::ListingText::JsonString, [&](std::string_view text, std::size_t most) {
                return impl_->tokenizer->encode(text, {.parse_added_tokens = false, .max_tokens = most});
            });
        data->records = runtime::speculative::record_sources<text::Tokenizer>(input.messages, impl_->tokenizer);
    }
    data->stats.seconds          = std::chrono::duration<double>(Clock::now() - start).count();
    data->stats.tokenize_seconds = std::chrono::duration<double>(encoded - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    // A count-only contract, as Qwen's: the prompt is measured whatever the generation context (the caller sizes a prompt
    // it means to shorten); the request's deadline and cancellation still bound the work (DR-790).
    std::vector<const OwnedMedia*> media;
    const Rendered rendered = impl_->render(input, std::numeric_limits<std::size_t>::max(), media, &control);
    check_control(&control, "prompt preparation");
    std::size_t total = rendered.ids.size();
    if (!media.empty()) {
        impl_->check_placeholders(rendered.ids, media.size());
        total -= media.size();
        for (const std::int32_t c : impl_->geometry_cells(media, &control)) { total += static_cast<std::size_t>(c); }
    }
    return static_cast<std::uint32_t>(std::min<std::size_t>(total, std::numeric_limits<std::uint32_t>::max()));
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->vision) { return {}; }
    const std::uint64_t cell = impl_->vision->cell();
    return {.prompt_tokens = impl_->max_context,
            .token_edge    = static_cast<std::uint32_t>(cell),
            .min_pixels    = cell * cell,
            .max_pixels    = static_cast<std::uint64_t>(impl_->max_cells) * cell * cell};
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(), .max_context = impl_->max_context});
    }
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " + std::to_string(token));
        }
    }
    auto data       = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    data->reusable  = allow_prefix_identity;
    if (allow_prefix_identity) {
        data->block_hashes = runtime::prefix_cache::block_lookup_hashes(data->token_ids, {});
        data->tap_hints    = impl_->tap_hints(data->token_ids);
    }
    data->stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    // A marker's text encodes as the marker (Engine::tokenize_text, as Qwen's frontend): a /v1/score continuation can
    // spell Inkling's answer opener.
    const std::vector<int> ids = impl_->tokenizer->encode(text);
    return {ids.begin(), ids.end()};
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const { return impl_->tokenizer->decode(token_ids); }

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode_bytes(token_ids);
}

std::uint32_t Frontend::thinking_close_tokens() const noexcept {
    return inkling2::thinking_close_tokens(impl_->thinking_control->size());
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    // A text chat's ids (Engine::tokenize_chat, as Qwen's frontend): an image's placeholder is not a token stream
    // without its patches, so media is refused rather than expanded from geometry.
    std::vector<const OwnedMedia*> media;
    Rendered rendered = impl_->render(input, std::numeric_limits<std::size_t>::max(), media);
    if (!media.empty()) { throw std::invalid_argument("tokenize_chat renders text chats"); }
    ChatTokens out;
    out.generated.resize(rendered.ids.size(), 0);
    bool inside        = false;
    std::size_t closed = 0; // assistant turns found, through their end-of-turn token
    for (std::size_t i = 0; i < rendered.ids.size(); ++i) {
        const TokenId id = rendered.ids[i];
        if (id == impl_->markers.message_model) { inside = true; }
        out.generated[i] = inside ? 1 : 0;
        if (id == impl_->markers.end_of_turn) {
            closed += inside ? 1U : 0U;
            inside = false;
        }
    }
    // A conversation with assistant messages whose turns the render does not show (a custom template without the
    // family's delimiters) has no mask: say so rather than report an all-zero one as verified (RX-1106; DR-780).
    if (inside) { ++closed; } // a final turn left open (a continuation) is found too
    const bool has_assistant = std::any_of(input.messages.begin(), input.messages.end(), [](const ChatMessage& message) {
        return message.role == ChatRole::Assistant;
    });
    if (has_assistant && closed == 0) {
        out.generated.assign(rendered.ids.size(), 0);
        out.generated_marked = false;
    }
    // PromptOptions::open_answer: the rendered answer opener (<|message_model|><|content_text|>) is prompt text, the
    // reply's first token follows it.
    if (input.options.open_answer && out.generated.size() >= 2) {
        out.generated[out.generated.size() - 1] = 0;
        out.generated[out.generated.size() - 2] = 0;
    }
    out.ids = std::move(rendered.ids);
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output, const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("output session needs a prepared prompt"); }
    // The constrained route (constraints.h): a content constraint, a tool policy, or both.
    const std::optional<ToolPolicy> tools = select_tool_policy(prompt.data().tools.get(), tool_choice, constraint.has_value());
    const std::uint32_t continued = prompt.data().continued_from;
    if (prompt.data().answer_opened && continued == 0 && (constraint || tools)) {
        // The grammars frame a whole turn; a prompt that opened the answer (/v1/decide) takes token constraints only.
        throw std::invalid_argument("a prompt that opens the answer takes no output constraint or tool policy");
    }
    std::shared_ptr<text::GrammarSession> matcher;
    if (constraint || tools) {
        const RequestErrorKind kind =
            tools ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const RequestErrorSource source = tools ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        // The grammar's end is the model's stop token, and its language the decoded text.
        if (!caller_stop.token_ids.empty() || !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(kind, "constraints require default EOS, text output, no custom stops, and one output language",
                               {}, source);
        }
        try {
            // A new grammar's token-mask compile runs beside the prefill (GrammarCompiler::Compile::Deferred). Before a continued
            // message it is made now: the message is the turn's beginning, which the grammar reads and may refuse.
            matcher = compile_turn_grammar(impl_->grammars(), impl_->markers, constraint, tools ? &*tools : nullptr,
                                           continued == 0 ? text::GrammarCompiler::Compile::Deferred : text::GrammarCompiler::Compile::Now);
            if (continued != 0) {
                try {
                    matcher->accept(std::span<const TokenId>(prompt.data().token_ids).subspan(continued));
                } catch (const std::logic_error&) {
                    throw RequestError(kind, "the continued assistant message is not a beginning of an answer under this output constraint", {}, source);
                }
                matcher->confirm();
            }
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what(), {}, source);
        }
    }
    OutputSession::Settings settings;
    settings.tokenizer        = impl_->tokenizer;
    settings.markers          = impl_->markers;
    settings.policy           = impl_->merge(caller_stop);
    settings.output           = output;
    settings.thinking         = thinking;
    settings.thinking_control = impl_->thinking_control;
    // tool_choice none: the turn makes no call (its grammar has none, or, free, a call is text).
    settings.tools         = tool_choice.mode == ToolChoiceMode::None ? nullptr : prompt.data().tools;
    settings.grammar       = std::move(matcher);
    settings.json_answer   = constraint && text::is_json(constraint->kind);
    settings.answer_opened = prompt.data().answer_opened;
    settings.constrained_calls = tools.has_value() && settings.tools != nullptr;
    // Calls written in the XML notation the model drifts into (candidates JC-01: 18 of 50 calls on Basalt #540's
    // probe): the turn's callable tools (the policy's, or every declared one when the calls are free), strict ones
    // left out.
    if (settings.tools != nullptr) {
        for (const DeclaredTool& tool : tools ? tools->tools : settings.tools->tools) {
            if (!tool.strict) { settings.notation_tools.push_back(tool); }
        }
        settings.parallel_calls = tool_choice.parallel;
    }
    return OutputSession(std::move(settings));
}

void Frontend::warm_constraints() const { (void)impl_->grammars(); }

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }

} // namespace infernix::models::inkling2
