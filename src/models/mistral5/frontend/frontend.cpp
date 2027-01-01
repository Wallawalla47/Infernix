#include "models/mistral5/frontend/frontend.h"

#include "models/mistral5/frontend/chat_template.h"

#include "models/digest.h"
#include "models/media_cache.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/speculative/ngram_listings.h"
#include "models/tool_drafts.h"
#include "models/mistral5/frontend/python_json.h"
#include "models/output_text.h"
#include "text/grammar.h"
#include "text/json_input.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Json  = nlohmann::ordered_json; // a tool's parameter schema keeps its order (the constrained route's)
using Clock = std::chrono::steady_clock;

[[noreturn]] void refuse_reasoning_off() {
    throw std::invalid_argument("Mistral 5 has no reasoning-off mode: reasoning_effort \"none\" and thinking off are "
                                "refused; use reasoning_effort \"low\", its fastest effort");
}

Effort model_effort(ReasoningEffort effort) {
    switch (effort) {
    case ReasoningEffort::None:
        refuse_reasoning_off();
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Low:
        return Effort::Low;
    case ReasoningEffort::Medium:
    case ReasoningEffort::High:
        return Effort::High;
    case ReasoningEffort::XHigh:
    case ReasoningEffort::Max:
        return Effort::Max;
    }
    throw std::invalid_argument("unknown reasoning effort");
}

std::optional<ReasoningEffort> effort_named(std::string_view name) {
    for (const ReasoningEffort effort : {ReasoningEffort::None, ReasoningEffort::Minimal, ReasoningEffort::Low,
                                         ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh,
                                         ReasoningEffort::Max}) {
        if (reasoning_effort_name(effort) == name) { return effort; }
    }
    return std::nullopt;
}

Json parse_object(std::string_view json, std::string_view what) {
    Json value;
    try {
        value = text::parse_ordered_json(json);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string(what) + " is not valid JSON: " + error.what());
    }
    if (!value.is_object()) { throw std::invalid_argument(std::string(what) + " must be a JSON object"); }
    return value;
}

constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    return state ^ (state >> 31U);
}

// The bits of every processed pixel, which are all the model reads of an image.
std::uint64_t pixel_key(const std::vector<float>& pixels) {
    std::uint64_t key = pixels.size();
    std::size_t i     = 0;
    for (; i + 2 <= pixels.size(); i += 2) {
        key = mix64(key, std::uint64_t{std::bit_cast<std::uint32_t>(pixels[i])} |
                             std::uint64_t{std::bit_cast<std::uint32_t>(pixels[i + 1])} << 32U);
    }
    if (i < pixels.size()) { key = mix64(key, std::bit_cast<std::uint32_t>(pixels[i])); }
    return key;
}

// The prefix key `cumulative` extended by an image: its placement, its grid and its pixels.
std::uint64_t image_prefix_key(std::uint64_t cumulative, const PromptImage& image) {
    std::uint64_t key = mix64(cumulative == 0 ? 0x6d69737472616c35ULL : cumulative, image.first_token);
    key               = mix64(key, static_cast<std::uint32_t>(image.image->grid.rows));
    key               = mix64(key, static_cast<std::uint32_t>(image.image->grid.cols));
    return mix64(key, image.image->pixel_key);
}

// The media cache's images (models/media_cache.h): an image's encoded bytes and the grid it is resized to decide its
// pixels, whatever cap or budget chose that grid.
struct ImageCacheTraits {
    struct Key {
        Sha256Digest digest{};
        std::int32_t rows = 0, cols = 0;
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
    using Media = std::shared_ptr<const ProcessedImage>;
    [[nodiscard]] static std::size_t bytes(const Media& image) {
        if (!image) { throw std::logic_error("a prepared image has no pixels"); }
        return ProcessedImage::pixel_bytes(image->grid);
    }
    // An image's errors are its own: each request's size limits are judged on the geometry, before any build.
    [[nodiscard]] static bool producer_error(const std::exception_ptr&) noexcept { return false; }
};
using ImageCache = MediaCache<ImageCacheTraits>;

// A cancelled or expired request stops at the next stage boundary (as the other frontends).
void check_control(const PreparationControl* control, std::string_view stage) {
    if (control == nullptr) { return; }
    if (control->cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled during " + std::string(stage));
    }
    if (control->deadline != Clock::time_point{} && Clock::now() >= control->deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "inference request expired during " + std::string(stage));
    }
}

[[noreturn]] void context_exceeded(std::size_t tokens, std::uint32_t max_context) {
    throw RequestError(ContextLengthDetails{.prompt_tokens = tokens, .max_context = max_context, .exact = true});
}

} // namespace

Effort resolve_effort(const PromptOptions& options) {
    std::optional<ReasoningEffort> effort = options.reasoning_effort;
    std::optional<bool> thinking          = options.enable_thinking;
    if (!options.chat_template_kwargs_json.empty()) {
        // Mistral 5 has no chat template: the kwargs a client sends for a template's thinking switch are read here.
        const Json kwargs = parse_object(options.chat_template_kwargs_json, "chat_template_kwargs");
        for (const auto& [key, value] : kwargs.items()) {
            if (key == "reasoning_effort") {
                if (!value.is_string()) {
                    throw std::invalid_argument("chat_template_kwargs reasoning_effort must be an effort name");
                }
                const auto named = effort_named(value.get<std::string>());
                if (!named) {
                    throw std::invalid_argument("chat_template_kwargs reasoning_effort is not an effort name: " +
                                                value.get<std::string>());
                }
                if (!effort) { effort = named; }
            } else if (key == "enable_thinking") {
                if (!value.is_boolean()) { throw std::invalid_argument("chat_template_kwargs enable_thinking must be a boolean"); }
                if (!thinking) { thinking = value.get<bool>(); }
            } else {
                throw std::invalid_argument("Mistral 5 has no chat template: chat_template_kwargs takes reasoning_effort "
                                            "and enable_thinking only, not " +
                                            key);
            }
        }
    }
    // An opened answer's empty [THINK] block is how /v1/decide turns reasoning off (owner decision 2026-12-18): its
    // setting is then low, the fastest effort.
    const bool off = thinking == false || effort == ReasoningEffort::None;
    if (options.open_answer && off) { return Effort::Low; }
    if (thinking == false) { refuse_reasoning_off(); }
    return effort ? model_effort(*effort) : Effort::High;
}

struct Frontend::Impl {
    std::shared_ptr<const text::Tokenizer> tokenizer;
    mistral5::ChatTokens tokens;
    std::optional<ChatTemplate> tmpl; // --chat-template
    OutputMarkers markers;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::uint32_t max_context = 0;
    mutable runtime::speculative::ListingCache listing_cache;
    bool listings             = false; // FrontendOptions::listings
    std::optional<VisionConfig> vision; // images accepted
    std::uint32_t max_cells = 0;        // an image's budget of cells
    std::shared_ptr<ImageCache> image_cache; // with vision

    // A prompt's images as the request holds them: each image part, in message and part order (ChatRequest::images),
    // and its grid.
    struct Images {
        std::vector<const OwnedMedia*> media;
        std::vector<ImageGrid> grids;
    };

    Impl(const FrontendResources& resources, const FrontendOptions& options)
        : tokenizer(resources.tokenizer), max_context(options.max_context), listings(options.listings), vision(options.vision),
          max_cells(options.vision_max_cells), grammar_cache_bytes(options.grammar_cache_bytes) {
        if (tokenizer == nullptr) { throw std::invalid_argument("mistral5 frontend: no tokenizer"); }
        if (max_context == 0) { throw std::invalid_argument("frontend max_context must be nonzero"); }
        tokens  = mistral5::ChatTokens::of(*tokenizer);
        if (!options.chat_template.empty()) { tmpl.emplace(*tokenizer, tokens, options.chat_template); }
        if (vision) {
            if (max_cells == 0) { throw std::invalid_argument("mistral5 frontend: the image budget must be positive"); }
            if (vision->image_token != tokens.img || vision->image_break_token != tokens.img_break ||
                vision->image_end_token != tokens.img_end) {
                throw std::invalid_argument("mistral5 frontend: the vision config's image ids are not the tokenizer's");
            }
            // The most one request's images take: a context full of cells. Requests prepare together only while
            // their images fit the live bytes side by side, so none waits for bytes another preparing one holds.
            const ImageGrid cell{.cols = 1, .rows = 1, .cell = static_cast<std::int32_t>(vision->patch * vision->merge)};
            const std::uint64_t request = std::uint64_t{max_context} * ProcessedImage::pixel_bytes(cell);
            image_cache = std::make_shared<ImageCache>(
                options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads,
                static_cast<std::size_t>(std::min<std::uint64_t>(request, options.media_live_bytes)));
        }
        markers = {.think      = tokens.think,
                   .think_end  = tokens.think_end,
                   .tool_calls = tokens.tool_calls,
                   .args       = tokens.args,
                   .eos        = tokens.eos};
        defaults.token_ids = {tokens.eos};
        // The model card's one recommendation, for every effort: temperature 1, top_p 1, min_p 0.005, no top-k limit.
        const SamplingPreset preset{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
        sampling = {.thinking = preset, .non_thinking = preset, .full_vocabulary = true};
        std::vector<TokenId> control;
        if (!options.thinking_budget_message.empty()) {
            for (const int token : tokenizer->encode(options.thinking_budget_message, {.parse_added_tokens = false})) {
                control.push_back(token);
            }
        }
        control.push_back(tokens.think_end);
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));
    }

    // The prompt's images, built in parallel or taken from the cache, in prompt order.
    [[nodiscard]] std::vector<PromptImage> prepare_images(const std::vector<ImageSpan>& spans, const Images& media,
                                                          const PreparationControl& control,
                                                          PromptPreparationStats& stats) const {
        const auto start = Clock::now();
        std::vector<ImageCacheTraits::Key> keys;
        keys.reserve(spans.size());
        std::vector<std::size_t> first; // the first image that is the same: itself, unless it comes again
        first.reserve(spans.size());
        std::uint64_t needed = 0;
        std::vector<std::span<const std::uint8_t>> sources;
        for (const ImageSpan& span : spans) { sources.emplace_back(media.media[span.source]->bytes); }
        const std::vector<Sha256Digest> digests = sha256_each(sources, [&] { check_control(&control, "image preparation"); });
        for (const ImageSpan& span : spans) {
            const ImageGrid& grid = media.grids[span.source];
            ImageCacheTraits::Key key{.digest = digests[keys.size()], .rows = grid.rows, .cols = grid.cols};
            // A repeated image is held once, whether the cache keeps it or not: the request never waits for bytes it holds itself.
            first.push_back(static_cast<std::size_t>(std::find(keys.begin(), keys.end(), key) - keys.begin()));
            if (first.back() == keys.size()) { needed += ProcessedImage::pixel_bytes(grid); }
            keys.push_back(key);
        }
        if (needed > image_cache->live_capacity_bytes()) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "the request's images take " + std::to_string(needed >> 20U) +
                                   " MiB once processed, more than the server's limit of " +
                                   std::to_string(image_cache->live_capacity_bytes() >> 20U) + " MiB (--media-live-mib)");
        }
        const MediaPreparationPermit permit = image_cache->acquire_request(control);
        // The builds read this frame and the request's media: on every exit the ones this request started are stopped
        // and waited for. Another request's are left alone.
        std::atomic<bool> stop{false};
        PreparationControl worker = control;
        worker.cancellation =
            CancellationView([&] { return stop.load(std::memory_order_relaxed) || control.cancellation.requested(); });
        std::vector<ImageCache::Pending> pending;
        pending.reserve(spans.size());
        struct Owned {
            const ImageCache& cache;
            std::atomic<bool>& stop;
            const std::vector<ImageCache::Pending>& pending;
            ~Owned() {
                stop.store(true, std::memory_order_relaxed);
                for (const auto& item : pending) { cache.settle(item); }
            }
        } const owned{*image_cache, stop, pending};
        const auto builder = [&](std::size_t index) -> ImageCache::Builder {
            return [this, &worker, &item = *media.media[spans[index].source], &grid = media.grids[spans[index].source]] {
                auto image = image_cache->allocate<ProcessedImage>(ProcessedImage::pixel_bytes(grid), worker,
                                                                   [] { return std::make_unique<ProcessedImage>(); });
                *image = process_image(item, *vision, max_cells, [&] { check_control(&worker, "image preparation"); });
                if (!(image->grid == grid)) {
                    throw std::logic_error("mistral5 frontend: an image's decoded grid differs from its probe's");
                }
                image->pixel_key = pixel_key(image->pixels);
                return std::shared_ptr<const ProcessedImage>(std::move(image));
            };
        };
        for (std::size_t i = 0; i < spans.size(); ++i) {
            pending.push_back(first[i] == i ? image_cache->begin_prepare(keys[i], worker, builder(i)) : ImageCache::Pending{});
        }
        MediaCacheRequestStats cached;
        std::vector<PromptImage> out;
        out.reserve(spans.size());
        for (std::size_t i = 0; i < spans.size(); ++i) {
            std::shared_ptr<const ProcessedImage> image;
            if (first[i] != i) {
                image = out[first[i]].image;
                ++cached.hits;
                cached.reused_patch_bytes += ProcessedImage::pixel_bytes(image->grid);
            }
            while (!image) {
                try {
                    image = image_cache->await(pending[i], control, cached);
                } catch (const MediaFlightAbandoned&) { // the request it waited on gave up: build it here
                    pending[i] = image_cache->begin_prepare(keys[i], worker, builder(i));
                }
            }
            const ImageSpan& span = spans[i];
            if (span.length != image->grid.tokens() ||
                (!out.empty() && span.begin < out.back().first_token + out.back().tokens)) {
                throw std::logic_error("mistral5 frontend: an image's span differs from its grid's");
            }
            const auto cells = static_cast<std::uint64_t>(image->grid.cells());
            stats.media_bytes += media.media[span.source]->bytes.size();
            stats.raw_patches += cells * vision->merge * vision->merge;
            stats.vision_tokens += cells;
            stats.patch_bytes += ProcessedImage::pixel_bytes(image->grid);
            out.push_back({.first_token = static_cast<std::uint32_t>(span.begin),
                           .tokens      = static_cast<std::uint32_t>(span.length),
                           .image       = std::move(image)});
        }
        stats.media_items                   = out.size();
        stats.media_cache_hits              = cached.hits;
        stats.media_cache_misses            = cached.misses;
        stats.media_singleflight_waits      = cached.singleflight_waits;
        stats.built_patch_bytes             = cached.built_patch_bytes;
        stats.reused_patch_bytes            = cached.reused_patch_bytes;
        stats.media_preprocess_work_seconds = cached.build_seconds;
        stats.media_preprocess_seconds      = std::chrono::duration<double>(Clock::now() - start).count();
        return out;
    }

    // The messages as the encoding takes them; nothing when it takes them as they are. A media part of a copy keeps its
    // kind alone (the encoding reads the image's grid).
    //   - Tools a message loads (MessagePartKind::LoadedTools) become text: [AVAILABLE_TOOLS] stands once, before the first
    //     user message, so later declarations are written where they arrive, in that block's JSON.
    // The native encoding (the reference's validation) refuses histories that the APIs accept (docs/serving.md):
    //   - A system message after a reply or a tool result, and the tool results a conversation begins with (a trimmed one),
    //     keep their text and place under the user role.
    //   - A reply without text, reasoning or calls (one that was only thinking, which its client did not keep) is left out.
    //   - Calls and results without an id (the legacy function calls) are paired in their order. The encoding writes no id.
    //   - A call without a result gets an empty one. When a new reply is to follow a reply, an empty user message stands
    //     between them. The last message is left alone where it is itself what the caller asks about.
    [[nodiscard]] std::vector<ChatMessage> adapted(const PromptInput& input, bool whole_chat) const {
        const std::vector<ChatMessage>& messages = input.messages;
        const bool new_turn = !whole_chat && input.options.continuation == PromptContinuationMode::NewAssistantTurn;
        std::vector<ChatMessage> out;
        std::vector<std::size_t> dropped;
        std::vector<std::pair<std::size_t, ChatMessage>> added; // each before the message of that index
        const auto copy = [&](std::size_t i) -> ChatMessage& {
            if (out.empty()) {
                out.reserve(messages.size());
                for (const ChatMessage& m : messages) {
                    ChatMessage& target     = out.emplace_back();
                    target.role             = m.role;
                    target.reasoning_content = m.reasoning_content;
                    target.tool_calls       = m.tool_calls;
                    target.tool_call_id     = m.tool_call_id;
                    for (const MessagePart& part : m.parts) {
                        MessagePart& kept = target.parts.emplace_back();
                        kept.kind         = part.kind;
                        kept.text         = part.text;
                        kept.media.kind   = part.media.kind;
                    }
                }
            }
            return out[i];
        };
        struct Call {
            std::string id;
            bool named = true;
        };
        std::vector<Call> open; // the last reply's calls without a result so far
        std::size_t unnamed   = 0;
        const auto close_calls = [&](std::size_t at) {
            // A whole chat may end with calls nobody answered: only a later reply asks for their results.
            if (open.empty() ||
                (whole_chat && std::none_of(messages.begin() + static_cast<std::ptrdiff_t>(at), messages.end(),
                                            [](const ChatMessage& later) { return later.role == ChatRole::Assistant; }))) {
                return;
            }
            for (Call& call : open) {
                added.emplace_back(at, ChatMessage{.role         = ChatRole::Tool,
                                                   .parts        = {MessagePart{.text = {}}},
                                                   .tool_call_id = std::move(call.id)});
            }
            open.clear();
        };
        bool begun = false;               // a user message or a reply came
        std::optional<ChatRole> previous; // as encoded
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const ChatMessage& message = messages[i];
            for (std::size_t p = 0; p < message.parts.size(); ++p) {
                if (message.parts[p].kind != MessagePartKind::LoadedTools) { continue; }
                MessagePart& part = copy(i).parts[p];
                const bool apart  = std::any_of(message.parts.begin(), message.parts.begin() + static_cast<std::ptrdiff_t>(p),
                                                [](const MessagePart& before) {
                                                   return before.kind != MessagePartKind::Text || !before.text.empty();
                                               });
                part.kind = MessagePartKind::Text;
                part.text = (apart ? "\n\n" : "") + std::string("These tools are now also available:\n") +
                            available_tools_json(message.parts[p].tool_jsons);
            }
            if (tmpl) { continue; }
            if (empty_reply(message) && (new_turn || i + 1 != messages.size())) {
                dropped.push_back(i);
                continue;
            }
            switch (message.role) {
            case ChatRole::System:
            case ChatRole::Developer:
                close_calls(i);
                if (previous == ChatRole::Assistant || previous == ChatRole::Tool) { copy(i).role = ChatRole::User; }
                break;
            case ChatRole::User:
                close_calls(i);
                begun = true;
                break;
            case ChatRole::Assistant:
                if (previous == ChatRole::Tool) { close_calls(i); } // after a reply it is the same turn's
                for (std::size_t c = 0; c < message.tool_calls.size(); ++c) {
                    Call call{.id = message.tool_calls[c].id};
                    if (call.id.empty()) {
                        call = {.id = "call without an id " + std::to_string(++unnamed), .named = false};
                        copy(i).tool_calls[c].id = call.id;
                    }
                    open.push_back(std::move(call));
                }
                begun = true;
                break;
            case ChatRole::Tool: {
                if (!begun) {
                    copy(i).role = ChatRole::User;
                    break;
                }
                const auto call = std::find_if(open.begin(), open.end(), [&](const Call& c) {
                    return message.tool_call_id.empty() ? !c.named : c.id == message.tool_call_id;
                });
                if (call == open.end()) { break; } // refused by the validation
                if (!call->named) { copy(i).tool_call_id = call->id; }
                open.erase(call);
                break;
            }
            }
            previous = out.empty() ? message.role : out[i].role;
        }
        if (new_turn && !open.empty()) {
            close_calls(messages.size());
        } else if (new_turn && previous == ChatRole::Assistant) {
            added.emplace_back(messages.size(), ChatMessage{.role = ChatRole::User, .parts = {MessagePart{.text = {}}}});
        }
        if (dropped.empty() && added.empty()) { return out; }
        (void)copy(0);
        std::vector<ChatMessage> kept;
        auto drop = dropped.begin();
        auto add  = added.begin();
        for (std::size_t i = 0; i <= out.size(); ++i) {
            for (; add != added.end() && add->first == i; ++add) { kept.push_back(std::move(add->second)); }
            if (drop != dropped.end() && *drop == i) {
                ++drop;
            } else if (i < out.size()) {
                kept.push_back(std::move(out[i]));
            }
        }
        return kept;
    }

    [[nodiscard]] static bool empty_reply(const ChatMessage& message) {
        return message.role == ChatRole::Assistant && message.reasoning_content.empty() && message.tool_calls.empty() &&
               std::all_of(message.parts.begin(), message.parts.end(), [](const MessagePart& part) {
                   return part.kind == MessagePartKind::Text && part.text.empty();
               });
    }

    // The request's ids and generated flags. Next-turn history (the Engine's idle prefill of a finished turn): the
    // messages end with the reply, and probe messages follow it as the next request will (one empty tool result per call
    // when the reply calls tools, else an empty user message); the ids are cut after the probe's opener, [TOOL_RESULTS]
    // or [INST], the reply's last state then being where the next request departs.
    // `whole_chat`: tokenize_chat's chat, validated as a whole (chat_encoding.h). The images' grids come from their
    // geometry (no pixel decode); `images`, when given, receives them with their media.
    [[nodiscard]] Encoded encode(const PromptInput& input, const PreparationControl* control, bool whole_chat = false,
                                 Images* images = nullptr) const {
        check_control(control, "prompt preparation");
        const PromptOptions& options = input.options;
        if (options.open_answer && options.continuation != PromptContinuationMode::NewAssistantTurn) {
            throw std::invalid_argument("Mistral 5 opens the answer of a new assistant turn only");
        }
        Images found;
        for (const ChatMessage& message : input.messages) {
            for (const MessagePart& part : message.parts) {
                if (part.kind != MessagePartKind::Media) { continue; }
                if (!vision) { throw RequestError(RequestErrorKind::InvalidMedia, "Mistral 5 takes images with --vision"); }
                check_control(control, "image geometry");
                const MediaGeometry size =
                    image_geometry(part.media, [control] { check_control(control, "image geometry"); }, images != nullptr);
                found.grids.push_back(request_grid(part.media, size, *vision, max_cells));
                found.media.push_back(&part.media);
            }
        }
        const std::vector<ChatMessage> changed    = adapted(input, whole_chat);
        const std::vector<ChatMessage>& messages  = changed.empty() ? input.messages : changed;
        ChatRequest request{.messages   = messages,
                            .tool_jsons = options.tool_jsons,
                            .effort     = resolve_effort(options),
                            .whole_chat = whole_chat,
                            .images     = found.grids};
        // The json_schema model setting: a JSON schema format's own schema, or any object or array for a JSON object.
        if (const auto& format = options.response_format) {
            if (format->kind == OutputConstraintKind::JsonSchema) {
                request.json_schema = format->source;
            } else if (format->kind == OutputConstraintKind::JsonObject) {
                request.json_schema = std::string(kJsonObjectSchema);
            } else {
                throw std::invalid_argument("a response format is a JSON object or a JSON schema");
            }
        }
        std::vector<ChatMessage> probed;
        const bool history = options.continuation == PromptContinuationMode::NextTurnHistory;
        if (options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
            request.continue_final = true;
        } else if (history) {
            if (input.messages.empty() || input.messages.back().role != ChatRole::Assistant) {
                throw std::invalid_argument("next-turn history requires messages ending with an assistant reply");
            }
            probed = messages;
            const ChatMessage reply = probed.back();
            if (reply.tool_calls.empty()) {
                probed.push_back(ChatMessage{.role = ChatRole::User, .parts = {MessagePart{.text = {}}}});
            } else {
                for (const ToolCall& call : reply.tool_calls) {
                    probed.push_back(
                        ChatMessage{.role = ChatRole::Tool, .parts = {MessagePart{.text = {}}}, .tool_call_id = call.id});
                }
            }
            request.messages = probed;
        }
        Encoded out;
        out.effort = request.effort;
        const std::vector<int> ids =
            tmpl ? tmpl->encode(request, &out.generated, &out.images,
                                [control] { check_control(control, "chat template"); })
                 : encode_chat(*tokenizer, tokens, request, &out.generated, &out.images);
        out.ids.assign(ids.begin(), ids.end());
        if (history) {
            // The reply is the last assistant span: its end is the probe's opener.
            const auto last = std::find(out.generated.rbegin(), out.generated.rend(), std::uint8_t{1});
            const auto end  = static_cast<std::size_t>(out.generated.rend() - last);
            const TokenId opener = input.messages.back().tool_calls.empty() ? tokens.inst : tokens.tool_results;
            if (last == out.generated.rend() || end >= out.ids.size() || out.ids[end] != opener) {
                throw std::logic_error("mistral5 frontend: the next turn does not open after the reply");
            }
            out.ids.resize(end + 1);
            out.generated.resize(end + 1);
            // The probe messages hold no image: every image lies before the cut.
            for (const ImageSpan& span : out.images) {
                if (span.begin + span.length > end) {
                    throw std::logic_error("mistral5 frontend: an image crosses the next turn's opener");
                }
            }
        }
        if (out.images.size() != found.grids.size()) {
            throw std::logic_error("mistral5 frontend: the encoding placed " + std::to_string(out.images.size()) +
                                   " of " + std::to_string(found.grids.size()) + " images");
        }
        if (images != nullptr) { *images = std::move(found); }
        if (options.open_answer) {
            // The answer's opener (owner decision 2026-12-18): the reply's reasoning, empty and closed, is prompt text,
            // so the next token is the answer's first.
            out.ids.insert(out.ids.end(), {tokens.think, tokens.think_end});
            out.generated.insert(out.generated.end(), 2, std::uint8_t{0});
        }
        return out;
    }

    // The prompt's tap hints: every message's start (an assistant message's first token included); the leading system
    // block's last message and its end; the model settings' start (the effort and response schema differ between
    // requests that share the system prompt and tools); and, when the prompt continues its final assistant message, that
    // message's start (where the next turn's history departs when its client re-renders the reply).
    [[nodiscard]] std::vector<runtime::prefix_cache::TapHint> tap_hints(std::span<const TokenId> ids,
                                                                        std::span<const std::uint8_t> generated,
                                                                        bool continued) const {
        using runtime::prefix_cache::TapHint;
        using runtime::prefix_cache::TapHintKind;
        std::vector<TapHint> out;
        std::vector<std::uint32_t> starts;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool opener = ids[i] == tokens.system || ids[i] == tokens.inst || ids[i] == tokens.tool_results ||
                                ids[i] == tokens.tools || ids[i] == tokens.settings;
            const bool reply  = !generated.empty() && generated[i] != 0 && (i == 0 || generated[i - 1] == 0);
            if (opener || reply) { starts.push_back(static_cast<std::uint32_t>(i)); }
        }
        for (const std::uint32_t s : starts) {
            if (s > 1) { out.push_back(TapHint{s, TapHintKind::MessageBoundary}); }
        }
        std::size_t leading = 0; // the leading system messages
        while (leading < starts.size() && ids[starts[leading]] == tokens.system) { ++leading; }
        if (leading > 0 && leading < starts.size()) {
            if (starts[leading - 1] > 1) { out.push_back(TapHint{starts[leading - 1], TapHintKind::Structural}); }
            out.push_back(TapHint{starts[leading], TapHintKind::Structural});
        }
        const auto settings = std::find(ids.begin(), ids.end(), tokens.settings);
        if (settings != ids.end() && settings - ids.begin() > 1) {
            out.push_back(TapHint{static_cast<std::uint32_t>(settings - ids.begin()), TapHintKind::Structural});
        }
        if (continued && !starts.empty() && generated[starts.back()] != 0 && starts.back() > 1) {
            out.push_back(TapHint{starts.back(), TapHintKind::GenerationOpener});
        }
        std::sort(out.begin(), out.end(), [](const TapHint& a, const TapHint& b) {
            return a.position != b.position ? a.position < b.position : a.kind < b.kind;
        });
        out.erase(std::unique(out.begin(), out.end(),
                              [](const TapHint& a, const TapHint& b) { return a.position == b.position && a.kind == b.kind; }),
                  out.end());
        return out;
    }

    // The calls a turn may make: the listed tools the conversation did not withdraw, then the deferred ones; any name
    // when the client keeps its own (as the other families' tool contract).
    [[nodiscard]] static std::shared_ptr<const PromptTools> tool_names(const PromptOptions& options) {
        auto tools  = std::make_shared<PromptTools>();
        tools->open = options.open_tool_names;
        std::size_t index = 0; // among every declaration, the deferred ones after the listed ones (error pointers)
        for (const auto* list : {&options.tool_jsons, &options.deferred_tool_jsons}) {
            const bool listed = list == &options.tool_jsons;
            for (const std::string& text : *list) {
                const Json tool = parse_object(text, "a tool declaration");
                const Json& fn  = tool.contains("function") ? tool.at("function") : tool;
                if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) {
                    throw std::invalid_argument("a tool declaration needs a string name");
                }
                const std::string name = fn.at("name").get<std::string>();
                const std::size_t declaration = index++;
                if (listed && std::find(options.withdrawn_tool_names.begin(), options.withdrawn_tool_names.end(), name) !=
                                  options.withdrawn_tool_names.end()) {
                    continue;
                }
                if (!tools->names.insert(name).second) { throw std::invalid_argument("two tools are named " + name); }
                DeclaredTool declared{.name = name, .declaration_index = declaration};
                if (fn.contains("parameters") && !fn.at("parameters").is_null()) {
                    declared.parameters = fn.at("parameters").dump();
                    tools->required.insert_or_assign(name, required_properties(fn.at("parameters")));
                }
                declared.strict = fn.contains("strict") && fn.at("strict").is_boolean() && fn.at("strict").get<bool>();
                if (options.declared_parameter_names && !declared.strict && fn.contains("parameters")) {
                    const auto& params = fn.at("parameters");
                    if (params.contains("properties") && params.at("properties").is_object()) {
                        for (const auto& item : params.at("properties").items()) {
                            declared.parameter_names.push_back(item.key());
                        }
                    }
                }
                tools->tools.push_back(std::move(declared));
            }
        }
        if (tools->names.empty() && !tools->open) { return nullptr; }
        return tools;
    }

    // The constraint compiler, built at its first use (warm_constraints builds it beside the Engine's startup).
    [[nodiscard]] text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler = make_grammar_compiler(*tokenizer, markers, defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
    std::size_t grammar_cache_bytes = 0;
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
    // The model writes its own [THINK] at every effort; a continued message holding reasoning alone starts in it.
    // An opened answer's reasoning is over: the turn's thinking controls have nothing to bound.
    PromptSummary out{.starts_in_reasoning = data_->reasoning_opened,
                      .opens_reasoning     = !data_->answer_opened,
                      .prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size())};
    out.has_media = !data_->images.empty();
    for (const PromptImage& image : data_->images) { out.media.push_back(image.image->source); }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    return data_ ? data_->stats : PromptPreparationStats{};
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
}

std::shared_ptr<const text::Tokenizer> load_tokenizer(std::string_view tekken_json) {
    return std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{.tokenizer_json = tekken_json, .pipeline = text::TokenizerPipeline::Tekken});
}

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options)
    : impl_(std::make_shared<const Impl>(resources, options)) {}

Frontend::Encoded Frontend::encode(const PromptInput& input) const { return impl_->encode(input, nullptr); }

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto start      = Clock::now();
    Impl::Images media;
    Encoded encoded       = impl_->encode(input, &control, false, &media);
    const auto tokenized  = Clock::now();
    check_control(&control, "prompt preparation");
    // The images' tokens are counted from their geometry: an overlong prompt fails before any pixel is decoded.
    if (encoded.ids.size() > impl_->max_context) { context_exceeded(encoded.ids.size(), impl_->max_context); }
    auto data = std::make_unique<PreparedPromptData>();
    if (!encoded.images.empty()) {
        data->images = impl_->prepare_images(encoded.images, media, control, data->stats);
    }
    data->tools         = impl_->tool_names(input.options);
    data->answer_opened = input.options.open_answer;
    if (!data->answer_opened && data->images.empty() && !input.messages.empty() &&
        input.options.continuation == PromptContinuationMode::NewAssistantTurn && input.messages.back().role == ChatRole::User) {
        data->history = ReplyHistory::Unknown;
        if (!data->tools && input.messages.size() >= 2) {
            const auto& reply = input.messages[input.messages.size() - 2];
            if (reply.role == ChatRole::Assistant && reply.tool_calls.empty() && !Impl::empty_reply(reply)) {
                data->history = reply.reasoning_content.empty() ? ReplyHistory::Answer : ReplyHistory::WithReasoning;
            }
        }
    }
    data->inst = impl_->tokens.inst;
    data->inst_end = impl_->tokens.inst_end;
    data->turn_end = impl_->tokens.eos;
    data->gate_thinking = !data->answer_opened && encoded.effort != Effort::Low;
    data->gateable = input.options.continuation != PromptContinuationMode::NextTurnHistory;
    const bool continued = input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    if (continued) {
        // The continued message's reasoning is open when its last [THINK] has no [/THINK] after it.
        const auto think = std::find(encoded.ids.rbegin(), encoded.ids.rend(), impl_->tokens.think);
        const auto close = std::find(encoded.ids.rbegin(), encoded.ids.rend(), impl_->tokens.think_end);
        data->reasoning_opened = think != encoded.ids.rend() && think < close && encoded.generated.back() != 0;
    }
    check_control(&control, "prefix preparation");
    data->tap_hints = impl_->tap_hints(encoded.ids, encoded.generated, continued);
    data->token_ids = std::move(encoded.ids);
    if (!data->images.empty()) {
        // An image's tokens are its grid's alone: each block carries the key of the images begun before its end.
        namespace pc = runtime::prefix_cache;
        std::uint64_t through = 0;
        for (auto& image : data->images) {
            check_control(&control, "prefix preparation");
            image.cumulative_key = through = image_prefix_key(through, image);
            data->media_exclusions.push_back(pc::media_exclusion(image.first_token, image.first_token + image.tokens));
        }
        data->block_extras.resize(data->token_ids.size() / pc::kBlockTokens);
        std::size_t next = 0;
        for (std::size_t block = 0; block < data->block_extras.size(); ++block) {
            const std::uint64_t end = static_cast<std::uint64_t>(block + 1) * pc::kBlockTokens;
            while (next < data->images.size() && data->images[next].first_token < end) { ++next; }
            data->block_extras[block] = next == 0 ? 0 : data->images[next - 1].cumulative_key;
        }
    }
    data->block_hashes = runtime::prefix_cache::block_lookup_hashes(data->token_ids, data->block_extras);
    if (impl_->listings) {
        check_control(&control, "copy sources");
        data->listings = runtime::speculative::message_listings(
            input.messages, impl_->max_context, runtime::speculative::ListingText::JsonString,
            [&](std::string_view text, std::size_t most) {
                return impl_->tokenizer->encode(text, {.parse_added_tokens = false, .max_tokens = most});
            }, &impl_->listing_cache);
        std::size_t remaining = impl_->max_context;
        for (const auto& source : data->listings) { remaining -= source.size(); }
        if (data->tools && remaining > 2) {
            const auto call = tool_drafts::last_call(input.messages, data->tools->tools,
                                                      [](const auto& tool) -> std::string_view { return tool.parameters; },
                                                      {.update_call = true, .object_fields = true,
                                                       .file_content = true, .query_fields = true});
            if (call) {
                // Match the v15 chat template. Only the framing inserts control
                // IDs. Data from the request is always encoded as ordinary text.
                const auto args = python_json::loads(call->arguments.dump());
                if (args) {
                    const auto encode = [&](std::string_view value) {
                        return impl_->tokenizer->encode(value, {.parse_added_tokens = false, .max_tokens = remaining});
                    };
                    auto tokens = encode(call->name);
                    const auto values = encode(python_json::dumps(*args));
                    if (2 + tokens.size() + values.size() <= remaining) {
                        tokens.insert(tokens.begin(), impl_->tokens.tool_calls);
                        tokens.push_back(impl_->tokens.args);
                        if (tokens.size() <= 128) { data->call_header = static_cast<std::uint16_t>(tokens.size()); }
                        tokens.insert(tokens.end(), values.begin(), values.end());
                        data->listings.insert(data->listings.begin(), std::move(tokens));
                    }
                }
            }
        }
        data->records = runtime::speculative::record_sources<text::Tokenizer>(input.messages, impl_->tokenizer);
    }
    data->stats.seconds          = std::chrono::duration<double>(Clock::now() - start).count();
    data->stats.tokenize_seconds = std::chrono::duration<double>(tokenized - start).count();
    return PreparedPrompt(std::move(data));
}

std::vector<std::uint32_t> PreparedPromptData::user_ends(std::size_t limit) const {
    std::vector<std::uint32_t> positions;
    bool user = false;
    for (std::size_t i = 0; i < std::min(limit, token_ids.size()); ++i) {
        if (token_ids[i] == inst) { user = true; }
        if (user && token_ids[i] == inst_end) {
            positions.push_back(static_cast<std::uint32_t>(i));
            user = false;
        }
    }
    return positions;
}

bool PreparedPromptData::can_restore(std::uint32_t frontier) const noexcept {
    for (const auto& span : media_exclusions) {
        if (frontier <= span.begin) { break; }
        if (frontier < span.end) { return false; }
    }
    return true;
}

void PreparedPromptData::include_draft_successors() {
    // Draft KV at t consumes the embedding at t+1. At a page
    // boundary this can be the first projected cell of a new image.
    block_extras = ledger_extras(token_ids, true);
    block_hashes = runtime::prefix_cache::block_lookup_hashes(token_ids, block_extras);
}

std::vector<std::uint64_t> PreparedPromptData::ledger_extras(std::span<const TokenId> tokens, bool drafts) const {
    constexpr std::size_t kBlock = runtime::prefix_cache::kBlockTokens;
    if (!drafts && images.empty()) { return {}; }
    std::vector<std::uint64_t> extras(tokens.size() / kBlock);
    std::size_t image = 0;
    for (std::size_t block = 0; block < extras.size(); ++block) {
        const auto next = (block + 1) * kBlock;
        if (drafts && next == tokens.size()) { break; }
        while (image < images.size() && images[image].first_token < next + drafts) { ++image; }
        const std::uint64_t pixels = image ? images[image - 1].cumulative_key : 0;
        const std::uint64_t successor = drafts ? static_cast<std::uint64_t>(tokens[next]) + 1 : 0;
        extras[block] = !drafts ? pixels : image ? mix64(pixels, successor) : successor;
    }
    return extras;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    const Encoded encoded = impl_->encode(input, &control);
    return static_cast<std::uint32_t>(std::min<std::size_t>(encoded.ids.size(), std::numeric_limits<std::uint32_t>::max()));
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) { context_exceeded(token_ids.size(), impl_->max_context); }
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " + std::to_string(token));
        }
    }
    auto data       = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    data->inst = impl_->tokens.inst;
    data->inst_end = impl_->tokens.inst_end;
    data->reusable  = allow_prefix_identity;
    if (allow_prefix_identity) {
        data->block_hashes = runtime::prefix_cache::block_lookup_hashes(data->token_ids, {});
        data->tap_hints    = impl_->tap_hints(data->token_ids, {}, false);
    }
    data->stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const std::vector<int> ids = impl_->tokenizer->encode(text);
    return {ids.begin(), ids.end()};
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const { return impl_->tokenizer->decode(token_ids); }

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode_bytes(token_ids);
}

std::uint32_t Frontend::thinking_close_tokens() const noexcept {
    return mistral5::thinking_close_tokens(impl_->thinking_control->size());
}

infernix::ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    // A whole chat: it may end with the model's finished reply (the reference's agnostic validation).
    Encoded encoded = impl_->encode(input, nullptr, true);
    return infernix::ChatTokens{.ids = std::move(encoded.ids), .generated = std::move(encoded.generated)};
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output, const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("output session needs a prepared prompt"); }
    const std::shared_ptr<const PromptTools>& tools = prompt.data().tools;
    // The constrained route (constraints.h): a content constraint, a tool policy, or both.
    const std::vector<DeclaredTool> none;
    const std::optional<ToolPolicy> policy = select_tool_policy(tools != nullptr ? tools->tools : none,
                                                                tools != nullptr && tools->open, tool_choice,
                                                                constraint.has_value());
    std::shared_ptr<text::GrammarSession> matcher;
    if ((constraint || policy) && prompt.data().answer_opened) {
        // The grammars frame a whole turn, reasoning first; an opened answer (/v1/decide) takes token constraints only.
        throw std::invalid_argument("a prompt that opens the answer takes no output constraint or tool policy");
    }
    if (constraint || policy) {
        const RequestErrorKind kind =
            policy ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const RequestErrorSource source = policy ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        // The grammar's end is the model's stop token, and its language the decoded text.
        if (!caller_stop.token_ids.empty() || !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(kind, "constraints require default EOS, text output, no custom stops, and one output language",
                               {}, source);
        }
        try {
            // A new grammar's token-mask compile runs beside the prefill (GrammarCompiler::Compile::Deferred).
            matcher = compile_turn_grammar(impl_->grammars(), impl_->markers, constraint, policy ? &*policy : nullptr,
                                           prompt.data().reasoning_opened, text::GrammarCompiler::Compile::Deferred);
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what(), {}, source);
        }
    }
    auto rules              = std::make_shared<ReplyRules>();
    // tool_choice none: the turn makes no call (its grammar has none, or, free, a call is text).
    rules->calls            = tools != nullptr && tool_choice.mode != ToolChoiceMode::None && !output.raw;
    rules->any_name         = tools != nullptr && tools->open;
    rules->name_max_length  = output.tool_name_max_length;
    rules->tolerant         = output.tolerant_tool_calls;
    rules->reasoning_opened = prompt.data().reasoning_opened;
    rules->constrained      = policy.has_value();
    if (tools != nullptr) {
        rules->names    = tools->names;
        rules->required = tools->required;
    }
    OutputSession::Settings settings;
    settings.tokenizer        = impl_->tokenizer;
    settings.markers          = impl_->markers;
    settings.policy           = impl_->merge(caller_stop);
    settings.output           = output;
    settings.thinking         = thinking;
    settings.thinking_control = impl_->thinking_control;
    settings.rules            = std::move(rules);
    settings.grammar          = std::move(matcher);
    settings.json_answer      = constraint && text::is_json(constraint->kind);
    settings.answer_opened    = prompt.data().answer_opened;
    return OutputSession(std::move(settings));
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->vision) { return {}; }
    // The reference caps each side, which an area cannot say: the budget is the square of the max side's whole cells, so
    // an image of whole cells within it enters unresized when neither side passes the max side (a longer one shrinks).
    const std::uint64_t cell = std::uint64_t{impl_->vision->patch} * impl_->vision->merge;
    const std::uint64_t side = impl_->vision->max_image_size / cell;
    const std::uint64_t cells = std::min<std::uint64_t>(impl_->max_cells, side * side);
    return {.prompt_tokens = impl_->max_context,
            .token_edge    = static_cast<std::uint32_t>(cell),
            .min_pixels    = cell * cell,
            .max_pixels    = cells * cell * cell};
}

MediaCacheSummary Frontend::media_cache_summary() const {
    return impl_->image_cache ? models::media_cache_summary(impl_->image_cache->stats()) : MediaCacheSummary{};
}

void Frontend::warm_constraints() const { (void)impl_->grammars(); }

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }

} // namespace infernix::models::mistral5
