#include "models/qwen3_5/frontend/frontend.h"

#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "text/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "runtime/speculative/ngram_listings.h"
#include "models/tool_drafts.h"
#include "text/unicode.h"
#include "text/grammar.h"
#include <mutex>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5 {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend;

// The canonical thinking control's text, which the template's reasoning close (ReasoningFormat::close) ends.
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.";

// The output phases are marked by the identity of these added tokens, so the tokenizer must hold
// each as an ordinary (non-special) added token: generation and constraints read them as text.
fi::OutputMarkerTokens output_marker_tokens(const text::Tokenizer& tokenizer) {
    const auto added_text_token = [&](std::string_view content) {
        const text::AddedToken* token = tokenizer.find_added_token(content);
        if (token == nullptr || token->special) {
            throw std::invalid_argument("Qwen tokenizer must define " + std::string(content) +
                                        " as an added non-special token");
        }
        return static_cast<TokenId>(token->id);
    };
    return fi::OutputMarkerTokens{.reasoning_close = added_text_token(fi::kReasoningCloseMarker),
                                  .tool_call       = added_text_token(fi::kToolCallOpen)};
}

// A tool grammar reads its free text and call openers as tokens, so the assistant prefix it
// continues is accepted as tokens: each `<tool_call>` the client spelled as the call opener, every
// other byte as its byte-level token, which keeps the prefix's exact bytes.
std::vector<std::int32_t> tool_continuation_tokens(const text::Tokenizer& tokenizer,
                                                   TokenId tool_call, std::string_view text) {
    std::vector<std::int32_t> tokens;
    tokens.reserve(text.size());
    for (std::size_t at = 0; at < text.size();) {
        if (text.substr(at).starts_with(fi::kToolCallOpen)) {
            tokens.push_back(tool_call);
            at += fi::kToolCallOpen.size();
            continue;
        }
        const int byte = tokenizer.byte_token_id(static_cast<std::uint8_t>(text[at]));
        if (byte < 0) {
            throw std::invalid_argument("Qwen tokenizer has no byte-level token for a continuation "
                                        "byte");
        }
        tokens.push_back(byte);
        ++at;
    }
    return tokens;
}
constexpr double kRescaleFactor = 1.0 / 255.0;
constexpr double kVideoFps      = 2.0;
constexpr int kVideoMinFrames   = 4;
constexpr int kVideoMaxFrames   = 768;

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource) {
    for (const char* flag : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"}) {
        if (config.contains(flag) && (!config[flag].is_boolean() || !config[flag].get<bool>())) {
            throw std::invalid_argument(std::string(resource) + "." + flag +
                                        " must be enabled for the compiled pixel pipeline");
        }
    }
    if (config.contains("resample") &&
        (!config["resample"].is_number_integer() || config["resample"].get<std::int64_t>() != 3)) {
        throw std::invalid_argument(std::string(resource) +
                                    ".resample must select bicubic interpolation");
    }
    if (require_integer(config, "patch_size", resource) != 16 ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

fi::ProcessorOptions processor_options(const FrontendResources& resources) {
    const Json image =
        parse_resource_json(resources.preprocessor_config_json, "preprocessor_config.json");
    const Json video = parse_resource_json(resources.video_preprocessor_config_json,
                                           "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json");
    validate_pixel_pipeline(video, "video_preprocessor_config.json");

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    fi::ProcessorOptions options;
    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    // Compared at full width: narrowing first would let 2^32 + 4 pass for 4 (RX-864).
    const std::int64_t min_frames =
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames);
    const std::int64_t max_frames =
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames);
    if (options.video_fps != kVideoFps || min_frames != kVideoMinFrames || max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }
    options.video_min_frames = kVideoMinFrames;
    options.video_max_frames = kVideoMaxFrames;
    // Qwen4's processor (processing_qwen4.py) splices a video's frame groups in place of the template's pad alone,
    // inside the template's own vision pair.
    options.video_keeps_wrapper = video.value("processor_class", std::string()) == "Qwen4VLProcessor";

    return options;
}

void validate_tokenizer_config(const FrontendResources& resources) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    if (tokenizer_config.value("add_bos_token", true) ||
        tokenizer_config.value("add_prefix_space", true)) {
        throw std::invalid_argument(
            "tokenizer_config.json does not match Qwen3.5 tokenizer prefix semantics");
    }
    if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
        tokenizer_config.at("pad_token").get<std::string>() != "<|endoftext|>") {
        throw std::invalid_argument(
            "tokenizer_config.json does not use the official <|endoftext|> pad token");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::filesystem::path& override_path) {
    validate_tokenizer_config(resources);
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    const auto config             = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (!override_path.empty()) {
        name = override_path.string();
        std::ifstream file(override_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    return fi::CompiledChatTemplate::resolve(source, std::move(name), std::move(tokens));
}

[[noreturn]] void throw_processor_error(const fi::ProcessorError& error) {
    switch (error.kind()) {
    case fi::ProcessorErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    case fi::ProcessorErrorKind::ContextLengthExceeded:
        if (error.context_length()) { throw RequestError(*error.context_length()); }
        throw RequestError(RequestErrorKind::ContextLengthExceeded, error.what());
    case fi::ProcessorErrorKind::InvalidMedia:
        throw RequestError(RequestErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown Qwen3.5 processor error kind");
}

[[noreturn]] void throw_context_length_exceeded(std::size_t counted, std::uint32_t max_context) {
    throw RequestError(fi::context_length_details(counted, max_context));
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        bool rendered = false; // an earlier part of the message renders content
        for (MessagePart& part : source.parts) {
            const bool renders = part.kind != MessagePartKind::Text || !part.text.empty();
            switch (part.kind) {
            case MessagePartKind::Text:
                target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
                break;
            case MessagePartKind::LoadedTools: {
                // Qwen's tool-section wording and framing, so a loaded definition reads like a listed one (after a
                // blank line when the message already renders something).
                std::string text = rendered ? "\n\n" : "";
                text += "You now also have access to the following functions:\n\n<tools>";
                for (const std::string& tool : part.tool_jsons) {
                    text += '\n';
                    text += tool;
                }
                text += "\n</tools>";
                target.parts.push_back(fi::ChatPart::text_part(std::move(text)));
                break;
            }
            case MessagePartKind::Media: {
                if (part.media.bytes.empty()) {
                    throw std::invalid_argument("frontend media input contains no owning bytes");
                }
                fi::MediaData media;
                media.source_name         = std::move(part.media.source_name);
                media.media_type          = std::move(part.media.media_type);
                media.bytes               = std::move(part.media.bytes);
                media.image_resize_policy = part.media.image_resize_policy;
                media.image_max_long_side = part.media.image_max_long_side;
                switch (part.media.kind) {
                case MediaKind::Image:
                    target.parts.push_back(fi::ChatPart::image(std::move(media)));
                    break;
                case MediaKind::Video:
                    target.parts.push_back(fi::ChatPart::video(std::move(media)));
                    break;
                default:
                    throw std::invalid_argument("frontend media kind is invalid");
                }
                break;
            }
            default:
                throw std::invalid_argument("frontend message-part kind is invalid");
            }
            rendered = rendered || renders;
        }
        result.push_back(std::move(target));
    }
    return result;
}

fi::ChatRenderOptions render_options(const PromptOptions& options,
                                     std::span<const PromptCacheMarker> cache_markers = {}) {
    fi::ChatRenderOptions rendered{.continuation              = options.continuation,
                                   .enable_thinking           = options.enable_thinking,
                                   .reasoning_effort          = options.reasoning_effort,
                                   .preserve_thinking         = options.preserve_thinking,
                                   .chat_template_kwargs_json = options.chat_template_kwargs_json,
                                   .add_vision_id             = options.add_vision_id,
                                   .tool_jsons                = options.tool_jsons};
    rendered.cache_markers.assign(cache_markers.begin(), cache_markers.end());
    return rendered;
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

// What the record predictor needs (record_sources, ngram_listings.h), from the Qwen processor's messages.
std::shared_ptr<const runtime::speculative::RecordSources> record_sources(const std::vector<fi::ChatMessage>& messages,
                                                                          const std::shared_ptr<const text::Tokenizer>& tokenizer) {
    std::vector<std::string_view> texts;
    for (const auto& message : messages) {
        for (const auto& part : message.parts) {
            if (part.kind == fi::ChatPartKind::Text) { texts.emplace_back(part.text); }
        }
    }
    return runtime::speculative::record_sources<text::Tokenizer>(texts, tokenizer);
}

// The request's live ngram index over its final prompt tokens and tool sources, built on the
// preparing thread so the Engine worker only moves it into the admitted request.
void build_ngram_index(PreparedPromptData& prompt) {
    auto index = std::make_unique<runtime::speculative::NgramProposer>(1U << 20, 1U << 19, /*lazy_storage=*/true);
    index->set_boundaries(prompt.ngram_boundaries);
    index->ingest(prompt.token_ids);
    for (const auto& source : prompt.ngram_sources) { index->ingest(source); }
    index->follow_records(prompt.records);
    prompt.ngram_index.index = std::move(index);
}

void assign_text_positions(PreparedPromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

VisionItem convert_vision_item(fi::VisionItem item) {
    VisionItem result;
    result.modality =
        item.modality == fi::Modality::Image ? PromptModality::Image : PromptModality::Video;
    result.grid = VisionGrid{.temporal = item.grid.t, .height = item.grid.h, .width = item.grid.w};
    result.source         = MediaGeometry{.width = item.source.width, .height = item.source.height};
    result.patch_begin    = item.patch_begin;
    result.patch_count    = item.patch_count;
    result.content_digest = item.content_digest;
    result.timestamps     = std::move(item.timestamps);
    result.token_spans.reserve(item.token_spans.size());
    for (const fi::TokenSpan span : item.token_spans) {
        result.token_spans.push_back(TokenSpan{.begin = span.begin, .count = span.count});
    }
    return result;
}

StopPolicy merge_stop_policy(const text::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)infernix::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatRole> roles) {
    std::uint32_t leading = 0;
    while (leading < roles.size() &&
           (roles[leading] == ChatRole::System || roles[leading] == ChatRole::Developer)) {
        ++leading;
    }
    return leading != 0 ? std::optional<std::uint32_t>(leading) : std::nullopt;
}

void validate_context_cache_hints(const ContextCacheHints& hints, std::size_t message_count,
                                  std::span<const PromptCacheMarker> rendered_markers,
                                  std::span<const std::optional<std::uint32_t>> cache_boundaries) {
    if (hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    if (cache_boundaries.size() != rendered_markers.size()) {
        throw std::logic_error("rendered cache marker count changed during preparation");
    }

    for (const PromptCacheMarker marker : hints.markers) {
        switch (marker.kind) {
        case PromptCacheMarkerKind::SharedStablePrefix:
        case PromptCacheMarkerKind::PrivateLongAnchor:
            break;
        default:
            throw std::invalid_argument("context cache marker kind is invalid");
        }
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count > message_count ||
                marker.leading_instruction_bytes != 0 || marker.after_tool_count != 0 ||
                marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache message marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count == 0 || marker.after_message_count > message_count ||
                marker.after_message_part_count == 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count != 0) {
                throw std::invalid_argument("context cache message-part marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes == 0 ||
                marker.after_tool_count != 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache leading-instruction marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count == 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache tool marker is invalid");
            }
            break;
        default:
            throw std::invalid_argument("context cache marker location is invalid");
        }
        if (marker.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            marker.evidence == SharedCandidateEvidence::None) {
            throw std::invalid_argument("shared context cache marker evidence is empty");
        }
    }
}

// Boundary facts for hybrid prefix-cache taps. The Program floors each frontier to a page
// boundary and applies its own priority, spacing and budget rules; this only reports where the
// rendered prompt has reusable structure.
PreparedTapHints prepare_tap_hints(const ContextCacheHints& hints,
                                   std::span<const std::optional<std::uint32_t>> message_boundaries,
                                   std::span<const std::optional<std::uint32_t>> cache_boundaries,
                                   std::optional<std::size_t> engine_tool_marker_index,
                                   std::optional<std::uint32_t> leading_boundary,
                                   const std::optional<RewriteCheckpointSpec>& rewrite_checkpoint,
                                   std::optional<std::uint32_t> media_end) {
    using runtime::prefix_cache::TapHint;
    using runtime::prefix_cache::TapHintKind;
    // Taps are cheap and content-deduplicated, so explicit markers only add taps. A protocol
    // write-policy mode (OpenAI explicit mode, Anthropic cache_control) withholds only the Engine's
    // tool-boundary marker; the other automatic placements are never suppressed.
    PreparedTapHints out;
    out.hints.reserve(message_boundaries.size() + hints.markers.size() + 3U);
    const auto add = [&](std::optional<std::uint32_t> frontier, TapHintKind kind) {
        if (frontier && *frontier != 0) { out.hints.push_back(TapHint{*frontier, kind}); }
    };
    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker& marker = hints.markers[index];
        // Only a client-named breakpoint is honored unconditionally; protocol-automatic markers
        // (OpenAI default caching, Anthropic automatic cache_control) compete with the Engine's
        // structural boundaries and mark the conversation's latest turn.
        const TapHintKind kind = has_shared_candidate_evidence(
                                     marker.evidence, SharedCandidateEvidence::ExplicitBoundary)
                                     ? TapHintKind::Explicit
                                     : TapHintKind::Automatic;
        if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
            if (marker.after_message_count < message_boundaries.size()) {
                add(message_boundaries[marker.after_message_count], kind);
            }
        } else if (index < cache_boundaries.size()) {
            add(cache_boundaries[index], kind);
        }
    }
    if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size()) {
        add(cache_boundaries[*engine_tool_marker_index], TapHintKind::Structural);
    }
    if (leading_boundary && *leading_boundary < message_boundaries.size()) {
        add(message_boundaries[*leading_boundary], TapHintKind::Structural);
    }
    if (rewrite_checkpoint) { add(rewrite_checkpoint->frontier, TapHintKind::GenerationOpener); }
    // Where the prompt's last media item ends (candidates QC-01): a new conversation that asks about the same
    // pictures or clip shares the prompt up to there, and resumes past them (encoding none of them) instead of at
    // the last message boundary before them.
    add(media_end, TapHintKind::Structural);
    for (const std::optional<std::uint32_t> boundary : message_boundaries) {
        add(boundary, TapHintKind::MessageBoundary);
    }
    return out;
}

} // namespace

ModelSamplingDefaults default_sampling(Architecture architecture) {
    ModelSamplingDefaults sampling;
    sampling.thinking     = {.temperature      = 1.0F,
                             .top_k            = 20,
                             .top_p            = 0.95F,
                             .min_p            = 0.0F,
                             .presence_penalty = architecture == Architecture::Qwen3_5Moe ? 1.5F : 0.0F,
                             .frequency_penalty = 0.0F};
    sampling.non_thinking = {.temperature       = 0.7F,
                             .top_k             = 20,
                             .top_p             = 0.80F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 1.5F,
                             .frequency_penalty = 0.0F};
    return sampling;
}

ModelSamplingDefaults sampling_presets(std::string_view json) {
    nlohmann::json value;
    try {
        // A repeated member would silently keep the last one (a greedy preset turned into a sampled one): refused (RX-519).
        std::vector<std::set<std::string>> seen;
        value = nlohmann::json::parse(
            json, [&seen](int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) mutable {
                if (event == nlohmann::json::parse_event_t::object_start) {
                    seen.emplace_back();
                } else if (event == nlohmann::json::parse_event_t::object_end) {
                    seen.pop_back();
                } else if (event == nlohmann::json::parse_event_t::key && !seen.back().insert(parsed.get<std::string>()).second) {
                    throw std::invalid_argument("sampling.json: repeated member " + parsed.get<std::string>());
                }
                return true;
            });
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string("sampling.json: ") + error.what());
    }
    if (!value.is_object()) { throw std::invalid_argument("sampling.json must contain a JSON object"); }
    for (const auto& [key, member] : value.items()) {
        if (key != "thinking" && key != "non_thinking" && key != "source") {
            throw std::invalid_argument("sampling.json: unknown member " + key);
        }
        if (key == "source" && !member.is_string()) {
            throw std::invalid_argument("sampling.json: source must be a string");
        }
    }
    // Every preset names all six values, in the domains the request resolution accepts.
    const auto preset = [&](const char* mode) {
        if (!value.contains(mode) || !value.at(mode).is_object()) {
            throw std::invalid_argument(std::string("sampling.json: missing preset ") + mode);
        }
        const auto& p = value.at(mode);
        const auto number = [&](const char* field, double low, double high) {
            if (!p.contains(field) || !p.at(field).is_number()) {
                throw std::invalid_argument(std::string("sampling.json: ") + mode + "." + field + " must be a number");
            }
            const double x = p.at(field).get<double>();
            if (!(x >= low && x <= high)) {
                throw std::invalid_argument(std::string("sampling.json: ") + mode + "." + field + " is out of range");
            }
            return static_cast<float>(x);
        };
        for (const auto& [field, member] : p.items()) {
            static constexpr std::array kFields{"temperature",      "top_k",
                                                "top_p",            "min_p",
                                                "presence_penalty", "frequency_penalty",
                                                "repetition_penalty"};
            if (std::find(kFields.begin(), kFields.end(), field) == kFields.end()) {
                throw std::invalid_argument("sampling.json: unknown field " + std::string(mode) + "." + field);
            }
            (void)member;
        }
        // The sampler has no repetition penalty: a card's neutral 1.0 is accepted, nothing else.
        if (p.contains("repetition_penalty")) { (void)number("repetition_penalty", 1.0, 1.0); }
        if (!p.contains("top_k") || !p.at("top_k").is_number_integer()) {
            throw std::invalid_argument(std::string("sampling.json: ") + mode + ".top_k must be an integer");
        }
        const auto top_k = p.at("top_k").get<std::int64_t>();
        if (top_k < 1 || top_k > 20) {
            throw std::invalid_argument(std::string("sampling.json: ") + mode + ".top_k must be in [1,20]");
        }
        // Zero is greedy decoding. A positive temperature too small for a float would narrow to zero and
        // select it silently, so a preset must name zero itself for greedy (serve refuses the same on the wire).
        const float temperature = number("temperature", 0.0, 2.0);
        if (temperature == 0.0F && p.at("temperature").get<double>() > 0.0) {
            throw std::invalid_argument(std::string("sampling.json: ") + mode + ".temperature " +
                                        p.at("temperature").dump() +
                                        " is positive but rounds to 0 (greedy); write 0 for greedy decoding or a "
                                        "value of at least 1.4e-45");
        }
        return SamplingPreset{.temperature       = temperature,
                              .top_k             = static_cast<std::int32_t>(top_k),
                              .top_p             = number("top_p", 0.0, 1.0),
                              .min_p             = number("min_p", 0.0, 1.0),
                              .presence_penalty  = number("presence_penalty", -2.0, 2.0),
                              .frequency_penalty = number("frequency_penalty", -2.0, 2.0)};
    };
    return ModelSamplingDefaults{.thinking = preset("thinking"), .non_thinking = preset("non_thinking")};
}

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, FrontendOptions options)
        : chat_template(compile_chat_template(resources, options.chat_template_path)),
          tokenizer(resources.tokenizer),
          processor(options.vision_enabled ? processor_options(resources) : fi::ProcessorOptions{}),
          vision_enabled(options.vision_enabled), max_context(options.max_context), loop_cd(options.loop_cd),
          loop_max_passes(options.loop_max_passes), loop_default_passes(options.loop_default_passes),
          loop_fixed_depth(options.loop_fixed_depth) {
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        const std::uint64_t vision_tokens =
            std::min<std::uint64_t>(options.max_context, kMaximumPromptVisionTokens);
        processor.max_vision_tokens = vision_tokens;
        processor.max_raw_patches   = vision_tokens * kRawPatchesPerVisionToken;
        if (options.vision_max_merged_tokens != 0) {
            processor.max_item_tokens =
                std::min<std::uint64_t>(processor.max_item_tokens, options.vision_max_merged_tokens);
            processor.image_max_pixels = std::min(
                processor.image_max_pixels,
                std::uint64_t(options.vision_max_merged_tokens) * fi::merged_token_image_pixels());
            processor.video_max_pixels = std::min(
                processor.video_max_pixels,
                std::uint64_t(options.vision_max_merged_tokens) * fi::merged_token_video_pixels());
            // The cap must leave each resource's own minimum reachable: a smaller maximum would make every Vision prompt
            // fail constructing the Processor, after startup accepted it (RX-1055).
            if (vision_enabled && (processor.image_max_pixels < processor.image_min_pixels ||
                                   processor.video_max_pixels < processor.video_min_pixels)) {
                throw std::invalid_argument(
                    "vision max merged tokens " + std::to_string(options.vision_max_merged_tokens) +
                    " allows fewer pixels than the model's minimum image or video size");
            }
        }
        if (vision_enabled) {
            const std::uint64_t minimum_live =
                processor.max_raw_patches * kPreparedVisionPatchFeatures * sizeof(std::uint16_t);
            if (minimum_live > options.media_live_bytes) {
                throw std::invalid_argument(
                    "media live-byte capacity cannot hold the maximum supported Vision prompt");
            }
            media_cache = std::make_shared<fi::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads, static_cast<std::size_t>(minimum_live));
        }
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument(
                "Frontend requires the parsed model tokenizer and public token domain");
        }
        markers               = output_marker_tokens(*tokenizer);
        ngram_sources_enabled = options.ngram_sources_enabled;
        ngram_index_enabled   = options.ngram_sources_enabled && options.ngram_index_enabled;
        ngram_archive_enabled = options.ngram_archive_enabled;
        if (ngram_archive_enabled) {
            ngram_think_open  = tokenizer->encode("<think>");
            ngram_think_close = tokenizer->encode("</think>");
        }
        if (ngram_sources_enabled) {
            for (int id = 0; id < static_cast<int>(tokenizer->vocab_size()); ++id) {
                if (tokenizer->is_special_token(id)) { ngram_boundaries.push_back(id); }
            }
        }
        // The checkpoint's recommended presets when the artifact carries them (sampling.json).
        sampling = resources.sampling_json.empty() ? default_sampling(options.architecture)
                                                   : sampling_presets(resources.sampling_json);
        grammar_cache_bytes = options.grammar_cache_bytes;
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        for (std::size_t i = 0; i < markers.turn_ends.size() && i < defaults.token_ids.size(); ++i) {
            markers.turn_ends[i] = defaults.token_ids[i];
        }
        // The control closes the thinking as the template does (its reasoning close), so a re-rendered turn
        // repeats it.
        const fi::ReasoningFormat& reasoning = chat_template.reasoning_format();
        std::string control_suffix = std::string(kThinkingControl) + reasoning.close;
        const char* control_name = "canonical thinking control suffix";
        if (!options.thinking_budget_message.empty()) {
            control_name = "thinking budget message";
            control_suffix = options.thinking_budget_message;
            // A message that already ends with a close, in any template's spelling (Qwen3.5's "\n</think>\n\n" given
            // to Qwen4, which closes with a bare `</think>`), ends with this template's instead.
            const std::size_t last = control_suffix.rfind(fi::kReasoningCloseMarker);
            if (last != std::string::npos &&
                control_suffix.find_first_not_of(" \t\r\n", last + fi::kReasoningCloseMarker.size()) ==
                    std::string::npos) {
                control_suffix.resize(last > 0 && control_suffix[last - 1] == '\n' ? last - 1 : last);
            }
            control_suffix += reasoning.close;
        }
        std::vector<TokenId> encoded = tokenizer->encode(control_suffix);
        if (encoded.empty()) {
            throw std::invalid_argument(std::string("Qwen tokenizer cannot encode the ") +
                                        control_name);
        }
        const std::string exact =
            tokenizer->decode(encoded, text::DecodeOptions{.skip_special_tokens = false});
        // The control closes the thinking as the model does: by the close token, then the
        // separator. A close spelled earlier in a message would close it there instead.
        const auto close = std::find(encoded.begin(), encoded.end(), markers.reasoning_close);
        if (exact != control_suffix || close == encoded.end()) {
            throw std::invalid_argument(std::string("Qwen tokenizer cannot present the ") +
                                        control_name);
        }
        if (std::find(close + 1, encoded.end(), markers.reasoning_close) != encoded.end() ||
            tokenizer->decode(std::span<const int>(close + 1, encoded.end())) !=
                reasoning.separator()) {
            throw std::invalid_argument(std::string(control_name) +
                                        " may contain </think> only as its final close");
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(std::string(control_name) +
                                            " contains a default terminal token");
            }
            // The control is reasoning, which a tool grammar keeps free of the call token.
            if (token == markers.tool_call) {
                throw std::invalid_argument(std::string(control_name) +
                                            " contains the <tool_call> token");
            }
        }
        thinking_control_tokens = std::make_shared<const std::vector<TokenId>>(std::move(encoded));
    }

    fi::CompiledChatTemplate chat_template;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    fi::OutputMarkerTokens markers;
    fi::ProcessorOptions processor;
    std::shared_ptr<fi::MediaPreprocessCache> media_cache;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool ngram_sources_enabled = false;
    bool ngram_index_enabled   = false;
    bool ngram_archive_enabled = false;
    std::vector<TokenId> ngram_think_open, ngram_think_close;
    std::vector<TokenId> ngram_boundaries;
    bool vision_enabled             = true;
    std::uint32_t max_context       = 0;
    bool loop_cd                    = false;
    std::uint32_t loop_max_passes     = 0;
    std::uint32_t loop_default_passes = 0;
    bool loop_fixed_depth             = false;
    std::size_t grammar_cache_bytes = 0;

    // The loop depth a prompt runs (FrontendOptions::loop_max_passes; 0 without a loop adapter) and its block keys'
    // mark (the depth when shallower than the visits, else 0). A single pass is the base model: no depth to carry.
    void assign_loop_depth(PreparedPromptData& prompt, const PromptOptions* options) const {
        if (loop_fixed_depth) {
            // Every request runs the server's depth (FrontendOptions::loop_fixed_depth).
            if (options != nullptr && options->loop_passes &&
                (loop_max_passes == 0 || *options->loop_passes != loop_max_passes)) {
                throw std::invalid_argument("loop_passes " + std::to_string(*options->loop_passes) +
                                            ": this model's loop adapter runs every request at the server's depth (" +
                                            std::to_string(loop_max_passes) + ") for now");
            }
            return;
        }
        if (loop_max_passes == 0) { return; }
        std::uint32_t depth = loop_default_passes;
        if (options != nullptr && options->loop_passes) {
            depth = *options->loop_passes;
            if (depth < 1 || depth > loop_max_passes) {
                throw std::invalid_argument("loop_passes " + std::to_string(depth) + " is outside 1 to " +
                                            std::to_string(loop_max_passes) + " (the server's --loop-passes)");
            }
        }
        if (loop_max_passes == 1) { return; }
        prompt.loop_passes = depth;
        prompt.loop_mark   = depth != loop_max_passes ? depth : 0U;
    }
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            std::vector<std::string> vocab(tokenizer->vocab_size());
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                if (!tokenizer->is_valid_token(static_cast<TokenId>(id))) { continue; }
                const auto decoded = tokenizer->decoded_token(static_cast<TokenId>(id));
                if (!decoded.special) { vocab[id] = decoded.bytes; }
            }
            grammar_compiler = std::make_unique<text::GrammarCompiler>(
                std::move(vocab), defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
};

std::span<const std::int32_t> PreparedPromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    PromptSummary summary{.starts_in_reasoning = data_->starts_in_reasoning,
                          .prompt_tokens       = checked_token_count(data_->token_ids.size()),
                          .has_media           = data_->has_media()};
    summary.media.reserve(data_->vision_items.size());
    for (const VisionItem& item : data_->vision_items) { summary.media.push_back(item.source); }
    return summary;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    if (data_ == nullptr) { return {}; }
    return data_->token_ids;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{
        .seconds                       = stats.seconds,
        .media_preprocess_seconds      = stats.media_preprocess_seconds,
        .media_preprocess_work_seconds = stats.media_preprocess_work_seconds,
        .tokenize_seconds              = stats.tokenize_seconds,
        .media_items                   = stats.media_items,
        .media_bytes                   = stats.media_bytes,
        .raw_patches                   = stats.raw_patches,
        .vision_tokens                 = stats.vision_tokens,
        .patch_bytes                   = stats.patch_bytes,
        .media_cache_hits              = stats.media_cache_hits,
        .media_cache_misses            = stats.media_cache_misses,
        .media_singleflight_waits      = stats.media_singleflight_waits,
        .built_patch_bytes             = stats.built_patch_bytes,
        .reused_patch_bytes            = stats.reused_patch_bytes,
        .instruction_role_lowerings    = stats.instruction_role_lowerings,
    };
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

ChatTemplateRoleSupport Frontend::chat_template_role_support() const noexcept {
    return impl_->chat_template.role_support();
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->vision_enabled) { return {}; }
    const fi::ProcessorOptions& processor = impl_->processor;
    VisionImageBudget budget{.prompt_tokens = processor.max_vision_tokens,
                             .token_edge    = fi::merged_token_image_edge(),
                             .min_pixels    = processor.image_min_pixels,
                             .max_pixels    = processor.image_max_pixels,
                             .item_tokens   = processor.max_item_tokens};
    if (processor.max_vision_tokens < impl_->max_context) {
        budget.image_tokens = [](const VisionImageBudget& limits, int width, int height,
                                 std::uint32_t max_long_side) -> std::uint64_t {
            fi::ProcessorOptions options;
            options.image_min_pixels = limits.min_pixels;
            options.image_max_pixels = limits.max_pixels;
            options.max_item_tokens  = limits.item_tokens;
            try {
                return fi::image_vision_tokens(height, width, options, max_long_side);
            } catch (const std::invalid_argument&) {
                return 0; // a shape the processor refuses, and says why
            } catch (const fi::ProcessorError&) { return 0; }
        };
    }
    return budget;
}

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, options));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

std::unique_ptr<runtime::speculative::NgramArchive::Request> PreparedPrompt::bind_ngram(runtime::speculative::NgramArchive& archive,
                                                                  const NgramSessionHints& hints) {
    if (!data_) { return {}; }
    data_->ngram_snapshot.reset();
    if (hints.key.empty()) { return {}; }
    if (hints.reset) { archive.clear(hints.key); }
    // Bounded proposal-only views. The archive owns copied/indexed spans; it never
    // changes this prompt, its token positions, or its prefix-cache identity.
    std::array<runtime::speculative::NgramSourceView, runtime::speculative::kNgramRequestSourceCapacity> sources;
    std::size_t count = 0;
    for (int priority = static_cast<int>(runtime::speculative::NgramSourceKind::Tool); priority >= 0; --priority) {
        if (priority == static_cast<int>(runtime::speculative::NgramSourceKind::Tool)) {
            for (const auto& source : data_->ngram_sources) {
                if (count == sources.size()) { break; }
                sources[count++] = {source, runtime::speculative::NgramSourceKind::Tool};
            }
        }
        for (const auto& source : data_->ngram_archive_sources) {
            if (count == sources.size()) { break; }
            if (static_cast<int>(source.kind) == priority) { sources[count++] = source; }
        }
    }
    auto request          = archive.begin(hints.key, std::span(sources).first(count),
                                          data_->ngram_boundaries, hints.parent, hints.parent_generation);
    data_->ngram_snapshot = request ? request->snapshot() : nullptr;
    return request;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const auto start              = Clock::now();
    const PromptOptions options   = input.options;
    ContextCacheHints cache_hints = std::move(input.context_cache);
    if (cache_hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    // PromptOptions::open_answer: the template's generation prompt with thinking off already ends in the answer.
    if (options.open_answer && (options.enable_thinking != false ||
                                options.continuation != PromptContinuationMode::NewAssistantTurn)) {
        throw std::invalid_argument("a prompt that opens the answer needs a new assistant turn with thinking off");
    }
    const auto tool_call_output =
        fi::build_tool_call_output_contract(options.tool_jsons, options.deferred_tool_jsons, options.open_tool_names,
                                            options.declared_parameter_names, options.withdrawn_tool_names,
                                            impl_->chat_template.calls_joined());
    std::vector<PromptCacheMarker> rendered_markers = cache_hints.markers;
    std::optional<std::size_t> engine_tool_marker_index;
    if (cache_hints.allow_engine_automatic_shared_prefixes && !options.tool_jsons.empty()) {
        engine_tool_marker_index = rendered_markers.size();
        rendered_markers.push_back(PromptCacheMarker{
            .kind             = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence         = SharedCandidateEvidence::EngineStructural,
            .location         = PromptCacheMarkerLocation::ToolBoundary,
            .after_tool_count = static_cast<std::uint32_t>(options.tool_jsons.size()),
        });
    }
    const std::size_t message_count       = input.messages.size();
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    // A checkpoint template can refuse an instruction role in a position an agent client
    // legitimately uses: the NVIDIA Qwen3.8 template raises for a System message that is not the
    // first and has no developer branch at all. Lower only the positions the active template
    // actually refuses, so a maintained template still renders every turn under its real role, and
    // the leading System turn of an ordinary conversation stays byte-identical. Roles collected
    // below reflect the lowering, keeping ngram sources, tap hints and block keys consistent with
    // the render.
    const std::size_t role_lowerings =
        fi::lower_unsupported_instruction_roles(impl_->chat_template.role_support(), messages);
    std::vector<ChatRole> message_roles;
    message_roles.reserve(messages.size());
    for (const fi::ChatMessage& message : messages) { message_roles.push_back(message.role); }
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(message_roles);
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.tool_call_output    = tool_call_output;
    result.prepare.instruction_role_lowerings  = role_lowerings;
    if (impl_->ngram_sources_enabled) {
        result.ngram_boundaries = impl_->ngram_boundaries;
        result.records          = record_sources(messages, impl_->tokenizer);
        std::size_t remaining   = impl_->max_context;
        if (tool_call_output) {
            const auto call = tool_drafts::last_call(messages, tool_call_output->tools,
                                                      [](const auto& tool) -> std::string_view { return tool.schema_json; },
                                                      {.select_row = true, .object_fields = true, .file_content = true});
            if (call) {
                std::string body = "\n<function=" + call->name + ">\n";
                for (const auto& [name, value] : call->arguments.items()) {
                    body += "<parameter=" + name + ">\n" + tool_drafts::scalar_text(value) + "\n</parameter>\n";
                }
                body += "</function>\n";
                auto tokens = impl_->tokenizer->encode(body, {.parse_added_tokens = false, .max_tokens = remaining});
                remaining -= tokens.size();
                result.ngram_sources.push_back(std::move(tokens));
            }
        }
        for (const auto& message : messages) {
            if (remaining == 0) { break; }
            if (message.role != ChatRole::Tool && message.role != ChatRole::User) { continue; }
            for (const auto& part : message.parts) {
                if (remaining == 0) { break; }
                if (part.kind != fi::ChatPartKind::Text) { continue; }
                fi::check_preparation_control(control, "ngram proposal sources");
                for (const auto& source : runtime::speculative::listing_sources(
                         part.text, message.role, runtime::speculative::ListingText::Raw,
                         {.emphasis = message.role == ChatRole::Tool, .speakers = message.role == ChatRole::Tool})) {
                    fi::check_preparation_control(control, "ngram proposal sources");
                    if (remaining == 0) { break; }
                    // The prompt encodes message content without added-token
                    // matching, so a control spelling in the source stays text here as well.
                    auto tokens = impl_->tokenizer->encode(
                        source, {.parse_added_tokens = false, .max_tokens = remaining});
                    fi::check_preparation_control(control, "ngram proposal sources");
                    remaining -= tokens.size();
                    result.ngram_sources.push_back(std::move(tokens));
                }
            }
        }
    }
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    if (has_media) {
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                                impl_->media_cache);
        fi::ProcessedInput processed;
        try {
            processed =
                processor.process(std::move(messages), render_options(options, rendered_markers),
                                  control, impl_->max_context);
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
        result.starts_in_reasoning  = processed.starts_in_reasoning;
        result.continuation_content = std::move(processed.continuation_content);
        result.token_types          = std::move(processed.token_types);
        result.positions            = std::move(processed.positions);
        result.rope_delta           = processed.rope_delta;
        result.media_payloads       = std::move(processed.media_payloads);
        result.vision_items.reserve(processed.vision_items.size());
        for (fi::VisionItem& item : processed.vision_items) {
            result.vision_items.push_back(convert_vision_item(std::move(item)));
        }
        result.prepare.media_items              = processed.stats.media_items;
        result.prepare.media_bytes              = processed.stats.media_bytes;
        result.prepare.raw_patches              = processed.stats.raw_patches;
        result.prepare.vision_tokens            = processed.stats.vision_tokens;
        result.prepare.attention_pairs          = processed.stats.attention_pairs;
        result.prepare.patch_bytes              = processed.stats.patch_bytes;
        result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
        result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
        result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
        result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
        result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
        result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
        result.prepare.media_preprocess_work_seconds =
            processed.stats.media_preprocess_work_seconds;
        result.prepare.tokenize_seconds    = processed.stats.tokenize_seconds;
        result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(processed.rewrite_execution_frontiers);
        message_boundaries     = std::move(processed.message_boundaries);
        cache_boundaries       = std::move(processed.cache_boundaries);
        result.reply_frontiers = std::move(processed.reply_frontiers);
    } else {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, rendered_markers), control);
        result.starts_in_reasoning  = rendered.starts_in_reasoning;
        result.continuation_content = rendered.continuation_content;
        const auto tokenize_started = Clock::now();
        fi::EncodedChat encoded     = fi::encode_rendered_chat(
            *impl_->tokenizer, rendered, static_cast<std::size_t>(impl_->max_context) + 1U);
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - tokenize_started).count();
        fi::check_preparation_control(control, "tokenization");
        if (encoded.input_ids.size() > impl_->max_context) {
            const std::size_t counted =
                fi::count_rendered_chat(*impl_->tokenizer, rendered, fi::context_recount_limit(impl_->max_context));
            // The recount is a second encode: a cancellation or deadline reached during it outranks the context error.
            fi::check_preparation_control(control, "tokenization");
            throw_context_length_exceeded(counted, impl_->max_context);
        }
        result.token_ids                   = std::move(encoded.input_ids);
        result.identity.rewrite_checkpoint = encoded.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(encoded.rewrite_execution_frontiers);
        message_boundaries     = std::move(encoded.message_boundaries);
        cache_boundaries       = std::move(encoded.cache_boundaries);
        result.reply_frontiers = std::move(encoded.reply_frontiers);
        assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    // A reply without its reasoning goes on from this prompt's open reasoning with the close token.
    result.returns_reasoning =
        !result.starts_in_reasoning ||
        std::any_of(result.reply_frontiers.begin(), result.reply_frontiers.end(), [&](std::uint32_t reply) {
            return reply < result.token_ids.size() && result.token_ids[reply] != impl_->markers.reasoning_close;
        });
    if (impl_->ngram_archive_enabled) {
        const std::span<const TokenId> tokens(result.token_ids);
        auto add = [&](std::span<const TokenId> span, runtime::speculative::NgramSourceKind kind, int priority) {
            if (static_cast<int>(kind) == priority && span.size() >= 4 &&
                result.ngram_archive_sources.size() < runtime::speculative::kNgramRequestSourceCapacity) {
                result.ngram_archive_sources.push_back({span, kind});
            }
        };
        // Use already-encoded message frontiers, not re-tokenized rendered text.
        // Views move with the owning token vector and never participate in KV identity.
        for (int priority = static_cast<int>(runtime::speculative::NgramSourceKind::Tool); priority >= 0; --priority) {
            for (std::size_t i = 0; i < message_roles.size() && i + 1 < message_boundaries.size();
                 ++i) {
                fi::check_preparation_control(control, "ngram archive sources");
                const auto role = message_roles[i];
                const auto kind = role == ChatRole::Tool        ? runtime::speculative::NgramSourceKind::Tool
                                  : role == ChatRole::Assistant ? runtime::speculative::NgramSourceKind::Generated
                                                                : runtime::speculative::NgramSourceKind::Text;
                if ((static_cast<int>(kind) != priority &&
                     !(role == ChatRole::Assistant && priority == 0)) ||
                    !message_boundaries[i + 1] || (!message_boundaries[i] && i != 0)) {
                    continue;
                }
                auto begin     = message_boundaries[i].value_or(0);
                const auto end = *message_boundaries[i + 1];
                if (begin >= end || end > tokens.size()) { continue; }
                if (impl_->tokenizer->decode_token_bytes(tokens[begin]) == "<|im_start|>") {
                    while (begin < end) {
                        const auto bytes = impl_->tokenizer->decode_token_bytes(tokens[begin++]);
                        if (bytes.find('\n') != std::string_view::npos) { break; }
                    }
                }
                auto body = tokens.subspan(begin, end - begin);
                if (role == ChatRole::Assistant && !impl_->ngram_think_open.empty() &&
                    !impl_->ngram_think_close.empty()) {
                    const auto& open  = impl_->ngram_think_open;
                    const auto& close = impl_->ngram_think_close;
                    const auto marker =
                        std::search(body.begin(), body.end(), open.begin(), open.end());
                    if (marker != body.end() && marker - body.begin() <= 4) {
                        const auto reasoning = marker + open.size();
                        const auto closure =
                            std::search(reasoning, body.end(), close.begin(), close.end());
                        add({reasoning, closure}, runtime::speculative::NgramSourceKind::Reasoning, priority);
                        if (closure == body.end()) { continue; }
                        body = {closure + close.size(), body.end()};
                    }
                }
                add(body, kind, priority);
            }
        }
    }
    result.identity.reusable = true;
    std::optional<std::uint32_t> media_end;
    for (const detail::VisionTokenRange& range : detail::vision_ranges(result)) {
        media_end = std::max(media_end.value_or(0U), range.end);
    }
    result.tap_hints = prepare_tap_hints(cache_hints, message_boundaries, cache_boundaries, engine_tool_marker_index,
                                         leading_boundary, result.identity.rewrite_checkpoint, media_end);
    validate_context_cache_hints(cache_hints, message_count, rendered_markers, cache_boundaries);
    // A chat prompt that does not open in reasoning runs without LoopCD-Hidden (its block keys say so).
    result.loop_cd_off = impl_->loop_cd && !result.starts_in_reasoning;
    impl_->assign_loop_depth(result, &options);
    detail::prompt_block_keys(result, result.block_hashes, result.block_extras);
    result.one_token = options.one_token;
    if (impl_->ngram_index_enabled && !options.one_token) {
        fi::check_preparation_control(control, "ngram index");
        build_ngram_index(result);
    }
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    // Same role lowering as prepare(), so counting never fails where generation succeeds.
    (void)fi::lower_unsupported_instruction_roles(impl_->chat_template.role_support(), messages);
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered =
            impl_->chat_template.render(messages, render_options(options), control);
        const std::uint32_t count = checked_token_count(
            fi::count_rendered_chat(*impl_->tokenizer, rendered));
        fi::check_preparation_control(control, "tokenization");
        return count;
    }

    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                            impl_->media_cache);
    try {
        return checked_token_count(
            processor.count_tokens(std::move(messages), render_options(options), control));
    } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
}

MediaCacheSummary Frontend::media_cache_summary() const {
    if (impl_ == nullptr || !impl_->media_cache) { return {}; }
    return models::media_cache_summary(impl_->media_cache->stats());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(), .max_context = impl_->max_context});
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids           = std::move(token_ids);
    if (impl_->ngram_index_enabled) {
        result.ngram_boundaries = impl_->ngram_boundaries;
        build_ngram_index(result);
    }
    if (impl_->ngram_archive_enabled) {
        result.ngram_archive_sources.push_back({result.token_ids, runtime::speculative::NgramSourceKind::Text});
    }
    assign_text_positions(result);
    impl_->assign_loop_depth(result, nullptr);
    detail::prompt_block_keys(result, result.block_hashes, result.block_extras);
    result.identity.reusable = allow_prefix_identity;
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text);
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->decode(token_ids);
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->decode_bytes(token_ids);
}

std::uint32_t Frontend::thinking_close_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return qwen3_5::thinking_close_tokens(impl_->thinking_control_tokens->size());
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    // Same role lowering as prepare(), so tokenizing never fails where generation succeeds.
    (void)fi::lower_unsupported_instruction_roles(impl_->chat_template.role_support(), messages);
    if (std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); })) {
        throw std::invalid_argument("tokenize_chat renders text chats");
    }
    const fi::RenderedChat rendered = impl_->chat_template.render(messages, render_options(options));
    ChatTokens out;
    out.ids = fi::encode_rendered_chat(*impl_->tokenizer, rendered).input_ids;
    out.generated.assign(out.ids.size(), 0);
    // ChatML turns: "<|im_start|>" role "\n" body "<|im_end|>". The tokens the model writes are an assistant
    // turn's body and its "<|im_end|>"; the header (its role word and newline) is prompt text.
    const auto bytes = [&](std::size_t i) { return impl_->tokenizer->decode_token_bytes(out.ids[i]); };
    const std::size_t count = out.ids.size();
    std::size_t marked      = 0;
    for (std::size_t i = 0; i < count;) {
        if (bytes(i) != "<|im_start|>") {
            ++i;
            continue;
        }
        // The role is the header's text up to its newline, whatever the tokenizer's pieces ("assistant" is one
        // token in the real vocabulary, letters in a test one).
        std::string role;
        std::size_t body = i + 1;
        for (; body < count; ++body) {
            const std::string_view piece = bytes(body);
            const std::size_t newline    = piece.find('\n');
            role.append(piece.substr(0, newline));
            if (newline != std::string_view::npos) { break; }
        }
        ++body; // past the token that holds the header's newline
        std::size_t end = body;
        while (end < count && bytes(end) != "<|im_end|>") { ++end; }
        // An assistant turn with no <|im_end|> is a generation prompt (nothing written yet), not output.
        if (role == "assistant" && end < count) {
            for (std::size_t k = body; k <= end; ++k) { out.generated[k] = 1; }
            ++marked;
        }
        i = end + 1;
    }
    // Every assistant message is a closed turn, except a final one the continuation leaves open. A template whose turns
    // are not ChatML's leaves some unfound: the mask then says nothing (DR-780).
    std::size_t assistants = static_cast<std::size_t>(std::count_if(
        messages.begin(), messages.end(),
        [](const fi::ChatMessage& message) { return message.role == ChatRole::Assistant; }));
    if (options.continuation == PromptContinuationMode::ContinueFinalAssistant && !messages.empty() &&
        messages.back().role == ChatRole::Assistant) {
        --assistants;
    }
    if (marked != assistants) {
        out.generated.assign(out.ids.size(), 0);
        out.generated_marked = false;
    }
    return out;
}

void Frontend::warm_constraints() const { fi::warm_tool_framing(impl_->grammars(), impl_->markers.tool_call); }

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    auto tool_contract = fi::select_tool_call_contract(prompt.data_->tool_call_output, tool_choice);
    if (constraint && tool_contract && tool_contract->tools.empty()) tool_contract.reset();
    const bool combined = constraint && tool_contract && !tool_contract->tools.empty();
    if (combined) {
        if (constraint->kind != OutputConstraintKind::JsonObject &&
            constraint->kind != OutputConstraintKind::JsonSchema)
            throw RequestError(text::constraint_error_kind(constraint->kind),
                               "active tools can be combined with JSON output constraints");
        if (!tool_contract->constrained) {
            auto structured         = std::make_shared<fi::ToolCallOutputContract>(*tool_contract);
            structured->constrained = true;
            tool_contract           = std::move(structured);
        }
    }
    const bool tool_constraint = tool_contract && tool_contract->constrained;
    std::unique_ptr<text::GrammarSession> matcher;
    if (constraint || tool_constraint) {
        if (impl_->defaults.token_ids.empty() || !caller_stop.token_ids.empty() ||
            !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               "constraints require default EOS, text output, no custom stops, and "
                               "one output language");
        }
        try {
            const text::ReasoningFraming close{
                .close_token = prompt.data_->starts_in_reasoning
                                   ? std::optional<std::int32_t>(impl_->markers.reasoning_close)
                                   : std::nullopt,
                .separator   = impl_->chat_template.reasoning_format().separator()};
            // A new grammar's token-mask compile runs beside the prefill; its errors of
            // validation and conversion are still raised here (GrammarCompiler::Compile).
            constexpr auto deferred = text::GrammarCompiler::Compile::Deferred;
            if (tool_constraint) {
                for (const auto& tool : tool_contract->tools) {
                    if (tool.name.size() > output.tool_name_max_length ||
                        !std::all_of(tool.name.begin(), tool.name.end(), [](unsigned char c) {
                            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                   (c >= '0' && c <= '9') || c == '_' || c == '-';
                        }))
                        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                           "tool name is outside the output contract: " +
                                               tool.name);
                }
                matcher = fi::compile_tool_grammar(
                    impl_->grammars(), *tool_contract, impl_->markers.tool_call, close,
                    tool_continuation_tokens(*impl_->tokenizer, impl_->markers.tool_call,
                                             prompt.data_->continuation_content),
                    constraint, deferred);
            } else {
                matcher = impl_->grammars().compile(*constraint, close,
                                                    prompt.data_->continuation_content, deferred);
            }
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               error.what());
        }
    }
    return OutputSession(impl_->tokenizer, impl_->markers, impl_->chat_template.reasoning_format(),
                         std::move(policy), output, prompt.data_->starts_in_reasoning, thinking,
                         impl_->thinking_control_tokens, std::move(tool_contract),
                         std::move(matcher), prompt.data_->continuation_content, combined,
                         constraint && text::is_json(constraint->kind));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

} // namespace infernix::models::qwen3_5
