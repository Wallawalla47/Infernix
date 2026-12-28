#pragma once

#include "models/qwen3_5/frontend/chat_template.h"
#include "text/tokenizer.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "infernix/types/basic.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

class MediaPreprocessCache;

enum class ProcessorErrorKind {
    BudgetExceeded,
    ContextLengthExceeded,
    InvalidMedia,
};

class ProcessorError final : public std::runtime_error {
public:
    ProcessorError(ProcessorErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    // ProcessorErrorKind::ContextLengthExceeded with its counts.
    explicit ProcessorError(ContextLengthDetails details)
        : std::runtime_error(RequestError(details).what()), kind_(ProcessorErrorKind::ContextLengthExceeded),
          context_length_(details) {}

    [[nodiscard]] ProcessorErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] const std::optional<ContextLengthDetails>& context_length() const noexcept {
        return context_length_;
    }

private:
    ProcessorErrorKind kind_;
    std::optional<ContextLengthDetails> context_length_;
};

// The bound on recounting an overlong prompt for its error: four times the limit, so a prompt that
// overflows by up to 4x reports its exact length without unbounded tokenization work.
[[nodiscard]] inline std::size_t context_recount_limit(std::size_t maximum_prompt_tokens) noexcept {
    return maximum_prompt_tokens > (std::numeric_limits<std::size_t>::max() - 1U) / 4U
               ? std::numeric_limits<std::size_t>::max()
               : 4U * maximum_prompt_tokens + 1U;
}

// The details for a prompt counted with context_recount_limit(maximum_prompt_tokens).
[[nodiscard]] inline ContextLengthDetails context_length_details(std::size_t counted,
                                                                 std::size_t maximum_prompt_tokens) {
    const std::size_t limit = context_recount_limit(maximum_prompt_tokens);
    return {.prompt_tokens = counted >= limit ? limit - 1U : counted,
            .max_context   = static_cast<std::uint32_t>(maximum_prompt_tokens),
            .exact         = counted < limit};
}

struct VisionGrid {
    int t = 0;
    int h = 0;
    int w = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

// The submitted media's display size, before Vision resizing.
struct VisionSource {
    int width  = 0;
    int height = 0;
};

struct VisionItem {
    Modality modality = Modality::Image;
    VisionGrid grid;
    VisionSource source;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    std::array<std::uint8_t, 32> content_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

struct PreprocessStats {
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0;
    std::size_t prompt_tokens            = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;

    [[nodiscard]] std::string summary() const;
};

// Pixel cost of one merged Vision token, for converting a merged-token budget into the
// smart-resize pixel ceilings.
[[nodiscard]] std::uint64_t merged_token_image_pixels();
// The side of one merged image token's square in pixels (merged_token_image_pixels() is its square).
[[nodiscard]] std::uint32_t merged_token_image_edge();
[[nodiscard]] std::uint64_t merged_token_video_pixels();
// The {height, width} a video of `frames` sampled frames of height x width is resized to: transformers'
// Qwen3VLVideoProcessor smart_resize at the vision factor (32) between the volume budgets min_pixels and max_pixels,
// its merged tokens then bounded by max_tokens (ProcessorOptions::max_item_tokens); a video whose temporal groups
// alone exceed max_tokens throws ProcessorError (BudgetExceeded) naming the tokens it needs.
// VisionPatchData::equal_groups of a video's `words`, `keys.size()` groups of one size; keys: each group's content_hash. Groups are equal
// where their words are, whatever their keys.
[[nodiscard]] std::vector<std::int32_t> equal_groups(std::span<const std::uint16_t> words, std::span<const std::uint64_t> keys);

[[nodiscard]] std::pair<int, int> video_resize_target(int frames, int height, int width, std::uint64_t min_pixels,
                                                      std::uint64_t max_pixels, std::uint64_t max_tokens);

struct ProcessorOptions {
    std::uint64_t image_min_pixels = 32ULL * 32ULL;
    std::uint64_t image_max_pixels = 1024ULL * 1024ULL;
    std::uint64_t video_min_pixels = 128ULL * 32ULL * 32ULL;
    std::uint64_t video_max_pixels = 4ULL * 1024ULL * 1024ULL;
    // Encoded bytes are aggregate per prompt. Decode limits are per item; the fixed worker pool
    // bounds concurrently decoded media.
    std::size_t max_encoded_media_bytes    = kMaximumPromptMediaBytes;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    std::uint64_t max_raw_patches          = kMaximumPromptVisionRawPatches;
    std::uint64_t max_vision_tokens        = kMaximumPromptVisionTokens;
    // Merged tokens one image or video may take (EngineOptions::vision_max_merged_tokens, at most the compiled
    // kMaximumVisionItemTokens): the smart resize's canvas is bounded by it after its rounding, and an item over it
    // is refused (candidates RX-84).
    std::uint64_t max_item_tokens          = kMaximumVisionItemTokens;
    double video_fps                       = 2.0;
    int video_min_frames                   = 4;
    int video_max_frames                   = 768;
    // A video's per-frame groups replace only the template's <|video_pad|>, inside its own <|vision_start|> ...
    // <|vision_end|> (Qwen4VLProcessor: processing_qwen4.py splices the pad alone), rather than the whole wrapper
    // (Qwen3VLProcessor up to transformers 5.9, the Qwen3.5 family's processor).
    bool video_keeps_wrapper = false;
};

// The merged tokens an image of `height` x `width` takes, on the canvas its preparation resizes it to (max_long_side:
// OwnedMedia::image_max_long_side). Throws as the preparation does for a size it refuses. Reads only the image limits
// and max_item_tokens of `options`.
[[nodiscard]] std::uint64_t image_vision_tokens(int height, int width, const ProcessorOptions& options,
                                                std::uint32_t max_long_side);

struct ProcessedInput {
    bool starts_in_reasoning = false;
    std::string continuation_content;
    std::vector<int> input_ids;
    std::vector<std::uint8_t> token_types;
    // Axis-major [3, input_ids.size()] in temporal, height, width order.
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    std::vector<VisionItem> vision_items;
    // One immutable row-major [raw_patches, 1536] payload per Vision item.
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> media_payloads;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    // Token frontiers where earlier replies' generated ids begin, one a reply (RenderedChat::reply_starts).
    std::vector<std::uint32_t> reply_frontiers;
    PreprocessStats stats;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;
};

struct EncodedChat {
    std::vector<int> input_ids;

    struct MediaTokenRun {
        TokenSpan tokens;
        Modality modality       = Modality::Image;
        std::size_t item_index  = 0;
        std::size_t frame_index = 0;
    };

    std::vector<MediaTokenRun> media_token_runs;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    // Token frontiers where earlier replies' generated ids begin, one a reply (RenderedChat::reply_starts): the
    // reply's start where that is a token boundary, else the first boundary past it.
    std::vector<std::uint32_t> reply_frontiers;
};

EncodedChat
encode_rendered_chat(const text::Tokenizer& tokenizer, const RenderedChat& rendered,
                     std::size_t maximum_tokens = std::numeric_limits<std::size_t>::max());

// Its number of tokens alone, without the boundaries.
[[nodiscard]] std::size_t count_rendered_chat(const text::Tokenizer& tokenizer, const RenderedChat& rendered,
                                              std::size_t maximum_tokens = std::numeric_limits<std::size_t>::max());

class Processor {
public:
    Processor(const text::Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
              ProcessorOptions options, std::shared_ptr<MediaPreprocessCache> media_cache);

    [[nodiscard]] std::size_t count_tokens(std::vector<ChatMessage> messages,
                                           ChatRenderOptions render_options  = {},
                                           const PreparationControl& control = {}) const;

    ProcessedInput
    process(std::vector<ChatMessage> messages, ChatRenderOptions render_options = {},
            const PreparationControl& control = {},
            std::size_t maximum_prompt_tokens = std::numeric_limits<std::size_t>::max()) const;

private:
    const text::Tokenizer& tokenizer_;
    const CompiledChatTemplate& chat_template_;
    ProcessorOptions options_;
    std::shared_ptr<MediaPreprocessCache> media_cache_;
};

} // namespace infernix::models::qwen3_5::frontend
