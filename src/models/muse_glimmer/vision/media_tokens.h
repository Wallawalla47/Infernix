#pragma once

#include "models/muse_glimmer/vision/media_preparation.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

// Set only by the trusted template/media preparation path. Each source position is the
// token identity of a structural <|patch|> or <|video|> marker in the unexpanded prompt.
// expansion contains the canonical replacement after real Jinja/tokenizer preparation.
struct MediaTokenSlot {
    std::size_t source_position;
    Layout layout;
    std::span<const TokenId> expansion;
};

struct MediaTokenRow {
    std::uint32_t token_position;
    std::uint32_t input_media;
    std::uint32_t projector_row;
};

struct AssociatedMediaPrompt {
    std::vector<TokenId> ids;
    std::vector<MediaTokenRow> projected;
};

// Resolves typed slots only; never scans user strings for placeholder spellings.
// Verifies exact image/video framing, temporal group boundaries and counts before
// creating row references. Does not change text-only prompt handling or capabilities.
[[nodiscard]] AssociatedMediaPrompt associate_media_tokens(std::span<const TokenId> unexpanded,
    std::span<const MediaTokenSlot> slots, std::uint32_t max_context);

// Host numerical/ownership baseline for the device embedding scatter. Each source is
// compact in its own original-media order. Non-media prompt row data is untouched.
void scatter_projected_bf16(const AssociatedMediaPrompt& prompt,
    std::span<const std::span<const std::uint16_t>> projector, std::span<std::uint16_t> embeddings,
    std::uint32_t hidden = 6656);

} // namespace infernix::models::muse_glimmer::vision
