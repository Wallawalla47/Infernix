#include "models/muse_glimmer/vision/media_tokens.h"

#include "infernix/types/prompt.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::models::muse_glimmer::vision {
namespace {

constexpr TokenId kFirstSpecial = 200000;
constexpr TokenId kDomain = 202048;
constexpr TokenId kLegacyImage = 200090;

[[noreturn]] void fail(std::string_view why) {
    throw std::invalid_argument("Muse visual token association: " + std::string(why));
}

bool structural(TokenId id) noexcept {
    return id == kImageStart || id == kImageEnd || id == kVideoStart || id == kVideoEnd ||
           id == kVideoSeparator || id == kVideoPatch || id == kImagePatch || id == kLegacyImage;
}

bool ordinary(TokenId id) noexcept { return id >= 0 && id < kFirstSpecial; }

void check_layout(const Layout& l) {
    if (l.kind != Kind::Image && l.kind != Kind::Video) { fail("invalid media kind"); }
    const bool video = l.kind == Kind::Video;
    const auto merge_edge = kMerge * (video ? kVideoPoolEdge : 1U);
    if (!l.grid_t || !l.grid_h || !l.grid_w || l.grid_h % merge_edge || l.grid_w % merge_edge ||
            l.grid_t != (std::uint64_t(l.sampled_frames) + kTemporalPatch - 1) / kTemporalPatch ||
            l.sampled_frames > (video ? kMaxSampledVideoFrames : 1U) ||
            l.target_height != std::uint64_t(l.grid_h) * kPatchEdge ||
            l.target_width != std::uint64_t(l.grid_w) * kPatchEdge ||
            l.tokens_per_group != std::uint64_t(l.grid_h) * l.grid_w / (merge_edge * merge_edge) ||
            !l.tokens_per_group || l.tokens_per_group > (video ? kMaxVideoTokensPerGroup : kMaxImageTokens)) {
        fail("inconsistent planned media grid or projector extent");
    }
}

void check_expansion(const MediaTokenSlot& slot) {
    const auto& l = slot.layout;
    const auto ids = slot.expansion;
    check_layout(l);
    if (ids.size() < 3) { fail("truncated vision expansion"); }
    const bool video = l.kind == Kind::Video;
    const auto start = video ? kVideoStart : kImageStart;
    const auto end = video ? kVideoEnd : kImageEnd;
    const auto marker = video ? kVideoPatch : kImagePatch;
    if (ids.front() != start || ids.back() != end) { fail("wrong vision start/end frame"); }
    std::size_t at = 1;
    for (std::uint32_t group = 0; group < l.grid_t; ++group) {
        if (video) {
            const auto time_start = at;
            while (at < ids.size() && ordinary(ids[at])) { ++at; }
            if (at == time_start) { fail("video group has no ordinary timestamp tokens"); }
        }
        for (std::uint32_t row = 0; row < l.tokens_per_group; ++row) {
            if (at >= ids.size() || ids[at++] != marker) { fail("wrong patch-token count or kind"); }
        }
        if (at >= ids.size() || ids[at++] != (group + 1 == l.grid_t ? end : kVideoSeparator)) {
            fail("wrong temporal boundary in vision expansion");
        }
    }
    if (at != ids.size()) { fail("trailing tokens in vision expansion"); }
}

} // namespace

AssociatedMediaPrompt associate_media_tokens(std::span<const TokenId> original,
    std::span<const MediaTokenSlot> slots, std::uint32_t max_context) {
    if (!max_context || max_context > 1048576 || slots.size() > original.size()) {
        fail("invalid source prompt/media budget");
    }
    std::uint64_t final_count = original.size() - slots.size();
    std::size_t next = 0, row_count = 0;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto token = original[i];
        if (token < 0 || token >= kDomain) { fail("invalid unexpanded prompt token id"); }
        if (next < slots.size() && slots[next].source_position == i) {
            const auto& item = slots[next++];
            if (token != (item.layout.kind == Kind::Image ? kImagePatch : kVideoPatch)) {
                fail("media slot kind does not match the template's structural token");
            }
            check_expansion(item);
            if (item.expansion.size() > std::numeric_limits<std::uint64_t>::max() - final_count) {
                fail("media expansion length overflow");
            }
            final_count += item.expansion.size();
            row_count += item.layout.projected_tokens();
        } else if (structural(token)) {
            fail("orphan or injected structural vision token");
        }
    }
    if (next != slots.size()) { fail("media slots must be sorted, distinct and within the source prompt"); }
    if (final_count > max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = final_count, .max_context = max_context, .exact = true});
    }

    AssociatedMediaPrompt result;
    result.ids.reserve(static_cast<std::size_t>(final_count));
    result.projected.reserve(row_count);
    next = 0;
    for (std::size_t i = 0; i < original.size(); ++i) {
        if (next < slots.size() && slots[next].source_position == i) {
            const auto& item = slots[next];
            std::uint32_t row = 0;
            const auto patch = item.layout.kind == Kind::Image ? kImagePatch : kVideoPatch;
            for (const auto id : item.expansion) {
                if (id == patch) {
                    result.projected.push_back({static_cast<std::uint32_t>(result.ids.size()),
                                               static_cast<std::uint32_t>(next), row++});
                }
                result.ids.push_back(id);
            }
            ++next;
        } else {
            result.ids.push_back(original[i]);
        }
    }
    return result;
}

void scatter_projected_bf16(const AssociatedMediaPrompt& p,
    std::span<const std::span<const std::uint16_t>> source, std::span<std::uint16_t> embeddings, std::uint32_t hidden) {
    if (!hidden || embeddings.size() / hidden != p.ids.size() || embeddings.size() % hidden) {
        fail("destination embedding rows do not match the expanded prompt");
    }
    // Verify all bindings before mutating the embeddings, so a wrong media count or row
    // cannot leave the caller with a partially scattered prompt state.
    std::size_t checked = 0;
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        if (p.ids[i] != kImagePatch && p.ids[i] != kVideoPatch) { continue; }
        if (checked >= p.projected.size() || p.projected[checked++].token_position != i) {
            fail("a patch-token position has no projector row");
        }
    }
    if (checked != p.projected.size()) { fail("an association is not a visual token"); }
    std::vector<std::size_t> claimed(source.size());
    std::size_t prev = 0;
    std::uint32_t previous_media = 0;
    bool first = true;
    for (const auto& row : p.projected) {
        if (row.token_position >= p.ids.size() || (!first && row.token_position <= prev) ||
                row.input_media >= source.size() || (!first && row.input_media < previous_media) ||
                row.projector_row != claimed[row.input_media]) {
            fail("invalid or repeated projector association");
        }
        const auto id = p.ids[row.token_position];
        const auto values = source[row.input_media];
        if ((id != kImagePatch && id != kVideoPatch) || values.size() % hidden ||
                row.projector_row >= values.size() / hidden) {
            fail("projector rows do not match their assigned patch tokens");
        }
        ++claimed[row.input_media];
        prev = row.token_position;
        previous_media = row.input_media;
        first = false;
    }
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (!claimed[i] || source[i].size() != claimed[i] * hidden) {
            fail("unused or incorrectly sized projector output");
        }
        const auto a = reinterpret_cast<std::uintptr_t>(source[i].data());
        const auto b = reinterpret_cast<std::uintptr_t>(embeddings.data());
        if (a <= b ? b - a < source[i].size_bytes() : a - b < embeddings.size_bytes()) {
            fail("overlapping projector and embedding destination storage");
        }
    }
    for (const auto row : p.projected) {
        const auto* first_value = source[row.input_media].data() + std::size_t(row.projector_row) * hidden;
        auto* dest = embeddings.data() + std::size_t(row.token_position) * hidden;
        std::memmove(dest, first_value, std::size_t(hidden) * sizeof(std::uint16_t));
    }
}

} // namespace infernix::models::muse_glimmer::vision
