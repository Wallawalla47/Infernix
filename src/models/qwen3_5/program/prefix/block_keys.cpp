#include "models/qwen3_5/program/prefix/block_keys.h"

#include "models/ablate/gate.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace infernix::models::qwen3_5::detail {
namespace {

namespace pc = runtime::prefix_cache;

constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    return state ^ (state >> 31U);
}

constexpr std::uint64_t kVisionExtraSeed = 0x6e696e666572ULL;
// The mark of a prompt that runs without LoopCD-Hidden (PreparedPromptData::loop_cd_off).
constexpr std::uint64_t kLoopCdOffSeed = 0x6c6f6f7063646f66ULL;
// The mark of a prompt shallower than the loop's visits (PreparedPromptData::loop_mark).
constexpr std::uint64_t kLoopDepthSeed = 0x6c6f6f7064657074ULL;

} // namespace

std::vector<VisionTokenRange> vision_ranges(const PreparedPromptData& prompt) {
    std::vector<VisionTokenRange> ranges;
    ranges.reserve(prompt.vision_items.size());
    for (const VisionItem& item : prompt.vision_items) {
        if (item.token_spans.empty()) {
            throw std::logic_error("hybrid prefix cache: Vision item has no token span");
        }
        std::uint64_t key = 0x6e696e6665722d76ULL;
        for (const std::uint8_t byte : item.content_digest) { key = mix64(key, byte); }
        key = mix64(key, static_cast<std::uint64_t>(item.modality));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.temporal));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.height));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.width));
        key = mix64(key, item.patch_count);
        for (const double timestamp : item.timestamps) {
            key = mix64(key, std::bit_cast<std::uint64_t>(timestamp));
        }
        for (const TokenSpan& span : item.token_spans) {
            key = mix64(key, span.begin);
            key = mix64(key, span.count);
        }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        ranges.push_back(VisionTokenRange{
            .begin = static_cast<std::uint32_t>(first.begin),
            .end   = static_cast<std::uint32_t>(last.begin + last.count),
            .key   = key,
        });
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const VisionTokenRange& left, const VisionTokenRange& right) {
                  return left.begin < right.begin;
              });
    return ranges;
}

std::uint64_t accumulate_vision(std::uint64_t cumulative, std::uint64_t key) noexcept {
    return mix64(cumulative == 0 ? kVisionExtraSeed : cumulative, key);
}

std::uint64_t prompt_loop_key(const PreparedPromptData& prompt, std::uint64_t key) noexcept {
    if (prompt.loop_cd_off) { key = mix64(kLoopCdOffSeed, key); }
    if (prompt.loop_mark != 0) { key = mix64(mix64(kLoopDepthSeed, prompt.loop_mark), key); }
    return key;
}

std::uint64_t prompt_identity_extra(const PreparedPromptData& prompt, std::uint64_t vision) noexcept {
    const std::uint64_t extra = prompt_loop_key(prompt, vision);
    return prompt.ablation_cut ? ablate::cut_extra(extra) : extra;
}

void prompt_block_keys(const PreparedPromptData& prompt, std::vector<std::uint64_t>& hashes,
                       std::vector<std::uint64_t>& extras) {
    const std::size_t blocks = prompt.token_ids.size() / pc::kBlockTokens;
    extras.clear();
    if (!prompt.vision_items.empty()) {
        const std::vector<VisionTokenRange> ranges = vision_ranges(prompt);
        extras.resize(blocks);
        std::uint64_t cumulative = 0;
        std::size_t next         = 0;
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::uint64_t end = static_cast<std::uint64_t>(block + 1U) * pc::kBlockTokens;
            while (next < ranges.size() && ranges[next].begin < end) {
                cumulative = accumulate_vision(cumulative, ranges[next].key);
                ++next;
            }
            extras[block] = cumulative;
        }
    }
    if (prompt.marked()) {
        // Its states differ from the same tokens' with LoopCD-Hidden (or at the full depth, or uncut) from the core on.
        extras.resize(blocks, 0);
        for (std::uint64_t& extra : extras) { extra = prompt_identity_extra(prompt, extra); }
    }
    hashes = pc::block_lookup_hashes(prompt.token_ids, extras);
}

namespace {

bool same_vision_item(const VisionItem& lhs, const VisionItem& rhs) noexcept {
    const auto same_span = [](const TokenSpan& a, const TokenSpan& b) {
        return a.begin == b.begin && a.count == b.count;
    };
    return lhs.modality == rhs.modality && lhs.grid.temporal == rhs.grid.temporal &&
           lhs.grid.height == rhs.grid.height && lhs.grid.width == rhs.grid.width &&
           lhs.patch_begin == rhs.patch_begin && lhs.patch_count == rhs.patch_count &&
           lhs.content_digest == rhs.content_digest && lhs.timestamps == rhs.timestamps &&
           std::equal(lhs.token_spans.begin(), lhs.token_spans.end(), rhs.token_spans.begin(),
                      rhs.token_spans.end(), same_span);
}

} // namespace

// How much of `shared` equal leading tokens `waiting` really shares with `sibling`. Vision
// placeholders are equal tokens for every image, so the agreement ends where the first media item
// the two prompts do not carry identically (content, grid, timing, placement) begins.
std::uint32_t media_agreed_prefix(const PreparedPromptData& waiting,
                                  const PreparedPromptData& sibling,
                                  std::uint32_t shared) noexcept {
    // A prompt that runs without LoopCD-Hidden shares no state with one that runs with it.
    if (waiting.loop_cd_off != sibling.loop_cd_off || waiting.loop_passes != sibling.loop_passes ||
        waiting.ablation_cut != sibling.ablation_cut) {
        return 0;
    }
    // Both ordered inventories are compared (a raw-ID prompt that carries the placeholder tokens but no image agrees
    // with a sibling that has one only up to that image's first token, whichever prompt waits, RX-1049).
    const auto begin_of = [](const VisionItem& item) -> std::size_t {
        return item.token_spans.empty() ? 0 : item.token_spans.front().begin;
    };
    const std::size_t items = std::max(waiting.vision_items.size(), sibling.vision_items.size());
    for (std::size_t item = 0; item < items; ++item) {
        const VisionItem* own   = item < waiting.vision_items.size() ? &waiting.vision_items[item] : nullptr;
        const VisionItem* other = item < sibling.vision_items.size() ? &sibling.vision_items[item] : nullptr;
        if (own != nullptr && other != nullptr && same_vision_item(*own, *other)) {
            if (begin_of(*own) >= shared) { break; }
            continue;
        }
        const std::size_t begin = own != nullptr && other != nullptr ? std::min(begin_of(*own), begin_of(*other))
                                  : own != nullptr                   ? begin_of(*own)
                                                                     : begin_of(*other);
        if (begin >= shared) { break; }
        return static_cast<std::uint32_t>(begin);
    }
    return shared;
}

} // namespace infernix::models::qwen3_5::detail
