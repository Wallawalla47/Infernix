#include "models/muse_glimmer/vision/vision_prefill.h"

#include "models/muse_glimmer/geometry.h"
#include "models/muse_glimmer/vision/cuda_media_scatter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {
namespace {

constexpr std::size_t row_bytes = std::size_t(kTargetHiddenSize) * sizeof(std::uint16_t);

bool addressable(DeviceSpan span) {
    if (!span.bytes) { return !span.data; }
    const auto at = reinterpret_cast<std::uintptr_t>(span.data);
    return span.data && span.bytes - 1 <= std::numeric_limits<std::uintptr_t>::max() - at;
}

bool overlaps(DeviceSpan a, DeviceSpan b) {
    if (!a.bytes || !b.bytes) { return false; }
    const auto x = reinterpret_cast<std::uintptr_t>(a.data);
    const auto y = reinterpret_cast<std::uintptr_t>(b.data);
    return x <= y ? y - x < a.bytes : x - y < b.bytes;
}

} // namespace

VisionPrefill::VisionPrefill(const AssociatedMediaPrompt& prompt, std::span<const std::uint32_t> counts,
                            std::uint32_t context, DeviceSpan projector, cudaStream_t stream)
    : projector_(projector), stream_(stream) {
    if (!context || context > kTargetMaxContext || prompt.ids.empty() || prompt.ids.size() > context ||
            std::ranges::any_of(prompt.ids, [](TokenId token) { return static_cast<std::uint32_t>(token) >= kTargetVocabSize; })) {
        throw std::invalid_argument("Muse vision prefill: invalid admitted prompt or context");
    }
    const auto scatter = make_cuda_media_scatter(prompt, counts);
    if (scatter.rows.empty() || !addressable(projector_) ||
            reinterpret_cast<std::uintptr_t>(projector_.data) % 16 != 0 ||
            projector_.bytes != std::uint64_t(scatter.projector_rows) * row_bytes) {
        throw std::invalid_argument("Muse vision prefill: expected exact contiguous BF16 projector rows");
    }
    ids_ = prompt.ids;
    positions_.reserve(scatter.rows.size());
    for (const auto& row : scatter.rows) {
        // The checked scatter table uses consecutive flat source rows in token order.
        positions_.push_back(row.token_position);
    }
}

VisionPrefillChunk VisionPrefill::chunk(std::span<const TokenId> ids, std::uint32_t first,
                                      DeviceSpan workspace, DeviceSpan logits, DeviceSpan taps,
                                      cudaStream_t stream) const {
    if (ids.empty() || ids.size() > kTargetWindow || first >= ids_.size() || ids.size() > ids_.size() - first ||
            !std::equal(ids.begin(), ids.end(), ids_.begin() + first)) {
        throw std::invalid_argument("Muse vision prefill: wrong absolute admitted token span");
    }
    if (stream != stream_) { throw std::invalid_argument("Muse vision prefill: projector stream mismatch"); }
    // Even a text-only chunk of a *media request* must protect later unread projector rows.
    for (const auto span : {workspace, logits, taps}) {
        if (!addressable(span) || overlaps(projector_, span)) {
            throw std::invalid_argument("Muse vision prefill: projector overlaps a mutable trial buffer");
        }
    }
    const auto begin = std::ranges::lower_bound(positions_, first);
    const auto end = std::lower_bound(begin, positions_.end(), first + ids.size());
    if (begin == end) { return {.first_position = first, .positions = {}, .projector = {}}; }

    return {.first_position = first,
            .positions = {begin, end},
            .projector = {static_cast<std::byte*>(projector_.data) + (begin - positions_.begin()) * row_bytes,
                          static_cast<std::size_t>(end - begin) * row_bytes}};
}

} // namespace infernix::models::muse_glimmer::vision
