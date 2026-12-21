#pragma once

// The Qwen frontends' media cache: models/media_cache.h over prepared stills and videos.

#include "models/media_cache.h"
#include "models/qwen3_5/frontend/processor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>

namespace infernix::models::qwen3_5::frontend {

using models::check_preparation_control;
using models::MediaCacheDisposition;
using models::MediaCacheRequestStats;
using models::MediaCacheStats;
using models::MediaFlightAbandoned;
using models::MediaPreparationPermit;

struct MediaCacheKey {
    std::array<std::uint8_t, 32> digest{};
    Modality modality = Modality::Image;

    [[nodiscard]] bool operator==(const MediaCacheKey&) const noexcept = default;
};

struct PreparedMedia {
    VisionItem item;
    std::shared_ptr<const qwen3_5::PreparedMediaPayload> payload;
};

struct MediaCacheTraits {
    using Key   = MediaCacheKey;
    using Media = PreparedMedia;
    struct KeyHash {
        [[nodiscard]] std::size_t operator()(const MediaCacheKey& key) const noexcept;
    };
    [[nodiscard]] static std::size_t bytes(const PreparedMedia& media);
    // The producer's per-request vision budget.
    [[nodiscard]] static bool producer_error(const std::exception_ptr& error) noexcept;
};

using PendingMedia = models::PendingMediaItem<PreparedMedia>;

class MediaPreprocessCache : public models::MediaCache<MediaCacheTraits> {
public:
    using MediaCache::MediaCache;

    // A payload of `elements` BF16 words (a video), or of `samples` bytes (a still's samples, VisionPatchData),
    // reserved against the live-byte capacity until its last holder lets it go.
    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    allocate_payload(std::size_t elements, const PreparationControl& control);
    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    allocate_still_payload(std::size_t samples, const PreparationControl& control);
};

} // namespace infernix::models::qwen3_5::frontend
