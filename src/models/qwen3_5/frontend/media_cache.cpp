#include "models/qwen3_5/frontend/media_cache.h"

#include <limits>
#include <stdexcept>

namespace infernix::models::qwen3_5::frontend {

std::size_t MediaCacheTraits::KeyHash::operator()(const MediaCacheKey& key) const noexcept {
    std::size_t value = 0;
    for (std::uint8_t byte : key.digest) {
        value ^= static_cast<std::size_t>(byte) + 0x9e3779b9U + (value << 6U) + (value >> 2U);
    }
    return value ^ static_cast<std::size_t>(key.modality);
}

std::size_t MediaCacheTraits::bytes(const PreparedMedia& media) {
    if (!media.payload) { throw std::logic_error("prepared media has no patch payload"); }
    if (media.payload->patch_elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw std::overflow_error("prepared media patch byte count overflows size_t");
    }
    return media.payload->data().bytes();
}

bool MediaCacheTraits::producer_error(const std::exception_ptr& error) noexcept {
    try {
        std::rethrow_exception(error);
    } catch (const ProcessorError& failure) {
        return failure.kind() == ProcessorErrorKind::ContextLengthExceeded && failure.context_length() &&
               failure.context_length()->vision;
    } catch (...) { return false; }
}

std::shared_ptr<qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::allocate_payload(std::size_t elements, const PreparationControl& control) {
    if (elements == 0) { throw std::invalid_argument("prepared media patch allocation must be nonzero"); }
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw std::overflow_error("prepared media patch allocation overflows size_t");
    }
    return allocate<qwen3_5::PreparedMediaPayload>(elements * sizeof(std::uint16_t), control, [&] {
        auto payload            = std::make_unique<qwen3_5::PreparedMediaPayload>();
        payload->patches        = std::make_unique_for_overwrite<std::uint16_t[]>(elements); // the preparation writes all of it
        payload->patch_elements = elements;
        return payload;
    });
}

std::shared_ptr<qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::allocate_still_payload(std::size_t samples, const PreparationControl& control) {
    if (samples == 0) { throw std::invalid_argument("prepared media patch allocation must be nonzero"); }
    return allocate<qwen3_5::PreparedMediaPayload>(samples, control, [&] {
        auto payload          = std::make_unique<qwen3_5::PreparedMediaPayload>();
        payload->samples      = std::make_unique_for_overwrite<std::uint8_t[]>(samples);
        payload->sample_bytes = samples;
        return payload;
    });
}

} // namespace infernix::models::qwen3_5::frontend
