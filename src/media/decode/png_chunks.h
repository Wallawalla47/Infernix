#pragma once

// PNG's signature and its eXIf chunk, read on every build: the native decoder (Windows) and the FFmpeg path, which does
// not report a still PNG's eXIf orientation on its stream, both take the orientation from here (candidates RX-371).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace infernix::media::decode {

inline constexpr std::array<std::uint8_t, 8> kPngSignature = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};

[[nodiscard]] inline bool is_png(std::span<const std::uint8_t> bytes) noexcept {
    return bytes.size() >= kPngSignature.size() &&
           std::memcmp(bytes.data(), kPngSignature.data(), kPngSignature.size()) == 0;
}

// The payload of the first eXIf chunk (a TIFF stream; an "Exif\0\0" prefix some writers add is skipped), empty when the
// PNG has none or its chunk stream is malformed (decoding reports that).
[[nodiscard]] inline std::span<const std::uint8_t> png_exif_payload(std::span<const std::uint8_t> bytes) noexcept {
    if (!is_png(bytes)) { return {}; }
    const auto be32 = [](const std::uint8_t* p) {
        return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | std::uint32_t{p[3]};
    };
    std::size_t offset = kPngSignature.size();
    while (offset + 12 <= bytes.size()) {
        const std::size_t length = be32(bytes.data() + offset);
        if (length > bytes.size() - offset - 12) { return {}; }
        if (std::memcmp(bytes.data() + offset + 4, "eXIf", 4) == 0) {
            auto payload = bytes.subspan(offset + 8, length);
            if (payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) { payload = payload.subspan(6); }
            return payload;
        }
        offset += 12 + length;
    }
    return {};
}

// An APNG's poster as a plain PNG: the same bytes without the animation chunks (acTL, fcTL, fdAT), so a decoder reads the
// default image (the IDAT data) and never the first animation frame, which differs when the default image is no frame.
// The native decoder shows the poster; this gives FFmpeg's path the same still (RX-1410). Empty when the file has no
// acTL chunk or its chunk stream is malformed (the decoder then reports it).
[[nodiscard]] inline std::vector<std::uint8_t> png_poster_without_animation(std::span<const std::uint8_t> bytes) {
    if (!is_png(bytes)) { return {}; }
    const auto be32 = [](const std::uint8_t* p) {
        return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | std::uint32_t{p[3]};
    };
    std::vector<std::uint8_t> out(bytes.begin(), bytes.begin() + kPngSignature.size());
    bool animated      = false;
    std::size_t offset = kPngSignature.size();
    while (offset + 12 <= bytes.size()) {
        const std::size_t length = be32(bytes.data() + offset);
        if (length > bytes.size() - offset - 12) { return {}; }
        const std::uint8_t* type = bytes.data() + offset + 4;
        const bool animation     = std::memcmp(type, "acTL", 4) == 0 || std::memcmp(type, "fcTL", 4) == 0 ||
                               std::memcmp(type, "fdAT", 4) == 0;
        animated = animated || std::memcmp(type, "acTL", 4) == 0;
        if (!animation) { out.insert(out.end(), bytes.begin() + offset, bytes.begin() + offset + 12 + length); }
        offset += 12 + length;
    }
    return animated ? out : std::vector<std::uint8_t>{};
}

} // namespace infernix::media::decode
