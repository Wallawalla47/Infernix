#pragma once

#include <cstdint>
#include <functional>
#include <span>

#include "media/decode/decode.h"

namespace infernix::media::decode {

// True when the first 8 bytes are the PNG file signature.
bool is_png(std::span<const std::uint8_t> bytes);

// Display dimensions of a PNG from its IHDR chunk. Enforces the decoded-pixel
// budget and throws std::invalid_argument for a non-PNG or truncated header.
ImageInfo png_image_info(std::span<const std::uint8_t> bytes, std::uint64_t max_decoded_pixels,
                         const std::function<void()>& checkpoint = {});

// The payload of the first eXIf chunk (a TIFF stream; an "Exif\0\0" prefix some writers add is skipped), empty when the
// PNG has none or its chunk stream is malformed (decoding reports that).
std::span<const std::uint8_t> png_exif_payload(std::span<const std::uint8_t> bytes);

// Decode a PNG (non-interlaced or Adam7) into 24-bit RGB. Supports color types 0,2,3,4,6
// (gray, RGB, palette, gray+alpha, RGBA) at bit depths 1,2,4,8,16. Alpha is
// dropped (the color samples stay as stored), as the FFmpeg image path and
// Pillow's convert("RGB") (transformers' load_image) drop it; with keep_alpha a
// transparent image (an alpha channel or tRNS) also returns its alpha plane.
// Throws std::invalid_argument for malformed input and
// Error(ErrorKind::BudgetExceeded) when the pixel budget is exceeded. The stored pixels are returned: the eXIf
// orientation is applied by the caller. `checkpoint` (when set) runs for each chunk and each scanline; what it throws
// propagates unchanged.
Image decode_png(std::span<const std::uint8_t> bytes, std::uint64_t max_decoded_pixels, bool keep_alpha = false,
                 const std::function<void()>& checkpoint = {});

} // namespace infernix::media::decode