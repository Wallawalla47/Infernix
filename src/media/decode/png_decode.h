#pragma once

#include <cstdint>
#include <functional>
#include <span>

#include "media/decode/decode.h"
#include "media/decode/png_chunks.h"

namespace infernix::media::decode {

// Display dimensions of a PNG from its IHDR chunk. Enforces the decoded-pixel
// budget and throws Error(ErrorKind::InvalidInput) for a non-PNG, a truncated or corrupt chunk stream
// (a bad critical-chunk CRC, an unknown critical chunk, no IDAT or IEND) or no image data.
ImageInfo png_image_info(std::span<const std::uint8_t> bytes, std::uint64_t max_decoded_pixels,
                         const std::function<void()>& checkpoint = {});

// Decode a PNG (non-interlaced or Adam7) into 24-bit RGB. Supports color types 0,2,3,4,6
// (gray, RGB, palette, gray+alpha, RGBA) at bit depths 1,2,4,8,16. Alpha is
// dropped (the color samples stay as stored), as the FFmpeg image path and
// Pillow's convert("RGB") (transformers' load_image) drop it; with keep_alpha a
// transparent image (an alpha channel or tRNS) also returns its alpha plane.
// Only the default image (the IDAT data) is decoded: an APNG shows its poster, as PNG decoders without animation do.
// Throws Error(ErrorKind::InvalidInput) for malformed input and
// Error(ErrorKind::BudgetExceeded) when the pixel budget is exceeded. The stored pixels are returned: the eXIf
// orientation is applied by the caller. `checkpoint` (when set) runs for each chunk and each scanline; what it throws
// propagates unchanged.
Image decode_png(std::span<const std::uint8_t> bytes, std::uint64_t max_decoded_pixels, bool keep_alpha = false,
                 const std::function<void()>& checkpoint = {});

} // namespace infernix::media::decode