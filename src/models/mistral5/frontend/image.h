#pragma once

// Mistral 5's image encoder: mistral-common 2.0.0rc1's ImageEncoder (tokens/tokenizers/image.py; design
// docs/maintainer/mistral5_nano-design.md §15, SQ9) with the tower's config (patch 14, max side 1540, merge 2).
//
// An image takes a grid of (patch * merge)-pixel cells: a side past the max side first scales both by
// max(height, width) / max side, rounded half to even and at least 1, and each side then takes (side - 1) / cell + 1
// cells. The source image (not the capped size) is resized to exactly the grid with OpenCV's INTER_AREA on float32
// RGB (resize_area), then v / 255, minus the CLIP mean, over the CLIP std, each in float32, channel-first. A source
// with transparency is first composited over white as Pillow's paste does. Its tokens are rows of [IMG] ending
// [IMG_BREAK], the last [IMG_END].
//
// Not the reference's: the media decoder applies an EXIF orientation, which mistral-common's Image.open does not; an
// RGB PNG's tRNS colour becomes transparency here (Pillow keeps an RGB image as it is); 16-bit and CMYK sources follow
// the decoder's conversions, not Pillow's.

#include "infernix/types.h"
#include "models/mistral5/config.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace infernix::models::mistral5 {

struct ImageGrid {
    std::int32_t cols = 0; // cells across
    std::int32_t rows = 0; // cells down
    std::int32_t cell = 0; // pixels a cell side (patch * merge)

    [[nodiscard]] std::int32_t width() const noexcept { return cols * cell; }
    [[nodiscard]] std::int32_t height() const noexcept { return rows * cell; }
    // The image's tokens: cells plus one break or end a row.
    [[nodiscard]] std::size_t tokens() const noexcept {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols + 1);
    }
};

// The grid of a width x height image (both at least 1).
[[nodiscard]] ImageGrid image_grid(std::int32_t width, std::int32_t height, const VisionConfig& config);

// The image tokens' ids ([IMG], [IMG_BREAK], [IMG_END]).
struct ImageTokens {
    TokenId img = -1, img_break = -1, img_end = -1;

    [[nodiscard]] static ImageTokens of(const VisionConfig& config) noexcept {
        return {config.image_token, config.image_break_token, config.image_end_token};
    }
};

// Appends the grid's tokens: each row [IMG] x cols then [IMG_BREAK], the last [IMG_END].
template <typename Id>
void append_image_tokens(const ImageGrid& grid, const ImageTokens& ids, std::vector<Id>& out) {
    for (std::int32_t r = 0; r < grid.rows; ++r) {
        out.insert(out.end(), static_cast<std::size_t>(grid.cols), static_cast<Id>(ids.img));
        out.push_back(static_cast<Id>(r + 1 == grid.rows ? ids.img_end : ids.img_break));
    }
}

// OpenCV's cv::resize(INTER_AREA) of a float32 image of interleaved channels (1 to 4) to out_width x out_height,
// computed as OpenCV 5.1's CPU code computes it (separate multiplies and adds, its tables and orders): area
// averaging when both sides shrink, whole-factor averaging when both factors are integers, and the linear
// interpolation with area weights otherwise.
[[nodiscard]] std::vector<float> resize_area(std::span<const float> source, std::int32_t width, std::int32_t height,
                                             std::int32_t channels, std::int32_t out_width, std::int32_t out_height);

struct ProcessedImage {
    ImageGrid grid;
    // [3][grid.height()][grid.width()] float32, normalised.
    std::vector<float> pixels;
};

// Processes decoded 8-bit RGB ([height][width][3]) with an optional alpha plane ([height][width], empty when opaque).
[[nodiscard]] ProcessedImage process_pixels(std::span<const std::uint8_t> rgb, std::span<const std::uint8_t> alpha,
                                            std::int32_t width, std::int32_t height, const VisionConfig& config);

// Decodes and processes one image (RequestError InvalidMedia or MediaBudgetExceeded on a refused one); `checkpoint`
// (it may throw) runs through the decode.
[[nodiscard]] ProcessedImage process_image(const OwnedMedia& media, const VisionConfig& config,
                                           const std::function<void()>& checkpoint = {});

} // namespace infernix::models::mistral5
