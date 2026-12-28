#pragma once

// Inkling 2's image processor (transformers' Inkling2ImageProcessor; design docs/maintainer/inkling2_mini-design.md
// §15): RGB as decoded, a transparent image composited over a 204/153 checkerboard of 8-pixel squares
// ((rgb * a + bg * (255 - a) + 127) / 255), padded right and bottom to whole (patch * merge)-pixel cells with -1 on
// the 0-255 scale, (v - 127.5) / 127.5 in FP32, then BF16. One image token per cell. The reference never resizes; an
// image of more cells than the budget (--vision-max-merged) is first downscaled (bicubic) to the largest whole cells
// that fit with its aspect kept (smart_resize's floor), or refused when its request says so. A request's long-side cap
// (OwnedMedia::image_max_long_side, OpenAI's detail 'low' = 512) downscales the same way first: to the whole cells
// whose longer side is at most the cap, the aspect kept.

#include "infernix/types/prompt.h"
#include "models/inkling2/config.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace infernix::models::inkling2 {

struct ProcessedImage {
    std::int32_t rows = 0; // cells down
    std::int32_t cols = 0; // cells across
    MediaGeometry source;  // the decoded size
    // BF16 [merge^2 rows cols][3 patch^2]: patches merge-major (cell row-major, then (dy, dx)), values (ky, kx, c).
    std::shared_ptr<const std::vector<std::uint16_t>> patches;
    std::uint64_t patch_key = 0; // of every word of `patches` (patch_words_key): the prefix cache's identity of the image
    [[nodiscard]] std::int32_t cells() const noexcept { return rows * cols; }
    [[nodiscard]] static std::uint64_t patch_bytes(std::uint64_t cells, const VisionConfig& config) noexcept {
        const std::uint64_t side = static_cast<std::uint64_t>(config.cell());
        return cells * side * side * 3 * sizeof(std::uint16_t);
    }
};

// A step of the image keys' hash.
[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    return state ^ (state >> 31U);
}

[[nodiscard]] std::uint64_t patch_words_key(const std::vector<std::uint16_t>& words) noexcept;

// The cells an image of this size takes (after the long-side cap's and the budget's downscales), without decoding it:
// `resized` either downscale, `over_budget` the budget's (a request may refuse that one).
struct ImageCells {
    std::int32_t rows = 0, cols = 0;
    bool resized     = false;
    bool over_budget = false;
};
[[nodiscard]] ImageCells image_cells(std::int32_t width, std::int32_t height, const VisionConfig& config,
                                     std::uint32_t max_cells, std::uint32_t max_long_side = 0);

// Decodes and processes one image (RequestError InvalidMedia or MediaBudgetExceeded on a refused one). `into`: the vector that takes
// its patches (null: a new one).
[[nodiscard]] ProcessedImage process_image(const OwnedMedia& media, const VisionConfig& config, std::uint32_t max_cells,
                                           const std::function<void()>& checkpoint            = {},
                                           std::shared_ptr<std::vector<std::uint16_t>> into = nullptr);

// The geometry of an image without decoding its pixels; `checkpoint` (it may throw) runs through the probe's chunk and
// scanline walk.
// `decoded`: its pixels are read next or were before, so its headers are enough here.
[[nodiscard]] MediaGeometry image_geometry(const OwnedMedia& media, const std::function<void()>& checkpoint = {}, bool decoded = false);

} // namespace infernix::models::inkling2
