#include "models/mistral5/frontend/image.h"

#include "media/decode/decode.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

// Bit-for-bit OpenCV needs every product rounded before its sum: this file's arithmetic must not be contracted into
// fused multiply-adds (MSVC's /fp:precise does not; GCC and Clang get -ffp-contract=off from sources.cmake).

namespace infernix::models::mistral5 {
namespace {

// CLIP's statistics (mistral-common DATASET_MEAN / DATASET_STD), as float32 as numpy holds them.
constexpr float kMean[3] = {0.48145466F, 0.4578275F, 0.40821073F};
constexpr float kStd[3]  = {0.26862954F, 0.26130258F, 0.27577711F};

// OpenCV's saturate_cast<int>(double): round half to even.
int round_even(double v) { return static_cast<int>(std::nearbyint(v)); }

// The general shrink (ResizeArea_Invoker over computeResizeAreaTab's tables).
struct AreaTap {
    int si = 0, di = 0;
    float alpha = 0;
};

std::vector<AreaTap> area_table(int ssize, int dsize, int cn, double scale) {
    std::vector<AreaTap> tab;
    tab.reserve(static_cast<std::size_t>(ssize) * 2);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1      = dx * scale;
        const double fsx2      = fsx1 + scale;
        const double cell      = std::min(scale, ssize - fsx1);
        int sx1                = static_cast<int>(std::ceil(fsx1));
        int sx2                = static_cast<int>(std::floor(fsx2));
        sx2                    = std::min(sx2, ssize - 1);
        sx1                    = std::min(sx1, sx2);
        const auto emit = [&](int si, float alpha) { tab.push_back({si * cn, dx * cn, alpha}); };
        if (sx1 - fsx1 > 1e-3) { emit(sx1 - 1, static_cast<float>((sx1 - fsx1) / cell)); }
        for (int sx = sx1; sx < sx2; ++sx) { emit(sx, static_cast<float>(1.0 / cell)); }
        if (fsx2 - sx2 > 1e-3) { emit(sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)); }
    }
    return tab;
}

void resize_area_general(const float* src, int sw, int sh, int cn, float* dst, int dw, int dh, double scale_x,
                         double scale_y) {
    const std::vector<AreaTap> xtab = area_table(sw, dw, cn, scale_x);
    const std::vector<AreaTap> ytab = area_table(sh, dh, 1, scale_y);
    const std::size_t width         = static_cast<std::size_t>(dw) * cn;
    std::vector<float> buf(width), sum(width);
    std::size_t j = 0;
    for (int dy = 0; dy < dh; ++dy) {
        bool first = true;
        for (; j < ytab.size() && ytab[j].di == dy; ++j) {
            const float beta = ytab[j].alpha;
            const float* row = src + static_cast<std::size_t>(ytab[j].si) * sw * cn;
            std::fill(buf.begin(), buf.end(), 0.0F);
            for (const AreaTap& tap : xtab) {
                for (int c = 0; c < cn; ++c) {
                    const float product = row[tap.si + c] * tap.alpha;
                    buf[tap.di + c]     = buf[tap.di + c] + product;
                }
            }
            for (std::size_t x = 0; x < width; ++x) {
                const float product = beta * buf[x];
                sum[x]              = first ? product : sum[x] + product;
            }
            first = false;
        }
        std::copy(sum.begin(), sum.end(), dst + static_cast<std::size_t>(dy) * width);
    }
}

// Whole-factor shrink (resizeAreaFast_Invoker): the factor's pixels summed row-major, four at a time, times 1/area.
void resize_area_fast(const float* src, int sw, int cn, float* dst, int dw, int dh, int ix, int iy) {
    const int area    = ix * iy;
    const float scale = 1.0F / static_cast<float>(area);
    std::vector<std::size_t> ofs;
    for (int sy = 0; sy < iy; ++sy) {
        for (int sx = 0; sx < ix; ++sx) {
            ofs.push_back(static_cast<std::size_t>(sy) * sw * cn + static_cast<std::size_t>(sx) * cn);
        }
    }
    for (int dy = 0; dy < dh; ++dy) {
        const float* row = src + static_cast<std::size_t>(dy) * iy * sw * cn;
        float* out       = dst + static_cast<std::size_t>(dy) * dw * cn;
        for (int dx = 0; dx < dw * cn; ++dx) {
            const float* s = row + static_cast<std::size_t>(ix) * (dx / cn) * cn + dx % cn;
            float total    = 0.0F;
            int k          = 0;
            for (; k <= area - 4; k += 4) { total = total + (((s[ofs[k]] + s[ofs[k + 1]]) + s[ofs[k + 2]]) + s[ofs[k + 3]]); }
            for (; k < area; ++k) { total = total + s[ofs[k]]; }
            out[dx] = total * scale;
        }
    }
}

// Enlarging or mixed (resizeGeneric_ with the area mode's linear weights).
void resize_area_linear(const float* src, int sw, int sh, int cn, float* dst, int dw, int dh, double inv_x,
                        double inv_y, double scale_x, double scale_y) {
    const std::size_t width = static_cast<std::size_t>(dw) * cn;
    std::vector<int> xofs(width);
    std::vector<float> alpha(width * 2);
    int xmax = dw;
    for (int dx = 0; dx < dw; ++dx) {
        int sx   = static_cast<int>(std::floor(dx * scale_x));
        float fx = static_cast<float>((dx + 1) - (sx + 1) * inv_x);
        fx       = fx <= 0 ? 0.0F : fx - std::floor(fx);
        if (sx < 0) { fx = 0, sx = 0; }
        if (sx + 1 >= sw) {
            xmax = std::min(xmax, dx);
            if (sx >= sw - 1) { fx = 0, sx = sw - 1; }
        }
        for (int c = 0; c < cn; ++c) {
            xofs[static_cast<std::size_t>(dx) * cn + c]          = sx * cn + c;
            alpha[(static_cast<std::size_t>(dx) * cn + c) * 2]     = 1.0F - fx;
            alpha[(static_cast<std::size_t>(dx) * cn + c) * 2 + 1] = fx;
        }
    }
    const std::size_t two_tap = static_cast<std::size_t>(xmax) * cn;
    // A source row resized across (HResizeLinear): two taps up to xmax, the clamped pixel after.
    const auto across = [&](int sy, float* out) {
        const float* s = src + static_cast<std::size_t>(sy) * sw * cn;
        for (std::size_t x = 0; x < two_tap; ++x) {
            const float a = s[xofs[x]] * alpha[x * 2];
            const float b = s[xofs[x] + cn] * alpha[x * 2 + 1];
            out[x]        = a + b;
        }
        for (std::size_t x = two_tap; x < width; ++x) { out[x] = s[xofs[x]]; }
    };
    std::vector<float> rows(width * 2);
    int held[2] = {-1, -1};
    for (int dy = 0; dy < dh; ++dy) {
        const int sy0 = static_cast<int>(std::floor(dy * scale_y));
        float fy      = static_cast<float>((dy + 1) - (sy0 + 1) * inv_y);
        fy            = fy <= 0 ? 0.0F : fy - std::floor(fy);
        const float b0 = 1.0F - fy, b1 = fy;
        const int sy[2] = {std::clamp(sy0, 0, sh - 1), std::clamp(sy0 + 1, 0, sh - 1)};
        for (int k = 0; k < 2; ++k) {
            if (held[k] != sy[k]) {
                across(sy[k], rows.data() + k * width);
                held[k] = sy[k];
            }
        }
        float* out = dst + static_cast<std::size_t>(dy) * width;
        for (std::size_t x = 0; x < width; ++x) {
            const float a = rows[x] * b0;
            const float b = rows[width + x] * b1;
            out[x]        = a + b;
        }
    }
}

[[noreturn]] void refuse(const media::decode::Error& error) {
    throw RequestError(error.kind() == media::decode::ErrorKind::BudgetExceeded ? RequestErrorKind::MediaBudgetExceeded
                                                                                 : RequestErrorKind::InvalidMedia,
                       std::string("Mistral 5 image: ") + error.what());
}

// The geometry probe and the decode read an image alike: alpha kept (compositing), the caller's checkpoint.
media::decode::Policy decode_policy(const std::function<void()>& checkpoint) {
    media::decode::Policy policy;
    policy.keep_alpha = true;
    policy.checkpoint = checkpoint;
    return policy;
}

} // namespace

ImageGrid image_grid(std::int32_t width, std::int32_t height, const VisionConfig& config, std::uint32_t max_side_cap) {
    if (width < 1 || height < 1) { throw std::invalid_argument("mistral5 image: an image has no pixels"); }
    const std::int32_t cell = static_cast<std::int32_t>(config.patch * config.merge);
    const double max_side =
        max_side_cap == 0 ? config.max_image_size : std::min(config.max_image_size, max_side_cap);
    std::int64_t w = width, h = height;
    // mistral-common's _image_to_num_tokens: ratio in double, Python's round (half to even), at least 1.
    const double ratio = std::max(static_cast<double>(height) / max_side, static_cast<double>(width) / max_side);
    if (ratio > 1) {
        w = std::max<std::int64_t>(static_cast<std::int64_t>(std::nearbyint(static_cast<double>(width) / ratio)), 1);
        h = std::max<std::int64_t>(static_cast<std::int64_t>(std::nearbyint(static_cast<double>(height) / ratio)), 1);
    }
    return {.cols = static_cast<std::int32_t>((w - 1) / cell + 1),
            .rows = static_cast<std::int32_t>((h - 1) / cell + 1),
            .cell = cell};
}

ImageFit fit_image(std::int32_t width, std::int32_t height, const VisionConfig& config, std::uint32_t max_side,
                   std::uint32_t max_cells) {
    const std::uint32_t side = max_side == 0 ? config.max_image_size : std::min(config.max_image_size, max_side);
    ImageFit fit{.grid = image_grid(width, height, config, side)};
    fit.resized = !(fit.grid == image_grid(width, height, config));
    if (max_cells == 0 || fit.grid.cells() <= max_cells) { return fit; }
    fit.over_budget = fit.resized = true;
    // A lower max side never adds cells (each side's rounding is monotone), and a max side at or above the image's
    // longer side leaves it as it is: the largest side that fits lies below both. Side 1 is one cell.
    std::uint32_t fits = 1;
    std::uint32_t over = std::min(side, static_cast<std::uint32_t>(std::max(width, height)));
    while (over - fits > 1) {
        const std::uint32_t mid = fits + (over - fits) / 2;
        if (image_grid(width, height, config, mid).cells() <= max_cells) {
            fits = mid;
        } else {
            over = mid;
        }
    }
    fit.grid = image_grid(width, height, config, fits);
    return fit;
}

std::vector<float> resize_area(std::span<const float> source, std::int32_t width, std::int32_t height,
                               std::int32_t channels, std::int32_t out_width, std::int32_t out_height) {
    if (width < 1 || height < 1 || out_width < 1 || out_height < 1 || channels < 1 || channels > 4 ||
        source.size() != static_cast<std::size_t>(width) * height * channels) {
        throw std::invalid_argument("mistral5 resize_area: bad sizes");
    }
    std::vector<float> out(static_cast<std::size_t>(out_width) * out_height * channels);
    if (out_width == width && out_height == height) {
        std::copy(source.begin(), source.end(), out.begin());
        return out;
    }
    // cv::resize with a destination size, then hal::resize's choice.
    const double inv_x = static_cast<double>(out_width) / width, inv_y = static_cast<double>(out_height) / height;
    const double scale_x = 1.0 / inv_x, scale_y = 1.0 / inv_y;
    const int ix = round_even(scale_x), iy = round_even(scale_y);
    const bool whole = std::abs(scale_x - ix) < DBL_EPSILON && std::abs(scale_y - iy) < DBL_EPSILON;
    if (scale_x >= 1 && scale_y >= 1) {
        if (whole) {
            resize_area_fast(source.data(), width, channels, out.data(), out_width, out_height, ix, iy);
        } else {
            resize_area_general(source.data(), width, height, channels, out.data(), out_width, out_height, scale_x,
                                scale_y);
        }
    } else {
        resize_area_linear(source.data(), width, height, channels, out.data(), out_width, out_height, inv_x, inv_y,
                           scale_x, scale_y);
    }
    return out;
}

ProcessedImage process_pixels(std::span<const std::uint8_t> rgb, std::span<const std::uint8_t> alpha,
                              std::int32_t width, std::int32_t height, const VisionConfig& config) {
    return process_pixels(rgb, alpha, width, height, config, image_grid(width, height, config));
}

ProcessedImage process_pixels(std::span<const std::uint8_t> rgb, std::span<const std::uint8_t> alpha,
                              std::int32_t width, std::int32_t height, const VisionConfig& config,
                              const ImageGrid& grid) {
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (width < 1 || height < 1 || rgb.size() != pixels * 3 || (!alpha.empty() && alpha.size() != pixels)) {
        throw std::invalid_argument("mistral5 image: the planes do not match the size");
    }
    if (grid.cols < 1 || grid.rows < 1 || grid.cell != static_cast<std::int32_t>(config.patch * config.merge)) {
        throw std::invalid_argument("mistral5 image: the grid does not match the vision config");
    }
    ProcessedImage out;
    out.grid   = grid;
    out.source = {.width = width, .height = height};
    // RGB as float32, a transparent source over white first (Pillow's paste with its own alpha: DIV255 rounding).
    std::vector<float> source(pixels * 3);
    for (std::size_t i = 0; i < pixels; ++i) {
        const int a = alpha.empty() ? 255 : alpha[i];
        for (int c = 0; c < 3; ++c) {
            int v = rgb[i * 3 + c];
            if (a != 255) {
                const int t = 255 * (255 - a) + v * a + 128;
                v           = ((t >> 8) + t) >> 8;
            }
            source[i * 3 + c] = static_cast<float>(v);
        }
    }
    const std::int32_t w = out.grid.width(), h = out.grid.height();
    const std::vector<float> resized = resize_area(source, width, height, 3, w, h);
    // normalize(): / 255, - mean, / std, each rounded to float32; channel-first.
    const std::size_t plane = static_cast<std::size_t>(w) * h;
    out.pixels.resize(plane * 3);
    for (std::size_t i = 0; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = resized[i * 3 + c] / 255.0F;
            v       = v - kMean[c];
            v       = v / kStd[c];
            out.pixels[static_cast<std::size_t>(c) * plane + i] = v;
        }
    }
    return out;
}

ImageGrid request_grid(const OwnedMedia& media, MediaGeometry size, const VisionConfig& config,
                       std::uint32_t max_cells) {
    const ImageFit fit = fit_image(size.width, size.height, config, media.image_max_long_side, max_cells);
    if (fit.over_budget && media.image_resize_policy == ImageResizePolicy::RejectOversized) {
        const ImageGrid whole = image_grid(size.width, size.height, config, media.image_max_long_side);
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "Mistral 5 image: " + std::to_string(size.width) + " x " + std::to_string(size.height) +
                               " takes " + std::to_string(whole.cells()) + " image cells, more than the " +
                               std::to_string(max_cells) +
                               " --vision-max-merged allows, and the request refuses downsizing");
    }
    return fit.grid;
}

MediaGeometry image_geometry(const OwnedMedia& media, const std::function<void()>& checkpoint, bool decoded) {
    if (media.kind != MediaKind::Image) {
        throw RequestError(RequestErrorKind::InvalidMedia, "Mistral 5 takes images, not video");
    }
    try {
        const media::decode::ImageInfo info = decoded ? media::decode::size_before_decode(media.bytes, decode_policy(checkpoint))
                                                      : media::decode::inspect_image(media.bytes, decode_policy(checkpoint));
        return {.width = info.width, .height = info.height};
    } catch (const media::decode::Error& error) {
        refuse(error);
    }
}

ProcessedImage process_image(const OwnedMedia& media, const VisionConfig& config, std::uint32_t max_cells,
                             const std::function<void()>& checkpoint) {
    if (media.kind != MediaKind::Image) {
        throw RequestError(RequestErrorKind::InvalidMedia, "Mistral 5 takes images, not video");
    }
    media::decode::Image image;
    try {
        image = media::decode::decode_image(media.bytes, decode_policy(checkpoint));
    } catch (const media::decode::Error& error) {
        refuse(error);
    }
    const ImageGrid grid = request_grid(media, {.width = image.width, .height = image.height}, config, max_cells);
    return process_pixels(image.rgb, image.alpha, image.width, image.height, config, grid);
}

} // namespace infernix::models::mistral5
