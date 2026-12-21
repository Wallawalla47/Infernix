// Mistral 5's image encoder (models/mistral5/frontend/image.h) against mistral-common's ImageEncoder with OpenCV
// (tests/fixtures/mistral5/image_golden.json, written by generate_image_golden.py): every case's grid and tokens, and
// its processed float32 image bit for bit (a weighted sum of every value's bits, and the stored values or samples,
// whose error is reported when they differ). PNG cases go through the media decoder (RGB, RGBA, L, LA, a palette with
// a transparent index); the large cases are formula pixels through process_pixels. CPU only.

#include "models/mistral5/frontend/image.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef INFERNIX_SOURCE_DIR
#error "INFERNIX_SOURCE_DIR must name the source tree"
#endif

namespace {

namespace m5 = infernix::models::mistral5;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::vector<std::uint8_t> base64(const std::string& text) {
    std::vector<std::uint8_t> out;
    std::uint32_t acc = 0;
    int bits          = 0;
    for (const char ch : text) {
        int v = -1;
        if (ch >= 'A' && ch <= 'Z') { v = ch - 'A'; }
        else if (ch >= 'a' && ch <= 'z') { v = ch - 'a' + 26; }
        else if (ch >= '0' && ch <= '9') { v = ch - '0' + 52; }
        else if (ch == '+') { v = 62; }
        else if (ch == '/') { v = 63; }
        if (v < 0) { continue; }
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

std::vector<float> floats(const std::string& text) {
    const std::vector<std::uint8_t> bytes = base64(text);
    std::vector<float> out(bytes.size() / 4);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint32_t bits = 0;
        for (int b = 0; b < 4; ++b) { bits |= static_cast<std::uint32_t>(bytes[i * 4 + b]) << (8 * b); }
        out[i] = std::bit_cast<float>(bits);
    }
    return out;
}

// generate_image_golden.py's formula_rgb.
std::vector<std::uint8_t> formula_rgb(int width, int height, std::uint64_t seed) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint64_t x = (seed << 32) + i + 0x9E3779B97F4A7C15ULL;
        x               = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x               = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x               = x ^ (x >> 31);
        out[i]          = static_cast<std::uint8_t>(x & 255);
    }
    return out;
}

// generate_image_golden.py's bits_checksum.
std::uint64_t bits_checksum(const std::vector<float>& values) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint64_t weight = (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 1) | 1;
        sum += static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(values[i])) * weight;
    }
    return sum;
}

// Differences between `want` and the values at `index(i)`: count, largest absolute and in float32 units.
struct Diff {
    std::size_t count = 0;
    double max_abs    = 0;
    std::int64_t ulps = 0;
};

Diff compare(const std::vector<float>& want, const std::vector<float>& got, std::size_t stride) {
    Diff d;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const float g = got[i * stride];
        if (std::bit_cast<std::uint32_t>(g) == std::bit_cast<std::uint32_t>(want[i])) { continue; }
        ++d.count;
        d.max_abs = std::max(d.max_abs, std::abs(static_cast<double>(g) - want[i]));
        const auto ordered = [](float v) {
            const auto b = static_cast<std::int64_t>(std::bit_cast<std::int32_t>(v));
            return b < 0 ? -(b & 0x7FFFFFFF) : b;
        };
        d.ulps = std::max(d.ulps, std::abs(ordered(g) - ordered(want[i])));
    }
    return d;
}

// The request's long-side cap and the image budget (fit_image, request_grid). A cap at or above the reference's max side
// changes nothing; a lower cap is the reference's rule at that max side (a config whose max side is the cap); over the
// budget, the grid of the largest max side that fits, found by trying every side; a request refusing downsizing is
// refused instead.
void check_fit(const m5::VisionConfig& config) {
    const int sizes[][2] = {{3080, 1009}, {1009, 3080}, {1540, 1540}, {1541, 7}, {600, 400}, {28, 28}, {1, 5000}, {4620, 84}};
    for (const auto& size : sizes) {
        const int w = size[0], h = size[1];
        const std::string name = std::to_string(w) + " x " + std::to_string(h);
        const m5::ImageGrid native = m5::image_grid(w, h, config);
        for (const std::uint32_t cap : {0U, 1540U, 4000U}) {
            const m5::ImageFit fit = m5::fit_image(w, h, config, cap, 0);
            check(fit.grid == native && !fit.resized && !fit.over_budget,
                  name + ": cap " + std::to_string(cap) + " keeps the reference's grid");
        }
        for (const std::uint32_t cap : {512U, 100U, 1U}) {
            m5::VisionConfig lower = config;
            lower.max_image_size   = cap;
            const m5::ImageFit fit = m5::fit_image(w, h, config, cap, 0);
            check(fit.grid == m5::image_grid(w, h, lower) && !fit.over_budget && fit.resized == !(fit.grid == native),
                  name + ": cap " + std::to_string(cap) + " is the reference's rule at that side");
        }
        for (const std::uint32_t budget : {1U, 7U, 100U, 1000U, 3025U}) {
            const m5::ImageFit fit = m5::fit_image(w, h, config, 0, budget);
            const std::string label = name + ": budget " + std::to_string(budget);
            if (native.cells() <= budget) {
                check(fit.grid == native && !fit.resized && !fit.over_budget, label + " admits the reference's grid");
                continue;
            }
            m5::ImageGrid want{};
            for (std::uint32_t side = 1; side <= config.max_image_size; ++side) {
                m5::VisionConfig lower = config;
                lower.max_image_size   = side;
                if (m5::image_grid(w, h, lower).cells() <= budget) { want = m5::image_grid(w, h, lower); }
            }
            check(fit.grid == want && fit.grid.cells() <= budget && fit.over_budget && fit.resized,
                  label + ": the largest side that fits (" + std::to_string(want.cols) + " x " +
                      std::to_string(want.rows) + ", got " + std::to_string(fit.grid.cols) + " x " +
                      std::to_string(fit.grid.rows) + ")");
        }
    }
    infernix::OwnedMedia media;
    media.image_resize_policy = infernix::ImageResizePolicy::RejectOversized;
    const infernix::MediaGeometry big{.width = 3080, .height = 1009};
    bool refused = false;
    try {
        (void)m5::request_grid(media, big, config, 100);
    } catch (const infernix::RequestError& error) {
        refused = error.kind() == infernix::RequestErrorKind::MediaBudgetExceeded;
    }
    check(refused, "an over-budget image whose request refuses downsizing is refused");
    check(m5::request_grid(media, big, config, 3025) == m5::image_grid(3080, 1009, config),
          "a refusing request's image within the budget keeps the reference's grid");
    media.image_resize_policy = infernix::ImageResizePolicy::Downsize;
    check(m5::request_grid(media, big, config, 100) == m5::fit_image(3080, 1009, config, 0, 100).grid,
          "a downsizing request's over-budget image takes the budget's grid");
    media.image_max_long_side = 512;
    check(m5::request_grid(media, big, config, 0) == m5::fit_image(3080, 1009, config, 512, 0).grid &&
              m5::request_grid(media, big, config, 0).cols == 19,
          "a request's long-side cap of 512 takes 19 cells across");
}

} // namespace

int main() {
    try {
        std::ifstream file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "mistral5" /
                           "image_golden.json");
        std::stringstream text;
        text << file.rdbuf();
        const nlohmann::json golden = nlohmann::json::parse(text.str());
        m5::VisionConfig config;
        config.patch             = 14;
        config.max_image_size    = 1540;
        config.merge             = 2;
        config.channels          = 3;
        config.image_token       = 10;
        config.image_break_token = 12;
        config.image_end_token   = 13;
        check(golden.at("image_patch_size") == 14 && golden.at("max_image_size") == 1540 &&
                  golden.at("spatial_merge_size") == 2,
              "the golden's image config is the checkpoint's (params.json's vision encoder)");
        check(golden.at("ids") == nlohmann::json{{"img", 10}, {"img_break", 12}, {"img_end", 13}},
              "the golden's image ids are the checkpoint's");
        std::size_t bit_equal = 0;
        for (const nlohmann::json& c : golden.at("cases")) {
            const std::string name = c.at("name");
            const int width = c.at("width"), height = c.at("height");
            const m5::ImageGrid grid = m5::image_grid(width, height, config);
            check(grid.cols == c.at("cols") && grid.rows == c.at("rows"), name + ": grid");
            std::vector<infernix::TokenId> tokens;
            m5::append_image_tokens(grid, m5::ImageTokens::of(config), tokens);
            bool shape = tokens.size() == c.at("token_count").get<std::size_t>() && tokens.size() == grid.tokens();
            for (std::size_t i = 0; shape && i < tokens.size(); ++i) {
                const bool row_end = (i + 1) % static_cast<std::size_t>(grid.cols + 1) == 0;
                shape = tokens[i] == (!row_end ? 10 : i + 1 == tokens.size() ? 13 : 12);
            }
            check(shape, name + ": tokens");
            m5::ProcessedImage processed;
            if (c.contains("encoded_base64")) {
                infernix::OwnedMedia media;
                media.kind  = infernix::MediaKind::Image;
                media.bytes = base64(c.at("encoded_base64").get<std::string>());
                processed   = m5::process_image(media, config, 0);
            } else {
                const std::vector<std::uint8_t> rgb = formula_rgb(width, height, c.at("formula_seed").get<std::uint64_t>());
                processed = m5::process_pixels(rgb, {}, width, height, config);
            }
            check(processed.grid.cols == grid.cols && processed.grid.rows == grid.rows, name + ": processed grid");
            const std::vector<int> want_shape = c.at("shape");
            check(processed.pixels.size() ==
                      static_cast<std::size_t>(want_shape[0]) * want_shape[1] * want_shape[2] &&
                      want_shape[1] == grid.height() && want_shape[2] == grid.width(),
                  name + ": processed shape");
            const bool exact = std::to_string(bits_checksum(processed.pixels)) == c.at("bits_checksum").get<std::string>();
            bit_equal += exact ? 1 : 0;
            Diff diff;
            if (c.contains("values_base64")) {
                diff = compare(floats(c.at("values_base64")), processed.pixels, 1);
            } else {
                diff = compare(floats(c.at("samples_base64")), processed.pixels, c.at("sample_stride").get<std::size_t>());
            }
            if (!exact || diff.count != 0) {
                std::printf("  %s: checksum %s, %zu stored values differ, max |d| %.3g, %lld ulp\n", name.c_str(),
                            exact ? "equal" : "differs", diff.count, diff.max_abs, static_cast<long long>(diff.ulps));
            }
            check(exact && diff.count == 0, name + ": the processed image bit for bit");
        }
        std::printf("  %zu of %zu images bit-equal to mistral-common with OpenCV %s\n", bit_equal,
                    golden.at("cases").size(), golden.at("opencv").get<std::string>().c_str());
        // resize_area's own boundaries: same size copies; bad sizes refused.
        const std::vector<float> one = {1, 2, 3};
        check(m5::resize_area(one, 1, 1, 3, 1, 1) == one, "a same-size resize copies");
        bool refused = false;
        try {
            (void)m5::resize_area(one, 1, 1, 3, 0, 1);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, "an empty resize is refused");
        check_fit(config);
        // A given grid: the pixels take its size (the frontend's fit of a capped image).
        const std::vector<std::uint8_t> rgb = formula_rgb(300, 200, 7);
        const m5::ImageGrid small{.cols = 4, .rows = 3, .cell = 28};
        const m5::ProcessedImage fitted = m5::process_pixels(rgb, {}, 300, 200, config, small);
        check(fitted.grid == small && fitted.pixels.size() == std::size_t{3} * 84 * 112 && fitted.source.width == 300 &&
                  fitted.source.height == 200,
              "process_pixels resizes to the given grid");
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::printf("%d Mistral 5 image checks failed\n", failures);
        return 1;
    }
    std::printf("Mistral 5 images: grids, tokens, processed images bit for bit\n");
    return 0;
}
