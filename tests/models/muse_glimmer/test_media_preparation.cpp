#include "models/muse_glimmer/vision/media_preparation.h"

#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace v = infernix::models::muse_glimmer::vision;

void require(bool good, const char* why) {
    if (!good) { throw std::runtime_error(why); }
}

template<class F>
void rejects(F action, const char* why) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    require(false, why);
}

std::vector<std::uint8_t> frame(const v::Layout& l, unsigned n) {
    std::vector<std::uint8_t> rgb(std::size_t(l.target_width) * l.target_height * 3);
    for (std::uint32_t y = 0; y < l.target_height; ++y) {
        for (std::uint32_t x = 0; x < l.target_width; ++x) {
            for (unsigned channel = 0; channel < 3; ++channel) {
                rgb[(std::size_t(y) * l.target_width + x) * 3 + channel] =
                    static_cast<std::uint8_t>(n * 47 + y * 3 + x * 5 + channel * 7);
            }
        }
    }
    return rgb;
}

} // namespace

int main() {
    try {
        // Official smart_resize reproduced with CPython 3.11 x64 set iteration, including
        // tied square grids, unequal factor pairs and capped landscape/portrait dimensions.
        struct Case {
            unsigned h, w, ih, iw, vh, vw;
        };
        constexpr std::array cases{
            Case{1, 1, 28, 28, 56, 56}, Case{29, 29, 28, 28, 56, 56}, Case{55, 55, 28, 28, 56, 56},
            Case{57, 57, 84, 84, 56, 56}, Case{127, 255, 140, 280, 112, 224},
            Case{1080, 1920, 1092, 1932, 672, 1176}, Case{1920, 1080, 1932, 1092, 1176, 672},
            Case{4110, 7333, 1344, 2380, 672, 1176}, Case{28, 56, 28, 56, 56, 56},
        };
        for (const auto c : cases) {
            const auto image = v::plan(v::Kind::Image, c.h, c.w);
            const auto video = v::plan(v::Kind::Video, c.h, c.w, 3);
            require(image.target_height == c.ih && image.target_width == c.iw, "reference image grid");
            require(video.target_height == c.vh && video.target_width == c.vw, "reference video grid");
            require(image.grid_t == 1 && image.patch_rows() == image.projected_tokens() * 4, "image merge");
            require(video.grid_t == 2 && video.patch_rows() == video.projected_tokens() * 16, "video pooling + merge");
        }
        rejects([] { (void)v::plan(v::Kind::Image, 0, 28); }, "zero extent accepted");
        rejects([] { (void)v::plan(v::Kind::Image, 1, 4294967295U); }, "cap-breaking reference fallback accepted");
        rejects([] { (void)v::plan(v::Kind::Video, 28, 28, 601); }, "frame cap ignored");

        const auto image = v::plan(v::Kind::Image, 28, 28);
        require(v::image_expansion(image) == "<|image_start|><|patch|><|image_end|>", "image sentinels/order");
        const auto rgb = frame(image, 0);
        const std::array<std::span<const std::uint8_t>, 1> image_bytes{rgb};
        require(image.packed_bytes() == image.patch_rows() * v::kPatchElements / 2, "a still patch holds one frame");
        std::vector<std::uint8_t> pixels(image.packed_bytes());
        std::uint32_t rows = 0;
        v::pack_resized_rgb24(image, image_bytes, pixels, [&] { ++rows; });
        require(rows == image.grid_h, "no bounded cancellation checkpoint");
        constexpr std::uint32_t channel = 14 * 14, temporal = 3 * channel;
        const auto norm = [](unsigned byte) { return static_cast<std::uint8_t>(byte); };
        require(v::patch_value(0) == -1 && v::patch_value(255) == 1 && v::patch_value(5) == (5.0F - 127.5F) / 127.5F,
                "the processor's fused rescale and normalization");
        require(pixels[0] == norm(0) && pixels[1] == norm(5) && pixels[14] == norm(3), "row-major pixels");
        require(pixels[channel] == norm(7) && pixels[2 * channel] == norm(14), "RGB channel packing");
        require(pixels[temporal] == norm(70) && pixels[2 * temporal] == norm(42), "raster patch order");
        { // The image as the one frame of a video: its pairs hold the image's patches twice.
            auto still       = image;
            still.kind       = v::Kind::Video;
            still.grid_h     = still.grid_w = 4;
            still.target_height = still.target_width = 56;
            auto whole       = v::plan(v::Kind::Image, 56, 56);
            const auto large = frame(whole, 0);
            const std::array<std::span<const std::uint8_t>, 1> one{large};
            std::vector<std::uint8_t> once(whole.packed_bytes()), twice(still.packed_bytes());
            v::pack_resized_rgb24(whole, one, once);
            v::pack_resized_rgb24(still, one, twice);
            bool same = twice.size() == 2 * once.size();
            for (std::size_t p = 0; same && p < whole.patch_rows(); ++p) {
                for (std::size_t t = 0; t < v::kTemporalPatch; ++t) {
                    same = same && std::equal(once.begin() + static_cast<std::ptrdiff_t>(p * temporal), once.begin() + static_cast<std::ptrdiff_t>((p + 1) * temporal),
                                              twice.begin() + static_cast<std::ptrdiff_t>((p * v::kTemporalPatch + t) * temporal));
                }
            }
            require(same, "a still patch is not each frame of its pair");
        }
        rejects([&] { v::pack_resized_rgb24(image, image_bytes, std::span(pixels).first(1)); },
                "accepted undersized patch storage");

        const auto video = v::plan(v::Kind::Video, 56, 56, 3);
        const std::array samples{0.05, 0.5, 1.25};
        const auto rgb0 = frame(video, 0), rgb1 = frame(video, 1), rgb2 = frame(video, 2);
        const std::array<std::span<const std::uint8_t>, 3> frame_bytes{rgb0, rgb1, rgb2};
        pixels.resize(video.packed_bytes());
        v::pack_resized_rgb24(video, frame_bytes, pixels);
        const auto group = std::size_t(video.grid_h) * video.grid_w * v::kPatchElements;
        require(pixels[0] == norm(0) && pixels[temporal] == norm(47) &&
                pixels[group] == norm(94) && pixels[group + temporal] == norm(94), "video temporal packing/odd frame repeat");
        require(v::video_expansion(video, samples) ==
                "<|vid_start|>Time: 0.1s<|video|><|vid_frame_separator|>Time: 1.2s<|video|><|vid_end|>",
                "timestamps use the first frame of each temporal pair and Python fixed precision");
        rejects([&] { (void)v::video_expansion(video, std::span(samples).first(2)); }, "timestamp cardinality");
        auto invalid = samples;
        invalid[0] = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { (void)v::video_expansion(video, invalid); }, "non-finite timestamp accepted");
        rejects([&] { (void)v::image_expansion(video); }, "video accepted as image");

        std::cout << "Muse 1.5 CPU media plan, RGB pack and expansion fixtures passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
