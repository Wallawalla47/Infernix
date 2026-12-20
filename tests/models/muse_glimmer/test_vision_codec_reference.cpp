#include "models/muse_glimmer/vision/video_codec.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace v = infernix::models::muse_glimmer::vision;
namespace d = infernix::media::decode;

std::vector<std::uint8_t> read(const std::string& name) {
    const auto dir = std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests/models/muse_glimmer/fixtures/codec";
    std::ifstream f(dir / name, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot read fixture " + name); }
    return {std::istreambuf_iterator<char>(f), {}};
}

void require(bool good, const char* why) {
    if (!good) { throw std::runtime_error(why); }
}

int main() {
    try {
        d::Policy policy;
        constexpr std::size_t stride = 28 * 28 * 3;
        const auto frame = [](unsigned index) {
            std::vector<std::uint8_t> data(stride);
            for (unsigned y = 0; y < 28; ++y) {
                for (unsigned x = 0; x < 28; ++x) {
                    for (unsigned c = 0; c < 3; ++c) {
                        data[(y * 28 + x) * 3 + c] = static_cast<std::uint8_t>(index * 19 + y * 7 + x * 3 + c * 43);
                    }
                }
            }
            return d::Image{.width = 28, .height = 28, .rgb = std::move(data)};
        };
        const auto movie = read("exact.mkv");
        const auto original = d::decode_video(movie, policy, 2, 2, 600);
        require(original.indices == std::vector<int>{0, 18, 37, 55}, "shared historical rounded path changed");
        const auto exact = read("exact.mkv");
        std::vector<int> observed;
        const auto decoded = d::decode_selected_video(exact, policy, [&](int total, double fps) {
            require(total == 56 && fps == 24.0, "unexpected nominal fps or verified frame count");
            observed = {0, 18, 36, 55};
            return observed;
        }, 600);
        require(decoded.indices == observed && decoded.frames.size() == 4, "exact ordinal selection not preserved");
        for (std::size_t i = 0; i < observed.size(); ++i) {
            require(decoded.frames[i].rgb == frame(static_cast<unsigned>(observed[i])).rgb, "wrong selected RGB frame");
        }
        const auto model = v::prepare_encoded_video(exact, policy);
        const auto expected = v::sample_video(56, 24.0);
        std::vector<d::Image> unique;
        for (const auto i : expected.frame_indices) { unique.push_back(frame(i)); }
        std::vector<const d::Image*> pointers;
        for (const auto& i : unique) { pointers.push_back(&i); }
        const auto rerender = v::prepare_sampled_video(pointers, expected);
        require(model.patches == rerender.patches && model.expansion == rerender.expansion,
                "encoded video path does not match raw Muse sample indices and patches");
        const auto one = v::prepare_encoded_video(read("one.mkv"), policy);
        const auto one_expected = v::sample_video(1, 24.0);
        const auto x = frame(0);
        const std::array one_raw{&x, &x};
        const auto one_rerender = v::prepare_sampled_video(one_raw, one_expected);
        require(one.patches == one_rerender.patches && one.expansion == one_rerender.expansion,
                "one-frame video was not decoded once and duplicated correctly");
        const auto png = read("one.png");
        const auto jpg = read("one.jpg");
        const auto jpeg_rgb = read("jpeg.pillow.rgb24");
        require(d::decode_image(png, policy).rgb == x.rgb, "lossless PNG RGB differs");
        require(d::decode_image(jpg, policy).rgb == jpeg_rgb, "libjpeg vs Pillow RGB differs");
        require(v::prepare_encoded_image(png, policy).patches == v::prepare_rgb_image(x).patches,
                "encoded PNG-to-patch path differs");
        require(v::prepare_encoded_image(jpg, policy).patches ==
                    v::prepare_rgb_image(d::Image{.width = 28, .height = 28, .rgb = jpeg_rgb}).patches,
                "encoded JPEG-to-patch path differs");
        std::cout << "Muse exact codec fixtures passed: PNG, JPEG vs Pillow, 56-frame FFV1 with differing ordinals,"
                     " and singleton FFV1\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
