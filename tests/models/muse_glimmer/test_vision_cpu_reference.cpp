#include "models/muse_glimmer/vision/media_cpu.h"

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace v = infernix::models::muse_glimmer::vision;
namespace decoding = infernix::media::decode;
using Json = nlohmann::json;

struct Fnv {
    std::uint64_t u = 0xcbf29ce484222325ULL;
    void byte(std::uint8_t value) { u = (u ^ value) * 0x100000001b3ULL; }
    void word(std::uint64_t value, unsigned bytes) {
        for (unsigned i = 0; i < bytes; ++i) { byte(static_cast<std::uint8_t>(value >> (i * 8))); }
    }
    static std::string format(std::uint64_t value) {
        std::ostringstream s;
        s << std::hex << std::setw(16) << std::setfill('0') << value;
        return s.str();
    }
};

void require(bool what, const std::string& why) {
    if (!what) { throw std::runtime_error(why); }
}

template<class E, class F>
void rejects(F operation, const char* why) {
    try { operation(); } catch (const E&) { return; }
    throw std::runtime_error(why);
}

std::vector<std::uint8_t> frame(std::uint32_t h, std::uint32_t w, unsigned salt) {
    std::vector<std::uint8_t> data(std::size_t(h) * w * 3);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<std::uint8_t>((i * 37 + (i / 11) * 19) ^ ((i / 9) * 131 + salt * 73));
    }
    return data;
}

} // namespace

int main() {
    try {
        std::ifstream input(INFERNIX_SOURCE_DIR "/tests/models/muse_glimmer/fixtures/vision_cpu_torch_golden.json");
        if (!input) { throw std::runtime_error("cannot open independent torch CPU media fixture"); }
        const auto golden = Json::parse(input);
        unsigned salt = 0;
        for (const auto& c : golden["resize"]) {
            const auto from = c["input"].get<std::array<std::uint32_t, 2>>();
            const auto to = c["output"].get<std::array<std::uint32_t, 2>>();
            const auto src = frame(from[0], from[1], salt++);
            const auto resized = v::resize_lanczos_rgb24(src, from[0], from[1], to[0], to[1]);
            Fnv f;
            for (const auto b : resized) { f.byte(b); }
            const auto expected = c["fnv"].get<std::string>();
            require(Fnv::format(f.u) == expected, "byte-level Lanczos mismatch for " + c.dump() +
                    ", got " + Fnv::format(f.u));
        }
        for (const auto& c : golden["video"]) {
            const auto fps = c["fps"].is_null() ? std::optional<double>{} : std::optional(c["fps"].get<double>());
            const auto selected = v::sample_video(c["frames"].get<unsigned>(), fps);
            require(selected.frame_indices.size() == c["count"].get<unsigned>(), "wrong even sample count");
            if (c.contains("indices")) {
                require(selected.frame_indices == c["indices"].get<std::vector<std::uint32_t>>(),
                        "video indices differ from the explicit pinned Transformers sample vector");
            }
            Fnv f;
            for (std::size_t i = 0; i < selected.frame_indices.size(); ++i) {
                f.word(selected.frame_indices[i], 4);
                f.word(std::bit_cast<std::uint64_t>(selected.timestamps[i]), 8);
            }
            const auto expected = c["fnv"].get<std::string>();
            require(Fnv::format(f.u) == expected, "video sampling mismatch for " + c.dump() +
                    ", got " + Fnv::format(f.u));
        }

        const auto rgb = frame(7, 11, 0);
        rejects<std::length_error>([&] { (void)v::resize_lanczos_rgb24(rgb, 7, 11, 28, 28, {.max_output_bytes = 1}); },
                                   "missing resize output budget");
        rejects<std::length_error>([&] { (void)v::resize_lanczos_rgb24(rgb, 7, 11, 28, 28, {.max_scratch_bytes = 1}); },
                                   "missing resize scratch budget");
        rejects<std::invalid_argument>([&] { (void)v::resize_lanczos_rgb24(rgb, 7, 10, 28, 28); },
                                        "invalid RGB size accepted");
        rejects<std::invalid_argument>([] { (void)v::sample_video(0); }, "empty video accepted");
        rejects<std::invalid_argument>([] { (void)v::sample_video(2, 0.0); }, "zero fps accepted");

        const decoding::Image image{.width = 11, .height = 7, .rgb = rgb};
        const auto prepared = v::prepare_rgb_image(image);
        require(prepared.layout.patch_rows() == 4 && prepared.patches.size() == 4 * v::kFrameElements &&
                prepared.expansion == "<|image_start|><|patch|><|image_end|>", "RGB-to-image-patch route mismatch");
        rejects<std::length_error>([&] { (void)v::prepare_rgb_image(image, {.max_patch_bytes = prepared.patches.size() - 1}); },
                                   "missing image patch budget");
        require(v::prepare_rgb_image(image, {.max_patch_bytes = prepared.patches.size()}).patches == prepared.patches,
                "an image needs more than its own bytes");
        const auto samples = v::sample_video(1);
        const std::array video{&image, &image};
        const auto pp = v::prepare_sampled_video(video, samples);
        require(pp.layout.grid_t == 1 && pp.layout.patch_rows() == 16 && pp.patches.size() == 16 * v::kPatchElements &&
                pp.expansion == "<|vid_start|>Time: 0.0s<|video|><|vid_end|>",
                "1-frame video route did not duplicate correctly");
        rejects<std::length_error>([&] { (void)v::prepare_sampled_video(video, samples, {.max_patch_bytes = pp.patches.size() - 1}); },
                                   "missing video patch budget");
        require(v::prepare_sampled_video(video, samples, {.max_patch_bytes = pp.patches.size()}).patches == pp.patches,
                "a video needs more than its own bytes");
        auto with_pts = samples;
        with_pts.timestamps[1] = 0.5;
        rejects<std::invalid_argument>([&] { (void)v::prepare_sampled_video(video, with_pts); },
                                        "accepted container PTS in place of frame index/fps");
        std::cout << "Muse byte-exact TorchVision CPU Lanczos, sample indices/timestamps, and decoded media patch routes passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
