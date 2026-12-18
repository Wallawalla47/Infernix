// Exercise the checkpoint tower by itself, with the same payload
// alternately streamed and resident. Optional raw tensors for R1.
#include "models/mistral5/execution/vision.h"
#include "infernix/ops/vision_rope.h"
#include "real_matrix.h"

#include <array>
#include <filesystem>
#include <fstream>

namespace {
namespace fs = std::filesystem;
constexpr std::array grids{m::ImageGrid{1,1,28}, m::ImageGrid{7,3,28}, m::ImageGrid{2,55,28},
                           m::ImageGrid{55,2,28}, m::ImageGrid{55,55,28}};

template<class T>
void save(const fs::path& path, const std::vector<T>& values) {
    if (fs::exists(path)) { throw std::runtime_error("existing Pixtral trace"); }
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    file.close();
}

void run(const char* file, const char* trace) {
    artifact::Reader reader(file);
    const auto config = m::parse_text_config(reader.directory().components.at("text").config);
    const bool write = trace && *trace;
    if (write) { check(fs::create_directory(trace), "need a fresh Pixtral trace directory"); }
    DeviceContext device;
    const auto freqs = ops::prepare_vision_rope();
    auto storage = t::to_device(std::vector<float>(freqs.begin(), freqs.end()));
    const Tensor rope(storage.p, DType::FP32, {2,64,110});
    std::array<std::vector<Word>, grids.size()> first;
    for (const bool offload : {true, false}) {
        artifact::Binder binder(reader);
        const auto binding = m::bind_vision(binder, config, offload);
        auto plan = std::move(binder).finish();
        check((offload ? plan.pinned_objects.size() : plan.device_objects.size()) == 186, "vision parents");
        check(offload ? plan.device_objects.empty() : plan.pinned_objects.empty(), "unrequested placement");
        auto backing = artifact::materialize(reader, std::move(plan), device);
        const auto tower = m::load_vision(binding, backing);
        const auto bytes = m::vision_workspace_bytes(tower, 55 * 55);
        t::GuardedDeviceBuffer scratch(bytes);
        WorkspaceArena arena(DeviceSpan{scratch.data(), bytes});
        m::VisionEvents events(device);
        std::printf("Pixtral host=%d bytes %llu work %zu\n", offload,
                    static_cast<unsigned long long>(tower.bytes), bytes);
        for (std::size_t i = 0; i < grids.size(); ++i) {
            const auto grid = grids[i];
            const int n = static_cast<int>(grid.cells());
            m::ProcessedImage image;
            image.grid = grid;
            image.pixels.resize(3 * grid.width() * grid.height());
            // Normalized finite CHW samples with independent horizontal,
            // vertical and channel variation. No random library dependency.
            std::uint32_t state = 9341;
            for (auto& value : image.pixels) {
                state = state * 1664525U + 1013904223U;
                value = static_cast<int>(state >> 8) * 0x1p-22F - 2;
            }
            t::GuardedDeviceBuffer result(3072 * n * 2);
            Tensor y(result.data(), DType::BF16, {3072, n});
            m::vision_forward(tower, rope, image, y, arena, events, device);
            device.synchronize();
            auto values = t::from_device<Word>(y.data, y.numel());
            check(!result.verify_guards("vision output") && !scratch.verify_guards("vision workspace") &&
                  arena.used() == 0 && arena.peak_used() <= bytes, "vision arena bounds");
            check(std::all_of(values.begin(), values.end(), [](Word w) { return (w & 0x7f80) != 0x7f80; }) &&
                  std::any_of(values.begin(), values.end(), [](Word w) { return w & 0x7fff; }),
                  "nonfinite or empty vision output");
            if (offload) {
                if (write) {
                    const auto stem = std::to_string(grid.cols) + "x" + std::to_string(grid.rows);
                    save(fs::path(trace) / (stem + ".pixels.f32"), image.pixels);
                    save(fs::path(trace) / (stem + ".cells.bf16"), values);
                }
                first[i] = std::move(values);
            } else {
                check(values == first[i], "staging changed projected image features");
                std::printf("PASS Pixtral %dx%d, %zu BF16 words, peak %zu\n", grid.cols, grid.rows,
                            values.size(), arena.peak_used());
            }
        }
    }
}
} // namespace

int main() {
    try {
        const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!file || !*file || t::cuda_unavailable()) { return 77; }
        run(file, std::getenv("INFERNIX_TEST_MISTRAL5_VISION_TRACE"));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
