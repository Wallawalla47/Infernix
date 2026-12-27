// Exercise the checkpoint tower by itself, with the same payload
// alternately streamed and resident. Optional raw tensors for R1.
#include "core/page_lock_limit.h"
#include "models/mistral5/execution/vision.h"
#include "infernix/ops/vision_rope.h"
#include "real_matrix.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <optional>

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

void run(const char* file, const char* trace, bool chart) {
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
            if (chart) {
                // Full model preprocessing on a chart with flat regions,
                // line edges, gradients and repeated patches.
                std::vector<std::uint8_t> rgb(image.pixels.size());
                for (int row = 0; row < grid.height(); ++row) {
                    for (int col = 0; col < grid.width(); ++col) {
                        auto* p = &rgb[3 * (row * grid.width() + col)];
                        if (row % 79 < 3 || col % 53 < 3) { continue; }
                        p[0] = static_cast<std::uint8_t>(col * 255 / grid.width());
                        p[1] = static_cast<std::uint8_t>(row * 255 / grid.height());
                        p[2] = ((row / 32 + col / 32) & 1) ? 224 : 48;
                    }
                }
                image = m::process_pixels(rgb, {}, grid.width(), grid.height(), tower.config, grid);
            }
            t::GuardedDeviceBuffer result(3072 * n * 2);
            Tensor y(result.data(), DType::BF16, {3072, n});
            std::optional<DeviceBuffer> storage_trace;
            Tensor layers;
            if (offload && write && n <= 110) {
                storage_trace.emplace(2ULL * 2048 * 4 * n * 43);
                layers = Tensor(storage_trace->p, DType::BF16, {2048, 4 * n, 43});
            }
            m::vision_forward(tower, rope, image, y, arena, events, device, layers);
            device.synchronize();
            auto values = t::from_device<Word>(y.data, y.numel());
            check(!result.verify_guards("vision output") && !scratch.verify_guards("vision workspace") &&
                  arena.used() == 0 && arena.peak_used() <= bytes, "vision arena bounds");
            // The same bits in steps, the workspace overwritten between them. Of every second image the rows wait in ordinary
            // memory, as where nothing more may be page-locked (IC-D342).
            if (i % 2 != 0) { infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12ULL << 30, 11ULL << 30}; }); }
            m::VisionProgress progress;
            int steps = 1;
            CUDA_CHECK(cudaMemsetAsync(y.data, 0xff, y.bytes(), device.stream));
            while (!m::vision_step(tower, rope, image, y, arena, events, device, progress, m::vision_step_blocks(n))) {
                CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xff, bytes, device.stream));
                ++steps;
            }
            device.synchronize();
            infernix::testing::set_page_lock_view({});
            check(!progress.rows || progress.rows->page_locked() == (i % 2 == 0), "the rows waited in the other kind of memory");
            check(t::from_device<Word>(y.data, y.numel()) == values && arena.used() == 0 && arena.peak_used() <= bytes,
                  "an image encoded in steps has other features");
            check(steps > 1 || n < 1000, "a large image took one step");
            std::printf("%dx%d in %d steps\n", grid.cols, grid.rows, steps);
            check(std::all_of(values.begin(), values.end(), [](Word w) { return (w & 0x7f80) != 0x7f80; }) &&
                  std::any_of(values.begin(), values.end(), [](Word w) { return w & 0x7fff; }),
                  "nonfinite or empty vision output");
            if (offload) {
                if (write) {
                    const auto stem = std::to_string(grid.cols) + "x" + std::to_string(grid.rows);
                    save(fs::path(trace) / (stem + ".pixels.f32"), image.pixels);
                    save(fs::path(trace) / (stem + ".cells.bf16"), values);
                    if (layers.data) {
                        save(fs::path(trace) / (stem + ".layers.bf16"), t::from_device<Word>(layers.data, layers.numel()));
                    }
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
        run(file, std::getenv("INFERNIX_TEST_MISTRAL5_VISION_TRACE"),
            std::getenv("INFERNIX_TEST_MISTRAL5_CHART") != nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
