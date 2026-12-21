// Exact planar image -> patch, position, and 2x2 channel-major
// mapping. Exercise rectangular grids and the checkpoint limits.
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "infernix/ops/vision_patches.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace ops = infernix::ops;
namespace t = infernix::test;
using Word = std::uint16_t;
using infernix::Tensor;
using infernix::DType;

template<class T>
void expect(const t::GuardedDeviceBuffer& buffer, const std::vector<T>& reference, const char* name) {
    if (t::from_device<T>(buffer.data(), reference.size()) != reference || buffer.verify_guards(name)) {
        throw std::runtime_error(name);
    }
}

template<class F>
void reject(F&& launch) {
    try { launch(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted invalid Pixtral geometry");
}

void normalization() {
    constexpr int d = 2048;
    constexpr float eps = 1e-5F;
    // Exact dyadic inputs at varied scales, including rows dominated by epsilon.
    const auto round = [](float x) {
        const auto bits = std::bit_cast<std::uint32_t>(x);
        return Word((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    };
    const auto value = [](Word x) { return std::bit_cast<float>(std::uint32_t(x) << 16); };
    for (int n : {4, 84, 12100}) {
        std::vector<Word> input(d * n), weights(d), expected(d * n);
        for (int i = 0; i < d; ++i) { weights[i] = round((i % 221 - 91) / 64.0F); }
        int changed = 0;
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int i = 0; i < d; ++i) {
                const double x = std::ldexp(((i + j) % 128) - 61, j % 17 - 16);
                input[d * j + i] = round(static_cast<float>(x));
                sum += x * x;
            }
            const double rms = std::sqrt(sum / d + eps);
            for (int i = 0; i < d; ++i) {
                const double z = value(input[d * j + i]) / rms;
                const auto w = value(weights[i]);
                const auto ref = round(value(round(static_cast<float>(z))) * w);
                expected[d * j + i] = ref;
                changed += ref != round(static_cast<float>(z * w));
            }
        }
        if (!changed) { throw std::runtime_error("unobservable Pixtral cast mutation"); }
        infernix::DeviceBuffer a(2 * input.size()), b(2 * weights.size());
        a.copy_from_host(input.data(), 2 * input.size());
        b.copy_from_host(weights.data(), 2 * weights.size());
        t::GuardedDeviceBuffer out(2 * input.size());
        Tensor x(a.p, DType::BF16, {d, n}), gain(b.p, DType::BF16, {d}), y(out.data(), DType::BF16, {d, n});
        ops::pixtral_rmsnorm(x, gain, eps, y, nullptr);
        t::cuda_synchronize(nullptr);
        expect(out, expected, "Pixtral BF16 before gain");
        reject([&] { ops::pixtral_rmsnorm(x, gain, 0, y, nullptr); });
        reject([&] { ops::pixtral_rmsnorm(x, gain.slice(0, 0, d - 1), eps, y, nullptr); });
        std::printf("PASS Pixtral RMSNorm %d rows, %d single-cast differences\n", n, changed);
    }
}

void run(int cols, int rows) {
    const int w = 28 * cols, h = 28 * rows, patches = 4 * cols * rows;
    std::vector<float> pixels(w * h * 3);
    std::vector<Word> source(2048 * patches), projected(640 * patches), target(2048 * patches);
    std::vector<int> coords(2 * patches);
    infernix::DeviceBuffer image(4 * pixels.size()), features(2 * source.size());
    t::GuardedDeviceBuffer packed(2 * projected.size()), positions(4 * coords.size()), merged(2 * target.size());
    Tensor in(image.p, DType::FP32, {w, h, 3});
    Tensor hidden(features.p, DType::BF16, {2048, 2 * cols, 2 * rows});
    Tensor out(packed.data(), DType::BF16, {640, patches});
    Tensor pos(positions.data(), DType::I32, {2, patches});
    Tensor cells(merged.data(), DType::BF16, {8192, cols, rows});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Pixtral stream");
    const auto launch = [&] {
        ops::pixtral_patches(in, out, pos, stream);
        ops::pixtral_merge(hidden, cells, stream);
    };
    infernix::DecodeGraphDefinition graph;
    infernix::DecodeGraphExecutable exec;
    graph.capture(stream, launch);
    exec.instantiate(graph);
    for (unsigned pass : {0U, 1U}) {
        std::uint32_t seed = 7 + pass;
        const auto step = [&] { return seed = seed * 1664525U + 1013904223U; };
        for (auto& x : pixels) { x = static_cast<int>(step() >> 8) * 0x1p-21F - 4; }
        // Include ties rounding up and down, negative zero and
        // a value just above the first BF16 subnormal midpoint.
        pixels[0] = std::bit_cast<float>(0x3f808000U);
        pixels[13] = std::bit_cast<float>(0xbf818000U);
        pixels[14] = -0.0F;
        pixels.back() = std::bit_cast<float>(0x00008001U);
        for (auto& x : source) { x = static_cast<Word>(step() >> 16); }
        // Visit every image element, independent of the kernel's
        // packed vector accesses. Unwritten padding stays zero.
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const auto index = (c * h + y) * w + x;
                    const auto raw = std::bit_cast<std::uint32_t>(pixels[index]);
                    const auto word = (raw + 0x7fffU + ((raw >> 16) & 1U)) >> 16;
                    const int patch = y / 14 * (w / 14) + x / 14;
                    projected[patch * 640 + (c * 14 + y % 14) * 14 + x % 14] = static_cast<Word>(word);
                }
            }
        }
        for (int p = 0; p < patches; ++p) {
            const int y = p / (2 * cols), x = p % (2 * cols);
            coords[2 * p] = y;
            coords[2 * p + 1] = x;
            const int cell = y / 2 * cols + x / 2;
            for (int c = 0; c < 2048; ++c) {
                target[cell * 8192 + 4 * c + 2 * (y % 2) + x % 2] = source[p * 2048 + c];
            }
        }
        image.copy_from_host(pixels.data(), image.bytes);
        features.copy_from_host(source.data(), features.bytes);
        packed.fill(0xdc);
        positions.fill(0xff);
        merged.fill(0xfb);
        exec.launch(stream);
        t::cuda_synchronize(stream);
        expect(packed, projected, "Pixtral patches and padding");
        expect(positions, coords, "Pixtral positions");
        expect(merged, target, "Pixtral unfold");
    }
    // Deliberately swap two spatial neighbors in the first cell.
    auto a = source[2048], b = source[2 * cols * 2048];
    features.copy_from_host(&a, sizeof(a), 2 * cols * 2048 * sizeof(Word));
    features.copy_from_host(&b, sizeof(b), 2048 * sizeof(Word));
    exec.launch(stream);
    t::cuda_synchronize(stream);
    std::swap(target[1], target[2]);
    if (a == b) { throw std::runtime_error("unobservable merge mutation"); }
    expect(merged, target, "Pixtral spatial swap");
    reject([&] { ops::pixtral_patches(in.slice(0, 0, w - 1), out, pos, stream); });
    reject([&] { ops::pixtral_merge(hidden.slice(1, 0, 2 * cols - 1), cells, stream); });
    t::cuda_check(cudaStreamDestroy(stream), "destroy Pixtral stream");
    std::printf("PASS Pixtral cells %d x %d, %d patches\n", cols, rows, patches);
}

} // namespace

INFERNIX_OP_TEST(pixtral_layout) {
    if (t::cuda_unavailable()) { return 77; }
    normalization();
    run(1, 1);
    run(2, 7);
    run(55, 1);
    run(1, 55);
    run(55, 55);
    return 0;
}
