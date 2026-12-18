#include "ops/op_family.h"
#include "infernix/ops/vision_rope.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;
using Word           = std::uint16_t;
constexpr int kPlane = 16 * 128;

// The reference concatenates the even and odd slices of the 64 frequencies.
// Use the individual feature index and decimal powers, independent of the
// production table and of the device's eight-element transactions.
double angle(int feature, int coordinate) {
    const int frequency = feature < 64 ? feature : feature - 63;
    return coordinate * std::pow(10.0, -frequency / 16.0);
}

void check_table(const std::vector<float>& table) {
    for (int p = 0; p < 110; ++p) {
        for (int d = 0; d < 128; d += 2) {
            const double a = angle(d, p);
            if (!(std::abs(table[p * 128 + d] - std::cos(a)) <= 0x1p-24 &&
                  std::abs(table[p * 128 + d + 1] - std::sin(a)) <= 0x1p-24)) {
                throw std::runtime_error("vision RoPE angle table");
            }
        }
    }
}

// One BF16 result cast plus the absolute errors of the FP32 coefficients,
// product and add. The input magnitude term covers cancellation near zero.
void check_pair(const Word* x, const Word* out, double a, int token, int feature) {
    const double re = t::bf16_to_f32(x[0]), im = t::bf16_to_f32(x[1]);
    const double ref[] = {re * std::cos(a) - im * std::sin(a), re * std::sin(a) + im * std::cos(a)};
    for (int i = 0; i < 2; ++i) {
        const double limit =
            std::ldexp(std::abs(ref[i]), -8) + std::ldexp(std::abs(re) + std::abs(im), -21);
        if (!(std::abs(t::bf16_to_f32(out[i]) - ref[i]) <= limit)) {
            throw std::runtime_error("vision RoPE at patch " + std::to_string(token) + " feature " +
                                     std::to_string(feature + i));
        }
    }
}

void run(const std::vector<float>& table, int tokens, bool packed) {
    const int stride  = packed ? 3 * kPlane : kPlane;
    const int kOffset = packed ? kPlane : tokens * kPlane;
    std::vector<Word> input(tokens * kPlane * (packed ? 3 : 2));
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = t::f32_to_bf16((static_cast<int>((i * 47 + i / 13) % 509) - 254) / 128.0F);
    }
    std::vector<int> coords(2 * tokens);
    for (int i = 0; i < tokens; ++i) {
        coords[2 * i]     = packed ? i / 110 : i % 110;
        coords[2 * i + 1] = packed ? i % 110 : (i * 37 + 13) % 110;
    }
    // Packed images can restart at (0,0) in the middle of the call.
    if (!packed && tokens > 1) { coords[2] = coords[3] = 0; }
    t::GuardedDeviceBuffer data(input.size() * sizeof(Word));
    data.copy_from_host(input.data(), data.bytes());
    auto device_table = t::to_device(table), device_coords = t::to_device(coords);
    Tensor q(data.data(), DType::BF16, {128, 16, tokens});
    q.nb[2]  = stride * sizeof(Word);
    Tensor k = q;
    k.data   = static_cast<Word*>(data.data()) + kOffset;
    const Tensor positions(device_coords.p, DType::I32, {2, tokens});
    const Tensor angles(device_table.p, DType::FP32, {2, 64, 110});
    const auto launch = [&](cudaStream_t stream) {
        infernix::ops::vision_rope(q, k, positions, angles, stream);
    };
    const auto verify = [&] {
        const auto got = t::from_device<Word>(data.data(), input.size());
        for (int i = 0; i < tokens; ++i) {
            for (int j = 0; j < kPlane; j += 2) {
                const int d    = j % 128;
                const double a = angle(d, coords[2 * i + (d >= 64)]);
                for (int base : {0, kOffset}) {
                    const int at = base + i * stride + j;
                    check_pair(input.data() + at, got.data() + at, a, i, d);
                }
                const int v = i * stride + 2 * kPlane + j;
                if (packed && (got[v] != input[v] || got[v + 1] != input[v + 1])) {
                    throw std::runtime_error("vision RoPE touched V");
                }
            }
        }
        if (data.verify_guards("vision RoPE") ||
            t::from_device<float>(device_table, table.size()) != table ||
            t::from_device<int>(device_coords, coords.size()) != coords) {
            throw std::runtime_error("vision RoPE damaged guard, table or coordinates");
        }
    };
    launch(nullptr);
    t::cuda_synchronize();
    verify();
    if (packed) {
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                      "vision RoPE stream");
        {
            infernix::DecodeGraphDefinition def;
            infernix::DecodeGraphExecutable exec;
            def.capture(stream, [&] { launch(stream); });
            exec.instantiate(def);
            for (int i = 0; i < tokens; ++i) { std::swap(coords[2 * i], coords[2 * i + 1]); }
            device_coords.copy_from_host(coords.data(), device_coords.bytes);
            data.copy_from_host(input.data(), data.bytes());
            exec.launch(stream);
            t::cuda_synchronize(stream);
            verify();
        }
        t::cuda_check(cudaStreamDestroy(stream), "destroy vision RoPE stream");
    }
    q.nb[2] += 2;
    try {
        launch(nullptr);
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("misaligned vision RoPE row accepted");
}
} // namespace

INFERNIX_OP_TEST(vision_rope) {
    const auto prepared = infernix::ops::prepare_vision_rope();
    const std::vector<float> table(prepared.begin(), prepared.end());
    check_table(table);
    if (t::cuda_unavailable()) { return 77; }
    run(table, 1, false);
    run(table, 224, false);
    run(table, 110 * 110, true);
    std::puts("OK vision_rope CUDA");
    return 0;
}
