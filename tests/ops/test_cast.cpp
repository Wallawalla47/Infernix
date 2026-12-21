#include "infernix/ops/cast.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

std::vector<std::uint32_t> fp32_bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> bits(values.size());
    std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
    return bits;
}

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> source(count);
    fill_uniform(source, seed, -64.0f, 64.0f);
    if (count >= 8) {
        const float edges[] = {-65504.0f,       -1.00390625f, -0.0f,      0.0f,
                               0.333251953125f, 1.00390625f,  3.1415927f, 65504.0f};
        std::copy(std::begin(edges), std::end(edges), source.begin());
    }

    std::vector<std::uint16_t> expected(count);
    for (std::size_t i = 0; i < count; ++i) expected[i] = f32_to_bf16(source[i]);
    const auto source_bits = fp32_bits(source);
    GuardedDeviceBuffer device_source(count * sizeof(float));
    GuardedDeviceBuffer device_destination(count * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), device_source.bytes());

    Tensor source_tensor(device_source.data(), DType::FP32, {rows, columns});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {rows, columns});
    ops::cast_fp32_to_bf16(source_tensor, destination_tensor, nullptr);
    cuda_synchronize();

    int failures =
        verify_exact(label, from_device<std::uint16_t>(device_destination.data(), count), expected);
    const auto source_after = from_device<float>(device_source.data(), count);
    failures += verify_exact("cast source unchanged", fp32_bits(source_after), source_bits);
    failures += device_source.verify_guards("cast source");
    failures += device_destination.verify_guards("cast destination");
    return failures;
}

int check_bf16_values(int count) {
    // Sweep every BF16 encoding. Each group straddles a midpoint
    // between adjacent representable values, including subnormals
    // and the last finite bin of either sign.
    std::vector<std::uint16_t> narrow(count);
    std::vector<std::uint32_t> raw(count), exact(count), rounded(count);
    constexpr std::uint32_t tails[] = {0, 0x7fff, 0x8000, 0x8001};
    for (int i = 0; i < count; ++i) {
        narrow[i] = static_cast<std::uint16_t>(i);
        exact[i] = std::uint32_t(narrow[i]) << 16;
        const auto bin = static_cast<std::uint32_t>(i >> 2);
        const auto tail = tails[i % 4];
        raw[i] = (bin << 16) | tail;
        const bool up = tail > 0x8000 || (tail == 0x8000 && (bin & 1U));
        rounded[i] = (bin + static_cast<unsigned>(up)) << 16;
    }
    GuardedDeviceBuffer src(count * 2), dst(count * 4);
    src.copy_from_host(narrow.data(), src.bytes());
    Tensor b(src.data(), DType::BF16, {count}), f(dst.data(), DType::FP32, {count});
    ops::cast_bf16_to_fp32(b, f, nullptr);
    cuda_synchronize();
    int failures = verify_exact("BF16 widening", from_device<std::uint32_t>(dst.data(), count), exact);
    failures += verify_exact("BF16 input", from_device<std::uint16_t>(src.data(), count), narrow);
    dst.copy_from_host(raw.data(), dst.bytes());
    ops::round_bf16_in_place(f, nullptr);
    cuda_synchronize();
    auto got = from_device<std::uint32_t>(dst.data(), count);
    for (int i = 0; i < count; ++i) {
        if ((raw[i] & 0x7fffffffU) > 0x7f800000U) {
            // NaN payloads are unspecified after narrowing.
            failures += (got[i] & 0x7fffffffU) <= 0x7f800000U || (got[i] & 0xffffU) != 0;
            rounded[i] = got[i];
        }
    }
    failures += verify_exact("RNE BF16 in FP32", got, rounded);
    return failures + src.verify_guards("BF16 input") + dst.verify_guards("FP32 output");
}

} // namespace

INFERNIX_OP_TEST(cast) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += check_bf16_values(262144);
    failures += check_bf16_values(262143);
    failures += run_case("cast [1536,1]", 1536, 1, 101u);
    failures += run_case("cast [1536,257]", 1536, 257, 201u);
    failures += run_case("cast edge-length tensor", 13, 1, 301u);
    std::cout << (failures ? "FAIL" : "OK") << " cast_fp32_to_bf16\n";
    return failures ? 1 : 0;
}
