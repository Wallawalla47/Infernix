#include "infernix/ops/add_bias.h"
#include "infernix/ops/bias_residual_add.h"
#include "infernix/ops/residual_add.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

// Two BF16 roundings (y + bias, then x + that) on same-sign data: each is at most 2^-8 of its result, and the
// first is at most 2^-8 of a value no larger than the final sum, so the pair stays within 2^-7 (7.8125e-3).
constexpr PointwiseCriterion bias_residual_add_bf16_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 7.9e-3};
}

bool is_nan_bits(std::uint16_t b) { return (b & 0x7f80u) == 0x7f80u && (b & 0x007fu) != 0; }

// The semantics of the pair add_bias then residual_add: an FP32 addition rounded to BF16, twice.
std::uint16_t pair_oracle(std::uint16_t y, std::uint16_t b, std::uint16_t x) {
    const std::uint16_t t = f32_to_bf16(bf16_to_f32(y) + bf16_to_f32(b));
    return f32_to_bf16(bf16_to_f32(x) + bf16_to_f32(t));
}

// Byte for byte, except that any NaN equals any NaN (the host's NaN payload is not the device's).
int compare_bits(const char* label, const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& want) {
    if (got.size() != want.size()) {
        std::cerr << label << ": size mismatch\n";
        return 1;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i] || (is_nan_bits(got[i]) && is_nan_bits(want[i]))) { continue; }
        std::cerr << label << ": bit mismatch at " << i << " got=0x" << std::hex << got[i] << " want=0x" << want[i]
                  << std::dec << '\n';
        return 1;
    }
    return 0;
}

struct Offsets {
    std::size_t y = 0, bias = 0, x = 0; // bytes
};

// Runs the Op on data with the given storage offsets and checks it against the host oracle, against the
// current pair run on the GPU, and that nothing outside x's elements changed.
int run_bits(const char* label, std::int32_t rows, std::int32_t d, const std::vector<std::uint16_t>& y,
             const std::vector<std::uint16_t>& bias, const std::vector<std::uint16_t>& x, Offsets off) {
    const std::size_t count = static_cast<std::size_t>(rows) * d;
    std::vector<std::uint16_t> want(count);
    for (std::size_t i = 0; i < count; ++i) { want[i] = pair_oracle(y[i], bias[i % d], x[i]); }

    constexpr std::size_t slack = 16;
    GuardedDeviceBuffer dy(count * 2 + slack), db(static_cast<std::size_t>(d) * 2 + slack), dx(count * 2 + slack);
    dy.fill(0xA5);
    db.fill(0xA5);
    dx.fill(0xA5);
    auto* py = static_cast<std::uint8_t*>(dy.data()) + off.y;
    auto* pb = static_cast<std::uint8_t*>(db.data()) + off.bias;
    auto* px = static_cast<std::uint8_t*>(dx.data()) + off.x;
    dy.copy_from_host(y.data(), count * 2, off.y);
    db.copy_from_host(bias.data(), static_cast<std::size_t>(d) * 2, off.bias);
    dx.copy_from_host(x.data(), count * 2, off.x);

    // The pair on separate aligned copies.
    GuardedDeviceBuffer py2(count * 2), pb2(static_cast<std::size_t>(d) * 2), px2(count * 2);
    py2.copy_from_host(y.data(), count * 2);
    pb2.copy_from_host(bias.data(), static_cast<std::size_t>(d) * 2);
    px2.copy_from_host(x.data(), count * 2);
    Tensor ty2(py2.data(), DType::BF16, {d, rows}), tb2(pb2.data(), DType::BF16, {d}),
        tx2(px2.data(), DType::BF16, {d, rows});
    ops::add_bias(tb2, ty2, nullptr);
    ops::residual_add(ty2, tx2, nullptr);

    Tensor ty(py, DType::BF16, {d, rows}), tb(pb, DType::BF16, {d}), tx(px, DType::BF16, {d, rows});
    ops::bias_residual_add(ty, tb, tx, nullptr);
    cuda_synchronize();

    int failures = compare_bits(label, from_device<std::uint16_t>(px, count), want);
    const auto pair_bits = from_device<std::uint16_t>(px2.data(), count);
    failures += verify_exact("bias_residual_add vs the add_bias + residual_add pair",
                             from_device<std::uint16_t>(px, count), pair_bits);
    // y, bias unchanged; x's slack and prefix untouched.
    failures += verify_exact("bias_residual_add y unchanged", from_device<std::uint16_t>(py, count), y);
    failures += verify_exact("bias_residual_add bias unchanged", from_device<std::uint16_t>(pb, d), bias);
    const auto around = from_device<std::uint8_t>(dx.data(), count * 2 + slack);
    for (std::size_t i = 0; i < around.size(); ++i) {
        const bool inside = i >= off.x && i < off.x + count * 2;
        if (!inside && around[i] != 0xA5) {
            std::cerr << label << ": wrote outside x at byte " << i << '\n';
            ++failures;
            break;
        }
    }
    failures += dy.verify_guards("bias_residual_add y");
    failures += db.verify_guards("bias_residual_add bias");
    failures += dx.verify_guards("bias_residual_add x");
    if (failures) { std::cerr << "FAILED: " << label << '\n'; }
    return failures;
}

std::vector<std::uint16_t> random_bits(std::size_t n, std::uint32_t seed, int exponent_low, int exponent_high) {
    std::mt19937 rng(seed);
    std::vector<std::uint16_t> v(n);
    for (auto& e : v) {
        const std::uint32_t r = rng();
        const int exponent    = exponent_low + static_cast<int>((r >> 9) % static_cast<std::uint32_t>(exponent_high - exponent_low + 1));
        e = static_cast<std::uint16_t>(((r & 1u) << 15) | (static_cast<std::uint32_t>(exponent + 127) << 7) | ((r >> 1) & 0x7fu));
    }
    return v;
}

// Wide-range random BF16 bit patterns (exponents within +-12 of one, so sums round often and tie sometimes).
int run_random(const char* label, std::int32_t rows, std::int32_t d, std::uint32_t seed, Offsets off = {}) {
    const std::size_t count = static_cast<std::size_t>(rows) * d;
    return run_bits(label, rows, d, random_bits(count, seed, -12, 12), random_bits(d, seed + 1, -12, 12),
                    random_bits(count, seed + 2, -12, 12), off);
}

// The FP64 contract oracle on same-sign data (no cancellation, so a relative criterion applies).
int run_fp64(const char* label, std::int32_t rows, std::int32_t d, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * d;
    std::vector<float> y(count), bias(d), x(count);
    fill_uniform(y, seed, 0.5f, 4.0f);
    fill_uniform(bias, seed + 1, 0.1f, 2.0f);
    fill_uniform(x, seed + 2, 1.0f, 8.0f);
    round_to_bf16(y);
    round_to_bf16(bias);
    round_to_bf16(x);
    std::vector<double> expected(count);
    std::vector<std::uint16_t> yb(count), bb(d), xb(count);
    for (std::size_t i = 0; i < count; ++i) {
        expected[i] = static_cast<double>(x[i]) + (static_cast<double>(y[i]) + static_cast<double>(bias[i % d]));
        yb[i]       = f32_to_bf16(y[i]);
        xb[i]       = f32_to_bf16(x[i]);
    }
    for (int i = 0; i < d; ++i) { bb[i] = f32_to_bf16(bias[i]); }
    GuardedDeviceBuffer dy(count * 2), db(static_cast<std::size_t>(d) * 2), dx(count * 2);
    dy.copy_from_host(yb.data(), count * 2);
    db.copy_from_host(bb.data(), static_cast<std::size_t>(d) * 2);
    dx.copy_from_host(xb.data(), count * 2);
    Tensor ty(dy.data(), DType::BF16, {d, rows}), tb(db.data(), DType::BF16, {d}), tx(dx.data(), DType::BF16, {d, rows});
    ops::bias_residual_add(ty, tb, tx, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dx.data(), count), expected, bias_residual_add_bf16_criterion());
}

// Every triple (y, bias, x) of 24 special values: signed zeros, ties, cancellation, denormals, overflow,
// infinities and NaN. Width d <= 24 takes the first d values as the bias columns.
int run_special(const char* label, std::int32_t d) {
    const float inf  = std::numeric_limits<float>::infinity();
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float pool[24] = {0.0f,
                            -0.0f,
                            1.0f,
                            -1.0f,
                            0x1p-8f,
                            -0x1p-8f,
                            1.0f + 0x1p-7f,
                            3.0e38f,
                            -3.0e38f,
                            inf,
                            -inf,
                            nan,
                            0x1p-133f,
                            0x1p-126f,
                            1.5f,
                            256.0f,
                            0x1p-9f,
                            -(1.0f + 0x1p-7f),
                            1.0f + 0x1p-6f,
                            0x1p-16f,
                            3.3895314e38f, // largest finite BF16
                            -3.3895314e38f,
                            -1.5f,
                            -256.0f};
    const std::int32_t rows = d * d;
    std::vector<std::uint16_t> y(static_cast<std::size_t>(rows) * d), x(y.size()), bias(d);
    for (int c = 0; c < d; ++c) { bias[c] = f32_to_bf16(pool[c]); }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < d; ++c) {
            y[static_cast<std::size_t>(r) * d + c] = f32_to_bf16(pool[r / d]);
            x[static_cast<std::size_t>(r) * d + c] = f32_to_bf16(pool[r % d]);
        }
    }
    return run_bits(label, rows, d, y, bias, x, {});
}

// Cancellation: x = -(y + bias) exactly, so the result is +0 under round-to-nearest.
int run_cancellation(std::int32_t rows, std::int32_t d) {
    const std::size_t count = static_cast<std::size_t>(rows) * d;
    auto y                  = random_bits(count, 7, -3, 3);
    auto bias               = random_bits(d, 8, -3, 3);
    std::vector<std::uint16_t> x(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t t = f32_to_bf16(bf16_to_f32(y[i]) + bf16_to_f32(bias[i % d]));
        x[i]                  = static_cast<std::uint16_t>(t ^ 0x8000u);
    }
    return run_bits("bias_residual_add cancellation", rows, d, y, bias, x, {});
}

int run_negative_after_zero_case() {
    try {
        Tensor y(nullptr, DType::BF16, {1, 1}), b(nullptr, DType::BF16, {1}), x(nullptr, DType::BF16, {1, 1});
        y.ne[0] = x.ne[0] = 0;
        y.ne[1] = x.ne[1] = -1;
        b.ne[0]           = 0;
        ops::bias_residual_add(y, b, x, nullptr);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cout << "bias_residual_add accepted a negative dimension after a zero one\n";
    return 1;
}

int run_refusals() {
    int failures = 0;
    GuardedDeviceBuffer buffer(4096);
    const auto refuses = [&](const char* what, Tensor y, Tensor b, Tensor x) {
        try {
            ops::bias_residual_add(y, b, x, nullptr);
        } catch (const std::invalid_argument&) {
            return;
        }
        std::cout << "bias_residual_add accepted " << what << '\n';
        ++failures;
    };
    refuses("a short bias", Tensor(buffer.data(), DType::BF16, {16, 2}), Tensor(buffer.data(), DType::BF16, {8}),
            Tensor(buffer.data(), DType::BF16, {16, 2}));
    refuses("mismatched y", Tensor(buffer.data(), DType::BF16, {16, 3}), Tensor(buffer.data(), DType::BF16, {16}),
            Tensor(buffer.data(), DType::BF16, {16, 2}));
    refuses("an F32 bias", Tensor(buffer.data(), DType::BF16, {16, 2}), Tensor(buffer.data(), DType::FP32, {16}),
            Tensor(buffer.data(), DType::BF16, {16, 2}));
    return failures;
}

} // namespace

INFERNIX_OP_TEST(bias_residual_add) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    // Vision shapes: Qwen's tower (1152) and Inkling's width (1024), then the BF16x2 route (1150) and the scalar one (1153).
    for (const std::int32_t d : {1152, 1024, 1150, 1153}) {
        for (const std::int32_t rows : {1, 7, 256, 4096}) {
            char label[96];
            std::snprintf(label, sizeof(label), "bias_residual_add random [%d,%d]", d, rows);
            failures += run_random(label, rows, d, 1000u + static_cast<std::uint32_t>(d + rows));
        }
        failures += run_fp64("bias_residual_add fp64", 33, d, 77u);
    }
    failures += run_special("bias_residual_add special [24] vector", 24);
    failures += run_special("bias_residual_add special [18] pairs", 18);
    failures += run_special("bias_residual_add special [17] scalar", 17);
    failures += run_cancellation(64, 1152);
    failures += run_cancellation(64, 1153);
    // Offset storage: 4 bytes puts the vector route's operands off 16 bytes (the pair route), 2 bytes off 4 (scalar).
    failures += run_random("bias_residual_add x+4 B", 33, 1152, 21u, {0, 0, 4});
    failures += run_random("bias_residual_add y+4 B", 33, 1152, 22u, {4, 0, 0});
    failures += run_random("bias_residual_add bias+4 B", 33, 1152, 23u, {0, 4, 0});
    failures += run_random("bias_residual_add x+2 B", 33, 1152, 24u, {0, 0, 2});
    failures += run_random("bias_residual_add bias+2 B", 33, 1152, 25u, {0, 2, 0});
    failures += run_random("bias_residual_add all+2 B [1150]", 33, 1150, 26u, {2, 2, 2});
    failures += run_negative_after_zero_case();
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " bias_residual_add\n";
    return failures ? 1 : 0;
}
