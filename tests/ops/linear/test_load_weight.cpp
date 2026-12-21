// Independent word oracles for the two load-time forms. The optional file holds additional
// Python encoder fixtures (tests/ops/linear/load_weight_fixture.py).
#include "infernix/ops/load_weight.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix::test;
using namespace infernix::ops;
using infernix::DeviceBuffer;
using Byte = std::uint8_t;
using Word = std::uint16_t;

void require(bool valid, const std::string& message) {
    if (!valid) { throw std::runtime_error(message); }
}

// Search the exact nonnegative E4M3FN magnitudes. Ties choose the even code, including at zero.
Byte nearest(double x) {
    static const auto levels = [] {
        std::array<double, 127> table{};
        for (int c = 0; c <= 126; ++c) {
            table[c] = c < 8 ? std::ldexp(c, -9) : std::ldexp(8 + c % 8, c / 8 - 10);
        }
        return table;
    }();
    const double a = std::abs(x);
    auto pos       = std::lower_bound(levels.begin(), levels.end(), a) - levels.begin();
    if (pos == 127) {
        --pos;
    } else if (pos > 0) {
        const double mid = (levels[pos - 1] + levels[pos]) / 2;
        if (a < mid || (a == mid && (pos & 1))) { --pos; }
    }
    return static_cast<Byte>(pos | (std::signbit(x) ? 128 : 0));
}

struct Case {
    int n, k;
    bool mx;
    int stride;
    std::vector<Word> source, stored;
    std::vector<Byte> codes, scales;

    Case(int rows, int cols, bool mxfp8)
        : n(rows), k(cols), mx(mxfp8), stride(mx ? k : ((k + 127) / 128) * 128), source(n * k),
          stored(mx ? n * k / 32 : 0), codes(n * stride), scales(n * stride / 32 * (mx ? 1 : 2)) {}

    void generate() {
        for (int group = 0; group < n * k / 32; ++group) {
            const int r = group / (k / 32), g = group % (k / 32);
            const int dest = r * stride / 32 + g;
            auto* x        = source.data() + group * 32;
            if (mx) {
                const int e   = group < 2048 ? 127 : 3 + group % 244;
                stored[group] = static_cast<Word>(e << 7);
                scales[((r / 16) * (k / 32) + g) * 16 + r % 16] = static_cast<Byte>(e);
                for (int j = 0; j < 32; ++j) {
                    // All finite BF16 words at scale one, then the whole legal exponent range.
                    Word w = static_cast<Word>((group * 32 + j) * 251U);
                    if ((w & 0x7f80) == 0x7f80) { w = 0x8000; }
                    if (e == 3 && j == 0) { w = 1; } // minimum subnormal -> least E4M3 code
                    x[j] = w;
                    codes[dest * 32 + j] =
                        nearest(std::ldexp(static_cast<double>(bf16_to_f32(w)), 127 - e));
                }
            } else {
                // Every positive BF16 maximum up to the FP16 scale overflow boundary,
                // with both signs, ties, very small groups and an all-zero group.
                const Word top = static_cast<Word>(group % 0x4afe);
                float maximum  = 0;
                for (int j = 0; j < 32; ++j) {
                    x[j] = static_cast<Word>(top - std::min<int>(top, j * 27) + ((j & 1) << 15));
                }
                if (group == 1) {
                    x[0] = f32_to_bf16(127);
                    for (int j = 1; j < 32; ++j) {
                        x[j] = f32_to_bf16((j & 1 ? -1.F : 1.F) * (j + .5F));
                    }
                }
                for (int j = 0; j < 32; ++j) {
                    maximum = std::max(maximum, std::abs(bf16_to_f32(x[j])));
                }
                Word s =
                    f32_to_fp16_saturated(static_cast<float>(static_cast<double>(maximum) / 127.0));
                if (maximum > 0 && !s) { s = 1; }
                scales[2 * dest]       = static_cast<Byte>(s);
                scales[2 * dest + 1]   = static_cast<Byte>(s >> 8);
                const float reciprocal = s ? static_cast<float>(1.0 / fp16_to_f32(s)) : 0.F;
                for (int j = 0; j < 32; ++j) {
                    const float q = std::nearbyint(bf16_to_f32(x[j]) * reciprocal);
                    codes[dest * 32 + j] =
                        static_cast<Byte>(static_cast<int>(std::clamp(q, -127.F, 127.F)));
                }
            }
        }
    }

    void run(bool invalid = false) const {
        auto input = to_device(source);
        DeviceBuffer aux(stored.size() * 2);
        if (mx) { aux.copy_from_host(stored.data(), stored.size() * 2); }
        GuardedDeviceBuffer c(codes.size()), s(scales.size());
        auto status = to_device(std::vector<unsigned>{0});
        auto* error = static_cast<unsigned*>(status.p);
        auto encode = [&](int first, int count, cudaStream_t stream) {
            auto* x          = static_cast<const Word*>(input.p) + first * k;
            const int offset = first * stride;
            if (mx) {
                mxfp8_stored_v1(x, static_cast<const Word*>(aux.p) + offset / 32, count, k,
                                static_cast<Byte*>(c.data()) + offset,
                                static_cast<Byte*>(s.data()) + offset / 32, error, stream);
            } else {
                q8_g32_canonical_v1(x, count, k, static_cast<std::int8_t*>(c.data()) + offset,
                                    static_cast<Word*>(s.data()) + offset / 32, error, stream);
            }
        };
        for (int split : {0, 16}) {
            if (split >= n) { continue; }
            c.fill(0xa5);
            s.fill(0xa5);
            status.fill();
            const auto stream = split ? cudaStreamPerThread : nullptr;
            if (split) { encode(0, split, stream); }
            encode(split, n - split, stream);
            cuda_synchronize(stream);
            require(from_device<unsigned>(status, 1)[0] == static_cast<unsigned>(invalid),
                    "wrong codec status");
            require(!c.verify_guards("codes") && !s.verify_guards("scales"), "overrun");
            if (invalid) { continue; }
            const auto check = [&](const auto& expected, const auto& buffer, const char* plane) {
                const auto got = from_device<Byte>(buffer.data(), expected.size());
                const auto it  = std::mismatch(expected.begin(), expected.end(), got.begin());
                if (it.first != expected.end()) {
                    throw std::runtime_error(std::string(mx ? "MXFP8 " : "Q8 ") + plane + " byte " +
                                             std::to_string(it.first - expected.begin()) +
                                             " expected " + std::to_string(*it.first) + " got " +
                                             std::to_string(*it.second));
                }
            };
            check(scales, s, "scale");
            check(codes, c, "code");
        }
    }
};

void refusals() {
    DeviceBuffer src(16 * 64 * 2), codes(16 * 128), scales(16 * 8), stored(16 * 4), error(4);
    const auto refused = [](auto call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("malformed load tile accepted");
    };
    auto* x    = static_cast<Word*>(src.p);
    auto* flag = static_cast<unsigned*>(error.p);
    refused([&] {
        q8_g32_canonical_v1(x, 16, 63, static_cast<std::int8_t*>(codes.p),
                            static_cast<Word*>(scales.p), flag, nullptr);
    });
    refused([&] {
        mxfp8_stored_v1(x, static_cast<Word*>(stored.p), 15, 64, static_cast<Byte*>(codes.p),
                        static_cast<Byte*>(scales.p), flag, nullptr);
    });
    for (bool mx : {false, true}) {
        Case f(32, 32, mx);
        std::fill(f.stored.begin(), f.stored.end(), Word{0x3f80});
        for (const auto bad : {0x7f80, 0xff80, 0x7fc0}) {
            f.source[31] = static_cast<Word>(bad);
            f.run(true); // first tile fails, subsequent valid tile must not erase the error
        }
        f.source[31] = 0x7f7f;
        if (!mx) {
            f.run(true); // finite source, scale overflows
        } else {
            for (const auto bad : {0, 2 << 7, 247 << 7, 0xbf80, 0x3f81, 0x7f80}) {
                f.stored[0] = static_cast<Word>(bad);
                f.run(true);
            }
        }
    }
}

void python_cases(const char* path) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    for (bool mx : {false, true}) {
        Case f(512, 3072, mx);
        auto read = [&](auto& v) {
            if (!v.empty()) {
                file.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(v[0]));
            }
        };
        read(f.source);
        read(f.stored);
        read(f.codes);
        read(f.scales);
        f.run();
    }
    require(file.peek() == std::ifstream::traits_type::eof(), "trailing fixture data");
}
} // namespace

INFERNIX_OP_TEST(load_weight) {
    if (infernix::test::cuda_unavailable()) { return 77; }
    const auto check = [](int rows, int k, bool mx) {
        Case f(rows, k, mx);
        f.generate();
        f.run();
    };
    check(19, 1056, false);
    check(768, 3072, false);
    check(3072, 768, false);
    check(65537, 32, false); // large grid like the output head, with three padding groups
    check(32, 96, true);
    check(512, 3072, true);
    check(32, 12288, true);
    refusals();
    if (argc == 2) { python_cases(argv[1]); }
    std::cout << "OK load weight code and scale planes, padding, row splits and refusals\n";
    return 0;
}
