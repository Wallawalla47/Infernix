// The products with 8-bit matrices in groups of 128 (include/infernix/ops/q8_g128.h) at Muse Glimmer 1.5's shapes: gate and up
// [39936, 6656], down [6656, 19968], Q/K/V/gate [8704, 6656], attention output [6656, 4096] and the head [202048, 6656].
//
// Oracles, both over codes and FP16 scales that this file decodes itself:
//   - the contract's own arithmetic on the host (exact integer group sums, one FMA a group): sampled rows of every column, bit for bit;
//   - the product in FP64 over the unrounded BF16 inputs. With G = K / 128 the FMA chain is within (G + 2) 2^-24 sum_g |term_g| of its
//     terms' sum, and an input within half a step of its group's grid, which bounds |y - y_ref| for either input width.
// A column's whole output, every row, has the same bits at each width, at any place in a call and on both kernels (128 columns and
// fewer, more than 128). A column with an Inf or NaN is NaN, and leaves the others alone.
//
// The gated product: its planes equal those q8_g128_encode writes for the separate steps' BF16 values. The head: sampled logits against
// cap tanh(m y / cap) in FP64 over the oracle's y; each column's winner the best of its own logits with the excluded tokens passed
// over, stored or not; a column that stores none leaves them as they were. Matrices of two to eight groups, fewer than some kernels'
// stages, with every operand right before unmapped memory.
//
// --bench: times at the widths the engine runs, L2 flushed before every call.

#include "infernix/ops/q8_g128.h"

#include "core/device.h"
#include "core/vmm_arena.h"
#include "ops/common/canonical_math.h"
#include "ops/common/math.cuh"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace canon = infernix::ops::canon;
using infernix::DType;
using infernix::QType;
using infernix::QuantLayout;
using infernix::Tensor;
using infernix::Weight;
using infernix::ops::HeadCap;
using infernix::ops::HeadColumn;
using infernix::ops::HeadWinner;
using infernix::ops::Q8G128Input;
using infernix::ops::Q8G128Planes;
using infernix::test::cuda_check;

constexpr int kGroup = 128;
int g_failures       = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

void parallel(int count, const std::function<void(int)>& body) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    const unsigned workers = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    for (unsigned w = 0; w < workers; ++w) {
        threads.emplace_back([&] {
            for (int i = next++; i < count; i = next++) { body(i); }
        });
    }
    for (auto& t : threads) { t.join(); }
}

std::uint64_t mix(std::uint64_t v) { // splitmix64
    v += 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

double half_value(std::uint16_t h) {
    const int exponent = (h >> 10) & 31, fraction = h & 1023;
    const double magnitude = exponent == 0 ? std::ldexp(fraction, -24) : std::ldexp(1024 + fraction, exponent - 25);
    return h & 0x8000 ? -magnitude : magnitude;
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(std::size_t bytes) { cuda_check(cudaMalloc(&data, bytes), "cudaMalloc"); }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)cudaFree(data); }
};

template <class T>
std::vector<T> host(const void* from, std::size_t count) {
    std::vector<T> out(count);
    cuda_check(cudaDeviceSynchronize(), "synchronize");
    cuda_check(cudaMemcpy(out.data(), from, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
    return out;
}

struct Matrix {
    std::string name;
    int rows, k;
    std::vector<std::int8_t> codes;
    std::vector<std::uint16_t> scales;
    Buffer device;
    std::size_t scale_offset;

    Matrix(std::string label, int n, int inputs)
        : name(std::move(label)), rows(n), k(inputs), codes(static_cast<std::size_t>(n) * inputs), scales(codes.size() / kGroup),
          device(codes.size() + 256 + 2 * scales.size()), scale_offset((codes.size() + 255) / 256 * 256) {
        // Codes over the whole range [-127, 127], scales over 2^-14 .. 2^-7 with a subnormal, a zero and a large one now and then.
        parallel(rows, [&](int row) {
            auto* const to = reinterpret_cast<std::uint8_t*>(codes.data() + static_cast<std::size_t>(row) * k);
            for (int j = 0; j < k; j += 8) {
                const std::uint64_t bits = mix(static_cast<std::uint64_t>(row) * k + j);
                std::memcpy(to + j, &bits, 8);
            }
            for (int j = 0; j < k; ++j) { to[j] = to[j] == 0x80 ? 0x81 : to[j]; }
            for (int g = 0; g < k / kGroup; ++g) {
                const std::uint64_t bits = mix(~(static_cast<std::uint64_t>(row) * k + g));
                const int pick           = static_cast<int>(bits % 211);
                scales[static_cast<std::size_t>(row) * (k / kGroup) + g] = static_cast<std::uint16_t>(
                    pick == 0 ? 0 : pick == 1 ? 1 + (bits >> 8) % 1023 : pick == 2 ? 0x3C00 + (bits >> 8) % 1024 : ((1 + (bits >> 8) % 7) << 10) + (bits >> 16) % 1024);
            }
        });
        cuda_check(cudaMemcpy(device.data, codes.data(), codes.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
        cuda_check(cudaMemcpy(static_cast<std::byte*>(device.data) + scale_offset, scales.data(), 2 * scales.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
    }

    [[nodiscard]] std::size_t bytes() const { return codes.size() + 2 * scales.size(); }
    [[nodiscard]] Weight weight() const {
        Weight w{};
        w.qtype      = QType::Q8_G128_FP16;
        w.layout     = QuantLayout::RowSplit;
        w.n          = rows;
        w.k          = k;
        w.group      = kGroup;
        w.group_size = kGroup;
        w.qdata      = device.data;
        w.payload    = device.data;
        w.scales     = static_cast<const std::byte*>(device.data) + scale_offset;
        w.streamed   = true;
        return w;
    }
};

// Columns of BF16 values: normal ones under a size of each group's own, some groups with one value a hundred times the others, of
// zeros, of values below 2^-95 or at the top of a binade.
std::vector<std::uint16_t> columns_of(int k, int count, std::uint64_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * count);
    parallel(count, [&](int t) {
        for (int g = 0; g < k / kGroup; ++g) {
            const std::uint64_t id = mix(seed * 1000003 + static_cast<std::uint64_t>(t) * 4096 + g);
            const int pick         = static_cast<int>(id % 23);
            const double size      = std::ldexp(1.0, static_cast<int>(id >> 32) % 9 - 6);
            for (int j = 0; j < kGroup; ++j) {
                const std::uint64_t bits = mix(id + 1 + j);
                const double u = (static_cast<double>(bits >> 32) + 0.5) / 4294967296.0, v = (static_cast<double>(bits & 0xFFFFFFFFU) + 0.5) / 4294967296.0;
                double value = size * std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
                if (pick == 0) { value = 0; }
                if (pick == 1) { value = std::ldexp(value, -100); }
                if (pick == 2 && j == static_cast<int>(id >> 20) % kGroup) { value *= 100; }
                if (pick == 3) { value = (bits & 1 ? 1 : -1) * std::ldexp(j % 3 == 0 ? 255 : 128 + static_cast<int>(bits >> 8) % 128, -7); }
                x[static_cast<std::size_t>(t) * k + g * kGroup + j] = canon::f32_to_bf16_rn(static_cast<float>(value));
            }
        }
    });
    return x;
}

// The contract's encoding of one column.
struct Encoded {
    std::vector<int> v;
    std::vector<float> scale;
};
Encoded encode(const std::uint16_t* x, int k, Q8G128Input input) {
    Encoded out{std::vector<int>(k), std::vector<float>(k / kGroup)};
    for (int g = 0; g < k / kGroup; ++g) {
        double largest = 0;
        bool finite    = true;
        for (int j = 0; j < kGroup; ++j) {
            const float value = canon::bf16_to_f32(x[g * kGroup + j]);
            finite            = finite && std::isfinite(value);
            largest           = std::max(largest, std::abs(static_cast<double>(value)));
        }
        if (!finite) {
            out.scale[g] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        const int exponent = largest == 0 ? 0 : std::max(-94, std::ilogb(largest) + 1);
        const float peak   = std::max(std::ldexp(1.0F, -94), static_cast<float>(largest));
        const bool wide    = input == Q8G128Input::Bits16;
        const float grid   = wide ? std::ldexp(1.0F, 15 - exponent) : 127.0F / peak;
        out.scale[g]       = wide ? std::ldexp(1.0F, exponent - 15) : peak / 127.0F;
        for (int j = 0; j < kGroup; ++j) {
            const float scaled    = canon::bf16_to_f32(x[g * kGroup + j]) * grid;
            out.v[g * kGroup + j] = static_cast<int>(std::nearbyint(scaled)); // to even
        }
    }
    return out;
}

struct Expected {
    float value;            // by the contract's arithmetic
    double reference, bound; // the FP64 product and how far the value may lie from it
};
Expected product(const Matrix& w, int row, const std::uint16_t* x, const Encoded& e) {
    const auto* codes  = w.codes.data() + static_cast<std::size_t>(row) * w.k;
    const auto* scales = w.scales.data() + static_cast<std::size_t>(row) * (w.k / kGroup);
    Expected out{0.F, 0, 0};
    double terms = 0, inputs = 0;
    const int groups = w.k / kGroup;
    for (int g = 0; g < groups; ++g) {
        std::int64_t sum = 0;
        double exact = 0, size = 0;
        for (int j = g * kGroup; j < (g + 1) * kGroup; ++j) {
            sum += static_cast<std::int64_t>(codes[j]) * e.v[j];
            exact += codes[j] * static_cast<double>(canon::bf16_to_f32(x[j]));
            size += std::abs(static_cast<double>(codes[j]));
        }
        const double scale = half_value(scales[g]);
        out.value          = std::fma(static_cast<float>(sum), static_cast<float>(scale) * e.scale[g], out.value);
        out.reference += exact * scale;
        terms += std::abs(static_cast<double>(sum)) * scale * e.scale[g];
        inputs += 0.501 * size * scale * e.scale[g]; // half a step an input, and the rounding of 127 / peak
    }
    out.bound = std::ldexp((groups + 2) * terms, -24) + inputs + 1e-300;
    return out;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); }

// Rows of every kind of place in a tile and of the matrix's ends, and others at random.
std::vector<int> sampled_rows(int rows, int count) {
    std::vector<int> out{0, 1, 7, 8, 15, 16, 63, 64, 127, 128, rows / 2 - 1, rows / 2, rows - 129, rows - 65, rows - 64, rows - 9, rows - 1};
    while (static_cast<int>(out.size()) < count) { out.push_back(static_cast<int>(mix(out.size()) % static_cast<std::uint64_t>(rows))); }
    return out;
}

const char* label(Q8G128Input input) { return input == Q8G128Input::Bits16 ? "16-bit" : "8-bit"; }

struct Call {
    std::vector<std::byte> unused;
    Buffer memory;
    infernix::WorkspaceArena arena;
    explicit Call(std::size_t bytes) : memory(bytes + 512), arena(infernix::DeviceSpan{memory.data, bytes + 512}) {}
};

void test_linear(const Matrix& w, const std::vector<int>& widths) {
    const int most = *std::max_element(widths.begin(), widths.end()), bad = 5; // column `bad` has an Inf
    auto values = columns_of(w.k, most, static_cast<std::uint64_t>(w.rows));
    values[static_cast<std::size_t>(bad) * w.k + 777] = 0x7F80;
    Buffer x(values.size() * 2), out(static_cast<std::size_t>(w.rows) * most * 4);
    cuda_check(cudaMemcpy(x.data, values.data(), values.size() * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
    const auto rows = sampled_rows(w.rows, 160);
    for (const auto input : {Q8G128Input::Bits16, Q8G128Input::Bits8}) {
        std::vector<Encoded> encoded(static_cast<std::size_t>(most));
        parallel(most, [&](int t) { encoded[t] = encode(&values[static_cast<std::size_t>(t) * w.k], w.k, input); });
        std::vector<std::uint16_t> first_bits; // every row of the columns, from the first width on
        std::vector<char> have(static_cast<std::size_t>(most), 0);
        first_bits.resize(static_cast<std::size_t>(w.rows) * most);
        double worst = 0;
        for (const int width : widths) {
            // Two places: from the first column, and the last ones.
            for (const int from : {0, most - width}) {
                if (from != 0 && width == most) { continue; }
                const std::string where = w.name + " " + label(input) + ", " + std::to_string(width) + " columns from " + std::to_string(from);
                Call call(infernix::ops::q8_g128_planes_bytes(w.k, width, input));
                const auto planes = infernix::ops::q8_g128_planes(call.arena, w.k, width, input);
                infernix::ops::q8_g128_encode(Tensor(static_cast<std::uint16_t*>(x.data) + static_cast<std::size_t>(from) * w.k, DType::BF16, {w.k, width}), planes,
                                              input, nullptr);
                Tensor y(out.data, DType::BF16, {w.rows, width});
                cuda_check(cudaMemset(out.data, 0x55, static_cast<std::size_t>(w.rows) * width * 2), "cudaMemset");
                infernix::ops::q8_g128_linear(planes, input, w.weight(), y, nullptr);
                const auto got = host<std::uint16_t>(out.data, static_cast<std::size_t>(w.rows) * width);
                std::atomic<int> moved{0}, wrong{0};
                parallel(width, [&](int c) {
                    const int t      = from + c;
                    const auto* mine = &got[static_cast<std::size_t>(c) * w.rows];
                    auto* const kept = &first_bits[static_cast<std::size_t>(t) * w.rows];
                    if (have[t]) {
                        for (int r = 0; r < w.rows; ++r) { moved += mine[r] != kept[r] && !(t == bad && std::isnan(canon::bf16_to_f32(mine[r]))); }
                        return;
                    }
                    std::copy_n(mine, w.rows, kept);
                    have[t] = 1;
                    for (const int row : rows) {
                        const float value = canon::bf16_to_f32(mine[row]);
                        if (t == bad) {
                            wrong += !std::isnan(value);
                            continue;
                        }
                        const auto want = product(w, row, &values[static_cast<std::size_t>(t) * w.k], encoded[t]);
                        wrong += mine[row] != canon::f32_to_bf16_rn(want.value) || std::abs(want.value - want.reference) > want.bound;
                    }
                });
                check(moved == 0, where + ": " + std::to_string(moved) + " outputs depend on the call");
                check(wrong == 0, where + ": " + std::to_string(wrong) + " sampled outputs differ from the oracle");
                if (input == Q8G128Input::Bits16 && width <= 32) {
                    Tensor z(out.data, DType::FP32, {w.rows, width});
                    infernix::ops::q8_g128_linear(planes, input, w.weight(), z, nullptr);
                    const auto plain = host<float>(out.data, static_cast<std::size_t>(w.rows) * width);
                    int off          = 0;
                    for (int c = 0; c < width; ++c) {
                        if (from + c == bad) { continue; }
                        for (const int row : rows) {
                            const auto want = product(w, row, &values[static_cast<std::size_t>(from + c) * w.k], encoded[from + c]);
                            off += !same_bits(plain[static_cast<std::size_t>(c) * w.rows + row], want.value);
                            worst = std::max(worst, std::abs(want.value - want.reference) / want.bound);
                        }
                    }
                    check(off == 0, where + ": " + std::to_string(off) + " FP32 outputs differ from the oracle");
                }
            }
        }
        std::printf("%s %s: checked%s\n", w.name.c_str(), label(input), worst > 0 ? (", at most " + std::to_string(worst) + " of the FP64 bound").c_str() : "");
    }
}

__global__ void product_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int features) {
    const int column = static_cast<int>(blockIdx.x);
    const auto round = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
    for (int i = static_cast<int>(threadIdx.x); i < features; i += static_cast<int>(blockDim.x)) {
        const auto* from = gate_up + static_cast<std::size_t>(column) * 2 * features + i;
        out[static_cast<std::size_t>(column) * features + i] =
            __float2bfloat16_rn(round(infernix::ops::silu(__bfloat162float(from[0]))) * __bfloat162float(from[features]));
    }
}

void test_swiglu(const Matrix& w, const std::vector<int>& widths) {
    const int most = *std::max_element(widths.begin(), widths.end()), features = w.rows / 2;
    auto values    = columns_of(w.k, most, 77);
    values[static_cast<std::size_t>(most - 1) * w.k + 5] = 0xFF80;
    Buffer x(values.size() * 2), pair(static_cast<std::size_t>(w.rows) * most * 2), gated(static_cast<std::size_t>(features) * most * 2);
    cuda_check(cudaMemcpy(x.data, values.data(), values.size() * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
    for (const auto input : {Q8G128Input::Bits16, Q8G128Input::Bits8}) {
        for (const int width : widths) {
            const std::string where = w.name + " gated, " + label(input) + ", " + std::to_string(width) + " columns";
            const auto one          = infernix::ops::q8_g128_planes_bytes(features, width, input);
            Call call(infernix::ops::q8_g128_planes_bytes(w.k, width, input) + 2 * one + 1024);
            const auto planes = infernix::ops::q8_g128_planes(call.arena, w.k, width, input);
            const auto fused = infernix::ops::q8_g128_planes(call.arena, features, width, input), apart = infernix::ops::q8_g128_planes(call.arena, features, width, input);
            infernix::ops::q8_g128_encode(Tensor(static_cast<std::uint16_t*>(x.data) + static_cast<std::size_t>(most - width) * w.k, DType::BF16, {w.k, width}), planes,
                                          input, nullptr);
            infernix::ops::q8_g128_swiglu(planes, width, input, w.weight(), fused, nullptr);
            Tensor y(pair.data, DType::BF16, {w.rows, width});
            infernix::ops::q8_g128_linear(planes, input, w.weight(), y, nullptr);
            product_kernel<<<width, 256>>>(static_cast<const __nv_bfloat16*>(pair.data), static_cast<__nv_bfloat16*>(gated.data), features);
            cuda_check(cudaGetLastError(), "product_kernel");
            infernix::ops::q8_g128_encode(Tensor(gated.data, DType::BF16, {features, width}), apart, input, nullptr);
            const std::size_t count = static_cast<std::size_t>(features) * width;
            check(host<std::uint8_t>(fused.high, count) == host<std::uint8_t>(apart.high, count), where + ": the high bytes");
            if (input == Q8G128Input::Bits16) { check(host<std::uint8_t>(fused.low, count) == host<std::uint8_t>(apart.low, count), where + ": the low bytes"); }
            const auto a = host<float>(fused.scales, static_cast<std::size_t>(features / kGroup) * fused.stride);
            const auto b = host<float>(apart.scales, a.size());
            int off = 0, nans = 0;
            for (int g = 0; g < features / kGroup; ++g) {
                for (int c = 0; c < width; ++c) {
                    const auto at = static_cast<std::size_t>(g) * fused.stride + c;
                    off += !same_bits(a[at], b[at]);
                    nans += std::isnan(a[at]);
                }
            }
            check(off == 0 && nans == features / kGroup, where + ": " + std::to_string(off) + " scales differ, " + std::to_string(nans) + " are NaN");
        }
        std::printf("%s gated %s: checked\n", w.name.c_str(), label(input));
    }
}

void test_encode(int k) {
    constexpr int kColumns = 21;
    auto values            = columns_of(k, kColumns, 5);
    values[static_cast<std::size_t>(k) * 3 + 200] = 0x7FC0;
    Buffer x(values.size() * 2);
    cuda_check(cudaMemcpy(x.data, values.data(), values.size() * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
    for (const auto input : {Q8G128Input::Bits16, Q8G128Input::Bits8}) {
        Call call(infernix::ops::q8_g128_planes_bytes(k, kColumns, input));
        const auto planes = infernix::ops::q8_g128_planes(call.arena, k, kColumns, input);
        infernix::ops::q8_g128_encode(Tensor(x.data, DType::BF16, {k, kColumns}), planes, input, nullptr);
        const auto high = host<std::int8_t>(planes.high, values.size());
        const auto low  = input == Q8G128Input::Bits16 ? host<std::uint8_t>(planes.low, values.size()) : std::vector<std::uint8_t>{};
        const auto scale = host<float>(planes.scales, static_cast<std::size_t>(k / kGroup) * planes.stride);
        int off = 0;
        for (int t = 0; t < kColumns; ++t) {
            const auto want = encode(&values[static_cast<std::size_t>(t) * k], k, input);
            for (int j = 0; j < k; ++j) {
                const auto at = static_cast<std::size_t>(t) * k + j;
                off += (low.empty() ? high[at] : high[at] * 256 + low[at]) != want.v[j];
            }
            for (int g = 0; g < k / kGroup; ++g) { off += !same_bits(scale[static_cast<std::size_t>(g) * planes.stride + t], want.scale[g]); }
        }
        check(off == 0, "encode " + std::to_string(k) + " " + label(input) + ": " + std::to_string(off) + " words differ");
    }
}

void test_head(const Matrix& w, const std::vector<int>& widths) {
    const int most  = *std::max_element(widths.begin(), widths.end());
    const auto values = columns_of(w.k, most, 99);
    Buffer x(values.size() * 2), out(static_cast<std::size_t>(w.rows) * most * 4), asked(sizeof(HeadColumn) * most), won(sizeof(HeadWinner) * most);
    cuda_check(cudaMemcpy(x.data, values.data(), values.size() * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
    std::vector<Encoded> encoded(static_cast<std::size_t>(most));
    parallel(most, [&](int t) { encoded[t] = encode(&values[static_cast<std::size_t>(t) * w.k], w.k, Q8G128Input::Bits16); });
    const auto rows = sampled_rows(w.rows, 120);
    for (const bool bf16 : {false, true}) {
        const HeadCap cap{0.0123F, 21.F, bf16};
        for (const int width : widths) {
            const std::string where = w.name + (bf16 ? " BF16" : " FP32") + ", " + std::to_string(width) + " columns";
            Call call(infernix::ops::q8_g128_planes_bytes(w.k, width, Q8G128Input::Bits16) + infernix::ops::q8_g128_head_workspace_bytes(width) + 512);
            const auto planes = infernix::ops::q8_g128_planes(call.arena, w.k, width, Q8G128Input::Bits16);
            infernix::ops::q8_g128_encode(Tensor(x.data, DType::BF16, {w.k, width}), planes, Q8G128Input::Bits16, nullptr);
            Tensor logits(out.data, DType::FP32, {w.rows, width});
            infernix::ops::q8_g128_head(planes, w.weight(), cap, nullptr, logits, nullptr, call.arena, nullptr);
            const auto all = host<float>(out.data, static_cast<std::size_t>(w.rows) * width);
            // The winners: every third column stores nothing, and every second one excludes the tokens that would win.
            std::vector<HeadColumn> requests(static_cast<std::size_t>(width));
            std::vector<HeadWinner> best(static_cast<std::size_t>(width));
            std::atomic<int> off{0};
            parallel(width, [&](int c) {
                const auto* mine = &all[static_cast<std::size_t>(c) * w.rows];
                for (const int row : rows) {
                    const auto y      = product(w, row, &values[static_cast<std::size_t>(c) * w.k], encoded[c]).value;
                    const double sum  = bf16 ? canon::bf16_to_f32(canon::f32_to_bf16_rn(y)) : y;
                    const double want = static_cast<double>(cap.cap) * std::tanh(sum * cap.multiplier / cap.cap);
                    const double step = std::ldexp(1.0, std::ilogb(std::max(std::abs(want), 1e-30)) - 23);
                    off += !(std::abs(mine[row] - want) <= 4 * step);
                }
                auto& request  = requests[static_cast<std::size_t>(c)];
                request.stored = c % 3 != 2;
                for (int i = 0; i < (c % 2 != 0 ? 2 : 0) + 1; ++i) {
                    int top = -1;
                    for (int row = 0; row < w.rows; ++row) {
                        if (std::find(request.excluded, request.excluded + i, row) != request.excluded + i) { continue; }
                        if (top < 0 || mine[row] > mine[top]) { top = row; }
                    }
                    if (c % 2 != 0 && i < 2) { request.excluded[i] = top; }
                    best[static_cast<std::size_t>(c)] = {mine[top], top};
                }
            });
            check(off == 0, where + ": " + std::to_string(off) + " sampled logits differ from FP64");
            cuda_check(cudaMemcpy(asked.data, requests.data(), sizeof(HeadColumn) * width, cudaMemcpyHostToDevice), "cudaMemcpy");
            cuda_check(cudaMemset(out.data, 0x55, static_cast<std::size_t>(w.rows) * width * 4), "cudaMemset");
            infernix::ops::q8_g128_head(planes, w.weight(), cap, static_cast<const HeadColumn*>(asked.data), logits, static_cast<HeadWinner*>(won.data), call.arena,
                                        nullptr);
            const auto winners = host<HeadWinner>(won.data, static_cast<std::size_t>(width));
            const auto kept    = host<std::uint32_t>(out.data, static_cast<std::size_t>(w.rows) * width);
            int lost = 0, moved = 0;
            for (int c = 0; c < width; ++c) {
                lost += winners[c].token != best[c].token || !same_bits(winners[c].score, best[c].score);
                for (int row = 0; row < w.rows; ++row) {
                    const auto at = static_cast<std::size_t>(c) * w.rows + row;
                    std::uint32_t bits;
                    std::memcpy(&bits, &all[at], 4);
                    moved += kept[at] != (requests[c].stored != 0 ? bits : 0x55555555U);
                }
            }
            check(lost == 0, where + ": " + std::to_string(lost) + " winners are not their columns' best");
            check(moved == 0, where + ": " + std::to_string(moved) + " logits differ beside winners");
        }
    }
    std::printf("%s: checked\n", w.name.c_str());
}

// `bytes` (a multiple of 16) right before device addresses that nothing is mapped at: a kernel that reads past them faults.
struct Guarded {
    static constexpr std::size_t kChunk = std::size_t{2} << 20;
    infernix::VmmRange range{0, 2 * kChunk, kChunk};
    void* data = nullptr;
    explicit Guarded(std::size_t bytes) {
        if (bytes % 16 != 0 || bytes > kChunk || !range.map(0)) { throw std::runtime_error("a guarded operand"); }
        data = static_cast<std::byte*>(range.base()) + kChunk - bytes;
    }
};

// Matrices with fewer groups than the kernels have stages: every kernel reads its operands and nothing after them.
void test_short() {
    constexpr int kRows = 256, kMost = 129;
    Buffer x(static_cast<std::size_t>(1024) * kMost * 2), out(static_cast<std::size_t>(kRows) * kMost * 4);
    for (const int k : {256, 512, 768, 1024}) {
        const Matrix w("K " + std::to_string(k), kRows, k);
        const Guarded codes(w.codes.size()), scales(2 * w.scales.size());
        cuda_check(cudaMemcpy(codes.data, w.codes.data(), w.codes.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
        cuda_check(cudaMemcpy(scales.data, w.scales.data(), 2 * w.scales.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
        const auto values = columns_of(k, kMost, static_cast<std::uint64_t>(k));
        cuda_check(cudaMemcpy(x.data, values.data(), values.size() * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
        for (const auto input : {Q8G128Input::Bits16, Q8G128Input::Bits8}) {
            const bool wide = input == Q8G128Input::Bits16;
            std::vector<float> sums(static_cast<std::size_t>(kRows) * kMost);
            parallel(kMost, [&](int t) {
                const auto* column = &values[static_cast<std::size_t>(t) * k];
                const auto encoded = encode(column, k, input);
                for (int row = 0; row < kRows; ++row) { sums[static_cast<std::size_t>(t) * kRows + row] = product(w, row, column, encoded).value; }
            });
            for (const int width : {1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129}) {
                const std::string where = w.name + " " + label(input) + ", " + std::to_string(width) + " columns";
                Q8G128Planes planes;
                planes.stride = (width + 15) / 16 * 16;
                const Guarded high(static_cast<std::size_t>(k) * width), low(static_cast<std::size_t>(k) * width),
                    steps(sizeof(float) * (k / kGroup) * planes.stride);
                planes.high   = static_cast<std::int8_t*>(high.data);
                planes.low    = wide ? static_cast<std::uint8_t*>(low.data) : nullptr;
                planes.scales = static_cast<float*>(steps.data);
                infernix::ops::q8_g128_encode(Tensor(x.data, DType::BF16, {k, width}), planes, input, nullptr);
                const auto compare = [&](const std::string& what, const auto& right) { // right(place, the contract's sum)
                    int off = 0;
                    for (std::size_t at = 0; at < static_cast<std::size_t>(width) * kRows; ++at) { off += !right(at, sums[at]); }
                    check(off == 0, where + ", " + what + ": " + std::to_string(off) + " outputs differ from the oracle");
                };
                for (const int rows : {64, 128, kRows}) { // a small matrix's tiles, and with 128 rows and more those of a prompt call
                    Weight weight  = w.weight();
                    const auto end = static_cast<std::size_t>(kRows - rows); // the last rows, whose end is the operands' own
                    weight.n       = rows;
                    weight.qdata = weight.payload = static_cast<const std::byte*>(codes.data) + end * k;
                    weight.scales = static_cast<const std::byte*>(scales.data) + end * (k / kGroup) * 2;
                    Tensor y(out.data, DType::BF16, {rows, width});
                    infernix::ops::q8_g128_linear(planes, input, weight, y, nullptr);
                    const auto got = host<std::uint16_t>(out.data, static_cast<std::size_t>(rows) * width);
                    compare(std::to_string(rows) + " rows", [&](std::size_t at, float want) {
                        const std::size_t row = at % kRows;
                        return row < end || got[at / kRows * rows + row - end] == canon::f32_to_bf16_rn(want);
                    });
                }
                Weight weight = w.weight();
                weight.qdata = weight.payload = codes.data;
                weight.scales = scales.data;
                if (wide) { // the head's tiles have three stages from 17 to 64 columns; a cap this far away leaves the sum
                    Call call(infernix::ops::q8_g128_head_workspace_bytes(width) + 512);
                    Tensor logits(out.data, DType::FP32, {kRows, width});
                    const HeadCap cap{0.0123F, 21.F, false};
                    infernix::ops::q8_g128_head(planes, weight, cap, nullptr, logits, nullptr, call.arena, nullptr);
                    const auto got = host<float>(out.data, static_cast<std::size_t>(kRows) * width);
                    compare("head", [&](std::size_t at, float sum) {
                        const double want = static_cast<double>(cap.cap) * std::tanh(static_cast<double>(sum) * cap.multiplier / cap.cap);
                        return std::abs(got[at] - want) <= 4 * std::ldexp(1.0, std::ilogb(std::max(std::abs(want), 1e-30)) - 23);
                    });
                }
                const Guarded product_high(static_cast<std::size_t>(kRows / 2) * width), product_low(static_cast<std::size_t>(kRows / 2) * width),
                    product_steps(sizeof(float) * planes.stride);
                Q8G128Planes gated{static_cast<std::int8_t*>(product_high.data), wide ? static_cast<std::uint8_t*>(product_low.data) : nullptr,
                                   static_cast<float*>(product_steps.data), planes.stride};
                infernix::ops::q8_g128_swiglu(planes, width, input, weight, gated, nullptr); // its values: test_swiglu
                cuda_check(cudaDeviceSynchronize(), (where + ", gated").c_str());
            }
        }
        std::printf("%s: checked\n", w.name.c_str());
    }
}

// Milliseconds of `work` over calls that each find L2 without the operands: the median of `rounds`.
double timed(const std::function<void()>& work, const Buffer& flush, std::size_t flush_bytes, int rounds) {
    std::vector<float> times;
    cudaEvent_t begin{}, end{};
    cuda_check(cudaEventCreate(&begin), "cudaEventCreate");
    cuda_check(cudaEventCreate(&end), "cudaEventCreate");
    for (int i = 0; i < rounds + 3; ++i) {
        cuda_check(cudaMemsetAsync(flush.data, i, flush_bytes, nullptr), "cudaMemsetAsync");
        cuda_check(cudaEventRecord(begin), "cudaEventRecord");
        work();
        cuda_check(cudaEventRecord(end), "cudaEventRecord");
        cuda_check(cudaEventSynchronize(end), "cudaEventSynchronize");
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
        if (i >= 3) { times.push_back(ms); }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void bench(const Matrix& w, bool gated, bool head) {
    constexpr std::size_t kFlush = std::size_t{256} << 20;
    const Buffer flush(kFlush);
    for (const auto input : {Q8G128Input::Bits16, Q8G128Input::Bits8}) {
        if (head && input == Q8G128Input::Bits8) { continue; }
        for (const int width : {1, 4, 8, 16, 32, 64, 96, 128, 256, 1024, 4096}) {
            if (head && width > 128) { continue; }
            const auto values = columns_of(w.k, std::min(width, 64), 3);
            const int outputs = gated ? w.rows / 2 : w.rows;
            Buffer x(static_cast<std::size_t>(w.k) * width * 2), out(static_cast<std::size_t>(w.rows) * width * (head ? 4 : 2));
            for (int c = 0; c < width; c += 64) {
                cuda_check(cudaMemcpy(static_cast<std::uint16_t*>(x.data) + static_cast<std::size_t>(c) * w.k, values.data(),
                                      static_cast<std::size_t>(std::min(64, width - c)) * w.k * 2, cudaMemcpyHostToDevice), "cudaMemcpy");
            }
            Call call(infernix::ops::q8_g128_planes_bytes(w.k, width, input) + infernix::ops::q8_g128_planes_bytes(outputs / 256 * 256 + 256, width, input) +
                      (head ? infernix::ops::q8_g128_head_workspace_bytes(width) : 0) + 1024);
            const auto planes = infernix::ops::q8_g128_planes(call.arena, w.k, width, input);
            Tensor from(x.data, DType::BF16, {w.k, width});
            infernix::ops::q8_g128_encode(from, planes, input, nullptr);
            const auto product = gated ? infernix::ops::q8_g128_planes(call.arena, outputs, width, input) : Q8G128Planes{};
            const double encoding = timed([&] { infernix::ops::q8_g128_encode(from, planes, input, nullptr); }, flush, kFlush, 9);
            const double ms       = timed(
                [&] {
                    if (gated) { return infernix::ops::q8_g128_swiglu(planes, width, input, w.weight(), product, nullptr); }
                    Tensor y(out.data, head ? DType::FP32 : DType::BF16, {w.rows, width});
                    if (head) { return infernix::ops::q8_g128_head(planes, w.weight(), {0.01F, 20.F, false}, nullptr, y, nullptr, call.arena, nullptr); }
                    infernix::ops::q8_g128_linear(planes, input, w.weight(), y, nullptr);
                },
                flush, kFlush, 15);
            std::printf("%-18s %-6s %5d columns: %9.1f us, %5.2f TB/s of weights, %6.1f T products/s; encoding %6.1f us\n", w.name.c_str(), label(input), width,
                        1e3 * ms, w.bytes() / ms / 1e9, 1e-9 * w.rows * w.k * width / ms, 1e3 * encoding);
        }
    }
}

} // namespace

INFERNIX_OP_TEST(q8_g128) {
    if (infernix::test::cuda_unavailable()) { return 77; }
    const bool timing = argc > 1 && std::string(argv[1]) == "--bench";
    const std::vector<int> narrow{1, 3, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 300};
    if (!timing) {
        test_encode(6656);
        test_encode(4096);
        test_short();
    }
    {
        const Matrix gate_up("gate/up", 39936, 6656);
        if (timing) {
            bench(gate_up, true, false);
        } else {
            test_linear(gate_up, {1, 16, 32, 64, 128, 200}); // every tile of a large matrix
            test_swiglu(gate_up, narrow);
        }
    }
    {
        const Matrix down("down", 6656, 19968);
        timing ? bench(down, false, false) : test_linear(down, narrow);
    }
    {
        const Matrix qkvg("q/k/v/gate", 8704, 6656);
        timing ? bench(qkvg, false, false) : test_linear(qkvg, narrow);
    }
    {
        const Matrix output("attention output", 6656, 4096);
        timing ? bench(output, false, false) : test_linear(output, narrow);
    }
    {
        const Matrix head("head", 202048, 6656);
        timing ? bench(head, false, true) : test_head(head, {1, 8, 9, 16, 32, 64, 65, 130});
    }
    std::printf("%s\n", g_failures == 0 ? "q8_g128: passed" : "q8_g128: FAILED");
    return g_failures == 0 ? 0 : 1;
}
