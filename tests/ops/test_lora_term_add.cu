// The LoRA term added after the projection's rounding (include/infernix/ops/lora_term_add.h, Inkling 2's and
// Qwen4-35B-A3B's --lora) against an FP64 oracle over the represented BF16 factors, U and y:
// y' = y + s sum_j B[n, j] U[j, t], one BF16 rounding (BF16 outputs) or none (FP32 outputs).
//
// Criterion (pointwise, finite inputs): |y' - ref| <= rounding(ref + d) + d, with d = (rank + 2) 2^-23 |s| sum_j |B U| +
// 2^-22 |y|: the FP32 term chain over `rank` products, its product with s and the FP32 add; rounding(v) = 2^-8 |v| for a
// BF16 output, 2^-23 |v| for an FP32 one.
//
// Also: B = 0 leaves y's bits; rows past a target's `rows` and columns of other targets are untouched; every column's
// bits equal the same column computed alone (one column, any position); a repeated call gives the same bits. Shapes are
// the model's: K2's outputs (the query's 3072 rows, the sink's 24: a partial 16-row group, the taps' 32), W_o's 2304, a
// gate's down (64) and its forget and message rows, FP32 in one column of 4608, at ranks 16, 64 and 128, at the narrow
// (T <= 8) and wide tiles; W_o, the gate and the sink also at the other padded ranks (each k-step count is its own
// compiled instance). Qwen4-35B-A3B's sites read one stacked U (u_stride): the Gated DeltaNet input's four outputs, the
// attention input's six (q_proj's query and gate share their rows of U), the shared expert's gate and up and its FP32
// score, the mixer outputs and the shared down (2048 rows).

#include "infernix/ops/lora_term_add.h"

#include "core/device.h"
#include "ops/common/canonical_math.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace canon = infernix::ops::canon;
namespace ops   = infernix::ops;
using infernix::test::cuda_check;

namespace {

int g_failures = 0;

void fail(const char* what, int rank, int columns, int target, int n, int t) {
    if (g_failures++ < 20) {
        std::fprintf(stderr, "FAIL: %s (rank %d, T %d, target %d, row %d, column %d)\n", what, rank, columns, target, n, t);
    }
}

template <class T>
T* dalloc(std::size_t n) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    return p;
}

template <class T>
void up(T* p, const std::vector<T>& v) {
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

template <class T>
std::vector<T> down(const T* p, std::size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, float sd, std::mt19937& gen) {
    std::normal_distribution<float> d(0.0F, sd);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = canon::f32_to_bf16_rn(d(gen)); }
    return v;
}

double bf16_value(std::uint16_t v) { return static_cast<double>(canon::bf16_to_f32(v)); }

struct Shape {
    const char* name;
    int rows;
    int stride;   // y's elements a column
    int first;    // the target's first row within the column (a gate's message rows start at H)
    bool fp32;
};

// One target's operands on the host and the device.
struct Target {
    Shape shape{};
    int rank    = 0;
    float scale = 0;
    int u_stride = 0, u_offset = 0; // U's elements a column (a site's stack) and the target's first row in it
    std::vector<std::uint16_t> b, u, y16;
    std::vector<float> y32;
    std::uint16_t *db = nullptr, *du = nullptr, *dy16 = nullptr;
    float* dy32 = nullptr;
};

Target make_target(const Shape& s, int rank, int T, std::mt19937& gen, bool zero_b, int u_stride = 0,
                   int u_offset = 0) {
    Target t;
    t.shape    = s;
    t.rank     = rank;
    t.u_stride = u_stride != 0 ? u_stride : rank;
    t.u_offset = u_offset;
    t.scale = std::uniform_real_distribution<float>(0.25F, 4.0F)(gen);
    const std::size_t padded = static_cast<std::size_t>((s.rows + 15) / 16 * 16);
    t.b = zero_b ? std::vector<std::uint16_t>(padded * rank, 0) : random_bf16(padded * rank, 0.2F, gen);
    for (std::size_t r = s.rows; r < padded; ++r) { // the padded rows are zero, as the loader stores them
        std::fill_n(t.b.begin() + static_cast<std::ptrdiff_t>(r * rank), rank, std::uint16_t{0});
    }
    t.u  = random_bf16(static_cast<std::size_t>(T) * t.u_stride, 1.0F, gen); // the other modules' rows: other values
    t.db = dalloc<std::uint16_t>(t.b.size());
    t.du = dalloc<std::uint16_t>(t.u.size());
    up(t.db, t.b);
    up(t.du, t.u);
    const std::size_t y_elements = static_cast<std::size_t>(T) * s.stride;
    if (s.fp32) {
        std::normal_distribution<float> d(0.0F, 2.0F);
        t.y32.resize(y_elements);
        for (auto& v : t.y32) { v = d(gen); }
        t.dy32 = dalloc<float>(y_elements);
    } else {
        t.y16  = random_bf16(y_elements, 2.0F, gen);
        t.dy16 = dalloc<std::uint16_t>(y_elements);
    }
    return t;
}

void reset_y(Target& t) { t.shape.fp32 ? up(t.dy32, t.y32) : up(t.dy16, t.y16); }

ops::LoraTermTarget op_target(const Target& t, int column0) {
    ops::LoraTermTarget o;
    o.b = t.db;
    o.u = t.du + static_cast<std::size_t>(column0) * t.u_stride + t.u_offset;
    o.u_stride = t.u_stride == t.rank ? 0 : t.u_stride;
    o.y = t.shape.fp32 ? static_cast<void*>(t.dy32 + static_cast<std::size_t>(column0) * t.shape.stride + t.shape.first)
                       : static_cast<void*>(t.dy16 + static_cast<std::size_t>(column0) * t.shape.stride + t.shape.first);
    o.rows     = t.shape.rows;
    o.y_stride = t.shape.stride;
    o.scale    = t.scale;
    return o;
}

void free_target(Target& t) {
    cudaFree(t.db), cudaFree(t.du);
    if (t.dy16 != nullptr) { cudaFree(t.dy16); }
    if (t.dy32 != nullptr) { cudaFree(t.dy32); }
}

// One launch over `shapes` (one output type a launch). With `u_stride`, target i reads U's rows from u_offsets[i] of a
// stack of u_stride rows a column (a Qwen4 site's lora_shrink output).
void run_case(const std::vector<Shape>& shapes, int rank, int T, std::uint32_t seed, int u_stride = 0,
              const std::vector<int>& u_offsets = {}, bool gated = false, int width = 1) {
    std::mt19937 gen(seed);
    const bool fp32 = shapes.front().fp32;
    std::vector<Target> targets;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        targets.push_back(make_target(shapes[i], rank, T, gen, false, u_stride, u_offsets.empty() ? 0 : u_offsets[i]));
    }
    ops::LoraTermArgs a;
    a.columns  = T;
    a.rank     = rank;
    a.fp32_out = fp32;
    for (Target& t : targets) {
        reset_y(t);
        a.targets[a.count++] = op_target(t, 0);
    }
    std::vector<int> slots(T / width); // a lane's columns stand together
    std::vector<std::uint8_t> enabled{0, 1};
    if (gated) {
        for (int c = 0; c < T / width; ++c) { slots[c] = 1 - c % 3; }
        auto* map = dalloc<int>(T / width);
        auto* flags = dalloc<std::uint8_t>(2);
        up(map, slots);
        up(flags, enabled);
        a.slots = map;
        a.enabled = flags;
        a.width = width;
    }
    ops::lora_term_add(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "lora_term_add");
    const double round_rel = fp32 ? std::ldexp(1.0, -23) : std::ldexp(1.0, -8);
    std::vector<std::vector<std::uint16_t>> got16(targets.size());
    std::vector<std::vector<float>> got32(targets.size());
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const Target& t = targets[i];
        const Shape& s  = t.shape;
        if (fp32) {
            got32[i] = down(t.dy32, static_cast<std::size_t>(T) * s.stride);
        } else {
            got16[i] = down(t.dy16, static_cast<std::size_t>(T) * s.stride);
        }
        for (int c = 0; c < T; ++c) {
            for (int e = 0; e < s.stride; ++e) {
                const std::size_t at = static_cast<std::size_t>(c) * s.stride + e;
                const double before  = fp32 ? static_cast<double>(t.y32[at]) : bf16_value(t.y16[at]);
                const double after   = fp32 ? static_cast<double>(got32[i][at]) : bf16_value(got16[i][at]);
                const int n          = e - s.first;
                if (n < 0 || n >= s.rows || (gated && slots[c / width] != 1)) { // outside the target or disabled
                    if (std::memcmp(&before, &after, sizeof(double)) != 0) {
                        fail("a row outside the target changed", rank, T, static_cast<int>(i), e, c);
                    }
                    continue;
                }
                double sum = 0, magnitude = 0;
                for (int j = 0; j < rank; ++j) {
                    const double p = bf16_value(t.b[static_cast<std::size_t>(n) * rank + j]) *
                                     bf16_value(t.u[static_cast<std::size_t>(c) * t.u_stride + t.u_offset + j]);
                    sum += p;
                    magnitude += std::abs(p);
                }
                const double ref   = before + static_cast<double>(t.scale) * sum;
                const double d     = (rank + 2) * std::ldexp(1.0, -23) * std::abs(t.scale) * magnitude +
                                     std::ldexp(1.0, -22) * std::abs(before);
                if (std::abs(after - ref) > round_rel * (std::abs(ref) + d) + d) {
                    fail("outside the FP64 criterion", rank, T, static_cast<int>(i), n, c);
                }
            }
        }
    }
    if (gated) {
        cudaFree(const_cast<int*>(a.slots));
        cudaFree(const_cast<std::uint8_t*>(a.enabled));
    }
    // Every column alone (all targets, position 0 of a one-column call) gives its bits in the wide call.
    for (int c = 0; c < T; c += std::max(1, T / 5)) {
        for (Target& t : targets) { reset_y(t); }
        ops::LoraTermArgs one;
        one.columns  = 1;
        one.rank     = rank;
        one.fp32_out = fp32;
        for (const Target& t : targets) { one.targets[one.count++] = op_target(t, c); }
        if (!gated || slots[c / width] == 1) { ops::lora_term_add(one, nullptr); }
        cuda_check(cudaDeviceSynchronize(), "lora_term_add column");
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const Shape& s = targets[i].shape;
            if (fp32) {
                const auto column = down(targets[i].dy32 + static_cast<std::size_t>(c) * s.stride, static_cast<std::size_t>(s.stride));
                if (std::memcmp(column.data(), got32[i].data() + static_cast<std::size_t>(c) * s.stride, column.size() * 4) != 0) {
                    fail("a column alone differs", rank, T, static_cast<int>(i), -1, c);
                }
            } else {
                const auto column = down(targets[i].dy16 + static_cast<std::size_t>(c) * s.stride, static_cast<std::size_t>(s.stride));
                if (std::memcmp(column.data(), got16[i].data() + static_cast<std::size_t>(c) * s.stride, column.size() * 2) != 0) {
                    fail("a column alone differs", rank, T, static_cast<int>(i), -1, c);
                }
            }
        }
    }
    for (Target& t : targets) { free_target(t); }
}

// B = 0: y's bits exactly, in every output form.
void alone_case(const Shape& shape, int rank, int T, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Target t = make_target(shape, rank, T, gen, false);
    ops::LoraTermArgs a;
    a.columns = T, a.rank = rank, a.fp32_out = true, a.count = 1;
    a.targets[0] = op_target(t, 0);
    std::vector<float> terms[2];
    for (const bool alone : {false, true}) { // on zeros, then over what must not be read
        up(t.dy32, std::vector<float>(t.y32.size(), alone ? std::nanf("") : 0.0F));
        a.alone = alone;
        ops::lora_term_add(a, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        terms[alone].resize(t.y32.size());
        CUDA_CHECK(cudaMemcpy(terms[alone].data(), t.dy32, t.y32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    for (int c = 0; c < T; ++c) {
        for (int n = 0; n < shape.rows; ++n) {
            const std::size_t at = static_cast<std::size_t>(c) * shape.stride + shape.first + n;
            if (std::memcmp(&terms[0][at], &terms[1][at], 4) != 0) { fail("the term alone differs from the term added to zero", rank, T, 0, n, c); }
        }
    }
    free_target(t);
}

// A disabled column takes a target's always-on ranks: the bits of a call that has those factors alone. An enabled one takes them all; a target without any
// leaves a disabled column untouched.
void always_case(const Shape& shape, int rank, int always, int T, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Target both = make_target(shape, rank, T, gen, false), other = make_target(shape, rank, T, gen, false);
    const int own = (always + 15) / 16 * 16;
    Target alone  = make_target(shape, own, T, gen, false);
    const std::size_t rows = both.b.size() / rank;
    std::fill(alone.b.begin(), alone.b.end(), std::uint16_t{0});
    for (std::size_t r = 0; r < rows; ++r) { std::copy_n(both.b.begin() + static_cast<std::ptrdiff_t>(r * rank), always, alone.b.begin() + static_cast<std::ptrdiff_t>(r * own)); }
    for (int c = 0; c < T; ++c) { std::copy_n(both.u.begin() + static_cast<std::ptrdiff_t>(c) * rank, always, alone.u.begin() + static_cast<std::ptrdiff_t>(c) * own); }
    alone.y16 = both.y16, alone.y32 = both.y32, alone.scale = both.scale;
    up(alone.db, alone.b), up(alone.du, alone.u);
    const auto run = [&](std::vector<Target*> targets, int ranks, const std::int32_t* slots, const std::uint8_t* flags) {
        ops::LoraTermArgs a;
        a.columns = T, a.rank = ranks, a.fp32_out = shape.fp32, a.enabled = flags, a.slots = slots;
        for (Target* t : targets) {
            reset_y(*t);
            a.targets[a.count++] = op_target(*t, 0);
        }
        if (flags != nullptr) { a.targets[0].always = always; }
        ops::lora_term_add(a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "lora_term_add");
        std::vector<std::vector<std::uint32_t>> out;
        for (const Target* t : targets) {
            auto& bits = out.emplace_back(static_cast<std::size_t>(T) * shape.stride);
            if (shape.fp32) {
                const auto y = down(t->dy32, bits.size());
                std::memcpy(bits.data(), y.data(), bits.size() * 4);
            } else {
                const auto y = down(t->dy16, bits.size());
                std::copy(y.begin(), y.end(), bits.begin());
            }
        }
        return out;
    };
    std::vector<int> slots(T);
    for (int c = 0; c < T; ++c) { slots[c] = c % 2; }
    auto* map   = dalloc<int>(T);
    auto* flags = dalloc<std::uint8_t>(2);
    up(map, slots), up(flags, std::vector<std::uint8_t>{0, 1});
    const auto got = run({&both, &other}, rank, map, flags), all = run({&both, &other}, rank, nullptr, nullptr), first = run({&alone}, own, nullptr, nullptr);
    for (int c = 0; c < T; ++c) {
        for (int e = 0; e < shape.stride; ++e) {
            const std::size_t at = static_cast<std::size_t>(c) * shape.stride + e;
            std::uint32_t before = 0;
            shape.fp32 ? static_cast<void>(std::memcpy(&before, &other.y32[at], 4)) : static_cast<void>(before = other.y16[at]);
            if (got[0][at] != (slots[c] == 1 ? all : first)[0][at]) { fail(slots[c] == 1 ? "an enabled column differs" : "a disabled column lacks the always-on ranks alone", rank, T, 0, e, c); }
            if (got[1][at] != (slots[c] == 1 ? all[1][at] : before)) { fail("the target without always-on ranks", rank, T, 1, e, c); }
        }
    }
    cudaFree(map), cudaFree(flags);
    for (Target* t : {&both, &other, &alone}) { free_target(*t); }
}

void zero_b_case(const Shape& shape, int rank, int T, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Target t = make_target(shape, rank, T, gen, true);
    reset_y(t);
    ops::LoraTermArgs a;
    a.columns    = T;
    a.rank       = rank;
    a.fp32_out   = shape.fp32;
    a.targets[0] = op_target(t, 0);
    a.count      = 1;
    ops::lora_term_add(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "lora_term_add");
    if (shape.fp32) {
        const auto got = down(t.dy32, t.y32.size());
        if (std::memcmp(got.data(), t.y32.data(), got.size() * 4) != 0) { fail("B = 0 changed y", rank, T, 0, -1, -1); }
    } else {
        const auto got = down(t.dy16, t.y16.size());
        if (std::memcmp(got.data(), t.y16.data(), got.size() * 2) != 0) { fail("B = 0 changed y", rank, T, 0, -1, -1); }
    }
    free_target(t);
}

} // namespace

INFERNIX_OP_TEST(lora_term_add) {
    std::uint32_t seed = 20261123;
    const std::vector<Shape> k2 = {{"query", 3072, 3072, 0, false},  {"relative", 384, 384, 0, false},
                                   {"gate", 3072, 3072, 0, false},   {"sink", 24, 24, 0, false},
                                   {"key", 1024, 1024, 0, false},    {"value", 1024, 1024, 0, false},
                                   {"key taps", 32, 32, 0, false},   {"value taps", 32, 32, 0, false}};
    const std::vector<Shape> wo    = {{"W_o", 2304, 2304, 0, false}};
    const std::vector<Shape> downs = {{"gate down q", 64, 64, 0, false}, {"gate down k", 64, 64, 0, false},
                                      {"gate down v", 64, 64, 0, false}};
    // A gate's forget rows, then its message rows in the same 4608-element column.
    const std::vector<Shape> gate_fg = {{"forget", 2304, 4608, 0, true}, {"message", 2304, 4608, 2304, true}};
    for (const int rank : {16, 64, 128}) {
        for (const int T : {1, 2, 8, 9, 33}) { run_case(k2, rank, T, seed++); }
        for (const int T : {1, 8, 100}) {
            run_case(wo, rank, T, seed++);
            run_case(wo, rank, T, seed++, 0, {}, true);
            if (T % 2 == 0) { run_case(wo, rank, T, seed++, 0, {}, true, 2); }
            if (T % 5 == 0) { run_case(wo, rank, T, seed++, 0, {}, true, 5); }
            run_case(downs, rank, T, seed++);
            run_case(gate_fg, rank, T, seed++);
        }
        run_case({k2[3]}, rank, 257, seed++); // the sink's partial row group over a wide call
    }
    for (const Shape& s : {k2[0], k2[3], gate_fg[1]}) {
        for (const int T : {1, 16}) { zero_b_case(s, 64, T, seed++); }
    }
    for (const int rank : {16, 128}) {
        for (const int T : {1, 8, 16}) { alone_case({"head", 4100, 4112, 0, true}, rank, T, seed++); }
    }
    for (const auto [rank, always] : {std::pair{16, 1}, std::pair{32, 16}, std::pair{32, 23}, std::pair{48, 24}, std::pair{128, 100}}) {
        for (const int T : {1, 6, 40}) { always_case(wo[0], rank, always, T, seed++), always_case({"router", 256, 256, 0, true}, rank, always, T, seed++); }
    }
    // Every other k-step count: each has its own compiled instances, narrow and wide, BF16 and FP32.
    for (const int rank : {32, 48, 80, 96, 112}) {
        run_case(wo, rank, 8, seed++);
        run_case(wo, rank, 100, seed++);
        run_case(gate_fg, rank, 8, seed++);
        run_case(gate_fg, rank, 100, seed++);
        run_case({k2[3]}, rank, 257, seed++);
    }
    // Qwen4-35B-A3B's sites, each target reading its rows of the site's stacked U (one rank: the site's padded rank).
    const std::vector<Shape> gdn_input = {{"gdn qkv", 8192, 8192, 0, false}, {"gdn z", 4096, 4096, 0, false},
                                          {"gdn a", 32, 64, 0, false},       {"gdn b", 32, 64, 32, false}};
    const std::vector<Shape> attention_input = {{"query", 4096, 4096, 0, false},     {"query gate", 4096, 4096, 0, false},
                                                {"key", 512, 512, 0, false},         {"value", 512, 512, 0, false},
                                                {"index query", 512, 512, 0, false}, {"index key", 128, 128, 0, false}};
    const std::vector<Shape> shared_input = {{"shared gate", 512, 512, 0, false}, {"shared up", 512, 512, 0, false}};
    const std::vector<Shape> shared_score = {{"shared score", 1, 1, 0, true}};
    const std::vector<Shape> output       = {{"out / o / shared down", 2048, 2048, 0, false}};
    for (const int rank : {16, 32, 64, 128}) {
        for (const int T : {1, 8, 33, 300}) {
            run_case(gdn_input, rank, T, seed++, 4 * rank, {0, rank, 2 * rank, 3 * rank});
            run_case(attention_input, rank, T, seed++, 4 * rank, {0, 0, rank, 2 * rank, 3 * rank, 3 * rank});
            run_case(shared_input, rank, T, seed++, 3 * rank, {0, rank});
            run_case(shared_score, rank, T, seed++, 3 * rank, {2 * rank});
            run_case(output, rank, T, seed++);
        }
    }
    for (const int T : {1, 16}) { zero_b_case(shared_score[0], 32, T, seed++); }
    std::printf(g_failures == 0 ? "PASS\n" : "FAILED (%d)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
