// certified_head (include/infernix/ops/certified_head.h) against the whole head, bit for bit: bf16_p12 heads of width 2,048 with their copy, and q8_g32_fp16 heads
// of width 3,072 stored by bits (SplitHead), whose reference is projection_fp32 on the row-split head they were made of. Their whole head has its bits too.
//
// - The copy, decoded here from its bytes: R_g >= |w_g - w^_g| of every group and N >= |w| + |w - w^| of every row, in FP64.
// - The bound: u[r, t] >= e[r, t] for every row of every column, also where x points along a row's own residual, the direction in which Cauchy-Schwarz
//   leaves nothing over.
// - The Op: of each column, every row a draw of k ranks may read (the k best, whatever rounds to the same BF16 value as one of them, all within the slack) holds
//   the whole head's bits; every other row holds them too or -infinity; a row that the mask leaves out holds -infinity.
// - Columns: peaked, flat, along a residual, a hundred clones of a row that differ in one last bit, zero, constant, one coordinate, 1e-30 and 1e30 in size, with a
//   NaN, with an infinity. Masks: all, a few rows, a run of neighbours, none.
// - The test itself: with the bound halved it has to find both a bound below its logit and a lost best row.
// - One captured graph serves other ranks, slacks and columns.

#include "ops/op_family.h"
#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/certified_head.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/certified_head/certified_head_testing.h"
#include "ops/linear/linear_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using infernix::DType;
using infernix::QType;
using infernix::QuantLayout;
using infernix::Tensor;
using infernix::Weight;
using infernix::WorkspaceArena;
namespace ops = infernix::ops;
namespace qw  = infernix::test::quantized_weight::detail;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (g_failures < 40) { std::cerr << "FAIL: " << what << "\n"; }
        ++g_failures;
    }
}

void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& body) {
    const std::size_t workers = std::max<std::size_t>(1, std::thread::hardware_concurrency() / 2), step = (n + workers - 1) / workers;
    std::vector<std::thread> threads;
    for (std::size_t begin = 0; begin < n; begin += step) { threads.emplace_back(body, begin, std::min(n, begin + step)); }
    for (auto& t : threads) { t.join(); }
}

std::uint16_t bf16_bits(float f) {
    if (std::isnan(f)) { return 0x7FC0; }
    const std::uint32_t u = qw::float_bits(f);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}
float rounded(float f) { return qw::bf16_to_f32(bf16_bits(f)); }
bool same_bits(float a, float b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 4) == 0; }

template <class T> struct Device {
    T* p          = nullptr;
    std::size_t n = 0;
    explicit Device(std::size_t count) : n(count) { cuda(cudaMalloc(&p, std::max<std::size_t>(1, count) * sizeof(T)), "cudaMalloc"); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& v) { cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
    std::vector<T> host() const {
        std::vector<T> out(n);
        cuda(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
        return out;
    }
};

constexpr int kClones = 100, kCloneAt = 4096; // rows kCloneAt.. are row kCloneAt with one last bit changed

struct Head {
    std::string label;
    int K = 0, V = 0;
    std::vector<float> w; // the represented values [V][K]
    std::unique_ptr<Device<std::uint8_t>> planes, scales;
    Weight weight;
    ops::SplitHead split; // a q8 head's
    std::unique_ptr<Device<std::uint8_t>> storage;
    ops::CertifiedHeadScreen screen;
    std::vector<float> copy; // w^ [rows][K], decoded from the stored bytes
};

std::vector<std::uint16_t> make_rows(int V, int K, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(V) * K);
    parallel_for(static_cast<std::size_t>(V), [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r) {
            std::mt19937 rng(static_cast<std::uint32_t>(seed + 2654435761U * r));
            std::normal_distribution<float> normal;
            const float scale = 0.02F * (0.6F + 0.8F * std::uniform_real_distribution<float>()(rng));
            for (int k = 0; k < K; ++k) { bits[r * K + k] = bf16_bits(scale * (k % 509 == 17 ? 4.0F : 1.0F) * normal(rng)); }
        }
    });
    for (int i = 1; i < kClones; ++i) {
        std::copy_n(bits.begin() + static_cast<std::ptrdiff_t>(kCloneAt) * K, K, bits.begin() + static_cast<std::ptrdiff_t>(kCloneAt + i) * K);
        bits[static_cast<std::size_t>(kCloneAt + i) * K + static_cast<std::size_t>(7 * i) % K] ^= 1U;
    }
    // Rows of nothing, of one coordinate, and of values far below the others'.
    std::fill_n(bits.begin() + 100LL * K, K, std::uint16_t{0});
    std::fill_n(bits.begin() + 101LL * K, K, std::uint16_t{0});
    bits[101ULL * K + 5] = bf16_bits(1.0F);
    for (int k = 0; k < K; ++k) { bits[102ULL * K + k] = bf16_bits(1e-7F * static_cast<float>(k % 13 - 6)); }
    return bits;
}

// The rows as q8_g32_fp16: a group's scale is its peak / 127 as binary16. h.w holds what the codes represent.
void pack_q8(Head& h, const std::vector<std::uint16_t>& rows) {
    h.w.resize(rows.size());
    std::vector<std::uint8_t> codes(rows.size()), scales(rows.size() / 32 * 2);
    parallel_for(static_cast<std::size_t>(h.V) * (h.K / 32), [&](std::size_t b, std::size_t e) {
        for (std::size_t g = b; g < e; ++g) {
            float peak = 0.0F;
            for (int i = 0; i < 32; ++i) { peak = std::max(peak, std::fabs(qw::bf16_to_f32(rows[g * 32 + i]))); }
            const std::uint16_t word = qw::f32_to_f16(peak / 127.0F);
            const float s            = qw::f16_to_f32(word);
            std::memcpy(&scales[g * 2], &word, 2);
            for (int i = 0; i < 32; ++i) {
                int c = s > 0.0F ? static_cast<int>(std::clamp(std::nearbyint(qw::bf16_to_f32(rows[g * 32 + i]) / s), -127.0F, 127.0F)) : 0;
                if (g % 4099 == 0 && i == 5) { c = -128; } // no converter writes it, but the format holds it
                codes[g * 32 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c));
                h.w[g * 32 + i]   = static_cast<float>(c) * s;
            }
        }
    });
    h.planes  = std::make_unique<Device<std::uint8_t>>(codes);
    h.scales  = std::make_unique<Device<std::uint8_t>>(scales);
    Weight& w = h.weight;
    w.qtype = QType::Q8_G32_FP16, w.layout = QuantLayout::RowSplit, w.ndim = 2;
    w.shape[0] = w.padded_shape[0] = w.n = h.V;
    w.shape[1] = w.padded_shape[1] = w.k = h.K;
    w.group_size = 32, w.group = 32, w.qdata = h.planes->p, w.scales = h.scales->p;
}

// A split head from its bytes: every code and scale is the row-split head's; w^ is the weight with its low bits at their middle; R and N hold.
void check_split(Head& h) {
    const auto bytes = h.storage->host();
    const auto* top  = bytes.data() + (static_cast<const std::uint8_t*>(h.split.top) - h.storage->p);
    const auto* low  = bytes.data() + (static_cast<const std::uint8_t*>(h.split.low) - h.storage->p);
    std::vector<float> norms(static_cast<std::size_t>(h.V));
    std::memcpy(norms.data(), bytes.data() + (reinterpret_cast<const std::uint8_t*>(h.split.norms) - h.storage->p), norms.size() * 4);
    h.copy.assign(static_cast<std::size_t>(h.V) * h.K, 0.0F);
    const int groups = h.K / 64;
    std::atomic<int> wrong{0}, short_r{0}, short_n{0};
    std::atomic<std::int64_t> wide{0};
    parallel_for(static_cast<std::size_t>(h.V), [&](std::size_t from, std::size_t to) {
        for (std::size_t row = from; row < to; ++row) {
            const int r = static_cast<int>(row % 16), g = r % 8, half = r / 8;
            double square = 0.0, miss = 0.0;
            for (int group = 0; group < groups; ++group) {
                const std::size_t at = row / 16 * groups + group;
                const auto* t = top + at * 736;
                const auto* l = low + at * 384;
                const auto word = [](const std::uint8_t* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; };
                const auto f16  = [](const std::uint8_t* p) { std::uint16_t v; std::memcpy(&v, p, 2); return qw::f16_to_f32(v); };
                double own = 0.0;
                for (int k = 0; k < 64; ++k) {
                    const int lane = 4 * g + k % 16 / 4, b = k % 4, q = k / 32 * 4 + half * 2 + k % 32 / 16;
                    const unsigned nibble = word(t + 16 * lane + 4 * (q / 2)) >> (8 * b + 4 * (q & 1)) & 15U;
                    const unsigned high   = word(t + 512 + 4 * lane) >> (8 * b + q) & 1U;
                    const unsigned m      = (word(l + 8 * lane) >> (8 * b + q) & 1U) | (word(l + 8 * lane + 4) >> (8 * b + q) & 1U) << 1 | (word(l + 256 + 4 * lane) >> (8 * b + q) & 1U) << 2;
                    const float s         = f16(t + 640 + 8 * g + 4 * half + 2 * (k / 32));
                    const float have      = static_cast<float>(static_cast<int>((high << 4 | nibble) * 8 + m) - 128) * s;
                    const double seen     = 8.0 * s * (static_cast<double>(high << 4 | nibble) - 15.5625);
                    const std::size_t i   = row * h.K + group * 64 + k;
                    wrong += have != h.w[i];
                    h.copy[i] = static_cast<float>(seen);
                    own += (static_cast<double>(h.w[i]) - seen) * (static_cast<double>(h.w[i]) - seen);
                    square += static_cast<double>(h.w[i]) * h.w[i];
                }
                const double claimed = f16(t + 704 + 4 * g + 2 * half);
                short_r += claimed < std::sqrt(own);
                wide += claimed > std::sqrt(own) * 1.002 + 1e-7;
                miss += own;
            }
            short_n += norms[row] < std::sqrt(square) + std::sqrt(miss);
        }
    });
    check(wrong == 0, h.label + ": " + std::to_string(wrong) + " weights are not the row-split head's");
    check(short_r == 0 && short_n == 0, h.label + ": a stored norm is below its own");
    check(wide < static_cast<std::int64_t>(h.V) * groups / 100, h.label + ": R claims far more than its error at " + std::to_string(wide) + " groups");
}

void pack(Head& h, const std::vector<std::uint16_t>& rows) {
    if (h.K == 3072) { return pack_q8(h, rows); }
    h.w.resize(rows.size());
    parallel_for(rows.size(), [&](std::size_t b, std::size_t e) { for (std::size_t i = b; i < e; ++i) { h.w[i] = qw::bf16_to_f32(rows[i]); } });
    const Device<std::uint16_t> source(rows);
    Device<std::uint8_t> scratch(ops::bf16_p12_pack_scratch_bytes(h.V));
    Device<std::uint32_t> count(std::size_t{1});
    ops::bf16_p12_count(source.p, h.V, h.K, scratch.p, count.p, nullptr);
    cuda(cudaDeviceSynchronize(), "count");
    const auto escapes  = count.host().front();
    const auto geometry = infernix::bf16_p12_geometry(h.V, h.K, escapes);
    h.planes            = std::make_unique<Device<std::uint8_t>>(geometry.bytes + 256);
    auto* base          = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(h.planes->p) + 255) / 256 * 256);
    ops::bf16_p12_pack(source.p, h.V, h.K, escapes, scratch.p, base, nullptr);
    cuda(cudaDeviceSynchronize(), "pack");
    infernix::WeightParent parent;
    parent.geometry = geometry;
    parent.data = parent.device = reinterpret_cast<const std::byte*>(base);
    h.weight = infernix::native_weight(infernix::WeightView{{static_cast<std::uint64_t>(h.V), static_cast<std::uint64_t>(h.K)},
                                                            {{&parent, 0, static_cast<std::uint64_t>(h.V) * h.K}}});
}

// The copy as the header describes it, from its bytes; and what it claims, in FP64.
void check_copy(Head& h) {
    const int rows = h.screen.rows, groups = h.K / 64;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(rows / 16) * groups * ops::kCertifiedBlockBytes);
    std::vector<float> norms(static_cast<std::size_t>(rows));
    cuda(cudaMemcpy(blocks.data(), h.screen.blocks, blocks.size(), cudaMemcpyDeviceToHost), "blocks");
    cuda(cudaMemcpy(norms.data(), h.screen.norms, norms.size() * 4, cudaMemcpyDeviceToHost), "norms");
    h.copy.assign(static_cast<std::size_t>(rows) * h.K, 0.0F);
    std::atomic<std::int64_t> low{0}, wide{0};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r) {
            double ww = 0.0, rr = 0.0;
            for (int g = 0; g < groups; ++g) {
                const std::uint8_t* block = blocks.data() + (r / 16 * groups + g) * ops::kCertifiedBlockBytes;
                const int i = static_cast<int>(r % 16), quad = i % 8, tall = i / 8;
                std::uint16_t s16, r16;
                std::memcpy(&s16, block + 640 + 8 * quad + 4 * tall, 2);
                std::memcpy(&r16, block + 642 + 8 * quad + 4 * tall, 2);
                const double s = qw::f16_to_f32(s16), claim = qw::f16_to_f32(r16);
                double miss = 0.0;
                for (int k = 0; k < 64; ++k) {
                    const int q = (k / 16 % 2) + 2 * tall + 4 * (k / 32), t = k % 16 / 4, byte = k % 4, lane = 4 * quad + t;
                    std::uint32_t word, high;
                    std::memcpy(&word, block + 16 * lane + 4 * (q / 2), 4);
                    std::memcpy(&high, block + 512 + 4 * lane, 4);
                    const int l        = static_cast<int>(word >> (8 * byte + 4 * (q % 2)) & 15U) | static_cast<int>(high >> (8 * byte + q) & 1U) << 4;
                    const double value = (l - 15.5) * s, own = r < static_cast<std::size_t>(h.V) ? h.w[r * h.K + g * 64 + k] : 0.0;
                    h.copy[r * h.K + g * 64 + k] = static_cast<float>(value);
                    miss += (own - value) * (own - value);
                    ww += own * own;
                }
                if (!(claim >= std::sqrt(miss))) { ++low; }
                if (claim > std::sqrt(miss) * 1.002 + 1e-7) { ++wide; }
                rr += miss;
            }
            if (!(static_cast<double>(norms[r]) >= std::sqrt(ww) + std::sqrt(rr))) { ++low; }
        }
    });
    check(low == 0, h.label + ": the copy claims less than its error at " + std::to_string(low) + " places");
    check(wide < static_cast<std::int64_t>(rows) * groups / 100, h.label + ": the copy claims far more than its error at " + std::to_string(wide) + " groups");
}

Head make_head(const std::string& label, int K, int V, std::uint32_t seed, const std::vector<std::uint16_t>* rows = nullptr) {
    Head h;
    h.label = label, h.K = K, h.V = V;
    pack(h, rows != nullptr ? *rows : make_rows(V, K, seed));
    if (K == 3072) {
        check(ops::split_head_supported(h.weight), label + " is supported");
        h.storage  = std::make_unique<Device<std::uint8_t>>(ops::split_head_bytes(V, K) + 256);
        auto* base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(h.storage->p) + 255) / 256 * 256);
        ops::split_head_pack(h.weight, base, nullptr);
        h.split = ops::split_head(base, V, K);
        check_split(h);
        return h;
    }
    check(ops::certified_head_supported(h.weight), label + " is supported");
    h.storage = std::make_unique<Device<std::uint8_t>>(ops::certified_head_screen_bytes(V, K) + 256);
    auto* base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(h.storage->p) + 255) / 256 * 256);
    ops::certified_head_fit(h.weight, base, nullptr);
    h.screen = ops::certified_head_screen(base, V, K);
    check_copy(h);
    return h;
}

// The whole head's logits, as the engine computes them without this Op.
void certified(const Head& h, const Tensor& x, int valid, const Tensor& ranks, const Tensor& slack, Tensor& to, WorkspaceArena& work, cudaStream_t stream,
               const ops::CertifiedHeadRows* rows = nullptr) {
    if (h.split) {
        ops::certified_head_logits(x, h.split, valid, ranks, slack, to, work, stream, rows);
    } else {
        ops::certified_head_logits(x, h.weight, h.screen, valid, ranks, slack, to, work, stream, rows);
    }
}

void bounds_of(const Head& h, const Tensor& x, Tensor& bounds, WorkspaceArena& work) {
    if (h.split) {
        ops::testing::split_head_bounds(x, h.split, bounds, work, nullptr);
    } else {
        ops::testing::certified_head_bounds(x, h.screen, h.V, bounds, work, nullptr);
    }
}

std::vector<float> whole(const Head& h, const Device<std::uint16_t>& x, int T, Device<float>& out) {
    Tensor logits(out.p, DType::FP32, {h.V, T});
    const Tensor column(x.p, DType::BF16, {h.K, T});
    ops::projection_fp32(column, h.weight, logits, nullptr);
    cuda(cudaDeviceSynchronize(), "whole head");
    std::vector<float> host(static_cast<std::size_t>(h.V) * T);
    cuda(cudaMemcpy(host.data(), out.p, host.size() * 4, cudaMemcpyDeviceToHost), "logits");
    return host;
}

enum Kind { Peaked, Flat, Residual, Clones, Zero, Constant, OneHot, Tiny, Huge, NotANumber, Infinite, kKinds };
const char* const kNames[] = {"peaked", "flat", "along a residual", "clones", "zero", "constant", "one coordinate", "1e-30", "1e30", "a NaN", "an infinity"};

// A column of the kind; `row` is the row it is about.
std::vector<std::uint16_t> make_column(const Head& h, Kind kind, int row, std::mt19937& rng) {
    std::normal_distribution<float> normal;
    std::vector<float> x(static_cast<std::size_t>(h.K));
    const auto toward = [&](const float* direction, float size) {
        double square = 0.0;
        for (int k = 0; k < h.K; ++k) { square += static_cast<double>(direction[k]) * direction[k]; }
        for (int k = 0; k < h.K; ++k) { x[k] += static_cast<float>(size * direction[k] / std::sqrt(std::max(square, 1e-30))); }
    };
    const float* own = h.w.data() + static_cast<std::size_t>(row) * h.K;
    if (kind == Peaked || kind == Flat || kind == Clones || kind == NotANumber || kind == Infinite) {
        for (auto& v : x) { v = 1.5F * normal(rng); }
        x[17] += 15.0F;
        toward(own, kind == Flat ? 2.0F : 25.0F);
        if (kind == NotANumber) { x[33] = std::numeric_limits<float>::quiet_NaN(); }
        if (kind == Infinite) { x[34] = std::numeric_limits<float>::infinity(); }
    } else if (kind == Residual) {
        // Group by group along w - w^, each group as long as its residual asks: Cauchy-Schwarz with equality everywhere.
        const float* near = h.copy.data() + static_cast<std::size_t>(row) * h.K;
        for (int g = 0; g < h.K / 64; ++g) {
            double square = 0.0;
            for (int k = g * 64; k < g * 64 + 64; ++k) { square += (static_cast<double>(own[k]) - near[k]) * (static_cast<double>(own[k]) - near[k]); }
            for (int k = g * 64; k < g * 64 + 64; ++k) { x[k] = static_cast<float>(12.0 * (static_cast<double>(own[k]) - near[k]) / std::sqrt(std::max(square, 1e-30))); }
        }
    } else if (kind == Constant) {
        std::fill(x.begin(), x.end(), 1.0F);
    } else if (kind == OneHot) {
        x[static_cast<std::size_t>(rng() % static_cast<unsigned>(h.K))] = 40.0F;
    } else if (kind == Tiny || kind == Huge) {
        for (auto& v : x) { v = (kind == Tiny ? 1e-30F : 1e30F) * normal(rng); }
    }
    std::vector<std::uint16_t> bits(x.size());
    std::transform(x.begin(), x.end(), bits.begin(), bf16_bits);
    return bits;
}

struct Case {
    std::vector<Kind> kinds;
    std::vector<int> ranks, about;
    std::vector<float> slack;
    std::vector<int> slots; // -1: every row
    std::vector<std::uint32_t> masks;
    std::vector<std::uint16_t> x;
};

int words_of(const Head& h) { return (h.V + 31) / 32; }
bool allowed(const Head& h, const Case& c, int t, int r, int valid) {
    return r < valid && (c.slots[t] < 0 || (c.masks[static_cast<std::size_t>(c.slots[t]) * words_of(h) + r / 32] >> (r % 32) & 1U) != 0);
}

// How many rows a draw may read and does not find, or finds with other bits; rows computed in `computed`.
std::int64_t judge(const Head& h, const Case& c, const std::vector<float>& full, const std::vector<float>& got, int valid, bool report, std::int64_t* computed = nullptr) {
    std::int64_t bad = 0, held = 0;
    for (int t = 0; t < static_cast<int>(c.kinds.size()); ++t) {
        const float* e = full.data() + static_cast<std::size_t>(t) * h.V;
        const float* g = got.data() + static_cast<std::size_t>(t) * h.V;
        std::vector<float> values;
        bool ordered = true;
        for (int r = 0; r < h.V; ++r) {
            if (allowed(h, c, t, r, valid)) {
                values.push_back(e[r]);
                ordered = ordered && !std::isnan(e[r]);
            }
        }
        float least = -std::numeric_limits<float>::infinity(), step = least;
        if (ordered && static_cast<int>(values.size()) >= c.ranks[t]) {
            std::nth_element(values.begin(), values.begin() + (c.ranks[t] - 1), values.end(), std::greater<>());
            least = values[static_cast<std::size_t>(c.ranks[t] - 1)], step = rounded(least);
        }
        std::int64_t missing = 0, wrong = 0, extra = 0;
        for (int r = 0; r < h.V; ++r) {
            if (!allowed(h, c, t, r, valid)) {
                extra += g[r] != -std::numeric_limits<float>::infinity();
                continue;
            }
            const bool finite = g[r] != -std::numeric_limits<float>::infinity();
            const bool read   = !ordered || e[r] >= least || rounded(e[r]) >= step || static_cast<double>(e[r]) >= static_cast<double>(least) - c.slack[t];
            held += finite;
            if (finite && !same_bits(g[r], e[r])) { ++wrong; }
            if (read && !finite && e[r] != -std::numeric_limits<float>::infinity()) { ++missing; }
        }
        bad += missing + wrong + extra;
        if (report) {
            check(missing + wrong + extra == 0, h.label + ", " + kNames[c.kinds[t]] + ", column " + std::to_string(t) + " of " + std::to_string(c.kinds.size()) + ", k " +
                                                    std::to_string(c.ranks[t]) + ": " + std::to_string(missing) + " rows lost, " + std::to_string(wrong) + " with other bits, " +
                                                    std::to_string(extra) + " that the mask leaves out");
        }
    }
    if (computed != nullptr) { *computed += held; }
    return bad;
}

struct Rig {
    const Head& h;
    Device<float> out, logits;
    WorkspaceArena work;
    explicit Rig(const Head& head)
        : h(head), out(static_cast<std::size_t>(head.V) * 16), logits(static_cast<std::size_t>(head.V) * 16),
          work(ops::certified_head_workspace_bytes(head.K, 16)) {}

    std::vector<float> run(const Case& c, const Device<std::uint16_t>& x, int valid) {
        const int T = static_cast<int>(c.kinds.size());
        Device<std::int32_t> ranks(std::vector<std::int32_t>(c.ranks.begin(), c.ranks.end())), slots(std::vector<std::int32_t>(c.slots.begin(), c.slots.end()));
        Device<float> slack(c.slack);
        const bool masked = !c.masks.empty();
        Device<std::uint32_t> masks(masked ? c.masks : std::vector<std::uint32_t>(1));
        Tensor to(logits.p, DType::FP32, {h.V, T});
        const ops::CertifiedHeadRows rows{Tensor(masks.p, DType::I32, {words_of(h), std::max(1, static_cast<std::int32_t>(c.masks.size()) / words_of(h))}), Tensor(slots.p, DType::I32, {T})};
        certified(h, Tensor(x.p, DType::BF16, {h.K, T}), valid, Tensor(ranks.p, DType::I32, {T}), Tensor(slack.p, DType::FP32, {T}), to, work, nullptr,
                                   masked ? &rows : nullptr);
        cuda(cudaDeviceSynchronize(), "certified head");
        std::vector<float> host(static_cast<std::size_t>(h.V) * T);
        cuda(cudaMemcpy(host.data(), logits.p, host.size() * 4, cudaMemcpyDeviceToHost), "logits");
        return host;
    }
};

Case make_case(const Head& h, int T, std::mt19937& rng, bool masked, int first_kind) {
    Case c;
    constexpr int kRanks[] = {1, 4, 20, 23, 64};
    for (int t = 0; t < T; ++t) {
        const Kind kind = static_cast<Kind>((first_kind + t) % kKinds);
        const int row   = kind == Clones ? kCloneAt : static_cast<int>(rng() % static_cast<unsigned>(h.V));
        c.kinds.push_back(kind), c.about.push_back(row);
        c.ranks.push_back(kRanks[rng() % 5]);
        c.slack.push_back(rng() % 3 == 0 ? 2.0F : 0.0F);
        const auto x = make_column(h, kind, row, rng);
        c.x.insert(c.x.end(), x.begin(), x.end());
        c.slots.push_back(masked ? static_cast<int>(rng() % 6) - 1 : -1);
    }
    if (masked) { // slot 0: a run of neighbours; 1: every third row; 2: nineteen rows; 3: one row; 4: none
        const int words = words_of(h);
        c.masks.assign(static_cast<std::size_t>(words) * 5, 0U);
        const auto allow = [&](int slot, int r) { c.masks[static_cast<std::size_t>(slot) * words + r / 32] |= 1U << (r % 32); };
        for (int r = 4090; r < 4220; ++r) { allow(0, r); }
        for (int r = 0; r < h.V; r += 3) { allow(1, r); }
        for (int i = 0; i < 19; ++i) { allow(2, 977 * i + 5); }
        allow(3, h.V - 1);
    }
    return c;
}

void cases(const Head& h, int rounds, std::uint32_t seed) {
    Rig rig(h);
    std::mt19937 rng(seed);
    std::int64_t computed = 0, columns = 0;
    int kind = 0;
    for (int round = 0; round < rounds; ++round) {
        for (const int T : {1, 3, 8, 9, 16}) {
            const bool masked = round % 2 == 1;
            const int valid   = round % 3 == 0 ? h.V : h.V - 77;
            const Case c      = make_case(h, T, rng, masked, kind);
            kind              = (kind + T) % kKinds;
            const Device<std::uint16_t> x(c.x);
            const auto full = whole(h, x, T, rig.out);
            Tensor bounds(rig.logits.p, DType::FP32, {h.V, T});
            bounds_of(h, Tensor(x.p, DType::BF16, {h.K, T}), bounds, rig.work);
            cuda(cudaDeviceSynchronize(), "bounds");
            std::vector<float> u(static_cast<std::size_t>(h.V) * T);
            cuda(cudaMemcpy(u.data(), rig.logits.p, u.size() * 4, cudaMemcpyDeviceToHost), "bounds");
            std::int64_t below = 0;
            for (std::size_t i = 0; i < u.size(); ++i) { below += u[i] < full[i]; }
            check(below == 0, h.label + ": " + std::to_string(below) + " bounds below their logits at T " + std::to_string(T));
            judge(h, c, full, rig.run(c, x, valid), valid, true, &computed);
            columns += T;
        }
    }
    std::cout << h.label << ": " << columns << " columns, " << computed / columns << " rows computed a column (the hard kinds compute all)\n";
}

// A residual column of row `row` with a little of its neighbour's direction, so that the neighbour, a row of the same share, scores four fifths of what the bound
// adds above the row's copy: below the row's logit, and above half of its bound. A bound that is halved then loses the row, whatever the share's first is.
std::vector<std::uint16_t> beside_rival(const Head& h, int row, std::vector<std::uint16_t> x) {
    const int other      = row ^ 1;
    const float* const w = h.w.data() + static_cast<std::size_t>(row) * h.K;
    const float* const s = h.copy.data() + static_cast<std::size_t>(row) * h.K;
    const float* const n = h.w.data() + static_cast<std::size_t>(other) * h.K;
    double own = 0.0, seen = 0.0, has = 0.0, square = 0.0;
    for (int k = 0; k < h.K; ++k) {
        const double v = qw::bf16_to_f32(x[k]);
        own += w[k] * v, seen += s[k] * v, has += n[k] * v, square += static_cast<double>(n[k]) * n[k];
    }
    const double more = (seen + 0.8 * (own - seen) - has) / square;
    for (int k = 0; k < h.K; ++k) { x[k] = bf16_bits(static_cast<float>(qw::bf16_to_f32(x[k]) + more * n[k])); }
    return x;
}

// Along row r's residual the bound has nothing to spare; its thirty-one neighbours, one share's rows with it, are the only others allowed. Some neighbour is
// then the share's first, and r itself is found by its bound alone.
void tightness(const Head& h, std::uint32_t seed) {
    Rig rig(h);
    std::mt19937 rng(seed);
    const int words = words_of(h);
    std::int64_t lost_halved = 0, below_halved = 0, best = 0;
    double least_left = 1.0;
    for (int trial = 0; trial < 64; trial += 16) {
        Case c;
        c.masks.assign(static_cast<std::size_t>(words) * 16, 0U);
        for (int t = 0; t < 16; ++t) {
            const int row = 8192 + static_cast<int>(rng() % static_cast<unsigned>(h.V - 8192 - 64));
            c.kinds.push_back(Residual), c.about.push_back(row), c.ranks.push_back(1), c.slack.push_back(0.0F), c.slots.push_back(t);
            const auto x = beside_rival(h, row, make_column(h, Residual, row, rng));
            c.x.insert(c.x.end(), x.begin(), x.end());
            c.masks[static_cast<std::size_t>(t) * words + row / 32] = 0xFFFFFFFFU;
        }
        const Device<std::uint16_t> x(c.x);
        const auto full = whole(h, x, 16, rig.out);
        judge(h, c, full, rig.run(c, x, h.V), h.V, true);
        Tensor bounds(rig.logits.p, DType::FP32, {h.V, 16});
        bounds_of(h, Tensor(x.p, DType::BF16, {h.K, 16}), bounds, rig.work);
        cuda(cudaDeviceSynchronize(), "bounds");
        std::vector<float> u(static_cast<std::size_t>(h.V) * 16);
        cuda(cudaMemcpy(u.data(), rig.logits.p, u.size() * 4, cudaMemcpyDeviceToHost), "bounds");
        for (int t = 0; t < 16; ++t) {
            const std::size_t at = static_cast<std::size_t>(t) * h.V + static_cast<std::size_t>(c.about[t]);
            double score         = 0.0; // w^ . x, what the copy sees of the row
            for (int k = 0; k < h.K; ++k) {
                score += static_cast<double>(h.copy[static_cast<std::size_t>(c.about[t]) * h.K + k]) * qw::bf16_to_f32(c.x[static_cast<std::size_t>(t) * h.K + k]);
            }
            const double claim = u[at] - score, need = full[at] - score;
            check(claim >= need, h.label + ": a bound below its logit along a residual");
            least_left = std::min(least_left, (claim - need) / claim);
            below_halved += score + 0.5 * claim < full[at];
            float top = -std::numeric_limits<float>::infinity();
            for (int r = c.about[t] / 32 * 32; r < c.about[t] / 32 * 32 + 32; ++r) { top = std::max(top, full[static_cast<std::size_t>(t) * h.V + r]); }
            best += full[at] == top;
        }
        ops::testing::shrink_certified_bound(0.5F);
        lost_halved += judge(h, c, full, rig.run(c, x, h.V), h.V, false);
        ops::testing::shrink_certified_bound(1.0F);
    }
    std::cout << h.label << ": along a residual the bound keeps " << 100.0 * least_left << " % to spare at the least; the row is its neighbours' best in " << best
              << " of 64; with the bound halved " << below_halved << " of 64 lie above it and " << lost_halved << " best rows are lost\n";
    check(least_left >= 0.0 && least_left < 0.3, h.label + ": the residual columns come close to the bound");
    check(below_halved > 32, h.label + ": halving the bound breaks it");
    check(lost_halved > 0, h.label + ": the test notices a best row that a halved bound loses");
}

// Every row of a split head has the bits of the row-split head it was made of, at every width.
void whole_split(const Head& h, std::uint32_t seed) {
    Rig rig(h);
    std::mt19937 rng(seed);
    std::int64_t wrong = 0, values = 0;
    for (const int T : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
        const Case c = make_case(h, T, rng, false, 3 * T);
        const Device<std::uint16_t> x(c.x);
        const auto want = whole(h, x, T, rig.out);
        Tensor to(rig.logits.p, DType::FP32, {h.V, T});
        ops::split_head_logits(Tensor(x.p, DType::BF16, {h.K, T}), h.split, to, nullptr);
        cuda(cudaDeviceSynchronize(), "split head");
        std::vector<float> got(want.size());
        cuda(cudaMemcpy(got.data(), rig.logits.p, got.size() * 4, cudaMemcpyDeviceToHost), "logits");
        for (std::size_t i = 0; i < want.size(); ++i) { wrong += !same_bits(want[i], got[i]); }
        values += static_cast<std::int64_t>(want.size());
    }
    std::cout << h.label << ": the whole head by bits differs from the row-split one in " << wrong << " of " << values << " logits\n";
    check(wrong == 0, h.label + ": the whole head by bits");
}

void replay(const Head& h, std::uint32_t seed) {
    Rig rig(h);
    std::mt19937 rng(seed);
    constexpr int T = 5;
    Device<std::uint16_t> x(static_cast<std::size_t>(h.K) * T);
    Device<std::int32_t> ranks(std::size_t{T});
    Device<float> slack(std::size_t{T});
    Tensor to(rig.logits.p, DType::FP32, {h.V, T});
    cudaStream_t stream = nullptr;
    cudaGraph_t graph   = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda(cudaStreamCreate(&stream), "stream");
    cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
    certified(h, Tensor(x.p, DType::BF16, {h.K, T}), h.V, Tensor(ranks.p, DType::I32, {T}), Tensor(slack.p, DType::FP32, {T}), to, rig.work, stream);
    cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int i = 0; i < 12; ++i) {
        const Case c = make_case(h, T, rng, false, 3 * i);
        x.put(c.x);
        ranks.put(std::vector<std::int32_t>(c.ranks.begin(), c.ranks.end()));
        slack.put(c.slack);
        const auto full = whole(h, x, T, rig.out);
        cuda(cudaGraphLaunch(exec, stream), "launch");
        cuda(cudaStreamSynchronize(stream), "graph");
        std::vector<float> host(static_cast<std::size_t>(h.V) * T);
        cuda(cudaMemcpy(host.data(), rig.logits.p, host.size() * 4, cudaMemcpyDeviceToHost), "logits");
        judge(h, c, full, host, h.V, true);
    }
    cudaGraphExecDestroy(exec), cudaGraphDestroy(graph), cudaStreamDestroy(stream);
}

// Real rows and real columns (raw BF16 files, K a row): the two heads' time over `calls` calls of each width, how many rows are computed, and every call held to the
// whole head's bits. Random rows time nothing: their logits lie so close together that ten times as many stay.
template <class T> std::vector<T> read_file(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw std::runtime_error(std::string("cannot read ") + path); }
    std::vector<T> out(static_cast<std::size_t>(file.tellg()) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
    return out;
}

void timing(const Head& h, const std::vector<std::uint16_t>& columns, int rank, int calls) {
    Rig rig(h);
    std::mt19937 rng(9);
    const std::size_t have = columns.size() / static_cast<std::size_t>(h.K);
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
        double own = 0.0, full = 0.0, split = 0.0;
        std::int64_t computed = 0;
        for (int call = 0; call < calls; ++call) {
            Case c;
            const std::size_t from = rng() % (have - static_cast<std::size_t>(T));
            c.x.assign(columns.begin() + static_cast<std::ptrdiff_t>(from * h.K), columns.begin() + static_cast<std::ptrdiff_t>((from + T) * h.K));
            c.kinds.assign(T, Peaked), c.about.assign(T, 0), c.ranks.assign(T, rank), c.slack.assign(T, 0.0F), c.slots.assign(T, -1);
            const Device<std::uint16_t> x(c.x);
            const Device<std::int32_t> ranks(std::vector<std::int32_t>(static_cast<std::size_t>(T), rank));
            const Device<float> slack(c.slack);
            Tensor to(rig.logits.p, DType::FP32, {h.V, T});
            const auto best = [&](const std::function<void()>& body) {
                double least = 1e9;
                for (int i = 0; i < 4; ++i) {
                    cuda(cudaDeviceSynchronize(), "time");
                    const auto start = std::chrono::steady_clock::now();
                    body();
                    cuda(cudaDeviceSynchronize(), "time");
                    least = std::min(least, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
                }
                return least;
            };
            const Tensor column(x.p, DType::BF16, {h.K, T});
            full += best([&] { ops::projection_fp32(column, h.weight, to, nullptr); });
            if (h.split) { split += best([&] { ops::split_head_logits(column, h.split, to, nullptr); }); }
            own += best([&] { certified(h, column, h.V, Tensor(ranks.p, DType::I32, {T}), Tensor(slack.p, DType::FP32, {T}), to, rig.work, nullptr); });
            if (call < 4) {
                std::vector<float> got(static_cast<std::size_t>(h.V) * T);
                cuda(cudaMemcpy(got.data(), rig.logits.p, got.size() * 4, cudaMemcpyDeviceToHost), "logits");
                judge(h, c, whole(h, x, T, rig.out), got, h.V, true, &computed);
            }
        }
        std::cout << h.label << " [" << h.V << ", " << h.K << "], k " << rank << ", T " << T << ": " << own / calls << " us against the whole head's " << full / calls << " ("
                  << 100.0 * (own / full - 1.0) << " %), " << computed / (4 * T) << " rows computed a column";
        if (h.split) { std::cout << "; the whole head by bits " << split / calls << " us"; }
        std::cout << "\n";
    }
}

// Every column of a file, sixteen a call: no row that a draw of twenty-three may read is lost, and none has other bits.
void every_column(const Head& h, const std::vector<std::uint16_t>& columns) {
    Rig rig(h);
    const std::size_t have = columns.size() / static_cast<std::size_t>(h.K);
    std::int64_t computed = 0, bad = 0, most = 0;
    for (std::size_t from = 0; from < have; from += 16) {
        const int T = static_cast<int>(std::min<std::size_t>(16, have - from));
        Case c;
        c.x.assign(columns.begin() + static_cast<std::ptrdiff_t>(from * h.K), columns.begin() + static_cast<std::ptrdiff_t>((from + T) * h.K));
        c.kinds.assign(T, Peaked), c.about.assign(T, 0), c.ranks.assign(T, 23), c.slack.assign(T, from % 32 == 0 ? 0.0F : 2.0F), c.slots.assign(T, -1);
        const Device<std::uint16_t> x(c.x);
        const auto full = whole(h, x, T, rig.out);
        const std::int64_t before = computed;
        bad += judge(h, c, full, rig.run(c, x, h.V), h.V, true, &computed);
        most = std::max(most, computed - before);
    }
    std::cout << h.label << ": " << have << " real columns, " << static_cast<std::int64_t>(have) * h.V << " logits: " << bad << " wrong or lost; " << computed / static_cast<std::int64_t>(have)
              << " rows computed a column, at most " << most << " a call of 16\n";
}

} // namespace

INFERNIX_OP_TEST(certified_head) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        if (argc == 5 && std::string(argv[1]) == "--time") { // --time K ROWS.bin COLUMNS.bin
            const int K        = std::stoi(argv[2]);
            const auto rows    = read_file<std::uint16_t>(argv[3]);
            const auto columns = read_file<std::uint16_t>(argv[4]);
            const Head h       = make_head("real rows", K, static_cast<int>(rows.size() / static_cast<std::size_t>(K)), 0, &rows);
            for (const int rank : {23, 1}) { timing(h, columns, rank, 24); }
        } else if (argc == 5 && std::string(argv[1]) == "--every") { // the same files
            const int K        = std::stoi(argv[2]);
            const auto rows    = read_file<std::uint16_t>(argv[3]);
            const auto columns = read_file<std::uint16_t>(argv[4]);
            every_column(make_head("real rows", K, static_cast<int>(rows.size() / static_cast<std::size_t>(K)), 0, &rows), columns);
        } else {
            std::uint32_t seed = 11;
            for (const int K : {2048, 3072, 2048, 3072}) {
                const Head h = make_head((K == 3072 ? "by bits " : "packed ") + std::to_string(K), K, 33008, seed);
                if (h.split) { whole_split(h, seed + 4); }
                cases(h, 6, seed + 1);
                tightness(h, seed + 2);
                replay(h, seed + 3);
                seed += 100;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "OK certified_head\n";
    return 0;
}
