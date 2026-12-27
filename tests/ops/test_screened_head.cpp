// screened_head (include/infernix/ops/screened_head.h) at Qwen3.8-Flash-Next's shapes: the MTP proposal
// head [131072, 2560] (q4_g64_fp16, the top form) and the LM head [248320, 2560] (BF16 and q8_g32_fp16,
// the logits form), each with a 2-bit screen (q2_g64_fp16) fitted as the converter fits it (MSE codes,
// each group's scale stretched to keep its norm). Also Qwen4-35B-A3B at width 2,048 and Nano
// at width 3,072 with 262,144 target rows, and Inkling 2 Mini at width 2,304 (200,058 rows, whose exact head is ops::linear's GEMV).
//
// Checks, against an FP64 oracle of the screen (the copy's decoded codes and scales times the column's
// int8 copy as the contract defines it) and against projection_fp32 (the exact head the Op mirrors):
// - logits form: every row outside the selection holds its screen score within the FP32 accumulation
//   bound; every selected (row, column) holds projection_fp32's bits; every row clearly within the margin
//   of the column's best screen score is selected, none clearly outside it, at most `rescored`;
// - top form: the exact head's argmax and its token through the row ids; every exact top row (argmax and
//   top_logprobs over every row) the selection admits among the ranks, judged on the FP64 screen scores
//   (misses the policy explains are reported); rank differences equal to the exact BF16 logit differences;
//   the normalizer within 0.25 nats of the exact log-normalizer, structured and flat columns;
// - the same argmax as the full head on a structured fixture (row-scale spread, outlier dimensions,
//   peaked and near-tie columns);
// - a column's outputs do not depend on T, repeat calls and CUDA Graph replay give the same bits;
// - the selection's radix paths: a margin admitting more rows than `rescored`, and fewer than the ranks.
// Informational: each form's time against the exact head's.

#include "ops/op_family.h"
#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "ops/linear/linear_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using infernix::DType;
using infernix::QType;
using infernix::QuantLayout;
using infernix::Tensor;
using infernix::Weight;
using infernix::WorkspaceArena;
namespace qw = infernix::test::quantized_weight::detail;

// width_cases sets the hidden dimension and number of groups together.
int K      = 2560;
int Groups = K / 64;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

// Runs body(begin, end) over [0, n) on every hardware thread.
void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& body) {
    const std::size_t workers = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t step    = (n + workers - 1) / workers;
    std::vector<std::thread> threads;
    for (std::size_t begin = 0; begin < n; begin += step) {
        threads.emplace_back(body, begin, std::min(n, begin + step));
    }
    for (auto& thread : threads) { thread.join(); }
}

std::uint16_t bf16_bits(float f) {
    const std::uint32_t u = qw::float_bits(f);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float bf16_round(float f) { return qw::bf16_to_f32(bf16_bits(f)); }

// About N(0, 1): Irwin-Hall of four uniforms, deterministic in `state`.
float normal(std::uint64_t& state) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        state = qw::mix64(state);
        s += static_cast<double>(state >> 11) * 0x1.0p-53;
    }
    return static_cast<float>((s - 2.0) * std::sqrt(3.0));
}

// A head's BF16 rows: row r's scale spreads over [0.6, 1.4] x 0.02, and four hidden dimensions carry four
// times the weight (the outlier dimensions of trained heads).
std::vector<std::uint16_t> make_head(std::int32_t rows, std::uint64_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(rows) * K);
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            std::uint64_t state = qw::mix64(seed ^ (r * 0x9E3779B97F4A7C15ULL));
            state               = qw::mix64(state);
            const float scale   = 0.02F * (0.6F + 0.8F * static_cast<float>((state >> 11) * 0x1.0p-53));
            for (int k = 0; k < K; ++k) {
                const float outlier = (k == 17 || k == 501 || k == 1023 || k == 1999) ? 4.0F : 1.0F;
                bits[r * K + k]     = bf16_bits(scale * outlier * normal(state));
            }
        }
    });
    return bits;
}

// ---- Row-split packings (docs/maintainer/storage-layouts.md section 3): each plane row-major, one
// group's bytes adjacent; scales one binary16 per group.

struct Packed {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
};

// The screen: per 64-group the binary16 scale (of +-max|w| x 0.30..1.00) with the least squared error of
// the codes {-2, -1, 0, 1}, then stretched by sqrt(|w|^2 / <w, w_hat>) (the converter's grouped_mse_norm).
Packed pack_q2(const std::vector<float>& values, std::int32_t rows) {
    Packed p{std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * K / 4),
             std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * Groups)};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            for (int g = 0; g < Groups; ++g) {
                const float* w = values.data() + r * K + g * 64;
                float amax     = 0.0F;
                for (int i = 0; i < 64; ++i) { amax = std::max(amax, std::fabs(w[i])); }
                std::uint16_t best_word = 0;
                double best_error       = INFINITY;
                int codes[64]           = {};
                for (int sign = -1; sign <= 1; sign += 2) {
                    for (int f = 0; f <= 14; ++f) {
                        const std::uint16_t word = qw::f32_to_f16(static_cast<float>(sign) * amax * (0.30F + 0.05F * f));
                        const float s            = qw::f16_to_f32(word);
                        if (s == 0.0F || !std::isfinite(s)) { continue; }
                        double error = 0.0;
                        for (int i = 0; i < 64; ++i) {
                            const double c = std::clamp(std::nearbyint(static_cast<double>(w[i]) / s), -2.0, 1.0);
                            error += (w[i] - c * s) * (w[i] - c * s);
                        }
                        if (error < best_error) {
                            best_error = error;
                            best_word  = word;
                        }
                    }
                }
                float s = qw::f16_to_f32(best_word);
                double ww = 0.0, wr = 0.0;
                for (int i = 0; i < 64; ++i) {
                    codes[i] = s == 0.0F ? 0 : static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(w[i]) / s), -2.0, 1.0));
                    ww += static_cast<double>(w[i]) * w[i];
                    wr += static_cast<double>(w[i]) * codes[i] * s;
                }
                if (wr > 0.0) { best_word = qw::f32_to_f16(static_cast<float>(s * std::sqrt(ww / wr))); }
                p.scales[r * Groups + g] = best_word;
                for (int i = 0; i < 64; ++i) {
                    std::uint8_t& byte = p.codes[r * (K / 4) + g * 16 + i / 4];
                    byte = static_cast<std::uint8_t>(byte | ((codes[i] & 3) << (2 * (i % 4))));
                }
            }
        }
    });
    return p;
}

// q4_g64_fp16 (max-abs scales) and q8_g32_fp16 (max-abs scales).
Packed pack_grouped(const std::vector<float>& values, std::int32_t rows, int bits) {
    const int group = bits == 4 ? 64 : 32, qmax = bits == 4 ? 7 : 127, groups = K / group;
    Packed p{std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * K * bits / 8),
             std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * groups)};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            for (int g = 0; g < groups; ++g) {
                const float* w = values.data() + r * K + g * group;
                float amax     = 0.0F;
                for (int i = 0; i < group; ++i) { amax = std::max(amax, std::fabs(w[i])); }
                const std::uint16_t word = qw::f32_to_f16(amax / static_cast<float>(qmax));
                const float s            = qw::f16_to_f32(word);
                const float reciprocal   = s > 0.0F ? 1.0F / s : 0.0F;
                p.scales[r * groups + g] = word;
                for (int i = 0; i < group; ++i) {
                    const int c = static_cast<int>(std::clamp(std::nearbyint(w[i] * reciprocal), -static_cast<float>(qmax) - (bits == 4 ? 1.0F : 0.0F),
                                                              static_cast<float>(qmax)));
                    const std::size_t at = r * K + g * group + i;
                    if (bits == 4) {
                        p.codes[at / 2] = static_cast<std::uint8_t>(p.codes[at / 2] | ((c & 0xF) << (4 * (at % 2))));
                    } else {
                        p.codes[at] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c));
                    }
                }
            }
        }
    });
    return p;
}

double q2_code(const Packed& p, std::size_t r, int k) {
    const int u = (p.codes[r * (K / 4) + k / 4] >> (2 * (k % 4))) & 3;
    return u >= 2 ? u - 4 : u;
}

// The represented value of an exact head's weight.
double exact_weight(const Packed& p, int bits, std::size_t r, int k) {
    if (bits == 4) {
        const std::size_t at = r * K + k;
        const int u          = (p.codes[at / 2] >> (4 * (at % 2))) & 0xF;
        return (u >= 8 ? u - 16 : u) * static_cast<double>(qw::f16_to_f32(p.scales[r * (K / 64) + k / 64]));
    }
    return static_cast<std::int8_t>(p.codes[r * K + k]) * static_cast<double>(qw::f16_to_f32(p.scales[r * (K / 32) + k / 32]));
}

struct DeviceMatrix {
    void* codes  = nullptr;
    void* scales = nullptr;
    DeviceMatrix(const Packed& p) {
        cuda(cudaMalloc(&codes, p.codes.size()), "cudaMalloc");
        cuda(cudaMalloc(&scales, p.scales.size() * 2), "cudaMalloc");
        cuda(cudaMemcpy(codes, p.codes.data(), p.codes.size(), cudaMemcpyHostToDevice), "copy");
        cuda(cudaMemcpy(scales, p.scales.data(), p.scales.size() * 2, cudaMemcpyHostToDevice), "copy");
    }
    ~DeviceMatrix() {
        cudaFree(codes);
        cudaFree(scales);
    }
    DeviceMatrix(const DeviceMatrix&)            = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;
};

// BF16 rows [rows, K] as a weight.
Weight bf16_weight(const std::uint16_t* data, std::int32_t rows) {
    Weight w;
    w.qtype    = QType::BF16;
    w.layout   = QuantLayout::Contiguous;
    w.ndim     = 2;
    w.shape[0] = w.padded_shape[0] = w.n = rows;
    w.shape[1] = w.padded_shape[1] = w.k = K;
    w.qdata    = data;
    return w;
}

Weight row_split(QType qtype, std::int32_t rows, const DeviceMatrix& m) {
    Weight w;
    w.qtype           = qtype;
    w.layout          = QuantLayout::RowSplit;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = K;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = K;
    w.n               = rows;
    w.k               = K;
    w.group_size      = qtype == QType::Q8_G32_FP16 ? 32 : 64;
    w.group           = static_cast<std::int32_t>(w.group_size);
    w.qdata           = m.codes;
    w.scales          = m.scales;
    return w;
}

template <class T> struct DeviceArray {
    T* p = nullptr;
    std::size_t n = 0;
    explicit DeviceArray(std::size_t count) : n(count) { cuda(cudaMalloc(&p, std::max<std::size_t>(1, count) * sizeof(T)), "cudaMalloc"); }
    DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    }
    ~DeviceArray() { cudaFree(p); }
    DeviceArray(const DeviceArray&)            = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    std::vector<T> host() const {
        std::vector<T> out(n);
        cuda(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
        return out;
    }
};

// BF16 rows [n, K] packed to bf16_p12.
struct P12Matrix {
    std::unique_ptr<DeviceArray<std::uint8_t>> planes;
    Weight weight;
    P12Matrix() = default;
    P12Matrix(const std::uint16_t* rows, std::int32_t n) {
        DeviceArray<std::uint8_t> scratch(infernix::ops::bf16_p12_pack_scratch_bytes(n));
        DeviceArray<std::uint32_t> count(std::size_t{1});
        infernix::ops::bf16_p12_count(rows, n, K, scratch.p, count.p, nullptr);
        cuda(cudaDeviceSynchronize(), "bf16_p12_count");
        const auto escapes  = count.host().front();
        const auto geometry = infernix::bf16_p12_geometry(n, K, escapes);
        planes              = std::make_unique<DeviceArray<std::uint8_t>>(geometry.bytes + 256);
        auto* base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(planes->p) + 255) / 256 * 256);
        infernix::ops::bf16_p12_pack(rows, n, K, escapes, scratch.p, base, nullptr);
        cuda(cudaDeviceSynchronize(), "bf16_p12_pack");
        infernix::WeightParent parent;
        parent.geometry = geometry;
        parent.data = parent.device = reinterpret_cast<const std::byte*>(base);
        weight = infernix::native_weight(infernix::WeightView{{static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(K)},
                                                              {{&parent, 0, static_cast<std::uint64_t>(n) * K}}});
    }
};

// ---- Columns: structured hidden states. Column t boosts five rows (the first by 6..18 logits, the others
// up to 4 below it: near ties) over a background whose logits spread about 1.5, with two outlier hidden
// dimensions (their int8 groups quantize the rest coarsely); flat columns (`flat`) boost the first by 1..4
// only.
std::vector<std::uint16_t> make_columns(const std::vector<float>& head, std::int32_t rows, std::int32_t columns,
                                        std::uint64_t seed, bool flat) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(K) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::uint64_t state = qw::mix64(seed + 7919ULL * t);
        std::vector<float> x(K);
        for (auto& v : x) { v = 1.5F * normal(state); }
        x[17] += 15.0F;
        x[1999] -= 12.0F;
        state            = qw::mix64(state);
        const float top  = flat ? 1.0F + 3.0F * static_cast<float>((state >> 11) * 0x1.0p-53)
                                : 6.0F + 12.0F * static_cast<float>((state >> 11) * 0x1.0p-53);
        for (int j = 0; j < 5; ++j) {
            state                = qw::mix64(state);
            const std::size_t r  = state % static_cast<std::uint64_t>(rows);
            state                = qw::mix64(state);
            const float boost    = j == 0 ? top : top - 4.0F * static_cast<float>((state >> 11) * 0x1.0p-53);
            double norm          = 0.0;
            for (int k = 0; k < K; ++k) { norm += static_cast<double>(head[r * K + k]) * head[r * K + k]; }
            for (int k = 0; k < K; ++k) { x[k] += static_cast<float>(boost * head[r * K + k] / norm); }
        }
        for (int k = 0; k < K; ++k) { bits[static_cast<std::size_t>(t) * K + k] = bf16_bits(x[k]); }
    }
    return bits;
}

// The column's int8 copy as the contract defines it: per 64-group m = max|x|, q = rint(x * fl32(127 / m))
// clamped to [-127, 127], scale fl32(m / 127).
struct ColumnCopy {
    std::vector<int> q;
    std::vector<double> scale;
};

ColumnCopy column_copy(const std::uint16_t* x) {
    ColumnCopy c{std::vector<int>(K), std::vector<double>(Groups)};
    for (int g = 0; g < Groups; ++g) {
        float amax = 0.0F;
        for (int i = 0; i < 64; ++i) { amax = std::max(amax, std::fabs(qw::bf16_to_f32(x[g * 64 + i]))); }
        const float inverse = amax > 0.0F ? 127.0F / amax : 0.0F;
        for (int i = 0; i < 64; ++i) {
            const float product = qw::bf16_to_f32(x[g * 64 + i]) * inverse;
            c.q[g * 64 + i]     = std::clamp(static_cast<int>(std::nearbyint(product)), -127, 127);
        }
        c.scale[g] = static_cast<double>(amax / 127.0F);
    }
    return c;
}

// The screen score's FP64 value and the magnitude its FP32 bound scales with.
std::pair<double, double> screen_score(const Packed& screen, std::size_t r, const ColumnCopy& c) {
    double sum = 0.0, magnitude = 0.0;
    for (int g = 0; g < Groups; ++g) {
        long dot = 0;
        for (int i = 0; i < 64; ++i) { dot += static_cast<long>(q2_code(screen, r, g * 64 + i)) * c.q[g * 64 + i]; }
        const double term = static_cast<double>(qw::f16_to_f32(screen.scales[r * Groups + g])) * c.scale[g] * static_cast<double>(dot);
        sum += term;
        magnitude += std::fabs(term);
    }
    return {sum, magnitude};
}

double screen_bound(double magnitude) { return magnitude * 64.0 * std::ldexp(1.0, -24) + 1e-30; }

// One column's FP64 screen scores over every row, each with its FP32 accumulation bound.
struct ColumnScreen {
    std::vector<double> score, bound;
};

ColumnScreen column_screen(const Packed& screen, std::int32_t rows, const std::uint16_t* x) {
    const ColumnCopy copy = column_copy(x);
    ColumnScreen c{std::vector<double>(static_cast<std::size_t>(rows)), std::vector<double>(static_cast<std::size_t>(rows))};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto [score, magnitude] = screen_score(screen, r, copy);
            c.score[r]                    = score;
            c.bound[r]                    = screen_bound(magnitude);
        }
    });
    return c;
}

// Whether the selection policy (include/infernix/ops/screened_head.h) alone keeps `row` out of a column's
// P_t, judged on the FP64 screen scores with every comparison clear of both rows' FP32 bounds: at least 8
// rows of its half of its CTA (the screen's grid takes 16-row items round-robin) clearly above it, a score clearly more
// than the margin below the column's best, or at least `rescored` rows clearly above it that are clearly
// candidates within the margin. An exact top row missing from the Op's ranks that none of these explains
// is a selection or rescore fault.
bool selection_excludes(const ColumnScreen& c, int row, int grid, const infernix::ops::ScreenedHeadPolicy& policy) {
    constexpr int kListLength = 8, kItemRows = 16;
    const int rows   = static_cast<int>(c.score.size());
    const auto above = [&](int o, int r) { return c.score[o] - c.bound[o] > c.score[r] + c.bound[r]; };
    const auto cta_rows_above = [&](int r, bool clearly) {
        int count = 0;
        for (int item = (r / kItemRows) % grid; item * kItemRows < rows; item += grid) {
            for (int o = item * kItemRows; o < std::min(rows, (item + 1) * kItemRows); ++o) {
                if (o != r && o % 16 / 8 == r % 16 / 8 && (clearly ? above(o, r) : !above(r, o))) { ++count; }
            }
        }
        return count;
    };
    if (cta_rows_above(row, true) >= kListLength) { return true; }
    double best_low = -INFINITY, best_high = -INFINITY;
    for (int o = 0; o < rows; ++o) {
        best_low  = std::max(best_low, c.score[o] - c.bound[o]);
        best_high = std::max(best_high, c.score[o] + c.bound[o]);
    }
    if (c.score[row] + c.bound[row] < best_low - policy.margin) { return true; }
    int capped = 0;
    for (int o = 0; o < rows && capped < policy.rescored; ++o) {
        if (o != row && above(o, row) && c.score[o] - c.bound[o] >= best_high - policy.margin &&
            cta_rows_above(o, false) < kListLength) {
            ++capped;
        }
    }
    return capped >= policy.rescored;
}

// Rows of column t ordered by (BF16 logit desc, row asc) among [0, valid): the first n.
std::vector<int> top_rows(const std::vector<float>& logits, std::size_t rows, std::int32_t t, int valid, int n) {
    std::vector<int> index(static_cast<std::size_t>(valid));
    std::iota(index.begin(), index.end(), 0);
    const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
    std::partial_sort(index.begin(), index.begin() + n, index.end(), [&](int a, int b) {
        const float va = bf16_round(column[a]), vb = bf16_round(column[b]);
        return va > vb || (va == vb && a < b);
    });
    index.resize(static_cast<std::size_t>(n));
    return index;
}

double log_normalizer(const std::vector<float>& logits, std::size_t rows, std::int32_t t, int valid) {
    const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
    double peak = -INFINITY;
    for (int r = 0; r < valid; ++r) { peak = std::max(peak, static_cast<double>(bf16_round(column[r]))); }
    double sum = 0.0;
    for (int r = 0; r < valid; ++r) { sum += std::exp(static_cast<double>(bf16_round(column[r])) - peak); }
    return peak + std::log(sum);
}

// A quantized head's FP32 logits [rows, T] (projection_fp32).
std::vector<float> exact_logits(const Tensor& x, const Weight& quantized, std::int32_t rows) {
    DeviceArray<float> out(static_cast<std::size_t>(rows) * x.ne[1]);
    Tensor o(out.p, DType::FP32, {rows, x.ne[1]});
    infernix::ops::projection_fp32(x, quantized, o, nullptr);
    cuda(cudaDeviceSynchronize(), "projection_fp32");
    return out.host();
}

template <class F> double time_us(F&& f, int repeats = 20) {
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    f();
    cudaEventRecord(begin);
    for (int i = 0; i < repeats; ++i) { f(); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0;
    cudaEventElapsedTime(&ms, begin, end);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return ms * 1000.0 / repeats;
}

// ---- The logits form

struct LogitsHead {
    std::string label;
    std::int32_t rows = 0, valid = 0;
    std::vector<float> values; // the head's represented values (BF16, or the dequantized q8 rows)
    Packed screen;
    std::unique_ptr<DeviceMatrix> screen_device;
    Weight screen_weight;
    // Exactly one of: BF16 rows, or a q8 matrix.
    std::unique_ptr<DeviceArray<std::uint16_t>> bf16_rows;
    Tensor bf16_tensor;
    Packed q8;
    std::unique_ptr<DeviceMatrix> q8_device;
    Weight q8_weight;
    P12Matrix gemv; // the BF16 rows packed, at kScreenedGemvHidden alone

    // The exact head's FP32 logits: projection_fp32's, or at kScreenedGemvHidden ops::linear's.
    void exact_into(const Tensor& x, Tensor& logits) const {
        if (gemv.planes) {
            infernix::ops::linear(x, gemv.weight, logits, nullptr);
        } else if (bf16_rows) {
            const Tensor* heads[] = {&bf16_tensor};
            infernix::ops::projection_fp32(x, heads, logits, nullptr);
        } else {
            infernix::ops::projection_fp32(x, q8_weight, logits, nullptr);
        }
    }
    std::vector<float> exact(const Tensor& x) const {
        DeviceArray<float> out(static_cast<std::size_t>(rows) * x.ne[1]);
        Tensor logits(out.p, DType::FP32, {rows, x.ne[1]});
        exact_into(x, logits);
        cuda(cudaDeviceSynchronize(), "the exact head");
        return out.host();
    }
};

std::vector<float> run_logits(const LogitsHead& head, const Tensor& x, const infernix::ops::ScreenedHeadPolicy& policy,
                              WorkspaceArena& work, cudaStream_t stream = nullptr) {
    DeviceArray<float> out(static_cast<std::size_t>(head.rows) * x.ne[1]);
    Tensor logits(out.p, DType::FP32, {head.rows, x.ne[1]});
    infernix::ops::screened_head_logits(x, head.bf16_rows ? head.bf16_tensor : Tensor{}, head.bf16_rows ? Weight{} : head.q8_weight,
                                        head.screen_weight, head.valid, policy, logits, work, stream);
    cuda(cudaStreamSynchronize(stream), "screened_head_logits");
    return out.host();
}

// An adapter's addend to every logit (`terms`). A listed row holds the exact head's logit plus its term, any other row its screen score plus its own, and the best
// row by exact logits is found: also one that only its term lifts, which the screen alone would never list.
void check_terms(const LogitsHead& head, const std::vector<std::uint16_t>& xbits, std::int32_t T, const infernix::ops::ScreenedHeadPolicy& policy, WorkspaceArena& work) {
    DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
    const Tensor x(dx.p, DType::BF16, {K, T});
    const auto plain = run_logits(head, x, policy, work), exact = head.exact(x);
    const std::size_t R = static_cast<std::size_t>(head.rows);
    std::mt19937 rng(static_cast<unsigned>(R) + T);
    std::normal_distribution<float> normal(0.0F, 1.5F);
    std::vector<float> addend(R * T);
    for (float& v : addend) { v = normal(rng); }
    for (const bool lift : {false, true}) {
        if (lift) {
            for (std::int32_t t = 0; t < T; ++t) { addend[t * R + (7919U * (t + 1)) % head.valid] = 90.0F; }
        }
        DeviceArray<float> da(addend), out(R * T);
        const Tensor terms(da.p, DType::FP32, {head.rows, T});
        Tensor logits(out.p, DType::FP32, {head.rows, T});
        infernix::ops::screened_head_logits(x, head.bf16_rows ? head.bf16_tensor : Tensor{}, head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid, policy, logits,
                                            work, nullptr, nullptr, &terms);
        cuda(cudaDeviceSynchronize(), "screened_head_logits with terms");
        const auto got = out.host();
        std::vector<float> want(R * T);
        for (std::size_t i = 0; i < want.size(); ++i) { want[i] = exact[i] + addend[i]; }
        long unexplained = 0, missed = 0;
        for (std::int32_t t = 0; t < T; ++t) {
            long listed = 0;
            for (std::size_t i = t * R; i < (t + 1) * R; ++i) {
                const float scored = plain[i] + addend[i];
                const bool own     = std::memcmp(&got[i], &want[i], 4) == 0;
                listed += own;
                // A row that the call without terms listed shows no screen score here: at most `rescored` a column.
                unexplained += !own && std::memcmp(&got[i], &scored, 4) != 0;
            }
            const std::int32_t best = top_rows(want, R, t, head.valid, 1)[0], found = top_rows(got, R, t, head.valid, 1)[0];
            missed += best != found || std::memcmp(&got[t * R + best], &want[t * R + best], 4) != 0;
            check(listed >= 1 && (!lift || best == static_cast<std::int32_t>((7919U * (t + 1)) % head.valid)), head.label + ": the terms' listed rows are the exact logits plus theirs");
        }
        check(unexplained <= static_cast<long>(policy.rescored) * T, head.label + ": every row takes its term (" + std::to_string(unexplained) + " do not)");
        check(missed <= (lift ? 0 : 1), head.label + ": the adapted argmax is the full head's (" + std::to_string(missed) + " of " + std::to_string(T) + " columns differ)");
    }
}

// Checks one call of the logits form on columns `columns` (all columns' argmax; the selection and every
// row's screen bound on `full` columns, sampled rows elsewhere).
void check_logits_call(const LogitsHead& head, const std::vector<std::uint16_t>& xbits, std::int32_t T,
                       const infernix::ops::ScreenedHeadPolicy& policy, WorkspaceArena& work, const std::string& tag,
                       const std::vector<std::int32_t>& full, int& argmax_differs) {
    DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
    const Tensor x(dx.p, DType::BF16, {K, T});
    const auto got   = run_logits(head, x, policy, work);
    const auto exact = head.exact(x);
    const std::size_t R = static_cast<std::size_t>(head.rows);
    long outside = 0, missed = 0, extra = 0;
    double worst = 0.0;
    for (std::int32_t t = 0; t < T; ++t) {
        const ColumnCopy copy = column_copy(xbits.data() + static_cast<std::size_t>(t) * K);
        const float* g        = got.data() + t * R;
        const float* e        = exact.data() + t * R;
        // The argmax over the public rows of the BF16 logits, as the Program's acceptance reads them.
        const auto got_top   = top_rows(got, R, t, head.valid, 1);
        const auto exact_top = top_rows(exact, R, t, head.valid, 1);
        if (got_top[0] != exact_top[0]) { ++argmax_differs; }
        // Rescored rows carry the exact bits; count them. A screen score can equal the exact FP32 bits by
        // coincidence (about one row in a million at the screen's error, so a few per 16-column call
        // over 248K rows): an exact-bits row that is also its FP64 screen score within the FP32 bound
        // is not counted.
        long rescored = 0, coincident = 0;
        for (std::size_t r = 0; r < R; ++r) {
            if (std::memcmp(g + r, e + r, 4) != 0) { continue; }
            const auto [reference, magnitude] = screen_score(head.screen, r, copy);
            const bool screen = std::fabs(static_cast<double>(g[r]) - reference) <= screen_bound(magnitude);
            rescored += screen ? 0 : 1;
            coincident += screen ? 1 : 0;
        }
        if (coincident != 0) {
            std::cout << tag << " column " << t << ": " << coincident
                      << " screen score(s) equal to the exact bits by coincidence\n";
        }
        check(rescored <= policy.rescored, tag + ": more rows rescored than the policy allows (" + std::to_string(rescored) +
                                               " in column " + std::to_string(t) + ")");
        const bool whole = std::find(full.begin(), full.end(), t) != full.end();
        if (whole) {
            // Every row's FP64 screen score: the selection the policy defines, up to rows within the FP32
            // error of its boundaries (the margin below the best score, and the cap). The per-CTA candidate
            // lists (the policy's comment) drop a row only below 8 better rows of its half of its CTA; the fixture's
            // near-best rows are random rows, so that case does not arise here.
            std::vector<std::pair<double, double>> scores(R);
            parallel_for(R, [&](std::size_t begin, std::size_t end) {
                for (std::size_t r = begin; r < end; ++r) { scores[r] = screen_score(head.screen, r, copy); }
            });
            std::vector<int> ranked(static_cast<std::size_t>(head.valid));
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                return scores[a].first > scores[b].first || (scores[a].first == scores[b].first && a < b);
            });
            const double best      = scores[ranked[0]].first;
            const double tolerance = 1e-3 * std::max(1.0, std::fabs(best));
            const double floor     = best - policy.margin;
            const auto cap         = static_cast<std::size_t>(policy.rescored);
            const std::size_t within = static_cast<std::size_t>(
                std::count_if(ranked.begin(), ranked.end(), [&](int r) { return scores[r].first >= floor; }));
            // With more rows within the margin than the cap, the cap's best: its boundary score.
            const double cap_score = within > cap ? scores[ranked[cap - 1]].first : -INFINITY;
            const double next_score = within > cap ? scores[ranked[cap]].first : -INFINITY;
            for (std::size_t i = 0; i < ranked.size(); ++i) {
                const int r           = ranked[i];
                const double s        = scores[r].first;
                const bool exact_bits = std::memcmp(g + r, e + r, 4) == 0;
                const bool inside     = s >= floor + tolerance && (within <= cap || s >= next_score + tolerance);
                const bool out        = s < floor - tolerance || (within > cap && s <= cap_score - tolerance);
                if (inside && !exact_bits) { ++missed; }
                if (out && exact_bits) { ++extra; }
                if (!out) { continue; }
                const double error = std::fabs(static_cast<double>(g[r]) - s);
                worst              = std::max(worst, error / screen_bound(scores[r].second));
                outside += !(error <= screen_bound(scores[r].second));
            }
        } else {
            for (std::size_t r = 0; r < R; r += 977) {
                if (std::memcmp(g + r, e + r, 4) == 0) { continue; }
                const auto [reference, magnitude] = screen_score(head.screen, r, copy);
                const double error = std::fabs(static_cast<double>(g[r]) - reference);
                worst = std::max(worst, error / screen_bound(magnitude));
                outside += !(error <= screen_bound(magnitude));
            }
        }
    }
    std::cout << tag << ": screen scores worst " << worst << " of the bound, " << outside << " outside; " << missed
              << " rows within the margin not rescored, " << extra << " outside it rescored\n";
    check(outside == 0, tag + ": screen scores within the FP32 bound");
    check(missed == 0, tag + ": every row within the margin is rescored with the exact bits");
    check(extra == 0, tag + ": no row clearly outside the margin is rescored");
}

// The rows form (screened_head_rows) on `columns` with at least `ranks` rows a column: its counts and padding, every
// listed row's logit against the FP64 dot of the head's represented values, and the selection against every row's
// FP64 screen score (the rows the margin or the ranks keep, up to rows within the FP32 error of the cut).
void check_rows_call(const LogitsHead& head, const std::vector<std::uint16_t>& xbits, std::int32_t T, std::int32_t ranks,
                     const infernix::ops::ScreenedHeadPolicy& policy, WorkspaceArena& work, const std::string& tag) {
    const std::int32_t cap = policy.rescored;
    DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
    const Tensor x(dx.p, DType::BF16, {K, T});
    DeviceArray<std::int32_t> drows(static_cast<std::size_t>(cap) * T), dcounts(static_cast<std::size_t>(T));
    DeviceArray<float> dlogits(static_cast<std::size_t>(cap) * T);
    Tensor rows(drows.p, DType::I32, {cap, T}), logits(dlogits.p, DType::FP32, {cap, T}), counts(dcounts.p, DType::I32, {T});
    infernix::ops::screened_head_rows(x, head.bf16_rows ? head.bf16_tensor : Tensor{}, head.bf16_rows ? Weight{} : head.q8_weight,
                                      head.screen_weight, head.valid, ranks, policy, rows, logits, counts, work, nullptr);
    cuda(cudaStreamSynchronize(nullptr), "screened_head_rows");
    const auto got_rows = drows.host();
    const auto got      = dlogits.host();
    const auto got_n    = dcounts.host();
    // Without logits (and without a head) the call lists the same rows.
    DeviceArray<std::int32_t> lrows(static_cast<std::size_t>(cap) * T), lcounts(static_cast<std::size_t>(T));
    Tensor only_rows(lrows.p, DType::I32, {cap, T}), only_counts(lcounts.p, DType::I32, {T}), no_logits;
    infernix::ops::screened_head_rows(x, Tensor{}, Weight{}, head.screen_weight, head.valid, ranks, policy, only_rows,
                                      no_logits, only_counts, work, nullptr);
    cuda(cudaStreamSynchronize(nullptr), "screened_head_rows without logits");
    check(lrows.host() == got_rows && lcounts.host() == got_n, tag + ": the list without logits is the same rows");
    long bad_logits = 0, missed = 0, extra = 0, bad_shape = 0;
    for (std::int32_t t = 0; t < T; ++t) {
        const std::uint16_t* xt = xbits.data() + static_cast<std::size_t>(t) * K;
        const int n             = got_n[static_cast<std::size_t>(t)];
        const std::int32_t* r   = got_rows.data() + static_cast<std::size_t>(t) * cap;
        const float* l          = got.data() + static_cast<std::size_t>(t) * cap;
        if (n < ranks || n > cap) {
            ++bad_shape;
            continue;
        }
        std::vector<char> listed(static_cast<std::size_t>(head.rows), 0);
        for (int i = 0; i < cap; ++i) {
            const int row = r[i];
            if (row < 0 || row >= head.valid || (i < n && listed[static_cast<std::size_t>(row)] != 0) ||
                (i >= n && (row != r[0] || std::memcmp(l + i, l, 4) != 0))) {
                ++bad_shape;
                continue;
            }
            if (i < n) { listed[static_cast<std::size_t>(row)] = 1; }
            double dot = 0.0, magnitude = 0.0;
            for (int k = 0; k < K; ++k) {
                const double term = static_cast<double>(head.values[static_cast<std::size_t>(row) * K + k]) *
                                    static_cast<double>(qw::bf16_to_f32(xt[k]));
                dot += term;
                magnitude += std::fabs(term);
            }
            bad_logits += std::fabs(static_cast<double>(l[i]) - dot) <= magnitude * 64.0 * std::ldexp(1.0, -24) + 1e-30 ? 0 : 1;
        }
        const ColumnCopy copy = column_copy(xt);
        std::vector<double> scores(static_cast<std::size_t>(head.valid));
        parallel_for(scores.size(), [&](std::size_t begin, std::size_t end) {
            for (std::size_t q = begin; q < end; ++q) { scores[q] = screen_score(head.screen, q, copy).first; }
        });
        std::vector<int> ranked(scores.size());
        std::iota(ranked.begin(), ranked.end(), 0);
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); });
        const double best      = scores[ranked[0]];
        const double tolerance = 1e-3 * std::max(1.0, std::fabs(best));
        const auto within      = static_cast<std::int32_t>(
            std::count_if(ranked.begin(), ranked.end(), [&](int q) { return scores[q] >= best - policy.margin; }));
        const std::int32_t target = std::min(std::max(within, ranks), cap);
        // Kept: the target best rows (their cut score); dropped: rows below it.
        const double cut  = scores[ranked[static_cast<std::size_t>(target - 1)]];
        const double next = scores[ranked[static_cast<std::size_t>(target)]];
        for (const int q : ranked) {
            const bool keep = listed[static_cast<std::size_t>(q)] != 0;
            if (scores[q] >= next + tolerance && !keep) { ++missed; }
            if (scores[q] <= cut - tolerance && keep) { ++extra; }
        }
    }
    std::cout << tag << ": " << bad_shape << " bad entries, " << bad_logits << " logits off the FP64 bound, " << missed
              << " rows above the cut not listed, " << extra << " below it listed\n";
    check(bad_shape == 0, tag + ": counts in [ranks, cap], distinct valid rows, padding repeats the first entry");
    check(bad_logits == 0, tag + ": every listed row's logit within the FP32 bound of its FP64 dot");
    check(missed == 0 && extra == 0, tag + ": the listed rows are the margin's or the ranks' best screen scores");
}

void logits_case(LogitsHead& head, std::uint64_t seed) {
    const std::size_t bytes = std::max(
        infernix::ops::screened_head_workspace_bytes(head.rows, infernix::ops::kScreenedHeadMaxColumns),
        infernix::ops::screened_head_workspace_bytes(head.rows, infernix::ops::kScreenedHeadMaxColumns, {.margin = 5.0F, .rescored = 128}));
    WorkspaceArena work(bytes);
    const infernix::ops::ScreenedHeadPolicy policy{};
    const auto columns = make_columns(head.values, head.rows, 16, seed, false);
    const auto flat    = make_columns(head.values, head.rows, 16, seed + 1, true);
    int differs = 0, flat_differs = 0;
    for (const std::int32_t T : {1, 5, 8, 9, 16}) {
        check_logits_call(head, columns, T, policy, work, head.label + " T=" + std::to_string(T),
                          T >= 8 ? std::vector<std::int32_t>{0, T - 1} : std::vector<std::int32_t>{0}, differs);
    }
    check_logits_call(head, flat, 16, policy, work, head.label + " flat T=16", {0}, flat_differs);
    for (const std::int32_t T : {1, 7, 16}) { check_terms(head, columns, T, policy, work); }
    // The rows form at the DSpine2 drafter's pass-1 policy (64 ranks of at most 128 rows) and at one rank.
    const infernix::ops::ScreenedHeadPolicy pass_one{.margin = 5.0F, .rescored = 128};
    check_rows_call(head, columns, 7, 64, pass_one, work, head.label + " rows ranks=64 T=7");
    check_rows_call(head, flat, 16, 64, pass_one, work, head.label + " rows ranks=64 flat T=16");
    check_rows_call(head, columns, 5, 1, policy, work, head.label + " rows ranks=1 T=5");
    std::cout << head.label << ": argmax differs from the full head in " << differs << " of 39 structured columns, "
              << flat_differs << " of 16 flat ones\n";
    // A miss needs the exact best row's screen score more than the margin below another's, or below the
    // 64 best: on this fixture at most one column in 39 (the realistic rate comes from the real-artifact
    // check, infernix_qwen4_forward_real_test --screened-heads).
    check(differs <= 1, head.label + ": the screened argmax equals the full head's on the structured columns");

    // Column invariance, repeat determinism and graph replay, on the 16-column call.
    DeviceArray<std::uint16_t> dx(columns);
    const Tensor x16(dx.p, DType::BF16, {K, 16});
    const Tensor x1(dx.p, DType::BF16, {K, 1});
    const auto wide   = run_logits(head, x16, policy, work);
    const auto single = run_logits(head, x1, policy, work);
    check(std::memcmp(wide.data(), single.data(), sizeof(float) * head.rows) == 0,
          head.label + ": a column's logits do not depend on the call's width");
    check(run_logits(head, x16, policy, work) == wide, head.label + ": a repeated call gives the same bits");
    {
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * 16);
        Tensor logits(out.p, DType::FP32, {head.rows, 16});
        cudaGraph_t graph       = nullptr;
        cudaGraphExec_t replay  = nullptr;
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        infernix::ops::screened_head_logits(x16, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                            head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid, policy,
                                            logits, work, stream);
        cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda(cudaGraphInstantiate(&replay, graph, 0), "instantiate");
        for (int i = 0; i < 2; ++i) {
            cuda(cudaMemsetAsync(out.p, 0, out.n * sizeof(float), stream), "clear");
            cuda(cudaGraphLaunch(replay, stream), "replay");
            cuda(cudaStreamSynchronize(stream), "replay sync");
            check(out.host() == wide, head.label + ": CUDA Graph replay gives the eager bits");
        }
        cudaGraphExecDestroy(replay);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    }
    // A margin admitting every row: the `rescored` best screen scores (the radix path), still exact.
    {
        const infernix::ops::ScreenedHeadPolicy wide_margin{.margin = 1000.0F, .rescored = 64};
        int unused = 0;
        check_logits_call(head, columns, 4, wide_margin, work, head.label + " margin 1000 T=4", {0, 3}, unused);
        const auto got   = run_logits(head, Tensor(dx.p, DType::BF16, {K, 1}), wide_margin, work);
        const auto exact = head.exact(Tensor(dx.p, DType::BF16, {K, 1}));
        long rescored = 0;
        for (std::int32_t r = 0; r < head.valid; ++r) { rescored += std::memcmp(&got[r], &exact[r], 4) == 0; }
        check(rescored == 64, head.label + ": a wide margin rescores exactly `rescored` rows");
    }
    // Informational: the 1- and 8-column calls against the exact head.
    for (const std::int32_t T : {1, 8}) {
        const Tensor x(dx.p, DType::BF16, {K, T});
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * T);
        Tensor logits(out.p, DType::FP32, {head.rows, T});
        const double screened = time_us([&] {
            infernix::ops::screened_head_logits(x, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                                head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid,
                                                policy, logits, work, nullptr);
        });
        const double exact = time_us([&] { head.exact_into(x, logits); });
        std::cout << head.label << " T=" << T << ": screened " << screened << " us, exact head " << exact << " us\n";
    }
}

// ---- The top form (the proposal head)

// screened_head_candidates on sixteen columns: sixteen rows a column with the exact head's own bits, in their order, mapped by `ids` (empty: the
// rows themselves); an exact row left out is one the selection excludes. `exact` holds the head's logits [rows, 16], oracle(t) column t's screen.
void check_candidates(const std::string& label, const Weight& head, const Weight& screen, std::int32_t rows,
                      const std::vector<std::uint16_t>& xbits, const std::vector<float>& exact, const std::vector<std::int32_t>& ids, int grid,
                      const std::function<const ColumnScreen&(std::int32_t)>& oracle, WorkspaceArena& work) {
    constexpr std::int32_t kIds = 248320;
    DeviceArray<std::uint16_t> dx(xbits);
    std::unique_ptr<DeviceArray<std::int32_t>> map;
    if (!ids.empty()) { map = std::make_unique<DeviceArray<std::int32_t>>(ids); }
    const Tensor row_ids = map ? Tensor(map->p, DType::I32, {rows}) : Tensor{};
    std::vector<std::int32_t> row_of(kIds, -1);
    for (std::int32_t r = 0; r < rows; ++r) { row_of[ids.empty() ? r : ids[r]] = r; }
    const infernix::ops::ScreenedHeadPolicy policy{};
    for (const auto& p : {policy, infernix::ops::ScreenedHeadPolicy{.margin = 1000.0F, .rescored = 64}}) {
        std::vector<std::int32_t> first_ids;
        std::vector<float> first_scores;
        int unmapped = 0, bits = 0, unordered = 0, missing = 0, unexplained = 0, width_differs = 0;
        for (const std::int32_t T : {16, 9, 7, 1}) {
            DeviceArray<std::int32_t> out(static_cast<std::size_t>(16) * T);
            DeviceArray<float> score(static_cast<std::size_t>(16) * T);
            Tensor o(out.p, DType::I32, {16, T}), v(score.p, DType::FP32, {16, T});
            infernix::ops::screened_head_candidates(Tensor(dx.p, DType::BF16, {K, T}), head, screen, p, row_ids, o, v, work, nullptr);
            cuda(cudaDeviceSynchronize(), "screened_head_candidates");
            const auto got   = out.host();
            const auto value = score.host();
            if (T == 16) {
                first_ids    = got;
                first_scores = value;
            }
            width_differs += !std::equal(got.begin(), got.end(), first_ids.begin()) ||
                             std::memcmp(value.data(), first_scores.data(), value.size() * sizeof(float)) != 0;
        }
        for (std::int32_t t = 0; t < 16; ++t) {
            std::vector<int> listed;
            for (int j = 0; j < 16; ++j) {
                const int id = first_ids[t * 16 + j], row = id >= 0 && id < kIds ? row_of[id] : -1;
                listed.push_back(row);
                if (row < 0) {
                    ++unmapped;
                    continue;
                }
                const float e = exact[static_cast<std::size_t>(t) * rows + row], g = first_scores[t * 16 + j];
                bits += std::memcmp(&e, &g, sizeof(float)) != 0;
                if (j > 0) {
                    const float before = first_scores[t * 16 + j - 1];
                    unordered += !(before > g || (before == g && listed[static_cast<std::size_t>(j) - 1] < row));
                }
            }
            std::vector<int> best(static_cast<std::size_t>(rows));
            std::iota(best.begin(), best.end(), 0);
            const auto* column = exact.data() + static_cast<std::size_t>(t) * rows;
            std::partial_sort(best.begin(), best.begin() + 16, best.end(), [&](int a, int b) {
                return column[a] > column[b] || (column[a] == column[b] && a < b);
            });
            for (int j = 0; j < 16; ++j) {
                if (std::find(listed.begin(), listed.end(), best[static_cast<std::size_t>(j)]) != listed.end()) { continue; }
                ++missing;
                unexplained += !selection_excludes(oracle(t), best[static_cast<std::size_t>(j)], grid, p);
            }
        }
        std::cout << label << ", margin " << p.margin << ": " << missing << " of 256 exact rows left out, " << unexplained
                  << " not explained\n";
        check(unmapped == 0 && bits == 0, label + ": rows of the head with its own bits (" + std::to_string(unmapped) + ", " +
                                              std::to_string(bits) + ")");
        check(unordered == 0, label + ": in the exact logits' order");
        check(unexplained == 0, label + ": the selection explains every exact row left out");
        check(width_differs == 0, label + ": a column does not depend on the call's width");
    }
}

void top_case(std::uint64_t seed) {
    constexpr std::int32_t R = 131072;
    const auto bits   = make_head(R, seed);
    std::vector<float> values(bits.size());
    parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) { values[i] = qw::bf16_to_f32(bits[i]); }
    });
    const Packed q4     = pack_grouped(values, R, 4);
    // The converter fits the proposal head and its screen from the same BF16 rows; the columns' boosts
    // follow the proposal head's represented rows.
    std::vector<float> dequantized(values.size());
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r) {
            for (int k = 0; k < K; ++k) { dequantized[r * K + k] = static_cast<float>(exact_weight(q4, 4, r, k)); }
        }
    });
    const Packed screen = pack_q2(values, R);
    const DeviceMatrix q4_device(q4), screen_device(screen);
    const Weight head = row_split(QType::Q4_G64_FP16, R, q4_device);
    const Weight copy = row_split(QType::Q2_G64_FP16, R, screen_device);
    std::vector<std::int32_t> ids(R);
    for (std::int32_t r = 0; r < R; ++r) { ids[r] = (r * 7919 + 13) % 248077; } // distinct (7919 is prime)
    DeviceArray<std::int32_t> row_ids(ids);
    const Tensor row_ids_tensor(row_ids.p, DType::I32, {R});
    WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(R, infernix::ops::kScreenedHeadMaxColumns));
    const infernix::ops::ScreenedHeadPolicy policy{};

    const auto run = [&](const Tensor& x, std::int32_t ranks, bool mapped, const infernix::ops::ScreenedHeadPolicy& p,
                         std::vector<std::int32_t>& rows_out, std::vector<float>& logprobs_out, std::vector<std::int32_t>& tokens_out) {
        const std::int32_t T = x.ne[1];
        DeviceArray<std::int32_t> rows(static_cast<std::size_t>(ranks) * T);
        // Nano writes a proposal immediately after its packed anchor.
        DeviceArray<std::int32_t> tokens(std::vector<std::int32_t>(T + 2, -71));
        DeviceArray<float> logprobs(static_cast<std::size_t>(ranks) * T);
        Tensor r(rows.p, DType::I32, {ranks, T}), l(logprobs.p, DType::FP32, {ranks, T});
        Tensor tk = mapped ? Tensor(tokens.p + 1, DType::I32, {T}) : Tensor{};
        infernix::ops::screened_head_top(x, head, copy, R, p, r, l, mapped ? row_ids_tensor : Tensor{}, tk, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_top");
        rows_out     = rows.host();
        logprobs_out = logprobs.host();
        const auto packed = tokens.host();
        check(packed.front() == -71 && packed.back() == -71, "screen clobbered adjacent draft slots");
        tokens_out.clear();
        if (mapped) { tokens_out.assign(packed.begin() + 1, packed.end() - 1); }
    };

    // The screen's grid (one CTA per SM, at most 256) and each fixture column's FP64 screen scores, once.
    int sms = 0;
    cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "SM count");
    const int grid = std::clamp(sms, 1, 256);
    std::vector<std::unique_ptr<ColumnScreen>> oracles(32);
    const auto oracle = [&](const std::vector<std::uint16_t>& xbits, int slot, std::int32_t t) -> const ColumnScreen& {
        auto& c = oracles[static_cast<std::size_t>(slot + t)];
        if (!c) { c = std::make_unique<ColumnScreen>(column_screen(screen, R, xbits.data() + static_cast<std::size_t>(t) * K)); }
        return *c;
    };

    // One call pair (four ranks, and one rank with tokens) over the first T columns. A rank that is not the
    // exact head's is a miss; the contract allows only misses the selection policy explains (the exact row
    // outside P_t), so `unexplained` must stay 0, and the counts of the others are reported.
    struct TopStats {
        int columns = 0, differs = 0, rank_differs = 0, unexplained = 0;
        double worst_difference = 0.0, worst_normalizer = 0.0;
    };
    const auto check_columns = [&](const std::vector<std::uint16_t>& xbits, int slot, std::int32_t T,
                                   const infernix::ops::ScreenedHeadPolicy& p) {
        TopStats stats;
        DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
        const Tensor x(dx.p, DType::BF16, {K, T});
        const auto exact = exact_logits(x, head, R);
        std::vector<std::int32_t> rows4, rows1, unused, tokens;
        std::vector<float> logprobs4, logprobs1;
        run(x, 4, false, p, rows4, logprobs4, unused);
        run(x, 1, true, p, rows1, logprobs1, tokens);
        for (std::int32_t t = 0; t < T; ++t) {
            const auto top = top_rows(exact, R, t, R, 4);
            ++stats.columns;
            stats.differs += rows1[t] != top[0] || tokens[t] != ids[top[0]];
            for (int j = 0; j < 4; ++j) { stats.rank_differs += rows4[t * 4 + j] != top[j]; }
            // Every exact top row the Op left out (of its four ranks, or its one) must be one P_t excludes.
            const auto returned = [&](int row, int ranks, const std::vector<std::int32_t>& out) {
                return std::find(out.begin() + t * ranks, out.begin() + (t + 1) * ranks, row) != out.begin() + (t + 1) * ranks;
            };
            for (int j = 0; j < 4; ++j) {
                const bool missing = !returned(top[j], 4, rows4) || (j == 0 && rows1[t] != top[0]);
                if (missing && !selection_excludes(oracle(xbits, slot, t), top[j], grid, p)) { ++stats.unexplained; }
            }
            // Rows the screen returned carry exact logits: their rank differences are the exact BF16
            // differences, whichever rows they are; the normalizer is an approximation.
            const auto at = [&](int row) { return bf16_round(exact[static_cast<std::size_t>(t) * R + row]); };
            const double exact_normalizer = log_normalizer(exact, R, t, R);
            stats.worst_normalizer = std::max(stats.worst_normalizer, std::fabs((at(rows1[t]) - logprobs1[t]) - exact_normalizer));
            for (int j = 1; j < 4; ++j) {
                const double d = std::fabs(static_cast<double>(logprobs4[t * 4 + j] - logprobs4[t * 4]) -
                                           (static_cast<double>(at(rows4[t * 4 + j])) - at(rows4[t * 4])));
                stats.worst_difference = std::max(stats.worst_difference, d / std::max(1.0, std::fabs(exact_normalizer)));
            }
        }
        return stats;
    };
    const auto columns = make_columns(dequantized, R, 16, seed + 5, false);
    const auto flat    = make_columns(dequantized, R, 16, seed + 6, true);
    TopStats total;
    for (const std::int32_t T : {1, 3, 8, 16}) {
        const TopStats s = check_columns(columns, 0, T, policy);
        total.columns += s.columns;
        total.differs += s.differs;
        total.rank_differs += s.rank_differs;
        total.unexplained += s.unexplained;
        total.worst_difference = std::max(total.worst_difference, s.worst_difference);
        total.worst_normalizer = std::max(total.worst_normalizer, s.worst_normalizer);
    }
    // Ranks 2-4 of these columns are often background rows within a nat of dozens of others, which a 2-bit
    // screen (residual about 0.8 nats) cannot order: their misses are reported, and only an exact row the
    // selection admits must come back.
    std::cout << "top form: the draft differs from the exact argmax in " << total.differs << " of " << total.columns
              << " structured columns, " << total.rank_differs << " of " << 4 * total.columns
              << " ranks differ (" << total.unexplained << " not explained by the selection); rank differences worst "
              << total.worst_difference << " (relative); normalizer worst " << total.worst_normalizer << " nats\n";
    check(total.differs <= 1, "top form: the draft equals the exact head's argmax (and its token) on the structured columns");
    check(total.unexplained == 0, "top form: every exact top row the selection admits is among the ranks");
    check(total.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: rank differences are the exact BF16 differences");
    check(total.worst_normalizer <= 0.25, "top form: the normalizer approximates the exact log-normalizer");
    const TopStats flat_stats = check_columns(flat, 16, 16, policy);
    std::cout << "top form, flat columns: " << flat_stats.differs << " of 16 drafts and " << flat_stats.rank_differs
              << " of 64 ranks differ (" << flat_stats.unexplained << " not explained), normalizer worst "
              << flat_stats.worst_normalizer << " nats\n";
    check(flat_stats.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: flat columns' rank differences are exact");
    check(flat_stats.unexplained == 0, "top form: flat columns' admitted exact top rows are among the ranks");
    check(flat_stats.worst_normalizer <= 0.25, "top form: flat columns' normalizer approximates the exact log-normalizer");
    // The radix paths: margin 0 with four ranks (one row within the margin, four required), and a margin
    // admitting every row (more than `rescored`: the 64 best screen scores). Margin 0 rescores only the
    // screen's four best, so the exact top row is required only where the screen ranks it there.
    const TopStats narrow = check_columns(columns, 0, 8, {.margin = 0.0F, .rescored = 64});
    const TopStats capped = check_columns(columns, 0, 8, {.margin = 1000.0F, .rescored = 64});
    std::cout << "top form, margin 0: " << narrow.differs << " of 8 drafts differ; margin 1000: " << capped.differs
              << " drafts and " << capped.rank_differs << " ranks differ (" << narrow.unexplained << " and "
              << capped.unexplained << " not explained)\n";
    check(narrow.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: margin 0 returns exact rank differences");
    check(narrow.unexplained == 0 && capped.unexplained == 0,
          "top form: the radix selections keep every admitted exact top row among the ranks");
    // A block drafter's candidates: a longer list is ordered by the exact logits, each row at its exact distance from
    // the best, and no rank is worse than the four-rank call's (which rescores fewer rows where the margin holds fewer
    // than the ranks). An exact top row left out is one the selection excludes.
    for (const std::int32_t ranks : {16, 32}) {
        for (const auto* xbits : {&columns, &flat}) {
            const int slot = xbits == &columns ? 0 : 16;
            DeviceArray<std::uint16_t> dx(*xbits);
            const Tensor x(dx.p, DType::BF16, {K, 16});
            const auto exact = exact_logits(x, head, R);
            std::vector<std::int32_t> rows4, rows, unused, one;
            std::vector<float> lp4, lp, lp1;
            run(x, 4, false, policy, rows4, lp4, unused);
            run(x, ranks, false, policy, rows, lp, unused);
            run(Tensor(dx.p, DType::BF16, {K, 1}), ranks, false, policy, one, lp1, unused);
            int unexplained = 0, missing = 0, unordered = 0, distances = 0, worse = 0;
            for (std::int32_t t = 0; t < 16; ++t) {
                const auto* got = rows.data() + static_cast<std::size_t>(t) * ranks;
                const auto* gl  = lp.data() + static_cast<std::size_t>(t) * ranks;
                const auto at = [&](int row) { return static_cast<double>(bf16_round(exact[static_cast<std::size_t>(t) * R + row])); };
                for (int j = 0; j < 4; ++j) { worse += at(got[j]) < at(rows4[t * 4 + j]); }
                const double scale = std::max({1.0, std::fabs(at(got[0]) - gl[0]), std::fabs(static_cast<double>(gl[ranks - 1]))});
                for (int j = 1; j < ranks; ++j) {
                    const double a = at(got[j - 1]), b = at(got[j]);
                    unordered += !(a > b || (a == b && got[j - 1] < got[j]));
                    distances += std::fabs((static_cast<double>(gl[j]) - gl[0]) - (b - at(got[0]))) > 4.0 * std::ldexp(1.0, -23) * scale;
                }
                for (const int row : top_rows(exact, R, t, R, ranks)) {
                    if (std::find(got, got + ranks, row) != got + ranks) { continue; }
                    ++missing;
                    unexplained += !selection_excludes(oracle(*xbits, slot, t), row, grid, policy);
                }
            }
            std::cout << "top form, " << ranks << " ranks" << (slot ? ", flat" : "") << ": " << missing << " of " << 16 * ranks
                      << " exact top rows left out, " << unexplained << " not explained; " << unordered << " out of order, "
                      << distances << " distances off, " << worse << " worse than four ranks\n";
            check(unordered == 0, "top form: a longer list is in exact order");
            check(distances == 0, "top form: a longer list's differences are the exact BF16 differences");
            check(worse == 0, "top form: a longer list's first ranks are no worse than a short one's");
            check(unexplained == 0, "top form: the selection explains every exact row left out of a longer list");
            check(std::equal(one.begin(), one.end(), rows.begin()) && std::memcmp(lp1.data(), lp.data(), ranks * 4) == 0,
                  "top form: a longer list does not depend on the call's width");
        }
    }
    for (const auto* xbits : {&columns, &flat}) {
        const int slot = xbits == &columns ? 0 : 16;
        DeviceArray<std::uint16_t> dx(*xbits);
        const auto exact = exact_logits(Tensor(dx.p, DType::BF16, {K, 16}), head, R);
        check_candidates(slot ? "candidates, flat" : "candidates", head, copy, R, *xbits, exact, ids, grid,
                         [&](std::int32_t t) -> const ColumnScreen& { return oracle(*xbits, slot, t); }, work);
    }
    // Column invariance, determinism and graph replay of the 8-column top form.
    {
        DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(columns.begin(), columns.begin() + static_cast<std::ptrdiff_t>(K) * 8));
        std::vector<std::int32_t> rows8, rows1, tokens8, tokens1;
        std::vector<float> lp8, lp1;
        run(Tensor(dx.p, DType::BF16, {K, 8}), 4, true, policy, rows8, lp8, tokens8);
        run(Tensor(dx.p, DType::BF16, {K, 1}), 4, true, policy, rows1, lp1, tokens1);
        check(std::equal(rows1.begin(), rows1.end(), rows8.begin()) &&
                  std::memcmp(lp1.data(), lp8.data(), 4 * sizeof(float)) == 0 && tokens1[0] == tokens8[0],
              "top form: a column's ranks do not depend on the call's width");
        std::vector<std::int32_t> again_rows, again_tokens;
        std::vector<float> again_lp;
        run(Tensor(dx.p, DType::BF16, {K, 8}), 4, true, policy, again_rows, again_lp, again_tokens);
        check(again_rows == rows8 && again_lp == lp8 && again_tokens == tokens8, "top form: a repeated call gives the same bits");
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        DeviceArray<std::int32_t> rows(32), tokens(8);
        DeviceArray<float> logprobs(32);
        Tensor r(rows.p, DType::I32, {4, 8}), l(logprobs.p, DType::FP32, {4, 8}), tk(tokens.p, DType::I32, {8});
        cudaGraph_t graph      = nullptr;
        cudaGraphExec_t replay = nullptr;
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        infernix::ops::screened_head_top(Tensor(dx.p, DType::BF16, {K, 8}), head, copy, R, policy, r, l, row_ids_tensor, tk,
                                         work, stream);
        cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda(cudaGraphInstantiate(&replay, graph, 0), "instantiate");
        for (int i = 0; i < 2; ++i) {
            cuda(cudaGraphLaunch(replay, stream), "replay");
            cuda(cudaStreamSynchronize(stream), "replay sync");
            check(rows.host() == rows8 && logprobs.host() == lp8 && tokens.host() == tokens8,
                  "top form: CUDA Graph replay gives the eager bits");
        }
        cudaGraphExecDestroy(replay);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        // Informational: one draft step's head (T = 1) against the exact proposal head's projection.
        DeviceArray<float> out(static_cast<std::size_t>(R));
        Tensor logits(out.p, DType::FP32, {R, 1});
        Tensor r1(rows.p, DType::I32, {1, 1}), l1(logprobs.p, DType::FP32, {1, 1}), t1(tokens.p, DType::I32, {1});
        const Tensor x1(dx.p, DType::BF16, {K, 1});
        const double screened = time_us([&] { infernix::ops::screened_head_top(x1, head, copy, R, policy, r1, l1, row_ids_tensor, t1, work, nullptr); });
        const double exact    = time_us([&] { infernix::ops::projection_fp32(x1, head, logits, nullptr); });
        std::cout << "top form T=1: screened " << screened << " us, exact head's projection alone " << exact << " us\n";
    }
}

void nonfinite_case(const LogitsHead& head, const Weight& packed);

// The BF16 head packed to bf16_p12: every logit carries the BF16 rows' bits, in a workspace of exactly the
// queried size, eagerly and for each width the Program uses.
void packed_case(LogitsHead& head, std::uint64_t seed) {
    const std::int32_t n = head.rows;
    const P12Matrix own  = head.gemv.planes ? P12Matrix{} : P12Matrix(head.bf16_rows->p, n);
    const Weight packed  = head.gemv.planes ? head.gemv.weight : own.weight;
    const infernix::ops::ScreenedHeadPolicy policy{};
    const auto columns = make_columns(head.values, head.rows, 16, seed, false);
    DeviceArray<std::uint16_t> dx(columns);
    WorkspaceArena plain(infernix::ops::screened_head_workspace_bytes(n, 16, policy));
    for (const std::int32_t T : {1, 2, 4, 5, 9, 16}) {
        const Tensor x(dx.p, DType::BF16, {K, T});
        WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(n, T, policy, K));
        const auto expected = run_logits(head, x, policy, plain);
        DeviceArray<float> out(static_cast<std::size_t>(n) * T);
        Tensor logits(out.p, DType::FP32, {n, T});
        const auto run = [&] {
            infernix::ops::screened_head_logits(x, {}, packed, head.screen_weight, head.valid, policy, logits, work, nullptr);
        };
        run();
        cuda(cudaDeviceSynchronize(), "packed screened_head_logits");
        const auto got = out.host();
        check(got.size() == expected.size() && std::memcmp(got.data(), expected.data(), got.size() * 4) == 0,
              "packed head T=" + std::to_string(T) + ": the BF16 rows' bits");
        DeviceArray<std::int32_t> sizes(T), packed_sizes(T);
        Tensor counts(sizes.p, DType::I32, {T}), packed_counts(packed_sizes.p, DType::I32, {T});
        infernix::ops::screened_head_support(x, head.bf16_tensor, {}, head.screen_weight, head.valid, policy, logits, counts,
                                             plain, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_support");
        const auto support = out.host();
        infernix::ops::screened_head_support(x, {}, packed, head.screen_weight, head.valid, policy, logits, packed_counts,
                                             work, nullptr);
        cuda(cudaDeviceSynchronize(), "packed screened_head_support");
        const auto packed_support = out.host();
        check(sizes.host() == packed_sizes.host() &&
                  std::memcmp(packed_support.data(), support.data(), support.size() * 4) == 0,
              "packed head support T=" + std::to_string(T) + ": the BF16 rows' bits");
        const double packed_us = time_us(run);
        const double rows_us   = time_us([&] {
            infernix::ops::screened_head_logits(x, head.bf16_tensor, {}, head.screen_weight, head.valid, policy, logits, plain,
                                                nullptr);
        });
        const double full_us = time_us([&] {
            if (head.gemv.planes) {
                head.exact_into(x, logits);
            } else {
                infernix::ops::projection_fp32(x, packed, logits, nullptr);
            }
        });
        std::cout << "packed head K=" << K << " T=" << T << ": screened " << packed_us << " us, over BF16 rows " << rows_us
                  << " us, full packed head " << full_us << " us\n";
    }
    nonfinite_case(head, packed);
}

// A column of NaN or infinity names only valid rows for the gather (infinity lists none) and leaves no finite logit to draw.
void nonfinite_case(const LogitsHead& head, const Weight& packed) {
    const infernix::ops::ScreenedHeadPolicy policy{};
    for (const std::uint16_t bits : {std::uint16_t{0x7FC0}, std::uint16_t{0x7F80}}) {
        const std::string label = bits == 0x7F80 ? "an infinite column" : "a NaN column";
        DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(static_cast<std::size_t>(K), bits));
        const Tensor x(dx.p, DType::BF16, {K, 1});
        DeviceArray<float> out(static_cast<std::size_t>(head.rows));
        DeviceArray<std::int32_t> size(std::size_t{1}), listed(static_cast<std::size_t>(policy.rescored));
        Tensor logits(out.p, DType::FP32, {head.rows, 1}), count(size.p, DType::I32, {1});
        Tensor rows(listed.p, DType::I32, {policy.rescored, 1}), none;
        WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(head.rows, 1, policy, K));
        infernix::ops::screened_head_rows(x, {}, {}, head.screen_weight, head.valid, 1, policy, rows, none, count, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_rows");
        const auto named = listed.host();
        check(std::all_of(named.begin(), named.end(), [&](int r) { return r >= 0 && r < head.valid; }),
              label + " names valid rows alone");
        std::cout << label << " lists " << size.host().front() << " rows\n";
        infernix::ops::screened_head_support(x, {}, packed, head.screen_weight, head.valid, policy, logits, count, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_support");
        const auto values = out.host();
        check(std::none_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
              label + " leaves no finite logit");
    }
}

// screened_head_support: exactly the rows screened_head_rows lists under the same policy carry screened_head_logits'
// rescored values (the dense head's bits) and every other row is -infinity, at each width, with the counts that say
// whether the support may have been cut. The margins cover min_p 0.005 at temperature 1 and a support past the cap.
void support_case(const LogitsHead& head, std::uint64_t seed) {
    const auto columns = make_columns(head.values, head.rows, 8, seed, false);
    DeviceArray<std::uint16_t> dx(columns);
    for (const auto& [margin, cap] : {std::pair{8.3F, 256}, std::pair{1000.0F, 64}}) {
        const infernix::ops::ScreenedHeadPolicy policy{margin, cap};
        WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(head.rows, 8, policy));
        for (const std::int32_t T : {1, 3, 8}) {
            const Tensor x(dx.p, DType::BF16, {K, T});
            const auto bf16 = head.bf16_rows ? head.bf16_tensor : Tensor{};
            const auto q8   = head.bf16_rows ? Weight{} : head.q8_weight;
            DeviceArray<float> out(static_cast<std::size_t>(head.rows) * T);
            DeviceArray<std::int32_t> sizes(T), listed(static_cast<std::size_t>(cap) * T), counted(T);
            Tensor logits(out.p, DType::FP32, {head.rows, T}), counts(sizes.p, DType::I32, {T});
            Tensor rows(listed.p, DType::I32, {cap, T}), values, n(counted.p, DType::I32, {T});
            infernix::ops::screened_head_support(x, bf16, q8, head.screen_weight, head.valid, policy, logits, counts, work, nullptr);
            infernix::ops::screened_head_rows(x, bf16, q8, head.screen_weight, head.valid, 1, policy, rows, values, n, work, nullptr);
            cuda(cudaDeviceSynchronize(), "screened_head_support");
            const auto rescored = run_logits(head, x, policy, work);
            std::vector<float> want(static_cast<std::size_t>(head.rows) * T, -std::numeric_limits<float>::infinity());
            const auto r = listed.host();
            const auto c = counted.host();
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < c[t]; ++i) {
                    const auto at = static_cast<std::size_t>(t) * head.rows + r[t * cap + i];
                    want[at] = rescored[at];
                }
            }
            const auto got = out.host();
            check(sizes.host() == c && std::memcmp(got.data(), want.data(), got.size() * 4) == 0,
                  head.label + " support T=" + std::to_string(T) + ": the listed rows alone, exact");
            check(margin < 100.0F || std::all_of(c.begin(), c.end(), [cap = cap](int kept) { return kept == cap; }),
                  head.label + " support T=" + std::to_string(T) + ": a cut support says so");
        }
    }
}

// screened_head_support (K = 3,072) and screened_head_logits' draw (ScreenedHeadRows, every width; its masks in other slots than the
// columns' own) among the rows a mask allows, against the FP64 screen scores of those rows alone: every row the policy keeps is there with
// the exact head's bits, no other row and no forbidden one is, whatever leads the column. A row may be missing only below eight better
// allowed rows of its half of its CTA (ScreenedHeadPolicy). The masks: every row, all but the exact head's best 300, five rows, none, every third, and
// one item's sixteen, a run as the digits are, all of which a draw must see.
void allowed_case(const LogitsHead& head, std::uint64_t seed) {
    constexpr std::int32_t T = 6, ranks = 32;
    const auto columns = make_columns(head.values, head.rows, T, seed, false);
    DeviceArray<std::uint16_t> dx(columns);
    const Tensor x(dx.p, DType::BF16, {K, T});
    const std::size_t R = static_cast<std::size_t>(head.rows), words = (R + 31) / 32 + 1;
    const auto exact = head.exact(x);
    std::vector<std::vector<char>> legal(T, std::vector<char>(R, 0));
    std::fill(legal[0].begin(), legal[0].end(), 1);
    std::fill(legal[1].begin(), legal[1].end(), 1);
    for (const int r : top_rows(exact, R, 1, head.valid, 300)) { legal[1][r] = 0; }
    for (const int r : {3, 77777, 77778, 150001, head.valid - 1}) { legal[2][r] = 1; }
    for (std::size_t r = 0; r < R; r += 3) { legal[4][r] = 1; }
    std::fill_n(legal[5].begin() + 4096, 16, 1);
    std::vector<std::int32_t> bits(words * T, 0);
    for (std::int32_t t = 0; t < T; ++t) {
        for (std::size_t r = 0; r < R; ++r) {
            if (legal[t][r]) { bits[t * words + r / 32] |= static_cast<std::int32_t>(1U << (r % 32)); }
        }
    }
    DeviceArray<std::int32_t> mask(bits);
    const Tensor allowed(mask.p, DType::I32, {static_cast<std::int32_t>(words), T});
    std::vector<std::int32_t> moved(words * (T + 2), 0), places(T);
    for (std::int32_t t = 0; t < T; ++t) {
        places[t] = T + 1 - t;
        std::copy_n(bits.begin() + static_cast<std::ptrdiff_t>(t * words), words, moved.begin() + static_cast<std::ptrdiff_t>(places[t] * words));
    }
    DeviceArray<std::int32_t> moved_mask(moved), slots(places);
    const infernix::ops::ScreenedHeadRows rows{Tensor(moved_mask.p, DType::I32, {static_cast<std::int32_t>(words), T + 2}), Tensor(slots.p, DType::I32, {T})};
    DeviceArray<std::int32_t> draws(std::vector<std::int32_t>{1});
    int sms = 0;
    cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "SM count");
    const int grid = std::min(std::clamp(sms, 1, 256), head.rows / 16);
    for (const auto& [margin, cap, support] : {std::tuple{20.0F, 128, true}, std::tuple{8.3F, 256, true}, std::tuple{0.0F, 128, true},
                                               std::tuple{20.0F, 128, false}, std::tuple{0.0F, 256, false}}) {
        if (support && K != 3072) { continue; }
        const infernix::ops::ScreenedHeadPolicy policy{margin, cap};
        WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(head.rows, T, policy));
        DeviceArray<float> out(R * T);
        DeviceArray<std::int32_t> sizes(T);
        Tensor logits(out.p, DType::FP32, {head.rows, T}), counts(sizes.p, DType::I32, {T});
        const auto bf16 = head.bf16_rows ? head.bf16_tensor : Tensor{};
        const auto q8   = head.bf16_rows ? Weight{} : head.q8_weight;
        const infernix::ops::ScreenedHeadDraw draw{Tensor(draws.p, DType::I32, {1}), policy, ranks};
        if (support) {
            infernix::ops::screened_head_support(x, bf16, q8, head.screen_weight, head.valid, policy, logits, counts, work, nullptr, ranks, &allowed);
        } else {
            infernix::ops::screened_head_logits(x, bf16, q8, head.screen_weight, head.valid, {5.0F, 64}, logits, work, nullptr, &draw, nullptr, &rows);
        }
        cuda(cudaDeviceSynchronize(), "a screened head among allowed rows");
        const auto got = out.host();
        auto kept      = support ? sizes.host() : std::vector<std::int32_t>(T, 0);
        for (std::size_t i = 0; !support && i < got.size(); ++i) { kept[i / R] += got[i] != -std::numeric_limits<float>::infinity(); }
        for (std::int32_t t = 0; t < T; ++t) {
            const std::string tag = head.label + (support ? " allowed rows, column " : " allowed rows by slot, column ") + std::to_string(t) + ", margin " + std::to_string(margin);
            const ColumnCopy copy = column_copy(columns.data() + static_cast<std::size_t>(t) * K);
            std::vector<int> ranked;
            for (int r = 0; r < head.valid; ++r) {
                if (legal[t][r]) { ranked.push_back(r); }
            }
            std::vector<double> score(R, 0);
            parallel_for(ranked.size(), [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) { score[ranked[i]] = screen_score(head.screen, ranked[i], copy).first; }
            });
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
            long present = 0;
            for (std::size_t r = 0; r < R; ++r) {
                const float v = got[t * R + r];
                if (v == -std::numeric_limits<float>::infinity()) { continue; }
                ++present;
                check(legal[t][r] && std::memcmp(&v, &exact[t * R + r], 4) == 0, tag + ": row " + std::to_string(r) + " is allowed and exact");
            }
            check(present == kept[t], tag + ": the count is the rows there");
            check(ranked.empty() == (present == 0), tag + ": rows wherever one is allowed");
            if (ranked.empty()) { continue; }
            const double floor = score[ranked[0]] - margin, tolerance = 1e-3 * std::max(1.0, std::fabs(score[ranked[0]]));
            const auto within  = static_cast<std::size_t>(std::count_if(ranked.begin(), ranked.end(), [&](int r) { return score[r] >= floor; }));
            const std::size_t want = std::min(ranked.size(), std::clamp<std::size_t>(within, ranks, cap));
            const double last      = score[ranked[want - 1]];
            std::vector<int> better(2 * grid, 0);
            for (const int r : ranked) {
                const bool there = got[t * R + r] != -std::numeric_limits<float>::infinity();
                int& ahead       = better[2 * (r / 16 % grid) + r % 16 / 8];
                check(there || score[r] <= last + tolerance || ahead >= 8, tag + ": kept row " + std::to_string(r));
                // A row its CTA dropped lets one more in at the end.
                check(!there || score[r] >= last - tolerance || static_cast<std::size_t>(present) <= want, tag + ": no row beyond the policy's");
                ++ahead;
            }
        }
    }
}

// ScreenedHeadRows without a mask (every slot negative) gives the call's own bits, as an argmax and as a draw.
void unmasked_case(const LogitsHead& head, std::uint64_t seed) {
    constexpr std::int32_t T = 11;
    const auto columns = make_columns(head.values, head.rows, T, seed, false);
    DeviceArray<std::uint16_t> dx(columns);
    const Tensor x(dx.p, DType::BF16, {K, T});
    const auto bf16 = head.bf16_rows ? head.bf16_tensor : Tensor{};
    const auto q8   = head.bf16_rows ? Weight{} : head.q8_weight;
    DeviceArray<std::int32_t> mask(std::vector<std::int32_t>((static_cast<std::size_t>(head.rows) + 31) / 32, 0)), slots(std::vector<std::int32_t>(T, -1));
    const infernix::ops::ScreenedHeadRows rows{Tensor(mask.p, DType::I32, {(head.rows + 31) / 32, 1}), Tensor(slots.p, DType::I32, {T})};
    WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(head.rows, T, {20.0F, 128}));
    for (const std::int32_t word : {0, 1}) {
        DeviceArray<std::int32_t> drawn(std::vector<std::int32_t>{word});
        const infernix::ops::ScreenedHeadDraw draw{Tensor(drawn.p, DType::I32, {1}), {20.0F, 128}, 32};
        std::array<std::vector<float>, 2> got;
        for (const bool with : {false, true}) {
            DeviceArray<float> out(static_cast<std::size_t>(head.rows) * T);
            Tensor logits(out.p, DType::FP32, {head.rows, T});
            infernix::ops::screened_head_logits(x, bf16, q8, head.screen_weight, head.valid, {5.0F, 64}, logits, work, nullptr, &draw, nullptr, with ? &rows : nullptr);
            cuda(cudaDeviceSynchronize(), "screened_head_logits");
            got[with] = out.host();
        }
        // The rows past the valid ones do not exist for the masked form.
        bool same = true;
        for (std::size_t i = 0; i < got[0].size(); ++i) {
            same = same && (static_cast<int>(i % head.rows) >= head.valid || std::memcmp(&got[0][i], &got[1][i], 4) == 0);
        }
        check(same, head.label + " without a mask, word " + std::to_string(word) + ": the plain call's bits");
    }
}

// ScreenedHeadDraw: one captured call whose device word chooses its form at each replay. Word 0 gives the plain call's bits (a
// smaller cap than the draw's included), word 1 screened_head_support's under the draw's policy, and a draw keeps at least its
// ranks of rows where the margin alone keeps fewer.
void draw_case(const LogitsHead& head, std::uint64_t seed) {
    const auto columns = make_columns(head.values, head.rows, 16, seed, false);
    DeviceArray<std::uint16_t> dx(columns);
    const infernix::ops::ScreenedHeadPolicy own{5.0F, 64}, drawn{20.0F, 128};
    const auto bf16 = head.bf16_rows ? head.bf16_tensor : Tensor{};
    const auto q8   = head.bf16_rows ? Weight{} : head.q8_weight;
    WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(head.rows, 16, drawn));
    for (const std::int32_t T : {1, 8, 13}) {
        const Tensor x(dx.p, DType::BF16, {K, T});
        const std::string tag = head.label + " draw T=" + std::to_string(T);
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * T), reference(static_cast<std::size_t>(head.rows) * T);
        DeviceArray<std::int32_t> word(1), sizes(T);
        Tensor logits(out.p, DType::FP32, {head.rows, T}), support(reference.p, DType::FP32, {head.rows, T}),
            counts(sizes.p, DType::I32, {T});
        const infernix::ops::ScreenedHeadDraw draw{Tensor(word.p, DType::I32, {1}), drawn, 1};
        cudaStream_t stream = nullptr;
        cudaGraph_t graph   = nullptr;
        cudaGraphExec_t executable = nullptr;
        cuda(cudaStreamCreate(&stream), "stream");
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        infernix::ops::screened_head_logits(x, bf16, q8, head.screen_weight, head.valid, own, logits, work, stream, &draw);
        cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
        const auto replay = [&](std::int32_t value) {
            cuda(cudaMemcpy(word.p, &value, sizeof(value), cudaMemcpyHostToDevice), "draw word");
            cuda(cudaGraphLaunch(executable, stream), "replay");
            cuda(cudaStreamSynchronize(stream), "replay");
            return out.host();
        };
        const auto plain = replay(0);
        const auto whole = run_logits(head, x, own, work);
        check(std::memcmp(plain.data(), whole.data(), whole.size() * 4) == 0, tag + ": word 0 gives the plain call's bits");
        const auto sampled = replay(1);
        infernix::ops::screened_head_support(x, bf16, q8, head.screen_weight, head.valid, drawn, support, counts, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_support");
        const auto want = reference.host();
        check(std::memcmp(sampled.data(), want.data(), want.size() * 4) == 0,
              tag + ": word 1 gives screened_head_support's bits under the draw's policy");
        check(std::memcmp(plain.data(), sampled.data(), plain.size() * 4) != 0, tag + ": the word changes the call");
        const auto again = replay(0);
        check(std::memcmp(again.data(), plain.data(), plain.size() * 4) == 0, tag + ": the word can be taken back");
        cuda(cudaGraphExecDestroy(executable), "destroy executable");
        cuda(cudaGraphDestroy(graph), "destroy graph");
        cuda(cudaStreamDestroy(stream), "destroy stream");

        // A margin of zero keeps the best row (and its ties); the ranks fill the support up.
        const infernix::ops::ScreenedHeadDraw floor{Tensor(word.p, DType::I32, {1}), {0.0F, 64}, 32};
        const std::int32_t one = 1;
        cuda(cudaMemcpy(word.p, &one, sizeof(one), cudaMemcpyHostToDevice), "draw word");
        infernix::ops::screened_head_logits(x, bf16, q8, head.screen_weight, head.valid, own, logits, work, nullptr, &floor);
        cuda(cudaDeviceSynchronize(), "draw ranks");
        const auto kept = out.host();
        for (std::int32_t t = 0; t < T; ++t) {
            const auto from = kept.begin() + static_cast<std::ptrdiff_t>(t) * head.rows;
            const auto finite = std::count_if(from, from + head.rows, [](float v) { return std::isfinite(v); });
            check(finite >= 32 && finite <= 64, tag + ": a draw keeps its ranks (" + std::to_string(finite) + " rows)");
        }
    }
}

// The width whose head is ops::linear's GEMV over BF16 rows: Inkling 2 Mini's 200,058, no whole number of the screen's items. The screen is the load-time
// fit's from the rows themselves; every form reads the rows or bf16_p12 and gives ops::linear's own FP32 bits.
void gemv_case(std::uint64_t seed) {
    K                        = infernix::ops::kScreenedGemvHidden;
    Groups                   = K / 64;
    constexpr std::int32_t V = 200058, R = 200064;
    std::cout << "-- head width " << K << '\n';
    LogitsHead head;
    head.label = "GEMV head";
    head.rows  = R;
    head.valid = V;
    auto bits  = make_head(V, seed);
    bits.resize(static_cast<std::size_t>(R) * K, 0); // the screen's last item: rows of zeros, never valid
    head.values.resize(bits.size());
    parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) { head.values[i] = qw::bf16_to_f32(bits[i]); }
    });
    head.bf16_rows   = std::make_unique<DeviceArray<std::uint16_t>>(bits);
    head.bf16_tensor = Tensor(head.bf16_rows->p, DType::BF16, {K, R});
    head.gemv        = P12Matrix(head.bf16_rows->p, R);
    DeviceArray<std::uint8_t> storage(infernix::ops::screened_head_screen_bytes(R, K));
    const Weight fitted = infernix::ops::screened_head_screen(storage.p, R, K);
    infernix::ops::screened_head_fit(bf16_weight(head.bf16_rows->p, R), fitted, nullptr);
    cuda(cudaDeviceSynchronize(), "screened_head_fit");
    head.screen.codes.resize(static_cast<std::size_t>(R) * K / 4);
    head.screen.scales.resize(static_cast<std::size_t>(R) * Groups);
    cuda(cudaMemcpy(head.screen.codes.data(), fitted.qdata, head.screen.codes.size(), cudaMemcpyDeviceToHost), "codes");
    cuda(cudaMemcpy(head.screen.scales.data(), fitted.scales, head.screen.scales.size() * 2, cudaMemcpyDeviceToHost), "scales");
    head.screen_weight = fitted;
    logits_case(head, seed + 303);
    packed_case(head, seed + 303);
    support_case(head, seed + 303);
    draw_case(head, seed + 303);

    // The head's own rows: V of them under the screen's R.
    const Weight rows = bf16_weight(head.bf16_rows->p, V);
    const P12Matrix p12(head.bf16_rows->p, V);
    WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(R, infernix::ops::kScreenedHeadMaxColumns, {}, K));
    int sms = 0;
    cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "SM count");
    const int grid = std::clamp(sms, 1, 256);
    for (const bool flat : {false, true}) {
        const auto columns = make_columns(head.values, V, 16, seed + 5 + flat, flat);
        DeviceArray<std::uint16_t> dx(columns);
        const Tensor x(dx.p, DType::BF16, {K, 16});
        DeviceArray<float> out(static_cast<std::size_t>(V) * 16);
        Tensor logits(out.p, DType::FP32, {V, 16});
        infernix::ops::linear(x, p12.weight, logits, nullptr);
        cuda(cudaDeviceSynchronize(), "linear");
        const auto exact = out.host();
        std::vector<std::unique_ptr<ColumnScreen>> screens(16);
        const auto oracle = [&](std::int32_t t) -> const ColumnScreen& {
            auto& c = screens[static_cast<std::size_t>(t)];
            if (!c) { c = std::make_unique<ColumnScreen>(column_screen(head.screen, V, columns.data() + static_cast<std::size_t>(t) * K)); }
            return *c;
        };
        for (const Weight& form : {rows, p12.weight}) {
            check_candidates(std::string("GEMV head's candidates over ") + (form.qtype == QType::BF16 ? "its rows" : "bf16_p12") + (flat ? ", flat" : ""),
                             form, fitted, V, columns, exact, {}, grid, oracle, work);
        }
        // The logits form over V rows: the R-row call's first V, from either storage; its support likewise.
        for (const std::int32_t T : {1, 7, 8, 16}) {
            const Tensor some(dx.p, DType::BF16, {K, T});
            const auto whole = run_logits(head, some, {}, work);
            for (const bool packed : {false, true}) {
                DeviceArray<float> own(static_cast<std::size_t>(V) * T + 16);
                cuda(cudaMemset(own.p, 0x55, own.n * sizeof(float)), "memset");
                DeviceArray<std::int32_t> kept(T);
                Tensor v_logits(own.p, DType::FP32, {V, T}), counts(kept.p, DType::I32, {T});
                const Tensor tensor = packed ? Tensor{} : Tensor(head.bf16_rows->p, DType::BF16, {K, V});
                const Weight weight = packed ? p12.weight : Weight{};
                infernix::ops::screened_head_logits(some, tensor, weight, fitted, V, {}, v_logits, work, nullptr);
                cuda(cudaDeviceSynchronize(), "screened_head_logits");
                const auto got = own.host();
                bool same = true;
                for (std::int32_t t = 0; t < T; ++t) {
                    same = same && std::memcmp(got.data() + static_cast<std::size_t>(t) * V, whole.data() + static_cast<std::size_t>(t) * R, V * 4ULL) == 0;
                }
                const std::string tag = "GEMV head's own rows, " + std::string(packed ? "bf16_p12" : "BF16") + " T=" + std::to_string(T);
                check(same, tag + ": the padded call's bits");
                std::uint32_t guard = 0;
                std::memcpy(&guard, got.data() + static_cast<std::size_t>(V) * T, 4);
                check(guard == 0x55555555U, tag + ": nothing written past the logits");
                infernix::ops::screened_head_support(some, tensor, weight, fitted, V, {}, v_logits, counts, work, nullptr);
                cuda(cudaDeviceSynchronize(), "screened_head_support");
                const auto support = own.host();
                const auto n       = kept.host();
                long finite = 0, wrong = 0;
                for (std::int32_t t = 0; t < T; ++t) {
                    for (std::int32_t r = 0; r < V; ++r) {
                        const std::size_t at = static_cast<std::size_t>(t) * V + r;
                        if (!std::isfinite(support[at])) { continue; }
                        ++finite;
                        wrong += std::memcmp(&support[at], &exact[at], 4) != 0;
                    }
                }
                check(finite == std::accumulate(n.begin(), n.end(), 0L) && wrong == 0, tag + ": the support is the listed rows, exact");
            }
        }
        if (!flat) {
            Tensor seven(dx.p, DType::BF16, {K, 7}), out7(out.p, DType::FP32, {V, 7});
            DeviceArray<std::int32_t> ids(16 * 7);
            DeviceArray<float> scores(16 * 7);
            Tensor i7(ids.p, DType::I32, {16, 7}), s7(scores.p, DType::FP32, {16, 7});
            const double screened =
                time_us([&] { infernix::ops::screened_head_candidates(seven, p12.weight, fitted, {}, Tensor{}, i7, s7, work, nullptr); });
            const double whole = time_us([&] { infernix::ops::linear(seven, p12.weight, out7, nullptr); });
            std::cout << "GEMV head's candidates T=7: screened " << screened << " us, the whole packed head " << whole << " us\n";
        }
    }
}

void width_cases(int width, std::uint64_t seed) {
    K      = width;
    Groups = width / 64;
    std::cout << "-- head width " << width << '\n';
    top_case(seed + 101);
    {
        // The FP4-Local / FP8 LM head: BF16 rows.
        LogitsHead head;
        head.label = "BF16 head";
        head.rows  = width == 3072 ? 262144 : 248320;
        head.valid = width == 3072 ? 262144 : 248077;
        const auto bits = make_head(head.rows, seed + 202);
        head.values.resize(bits.size());
        parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) { head.values[i] = qw::bf16_to_f32(bits[i]); }
        });
        head.screen        = pack_q2(head.values, head.rows);
        head.screen_device = std::make_unique<DeviceMatrix>(head.screen);
        head.screen_weight = row_split(QType::Q2_G64_FP16, head.rows, *head.screen_device);
        head.bf16_rows     = std::make_unique<DeviceArray<std::uint16_t>>(bits);
        head.bf16_tensor   = Tensor(head.bf16_rows->p, DType::BF16, {K, head.rows});
        logits_case(head, seed + 303);
        packed_case(head, seed + 303);
        support_case(head, seed + 303);
        allowed_case(head, seed + 303);
        unmasked_case(head, seed + 304);
        draw_case(head, seed + 303);
    }
    {
        // Recipe B / C's 8-bit LM head; the screen fits its represented values.
        LogitsHead head;
        head.label = "Q8 head";
        head.rows  = width == 3072 ? 262144 : 248320;
        head.valid = width == 3072 ? 262144 : 248077;
        const auto bits = make_head(head.rows, seed + 404);
        std::vector<float> values(bits.size());
        parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) { values[i] = qw::bf16_to_f32(bits[i]); }
        });
        head.q8 = pack_grouped(values, head.rows, 8);
        head.values.resize(values.size());
        parallel_for(static_cast<std::size_t>(head.rows), [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) {
                for (int k = 0; k < K; ++k) { head.values[r * K + k] = static_cast<float>(exact_weight(head.q8, 8, r, k)); }
            }
        });
        head.screen        = pack_q2(head.values, head.rows);
        head.screen_device = std::make_unique<DeviceMatrix>(head.screen);
        head.screen_weight = row_split(QType::Q2_G64_FP16, head.rows, *head.screen_device);
        head.q8_device     = std::make_unique<DeviceMatrix>(head.q8);
        head.q8_weight     = row_split(QType::Q8_G32_FP16, head.rows, *head.q8_device);
        logits_case(head, seed + 505);
        support_case(head, seed + 505);
        allowed_case(head, seed + 505);
        unmasked_case(head, seed + 506);
        // The 35B Dense8's head: the listed rows go through the tensor-core rescore.
        draw_case(head, seed + 505);
    }
}

} // namespace

INFERNIX_OP_TEST(screened_head) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        if (argc == 2 && std::string(argv[1]) == "--mistral5") { // the drafter's head at Nano's width alone
            K      = 3072;
            Groups = K / 64;
            top_case(2101);
        } else if (argc == 2 && std::string(argv[1]) == "--inkling2") { // Inkling 2 Mini's head alone
            gemv_case(3000);
        } else {
            width_cases(2560, 0);
            width_cases(2048, 1000);
            width_cases(3072, 2000);
            gemv_case(3000);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "OK screened_head\n";
    return 0;
}
