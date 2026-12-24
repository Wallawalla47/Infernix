// LoRA (include/infernix/ops/lora.h).
//
// 1. lora_shrink against an FP64 oracle at the 27B's stacked shapes, and its canonical bits: a column's U is the same
//    whatever the call's width and the column's position (every schedule).
// 2. The term on every adapted Op, format and route at the 27B shapes, on zero base weights: the projection's output
//    is then its epilogue of the term alone, so every row, segment and column of the term is observable against an
//    FP64 oracle (sum of B U times the segment's scale), through the SwiGLU, the residual add and the four-way
//    attention split. An unadapted segment (u_offset < 0) must stay exactly zero.
// 3. With non-zero base weights under LinearPolicy::A16ColumnInvariant, a column's output bits do not depend on the
//    call's width (the term keeps the routes' request invariance).
// 4. The wide and two-part B (LoraAddend::split) instances against the narrow / one-array ones: the same term gives
//    the same bits.
// 5. Qwen4-35B-A3B's Dense8 adapter instances (the Q8 GDN input, output, shared gate/up and down, and the router's
//    score row): the same oracle, zero-B identity, column invariance and class checks (check_qwen4_35b).
// 6. Its prompt calls' term after the rounding on q8-dual-int8 and the staging ring (linear_lora_rounded,
//    gdn_input_proj_lora_rounded) against linear() then lora_term_add, bit for bit (check_rounded_linear).

#include "ops/host_parallel.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/weight.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/gdn_gating_proj.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/lora.h"
#include "infernix/ops/lora_term_add.h"
#include "infernix/ops/projection_fp32.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace infernix;
namespace qw = test::quantized_weight;

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) { v = test::f32_to_bf16(dist(rng)); }
    return out;
}

double bf16(std::uint16_t bits) { return static_cast<double>(test::bf16_to_f32(bits)); }

// |got - ref| <= abs + rel scale (scale = |ref|, or the given per-element magnitude) for every element; prints the
// worst.
int compare(const std::string& label, const std::vector<double>& got, const std::vector<double>& ref, double rel,
            double abs, const std::vector<double>* magnitude = nullptr) {
    std::size_t worst = 0, failures = 0;
    double worst_excess = -1.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double limit  = abs + rel * (magnitude ? (*magnitude)[i] : std::fabs(ref[i]));
        const double excess = std::isfinite(got[i]) ? std::fabs(got[i] - ref[i]) - limit : 1e300;
        if (excess > 0) { ++failures; }
        if (excess > worst_excess) {
            worst_excess = excess;
            worst        = i;
        }
    }
    if (failures == 0) { return 0; }
    std::cerr << label << ": " << failures << " of " << got.size() << " outside tolerance; worst at " << worst
              << " got " << got[worst] << " reference " << ref[worst] << '\n';
    return 1;
}

// Every element's bits; prints how many differ and the first.
int compare_bits(const std::string& label, const std::uint16_t* got, const std::uint16_t* ref, std::size_t count) {
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (got[i] != ref[i] && differ++ == 0) { first = i; }
    }
    if (differ == 0) { return 0; }
    std::cerr << label << ": " << differ << " of " << count << " differ; first at " << first << " (" << got[first]
              << " vs " << ref[first] << ")\n";
    return 1;
}

// An input narrower than A's K (Flash-Next's shared down: 640 values under a K of 768): the bits of the whole form over x with zeros behind it, whatever A holds in
// the columns past x's width, and nothing read there (x's buffer ends with its last column).
int check_partial_shrink() {
    int failures = 0;
    for (const auto [rows, width, k] : {std::array{16, 640, 768}, std::array{64, 640, 768}, std::array{32, 16, 256}, std::array{48, 1008, 1024}}) {
        constexpr std::int32_t kMaxT = 300;
        const auto a = random_bf16(static_cast<std::size_t>(rows) * k, 31 + rows, -0.03F, 0.03F);
        const auto x = random_bf16(static_cast<std::size_t>(width) * kMaxT, 37 + width, -2.0F, 2.0F);
        std::vector<std::uint16_t> padded(static_cast<std::size_t>(k) * kMaxT, 0);
        for (std::int32_t t = 0; t < kMaxT; ++t) { std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(t) * width, width, padded.begin() + static_cast<std::ptrdiff_t>(t) * k); }
        DeviceBuffer a_d(a.size() * 2), padded_d(padded.size() * 2);
        a_d.copy_from_host(a.data(), a_d.bytes);
        padded_d.copy_from_host(padded.data(), padded_d.bytes);
        const std::uint8_t flags[] = {0, 1};
        DeviceBuffer flags_d(sizeof(flags));
        flags_d.copy_from_host(flags, sizeof(flags));
        for (const std::int32_t t : {1, 2, 8, 9, 16, 17, 33, 300}) {
            DeviceBuffer x_d(static_cast<std::size_t>(width) * t * 2), u_d(static_cast<std::size_t>(rows) * t * 2), slots_d(static_cast<std::size_t>(t) * 4);
            x_d.copy_from_host(x.data(), x_d.bytes);
            std::vector<std::int32_t> slots(static_cast<std::size_t>(t));
            for (std::int32_t i = 0; i < t; ++i) { slots[static_cast<std::size_t>(i)] = i % 2; }
            slots_d.copy_from_host(slots.data(), slots_d.bytes);
            for (const bool gated : {false, true}) {
                ops::LoraShrinkWeight weight{a_d.p, rows, k};
                if (gated) { weight.lanes = {static_cast<const std::uint8_t*>(flags_d.p), static_cast<const std::int32_t*>(slots_d.p), 1}; }
                const auto run = [&](void* data, std::int32_t columns) {
                    Tensor u(u_d.p, DType::BF16, {rows, t});
                    ops::lora_shrink(Tensor(data, DType::BF16, {columns, t}), weight, u, nullptr);
                    test::cuda_synchronize();
                    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * t);
                    u_d.copy_to_host(out.data(), u_d.bytes);
                    return out;
                };
                const auto got = run(x_d.p, width), want = run(padded_d.p, k);
                failures += compare_bits("partial shrink [" + std::to_string(rows) + "," + std::to_string(k) + "] of " + std::to_string(width) + " values, T " + std::to_string(t) + (gated ? ", gated" : ""),
                                         got.data(), want.data(), got.size());
            }
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
int check_shrink() {
    int failures                 = 0;
    // Every schedule the calls take: split (below 64 columns and the narrow stacks' short prompts), stream and tile
    // (the modelled fastest); the widest call's bits are then each width's.
    const std::int32_t widths[] = {1, 2, 7, 16, 32, 33, 100, 129, 511, 512, 1024, 4096, 4100};
    constexpr std::int32_t kMaxT = 4100;
    struct Shape {
        std::int32_t rows, k;
    };
    for (const Shape shape : {// Single padded output writers on Qwen, Muse and Nano.
                              Shape{16, 6144}, Shape{16, 17408}, Shape{16, 4096}, Shape{16, 19968},
                              Shape{16, 1536}, Shape{16, 12288}, Shape{16, 768},
                              Shape{96, 5120}, Shape{64, 5120}, Shape{32, 6144}, Shape{32, 17408}, Shape{192, 5120},
                              Shape{128, 17408}, Shape{160, 5120}, Shape{240, 5120}, Shape{256, 5120}, Shape{288, 5120},
                              Shape{384, 5120}, Shape{336, 5120}, Shape{80, 17408}, Shape{112, 6144},
                              Shape{224, 5120}, Shape{512, 5120},
                              // Qwen4-35B-A3B's sites: the mixer and MoE inputs (2048), the mixer outputs (4096) and
                              // the shared down (512, one partial group: the split schedule at every width).
                              Shape{64, 2048}, Shape{128, 2048}, Shape{384, 2048}, Shape{512, 2048}, Shape{96, 4096},
                              Shape{128, 4096}, Shape{16, 512}, Shape{32, 512}, Shape{128, 512}, Shape{48, 768}}) {
        const auto a = random_bf16(static_cast<std::size_t>(shape.rows) * shape.k, 11 + shape.rows, -0.03F, 0.03F);
        // Wide activations with cancellation: alternating large and small values.
        auto x = random_bf16(static_cast<std::size_t>(shape.k) * kMaxT, 7 + shape.k, -2.0F, 2.0F);
        for (std::size_t i = 0; i < x.size(); i += 97) { x[i] = test::f32_to_bf16(test::bf16_to_f32(x[i]) * 64.0F); }
        test::GuardedDeviceBuffer a_d(a.size() * 2), x_d(x.size() * 2),
            u_d(static_cast<std::size_t>(shape.rows) * kMaxT * 2);
        a_d.copy_from_host(a.data(), a.size() * 2);
        x_d.copy_from_host(x.data(), x.size() * 2);
        const ops::LoraShrinkWeight weight{a_d.data(), shape.rows, shape.k};
        // Three compact sequences in nontrivial slot order, including a speculative window.
        // Check the gated result directly against the same independent oracle below.
        const std::uint8_t flags[] = {0, 1, 0, 1};
        const std::int32_t slots[] = {3, 0, 1};
        test::GuardedDeviceBuffer flags_d(sizeof(flags)), slots_d(sizeof(slots));
        flags_d.copy_from_host(flags, sizeof(flags));
        slots_d.copy_from_host(slots, sizeof(slots));
        for (int width : {1, 4, 7, 16}) {
            if (shape.rows != 16 && (width == 4 || width == 16)) { continue; }
            auto gated = weight;
            gated.lanes = {static_cast<const std::uint8_t*>(flags_d.data()),
                           static_cast<const std::int32_t*>(slots_d.data()), width};
            const int columns = 3 * width;
            Tensor xt(x_d.data(), DType::BF16, {shape.k, columns});
            Tensor ut(u_d.data(), DType::BF16, {shape.rows, columns});
            ops::lora_shrink(xt, gated, ut, nullptr);
            test::cuda_synchronize();
            std::vector<std::uint16_t> u(static_cast<std::size_t>(columns) * shape.rows);
            u_d.copy_to_host(u.data(), u.size() * 2);
            std::vector<double> got, ref;
            double worst = 0;
            for (int c = 0; c < columns; ++c) {
                for (int j = 0; j < shape.rows; ++j) {
                    const auto value = u[c * shape.rows + j];
                    if (c / width == 1) {
                        failures += value != 0;
                        continue;
                    }
                    double sum = 0, mass = 0;
                    for (int k = 0; k < shape.k; ++k) {
                        const double p = bf16(a[j * shape.k + k]) * bf16(x[c * shape.k + k]);
                        sum += p;
                        mass += std::fabs(p);
                    }
                    worst = std::max(worst, mass);
                    got.push_back(bf16(value));
                    ref.push_back(sum);
                }
            }
            const auto label = "gated shrink [" + std::to_string(shape.rows) + "," + std::to_string(shape.k) +
                               "] width " + std::to_string(width);
            failures += compare(label, got, ref, 1.0 / 256.0, worst * 4.0e-6);
            // A selected column must also keep the exact shrink bits under the standalone schedule.
            ops::lora_shrink(xt, weight, ut, nullptr);
            test::cuda_synchronize();
            std::vector<std::uint16_t> expected(u.size());
            u_d.copy_to_host(expected.data(), expected.size() * 2);
            std::fill_n(expected.begin() + width * shape.rows, width * shape.rows, std::uint16_t{0});
            failures += compare_bits(label + " mixed lanes", u.data(), expected.data(), u.size());
            // An always-on adapter's rows, the first ones of each module, stay in the column left out.
            const int modules = shape.rows % 64 == 0 ? 4 : shape.rows % 48 == 0 ? 3 : 1, own = shape.rows / modules;
            gated.always      = {modules == 1 ? 0 : own, {own / 2 + 1, 0, own, 3}};
            ops::lora_shrink(xt, gated, ut, nullptr);
            test::cuda_synchronize();
            std::vector<std::uint16_t> kept(u.size());
            u_d.copy_to_host(kept.data(), kept.size() * 2);
            ops::lora_shrink(xt, weight, ut, nullptr);
            test::cuda_synchronize();
            u_d.copy_to_host(expected.data(), expected.size() * 2);
            for (int c = width; c < 2 * width; ++c) {
                for (int j = 0; j < shape.rows; ++j) {
                    if (j % own >= gated.always.always[j / own]) { expected[static_cast<std::size_t>(c) * shape.rows + j] = 0; }
                }
            }
            failures += compare_bits(label + " with always-on rows", kept.data(), expected.data(), kept.size());
        }
        std::vector<std::uint16_t> widest;
        for (const std::int32_t t : widths) {
            Tensor xt(x_d.data(), DType::BF16, {shape.k, t});
            Tensor ut(u_d.data(), DType::BF16, {shape.rows, t});
            ops::lora_shrink(xt, weight, ut, nullptr);
            test::cuda_synchronize();
            std::vector<std::uint16_t> u(static_cast<std::size_t>(shape.rows) * t);
            u_d.copy_to_host(u.data(), u.size() * 2);
            const std::string label =
                "lora_shrink [" + std::to_string(shape.rows) + "," + std::to_string(shape.k) + "] T=" + std::to_string(t);
            // The oracle on a sample of columns (every column at small T).
            const std::int32_t step    = t <= 64 ? 1 : 37;
            const std::int32_t sampled = (t + step - 1) / step;
            const std::size_t count    = static_cast<std::size_t>(sampled) * shape.rows;
            std::vector<double> got(count), ref(count), mass(count);
            test::parallel_ranges(sampled, test::host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t s = begin; s < end; ++s) {
                    const std::int64_t c = s * step;
                    for (std::int32_t j = 0; j < shape.rows; ++j) {
                        double sum = 0.0, abs_sum = 0.0;
                        for (std::int32_t k = 0; k < shape.k; ++k) {
                            const double p = bf16(a[static_cast<std::size_t>(j) * shape.k + k]) *
                                             bf16(x[static_cast<std::size_t>(c) * shape.k + k]);
                            sum += p;
                            abs_sum += std::fabs(p);
                        }
                        const std::size_t i = static_cast<std::size_t>(s) * shape.rows + j;
                        got[i]              = bf16(u[static_cast<std::size_t>(c) * shape.rows + j]);
                        ref[i]              = sum;
                        mass[i]             = abs_sum;
                    }
                }
            });
            // BF16 storage (2^-8 relative, both roundings) plus FP32 accumulation over the chain and the sums.
            double worst_mass = 0.0;
            for (const double m : mass) { worst_mass = std::max(worst_mass, m); }
            failures += compare(label, got, ref, 1.0 / 256.0, worst_mass * 4.0e-6);
            // Canonical bits: every column equals its bits in the widest call, whatever the width or schedule.
            if (t == widths[std::size(widths) - 1]) { widest = u; }
        }
        for (const std::int32_t t : widths) {
            Tensor xt(x_d.data(), DType::BF16, {shape.k, t});
            Tensor ut(u_d.data(), DType::BF16, {shape.rows, t});
            ops::lora_shrink(xt, weight, ut, nullptr);
            test::cuda_synchronize();
            std::vector<std::uint16_t> u(static_cast<std::size_t>(shape.rows) * t);
            u_d.copy_to_host(u.data(), u.size() * 2);
            failures += compare_bits("lora_shrink canonical bits [" + std::to_string(shape.rows) + "," +
                                         std::to_string(shape.k) + "] T=" + std::to_string(t),
                                     u.data(), widest.data(), u.size());
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// One adapted parent: B [rows, rank] and U [u_rows, T] (BF16), the segments, and the FP64 term per element.
struct Term {
    std::int32_t rows = 0, rank = 32, u_rows = 0;
    std::vector<std::uint16_t> b, u;
    ops::LoraAddend addend;
    // The FP64 term (sum over j of B[row, j] U[j, token], times the segment's scale; 0 on an unadapted segment) of
    // every row and token, column-major: computed once, since every policy and width of a check reads the same values.
    std::vector<double> values;

    double value(std::int32_t row, std::int32_t token) const {
        return values[static_cast<std::size_t>(token) * rows + row];
    }
};

Term make_term(std::int32_t rows, std::int32_t u_rows, std::int32_t max_tokens, std::uint32_t seed,
               std::initializer_list<ops::LoraSegment> segments, test::GuardedDeviceBuffer& b_d,
               test::GuardedDeviceBuffer& u_d, std::int32_t rank = 32) {
    Term term;
    term.rows   = rows;
    term.rank   = rank;
    term.u_rows = u_rows;
    term.b      = random_bf16(static_cast<std::size_t>(rows) * term.rank, seed, -0.05F, 0.05F);
    term.u      = random_bf16(static_cast<std::size_t>(u_rows) * max_tokens, seed + 1, -3.0F, 3.0F);
    b_d.copy_from_host(term.b.data(), term.b.size() * 2);
    u_d.copy_from_host(term.u.data(), term.u.size() * 2);
    term.addend.b        = b_d.data();
    term.addend.rank     = term.rank;
    term.addend.u        = u_d.data();
    term.addend.u_rows   = u_rows;
    term.addend.segments = 0;
    for (const ops::LoraSegment& s : segments) { term.addend.segment[term.addend.segments++] = s; }
    std::vector<double> b_value(term.b.size()), u_value(term.u.size());
    for (std::size_t i = 0; i < b_value.size(); ++i) { b_value[i] = bf16(term.b[i]); }
    for (std::size_t i = 0; i < u_value.size(); ++i) { u_value[i] = bf16(term.u[i]); }
    term.values.assign(static_cast<std::size_t>(rows) * max_tokens, 0.0);
    test::parallel_ranges(max_tokens, test::host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t token = begin; token < end; ++token) {
            int s = 0;
            for (std::int32_t row = 0; row < rows; ++row) {
                while (s + 1 < term.addend.segments && row >= term.addend.segment[s].row_end) { ++s; }
                const ops::LoraSegment& seg = term.addend.segment[s];
                if (seg.u_offset < 0) { continue; }
                const double* b_row = &b_value[static_cast<std::size_t>(row) * rank];
                const double* u_col = &u_value[static_cast<std::size_t>(token) * u_rows + seg.u_offset];
                double sum          = 0.0;
                for (std::int32_t j = 0; j < rank; ++j) { sum += b_row[j] * u_col[j]; }
                term.values[static_cast<std::size_t>(token) * rows + row] = sum * seg.scale;
            }
        }
    });
    return term;
}

// gdn_gating_proj's LoRA form (the 27B's Gated DeltaNet control, 48 heads over 5120 inputs): a and b plus their terms
// before the gates, against FP64 (the projection over the represented h and W, the term over the represented B and U,
// then g = -exp(A_log) softplus(a + dt_bias) and beta = sigmoid(b)); and the column invariance its one schedule
// promises (every column's g and beta bits equal those of the widest call). a's rows take rank r over U rows [0, r) at
// scale 2, b's over [r, 2r) at 0.5; a second check leaves b unadapted (its gate is then the plain projection's).
int check_gating_terms(std::int32_t rank, bool adapt_b) {
    constexpr std::int32_t heads = 48, k = 5120, rows = 2 * heads;
    constexpr std::int32_t kMax  = 300;
    int failures                 = 0;
    const auto w = random_bf16(static_cast<std::size_t>(rows) * k, 71U + rank, -0.02F, 0.02F); // a rows, then b rows
    const auto h = random_bf16(static_cast<std::size_t>(k) * kMax, 72U, -2.0F, 2.0F);
    std::vector<float> a_log(heads), dt_bias(heads);
    for (std::int32_t i = 0; i < heads; ++i) {
        a_log[i]   = -1.0F + 0.05F * static_cast<float>(i);
        dt_bias[i] = 0.5F - 0.02F * static_cast<float>(i);
    }
    test::GuardedDeviceBuffer w_d(w.size() * 2), h_d(h.size() * 2), a_log_d(heads * 4), dt_d(heads * 4),
        g_d(static_cast<std::size_t>(heads) * kMax * 4), beta_d(static_cast<std::size_t>(heads) * kMax * 4),
        b_d(static_cast<std::size_t>(rows) * rank * 2), u_d(static_cast<std::size_t>(2 * rank) * kMax * 2);
    w_d.copy_from_host(w.data(), w.size() * 2);
    h_d.copy_from_host(h.data(), h.size() * 2);
    a_log_d.copy_from_host(a_log.data(), heads * 4);
    dt_d.copy_from_host(dt_bias.data(), heads * 4);
    const Term term = make_term(rows, 2 * rank, kMax, 73U + rank,
                                {{heads, 0, 2.0F}, {rows, adapt_b ? rank : -1, adapt_b ? 0.5F : 0.0F}}, b_d, u_d, rank);
    Weight ab{};
    ab.qtype           = QType::BF16;
    ab.layout          = QuantLayout::Contiguous;
    ab.payload         = w_d.data();
    ab.payload_bytes   = static_cast<std::uint64_t>(rows) * k * 2;
    ab.qdata           = w_d.data();
    ab.ndim            = 2;
    ab.shape[0]        = rows;
    ab.shape[1]        = k;
    ab.padded_shape[0] = rows;
    ab.padded_shape[1] = k;
    ab.n               = rows;
    ab.k               = k;
    // The FP64 projections and their mass (the FP32 accumulation's error scale).
    std::vector<double> projection(static_cast<std::size_t>(rows) * kMax), mass(projection.size());
    test::parallel_ranges(kMax, test::host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t t = begin; t < end; ++t) {
            for (std::int32_t r = 0; r < rows; ++r) {
                double sum = 0.0, abs_sum = 0.0;
                for (std::int32_t j = 0; j < k; ++j) {
                    const double p = bf16(w[static_cast<std::size_t>(r) * k + j]) * bf16(h[static_cast<std::size_t>(t) * k + j]);
                    sum += p;
                    abs_sum += std::fabs(p);
                }
                projection[static_cast<std::size_t>(t) * rows + r] = sum + term.value(r, static_cast<std::int32_t>(t));
                mass[static_cast<std::size_t>(t) * rows + r]       = abs_sum + std::fabs(term.value(r, static_cast<std::int32_t>(t)));
            }
        }
    });
    const auto softplus = [](double v) { return std::max(v, 0.0) + std::log1p(std::exp(-std::fabs(v))); };
    const auto sigmoid  = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    // The same B held as two parts (split at 16, the Gated DeltaNet input site's when a loop update shares it): every
    // width's g and beta must be the one-array term's bits.
    constexpr std::int32_t split = 16;
    const std::int32_t rest      = rank - split;
    std::vector<std::uint16_t> first(static_cast<std::size_t>(rows) * split), second(static_cast<std::size_t>(rows) * rest);
    for (std::int32_t row = 0; row < rows; ++row) {
        std::copy_n(&term.b[static_cast<std::size_t>(row) * rank], split, &first[static_cast<std::size_t>(row) * split]);
        std::copy_n(&term.b[static_cast<std::size_t>(row) * rank + split], rest,
                    &second[static_cast<std::size_t>(row) * rest]);
    }
    test::GuardedDeviceBuffer first_d(first.size() * 2), second_d(second.size() * 2);
    first_d.copy_from_host(first.data(), first.size() * 2);
    second_d.copy_from_host(second.data(), second.size() * 2);
    ops::LoraAddend two_part = term.addend;
    two_part.b               = first_d.data();
    two_part.b2              = second_d.data();
    two_part.split           = split;
    std::vector<float> widest_g, widest_beta;
    for (const std::int32_t t : {kMax, 1, 2, 7, 8, 9, 32, 33, 64, 100}) {
        Tensor ht(h_d.data(), DType::BF16, {k, t});
        Tensor a_log_t(a_log_d.data(), DType::FP32, {heads});
        Tensor dt_t(dt_d.data(), DType::FP32, {heads});
        Tensor gt(g_d.data(), DType::FP32, {heads, t}), bt(beta_d.data(), DType::FP32, {heads, t});
        ops::gdn_gating_proj(ht, ab, a_log_t, dt_t, term.addend, gt, bt, nullptr);
        test::cuda_synchronize();
        std::vector<float> g(static_cast<std::size_t>(heads) * t), beta(g.size());
        g_d.copy_to_host(g.data(), g.size() * 4);
        beta_d.copy_to_host(beta.data(), beta.size() * 4);
        const std::string label = "gdn gating lora r" + std::to_string(rank) + (adapt_b ? "" : " a only") + " T=" + std::to_string(t);
        {
            ops::gdn_gating_proj(ht, ab, a_log_t, dt_t, two_part, gt, bt, nullptr);
            test::cuda_synchronize();
            std::vector<float> split_g(g.size()), split_beta(g.size());
            g_d.copy_to_host(split_g.data(), split_g.size() * 4);
            beta_d.copy_to_host(split_beta.data(), split_beta.size() * 4);
            if (std::memcmp(g.data(), split_g.data(), g.size() * 4) != 0 ||
                std::memcmp(beta.data(), split_beta.data(), beta.size() * 4) != 0) {
                std::cerr << label << ": the two-part B's bits differ from the one array's\n";
                ++failures;
            }
        }
        if (t == kMax) {
            // The oracle (every column of the widest call): the gates' slopes bound the FP32 projection's error.
            std::vector<double> got_g(g.size()), ref_g(g.size()), got_b(g.size()), ref_b(g.size()), slack_g(g.size()),
                slack_b(g.size());
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t i = 0; i < heads; ++i) {
                    const std::size_t o  = static_cast<std::size_t>(c) * heads + i;
                    const double a       = projection[static_cast<std::size_t>(c) * rows + i];
                    const double b       = projection[static_cast<std::size_t>(c) * rows + heads + i];
                    const double decay   = std::exp(static_cast<double>(a_log[i]));
                    got_g[o]             = g[o];
                    ref_g[o]             = -decay * softplus(a + dt_bias[i]);
                    got_b[o]             = beta[o];
                    ref_b[o]             = sigmoid(b);
                    slack_g[o] = decay * 4.0e-6 * mass[static_cast<std::size_t>(c) * rows + i] + 4.0e-6 * std::fabs(ref_g[o]);
                    slack_b[o] = 0.25 * 4.0e-6 * mass[static_cast<std::size_t>(c) * rows + heads + i] + 4.0e-6;
                }
            }
            // The criteria's absolute parts carry the per-element slack (compare takes one magnitude vector).
            for (std::size_t o = 0; o < got_g.size(); ++o) {
                if (!(std::fabs(got_g[o] - ref_g[o]) <= slack_g[o])) {
                    std::cerr << label << " g: element " << o << " got " << got_g[o] << " reference " << ref_g[o] << '\n';
                    ++failures;
                    break;
                }
            }
            for (std::size_t o = 0; o < got_b.size(); ++o) {
                if (!(std::fabs(got_b[o] - ref_b[o]) <= slack_b[o])) {
                    std::cerr << label << " beta: element " << o << " got " << got_b[o] << " reference " << ref_b[o] << '\n';
                    ++failures;
                    break;
                }
            }
            widest_g    = g;
            widest_beta = beta;
        } else if (std::memcmp(g.data(), widest_g.data(), g.size() * 4) != 0 ||
                   std::memcmp(beta.data(), widest_beta.data(), beta.size() * 4) != 0) {
            std::cerr << label << ": a column's bits differ from the widest call's\n";
            ++failures;
        }
    }
    return failures;
}

// The weight's codes zeroed (every decoded value 0: Q4/Q5 codes are the nibble's two's complement, with the Q5 high
// plane zeroed too); scales and divisors kept.
qw::PackedWeight zero_weight(QType qtype, std::int32_t n, std::int32_t k, qw::PatternedWeightOptions options) {
    auto packed = qw::make_patterned_weight(qtype, n, k, 4242U, options);
    std::fill(packed.payload.begin(), packed.payload.begin() + static_cast<std::ptrdiff_t>(packed.code_plane_bytes), 0);
    if (packed.high_plane_bytes != 0) {
        const auto high = packed.payload.begin() + static_cast<std::ptrdiff_t>(packed.high_plane_offset);
        std::fill(high, high + static_cast<std::ptrdiff_t>(packed.high_plane_bytes), 0);
    }
    return packed;
}

// Every route boundary of the adapted Ops' formats: NVFP4/FP8 decode, small-T and tile widths; the groupwise
// routes' (Q5 split2 1-4, sliced 5-160, MMA 65-96 and 161-256, ring 257+ with its narrow tail; Q4 gate/up GEMV 1,
// small-T 2-32, Materialized 33-95 / 169-192 / 224, ring 96+; the Q4/Q5 attention pair 1-12, mixed 13-64, ring and
// pair tiles above; 257 and 385 columns split the FP8 A8 gate/up and attention tiles' K in their last wave).
const std::int32_t kWidths[] = {1,  2,  3,  4,   5,   8,   9,   12,  13,  16,  17,  24,  32,  33,
                                48, 64, 65, 96,  97,  128, 129, 160, 177, 224, 256, 257, 385, 513, 1000};
constexpr std::int32_t kMaxWidth = 1000;

const char* policy_name(ops::LinearPolicy policy) {
    switch (policy) {
    case ops::LinearPolicy::A16Only: return "A16Only";
    case ops::LinearPolicy::AllowA8: return "AllowA8";
    case ops::LinearPolicy::AllowA4: return "AllowA4";
    case ops::LinearPolicy::A16ColumnInvariant: return "A16ColumnInvariant";
    case ops::LinearPolicy::AllowA4Residual: return "AllowA4Residual";
    case ops::LinearPolicy::AllowA8Residual: return "AllowA8Residual";
    case ops::LinearPolicy::A8Only: return "A8Only";
    }
    return "?";
}

int check_linear_add_terms(QType qtype, std::int32_t k, qw::PatternedWeightOptions options,
                           std::initializer_list<ops::LinearPolicy> policies, std::int32_t rank = 32) {
    constexpr std::int32_t n = 5120;
    int failures             = 0;
    const auto packed        = zero_weight(qtype, n, k, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(n) * rank * 2),
        u_d(static_cast<std::size_t>(rank) * kMaxWidth * 2);
    const Term term = make_term(n, rank, kMaxWidth, 900U + k + rank, {{n, 0, 2.0F}}, b_d, u_d, rank);
    const auto residual0 = random_bf16(static_cast<std::size_t>(n) * kMaxWidth, 33U, -4.0F, 4.0F);
    const auto x         = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 34U, -1.0F, 1.0F);
    test::GuardedDeviceBuffer x_d(x.size() * 2), r_d(residual0.size() * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        for (const ops::LinearRoutes routes :
             {ops::LinearRoutes::Exact, ops::LinearRoutes::WideDownTile, ops::LinearRoutes::Q5KSplit}) {
            if (routes == ops::LinearRoutes::WideDownTile && !(qtype == QType::NVFP4 && k == 17408)) { continue; }
            if (routes == ops::LinearRoutes::Q5KSplit && qtype != QType::Q5_G64_FP16) { continue; }
            WorkspaceArena workspace(
                std::max<std::size_t>(ops::linear_add_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth), 256));
            for (const std::int32_t t : kWidths) {
                r_d.copy_from_host(residual0.data(), static_cast<std::size_t>(n) * t * 2);
                Tensor xt(x_d.data(), DType::BF16, {k, t});
                Tensor rt(r_d.data(), DType::BF16, {n, t});
                ops::linear_add(xt, weight, rt, policy, workspace, nullptr, routes, &term.addend);
                test::cuda_synchronize();
                std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * t);
                r_d.copy_to_host(out.data(), out.size() * 2);
                std::vector<double> got(out.size()), ref(out.size()), magnitude(out.size());
                for (std::int32_t c = 0; c < t; ++c) {
                    for (std::int32_t row = 0; row < n; ++row) {
                        const std::size_t i = static_cast<std::size_t>(c) * n + row;
                        const double value  = term.value(row, c);
                        got[i]              = bf16(out[i]);
                        ref[i]              = bf16(residual0[i]) + value;
                        magnitude[i] = std::max({std::fabs(bf16(residual0[i])), std::fabs(value), std::fabs(ref[i])});
                    }
                }
                // BF16 roundings relative to the larger operand: the sum's, and on the routes that store the
                // projection in BF16 before the residual's add (the Q5 ring), the projection's; plus the term's
                // FP32 / BF16-U arithmetic.
                failures += compare("linear_add term " + std::string(policy_name(policy)) +
                                        (routes == ops::LinearRoutes::Exact          ? ""
                                         : routes == ops::LinearRoutes::WideDownTile ? " wide"
                                                                                     : " ksplit") +
                                        " K=" +
                                        std::to_string(k) + " qtype=" + std::to_string(static_cast<int>(qtype)) +
                                        " r=" + std::to_string(rank) + " T=" + std::to_string(t),
                                    got, ref, 1.0 / 128.0, 1.0e-4, &magnitude);
            }
        }
    }
    return failures;
}

int check_linear_swiglu_terms(QType qtype, qw::PatternedWeightOptions options,
                              std::initializer_list<ops::LinearPolicy> policies,
                              ops::LinearRoutes routes = ops::LinearRoutes::Exact, std::int32_t rank = 32) {
    constexpr std::int32_t n = 34816, k = 5120, half = n / 2;
    int failures      = 0;
    const auto packed = zero_weight(qtype, n, k, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(n) * rank * 2),
        u_d(static_cast<std::size_t>(2 * rank) * kMaxWidth * 2);
    // Gate rows take U rows 0 .. rank - 1 at scale 2, up rows the next rank at scale 0.5.
    const Term term = make_term(n, 2 * rank, kMaxWidth, 77U + rank, {{half, 0, 2.0F}, {n, rank, 0.5F}}, b_d, u_d, rank);
    const auto x = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 35U, -1.0F, 1.0F);
    test::GuardedDeviceBuffer x_d(x.size() * 2), y_d(static_cast<std::size_t>(half) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        WorkspaceArena workspace(std::max<std::size_t>(
            ops::linear_swiglu_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth, routes), 256));
        for (const std::int32_t t : kWidths) {
            Tensor xt(x_d.data(), DType::BF16, {k, t});
            Tensor yt(y_d.data(), DType::BF16, {half, t});
            ops::linear_swiglu(xt, weight, yt, policy, workspace, nullptr, routes, &term.addend);
            test::cuda_synchronize();
            std::vector<std::uint16_t> out(static_cast<std::size_t>(half) * t);
            y_d.copy_to_host(out.data(), out.size() * 2);
            // The Q4 release route's Materialized widths store gate and up in BF16 (2^-9 relative each) before the
            // SwiGLU, whose relative sensitivity to the gate is |1 + g (1 - sigmoid(g))| (above 1 for negative
            // gates): their bound is 2^-8 (that sensitivity + 2), twice the first-order sum of the gate's, up's and
            // output's roundings; every other route keeps 1/128 of |ref|.
            const bool materialized = qtype == QType::Q4_G64_FP16 && policy == ops::LinearPolicy::A16Only &&
                                      ((t >= 33 && t <= 95) || (t >= 169 && t <= 192) || t == 224);
            std::vector<double> got(out.size()), ref(out.size()), magnitude(out.size());
            test::parallel_ranges(t, test::host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t c = begin; c < end; ++c) {
                    for (std::int32_t row = 0; row < half; ++row) {
                        const std::size_t i = static_cast<std::size_t>(c) * half + row;
                        const double g      = term.value(row, static_cast<std::int32_t>(c));
                        const double u      = term.value(half + row, static_cast<std::int32_t>(c));
                        const double sigmoid     = 1.0 / (1.0 + std::exp(-g));
                        const double sensitivity = std::fabs(1.0 + g * (1.0 - sigmoid));
                        got[i]       = bf16(out[i]);
                        ref[i]       = g * sigmoid * u;
                        magnitude[i] =
                            std::fabs(ref[i]) * (materialized ? std::max(1.0, (sensitivity + 2.0) / 2.0) : 1.0);
                    }
                }
            });
            failures += compare("linear_swiglu term " + std::string(policy_name(policy)) +
                                    (routes == ops::LinearRoutes::Exact ? "" : " w4a8") + " qtype=" +
                                    std::to_string(static_cast<int>(qtype)) + " r=" + std::to_string(rank) +
                                    " T=" + std::to_string(t),
                                got, ref, 1.0 / 128.0, 1.0e-4, &magnitude);
        }
    }
    return failures;
}

int check_attention_terms(QType qtype, qw::PatternedWeightOptions options,
                          std::initializer_list<ops::LinearPolicy> policies, std::int32_t rank = 32) {
    constexpr std::int32_t n = 14336, k = 5120, qw_rows = 6144, kv = 1024;
    int failures      = 0;
    const auto packed = zero_weight(qtype, n, k, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(n) * rank * 2),
        u_d(static_cast<std::size_t>(2 * rank) * kMaxWidth * 2);
    // Query and gate rows share q_proj's U rows 0 .. rank - 1 (scale 2); key is not adapted (must stay exactly 0); value
    // takes the next rank U rows (scale 1.5).
    const Term term = make_term(n, 2 * rank, kMaxWidth, 99U + rank,
                                {{qw_rows, 0, 2.0F}, {qw_rows + kv, -1, 0.0F}, {2 * qw_rows + kv, 0, 2.0F},
                                 {n, rank, 1.5F}},
                                b_d, u_d, rank);
    const auto x = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 36U, -1.0F, 1.0F);
    test::GuardedDeviceBuffer x_d(x.size() * 2), q_d(static_cast<std::size_t>(qw_rows) * kMaxWidth * 2),
        g_d(static_cast<std::size_t>(qw_rows) * kMaxWidth * 2), k_d(static_cast<std::size_t>(kv) * kMaxWidth * 2),
        v_d(static_cast<std::size_t>(kv) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        WorkspaceArena workspace(std::max<std::size_t>(
            ops::attn_input_proj_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth), 256));
        for (const std::int32_t t : kWidths) {
            Tensor xt(x_d.data(), DType::BF16, {k, t});
            Tensor q(q_d.data(), DType::BF16, {qw_rows, t}), g(g_d.data(), DType::BF16, {qw_rows, t});
            Tensor kk(k_d.data(), DType::BF16, {kv, t}), v(v_d.data(), DType::BF16, {kv, t});
            ops::attn_input_proj(xt, weight, q, g, kk, v, policy, workspace, nullptr, &term.addend);
            test::cuda_synchronize();
            const auto read = [&](test::GuardedDeviceBuffer& d, std::int32_t rows) {
                std::vector<std::uint16_t> h(static_cast<std::size_t>(rows) * t);
                d.copy_to_host(h.data(), h.size() * 2);
                return h;
            };
            const auto qh = read(q_d, qw_rows), gh = read(g_d, qw_rows), kh = read(k_d, kv), vh = read(v_d, kv);
            std::vector<double> got, ref;
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t r = 0; r < qw_rows; ++r) {
                    got.push_back(bf16(qh[static_cast<std::size_t>(c) * qw_rows + r]));
                    ref.push_back(term.value(r, c));
                    got.push_back(bf16(gh[static_cast<std::size_t>(c) * qw_rows + r]));
                    ref.push_back(term.value(qw_rows + kv + r, c));
                }
                for (std::int32_t r = 0; r < kv; ++r) {
                    got.push_back(bf16(kh[static_cast<std::size_t>(c) * kv + r]));
                    ref.push_back(0.0);
                    got.push_back(bf16(vh[static_cast<std::size_t>(c) * kv + r]));
                    ref.push_back(term.value(2 * qw_rows + kv + r, c));
                }
            }
            failures += compare("attn_input_proj term " + std::string(policy_name(policy)) + " qtype=" +
                                    std::to_string(static_cast<int>(qtype)) + " r=" + std::to_string(rank) +
                                    " T=" + std::to_string(t),
                                got, ref, 1.0 / 128.0, 1.0e-4);
        }
    }
    return failures;
}

// The paired groupwise projection (Q4 query/key, Q5 gate/value): the term over the single parent's logical rows.
int check_paired_attention_terms(std::initializer_list<ops::LinearPolicy> policies, std::int32_t rank = 32) {
    constexpr std::int32_t n = 14336, k = 5120, qw_rows = 6144, kv = 1024;
    int failures             = 0;
    const auto first         = zero_weight(QType::Q4_G64_FP16, qw_rows + kv, k, {});
    const auto second        = zero_weight(QType::Q5_G64_FP16, qw_rows + kv, k, {});
    test::GuardedDeviceBuffer w0_d(first.payload.size()), w1_d(second.payload.size());
    w0_d.copy_from_host(first.payload.data(), first.payload.size());
    w1_d.copy_from_host(second.payload.data(), second.payload.size());
    const Weight w0 = first.device_weight(w0_d.data());
    const Weight w1 = second.device_weight(w1_d.data());
    test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(n) * rank * 2),
        u_d(static_cast<std::size_t>(2 * rank) * kMaxWidth * 2);
    // As check_attention_terms: query and gate share U rows 0 .. rank - 1, key unadapted, value the next rank rows.
    const Term term = make_term(n, 2 * rank, kMaxWidth, 101U + rank,
                                {{qw_rows, 0, 2.0F}, {qw_rows + kv, -1, 0.0F}, {2 * qw_rows + kv, 0, 2.0F},
                                 {n, rank, 1.5F}},
                                b_d, u_d, rank);
    const auto x = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 37U, -1.0F, 1.0F);
    test::GuardedDeviceBuffer x_d(x.size() * 2), q_d(static_cast<std::size_t>(qw_rows) * kMaxWidth * 2),
        g_d(static_cast<std::size_t>(qw_rows) * kMaxWidth * 2), k_d(static_cast<std::size_t>(kv) * kMaxWidth * 2),
        v_d(static_cast<std::size_t>(kv) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        for (const std::int32_t t : kWidths) {
            Tensor xt(x_d.data(), DType::BF16, {k, t});
            Tensor q(q_d.data(), DType::BF16, {qw_rows, t}), g(g_d.data(), DType::BF16, {qw_rows, t});
            Tensor kk(k_d.data(), DType::BF16, {kv, t}), v(v_d.data(), DType::BF16, {kv, t});
            ops::attn_input_proj(xt, w0, w1, q, g, kk, v, policy, nullptr, &term.addend);
            test::cuda_synchronize();
            const auto read = [&](test::GuardedDeviceBuffer& d, std::int32_t rows) {
                std::vector<std::uint16_t> h(static_cast<std::size_t>(rows) * t);
                d.copy_to_host(h.data(), h.size() * 2);
                return h;
            };
            const auto qh = read(q_d, qw_rows), gh = read(g_d, qw_rows), kh = read(k_d, kv), vh = read(v_d, kv);
            std::vector<double> got, ref;
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t r = 0; r < qw_rows; ++r) {
                    got.push_back(bf16(qh[static_cast<std::size_t>(c) * qw_rows + r]));
                    ref.push_back(term.value(r, c));
                    got.push_back(bf16(gh[static_cast<std::size_t>(c) * qw_rows + r]));
                    ref.push_back(term.value(qw_rows + kv + r, c));
                }
                for (std::int32_t r = 0; r < kv; ++r) {
                    got.push_back(bf16(kh[static_cast<std::size_t>(c) * kv + r]));
                    ref.push_back(0.0);
                    got.push_back(bf16(vh[static_cast<std::size_t>(c) * kv + r]));
                    ref.push_back(term.value(2 * qw_rows + kv + r, c));
                }
            }
            failures += compare("paired attn_input_proj term " + std::string(policy_name(policy)) +
                                    " r=" + std::to_string(rank) + " T=" + std::to_string(t),
                                got, ref, 1.0 / 128.0, 1.0e-4);
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// A trained adapter's initial state (B = 0, PEFT's init) on non-zero weights: the adapter instance of every route
// must return the no-adapter call's bits (the term is +0 and the kernel's own arithmetic is unchanged). Each Op is
// called with and without the addend at every width; a difference names the route's width.
enum class TermOp { LinearAdd, SwiGlu, Attention };

int check_zero_term_identity(TermOp op, QType qtype, std::int32_t n, std::int32_t k, qw::PatternedWeightOptions options,
                             std::initializer_list<ops::LinearPolicy> policies, ops::LinearRoutes routes) {
    int failures       = 0;
    const auto packed  = qw::make_patterned_weight(qtype, n, k, 77U, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    // Rows of every segment kind: the term's B is zero, U random.
    const std::int32_t u_rows = 64;
    test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(n) * 32 * 2), u_d(static_cast<std::size_t>(u_rows) * kMaxWidth * 2);
    std::vector<std::uint16_t> zeros(static_cast<std::size_t>(n) * 32, 0);
    b_d.copy_from_host(zeros.data(), zeros.size() * 2);
    const auto u = random_bf16(static_cast<std::size_t>(u_rows) * kMaxWidth, 501U, -3.0F, 3.0F);
    u_d.copy_from_host(u.data(), u.size() * 2);
    ops::LoraAddend addend;
    addend.b      = b_d.data();
    addend.rank   = 32;
    addend.u      = u_d.data();
    addend.u_rows = u_rows;
    if (op == TermOp::Attention) {
        addend.segments = 4;
        addend.segment  = {ops::LoraSegment{6144, 0, 2.0F}, ops::LoraSegment{7168, 32, 2.0F},
                           ops::LoraSegment{13312, 0, 2.0F}, ops::LoraSegment{14336, 32, 2.0F}};
    } else if (op == TermOp::SwiGlu) {
        addend.segments = 2;
        addend.segment  = {ops::LoraSegment{n / 2, 0, 2.0F}, ops::LoraSegment{n, 32, 0.5F}, {}, {}};
    } else {
        addend.segments = 1;
        addend.segment  = {ops::LoraSegment{n, 0, 2.0F}, {}, {}, {}};
    }
    const auto x        = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 503U, -1.0F, 1.0F);
    const auto residual = random_bf16(static_cast<std::size_t>(5120) * kMaxWidth, 505U, -2.0F, 2.0F);
    const std::int32_t out_rows = op == TermOp::SwiGlu ? n / 2 : n;
    test::GuardedDeviceBuffer x_d(x.size() * 2), y_d(static_cast<std::size_t>(out_rows) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    // linear_add also runs on a cancelling residual, minus the projection's own BF16 output: the sum then keeps the
    // product's low bits, so an epilogue that rounds the product where the no-adapter kernel fuses it into the
    // residual's add (one FMA) shows in most elements instead of a few.
    std::vector<std::uint16_t> cancel;
    if (op == TermOp::LinearAdd) {
        const ops::LinearPolicy policy = *policies.begin();
        WorkspaceArena workspace(
            std::max<std::size_t>(ops::linear_add_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth), 256));
        cancel.assign(static_cast<std::size_t>(n) * kMaxWidth, 0);
        y_d.copy_from_host(cancel.data(), cancel.size() * 2);
        Tensor xt(x_d.data(), DType::BF16, {k, kMaxWidth});
        Tensor yt(y_d.data(), DType::BF16, {n, kMaxWidth});
        ops::linear_add(xt, weight, yt, policy, workspace, nullptr, routes, nullptr);
        test::cuda_synchronize();
        y_d.copy_to_host(cancel.data(), cancel.size() * 2);
        for (std::uint16_t& bits : cancel) { bits ^= 0x8000U; }
    }
    for (const ops::LinearPolicy policy : policies) {
        const std::size_t capacity =
            op == TermOp::LinearAdd ? ops::linear_add_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth)
            : op == TermOp::SwiGlu  ? ops::linear_swiglu_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth, routes)
                                    : ops::attn_input_proj_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        for (int pass = 0; pass < (op == TermOp::LinearAdd ? 2 : 1); ++pass)
        for (const std::int32_t t : kWidths) {
            std::vector<std::uint16_t> outputs[2];
            for (int with = 0; with < 2; ++with) {
                const ops::LoraAddend* term = with != 0 ? &addend : nullptr;
                Tensor xt(x_d.data(), DType::BF16, {k, t});
                if (op == TermOp::LinearAdd) {
                    y_d.copy_from_host(pass == 0 ? residual.data() : cancel.data(), static_cast<std::size_t>(n) * t * 2);
                    Tensor yt(y_d.data(), DType::BF16, {n, t});
                    ops::linear_add(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else if (op == TermOp::SwiGlu) {
                    Tensor yt(y_d.data(), DType::BF16, {out_rows, t});
                    ops::linear_swiglu(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else {
                    // q, gate, k, v in one buffer: [6144 | 6144 | 1024 | 1024] x t.
                    auto* base = static_cast<std::uint16_t*>(y_d.data());
                    Tensor q(base, DType::BF16, {6144, t}), g(base + 6144 * t, DType::BF16, {6144, t});
                    Tensor kk(base + 12288 * t, DType::BF16, {1024, t}), v(base + 13312 * t, DType::BF16, {1024, t});
                    ops::attn_input_proj(xt, weight, q, g, kk, v, policy, workspace, nullptr, term);
                }
                test::cuda_synchronize();
                outputs[with].resize(static_cast<std::size_t>(out_rows) * t);
                y_d.copy_to_host(outputs[with].data(), outputs[with].size() * 2);
            }
            failures += compare_bits(std::string(op == TermOp::LinearAdd ? "linear_add" : op == TermOp::SwiGlu
                                                                                ? "linear_swiglu"
                                                                                : "attn_input_proj") +
                                         " zero-B identity " + (pass == 1 ? "cancelling " : "") + policy_name(policy) +
                                         " qtype=" +
                                         std::to_string(static_cast<int>(qtype)) + " K=" + std::to_string(k) +
                                         " T=" + std::to_string(t),
                                     outputs[1].data(), outputs[0].data(), outputs[0].size());
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// The wide class against the narrow one: a rank-32 term (random B and U) and the same term zero-padded to rank 128
// (B's columns 32-127 zero, U's rows 32-127 of each segment random) run the narrow and the wide instances of every
// route; the chain over the padded rank adds exact zeros, so both must give the same bits, on non-zero weights, at
// every width.
int check_padded_term_identity(TermOp op, QType qtype, std::int32_t n, std::int32_t k,
                               qw::PatternedWeightOptions options, std::initializer_list<ops::LinearPolicy> policies,
                               ops::LinearRoutes routes) {
    constexpr std::int32_t kNarrow = 32, kWide = 128;
    int failures      = 0;
    const auto packed = qw::make_patterned_weight(qtype, n, k, 79U, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    // Segments in rank units: their U offsets are 0 or 1 rank (-1: unadapted).
    std::vector<std::pair<std::int32_t, std::int32_t>> segments; // (row_end, u_offset in ranks)
    float scales[4] = {2.0F, 2.0F, 2.0F, 1.5F};
    if (op == TermOp::Attention) {
        segments = {{6144, 0}, {7168, -1}, {13312, 0}, {14336, 1}};
    } else if (op == TermOp::SwiGlu) {
        segments = {{n / 2, 0}, {n, 1}};
        scales[1] = 0.5F;
    } else {
        segments = {{n, 0}};
    }
    const std::int32_t slots = op == TermOp::LinearAdd ? 1 : 2;
    const auto b32 = random_bf16(static_cast<std::size_t>(n) * kNarrow, 601U, -0.05F, 0.05F);
    const auto u32 = random_bf16(static_cast<std::size_t>(slots * kNarrow) * kMaxWidth, 603U, -3.0F, 3.0F);
    const auto pad = random_bf16(static_cast<std::size_t>(slots * kWide) * kMaxWidth, 605U, -3.0F, 3.0F);
    std::vector<std::uint16_t> b128(static_cast<std::size_t>(n) * kWide, 0), u128(pad);
    for (std::int32_t row = 0; row < n; ++row) {
        std::copy_n(&b32[static_cast<std::size_t>(row) * kNarrow], kNarrow, &b128[static_cast<std::size_t>(row) * kWide]);
    }
    for (std::int32_t token = 0; token < kMaxWidth; ++token) {
        for (std::int32_t s = 0; s < slots; ++s) {
            std::copy_n(&u32[static_cast<std::size_t>(token) * slots * kNarrow + s * kNarrow], kNarrow,
                        &u128[static_cast<std::size_t>(token) * slots * kWide + s * kWide]);
        }
    }
    test::GuardedDeviceBuffer b32_d(b32.size() * 2), u32_d(u32.size() * 2), b128_d(b128.size() * 2), u128_d(u128.size() * 2);
    b32_d.copy_from_host(b32.data(), b32.size() * 2);
    u32_d.copy_from_host(u32.data(), u32.size() * 2);
    b128_d.copy_from_host(b128.data(), b128.size() * 2);
    u128_d.copy_from_host(u128.data(), u128.size() * 2);
    const auto addend_of = [&](std::int32_t rank, test::GuardedDeviceBuffer& b_d, test::GuardedDeviceBuffer& u_d) {
        ops::LoraAddend addend;
        addend.b      = b_d.data();
        addend.rank   = rank;
        addend.u      = u_d.data();
        addend.u_rows = slots * rank;
        for (std::size_t s = 0; s < segments.size(); ++s) {
            const auto [row_end, slot] = segments[s];
            addend.segment[s] = ops::LoraSegment{row_end, slot < 0 ? -1 : slot * rank, slot < 0 ? 0.0F : scales[s]};
        }
        addend.segments = static_cast<std::int32_t>(segments.size());
        return addend;
    };
    const ops::LoraAddend narrow = addend_of(kNarrow, b32_d, u32_d), wide = addend_of(kWide, b128_d, u128_d);
    const auto x        = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 607U, -1.0F, 1.0F);
    const auto residual = random_bf16(static_cast<std::size_t>(5120) * kMaxWidth, 609U, -2.0F, 2.0F);
    const std::int32_t out_rows = op == TermOp::SwiGlu ? n / 2 : n;
    test::GuardedDeviceBuffer x_d(x.size() * 2), y_d(static_cast<std::size_t>(out_rows) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        const std::size_t capacity =
            op == TermOp::LinearAdd ? ops::linear_add_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth)
            : op == TermOp::SwiGlu  ? ops::linear_swiglu_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth, routes)
                                    : ops::attn_input_proj_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        for (const std::int32_t t : kWidths) {
            std::vector<std::uint16_t> outputs[2];
            for (int with = 0; with < 2; ++with) {
                const ops::LoraAddend* term = with != 0 ? &wide : &narrow;
                Tensor xt(x_d.data(), DType::BF16, {k, t});
                if (op == TermOp::LinearAdd) {
                    y_d.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
                    Tensor yt(y_d.data(), DType::BF16, {n, t});
                    ops::linear_add(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else if (op == TermOp::SwiGlu) {
                    Tensor yt(y_d.data(), DType::BF16, {out_rows, t});
                    ops::linear_swiglu(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else {
                    auto* base = static_cast<std::uint16_t*>(y_d.data());
                    Tensor q(base, DType::BF16, {6144, t}), g(base + 6144 * t, DType::BF16, {6144, t});
                    Tensor kk(base + 12288 * t, DType::BF16, {1024, t}), v(base + 13312 * t, DType::BF16, {1024, t});
                    ops::attn_input_proj(xt, weight, q, g, kk, v, policy, workspace, nullptr, term);
                }
                test::cuda_synchronize();
                outputs[with].resize(static_cast<std::size_t>(out_rows) * t);
                y_d.copy_to_host(outputs[with].data(), outputs[with].size() * 2);
            }
            failures += compare_bits(std::string(op == TermOp::LinearAdd ? "linear_add" : op == TermOp::SwiGlu
                                                                                ? "linear_swiglu"
                                                                                : "attn_input_proj") +
                                         " rank 32 padded to 128 (wide = narrow) " + policy_name(policy) + " qtype=" +
                                         std::to_string(static_cast<int>(qtype)) + " K=" + std::to_string(k) +
                                         " T=" + std::to_string(t),
                                     outputs[1].data(), outputs[0].data(), outputs[0].size());
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// The two-part B against one array: a term of rank `rank` (random B and U) and the same term with B's columns
// [0, split) in one array and [split, rank) in another (LoraAddend::split) run the narrow or wide instances and the split
// ones of every route; the chain reads the same values in the same order, so both must give the same bits, on non-zero
// weights, at every width.
int check_split_term_identity(TermOp op, QType qtype, std::int32_t n, std::int32_t k,
                              qw::PatternedWeightOptions options, std::initializer_list<ops::LinearPolicy> policies,
                              ops::LinearRoutes routes, std::int32_t rank, std::int32_t split) {
    int failures      = 0;
    const auto packed = qw::make_patterned_weight(qtype, n, k, 81U, options);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    std::vector<std::pair<std::int32_t, std::int32_t>> segments; // (row_end, u_offset in ranks)
    float scales[4] = {2.0F, 2.0F, 2.0F, 1.5F};
    if (op == TermOp::Attention) {
        segments = {{6144, 0}, {7168, -1}, {13312, 0}, {14336, 1}};
    } else if (op == TermOp::SwiGlu) {
        segments = {{n / 2, 0}, {n, 1}};
        scales[1] = 0.5F;
    } else {
        segments = {{n, 0}};
    }
    const std::int32_t slots = op == TermOp::LinearAdd ? 1 : 2;
    const std::int32_t rest  = rank - split;
    const auto b = random_bf16(static_cast<std::size_t>(n) * rank, 611U, -0.05F, 0.05F);
    const auto u = random_bf16(static_cast<std::size_t>(slots * rank) * kMaxWidth, 613U, -3.0F, 3.0F);
    std::vector<std::uint16_t> first(static_cast<std::size_t>(n) * split), second(static_cast<std::size_t>(n) * rest);
    for (std::int32_t row = 0; row < n; ++row) {
        std::copy_n(&b[static_cast<std::size_t>(row) * rank], split, &first[static_cast<std::size_t>(row) * split]);
        std::copy_n(&b[static_cast<std::size_t>(row) * rank + split], rest, &second[static_cast<std::size_t>(row) * rest]);
    }
    test::GuardedDeviceBuffer b_d(b.size() * 2), u_d(u.size() * 2), first_d(first.size() * 2), second_d(second.size() * 2);
    b_d.copy_from_host(b.data(), b.size() * 2);
    u_d.copy_from_host(u.data(), u.size() * 2);
    first_d.copy_from_host(first.data(), first.size() * 2);
    second_d.copy_from_host(second.data(), second.size() * 2);
    ops::LoraAddend whole;
    whole.b      = b_d.data();
    whole.rank   = rank;
    whole.u      = u_d.data();
    whole.u_rows = slots * rank;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto [row_end, slot] = segments[s];
        whole.segment[s] = ops::LoraSegment{row_end, slot < 0 ? -1 : slot * rank, slot < 0 ? 0.0F : scales[s]};
    }
    whole.segments       = static_cast<std::int32_t>(segments.size());
    ops::LoraAddend parts = whole;
    parts.b               = first_d.data();
    parts.b2              = second_d.data();
    parts.split           = split;
    const auto x        = random_bf16(static_cast<std::size_t>(k) * kMaxWidth, 615U, -1.0F, 1.0F);
    const auto residual = random_bf16(static_cast<std::size_t>(5120) * kMaxWidth, 617U, -2.0F, 2.0F);
    const std::int32_t out_rows = op == TermOp::SwiGlu ? n / 2 : n;
    test::GuardedDeviceBuffer x_d(x.size() * 2), y_d(static_cast<std::size_t>(out_rows) * kMaxWidth * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    for (const ops::LinearPolicy policy : policies) {
        const std::size_t capacity =
            op == TermOp::LinearAdd ? ops::linear_add_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth)
            : op == TermOp::SwiGlu  ? ops::linear_swiglu_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth, routes)
                                    : ops::attn_input_proj_workspace_capacity_bytes(qtype, n, k, policy, 1, kMaxWidth);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        for (const std::int32_t t : kWidths) {
            std::vector<std::uint16_t> outputs[2];
            for (int with = 0; with < 2; ++with) {
                const ops::LoraAddend* term = with != 0 ? &parts : &whole;
                Tensor xt(x_d.data(), DType::BF16, {k, t});
                if (op == TermOp::LinearAdd) {
                    y_d.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
                    Tensor yt(y_d.data(), DType::BF16, {n, t});
                    ops::linear_add(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else if (op == TermOp::SwiGlu) {
                    Tensor yt(y_d.data(), DType::BF16, {out_rows, t});
                    ops::linear_swiglu(xt, weight, yt, policy, workspace, nullptr, routes, term);
                } else {
                    auto* base = static_cast<std::uint16_t*>(y_d.data());
                    Tensor q(base, DType::BF16, {6144, t}), g(base + 6144 * t, DType::BF16, {6144, t});
                    Tensor kk(base + 12288 * t, DType::BF16, {1024, t}), v(base + 13312 * t, DType::BF16, {1024, t});
                    ops::attn_input_proj(xt, weight, q, g, kk, v, policy, workspace, nullptr, term);
                }
                test::cuda_synchronize();
                outputs[with].resize(static_cast<std::size_t>(out_rows) * t);
                y_d.copy_to_host(outputs[with].data(), outputs[with].size() * 2);
            }
            failures += compare_bits(std::string(op == TermOp::LinearAdd ? "linear_add" : op == TermOp::SwiGlu
                                                                                ? "linear_swiglu"
                                                                                : "attn_input_proj") +
                                         " rank " + std::to_string(rank) + " split at " + std::to_string(split) +
                                         " (two-part B = one array) " + policy_name(policy) + " qtype=" +
                                         std::to_string(static_cast<int>(qtype)) + " K=" + std::to_string(k) +
                                         " T=" + std::to_string(t),
                                     outputs[1].data(), outputs[0].data(), outputs[0].size());
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// Non-zero weights under A16ColumnInvariant: every column's output bits are the same in every call width (a
// request's column sits at any batch position). The widest call runs first; each narrower call's columns are compared
// with the same columns of it. Each output is column-major (column c's rows at c * rows), so a call of t columns is
// the widest's first rows * t elements of each output.
int check_invariance() {
    int failures = 0;
    constexpr std::int32_t widths[] = {129, 96, 64, 33, 32, 31, 17, 16, 8, 5, 2, 1};
    constexpr std::int32_t kMax     = 129;
    // outputs: one host vector per output tensor, rows[i] rows each.
    const auto compare_widths = [&](const std::string& label, std::int32_t t, const std::vector<std::int32_t>& rows,
                                    const std::vector<std::vector<std::uint16_t>>& outputs,
                                    std::vector<std::vector<std::uint16_t>>& widest) {
        if (t == kMax) {
            widest = outputs;
            return;
        }
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            failures += compare_bits(label + " output " + std::to_string(i) + " T=" + std::to_string(t), outputs[i].data(),
                                     widest[i].data(), static_cast<std::size_t>(rows[i]) * t);
        }
    };
    const auto x                    = random_bf16(static_cast<std::size_t>(17408) * kMax, 55U, -1.0F, 1.0F);
    test::GuardedDeviceBuffer x_d(x.size() * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    const auto policy = ops::LinearPolicy::A16ColumnInvariant;
    // linear_add, NVFP4, FP8 and groupwise Q5, K 6144 and 17408.
    for (const QType qtype : {QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_F32, QType::Q5_G64_FP16}) {
        for (const std::int32_t k : {6144, 17408}) {
            // FP8 row-F32: the QAD recipe's attention output (K 6144) with its static activation scale.
            if (qtype == QType::FP8_E4M3FN_ROW_F32 && k != 6144) { continue; }
            qw::PatternedWeightOptions options;
            if (qtype == QType::NVFP4) { options = {.weight_scale_divisor = 0.125F, .input_scale_divisor = 3.5F}; }
            if (qtype == QType::FP8_E4M3FN_ROW_F32) { options = {.activation_scale = 1.0F / 256.0F}; }
            const auto packed = qw::make_patterned_weight(qtype, 5120, k, 5U, options);
            test::GuardedDeviceBuffer w_d(packed.payload.size());
            w_d.copy_from_host(packed.payload.data(), packed.payload.size());
            const Weight weight = packed.device_weight(w_d.data());
            test::GuardedDeviceBuffer b_d(5120 * 32 * 2), u_d(32 * kMax * 2), r_d(5120 * kMax * 2);
            const Term term = make_term(5120, 32, kMax, 3U, {{5120, 0, 2.0F}}, b_d, u_d);
            const auto residual = random_bf16(5120 * kMax, 8U, -2.0F, 2.0F);
            WorkspaceArena workspace(std::max<std::size_t>(
                ops::linear_add_workspace_capacity_bytes(qtype, 5120, k, policy, 1, kMax), 256));
            std::vector<std::vector<std::uint16_t>> widest;
            for (const std::int32_t t : widths) {
                r_d.copy_from_host(residual.data(), 5120 * static_cast<std::size_t>(t) * 2);
                Tensor xt(x_d.data(), DType::BF16, {k, t});
                Tensor rt(r_d.data(), DType::BF16, {5120, t});
                ops::linear_add(xt, weight, rt, policy, workspace, nullptr, ops::LinearRoutes::Exact, &term.addend);
                test::cuda_synchronize();
                std::vector<std::vector<std::uint16_t>> out(1, std::vector<std::uint16_t>(5120 * static_cast<std::size_t>(t)));
                r_d.copy_to_host(out[0].data(), out[0].size() * 2);
                compare_widths("linear_add invariance qtype=" + std::to_string(static_cast<int>(qtype)) + " K=" +
                                   std::to_string(k),
                               t, {5120}, out, widest);
            }
        }
    }
    // linear_swiglu NVFP4 and groupwise Q4.
    for (const QType qtype : {QType::NVFP4, QType::Q4_G64_FP16}) {
        qw::PatternedWeightOptions options;
        if (qtype == QType::NVFP4) { options = {.weight_scale_divisor = 1.0F, .input_scale_divisor = 6.0F}; }
        const auto packed = qw::make_patterned_weight(qtype, 34816, 5120, 6U, options);
        test::GuardedDeviceBuffer w_d(packed.payload.size());
        w_d.copy_from_host(packed.payload.data(), packed.payload.size());
        const Weight weight = packed.device_weight(w_d.data());
        test::GuardedDeviceBuffer b_d(34816 * 32 * 2), u_d(64 * kMax * 2), y_d(17408 * kMax * 2);
        const Term term = make_term(34816, 64, kMax, 4U, {{17408, 0, 2.0F}, {34816, 32, 0.5F}}, b_d, u_d);
        WorkspaceArena workspace(std::max<std::size_t>(
            ops::linear_swiglu_workspace_capacity_bytes(qtype, 34816, 5120, policy, 1, kMax), 256));
        std::vector<std::vector<std::uint16_t>> widest;
        for (const std::int32_t t : widths) {
            Tensor xt(x_d.data(), DType::BF16, {5120, t});
            Tensor yt(y_d.data(), DType::BF16, {17408, t});
            ops::linear_swiglu(xt, weight, yt, policy, workspace, nullptr, ops::LinearRoutes::Exact, &term.addend);
            test::cuda_synchronize();
            std::vector<std::vector<std::uint16_t>> out(1, std::vector<std::uint16_t>(17408 * static_cast<std::size_t>(t)));
            y_d.copy_to_host(out[0].data(), out[0].size() * 2);
            compare_widths("linear_swiglu invariance qtype=" + std::to_string(static_cast<int>(qtype)), t, {17408}, out,
                           widest);
        }
    }
    // attn_input_proj NVFP4 and FP8.
    for (const QType qtype : {QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_F32}) {
        qw::PatternedWeightOptions options;
        if (qtype == QType::NVFP4) { options = {.weight_scale_divisor = 1.0F, .input_scale_divisor = 6.0F}; }
        const auto packed = qw::make_patterned_weight(qtype, 14336, 5120, 7U, options);
        test::GuardedDeviceBuffer w_d(packed.payload.size());
        w_d.copy_from_host(packed.payload.data(), packed.payload.size());
        const Weight weight = packed.device_weight(w_d.data());
        test::GuardedDeviceBuffer b_d(14336 * 32 * 2), u_d(96 * kMax * 2), q_d(6144 * kMax * 2), g_d(6144 * kMax * 2),
            k_d(1024 * kMax * 2), v_d(1024 * kMax * 2);
        const Term term =
            make_term(14336, 96, kMax, 5U, {{6144, 0, 2.0F}, {7168, 32, 2.0F}, {13312, 0, 2.0F}, {14336, 64, 2.0F}},
                      b_d, u_d);
        WorkspaceArena workspace(std::max<std::size_t>(
            ops::attn_input_proj_workspace_capacity_bytes(qtype, 14336, 5120, policy, 1, kMax), 256));
        std::vector<std::vector<std::uint16_t>> widest;
        for (const std::int32_t t : widths) {
            Tensor xt(x_d.data(), DType::BF16, {5120, t});
            Tensor q(q_d.data(), DType::BF16, {6144, t}), g(g_d.data(), DType::BF16, {6144, t});
            Tensor kk(k_d.data(), DType::BF16, {1024, t}), v(v_d.data(), DType::BF16, {1024, t});
            ops::attn_input_proj(xt, weight, q, g, kk, v, policy, workspace, nullptr, &term.addend);
            test::cuda_synchronize();
            std::vector<std::vector<std::uint16_t>> out{std::vector<std::uint16_t>(6144 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(6144 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(1024 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(1024 * static_cast<std::size_t>(t))};
            q_d.copy_to_host(out[0].data(), out[0].size() * 2);
            g_d.copy_to_host(out[1].data(), out[1].size() * 2);
            k_d.copy_to_host(out[2].data(), out[2].size() * 2);
            v_d.copy_to_host(out[3].data(), out[3].size() * 2);
            compare_widths("attn_input_proj invariance qtype=" + std::to_string(static_cast<int>(qtype)), t,
                           {6144, 6144, 1024, 1024}, out, widest);
        }
    }
    // The paired groupwise projection.
    {
        const auto q4 = qw::make_patterned_weight(QType::Q4_G64_FP16, 7168, 5120, 8U);
        const auto q5 = qw::make_patterned_weight(QType::Q5_G64_FP16, 7168, 5120, 9U);
        test::GuardedDeviceBuffer w0_d(q4.payload.size()), w1_d(q5.payload.size());
        w0_d.copy_from_host(q4.payload.data(), q4.payload.size());
        w1_d.copy_from_host(q5.payload.data(), q5.payload.size());
        const Weight w0 = q4.device_weight(w0_d.data()), w1 = q5.device_weight(w1_d.data());
        test::GuardedDeviceBuffer b_d(14336 * 32 * 2), u_d(96 * kMax * 2), q_d(6144 * kMax * 2), g_d(6144 * kMax * 2),
            k_d(1024 * kMax * 2), v_d(1024 * kMax * 2);
        const Term term =
            make_term(14336, 96, kMax, 10U, {{6144, 0, 2.0F}, {7168, 32, 2.0F}, {13312, 0, 2.0F}, {14336, 64, 2.0F}},
                      b_d, u_d);
        std::vector<std::vector<std::uint16_t>> widest;
        for (const std::int32_t t : widths) {
            Tensor xt(x_d.data(), DType::BF16, {5120, t});
            Tensor q(q_d.data(), DType::BF16, {6144, t}), g(g_d.data(), DType::BF16, {6144, t});
            Tensor kk(k_d.data(), DType::BF16, {1024, t}), v(v_d.data(), DType::BF16, {1024, t});
            ops::attn_input_proj(xt, w0, w1, q, g, kk, v, policy, nullptr, &term.addend);
            test::cuda_synchronize();
            std::vector<std::vector<std::uint16_t>> out{std::vector<std::uint16_t>(6144 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(6144 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(1024 * static_cast<std::size_t>(t)),
                                                       std::vector<std::uint16_t>(1024 * static_cast<std::size_t>(t))};
            q_d.copy_to_host(out[0].data(), out[0].size() * 2);
            g_d.copy_to_host(out[1].data(), out[1].size() * 2);
            k_d.copy_to_host(out[2].data(), out[2].size() * 2);
            v_d.copy_to_host(out[3].data(), out[3].size() * 2);
            compare_widths("paired attn_input_proj invariance", t, {6144, 6144, 1024, 1024}, out, widest);
        }
    }
    return failures;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B's Dense8 adapter instances (its decode and verification calls): the Q8 GDN input [12288,2048] on its
// column-invariant route, the mixers' output [2048,4096], the shared expert's fused gate/up [1024,2048] (column
// invariant) and its down [2048,512], and the router's FP32 projection [256 + 1, 2048] with the shared expert's score
// row adapted. Each, at every width its instances serve:
//   1. zero weights: the output is the term alone (through the SwiGLU for gate/up), against the FP64 term; an
//      unadapted segment (u_offset < 0) and the router's expert rows stay exactly zero;
//   2. B = 0 on non-zero weights: the no-term call's bits (the instance keeps the route's own arithmetic);
//   3. a random term on non-zero weights: every column's bits in every width the forward takes the epilogue at (decode
//      and verification calls of up to 16 columns, every width where the route is column-invariant) as in the widest
//      such call;
//   4. the wide class on a rank-32 term padded to 128, and the two-part B (rank 48 split at 16), give the narrow /
//      one-array instances' bits.
enum class Q35Op { GdnInput, Output, SharedDown, SharedGateUp, Router };

struct Q35Problem {
    const char* name;
    Q35Op op;
    std::int32_t parent_rows, k;
    std::vector<std::int32_t> widths;
    // A column's bits do not depend on the call's width up to this width: the widths the reproducible route's
    // calls take across requests (decode rounds of at most eight rows; a verification round is one row's). Q8
    // [2048,4096]'s 1-8 column schedules share one 16-warp K reduction; 9-32 reduce over 8 warps (another
    // association, with or without a term), a width only one row's own verification call takes.
    std::int32_t invariant_max;
    // (row_end, U slot (< 0 unadapted), scale)
    std::vector<std::tuple<std::int32_t, std::int32_t, float>> segments;
};

// The output elements of a column (the router's FP32, the others' BF16) and the elements' FP64 value from their bits.
std::int32_t q35_out_rows(const Q35Problem& p) {
    return p.op == Q35Op::SharedGateUp ? p.parent_rows / 2 : p.parent_rows;
}
bool q35_fp32(const Q35Problem& p) { return p.op == Q35Op::Router; }

// One call of the problem's Op over t columns of x (device), with or without a term, on zero or patterned weights;
// returns the output's bits column-major [out_rows, t] (BF16 bits widened).
struct Q35Runner {
    const Q35Problem& p;
    std::optional<test::GuardedDeviceBuffer> x_d, y_d, w_d, w0_d, router_d, router0_d, score_d, score0_d;
    Weight weight{}, zero{};
    std::int32_t max_width = 0;

    Q35Runner(const Q35Problem& problem) : p(problem) {
        max_width = *std::max_element(p.widths.begin(), p.widths.end());
        const auto x = random_bf16(static_cast<std::size_t>(p.k) * max_width, 741U + p.k, -1.0F, 1.0F);
        x_d.emplace(x.size() * 2);
        x_d->copy_from_host(x.data(), x.size() * 2);
        y_d.emplace(static_cast<std::size_t>(p.parent_rows) * max_width * 4);
        if (p.op == Q35Op::Router) {
            const auto router = random_bf16(static_cast<std::size_t>(256) * p.k, 743U, -0.05F, 0.05F);
            const auto score  = random_bf16(static_cast<std::size_t>(p.k), 745U, -0.05F, 0.05F);
            const std::vector<std::uint16_t> zeros(router.size(), 0);
            router_d.emplace(router.size() * 2);
            router0_d.emplace(router.size() * 2);
            score_d.emplace(score.size() * 2);
            score0_d.emplace(score.size() * 2);
            router_d->copy_from_host(router.data(), router.size() * 2);
            router0_d->copy_from_host(zeros.data(), router.size() * 2);
            score_d->copy_from_host(score.data(), score.size() * 2);
            score0_d->copy_from_host(zeros.data(), score.size() * 2);
            return;
        }
        const auto packed = qw::make_patterned_weight(QType::Q8_G32_FP16, p.parent_rows, p.k, 747U);
        const auto empty  = zero_weight(QType::Q8_G32_FP16, p.parent_rows, p.k, {});
        w_d.emplace(packed.payload.size());
        w0_d.emplace(empty.payload.size());
        w_d->copy_from_host(packed.payload.data(), packed.payload.size());
        w0_d->copy_from_host(empty.payload.data(), empty.payload.size());
        weight = packed.device_weight(w_d->data());
        zero   = empty.device_weight(w0_d->data());
    }

    std::vector<std::uint32_t> run(bool zero_weights, std::int32_t t, const ops::LoraAddend* lora) {
        const Weight& w = zero_weights ? zero : weight;
        Tensor x(x_d->data(), DType::BF16, {p.k, t});
        const std::int32_t rows = q35_out_rows(p);
        switch (p.op) {
        case Q35Op::GdnInput: {
            WorkspaceArena ws(std::max<std::size_t>(
                ops::gdn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, p.parent_rows, p.k,
                                                             ops::LinearPolicy::A16ColumnInvariant, 1, max_width),
                256));
            auto* base = static_cast<std::uint16_t*>(y_d->data());
            Tensor qkv(base, DType::BF16, {8192, t}), z(base + static_cast<std::size_t>(8192) * t, DType::BF16, {4096, t});
            ops::gdn_input_proj(x, w, qkv, z, ops::LinearPolicy::A16ColumnInvariant, ws, nullptr,
                                ops::LinearRoutes::Exact, lora);
            break;
        }
        case Q35Op::Output:
        case Q35Op::SharedDown: {
            WorkspaceArena ws(std::max<std::size_t>(
                ops::linear_workspace_capacity_bytes(QType::Q8_G32_FP16, p.parent_rows, p.k, ops::LinearPolicy::A16Only,
                                                     1, max_width),
                256));
            Tensor y(y_d->data(), DType::BF16, {rows, t});
            ops::linear(x, w, y, ops::LinearPolicy::A16Only, ws, nullptr, ops::LinearRoutes::Exact, lora);
            break;
        }
        case Q35Op::SharedGateUp: {
            WorkspaceArena ws(256);
            Tensor y(y_d->data(), DType::BF16, {rows, t});
            ops::linear_swiglu(x, w, y, ops::LinearPolicy::A16ColumnInvariant, ws, nullptr, ops::LinearRoutes::Exact,
                               lora);
            break;
        }
        case Q35Op::Router: {
            Tensor router((zero_weights ? router0_d : router_d)->data(), DType::BF16, {p.k, 256});
            Tensor score((zero_weights ? score0_d : score_d)->data(), DType::BF16, {p.k, 1});
            const Tensor* weights[] = {&router, &score};
            Tensor y(y_d->data(), DType::FP32, {rows, t});
            if (lora != nullptr) {
                ops::projection_fp32(x, weights, y, *lora, nullptr);
            } else {
                ops::projection_fp32(x, weights, y, nullptr);
            }
            break;
        }
        }
        test::cuda_synchronize();
        std::vector<std::uint32_t> out(static_cast<std::size_t>(rows) * t);
        if (q35_fp32(p)) {
            y_d->copy_to_host(out.data(), out.size() * 4);
        } else {
            std::vector<std::uint16_t> half(out.size());
            if (p.op == Q35Op::GdnInput) {
                // qkv's columns then z's: interleave to [12288, t] column-major.
                std::vector<std::uint16_t> raw(out.size());
                y_d->copy_to_host(raw.data(), raw.size() * 2);
                for (std::int32_t c = 0; c < t; ++c) {
                    std::copy_n(&raw[static_cast<std::size_t>(c) * 8192], 8192, &half[static_cast<std::size_t>(c) * rows]);
                    std::copy_n(&raw[static_cast<std::size_t>(8192) * t + static_cast<std::size_t>(c) * 4096], 4096,
                                &half[static_cast<std::size_t>(c) * rows + 8192]);
                }
            } else {
                y_d->copy_to_host(half.data(), half.size() * 2);
            }
            for (std::size_t i = 0; i < out.size(); ++i) { out[i] = half[i]; }
        }
        return out;
    }

    double value(std::uint32_t bits) const {
        if (q35_fp32(p)) {
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }
        return bf16(static_cast<std::uint16_t>(bits));
    }
};

int compare_bits32(const std::string& label, const std::vector<std::uint32_t>& got, const std::vector<std::uint32_t>& ref,
                   std::size_t count) {
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (got[i] != ref[i] && differ++ == 0) { first = i; }
    }
    if (differ == 0) { return 0; }
    std::cerr << label << ": " << differ << " of " << count << " differ; first at " << first << " (" << got[first]
              << " vs " << ref[first] << ")\n";
    return 1;
}

// The problem's segments at `rank` (U slot s at s * rank).
ops::LoraAddend q35_addend(const Q35Problem& p, const void* b, const void* u, std::int32_t rank, std::int32_t slots) {
    ops::LoraAddend a;
    a.b      = b;
    a.rank   = rank;
    a.u      = u;
    a.u_rows = slots * rank;
    for (const auto& [row_end, slot, scale] : p.segments) {
        a.segment[static_cast<std::size_t>(a.segments++)] = {row_end, slot < 0 ? -1 : slot * rank, slot < 0 ? 0.0F : scale};
    }
    return a;
}

std::int32_t q35_slots(const Q35Problem& p) {
    std::int32_t slots = 0;
    for (const auto& segment : p.segments) { slots = std::max(slots, std::get<1>(segment) + 1); }
    return slots;
}

int check_q35_problem(const Q35Problem& p) {
    int failures = 0;
    Q35Runner runner(p);
    const std::int32_t rows = q35_out_rows(p), slots = q35_slots(p), maxw = runner.max_width;
    const std::string name  = p.name;
    // 1. Zero weights against the FP64 term, narrow and wide ranks.
    for (const std::int32_t rank : {16, 64, 128}) {
        std::vector<ops::LoraSegment> segments;
        for (const auto& [row_end, slot, scale] : p.segments) {
            segments.push_back({row_end, slot < 0 ? -1 : slot * rank, slot < 0 ? 0.0F : scale});
        }
        test::GuardedDeviceBuffer b_d(static_cast<std::size_t>(p.parent_rows) * rank * 2),
            u_d(static_cast<std::size_t>(slots * rank) * maxw * 2);
        Term term;
        {
            // make_term takes an initializer list: build the term by hand from the problem's segments.
            term.rows   = p.parent_rows;
            term.rank   = rank;
            term.u_rows = slots * rank;
            term.b      = random_bf16(static_cast<std::size_t>(p.parent_rows) * rank, 751U + rank, -0.05F, 0.05F);
            term.u      = random_bf16(static_cast<std::size_t>(term.u_rows) * maxw, 753U + rank, -3.0F, 3.0F);
            b_d.copy_from_host(term.b.data(), term.b.size() * 2);
            u_d.copy_from_host(term.u.data(), term.u.size() * 2);
            term.addend = q35_addend(p, b_d.data(), u_d.data(), rank, slots);
            term.values.assign(static_cast<std::size_t>(p.parent_rows) * maxw, 0.0);
            for (std::int32_t c = 0; c < maxw; ++c) {
                int s = 0;
                for (std::int32_t row = 0; row < p.parent_rows; ++row) {
                    while (s + 1 < term.addend.segments && row >= term.addend.segment[s].row_end) { ++s; }
                    const ops::LoraSegment& seg = term.addend.segment[s];
                    if (seg.u_offset < 0) { continue; }
                    double sum = 0.0;
                    for (std::int32_t j = 0; j < rank; ++j) {
                        sum += bf16(term.b[static_cast<std::size_t>(row) * rank + j]) *
                               bf16(term.u[static_cast<std::size_t>(c) * term.u_rows + seg.u_offset + j]);
                    }
                    term.values[static_cast<std::size_t>(c) * p.parent_rows + row] = sum * seg.scale;
                }
            }
        }
        for (const std::int32_t t : p.widths) {
            const std::vector<std::uint32_t> out = runner.run(true, t, &term.addend);
            std::vector<double> got(out.size()), ref(out.size());
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t row = 0; row < rows; ++row) {
                    const std::size_t i = static_cast<std::size_t>(c) * rows + row;
                    got[i]              = runner.value(out[i]);
                    if (p.op == Q35Op::SharedGateUp) {
                        const double g = term.value(row, c), u = term.value(rows + row, c);
                        ref[i]         = g / (1.0 + std::exp(-g)) * u;
                    } else {
                        ref[i] = term.value(row, c);
                    }
                }
            }
            // BF16 outputs: the output's rounding plus the term's FP32 / BF16-U arithmetic; FP32 outputs: the chain's
            // FP32 accumulation and the scale's product. Rows whose term is 0 must be exactly 0 either way.
            failures += compare(name + " term r=" + std::to_string(rank) + " T=" + std::to_string(t), got, ref,
                                q35_fp32(p) ? 1.0e-5 : 1.0 / 128.0, q35_fp32(p) ? 1.0e-7 : 1.0e-4);
        }
    }
    // 2. B = 0 on non-zero weights: the no-term call's bits.
    {
        const std::int32_t rank = 32;
        const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(p.parent_rows) * rank, 0);
        const auto u = random_bf16(static_cast<std::size_t>(slots * rank) * maxw, 757U, -3.0F, 3.0F);
        test::GuardedDeviceBuffer b_d(zeros.size() * 2), u_d(u.size() * 2);
        b_d.copy_from_host(zeros.data(), zeros.size() * 2);
        u_d.copy_from_host(u.data(), u.size() * 2);
        const ops::LoraAddend addend = q35_addend(p, b_d.data(), u_d.data(), rank, slots);
        for (const std::int32_t t : p.widths) {
            const auto with = runner.run(false, t, &addend), without = runner.run(false, t, nullptr);
            failures += compare_bits32(name + " zero-B identity T=" + std::to_string(t), with, without, with.size());
        }
    }
    // 3 and 4. A random term on non-zero weights: column invariance, the padded wide class and the two-part B.
    {
        const std::int32_t rank = 48, split = 16, padded = 128;
        const auto b = random_bf16(static_cast<std::size_t>(p.parent_rows) * rank, 761U, -0.05F, 0.05F);
        const auto u = random_bf16(static_cast<std::size_t>(slots * rank) * maxw, 763U, -3.0F, 3.0F);
        std::vector<std::uint16_t> first(static_cast<std::size_t>(p.parent_rows) * split),
            second(static_cast<std::size_t>(p.parent_rows) * (rank - split)),
            b_wide(static_cast<std::size_t>(p.parent_rows) * padded, 0);
        for (std::int32_t row = 0; row < p.parent_rows; ++row) {
            const std::size_t at = static_cast<std::size_t>(row) * rank;
            std::copy_n(&b[at], split, &first[static_cast<std::size_t>(row) * split]);
            std::copy_n(&b[at + split], rank - split, &second[static_cast<std::size_t>(row) * (rank - split)]);
            std::copy_n(&b[at], rank, &b_wide[static_cast<std::size_t>(row) * padded]);
        }
        // The padded U: each slot's rank rows, then random rows the zero columns of B multiply.
        auto u_wide = random_bf16(static_cast<std::size_t>(slots * padded) * maxw, 765U, -3.0F, 3.0F);
        for (std::int32_t c = 0; c < maxw; ++c) {
            for (std::int32_t s = 0; s < slots; ++s) {
                std::copy_n(&u[static_cast<std::size_t>(c) * slots * rank + static_cast<std::size_t>(s) * rank], rank,
                            &u_wide[static_cast<std::size_t>(c) * slots * padded + static_cast<std::size_t>(s) * padded]);
            }
        }
        test::GuardedDeviceBuffer b_d(b.size() * 2), u_d(u.size() * 2), first_d(first.size() * 2),
            second_d(second.size() * 2), bw_d(b_wide.size() * 2), uw_d(u_wide.size() * 2);
        b_d.copy_from_host(b.data(), b.size() * 2);
        u_d.copy_from_host(u.data(), u.size() * 2);
        first_d.copy_from_host(first.data(), first.size() * 2);
        second_d.copy_from_host(second.data(), second.size() * 2);
        bw_d.copy_from_host(b_wide.data(), b_wide.size() * 2);
        uw_d.copy_from_host(u_wide.data(), u_wide.size() * 2);
        const ops::LoraAddend whole = q35_addend(p, b_d.data(), u_d.data(), rank, slots);
        ops::LoraAddend parts       = whole;
        parts.b                     = first_d.data();
        parts.b2                    = second_d.data();
        parts.split                 = split;
        const ops::LoraAddend wide  = q35_addend(p, bw_d.data(), uw_d.data(), padded, slots);
        std::int32_t invariant_width = 0;
        for (const std::int32_t t : p.widths) {
            if (t <= p.invariant_max) { invariant_width = std::max(invariant_width, t); }
        }
        // Column invariance up to the problem's invariant width, with the term and without (the class the
        // reproducible route's calls stay in: the no-term call must keep it too, or the class is wrong).
        const std::vector<std::uint32_t> widest       = runner.run(false, invariant_width, &whole);
        const std::vector<std::uint32_t> widest_plain = runner.run(false, invariant_width, nullptr);
        for (const std::int32_t t : p.widths) {
            const auto narrow = runner.run(false, t, &whole);
            if (t <= p.invariant_max) {
                const std::string at = " T=" + std::to_string(t) + " (as at T=" + std::to_string(invariant_width) + ")";
                const auto plain     = runner.run(false, t, nullptr);
                failures += compare_bits32(name + " no-term column invariance" + at, plain, widest_plain, plain.size());
                failures += compare_bits32(name + " column invariance" + at, narrow, widest, narrow.size());
            }
            failures += compare_bits32(name + " two-part B = one array T=" + std::to_string(t),
                                       runner.run(false, t, &parts), narrow, narrow.size());
            failures += compare_bits32(name + " wide class = narrow T=" + std::to_string(t),
                                       runner.run(false, t, &wide), narrow, narrow.size());
        }
    }
    return failures;
}

int check_qwen4_35b() {
    const std::vector<Q35Problem> problems = {
        // qkv's first 4096 rows at slot 0, the next 4096 unadapted, z at slot 1.
        {"gdn_input_proj q8 [12288,2048]", Q35Op::GdnInput, 12288, 2048,
         {1, 2, 3, 5, 7, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64, 100}, 100,
         {{4096, 0, 2.0F}, {8192, -1, 0.0F}, {12288, 1, 0.5F}}},
        {"linear q8 [2048,4096]", Q35Op::Output, 2048, 4096,
         {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 40, 41, 48, 49, 56, 57, 64, 65, 100, 128}, 8, {{2048, 0, 2.0F}}},
        {"linear q8 [2048,512]", Q35Op::SharedDown, 2048, 512, {1, 2, 3, 4, 5, 8, 9, 12, 16}, 16, {{2048, 0, 2.0F}}},
        {"linear_swiglu q8 [1024,2048]", Q35Op::SharedGateUp, 1024, 2048, {1, 2, 3, 8, 9, 15, 16, 17, 40}, 40,
         {{512, 0, 2.0F}, {1024, 1, 0.5F}}},
        {"projection_fp32 router [257,2048]", Q35Op::Router, 257, 2048, {1, 2, 7, 8, 9, 16}, 16,
         {{256, -1, 0.0F}, {257, 0, 2.0F}}},
        // The 122B's: eight staged columns are 48 KiB of shared memory.
        {"projection_fp32 router [257,3072]", Q35Op::Router, 257, 3072, {1, 5, 6, 8, 9, 16}, 16, {{256, 0, 2.0F}, {257, 1, 0.5F}}},
    };
    int failures = 0;
    for (const Q35Problem& p : problems) {
        try {
            failures += check_q35_problem(p);
        } catch (const std::exception& error) {
            std::cerr << "lora test " << p.name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// 6. A prompt call's term after the rounding, in the epilogue of q8-dual-int8's two limbs or the staging ring
//    (linear_lora_rounded, gdn_input_proj_lora_rounded), against the composed route it replaces, linear() under the
//    same routes then lora_term_add on its output: every output bit, at Qwen4-35B-A3B's Q8 parents on those routes
//    ([2048,4096], the gate/up parent [1024,2048] in two segments, the GDN input parent [12288,2048] into qkv and z
//    with an unadapted segment, the shared down [2048,512] on the ring), ranks 16, 32 and 64 (kLoraRoundedMaxRank),
//    widths across the tail tiles and token slices, and a column holding an Inf (non-finite through both). B = 0
//    gives linear()'s bits but for its negative zeros (the add makes them +0, as lora_term_add's does). Where it is
//    registered (a wider adapter is not).
enum class RoundedOp { Linear, GdnInput };

struct RoundedProblem {
    const char* name;
    RoundedOp op;
    std::int32_t rows, k;
    // (row_end, U slot (< 0 unadapted), scale)
    std::vector<std::tuple<std::int32_t, std::int32_t, float>> segments;
    ops::LinearRoutes routes                = ops::LinearRoutes::Q8DualInt8;
    std::vector<std::int32_t> widths        = {1, 2, 37, 128, 300, 1000, 2048};
};

// The rows of each tensor the Op writes, in parent order.
std::vector<std::int32_t> rounded_parts(const RoundedProblem& p) {
    switch (p.op) {
    case RoundedOp::GdnInput: return {8192, 4096};
    case RoundedOp::Linear: break;
    }
    return {p.rows};
}

int check_rounded_problem(const RoundedProblem& p, std::int32_t rank) {
    const ops::LinearRoutes routes          = p.routes;
    const ops::LinearPolicy policy          = ops::LinearPolicy::A16Only;
    const std::vector<std::int32_t>& widths = p.widths;
    const std::int32_t kMaxT                = *std::max_element(widths.begin(), widths.end());
    std::int32_t slots = 0;
    for (const auto& s : p.segments) { slots = std::max(slots, std::get<1>(s) + 1); }
    const std::string name = std::string(p.name) + " rank " + std::to_string(rank);
    int failures           = 0;
    const auto packed = qw::make_patterned_weight(QType::Q8_G32_FP16, p.rows, p.k, 811U + p.rows);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    w_d.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(w_d.data());
    const std::vector<std::int32_t> part_rows = rounded_parts(p);
    // The parts' tensors, one after another (each [rows, T] contiguous at T <= kMaxT).
    test::GuardedDeviceBuffer y_d(static_cast<std::size_t>(p.rows) * kMaxT * 2);
    const auto part_tensors = [&](std::int32_t t) {
        std::vector<Tensor> parts;
        std::size_t at = 0;
        for (const std::int32_t n : part_rows) {
            parts.push_back(Tensor(static_cast<std::uint16_t*>(y_d.data()) + at, DType::BF16, {n, t}));
            at += static_cast<std::size_t>(n) * kMaxT;
        }
        return parts;
    };
    const bool registered =
        p.op == RoundedOp::Linear
            ? std::all_of(widths.begin(), widths.end(),
                          [&](std::int32_t t) {
                              return ops::linear_lora_rounded_supported(weight, t, policy, routes, rank);
                          })
            : ops::gdn_input_proj_lora_rounded_supported(weight.qtype, weight.n, weight.k, routes, rank);
    if (!registered) {
        std::cerr << name << ": not registered at every width checked\n";
        return 1;
    }
    auto x = random_bf16(static_cast<std::size_t>(p.k) * kMaxT, 813U + p.k, -1.0F, 1.0F);
    x[static_cast<std::size_t>(5) * p.k + 17] = 0x7F80; // +Inf in column 5
    const auto b = random_bf16(static_cast<std::size_t>(p.rows) * rank, 815U + rank, -0.05F, 0.05F);
    const auto u = random_bf16(static_cast<std::size_t>(slots) * rank * kMaxT, 817U + rank, -3.0F, 3.0F);
    const std::vector<std::uint16_t> zeros(b.size(), 0);
    test::GuardedDeviceBuffer x_d(x.size() * 2), b_d(b.size() * 2), b0_d(b.size() * 2), u_d(u.size() * 2),
        r_d(static_cast<std::size_t>(p.rows) * kMaxT * 2);
    x_d.copy_from_host(x.data(), x.size() * 2);
    b_d.copy_from_host(b.data(), b.size() * 2);
    b0_d.copy_from_host(zeros.data(), zeros.size() * 2);
    u_d.copy_from_host(u.data(), u.size() * 2);
    WorkspaceArena ws(std::max<std::size_t>(
        ops::linear_workspace_capacity_bytes(QType::Q8_G32_FP16, p.rows, p.k, policy, 1, kMaxT, routes), 256));
    const auto addend_of = [&](const void* bp) {
        ops::LoraAddend a;
        a.b      = bp;
        a.rank   = rank;
        a.u      = u_d.data();
        a.u_rows = slots * rank;
        for (const auto& [row_end, slot, scale] : p.segments) {
            a.segment[static_cast<std::size_t>(a.segments++)] = {row_end, slot < 0 ? -1 : slot * rank,
                                                                 slot < 0 ? 0.0F : scale};
        }
        return a;
    };
    const auto download = [&](test::GuardedDeviceBuffer& d, std::int32_t t) {
        test::cuda_synchronize();
        std::vector<std::uint16_t> out(static_cast<std::size_t>(p.rows) * t);
        d.copy_to_host(out.data(), out.size() * 2);
        return out;
    };
    // The Op under test with `term`, its parts gathered into the parent's [rows, T] order.
    const auto fused_with = [&](const Tensor& xt, std::int32_t t, const ops::LoraAddend& term) {
        std::vector<Tensor> parts = part_tensors(t);
        if (p.op == RoundedOp::Linear) {
            ops::linear_lora_rounded(xt, weight, parts[0], policy, ws, nullptr, routes, term);
        } else {
            ops::gdn_input_proj_lora_rounded(xt, weight, parts[0], parts[1], ws, nullptr, routes, term);
        }
        const std::vector<std::uint16_t> stored = download(y_d, kMaxT);
        std::vector<std::uint16_t> out(static_cast<std::size_t>(p.rows) * t);
        std::size_t at = 0, first_row = 0;
        for (const std::int32_t n : part_rows) {
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t r = 0; r < n; ++r) {
                    out[static_cast<std::size_t>(c) * p.rows + first_row + r] =
                        stored[at + static_cast<std::size_t>(c) * n + r];
                }
            }
            at += static_cast<std::size_t>(n) * kMaxT;
            first_row += n;
        }
        return out;
    };
    for (const std::int32_t t : widths) {
        const std::string at = name + " T=" + std::to_string(t);
        Tensor xt(x_d.data(), DType::BF16, {p.k, t}), r(r_d.data(), DType::BF16, {p.rows, t});
        // Composed: linear(), then lora_term_add on each adapted segment's rows.
        ops::linear(xt, weight, r, policy, ws, nullptr, routes);
        ops::LoraTermArgs args{};
        args.columns   = t;
        args.rank      = rank;
        std::int32_t begin = 0;
        for (const auto& [row_end, slot, scale] : p.segments) {
            if (slot >= 0) {
                args.targets[args.count++] = {
                    .b        = static_cast<const std::uint16_t*>(b_d.data()) + static_cast<std::size_t>(begin) * rank,
                    .u        = static_cast<const std::uint16_t*>(u_d.data()) + static_cast<std::size_t>(slot) * rank,
                    .y        = static_cast<std::uint16_t*>(r_d.data()) + begin,
                    .rows     = row_end - begin,
                    .y_stride = p.rows,
                    .scale    = scale,
                    .u_stride = slots * rank};
            }
            begin = row_end;
        }
        ops::lora_term_add(args, nullptr);
        const auto composed = download(r_d, t);
        const auto fused = fused_with(xt, t, addend_of(b_d.data()));
        std::size_t differ = 0, first = 0;
        for (std::size_t i = 0; i < fused.size(); ++i) {
            if (fused[i] != composed[i] && differ++ == 0) { first = i; }
        }
        if (differ != 0) {
            std::cerr << at << ": " << differ << " of " << fused.size() << " differ from the composed route; first at "
                      << first << " (" << fused[first] << " vs " << composed[first] << ")\n";
            ++failures;
        }
        // The Inf column: non-finite in both (checked above bit for bit; here that it is non-finite at all: q8-dual-int8
        // marks the column NaN, the ring's sums carry the Inf).
        if (t > 5 && (fused[static_cast<std::size_t>(5) * p.rows] & 0x7F80U) != 0x7F80U) {
            std::cerr << at << ": the Inf column's output is finite\n";
            ++failures;
        }
        // B = 0: linear()'s bits but for negative zeros, which become +0.
        ops::linear(xt, weight, r, policy, ws, nullptr, routes);
        const auto plain = download(r_d, t);
        const auto zeroed = fused_with(xt, t, addend_of(b0_d.data()));
        std::size_t moved = 0, other = 0;
        const auto nan = [](std::uint16_t v) { return (v & 0x7FFFU) > 0x7F80U; };
        for (std::size_t i = 0; i < zeroed.size(); ++i) {
            if (zeroed[i] == plain[i] || (nan(zeroed[i]) && nan(plain[i]))) { continue; }
            (plain[i] == 0x8000U && zeroed[i] == 0U ? moved : other) += 1;
        }
        if (other != 0) {
            std::cerr << at << ": B = 0 changed " << other << " outputs other than negative zeros\n";
            ++failures;
        }
        // The term moved each adapted segment (so the comparison above is not of two unadapted calls) and no other row:
        // a small term moves a large output by less than its BF16 unit, so some of each segment, not all.
        if (t == widths[std::min<std::size_t>(4, widths.size() - 1)]) {
            std::int32_t begin = 0;
            for (const auto& [row_end, slot, scale] : p.segments) {
                std::size_t changed = 0;
                for (std::int32_t c = 0; c < t; ++c) {
                    for (std::int32_t r = begin; r < row_end; ++r) {
                        const std::size_t i = static_cast<std::size_t>(c) * p.rows + r;
                        changed += fused[i] != plain[i] && !(nan(fused[i]) && nan(plain[i]));
                    }
                }
                const std::size_t total = static_cast<std::size_t>(row_end - begin) * t;
                if (slot >= 0 ? changed < total / 100 : changed != 0) {
                    std::cerr << at << ": rows " << begin << "-" << row_end << " (slot " << slot << "): the term changed "
                              << changed << " of " << total << " outputs\n";
                    ++failures;
                }
                begin = row_end;
            }
        }
    }
    return failures;
}

int check_rounded_linear() {
    int failures = 0;
    const std::vector<RoundedProblem> problems = {
        {"linear_lora_rounded q8 [2048,4096]", RoundedOp::Linear, 2048, 4096, {{2048, 0, 2.0F}}},
        {"linear_lora_rounded q8 [1024,2048] gate/up", RoundedOp::Linear, 1024, 2048, {{512, 0, 2.0F}, {1024, 1, 0.5F}}},
        {"gdn_input_proj_lora_rounded q8 [12288,2048]", RoundedOp::GdnInput, 12288, 2048,
         {{4096, 0, 2.0F}, {8192, -1, 0.0F}, {12288, 1, 0.5F}}},
        // The shared expert down on the staging ring (linear()'s Q8 route from 2,048 columns): under the prompt
        // routes, where q8-dual-int8 does not admit K 512, and under the exact ones.
        {"linear_lora_rounded q8 [2048,512] ring", RoundedOp::Linear, 2048, 512, {{2048, 0, 2.0F}},
         ops::LinearRoutes::Q8DualInt8, {2048, 2049, 2100, 2175, 2300, 4096}},
        {"linear_lora_rounded q8 [2048,512] ring exact", RoundedOp::Linear, 2048, 512, {{2048, 0, 2.0F}},
         ops::LinearRoutes::Exact, {2048, 3000}},
    };
    for (const RoundedProblem& p : problems) {
        for (const std::int32_t rank : {16, 32, 64}) {
            if ((p.rows >= 12288 || p.k == 512) && rank == 32) { continue; }
            try {
                failures += check_rounded_problem(p, rank);
            } catch (const std::exception& error) {
                std::cerr << "lora test " << p.name << " rank " << rank << ": " << error.what() << '\n';
                ++failures;
            }
        }
    }
    // Where it is not registered: the column-invariant policy, one limb, the MMA tiles below the ring's 2,048 columns,
    // an adapter wider than kLoraRoundedMaxRank (the next padded rank, 80, and the widest, 128).
    const auto packed = qw::make_patterned_weight(QType::Q8_G32_FP16, 2048, 512, 819U);
    test::GuardedDeviceBuffer w_d(packed.payload.size());
    const Weight down = packed.device_weight(w_d.data());
    const auto packed2 = qw::make_patterned_weight(QType::Q8_G32_FP16, 2048, 4096, 821U);
    test::GuardedDeviceBuffer w2_d(packed2.payload.size());
    const Weight out = packed2.device_weight(w2_d.data());
    using ops::LinearPolicy;
    using ops::LinearRoutes;
    if (ops::linear_lora_rounded_supported(down, 2047, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 16) ||
        ops::linear_lora_rounded_supported(down, 2048, LinearPolicy::A16ColumnInvariant, LinearRoutes::Exact, 16) ||
        ops::linear_lora_rounded_supported(out, 300, LinearPolicy::A16ColumnInvariant, LinearRoutes::Q8DualInt8, 16) ||
        ops::linear_lora_rounded_supported(out, 300, LinearPolicy::A16Only, LinearRoutes::Exact, 16) ||
        ops::linear_lora_rounded_supported(out, 300, LinearPolicy::A16Only, LinearRoutes::Q8Int8, 16)) {
        std::cerr << "linear_lora_rounded: registered where linear() takes neither q8-dual-int8's two limbs nor the "
                     "ring\n";
        ++failures;
    }
    if (!ops::linear_lora_rounded_supported(out, 300, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 64) ||
        !ops::linear_lora_rounded_supported(down, 2048, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 64) ||
        !ops::gdn_input_proj_lora_rounded_supported(QType::Q8_G32_FP16, 12288, 2048, LinearRoutes::Q8DualInt8, 64) ||
        !ops::gdn_input_proj_conv_prefill_lora_supported(QType::Q8_G32_FP16, 12288, 2048, 300,
                                                         LinearRoutes::Q8DualInt8, 64)) {
        std::cerr << "linear_lora_rounded / gdn_input_proj_lora_rounded / conv prefill: not registered at kLoraRoundedMaxRank\n";
        ++failures;
    }
    for (const std::int32_t wide : {80, ops::kLoraMaxRank}) {
        if (ops::linear_lora_rounded_supported(out, 300, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, wide) ||
            ops::linear_lora_rounded_supported(down, 2048, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, wide) ||
            ops::gdn_input_proj_lora_rounded_supported(QType::Q8_G32_FP16, 12288, 2048, LinearRoutes::Q8DualInt8,
                                                       wide) ||
            ops::gdn_input_proj_conv_prefill_lora_supported(QType::Q8_G32_FP16, 12288, 2048, 300,
                                                            LinearRoutes::Q8DualInt8, wide)) {
            std::cerr << "linear_lora_rounded / gdn_input_proj_lora_rounded / conv prefill: registered at rank " << wide << '\n';
            ++failures;
        }
    }
    return failures;
}

INFERNIX_OP_TEST(lora) {
    if (test::cuda_unavailable()) { return 0; }
    int failures = 0;
    using P      = ops::LinearPolicy;
    // Each check counts an exception as one failure and the run goes on (a refused profile names itself).
    const auto run = [&](const char* name, const auto& check) {
        try {
            failures += check();
        } catch (const std::exception& error) {
            std::cerr << "lora test " << name << ": " << error.what() << '\n';
            ++failures;
        }
    };
    // Non-unit divisors, so a term added after the projection's scale (instead of before) shows; and the QAD recipe's
    // multiplier form (ModelOpt's FP32 multiplier, run as NVFP4).
    const qw::PatternedWeightOptions nvfp4{.weight_scale_divisor = 0.125F, .input_scale_divisor = 3.5F};
    const qw::PatternedWeightOptions nvfp4_mul{.activation_scale = 0.0625F, .weight_multiplier = 3.0F};
    // FP8 row-F32 parents with a static activation scale, as the QAD recipe's (a per-token parent's A8 route serves
    // the 122B's K 3072 / 8192 only).
    const qw::PatternedWeightOptions fp8_static{.activation_scale = 1.0F / 256.0F};
    // `qwen4-35b` alone: that section only (the 35B's Dense8 instances).
    if (argc >= 2 && std::string(argv[1]) == "partial-shrink") {
        run("partial shrink", [&] { return check_partial_shrink(); });
        return failures == 0 ? 0 : 1;
    }
    if (argc >= 2 && std::string(argv[1]) == "qwen4-35b") {
        run("qwen4-35b", [&] { return check_qwen4_35b(); });
        run("rounded linear", [&] { return check_rounded_linear(); });
        return failures == 0 ? 0 : 1;
    }
    run("partial shrink", [&] { return check_partial_shrink(); });
    run("shrink", [&] { return check_shrink(); });
    run("qwen4-35b", [&] { return check_qwen4_35b(); });
    run("rounded linear", [&] { return check_rounded_linear(); });
    // The Gated DeltaNet control's adapted form (narrow and wide ranks, b adapted or not).
    for (const std::int32_t rank : {32, 128}) {
        run("gdn gating", [&] { return check_gating_terms(rank, true); });
    }
    run("gdn gating a only", [&] { return check_gating_terms(64, false); });
    // linear_add: NVFP4 down/output (every route), FP8 row-scaled (BF16 and FP32 row words).
    for (const std::int32_t k : {6144, 17408}) {
        run("linear_add nvfp4", [&] {
            return check_linear_add_terms(QType::NVFP4, k, nvfp4,
                                          {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
        });
        run("linear_add fp8 bf16", [&] {
            return check_linear_add_terms(QType::FP8_E4M3FN_ROW_BF16, k, {},
                                          {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
        });
    }
    run("linear_add fp8 f32", [&] {
        return check_linear_add_terms(QType::FP8_E4M3FN_ROW_F32, 6144, fp8_static,
                                      {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    });
    run("linear_add nvfp4 multiplier", [&] {
        return check_linear_add_terms(QType::NVFP4, 17408, nvfp4_mul,
                                      {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    });
    run("linear_swiglu nvfp4 multiplier", [&] {
        return check_linear_swiglu_terms(QType::NVFP4, nvfp4_mul,
                                         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    });
    run("linear_swiglu nvfp4", [&] {
        return check_linear_swiglu_terms(QType::NVFP4, nvfp4,
                                         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    });
    run("linear_swiglu fp8", [&] {
        return check_linear_swiglu_terms(QType::FP8_E4M3FN_ROW_BF16, {},
                                         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    });
    // The staged term operands at padded rank 16 (one k-step: PEFT's default r 8 and the common r 16) and beyond rank 32: 48 (an odd last k-step: one ldmatrix of two matrices) and 64 (the
    // largest; paired gate/up rows' two segments then take two passes on the A4 tile), on the routes that stage them
    // (NVFP4 / FP8 / Q4 / Q5 decode and small-T rows, the A4 tile).
    for (const std::int32_t rank : {16, 48, 64}) {
        run("linear_add nvfp4 rank", [&] {
            return check_linear_add_terms(QType::NVFP4, 17408, nvfp4, {P::A16Only, P::AllowA4}, rank);
        });
        run("linear_swiglu nvfp4 rank", [&] {
            return check_linear_swiglu_terms(QType::NVFP4, nvfp4, {P::A16Only, P::AllowA4}, ops::LinearRoutes::Exact,
                                             rank);
        });
        run("linear_add fp8 rank", [&] {
            return check_linear_add_terms(QType::FP8_E4M3FN_ROW_F32, 6144, fp8_static, {P::A16Only}, rank);
        });
        run("linear_add q5 rank", [&] { return check_linear_add_terms(QType::Q5_G64_FP16, 17408, {}, {P::A16Only}, rank); });
        run("linear_swiglu q4 rank", [&] {
            return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only}, ops::LinearRoutes::Exact, rank);
        });
    }
    // The wide class (padded rank 80 to 128): every route at 128 (nonzero factors past the narrow class's 64), and
    // 80 (an odd last k-step) and 96 (the Harness Hub super-adapter's) on the routes that stage the operands.
    run("linear_add nvfp4 wide", [&] {
        return check_linear_add_terms(QType::NVFP4, 17408, nvfp4,
                                      {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_add fp8 bf16 wide", [&] {
        return check_linear_add_terms(QType::FP8_E4M3FN_ROW_BF16, 6144, {},
                                      {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_add fp8 f32 wide", [&] {
        return check_linear_add_terms(QType::FP8_E4M3FN_ROW_F32, 6144, fp8_static,
                                      {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_add q5 wide", [&] {
        return check_linear_add_terms(QType::Q5_G64_FP16, 17408, {}, {P::A16Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_swiglu nvfp4 wide", [&] {
        return check_linear_swiglu_terms(QType::NVFP4, nvfp4,
                                         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant},
                                         ops::LinearRoutes::Exact, 128);
    });
    run("linear_swiglu fp8 wide", [&] {
        return check_linear_swiglu_terms(QType::FP8_E4M3FN_ROW_BF16, {},
                                         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant},
                                         ops::LinearRoutes::Exact, 128);
    });
    run("linear_swiglu q4 wide", [&] {
        return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only, P::A16ColumnInvariant},
                                         ops::LinearRoutes::Exact, 128);
    });
    run("linear_swiglu q4 w4a8 wide", [&] {
        return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only}, ops::LinearRoutes::Q4W4A8, 128);
    });
    run("attn nvfp4 wide", [&] {
        return check_attention_terms(QType::NVFP4, nvfp4, {P::A16Only, P::AllowA4, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("attn fp8 bf16 wide", [&] {
        return check_attention_terms(QType::FP8_E4M3FN_ROW_BF16, {},
                                     {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("attn fp8 f32 wide", [&] {
        return check_attention_terms(QType::FP8_E4M3FN_ROW_F32, fp8_static,
                                     {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("paired attn wide", [&] { return check_paired_attention_terms({P::A16Only, P::A16ColumnInvariant}, 128); });
    run("linear_add nvfp4 K6144 wide", [&] {
        return check_linear_add_terms(QType::NVFP4, 6144, nvfp4,
                                      {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_add fp8 bf16 K17408 wide", [&] {
        return check_linear_add_terms(QType::FP8_E4M3FN_ROW_BF16, 17408, {},
                                      {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant}, 128);
    });
    run("linear_add q5 K6144 wide", [&] {
        return check_linear_add_terms(QType::Q5_G64_FP16, 6144, {}, {P::A16Only, P::A16ColumnInvariant}, 128);
    });
    for (const std::int32_t rank : {80, 96, 112}) {
        run("linear_add nvfp4 wide rank", [&] {
            return check_linear_add_terms(QType::NVFP4, 17408, nvfp4, {P::A16Only, P::AllowA4}, rank);
        });
        run("linear_swiglu nvfp4 wide rank", [&] {
            return check_linear_swiglu_terms(QType::NVFP4, nvfp4, {P::A16Only, P::AllowA4}, ops::LinearRoutes::Exact,
                                             rank);
        });
        run("linear_add fp8 wide rank", [&] {
            return check_linear_add_terms(QType::FP8_E4M3FN_ROW_F32, 6144, fp8_static, {P::A16Only}, rank);
        });
        run("linear_add q5 wide rank", [&] {
            return check_linear_add_terms(QType::Q5_G64_FP16, 17408, {}, {P::A16Only}, rank);
        });
        run("linear_swiglu q4 wide rank", [&] {
            return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only}, ops::LinearRoutes::Exact, rank);
        });
    }
    run("attn nvfp4", [&] {
        return check_attention_terms(QType::NVFP4, nvfp4, {P::A16Only, P::AllowA4, P::A8Only, P::A16ColumnInvariant});
    });
    run("attn fp8 bf16", [&] {
        return check_attention_terms(QType::FP8_E4M3FN_ROW_BF16, {},
                                     {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    });
    run("attn fp8 f32", [&] {
        return check_attention_terms(QType::FP8_E4M3FN_ROW_F32, fp8_static,
                                     {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    });
    // The groupwise recipe: Q5 output and down (the release routes, q5-ksplit-mma, column-invariant), Q4 gate/up
    // (release, column-invariant, the q4-w4a8 opt-in), the Q4/Q5 attention pair.
    for (const std::int32_t k : {6144, 17408}) {
        run("linear_add q5", [&] {
            return check_linear_add_terms(QType::Q5_G64_FP16, k, {}, {P::A16Only, P::A16ColumnInvariant});
        });
    }
    run("linear_swiglu q4", [&] {
        return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only, P::A16ColumnInvariant});
    });
    run("linear_swiglu q4 w4a8", [&] {
        return check_linear_swiglu_terms(QType::Q4_G64_FP16, {}, {P::A16Only}, ops::LinearRoutes::Q4W4A8);
    });
    run("paired attn", [&] { return check_paired_attention_terms({P::A16Only, P::A16ColumnInvariant}); });
    run("invariance", [&] { return check_invariance(); });
    // Zero B on non-zero weights: the adapter instance returns the no-adapter bits (QAD's MLP and attention, the
    // other NVFP4 / FP8 recipes, the groupwise recipe).
    const auto zero = [&](const char* name, TermOp op, QType qtype, std::int32_t n, std::int32_t k,
                          qw::PatternedWeightOptions options, std::initializer_list<ops::LinearPolicy> policies,
                          ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
        run(name, [&] { return check_zero_term_identity(op, qtype, n, k, options, policies, routes); });
    };
    zero("zero-B swiglu nvfp4 mul", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4_mul,
         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    zero("zero-B down nvfp4 mul", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4_mul,
         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    zero("zero-B down nvfp4 wide", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4, {P::AllowA4},
         ops::LinearRoutes::WideDownTile);
    zero("zero-B down nvfp4", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4,
         {P::A16Only, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B o_proj nvfp4", TermOp::LinearAdd, QType::NVFP4, 5120, 6144, nvfp4,
         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B swiglu nvfp4", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4,
         {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B o_proj fp8 bf16", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_BF16, 5120, 6144, {},
         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B down fp8 bf16", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_BF16, 5120, 17408, {},
         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B attn fp8 f32", TermOp::Attention, QType::FP8_E4M3FN_ROW_F32, 14336, 5120, fp8_static,
         {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B o_proj fp8 f32", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_F32, 5120, 6144, fp8_static,
         {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B attn nvfp4", TermOp::Attention, QType::NVFP4, 14336, 5120, nvfp4,
         {P::A16Only, P::AllowA4, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B swiglu fp8", TermOp::SwiGlu, QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, {},
         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B attn fp8 bf16", TermOp::Attention, QType::FP8_E4M3FN_ROW_BF16, 14336, 5120, {},
         {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    zero("zero-B swiglu q4", TermOp::SwiGlu, QType::Q4_G64_FP16, 34816, 5120, {}, {P::A16Only, P::A16ColumnInvariant});
    zero("zero-B down q5", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only, P::A16ColumnInvariant});
    zero("zero-B down q5 ksplit", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only},
         ops::LinearRoutes::Q5KSplit);
    // The wide instances on a rank-32 term padded to 128 give the narrow instances' bits (every Op, format and route).
    const auto padded = [&](const char* name, TermOp op, QType qtype, std::int32_t n, std::int32_t k,
                            qw::PatternedWeightOptions options, std::initializer_list<ops::LinearPolicy> policies,
                            ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
        run(name, [&] { return check_padded_term_identity(op, qtype, n, k, options, policies, routes); });
    };
    padded("padded down nvfp4", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4,
           {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    padded("padded down nvfp4 wide tile", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4, {P::AllowA4},
           ops::LinearRoutes::WideDownTile);
    padded("padded o_proj fp8 bf16", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_BF16, 5120, 6144, {},
           {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    padded("padded o_proj fp8 f32", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_F32, 5120, 6144, fp8_static,
           {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    padded("padded swiglu nvfp4", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4,
           {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    padded("padded swiglu nvfp4 mul", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4_mul,
           {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    padded("padded swiglu fp8", TermOp::SwiGlu, QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, {},
           {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    padded("padded attn nvfp4", TermOp::Attention, QType::NVFP4, 14336, 5120, nvfp4,
           {P::A16Only, P::AllowA4, P::A8Only, P::A16ColumnInvariant});
    padded("padded attn fp8 f32", TermOp::Attention, QType::FP8_E4M3FN_ROW_F32, 14336, 5120, fp8_static,
           {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    padded("padded swiglu q4", TermOp::SwiGlu, QType::Q4_G64_FP16, 34816, 5120, {}, {P::A16Only, P::A16ColumnInvariant});
    padded("padded swiglu q4 w4a8", TermOp::SwiGlu, QType::Q4_G64_FP16, 34816, 5120, {}, {P::A16Only},
           ops::LinearRoutes::Q4W4A8);
    padded("padded down q5", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only, P::A16ColumnInvariant});
    padded("padded down q5 ksplit", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only},
           ops::LinearRoutes::Q5KSplit);
    // The split instances on a two-part B give the one-array instances' bits: rank 48 (against the narrow class) and
    // 112 (against the wide one), split at 16 (a loop adapter's rank beside a LoRA adapter's), every Op, format and
    // route.
    const auto split = [&](const char* name, TermOp op, QType qtype, std::int32_t n, std::int32_t k,
                           qw::PatternedWeightOptions options, std::initializer_list<ops::LinearPolicy> policies,
                           ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
        for (const std::int32_t rank : {48, 112}) {
            run((std::string(name) + " r" + std::to_string(rank)).c_str(),
                [&] { return check_split_term_identity(op, qtype, n, k, options, policies, routes, rank, 16); });
        }
    };
    split("split down nvfp4", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4,
          {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    split("split down nvfp4 wide tile", TermOp::LinearAdd, QType::NVFP4, 5120, 17408, nvfp4, {P::AllowA4},
          ops::LinearRoutes::WideDownTile);
    split("split o_proj nvfp4", TermOp::LinearAdd, QType::NVFP4, 5120, 6144, nvfp4,
          {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    split("split o_proj fp8 bf16", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_BF16, 5120, 6144, {},
          {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    split("split o_proj fp8 f32", TermOp::LinearAdd, QType::FP8_E4M3FN_ROW_F32, 5120, 6144, fp8_static,
          {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    split("split swiglu nvfp4", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4,
          {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A8Only, P::A16ColumnInvariant});
    split("split swiglu nvfp4 mul", TermOp::SwiGlu, QType::NVFP4, 34816, 5120, nvfp4_mul,
          {P::A16Only, P::AllowA4, P::AllowA4Residual, P::A16ColumnInvariant});
    split("split swiglu fp8", TermOp::SwiGlu, QType::FP8_E4M3FN_ROW_BF16, 34816, 5120, {},
          {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    split("split attn nvfp4", TermOp::Attention, QType::NVFP4, 14336, 5120, nvfp4,
          {P::A16Only, P::AllowA4, P::A8Only, P::A16ColumnInvariant});
    split("split attn fp8 f32", TermOp::Attention, QType::FP8_E4M3FN_ROW_F32, 14336, 5120, fp8_static,
          {P::A16Only, P::AllowA8, P::A8Only, P::A16ColumnInvariant});
    split("split attn fp8 bf16", TermOp::Attention, QType::FP8_E4M3FN_ROW_BF16, 14336, 5120, {},
          {P::A16Only, P::AllowA8, P::AllowA8Residual, P::A8Only, P::A16ColumnInvariant});
    split("split swiglu q4", TermOp::SwiGlu, QType::Q4_G64_FP16, 34816, 5120, {}, {P::A16Only, P::A16ColumnInvariant});
    split("split swiglu q4 w4a8", TermOp::SwiGlu, QType::Q4_G64_FP16, 34816, 5120, {}, {P::A16Only},
          ops::LinearRoutes::Q4W4A8);
    split("split down q5", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only, P::A16ColumnInvariant});
    split("split down q5 ksplit", TermOp::LinearAdd, QType::Q5_G64_FP16, 5120, 17408, {}, {P::A16Only},
          ops::LinearRoutes::Q5KSplit);
    return failures == 0 ? 0 : 1;
}
