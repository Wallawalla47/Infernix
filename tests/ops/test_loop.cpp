#include "core/arena.h"
#include "ops/op_family.h"
#include "infernix/ops/gdn_gating.h"
#include "infernix/ops/loop.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

// One BF16 rounding of the stored activation.
constexpr PointwiseCriterion bf16_store() { return {/*absolute*/ 2e-3, /*relative*/ 3.95e-3}; }

std::vector<float> uniform(std::size_t n, std::uint32_t seed, float lo, float hi, bool bf16 = false) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    if (bf16) { round_to_bf16(v); }
    return v;
}

// An FP32 result against its FP64 value: within 1e-5 of the summed magnitudes plus 1e-6.
int verify_sums(const std::string& label, const std::vector<double>& got,
                const std::vector<double>& expected, const std::vector<double>& magnitude) {
    int failures = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double limit = 1e-5 * magnitude[i] + 1e-6;
        if (!(std::abs(got[i] - expected[i]) <= limit)) {
            if (failures < 3) {
                std::cerr << label << ": element " << i << " is " << got[i] << ", expected "
                          << expected[i] << '\n';
            }
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}

struct Workspace {
    explicit Workspace(std::size_t bytes) : buffer(std::max<std::size_t>(bytes, 256)) {}
    DeviceBuffer buffer;
    WorkspaceArena arena() { return WorkspaceArena(DeviceSpan{buffer.p, buffer.bytes}); }
};

// --- lowrank_project ------------------------------------------------------------------------

int run_project(std::int32_t inputs, const std::vector<std::int32_t>& ranks, std::int32_t columns,
                std::uint32_t seed) {
    std::int32_t rank = 0;
    std::string label = "lowrank_project K=" + std::to_string(inputs) + " R=";
    for (const std::int32_t r : ranks) {
        label += (rank == 0 ? "" : "+") + std::to_string(r);
        rank += r;
    }
    label += " T=" + std::to_string(columns);
    const auto x = uniform(std::size_t(inputs) * columns, seed, -6.0F, 6.0F, true);
    std::vector<std::vector<float>> downs;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        downs.push_back(uniform(std::size_t(inputs) * ranks[i], seed + 1 + std::uint32_t(i), -0.05F,
                                0.05F));
    }
    std::vector<double> expected(std::size_t(rank) * columns), magnitude(expected.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::int32_t offset = 0;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            for (std::int32_t r = 0; r < ranks[i]; ++r) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t k = 0; k < inputs; ++k) {
                    const double term = double(downs[i][std::size_t(r) * inputs + k]) *
                                        double(x[std::size_t(t) * inputs + k]);
                    sum += term;
                    size += std::abs(term);
                }
                expected[std::size_t(t) * rank + offset + r]  = sum;
                magnitude[std::size_t(t) * rank + offset + r] = size;
            }
            offset += ranks[i];
        }
    }
    DeviceBuffer device_x = to_device_bf16(x);
    std::vector<DeviceBuffer> device_downs;
    std::vector<Tensor> down_tensors;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        device_downs.push_back(to_device_f32(downs[i]));
        down_tensors.emplace_back(device_downs.back().p, DType::FP32,
                                  std::initializer_list<std::int32_t>{inputs, ranks[i]});
    }
    GuardedDeviceBuffer device_u(expected.size() * sizeof(float));
    const Tensor xt(device_x.p, DType::BF16, {inputs, columns});
    Tensor ut(device_u.data(), DType::FP32, {rank, columns});
    ops::lowrank_project(xt, down_tensors, ut, nullptr);
    cuda_synchronize();
    std::vector<float> got_f(expected.size());
    device_u.copy_to_host(got_f.data(), got_f.size() * sizeof(float));
    const std::vector<double> got(got_f.begin(), got_f.end());
    int failures = verify_sums(label, got, expected, magnitude) + device_u.verify_guards(label);
    if (columns > 1 && columns <= 64) {
        // Column 0 alone gives the same values bit for bit: a decode step and a verification or
        // batch column of the same token agree.
        GuardedDeviceBuffer single_u(std::size_t(rank) * sizeof(float));
        Tensor single(single_u.data(), DType::FP32, {rank, 1});
        ops::lowrank_project(Tensor(device_x.p, DType::BF16, {inputs, 1}), down_tensors, single,
                             nullptr);
        cuda_synchronize();
        std::vector<float> alone(rank);
        single_u.copy_to_host(alone.data(), alone.size() * sizeof(float));
        if (!std::equal(alone.begin(), alone.end(), got_f.begin())) {
            std::cerr << label << ": column 0 differs from a one-column call\n";
            ++failures;
        }
    }
    if (columns > 65) {
        // A wide call's first 65 columns alone give the same values bit for bit: a prompt chunk's
        // column does not depend on the chunk's width past 64.
        GuardedDeviceBuffer narrow_u(std::size_t(rank) * 65 * sizeof(float));
        Tensor narrow(narrow_u.data(), DType::FP32, {rank, 65});
        ops::lowrank_project(Tensor(device_x.p, DType::BF16, {inputs, 65}), down_tensors, narrow,
                             nullptr);
        cuda_synchronize();
        std::vector<float> part(std::size_t(rank) * 65);
        narrow_u.copy_to_host(part.data(), part.size() * sizeof(float));
        if (!std::equal(part.begin(), part.end(), got_f.begin())) {
            std::cerr << label << ": the first 65 columns differ from a 65-column call\n";
            ++failures;
        }
    }
    return failures;
}

// --- lowrank_expand_add ---------------------------------------------------------------------

// The destination is rows [row, row + N) of a plane of `plane_rows` rows (N when 0), BF16 or, with
// `fp32`, an FP32 partial that takes the sum unrounded.
int run_expand(std::int32_t outputs, std::int32_t rank, std::int32_t u_rows, std::int32_t offset,
               std::int32_t columns, bool gated, std::uint32_t seed, std::int32_t plane_rows = 0,
               std::int32_t row = 0, bool fp32 = false) {
    const std::string label = "lowrank_expand_add N=" + std::to_string(outputs) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns) +
                              (gated ? " gated" : "") + (fp32 ? " FP32" : "") +
                              (plane_rows != 0 ? " of " + std::to_string(plane_rows) : "");
    if (plane_rows == 0) { plane_rows = outputs; }
    const auto u    = uniform(std::size_t(u_rows) * columns, seed, -3.0F, 3.0F);
    const auto up   = uniform(std::size_t(outputs) * rank, seed + 1, -0.2F, 0.2F);
    const auto pass = uniform(rank, seed + 2, -0.5F, 0.5F);
    const auto rem  = uniform(rank, seed + 3, -0.5F, 0.5F);
    const float scale = gated ? 2.0F : 1.5F;
    const auto dst  = uniform(std::size_t(plane_rows) * columns, seed + 4, -4.0F, 4.0F, true);
    std::vector<double> expected(dst.begin(), dst.end());
    std::vector<double> magnitude(dst.size(), 0.0);
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t n = 0; n < outputs; ++n) {
            double sum = 0.0, size = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                const double g =
                    double(scale) * (1.0 + (gated ? double(pass[r]) + double(rem[r]) : 0.0));
                const double term = double(up[std::size_t(n) * rank + r]) * g *
                                    double(u[std::size_t(t) * u_rows + offset + r]);
                sum += term;
                size += std::abs(term);
            }
            const std::size_t i = std::size_t(t) * plane_rows + row + n;
            expected[i] += sum;
            magnitude[i] = size + std::abs(double(dst[i]));
        }
    }
    DeviceBuffer device_u = to_device_f32(u), device_up = to_device_f32(up);
    DeviceBuffer device_pass = to_device_f32(pass), device_rem = to_device_f32(rem);
    DeviceBuffer device_dst  = fp32 ? to_device_f32(dst) : to_device_bf16(dst);
    const Tensor ut(device_u.p, DType::FP32, {u_rows, columns});
    const Tensor upt(device_up.p, DType::FP32, {rank, outputs});
    Tensor dt = Tensor(device_dst.p, fp32 ? DType::FP32 : DType::BF16, {plane_rows, columns})
                    .slice(0, row, outputs);
    ops::LowRankGate gate{.scale = scale};
    if (gated) {
        gate.pass      = Tensor(device_pass.p, DType::FP32, {rank});
        gate.remaining = Tensor(device_rem.p, DType::FP32, {rank});
    }
    ops::lowrank_expand_add(ut, offset, upt, gate, dt, nullptr);
    cuda_synchronize();
    if (fp32) {
        return verify_sums(label, from_device_f32(device_dst, dst.size()), expected, magnitude);
    }
    return verify_pointwise(label, from_device_bf16(device_dst, dst.size()), expected, bf16_store());
}

// --- gate rows ------------------------------------------------------------------------------

struct GateRow {
    std::vector<float> base, pass, remaining;
    DeviceBuffer b, p, r;
    GateRow(std::int32_t n, std::uint32_t seed, float span, bool tables)
        : base(uniform(n, seed, -span, span)),
          pass(tables ? uniform(n, seed + 1, -span, span) : std::vector<float>{}),
          remaining(tables ? uniform(n, seed + 2, -span, span) : std::vector<float>{}),
          b(to_device_f32(base)), p(to_device_f32(tables ? pass : std::vector<float>{0.0F})),
          r(to_device_f32(tables ? remaining : std::vector<float>{0.0F})) {}
    double value(std::size_t i) const {
        return double(base[i]) + (pass.empty() ? 0.0 : double(pass[i])) +
               (remaining.empty() ? 0.0 : double(remaining[i]));
    }
    ops::LoopGateRow row(std::int32_t n) const {
        ops::LoopGateRow out{.base = Tensor(b.p, DType::FP32, {n})};
        if (!pass.empty()) {
            out.pass      = Tensor(p.p, DType::FP32, {n});
            out.remaining = Tensor(r.p, DType::FP32, {n});
        }
        return out;
    }
};

double mean_square(const std::vector<double>& v) {
    double sum = 0.0;
    for (const double x : v) { sum += x * x; }
    return sum / double(v.size());
}

// --- loop_entry -----------------------------------------------------------------------------

int run_entry(std::int32_t hidden, std::int32_t rank, std::int32_t columns, bool tables,
              std::uint32_t seed) {
    const std::string label = "loop_entry H=" + std::to_string(hidden) + " R=" +
                              std::to_string(rank) + " T=" + std::to_string(columns);
    const auto anchor   = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto ws       = uniform(hidden, seed + 2, 0.2F, 1.8F);
    const auto wa       = uniform(hidden, seed + 3, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(2 * hidden) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * hidden, seed + 5, -0.1F, 0.1F);
    const GateRow gs(hidden, seed + 6, 0.8F, tables), gm(hidden, seed + 9, 0.5F, tables);
    std::vector<double> expected(std::size_t(hidden) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden), a(hidden), ns(hidden), na(hidden), cat(2 * hidden);
        for (std::int32_t i = 0; i < hidden; ++i) {
            m[i] = previous[std::size_t(t) * hidden + i];
            a[i] = anchor[std::size_t(t) * hidden + i];
        }
        const double inverse_s = 1.0 / std::sqrt(mean_square(m) + 1e-5);
        const double inverse_a = 1.0 / std::sqrt(mean_square(a) + 1e-5);
        for (std::int32_t i = 0; i < hidden; ++i) {
            ns[i]              = m[i] * double(ws[i]) * inverse_s;
            na[i]              = a[i] * double(wa[i]) * inverse_a;
            cat[i]             = ns[i];
            cat[hidden + i]    = na[i];
        }
        const double match = std::sqrt(mean_square(a) + 1e-6) / std::sqrt(mean_square(ns) + 1e-6);
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < 2 * hidden; ++k) {
                u[r] += double(down[std::size_t(r) * 2 * hidden + k]) * cat[k];
            }
        }
        for (std::int32_t i = 0; i < hidden; ++i) {
            double delta = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                delta += double(up[std::size_t(i) * rank + r]) * u[r];
            }
            const double s_hat = ns[i] * match;
            expected[std::size_t(t) * hidden + i] =
                a[i] + std::tanh(gs.value(i)) * (s_hat - a[i]) + gm.value(i) * delta;
        }
    }
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    GuardedDeviceBuffer dout(expected.size() * sizeof(std::uint16_t));
    Workspace scratch(ops::loop_entry_workspace_bytes(rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor out(dout.data(), DType::BF16, {hidden, columns});
    ops::loop_entry(Tensor(da.p, DType::BF16, {hidden, columns}),
                    Tensor(dm.p, DType::BF16, {hidden, columns}),
                    Tensor(dws.p, DType::FP32, {hidden}), Tensor(dwa.p, DType::FP32, {hidden}),
                    Tensor(dd.p, DType::FP32, {2 * hidden, rank}),
                    Tensor(du.p, DType::FP32, {rank, hidden}), gs.row(hidden), gm.row(hidden), out,
                    arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dout.data(), expected.size()), expected,
                            bf16_store()) +
           dout.verify_guards(label);
}

// --- loop_mix -------------------------------------------------------------------------------

int run_mix(std::int32_t hidden, std::int32_t rank, std::int32_t columns, bool tables,
            std::uint32_t seed) {
    const std::string label = "loop_mix H=" + std::to_string(hidden) + " R=" +
                              std::to_string(rank) + " T=" + std::to_string(columns);
    const auto x        = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto w        = uniform(hidden, seed + 2, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(hidden) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * hidden, seed + 5, -0.1F, 0.1F);
    const GateRow kappa(hidden, seed + 6, 0.2F, tables), gamma(hidden, seed + 9, 0.5F, tables);
    std::vector<double> expected(std::size_t(hidden) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden);
        for (std::int32_t i = 0; i < hidden; ++i) { m[i] = previous[std::size_t(t) * hidden + i]; }
        const double inverse = 1.0 / std::sqrt(mean_square(m) + 1e-5);
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < hidden; ++k) {
                u[r] += double(down[std::size_t(r) * hidden + k]) * m[k] * double(w[k]) * inverse;
            }
        }
        for (std::int32_t i = 0; i < hidden; ++i) {
            double delta = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                delta += double(up[std::size_t(i) * rank + r]) * u[r];
            }
            const double v                        = x[std::size_t(t) * hidden + i];
            expected[std::size_t(t) * hidden + i] = v + kappa.value(i) * v + gamma.value(i) * delta;
        }
    }
    DeviceBuffer dx = to_device_bf16(x), dm = to_device_bf16(previous), dw = to_device_f32(w);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    Workspace scratch(ops::loop_mix_workspace_bytes(rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor xt(dx.p, DType::BF16, {hidden, columns});
    ops::loop_mix(xt, Tensor(dm.p, DType::BF16, {hidden, columns}), Tensor(dw.p, DType::FP32, {hidden}),
                  Tensor(dd.p, DType::FP32, {hidden, rank}), Tensor(du.p, DType::FP32, {rank, hidden}),
                  kappa.row(hidden), gamma.row(hidden), arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dx, expected.size()), expected, bf16_store());
}

// --- loop_mix_project and loop_mix_apply ----------------------------------------------------

// A pass's mixers computed together: their u rows against FP64, and x after each mixer lands
// byte for byte as loop_mix writes it. More than sixteen mixers take more than one launch.
int run_mix_together(std::int32_t hidden, std::int32_t mixers, std::int32_t rank,
                     std::int32_t columns, std::uint32_t seed) {
    const std::string label = "loop_mix_project H=" + std::to_string(hidden) + " mixers=" +
                              std::to_string(mixers) + " R=" + std::to_string(rank) + " T=" +
                              std::to_string(columns);
    const auto x        = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    struct Mixer {
        std::vector<float> w, down, up;
        GateRow kappa, gamma;
        DeviceBuffer dw, dd, du;
        Mixer(std::int32_t hidden, std::int32_t rank, std::uint32_t seed)
            : w(uniform(hidden, seed, 0.2F, 1.8F)),
              down(uniform(std::size_t(hidden) * rank, seed + 1, -0.03F, 0.03F)),
              up(uniform(std::size_t(rank) * hidden, seed + 2, -0.1F, 0.1F)),
              kappa(hidden, seed + 3, 0.2F, seed % 2 == 0), gamma(hidden, seed + 6, 0.5F, true),
              dw(to_device_f32(w)), dd(to_device_f32(down)), du(to_device_f32(up)) {}
    };
    std::vector<std::unique_ptr<Mixer>> all;
    for (std::int32_t i = 0; i < mixers; ++i) {
        all.push_back(std::make_unique<Mixer>(hidden, rank, seed + 10 + 10 * std::uint32_t(i)));
    }
    const std::int32_t total = mixers * rank;
    std::vector<double> expected(std::size_t(total) * columns), magnitude(expected.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden);
        for (std::int32_t k = 0; k < hidden; ++k) { m[k] = previous[std::size_t(t) * hidden + k]; }
        const double inverse = 1.0 / std::sqrt(mean_square(m) + 1e-5);
        for (std::int32_t i = 0; i < mixers; ++i) {
            for (std::int32_t r = 0; r < rank; ++r) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t k = 0; k < hidden; ++k) {
                    const double term = double(all[i]->down[std::size_t(r) * hidden + k]) * m[k] *
                                        double(all[i]->w[k]) * inverse;
                    sum += term;
                    size += std::abs(term);
                }
                expected[std::size_t(t) * total + std::size_t(i) * rank + r]  = sum;
                magnitude[std::size_t(t) * total + std::size_t(i) * rank + r] = size;
            }
        }
    }
    DeviceBuffer dm = to_device_bf16(previous), together = to_device_bf16(x), alone = to_device_bf16(x);
    GuardedDeviceBuffer du(std::size_t(total) * columns * sizeof(float));
    DeviceBuffer stats(std::size_t(columns) * sizeof(float));
    const Tensor previous_t(dm.p, DType::BF16, {hidden, columns});
    Tensor u(du.data(), DType::FP32, {total, columns});
    Tensor stats_t(stats.p, DType::FP32, {columns});
    std::vector<ops::LoopMixDown> downs;
    for (const auto& mixer : all) {
        downs.push_back({Tensor(mixer->dw.p, DType::FP32, {hidden}),
                         Tensor(mixer->dd.p, DType::FP32, {hidden, rank})});
    }
    ops::loop_mix_project(previous_t, downs, u, stats_t, nullptr);
    Workspace scratch(ops::loop_mix_workspace_bytes(rank, columns, columns));
    Tensor xt(together.p, DType::BF16, {hidden, columns});
    Tensor xr(alone.p, DType::BF16, {hidden, columns});
    for (std::int32_t i = 0; i < mixers; ++i) {
        const Mixer& mixer = *all[i];
        const Tensor up(mixer.du.p, DType::FP32, {rank, hidden});
        ops::loop_mix_apply(xt, u, i * rank, up, mixer.kappa.row(hidden), mixer.gamma.row(hidden),
                            nullptr);
        WorkspaceArena arena = scratch.arena();
        ops::loop_mix(xr, previous_t, downs[i].norm, downs[i].down, up, mixer.kappa.row(hidden),
                      mixer.gamma.row(hidden), arena, nullptr);
    }
    cuda_synchronize();
    std::vector<float> got_u(expected.size());
    du.copy_to_host(got_u.data(), got_u.size() * sizeof(float));
    int failures = verify_sums(label, std::vector<double>(got_u.begin(), got_u.end()), expected,
                               magnitude) +
                   du.verify_guards(label);
    const auto a = from_device<std::uint16_t>(together, x.size());
    const auto b = from_device<std::uint16_t>(alone, x.size());
    if (a != b) {
        std::cerr << label << ": the mixers' updates differ from loop_mix's bytes\n";
        ++failures;
    }
    return failures;
}

// --- stack forms ----------------------------------------------------------------------------

// RMS of one stream of an FP64 column, eps 1e-6.
double stream_rms(const std::vector<double>& v, std::int32_t first, std::int32_t count) {
    double sum = 0.0;
    for (std::int32_t i = 0; i < count; ++i) { sum += v[first + i] * v[first + i]; }
    return std::sqrt(sum / double(count) + 1e-6);
}

// An FP32 stack result against FP64 within 1e-5 of its magnitude plus 1e-6 (verify_sums).
int run_stack_entry(std::int32_t streams, std::int32_t hidden, std::int32_t rank,
                    std::int32_t columns, ops::LoopEntryScale scale, bool tables,
                    std::uint32_t seed) {
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_entry S=" + std::to_string(streams) + " H=" +
                              std::to_string(hidden) + " R=" + std::to_string(rank) + " T=" +
                              std::to_string(columns) +
                              (scale == ops::LoopEntryScale::RmsMatch ? " rms_match" : "");
    const auto anchor   = uniform(std::size_t(width) * columns, seed, -8.0F, 8.0F);
    const auto previous = uniform(std::size_t(width) * columns, seed + 1, -12.0F, 12.0F);
    const auto ws       = uniform(width, seed + 2, 0.2F, 1.8F);
    const auto wa       = uniform(width, seed + 3, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(2 * width) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * width, seed + 5, -0.1F, 0.1F);
    const GateRow gs(width, seed + 6, 0.8F, tables), gm(width, seed + 9, 0.5F, tables);
    std::vector<double> expected(std::size_t(width) * columns), magnitude(expected.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(width), a(width), ns(width), cat(2 * width), shat(width);
        for (std::int32_t i = 0; i < width; ++i) {
            m[i] = previous[std::size_t(t) * width + i];
            a[i] = anchor[std::size_t(t) * width + i];
        }
        for (std::int32_t s = 0; s < streams; ++s) {
            const double rm = stream_rms(m, s * hidden, hidden);
            const double ra = stream_rms(a, s * hidden, hidden);
            for (std::int32_t i = s * hidden; i < (s + 1) * hidden; ++i) {
                ns[i]            = m[i] / rm * double(ws[i]);
                cat[i]           = ns[i];
                cat[width + i]   = a[i] / ra * double(wa[i]);
            }
            const double factor =
                scale == ops::LoopEntryScale::RmsMatch ? ra / stream_rms(ns, s * hidden, hidden) : ra;
            for (std::int32_t i = s * hidden; i < (s + 1) * hidden; ++i) { shat[i] = ns[i] * factor; }
        }
        std::vector<double> u(rank, 0.0), u_size(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < 2 * width; ++k) {
                const double term = double(down[std::size_t(r) * 2 * width + k]) * cat[k];
                u[r] += term;
                u_size[r] += std::abs(term);
            }
        }
        for (std::int32_t i = 0; i < width; ++i) {
            double delta = 0.0, size = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                delta += double(up[std::size_t(i) * rank + r]) * u[r];
                size += std::abs(double(up[std::size_t(i) * rank + r])) * u_size[r];
            }
            const double g          = std::tanh(gs.value(i));
            const std::size_t index = std::size_t(t) * width + i;
            expected[index]  = a[i] + g * (shat[i] - a[i]) + gm.value(i) * delta;
            magnitude[index] = std::abs(a[i]) + std::abs(g) * (std::abs(shat[i]) + std::abs(a[i])) +
                               std::abs(gm.value(i)) * size;
        }
    }
    DeviceBuffer da = to_device_f32(anchor), dm = to_device_f32(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    GuardedDeviceBuffer dout(expected.size() * sizeof(float));
    Workspace scratch(ops::loop_stack_entry_workspace_bytes(streams, rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor out(dout.data(), DType::FP32, {width, columns});
    ops::loop_stack_entry(Tensor(da.p, DType::FP32, {width, columns}),
                          Tensor(dm.p, DType::FP32, {width, columns}), streams,
                          Tensor(dws.p, DType::FP32, {width}), Tensor(dwa.p, DType::FP32, {width}),
                          Tensor(dd.p, DType::FP32, {2 * width, rank}),
                          Tensor(du.p, DType::FP32, {rank, width}), gs.row(width), gm.row(width),
                          scale, out, arena, nullptr);
    cuda_synchronize();
    std::vector<float> got_f(expected.size());
    dout.copy_to_host(got_f.data(), got_f.size() * sizeof(float));
    return verify_sums(label, std::vector<double>(got_f.begin(), got_f.end()), expected, magnitude) +
           dout.verify_guards(label);
}

// A pass's stack mixers: their u rows and x after each mixer lands, against FP64.
int run_stack_mix(std::int32_t streams, std::int32_t hidden, std::int32_t mixers, std::int32_t rank,
                  std::int32_t columns, std::uint32_t seed) {
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_mix S=" + std::to_string(streams) + " H=" +
                              std::to_string(hidden) + " mixers=" + std::to_string(mixers) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns);
    const auto x        = uniform(std::size_t(width) * columns, seed, -8.0F, 8.0F);
    const auto previous = uniform(std::size_t(width) * columns, seed + 1, -12.0F, 12.0F);
    struct Mixer {
        std::vector<float> w, down, up;
        GateRow kappa, gamma;
        DeviceBuffer dw, dd, du;
        Mixer(std::int32_t width, std::int32_t rank, std::uint32_t seed)
            : w(uniform(width, seed, 0.2F, 1.8F)),
              down(uniform(std::size_t(width) * rank, seed + 1, -0.03F, 0.03F)),
              up(uniform(std::size_t(rank) * width, seed + 2, -0.1F, 0.1F)),
              kappa(width, seed + 3, 0.2F, seed % 2 == 0), gamma(width, seed + 6, 0.5F, true),
              dw(to_device_f32(w)), dd(to_device_f32(down)), du(to_device_f32(up)) {}
    };
    std::vector<std::unique_ptr<Mixer>> all;
    for (std::int32_t i = 0; i < mixers; ++i) {
        all.push_back(std::make_unique<Mixer>(width, rank, seed + 10 + 10 * std::uint32_t(i)));
    }
    const std::int32_t total = mixers * rank;
    std::vector<double> u(std::size_t(total) * columns), u_size(u.size());
    std::vector<double> expected(x.begin(), x.end()), magnitude(x.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(width), scaled(width);
        for (std::int32_t k = 0; k < width; ++k) { m[k] = previous[std::size_t(t) * width + k]; }
        for (std::int32_t s = 0; s < streams; ++s) {
            const double rms = stream_rms(m, s * hidden, hidden);
            for (std::int32_t k = s * hidden; k < (s + 1) * hidden; ++k) { scaled[k] = m[k] / rms; }
        }
        for (std::int32_t i = 0; i < mixers; ++i) {
            for (std::int32_t r = 0; r < rank; ++r) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t k = 0; k < width; ++k) {
                    const double term =
                        double(all[i]->down[std::size_t(r) * width + k]) * scaled[k] * double(all[i]->w[k]);
                    sum += term;
                    size += std::abs(term);
                }
                u[std::size_t(t) * total + std::size_t(i) * rank + r]      = sum;
                u_size[std::size_t(t) * total + std::size_t(i) * rank + r] = size;
            }
        }
        // The mixers land one after another, each on the previous one's x.
        for (std::int32_t i = 0; i < mixers; ++i) {
            for (std::int32_t n = 0; n < width; ++n) {
                double delta = 0.0, size = 0.0;
                for (std::int32_t r = 0; r < rank; ++r) {
                    const std::size_t at = std::size_t(t) * total + std::size_t(i) * rank + r;
                    delta += double(all[i]->up[std::size_t(n) * rank + r]) * u[at];
                    size += std::abs(double(all[i]->up[std::size_t(n) * rank + r])) * u_size[at];
                }
                const std::size_t index = std::size_t(t) * width + n;
                const double v          = expected[index];
                const double k = all[i]->kappa.value(n), g = all[i]->gamma.value(n);
                expected[index]  = v + k * v + g * delta;
                magnitude[index] = (1.0 + std::abs(k)) * (magnitude[index] + std::abs(v)) +
                                   std::abs(g) * size;
            }
        }
    }
    DeviceBuffer dm = to_device_f32(previous), dx = to_device_f32(x);
    GuardedDeviceBuffer du(std::size_t(total) * columns * sizeof(float));
    DeviceBuffer stats(std::size_t(streams) * columns * sizeof(float));
    Tensor ut(du.data(), DType::FP32, {total, columns});
    Tensor stats_t(stats.p, DType::FP32, {streams * columns});
    std::vector<ops::LoopMixDown> downs;
    for (const auto& mixer : all) {
        downs.push_back({Tensor(mixer->dw.p, DType::FP32, {width}),
                         Tensor(mixer->dd.p, DType::FP32, {width, rank})});
    }
    ops::loop_stack_mix_project(Tensor(dm.p, DType::FP32, {width, columns}), streams, downs, ut,
                                stats_t, nullptr);
    Tensor xt(dx.p, DType::FP32, {width, columns});
    for (std::int32_t i = 0; i < mixers; ++i) {
        ops::loop_stack_mix_apply(xt, ut, i * rank, Tensor(all[i]->du.p, DType::FP32, {rank, width}),
                                  all[i]->kappa.row(width), all[i]->gamma.row(width), nullptr);
    }
    cuda_synchronize();
    std::vector<float> got_u(u.size());
    du.copy_to_host(got_u.data(), got_u.size() * sizeof(float));
    int failures = verify_sums(label + " u", std::vector<double>(got_u.begin(), got_u.end()), u,
                               u_size) +
                   du.verify_guards(label);
    const auto got = from_device_f32(dx, x.size());
    return failures + verify_sums(label, got, expected, magnitude);
}

int run_stack_cd(std::int32_t streams, std::int32_t hidden, std::int32_t groups,
                 std::int32_t columns, const std::vector<float>& lane_omega,
                 const std::vector<int>& rows, bool rms_match, std::uint32_t seed) {
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_cd_hidden W=" + std::to_string(width) + " groups=" +
                              std::to_string(groups) + " T=" + std::to_string(columns) +
                              (rms_match ? " rms" : "");
    const auto m         = uniform(std::size_t(width) * columns, seed, -10.0F, 10.0F);
    const auto reference = uniform(std::size_t(width) * columns, seed + 1, -10.0F, 10.0F);
    std::vector<double> expected(m.begin(), m.end()), magnitude(m.size());
    std::vector<bool> untouched(columns, false);
    const std::int32_t length = width / groups;
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane     = rows[t];
        const double omega = lane >= 0 && lane < int(lane_omega.size()) ? lane_omega[lane] : 0.0;
        if (omega == 0.0) {
            untouched[t] = true;
            continue;
        }
        std::vector<double> mt(width), h(width);
        for (std::int32_t i = 0; i < width; ++i) {
            mt[i] = m[std::size_t(t) * width + i];
            h[i]  = mt[i] + omega * (mt[i] - double(reference[std::size_t(t) * width + i]));
        }
        for (std::int32_t g = 0; g < groups; ++g) {
            const double scale = rms_match ? stream_rms(mt, g * length, length) /
                                                 stream_rms(h, g * length, length)
                                           : 1.0;
            for (std::int32_t i = g * length; i < (g + 1) * length; ++i) {
                const std::size_t index = std::size_t(t) * width + i;
                expected[index]         = h[i] * scale;
                magnitude[index] =
                    (std::abs(mt[i]) * (1.0 + std::abs(omega)) +
                     std::abs(omega) * std::abs(double(reference[index]))) * scale;
            }
        }
    }
    DeviceBuffer dm = to_device_f32(m), dr = to_device_f32(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    Tensor mt(dm.p, DType::FP32, {width, columns});
    const ops::LoopLaneOmega lanes{
        .lane_omega = Tensor(domega.p, DType::FP32, {static_cast<std::int32_t>(lane_omega.size())}),
        .rows       = Tensor(drows.p, DType::I32, {static_cast<std::int32_t>(rows.size())}),
        .row_width  = 1};
    ops::loop_stack_cd_hidden(mt, Tensor(dr.p, DType::FP32, {width, columns}), groups, lanes,
                              rms_match, nullptr);
    cuda_synchronize();
    const auto got = from_device_f32(dm, m.size());
    int failures   = verify_sums(label, got, expected, magnitude);
    for (std::int32_t t = 0; t < columns; ++t) {
        if (!untouched[t]) { continue; }
        for (std::int32_t i = 0; i < width; ++i) {
            if (got[std::size_t(t) * width + i] != double(m[std::size_t(t) * width + i])) {
                std::cerr << label << ": a column of omega zero changed\n";
                return 1;
            }
        }
    }
    return failures;
}

// --- lowrank_expand_add_many ----------------------------------------------------------------

// Several expansions of one u in one launch against one lowrank_expand_add call each, byte for
// byte: destinations of different widths, the second the rows of a wider plane.
int run_expand_many(const std::vector<std::int32_t>& outputs, std::int32_t rank,
                    std::int32_t columns, bool fp32, std::uint32_t seed) {
    const std::string label = "lowrank_expand_add_many count=" + std::to_string(outputs.size()) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns) +
                              (fp32 ? " FP32" : "");
    const auto count         = static_cast<std::int32_t>(outputs.size());
    const std::int32_t u_rows = rank * count + 8;
    const auto u              = uniform(std::size_t(u_rows) * columns, seed, -3.0F, 3.0F);
    DeviceBuffer device_u     = to_device_f32(u);
    const Tensor ut(device_u.p, DType::FP32, {u_rows, columns});
    struct Expansion {
        std::vector<float> up, pass, remaining, destination;
        DeviceBuffer dup, dpass, drem, together, alone;
        std::int32_t plane_rows;
    };
    std::vector<std::unique_ptr<Expansion>> all;
    std::vector<ops::LowRankExpansion> list;
    std::vector<Tensor> together(count), alone(count);
    for (std::int32_t i = 0; i < count; ++i) {
        const std::uint32_t s = seed + 10 * std::uint32_t(i + 1);
        auto e        = std::make_unique<Expansion>();
        e->up         = uniform(std::size_t(outputs[i]) * rank, s, -0.2F, 0.2F);
        e->pass       = uniform(rank, s + 1, -0.5F, 0.5F);
        e->remaining  = uniform(rank, s + 2, -0.5F, 0.5F);
        e->plane_rows = i == 1 ? 2 * outputs[i] : outputs[i];
        e->destination =
            uniform(std::size_t(e->plane_rows) * columns, s + 3, -4.0F, 4.0F, true);
        e->dup      = to_device_f32(e->up);
        e->dpass    = to_device_f32(e->pass);
        e->drem     = to_device_f32(e->remaining);
        e->together = fp32 ? to_device_f32(e->destination) : to_device_bf16(e->destination);
        e->alone    = fp32 ? to_device_f32(e->destination) : to_device_bf16(e->destination);
        const DType dtype = fp32 ? DType::FP32 : DType::BF16;
        const std::int32_t row = i == 1 ? outputs[i] : 0;
        together[i] = Tensor(e->together.p, dtype, {e->plane_rows, columns}).slice(0, row, outputs[i]);
        alone[i]    = Tensor(e->alone.p, dtype, {e->plane_rows, columns}).slice(0, row, outputs[i]);
        ops::LowRankGate gate{.scale = 2.0F};
        if (i % 2 == 0) {
            gate.pass      = Tensor(e->dpass.p, DType::FP32, {rank});
            gate.remaining = Tensor(e->drem.p, DType::FP32, {rank});
        }
        const Tensor up(e->dup.p, DType::FP32, {rank, outputs[i]});
        list.push_back({.rank_offset = 8 + i * rank, .up = up, .gate = gate, .destination = &together[i]});
        all.push_back(std::move(e));
    }
    ops::lowrank_expand_add_many(ut, list, nullptr);
    for (std::int32_t i = 0; i < count; ++i) {
        ops::lowrank_expand_add(ut, list[i].rank_offset, list[i].up, list[i].gate, alone[i], nullptr);
    }
    cuda_synchronize();
    int failures = 0;
    for (std::int32_t i = 0; i < count; ++i) {
        const std::size_t bytes = std::size_t(all[i]->plane_rows) * columns * (fp32 ? 4 : 2);
        const auto a = from_device<std::uint8_t>(all[i]->together, bytes);
        const auto b = from_device<std::uint8_t>(all[i]->alone, bytes);
        if (a != b) {
            std::cerr << label << ": expansion " << i << " differs from its own call\n";
            ++failures;
        }
    }
    return failures;
}

// --- lowrank_gdn_gating ---------------------------------------------------------------------

double bf16_ulp(double v) {
    const double magnitude = std::max(std::abs(v), 1e-30);
    return std::ldexp(1.0, std::ilogb(magnitude) - 7);
}

double softplus64(double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); }

// The gates from updated controls against FP64 (a' and b' rounded once to BF16, one BF16 step of
// slack where the FP32 and FP64 sums round apart), and byte for byte against lowrank_expand_add
// into a and b followed by gdn_gating. Rank 0 is a control without an update; `plane` gives a and b
// as the rows of one [2H, T] plane.
int run_gdn_gating(std::int32_t heads, std::int32_t columns, std::int32_t a_rank,
                   std::int32_t b_rank, bool plane, std::uint32_t seed) {
    const std::string label = "lowrank_gdn_gating H=" + std::to_string(heads) + " T=" +
                              std::to_string(columns) + " R=" + std::to_string(a_rank) + "," +
                              std::to_string(b_rank) + (plane ? " plane" : "");
    const std::int32_t u_rows = a_rank + b_rank + 4;
    const auto u       = uniform(std::size_t(u_rows) * columns, seed, -3.0F, 3.0F);
    const auto ab      = uniform(std::size_t(2 * heads) * columns, seed + 1, -6.0F, 6.0F, true);
    const auto up_a    = uniform(std::size_t(std::max(a_rank, 4)) * heads, seed + 2, -0.2F, 0.2F);
    const auto up_b    = uniform(std::size_t(std::max(b_rank, 4)) * heads, seed + 3, -0.2F, 0.2F);
    const auto pass    = uniform(std::max({a_rank, b_rank, 4}), seed + 4, -0.5F, 0.5F);
    const auto rem     = uniform(std::max({a_rank, b_rank, 4}), seed + 5, -0.5F, 0.5F);
    const auto a_log   = uniform(heads, seed + 6, -2.0F, 1.0F);
    const auto dt_bias = uniform(heads, seed + 7, -1.0F, 1.0F);
    const float scale  = 2.0F;
    const std::int32_t a_offset = 4, b_offset = 4 + a_rank;
    // Plane layout: column t holds a's rows then b's; split layout: a then b, each [H, T].
    const auto control = [&](int role, std::int32_t h, std::int32_t t) {
        return plane ? double(ab[std::size_t(t) * 2 * heads + role * heads + h])
                     : double(ab[std::size_t(role) * heads * columns + std::size_t(t) * heads + h]);
    };
    std::vector<double> expected_g(std::size_t(heads) * columns), expected_beta(expected_g.size());
    std::vector<double> slack_g(expected_g.size()), slack_beta(expected_g.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t h = 0; h < heads; ++h) {
            double updated[2];
            for (int role = 0; role < 2; ++role) {
                const std::int32_t rank   = role == 0 ? a_rank : b_rank;
                const std::int32_t offset = role == 0 ? a_offset : b_offset;
                const auto& up            = role == 0 ? up_a : up_b;
                double delta              = 0.0;
                for (std::int32_t r = 0; r < rank; ++r) {
                    const double g = double(scale) * (1.0 + double(pass[r]) + double(rem[r]));
                    delta += double(up[std::size_t(h) * rank + r]) * g *
                             double(u[std::size_t(t) * u_rows + offset + r]);
                }
                std::vector<float> v{float(control(role, h, t) + delta)};
                if (rank != 0) { round_to_bf16(v); }
                updated[role] = rank != 0 ? double(v[0]) : control(role, h, t);
            }
            const std::size_t i = std::size_t(t) * heads + h;
            const double z      = updated[0] + double(dt_bias[h]);
            const double decay  = std::exp(double(a_log[h]));
            const double sig_z  = 1.0 / (1.0 + std::exp(-z));
            const double beta   = 1.0 / (1.0 + std::exp(-updated[1]));
            expected_g[i]       = -decay * softplus64(z);
            expected_beta[i]    = beta;
            slack_g[i]    = decay * sig_z * (a_rank != 0 ? bf16_ulp(updated[0]) : 0.0);
            slack_beta[i] = beta * (1.0 - beta) * (b_rank != 0 ? bf16_ulp(updated[1]) : 0.0);
        }
    }
    DeviceBuffer dab = to_device_bf16(ab), reference_ab = to_device_bf16(ab);
    DeviceBuffer du = to_device_f32(u), dua = to_device_f32(up_a), dub = to_device_f32(up_b);
    DeviceBuffer dpass = to_device_f32(pass), drem = to_device_f32(rem);
    DeviceBuffer dlog = to_device_f32(a_log), dbias = to_device_f32(dt_bias);
    const std::size_t gate_bytes = std::size_t(heads) * columns * sizeof(float);
    GuardedDeviceBuffer g(gate_bytes), beta(gate_bytes);
    DeviceBuffer g_ref(gate_bytes), beta_ref(gate_bytes);
    const auto views = [&](void* base, Tensor& a, Tensor& b) {
        if (plane) {
            const Tensor whole(base, DType::BF16, {2 * heads, columns});
            a = whole.slice(0, 0, heads);
            b = whole.slice(0, heads, heads);
        } else {
            a = Tensor(base, DType::BF16, {heads, columns});
            b = Tensor(static_cast<std::uint16_t*>(base) + std::size_t(heads) * columns,
                       DType::BF16, {heads, columns});
        }
    };
    Tensor a, b, a_ref, b_ref;
    views(dab.p, a, b);
    views(reference_ab.p, a_ref, b_ref);
    const Tensor ut(du.p, DType::FP32, {u_rows, columns});
    const auto update = [&](std::int32_t rank, std::int32_t offset, const DeviceBuffer& up) {
        ops::LowRankControl c;
        if (rank == 0) { return c; }
        c.rank_offset    = offset;
        c.up             = Tensor(up.p, DType::FP32, {rank, heads});
        c.gate.scale     = scale;
        c.gate.pass      = Tensor(dpass.p, DType::FP32, {rank});
        c.gate.remaining = Tensor(drem.p, DType::FP32, {rank});
        return c;
    };
    const ops::LowRankControl ua = update(a_rank, a_offset, dua), ub = update(b_rank, b_offset, dub);
    const Tensor log_t(dlog.p, DType::FP32, {heads}), bias_t(dbias.p, DType::FP32, {heads});
    Tensor gt(g.data(), DType::FP32, {heads, columns}), bt(beta.data(), DType::FP32, {heads, columns});
    ops::lowrank_gdn_gating(a, b, ut, ua, ub, log_t, bias_t, gt, bt, nullptr);
    // The composition: the expansions into contiguous copies of a and b, then gdn_gating.
    DeviceBuffer ca(std::size_t(heads) * columns * 2), cb(std::size_t(heads) * columns * 2);
    Tensor ca_t(ca.p, DType::BF16, {heads, columns}), cb_t(cb.p, DType::BF16, {heads, columns});
    const auto contiguous = [&](const Tensor& from, Tensor& to) {
        cuda_check(cudaMemcpy2D(to.data, std::size_t(heads) * 2, from.data, std::size_t(from.nb[1]),
                                std::size_t(heads) * 2, std::size_t(columns), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy2D");
    };
    contiguous(a_ref, ca_t);
    contiguous(b_ref, cb_t);
    if (a_rank != 0) { ops::lowrank_expand_add(ut, a_offset, ua.up, ua.gate, ca_t, nullptr); }
    if (b_rank != 0) { ops::lowrank_expand_add(ut, b_offset, ub.up, ub.gate, cb_t, nullptr); }
    Tensor gr(g_ref.p, DType::FP32, {heads, columns}), br(beta_ref.p, DType::FP32, {heads, columns});
    ops::gdn_gating(ca_t, cb_t, log_t, bias_t, gr, br, nullptr);
    cuda_synchronize();
    std::vector<float> got_g(std::size_t(heads) * columns), got_beta(got_g.size());
    g.copy_to_host(got_g.data(), gate_bytes);
    beta.copy_to_host(got_beta.data(), gate_bytes);
    int failures = g.verify_guards(label) + beta.verify_guards(label);
    const auto check = [&](const char* name, const std::vector<float>& got,
                           const std::vector<double>& expected, const std::vector<double>& slack) {
        int bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double limit = 1e-6 + 1e-5 * std::abs(expected[i]) + slack[i];
            if (!(std::abs(double(got[i]) - expected[i]) <= limit)) {
                if (bad < 3) {
                    std::cerr << label << ": " << name << '[' << i << "] is " << got[i]
                              << ", expected " << expected[i] << '\n';
                }
                ++bad;
            }
        }
        return bad == 0 ? 0 : 1;
    };
    failures += check("g", got_g, expected_g, slack_g) +
                check("beta", got_beta, expected_beta, slack_beta);
    if (from_device<float>(g_ref, got_g.size()) != got_g ||
        from_device<float>(beta_ref, got_beta.size()) != got_beta) {
        std::cerr << label << ": the gates differ from the expansions and gdn_gating\n";
        ++failures;
    }
    const auto untouched = from_device<std::uint16_t>(dab, ab.size());
    const auto original  = from_device<std::uint16_t>(reference_ab, ab.size());
    if (untouched != original) {
        std::cerr << label << ": a or b changed\n";
        ++failures;
    }
    return failures;
}

// --- loop_cd_hidden -------------------------------------------------------------------------

int run_cd(std::int32_t hidden, std::int32_t columns, std::int32_t row_width,
           const std::vector<float>& lane_omega, const std::vector<int>& rows, bool rms_match,
           std::uint32_t seed) {
    const std::string label = "loop_cd_hidden H=" + std::to_string(hidden) + " T=" +
                              std::to_string(columns) + (rms_match ? " rms" : "");
    const auto m         = uniform(std::size_t(hidden) * columns, seed, -10.0F, 10.0F, true);
    const auto reference = uniform(std::size_t(hidden) * columns, seed + 1, -10.0F, 10.0F, true);
    std::vector<double> expected(m.begin(), m.end());
    std::vector<bool> untouched(columns, false);
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane      = rows[t / row_width];
        const double omega  = lane >= 0 && lane < int(lane_omega.size()) ? lane_omega[lane] : 0.0;
        if (omega == 0.0) {
            untouched[t] = true;
            continue;
        }
        std::vector<double> mt(hidden), h(hidden);
        for (std::int32_t i = 0; i < hidden; ++i) {
            mt[i] = m[std::size_t(t) * hidden + i];
            h[i]  = mt[i] + omega * (mt[i] - double(reference[std::size_t(t) * hidden + i]));
        }
        const double scale =
            rms_match ? std::sqrt(mean_square(mt) + 1e-6) / std::sqrt(mean_square(h) + 1e-6) : 1.0;
        for (std::int32_t i = 0; i < hidden; ++i) {
            expected[std::size_t(t) * hidden + i] = h[i] * scale;
        }
    }
    DeviceBuffer dm = to_device_bf16(m), dr = to_device_bf16(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    Tensor mt(dm.p, DType::BF16, {hidden, columns});
    const ops::LoopLaneOmega lanes{
        .lane_omega = Tensor(domega.p, DType::FP32, {static_cast<std::int32_t>(lane_omega.size())}),
        .rows       = Tensor(drows.p, DType::I32, {static_cast<std::int32_t>(rows.size())}),
        .row_width  = row_width};
    ops::loop_cd_hidden(mt, Tensor(dr.p, DType::BF16, {hidden, columns}), lanes, rms_match, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(dm, m.size());
    int failures   = verify_pointwise(label, got, expected, bf16_store());
    for (std::int32_t t = 0; t < columns; ++t) {
        if (!untouched[t]) { continue; }
        for (std::int32_t i = 0; i < hidden; ++i) {
            if (got[std::size_t(t) * hidden + i] != double(m[std::size_t(t) * hidden + i])) {
                std::cerr << label << ": a column of omega zero changed\n";
                return 1;
            }
        }
    }
    return failures;
}

// --- loop_cd_logits --------------------------------------------------------------------------

// The logits of a column: `kind` 0 spread (a flat top), 1 one dominant entry, 2 the two largest
// tied, 3 the largest past the domain (which the margin does not read).
std::vector<float> cd_column(std::int32_t vocab, std::int32_t domain, int kind, std::uint32_t seed) {
    auto z = uniform(vocab, seed, -12.0F, 12.0F, true);
    const auto pick = [&](std::uint32_t salt, std::int32_t range) {
        return std::int32_t((seed * 2654435761U + salt * 40503U) % std::uint32_t(range));
    };
    switch (kind) {
    case 1: z[pick(1, domain)] = 30.0F; break;
    case 2: {
        const std::int32_t a = pick(2, domain);
        std::int32_t b       = pick(3, domain);
        if (b == a) { b = (a + 1) % domain; }
        z[a] = z[b] = 13.0F;
        break;
    }
    case 3:
        if (domain < vocab) { z[domain + pick(4, vocab - domain)] = 29.0F; }
        z[pick(5, domain)] = 12.5F;
        break;
    default: break;
    }
    return z;
}

// The weight of a column in FP64: omega, or omega (1 - (p1 - p2)) over softmax(z[0 .. domain]).
double cd_weight(const std::vector<float>& z, std::size_t at, std::int32_t domain, double omega,
                 bool adaptive) {
    if (!adaptive) { return omega; }
    double first = -INFINITY, second = -INFINITY;
    for (std::int32_t v = 0; v < domain; ++v) {
        const double x = z[at + v];
        if (x > first) {
            second = first;
            first  = x;
        } else if (x > second) {
            second = x;
        }
    }
    double sum = 0.0;
    for (std::int32_t v = 0; v < domain; ++v) { sum += std::exp(double(z[at + v]) - first); }
    const double margin = (1.0 - std::exp(second - first)) / sum;
    return omega * (1.0 - margin);
}

int run_cd_logits(std::int32_t vocab, std::int32_t domain, std::int32_t columns,
                  std::int32_t row_width, const std::vector<float>& lane_omega,
                  const std::vector<int>& rows, bool adaptive, std::uint32_t seed) {
    const std::string label = std::string("loop_cd_logits ") + (adaptive ? "adaptive" : "fixed") +
                              " V=" + std::to_string(vocab) + " domain=" + std::to_string(domain) +
                              " T=" + std::to_string(columns);
    std::vector<float> z, reference;
    for (std::int32_t t = 0; t < columns; ++t) {
        const auto column = cd_column(vocab, domain, t % 4, seed + 7 * std::uint32_t(t));
        z.insert(z.end(), column.begin(), column.end());
        const auto ref = uniform(vocab, seed + 7 * std::uint32_t(t) + 3, -14.0F, 14.0F, true);
        reference.insert(reference.end(), ref.begin(), ref.end());
    }
    std::vector<double> expected(z.begin(), z.end());
    std::vector<bool> untouched(columns, false);
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane     = rows[t / row_width];
        const double omega = lane >= 0 && lane < int(lane_omega.size()) ? lane_omega[lane] : 0.0;
        const std::size_t at = std::size_t(t) * vocab;
        const double w       = omega == 0.0 ? 0.0 : cd_weight(z, at, domain, omega, adaptive);
        if (w == 0.0) {
            untouched[t] = true;
            continue;
        }
        for (std::int32_t v = 0; v < vocab; ++v) {
            expected[at + v] = double(z[at + v]) + w * (double(z[at + v]) - double(reference[at + v]));
        }
    }
    DeviceBuffer dz = to_device_bf16(z), dr = to_device_bf16(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    const ops::LoopLaneOmega lanes{
        .lane_omega = Tensor(domega.p, DType::FP32, {static_cast<std::int32_t>(lane_omega.size())}),
        .rows       = Tensor(drows.p, DType::I32, {static_cast<std::int32_t>(rows.size())}),
        .row_width  = row_width};
    Workspace scratch(ops::loop_cd_logits_workspace_bytes(columns));
    WorkspaceArena arena = scratch.arena();
    Tensor zt(dz.p, DType::BF16, {vocab, columns});
    const Tensor rt(dr.p, DType::BF16, {vocab, columns});
    ops::loop_cd_logits(zt, rt, lanes, adaptive, domain, arena, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(dz, z.size());
    int failures   = verify_pointwise(label, got, expected, bf16_store());
    for (std::int32_t t = 0; t < columns; ++t) {
        if (!untouched[t]) { continue; }
        for (std::int32_t v = 0; v < vocab; ++v) {
            if (got[std::size_t(t) * vocab + v] != double(z[std::size_t(t) * vocab + v])) {
                std::cerr << label << ": a column of weight zero changed\n";
                return 1;
            }
        }
    }
    // The same call again gives the same bits, and column 0 alone what it gives in the call.
    DeviceBuffer again = to_device_bf16(z);
    Tensor again_t(again.p, DType::BF16, {vocab, columns});
    ops::loop_cd_logits(again_t, rt, lanes, adaptive, domain, arena, nullptr);
    DeviceBuffer alone = to_device_bf16(std::vector<float>(z.begin(), z.begin() + vocab));
    Tensor alone_t(alone.p, DType::BF16, {vocab, 1});
    ops::loop_cd_logits(alone_t, Tensor(dr.p, DType::BF16, {vocab, 1}), lanes, adaptive, domain,
                        arena, nullptr);
    cuda_synchronize();
    if (from_device_bf16(again, z.size()) != got) {
        std::cerr << label << ": a second call gave other bits\n";
        ++failures;
    }
    const auto single = from_device_bf16(alone, std::size_t(vocab));
    if (!std::equal(single.begin(), single.end(), got.begin())) {
        std::cerr << label << ": column 0 alone differs from the call's\n";
        ++failures;
    }
    return failures;
}

// norm_reweight against x * g_to / g_from in FP64, BF16 or FP32 weights, a zero from-gain channel.
int run_reweight(std::int32_t hidden, std::int32_t columns, bool unit_offset, bool bf16_weights,
                 std::uint32_t seed) {
    const std::string label = "norm_reweight D=" + std::to_string(hidden) + " T=" +
                              std::to_string(columns) + (unit_offset ? " unit" : "") +
                              (bf16_weights ? " bf16" : " fp32");
    const auto x  = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    auto from     = uniform(hidden, seed + 1, -0.9F, 2.0F, bf16_weights);
    const auto to = uniform(hidden, seed + 2, -0.9F, 2.0F, bf16_weights);
    // Channel 3's from-gain is zero.
    from[3]               = unit_offset ? -1.0F : 0.0F;
    const auto gain       = [&](float w) { return unit_offset ? 1.0 + double(w) : double(w); };
    std::vector<double> expected(x.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t d = 0; d < hidden; ++d) {
            const std::size_t i = std::size_t(t) * hidden + d;
            const double g      = gain(from[d]);
            expected[i]         = g == 0.0 ? 0.0 : double(x[i]) * gain(to[d]) / g;
        }
    }
    DeviceBuffer dx = to_device_bf16(x), dout(x.size() * 2);
    DeviceBuffer dfrom = bf16_weights ? to_device_bf16(from) : to_device_f32(from);
    DeviceBuffer dto   = bf16_weights ? to_device_bf16(to) : to_device_f32(to);
    const DType wtype  = bf16_weights ? DType::BF16 : DType::FP32;
    Tensor out(dout.p, DType::BF16, {hidden, columns});
    ops::norm_reweight(Tensor(dx.p, DType::BF16, {hidden, columns}),
                       Tensor(dfrom.p, wtype, {hidden}), Tensor(dto.p, wtype, {hidden}),
                       unit_offset, out, nullptr);
    // In place.
    Tensor in_place(dx.p, DType::BF16, {hidden, columns});
    ops::norm_reweight(in_place, Tensor(dfrom.p, wtype, {hidden}), Tensor(dto.p, wtype, {hidden}),
                       unit_offset, in_place, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(dout, x.size()), expected, bf16_store());
    failures += verify_pointwise(label + " in place", from_device_bf16(dx, x.size()), expected,
                                 bf16_store());
    return failures;
}

int run_refusals() {
    int failures      = 0;
    const auto refuse = [&](const char* label, const std::function<void()>& call) {
        try {
            call();
            std::cerr << label << ": accepted\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    DeviceBuffer a(64 * 4 * 2), f(64 * 64 * 4), u(64 * 4 * 4);
    Workspace scratch(1 << 16);
    WorkspaceArena arena = scratch.arena();
    Tensor x(a.p, DType::BF16, {64, 4});
    refuse("loop_mix previous aliases x", [&] {
        ops::loop_mix(x, x, Tensor(f.p, DType::FP32, {64}), Tensor(f.p, DType::FP32, {64, 8}),
                      Tensor(f.p, DType::FP32, {8, 64}), {}, {}, arena, nullptr);
    });
    refuse("lowrank_project rank 129", [&] {
        Tensor ut(u.p, DType::FP32, {129, 4});
        const std::array downs{Tensor(f.p, DType::FP32, {64, 64}), Tensor(f.p, DType::FP32, {64, 65})};
        ops::lowrank_project(x, downs, ut, nullptr);
    });
    refuse("lowrank_expand_add rank 6", [&] {
        Tensor dt(a.p, DType::BF16, {64, 4});
        ops::lowrank_expand_add(Tensor(u.p, DType::FP32, {6, 4}), 0,
                                Tensor(f.p, DType::FP32, {6, 64}), {}, dt, nullptr);
    });
    refuse("lowrank_expand_add rows past u", [&] {
        Tensor dt(a.p, DType::BF16, {64, 4});
        ops::lowrank_expand_add(Tensor(u.p, DType::FP32, {16, 4}), 8,
                                Tensor(f.p, DType::FP32, {16, 64}), {}, dt, nullptr);
    });
    refuse("lowrank_expand_add_many ranks apart", [&] {
        Tensor d0(a.p, DType::BF16, {32, 4}), d1(static_cast<std::uint16_t*>(a.p) + 128, DType::BF16, {32, 4});
        const std::array list{
            ops::LowRankExpansion{.rank_offset = 0, .up = Tensor(f.p, DType::FP32, {8, 32}), .destination = &d0},
            ops::LowRankExpansion{.rank_offset = 8, .up = Tensor(f.p, DType::FP32, {4, 32}), .destination = &d1}};
        ops::lowrank_expand_add_many(Tensor(u.p, DType::FP32, {16, 4}), list, nullptr);
    });
    refuse("lowrank_expand_add_many five expansions", [&] {
        Tensor dt(a.p, DType::BF16, {64, 4});
        const ops::LowRankExpansion one{.up = Tensor(f.p, DType::FP32, {4, 64}), .destination = &dt};
        const std::array list{one, one, one, one, one};
        ops::lowrank_expand_add_many(Tensor(u.p, DType::FP32, {16, 4}), list, nullptr);
    });
    refuse("lowrank_gdn_gating FP32 control", [&] {
        Tensor g(f.p, DType::FP32, {16, 4}), beta(static_cast<float*>(f.p) + 64, DType::FP32, {16, 4});
        ops::lowrank_gdn_gating(Tensor(u.p, DType::FP32, {16, 4}), Tensor(a.p, DType::BF16, {16, 4}),
                                Tensor(u.p, DType::FP32, {16, 4}), {}, {},
                                Tensor(static_cast<float*>(f.p) + 128, DType::FP32, {16}),
                                Tensor(static_cast<float*>(f.p) + 144, DType::FP32, {16}), g, beta,
                                nullptr);
    });
    refuse("loop_mix_project u too short", [&] {
        DeviceBuffer stats(4 * sizeof(float));
        Tensor ut(u.p, DType::FP32, {8, 4}), st(stats.p, DType::FP32, {4});
        const std::array mixers{ops::LoopMixDown{Tensor(f.p, DType::FP32, {64}),
                                                 Tensor(f.p, DType::FP32, {64, 16})}};
        ops::loop_mix_project(x, mixers, ut, st, nullptr);
    });
    refuse("loop_mix_apply rows past u", [&] {
        const ops::LoopGateRow gate{.base = Tensor(f.p, DType::FP32, {64})};
        ops::loop_mix_apply(x, Tensor(u.p, DType::FP32, {16, 4}), 8, Tensor(f.p, DType::FP32, {16, 64}),
                            gate, gate, nullptr);
    });
    refuse("loop_cd_logits domain past V", [&] {
        DeviceBuffer lane(4), row(4);
        const ops::LoopLaneOmega omega{.lane_omega = Tensor(lane.p, DType::FP32, {1}),
                                       .rows = Tensor(row.p, DType::I32, {1}), .row_width = 4};
        ops::loop_cd_logits(x, Tensor(f.p, DType::BF16, {64, 4}), omega, true, 65, arena,
                            nullptr);
    });
    refuse("loop_stack_entry streams not of 4k values", [&] {
        DeviceBuffer s(48 * 2 * 4), o(48 * 2 * 4);
        Tensor out(o.p, DType::FP32, {48, 2});
        ops::loop_stack_entry(Tensor(s.p, DType::FP32, {48, 2}), Tensor(s.p, DType::FP32, {48, 2}),
                              8, Tensor(f.p, DType::FP32, {48}), Tensor(f.p, DType::FP32, {48}),
                              Tensor(f.p, DType::FP32, {96, 4}), Tensor(f.p, DType::FP32, {4, 48}),
                              {}, {}, ops::LoopEntryScale::RmsMatch, out, arena, nullptr);
    });
    refuse("loop_stack_entry out aliases anchor", [&] {
        DeviceBuffer s(64 * 2 * 4), p(64 * 2 * 4);
        Tensor out(s.p, DType::FP32, {64, 2});
        ops::loop_stack_entry(out, Tensor(p.p, DType::FP32, {64, 2}), 4,
                              Tensor(f.p, DType::FP32, {64}), Tensor(f.p, DType::FP32, {64}),
                              Tensor(f.p, DType::FP32, {128, 4}), Tensor(f.p, DType::FP32, {4, 64}),
                              {}, {}, ops::LoopEntryScale::RmsMatch, out, arena, nullptr);
    });
    refuse("loop_stack_mix_project stats too short", [&] {
        DeviceBuffer s(64 * 4 * 4), stats(4 * sizeof(float));
        Tensor ut(u.p, DType::FP32, {8, 4}), st(stats.p, DType::FP32, {4});
        const std::array mixers{ops::LoopMixDown{Tensor(f.p, DType::FP32, {64}),
                                                 Tensor(f.p, DType::FP32, {64, 8})}};
        ops::loop_stack_mix_project(Tensor(s.p, DType::FP32, {64, 4}), 4, mixers, ut, st, nullptr);
    });
    refuse("loop_stack_cd_hidden groups apart from W", [&] {
        DeviceBuffer s(64 * 4 * 4), r(64 * 4 * 4), lane(4), row(16);
        Tensor mt(s.p, DType::FP32, {64, 4});
        const ops::LoopLaneOmega omega{.lane_omega = Tensor(lane.p, DType::FP32, {1}),
                                       .rows = Tensor(row.p, DType::I32, {4}), .row_width = 1};
        ops::loop_stack_cd_hidden(mt, Tensor(r.p, DType::FP32, {64, 4}), 3, omega, true, nullptr);
    });
    refuse("loop_cd_logits reference aliases z", [&] {
        DeviceBuffer lane(4), row(4);
        const ops::LoopLaneOmega omega{.lane_omega = Tensor(lane.p, DType::FP32, {1}),
                                       .rows = Tensor(row.p, DType::I32, {1}), .row_width = 4};
        ops::loop_cd_logits(x, x, omega, false, 64, arena, nullptr);
    });
    return failures;
}

} // namespace

INFERNIX_OP_TEST(loop) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // The 27B adapter's products: stacked GDN/attention inputs (R 48), MLP down (K 17408), the
    // output projections (K 6144), the mixer (R 128): row blocks over one to eight column tiles
    // (T <= 64) and the prompt tiles past them.
    for (const std::int32_t columns : {1, 7, 8, 9, 64, 65, 300}) {
        failures += run_project(5120, {16, 16, 16}, columns, 100 + columns);
    }
    failures += run_project(17408, {16}, 3, 7);
    failures += run_project(17408, {16}, 130, 8);
    failures += run_project(6144, {16}, 2, 9);
    failures += run_project(5120, {128}, 33, 11);
    failures += run_project(100, {5, 20, 3}, 3, 10); // ragged tiles
    failures += run_project(102, {5, 20, 3}, 3, 12); // K not a multiple of four: the tiles
    // Prompt chunks: the MLP down product over 1024 columns, the mixer's 128 rows, ragged tiles and
    // K past a chunk's last whole four.
    failures += run_project(17408, {16}, 1024, 13);
    failures += run_project(5120, {128}, 130, 14);
    failures += run_project(102, {5, 20, 3}, 97, 15);
    failures += run_expand(10240, 16, 48, 0, 1, true, 20);
    failures += run_expand(48, 16, 48, 16, 9, true, 21);
    failures += run_expand(17408, 16, 16, 0, 70, true, 22);
    failures += run_expand(5120, 16, 16, 0, 5, false, 23);
    failures += run_expand(6144, 16, 48, 32, 3, true, 24);
    // Rows of a wider plane: the up rows of a gate/up plane, the b rows of the gating plane.
    failures += run_expand(17408, 16, 16, 0, 9, true, 25, 34816, 17408);
    failures += run_expand(48, 16, 48, 32, 4, true, 26, 96, 48);
    // One lane a row (R 4), a partly idle group (R 48 over 16 lanes) and a warp a row (R 128).
    failures += run_expand(5120, 4, 4, 0, 3, true, 27);
    failures += run_expand(6144, 48, 48, 0, 2, false, 28);
    failures += run_expand(5120, 128, 128, 0, 11, true, 29);
    // A tensor-parallel rank's FP32 residual partial.
    failures += run_expand(5120, 16, 16, 0, 9, true, 30, 0, 0, true);
    failures += run_expand(5120, 16, 48, 32, 1, false, 31, 0, 0, true);
    // Prompt chunks past 64 columns: the up rows of a gate/up plane, ranks 48 and 128, an FP32
    // partial, and rows that leave a block partly idle.
    failures += run_expand(17408, 16, 16, 0, 1024, true, 32, 34816, 17408);
    failures += run_expand(6144, 48, 48, 0, 97, false, 33);
    failures += run_expand(5120, 128, 128, 0, 130, true, 34);
    failures += run_expand(5120, 16, 48, 32, 65, true, 35, 0, 0, true);
    failures += run_expand(100, 16, 16, 0, 70, true, 36);
    for (const std::int32_t columns : {1, 9, 70, 130}) {
        failures += run_entry(5120, 128, columns, columns != 9, 30 + columns);
        failures += run_mix(5120, 128, columns, columns != 9, 40 + columns);
    }
    failures += run_entry(5120, 64, 3, true, 37);
    failures += run_mix(2048, 32, 5, true, 47);
    // A pass's sixteen mixers of the 27B adapter at decode and verification widths, seventeen
    // over two launches, and the prompt tiles past 64 columns.
    failures += run_mix_together(5120, 16, 128, 1, 70);
    failures += run_mix_together(5120, 16, 128, 9, 71);
    failures += run_mix_together(2048, 17, 32, 64, 72);
    failures += run_mix_together(1024, 3, 16, 65, 73);
    failures += run_mix_together(2048, 4, 128, 130, 74);
    // The attention's query, key and value updates (one plane a wider one's rows), an FP32 pair.
    failures += run_expand_many({6144, 1024, 1024}, 16, 1, false, 80);
    failures += run_expand_many({6144, 1024, 1024}, 16, 9, false, 81);
    failures += run_expand_many({48, 48, 48, 48}, 16, 70, false, 82);
    failures += run_expand_many({5120, 5120}, 16, 3, true, 83);
    failures += run_expand_many({6144, 1024, 1024}, 16, 97, false, 84);
    failures += run_expand_many({5120, 5120}, 16, 130, true, 85);
    // The GDN controls: both updated, split and plane layouts, one or no update, ranks apart.
    for (const std::int32_t columns : {1, 8, 9, 70, 130}) {
        failures += run_gdn_gating(48, columns, 16, 16, false, 90 + columns);
        failures += run_gdn_gating(48, columns, 16, 16, true, 190 + columns);
    }
    failures += run_gdn_gating(48, 97, 16, 8, true, 99);
    failures += run_gdn_gating(48, 70, 0, 16, false, 100); // Infernix gates the 48-head geometry only
    failures += run_gdn_gating(48, 3, 16, 0, false, 95);
    failures += run_gdn_gating(48, 5, 0, 16, true, 96);
    failures += run_gdn_gating(48, 2, 0, 0, false, 97);
    failures += run_gdn_gating(48, 4, 16, 8, true, 98);
    // Qwen3.8-Flash-Next's stack (four streams of 2560): the entry of rank 128 under both scales,
    // a pass's sixteen mixers of rank 128, LoopCD over the stack or per stream; decode,
    // verification and prompt widths, and small odd shapes past the tiles.
    for (const std::int32_t columns : {1, 9, 70}) {
        failures += run_stack_entry(4, 2560, 128, columns, ops::LoopEntryScale::ReferenceRms,
                                    columns != 9, 120 + columns);
    }
    failures += run_stack_entry(4, 2560, 128, 5, ops::LoopEntryScale::RmsMatch, true, 121);
    failures += run_stack_entry(2, 12, 8, 130, ops::LoopEntryScale::RmsMatch, false, 122);
    failures += run_stack_entry(3, 20, 4, 65, ops::LoopEntryScale::ReferenceRms, true, 123);
    failures += run_stack_mix(4, 2560, 16, 128, 1, 124);
    failures += run_stack_mix(4, 2560, 16, 128, 9, 125);
    failures += run_stack_mix(4, 2560, 3, 128, 70, 126);
    failures += run_stack_mix(2, 36, 17, 8, 65, 127);
    failures += run_stack_cd(4, 2560, 1, 4, {0.15F, 0.0F}, {0, 1, 0, 3}, true, 128);
    failures += run_stack_cd(4, 2560, 4, 3, {0.3F}, {0, 0, 0}, true, 129);
    failures += run_stack_cd(4, 2560, 1, 2, {-0.2F}, {0, 0}, false, 130);
    failures += run_cd(5120, 6, 1, {0.15F, 0.0F, 0.3F}, {0, 1, 2, 0, 5, 2}, true, 50);
    failures += run_cd(5120, 8, 2, {0.15F}, {0, 0, 0, 0}, true, 51);
    failures += run_cd(5120, 3, 1, {-0.2F, 0.4F}, {0, 1, 1}, false, 52);
    // LoopCD-Logits: Inkling 2's 200,058 logits with its 200,058-token domain or a narrower one,
    // one weight for every column (the executor's form) or per lane with an idle lane, a decode
    // step, a verification and a head chunk; small vocabularies leave pieces short or empty.
    for (const bool adaptive : {true, false}) {
        failures += run_cd_logits(200058, 200058, 1, 64, {0.5F}, {0}, adaptive, 110);
        failures += run_cd_logits(200058, 199998, 9, 64, {1.0F}, {0}, adaptive, 111);
        failures += run_cd_logits(200058, 200058, 64, 64, {0.3F}, {0}, adaptive, 112);
        failures += run_cd_logits(1000, 997, 6, 2, {0.5F, 0.0F, 1.5F}, {0, 1, 2}, adaptive, 113);
        failures += run_cd_logits(40, 40, 3, 1, {0.7F, -0.4F}, {1, 0, 5}, adaptive, 114);
        failures += run_cd_logits(31, 20, 4, 4, {2.0F}, {0}, adaptive, 115);
    }
    failures += run_cd_logits(200058, 200058, 3, 64, {0.0F}, {0}, true, 116);
    failures += run_reweight(5120, 1, true, false, 60);
    failures += run_reweight(5120, 37, true, true, 61);
    failures += run_reweight(2048, 5, false, false, 62);
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " loop\n";
    return failures ? 1 : 0;
}
