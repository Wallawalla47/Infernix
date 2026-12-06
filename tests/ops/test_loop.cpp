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

// --- width invariance -----------------------------------------------------------------------

// A column's bytes from loop_entry and loop_mix do not depend on the other columns of a call of up to 64 columns: a
// call over `columns` columns in slices of at most 64 (as a verification call wider than 64 runs them,
// TextContext::run_layers) writes each column's bytes as a one-column call does.
int run_width_invariance(std::int32_t hidden, std::int32_t rank, std::int32_t columns, std::uint32_t seed) {
    const std::string label = "loop width invariance H=" + std::to_string(hidden) + " R=" + std::to_string(rank) +
                              " T=" + std::to_string(columns);
    const auto anchor   = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto x        = uniform(std::size_t(hidden) * columns, seed + 2, -8.0F, 8.0F, true);
    const auto ws = uniform(hidden, seed + 3, 0.2F, 1.8F), wa = uniform(hidden, seed + 4, 0.2F, 1.8F);
    const auto entry_down = uniform(std::size_t(2 * hidden) * rank, seed + 5, -0.03F, 0.03F);
    const auto mix_down   = uniform(std::size_t(hidden) * rank, seed + 6, -0.03F, 0.03F);
    const auto up         = uniform(std::size_t(rank) * hidden, seed + 7, -0.1F, 0.1F);
    const GateRow gs(hidden, seed + 8, 0.8F, true), gm(hidden, seed + 11, 0.5F, true);
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer ded = to_device_f32(entry_down), dmd = to_device_f32(mix_down), du = to_device_f32(up);
    DeviceBuffer entry_sliced(std::size_t(hidden) * columns * 2), entry_alone(std::size_t(hidden) * columns * 2);
    DeviceBuffer mix_sliced = to_device_bf16(x), mix_alone = to_device_bf16(x);
    const std::int32_t widest = std::min(columns, std::int32_t{64});
    Workspace scratch(std::max(ops::loop_entry_workspace_bytes(rank, 1, widest),
                               ops::loop_mix_workspace_bytes(rank, 1, widest)));
    const auto column = [&](const void* base, std::int32_t first, std::int32_t width) {
        return Tensor(static_cast<std::uint8_t*>(const_cast<void*>(base)) + std::size_t(first) * hidden * 2, DType::BF16,
                      {hidden, width});
    };
    const auto run = [&](std::int32_t first, std::int32_t width, void* entry_out, void* mix_x) {
        WorkspaceArena arena = scratch.arena();
        Tensor out           = column(entry_out, first, width);
        ops::loop_entry(column(da.p, first, width), column(dm.p, first, width), Tensor(dws.p, DType::FP32, {hidden}),
                        Tensor(dwa.p, DType::FP32, {hidden}), Tensor(ded.p, DType::FP32, {2 * hidden, rank}),
                        Tensor(du.p, DType::FP32, {rank, hidden}), gs.row(hidden), gm.row(hidden), out, arena,
                        nullptr);
        WorkspaceArena mix_arena = scratch.arena();
        Tensor xt                = column(mix_x, first, width);
        ops::loop_mix(xt, column(dm.p, first, width), Tensor(dws.p, DType::FP32, {hidden}),
                      Tensor(dmd.p, DType::FP32, {hidden, rank}), Tensor(du.p, DType::FP32, {rank, hidden}),
                      gs.row(hidden), gm.row(hidden), mix_arena, nullptr);
    };
    for (std::int32_t first = 0; first < columns; first += 64) {
        run(first, std::min(std::int32_t{64}, columns - first), entry_sliced.p, mix_sliced.p);
    }
    for (std::int32_t t = 0; t < columns; ++t) { run(t, 1, entry_alone.p, mix_alone.p); }
    cuda_synchronize();
    const std::size_t count = std::size_t(hidden) * columns;
    int failures            = 0;
    if (from_device<std::uint16_t>(entry_sliced, count) != from_device<std::uint16_t>(entry_alone, count)) {
        std::cerr << label << ": loop_entry's columns differ from one-column calls\n";
        ++failures;
    }
    if (from_device<std::uint16_t>(mix_sliced, count) != from_device<std::uint16_t>(mix_alone, count)) {
        std::cerr << label << ": loop_mix's columns differ from one-column calls\n";
        ++failures;
    }
    return failures;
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

// --- stack forms ----------------------------------------------------------------------------

// Per-stream mean square of v (S streams of H values) for stream s.
double stream_ms(const std::vector<double>& v, std::int32_t hidden, std::int32_t s) {
    double sum = 0.0;
    for (std::int32_t i = 0; i < hidden; ++i) { sum += v[std::size_t(s) * hidden + i] * v[std::size_t(s) * hidden + i]; }
    return sum / double(hidden);
}

std::string form_label(const ops::LoopStackForm& form) {
    return std::string(form.entry_scale == ops::LoopEntryScale::RmsMatch ? " rms_match" : " reference_rms") +
           (form.delta_scale == ops::LoopDeltaScale::RmsMatch ? " delta_matched" : " delta_raw");
}

// The stack entry against FP64 from the represented inputs.
int run_stack_entry(std::int32_t streams, std::int32_t hidden, std::int32_t rank, std::int32_t columns,
                    ops::LoopStackForm form, std::uint32_t seed) {
    form.streams             = streams;
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_entry S=" + std::to_string(streams) + " H=" + std::to_string(hidden) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns) + form_label(form);
    const auto anchor   = uniform(std::size_t(width) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(width) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto ws       = uniform(width, seed + 2, 0.2F, 1.8F);
    const auto wa       = uniform(width, seed + 3, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(2 * width) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * width, seed + 5, -0.1F, 0.1F);
    const GateRow gs(width, seed + 6, 0.8F, true), gm(width, seed + 9, 0.5F, true);
    const bool matched = form.delta_scale == ops::LoopDeltaScale::RmsMatch;
    std::vector<double> expected(std::size_t(width) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(width), a(width), ns(width), cat(2 * width), delta(width, 0.0);
        for (std::int32_t i = 0; i < width; ++i) {
            m[i] = previous[std::size_t(t) * width + i];
            a[i] = anchor[std::size_t(t) * width + i];
        }
        for (std::int32_t s = 0; s < streams; ++s) {
            const double inverse_m = 1.0 / std::sqrt(stream_ms(m, hidden, s) + 1e-6);
            const double inverse_a = 1.0 / std::sqrt(stream_ms(a, hidden, s) + 1e-6);
            for (std::int32_t j = 0; j < hidden; ++j) {
                const std::int32_t i = s * hidden + j;
                ns[i]                = m[i] * double(ws[i]) * inverse_m;
                cat[i]               = ns[i];
                cat[width + i]       = a[i] * double(wa[i]) * inverse_a;
            }
        }
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < 2 * width; ++k) { u[r] += double(down[std::size_t(r) * 2 * width + k]) * cat[k]; }
        }
        for (std::int32_t i = 0; i < width; ++i) {
            for (std::int32_t r = 0; r < rank; ++r) { delta[i] += double(up[std::size_t(i) * rank + r]) * u[r]; }
        }
        for (std::int32_t s = 0; s < streams; ++s) {
            const double rms_a = std::sqrt(stream_ms(a, hidden, s) + 1e-6);
            const double scale = form.entry_scale == ops::LoopEntryScale::RmsMatch
                                     ? rms_a / std::sqrt(stream_ms(ns, hidden, s) + 1e-6)
                                     : rms_a;
            const double k     = matched ? rms_a / std::sqrt(stream_ms(delta, hidden, s) + 1e-6) : 1.0;
            for (std::int32_t j = 0; j < hidden; ++j) {
                const std::int32_t i = s * hidden + j;
                const double g       = matched ? std::tanh(gm.value(i)) : gm.value(i);
                expected[std::size_t(t) * width + i] =
                    a[i] + std::tanh(gs.value(i)) * (ns[i] * scale - a[i]) + g * delta[i] * k;
            }
        }
    }
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    GuardedDeviceBuffer dout(expected.size() * sizeof(std::uint16_t));
    Workspace scratch(ops::loop_stack_entry_workspace_bytes(form, width, rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor out(dout.data(), DType::BF16, {width, columns});
    ops::loop_stack_entry(Tensor(da.p, DType::BF16, {width, columns}), Tensor(dm.p, DType::BF16, {width, columns}),
                          form, Tensor(dws.p, DType::FP32, {width}), Tensor(dwa.p, DType::FP32, {width}),
                          Tensor(dd.p, DType::FP32, {2 * width, rank}), Tensor(du.p, DType::FP32, {rank, width}),
                          gs.row(width), gm.row(width), out, arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dout.data(), expected.size()), expected, bf16_store()) +
           dout.verify_guards(label);
}

// A pass's stack mixers: their u rows against FP64, then each mixer's update of x against FP64
// from the x it reads.
int run_stack_mix(std::int32_t streams, std::int32_t hidden, std::int32_t mixers, std::int32_t rank,
                  std::int32_t columns, ops::LoopStackForm form, std::uint32_t seed) {
    form.streams             = streams;
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_mix S=" + std::to_string(streams) + " H=" + std::to_string(hidden) +
                              " mixers=" + std::to_string(mixers) + " R=" + std::to_string(rank) +
                              " T=" + std::to_string(columns) + form_label(form);
    const bool matched  = form.delta_scale == ops::LoopDeltaScale::RmsMatch;
    const auto x        = uniform(std::size_t(width) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(width) * columns, seed + 1, -12.0F, 12.0F, true);
    struct Mixer {
        std::vector<float> w, down, up;
        GateRow kappa, gamma;
        DeviceBuffer dw, dd, du;
        Mixer(std::int32_t width, std::int32_t rank, std::uint32_t seed)
            : w(uniform(width, seed, 0.2F, 1.8F)), down(uniform(std::size_t(width) * rank, seed + 1, -0.03F, 0.03F)),
              up(uniform(std::size_t(rank) * width, seed + 2, -0.1F, 0.1F)),
              kappa(width, seed + 3, 0.2F, seed % 2 == 0), gamma(width, seed + 6, 0.5F, true), dw(to_device_f32(w)),
              dd(to_device_f32(down)), du(to_device_f32(up)) {}
    };
    std::vector<std::unique_ptr<Mixer>> all;
    for (std::int32_t i = 0; i < mixers; ++i) {
        all.push_back(std::make_unique<Mixer>(width, rank, seed + 10 + 10 * std::uint32_t(i)));
    }
    const std::int32_t total = mixers * rank;
    std::vector<double> expected_u(std::size_t(total) * columns), magnitude(expected_u.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(width);
        for (std::int32_t k = 0; k < width; ++k) { m[k] = previous[std::size_t(t) * width + k]; }
        std::vector<double> inverse(streams);
        for (std::int32_t s = 0; s < streams; ++s) { inverse[s] = 1.0 / std::sqrt(stream_ms(m, hidden, s) + 1e-6); }
        for (std::int32_t i = 0; i < mixers; ++i) {
            for (std::int32_t r = 0; r < rank; ++r) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t k = 0; k < width; ++k) {
                    const double term = double(all[i]->down[std::size_t(r) * width + k]) * m[k] *
                                        double(all[i]->w[k]) * inverse[k / hidden];
                    sum += term;
                    size += std::abs(term);
                }
                expected_u[std::size_t(t) * total + std::size_t(i) * rank + r] = sum;
                magnitude[std::size_t(t) * total + std::size_t(i) * rank + r]  = size;
            }
        }
    }
    DeviceBuffer dm = to_device_bf16(previous), dx = to_device_bf16(x);
    GuardedDeviceBuffer du(std::size_t(total) * columns * sizeof(float));
    DeviceBuffer stats(std::size_t(streams) * columns * sizeof(float));
    Tensor u(du.data(), DType::FP32, {total, columns});
    Tensor stats_t(stats.p, DType::FP32, {streams * columns});
    std::vector<ops::LoopMixDown> downs;
    for (const auto& mixer : all) {
        downs.push_back({Tensor(mixer->dw.p, DType::FP32, {width}), Tensor(mixer->dd.p, DType::FP32, {width, rank})});
    }
    ops::loop_stack_mix_project(Tensor(dm.p, DType::BF16, {width, columns}), streams, downs, u, stats_t, nullptr);
    cuda_synchronize();
    std::vector<float> got_u(expected_u.size());
    du.copy_to_host(got_u.data(), got_u.size() * sizeof(float));
    int failures = verify_sums(label, std::vector<double>(got_u.begin(), got_u.end()), expected_u, magnitude) +
                   du.verify_guards(label);
    Workspace scratch(ops::loop_stack_mix_apply_workspace_bytes(form, width, columns, columns));
    Tensor xt(dx.p, DType::BF16, {width, columns});
    for (std::int32_t i = 0; i < mixers; ++i) {
        const Mixer& mixer = *all[i];
        const auto before  = from_device_bf16(dx, x.size());
        std::vector<double> expected(before.size());
        for (std::int32_t t = 0; t < columns; ++t) {
            std::vector<double> v(width), d(width, 0.0);
            for (std::int32_t k = 0; k < width; ++k) {
                v[k] = before[std::size_t(t) * width + k];
                for (std::int32_t r = 0; r < rank; ++r) {
                    d[k] += double(mixer.up[std::size_t(k) * rank + r]) *
                            double(got_u[std::size_t(t) * total + std::size_t(i) * rank + r]);
                }
            }
            for (std::int32_t s = 0; s < streams; ++s) {
                const double k = matched ? std::sqrt(stream_ms(v, hidden, s) + 1e-6) /
                                               std::sqrt(stream_ms(d, hidden, s) + 1e-6)
                                         : 1.0;
                for (std::int32_t j = 0; j < hidden; ++j) {
                    const std::int32_t e = s * hidden + j;
                    const double dk      = matched ? std::tanh(mixer.kappa.value(e)) : mixer.kappa.value(e);
                    const double g       = matched ? std::tanh(mixer.gamma.value(e)) : mixer.gamma.value(e);
                    expected[std::size_t(t) * width + e] = v[e] + dk * v[e] + g * d[e] * k;
                }
            }
        }
        WorkspaceArena arena = scratch.arena();
        ops::loop_stack_mix_apply(xt, u, i * rank, Tensor(mixer.du.p, DType::FP32, {rank, width}),
                                  mixer.kappa.row(width), mixer.gamma.row(width), form, arena, nullptr);
        cuda_synchronize();
        failures += verify_pointwise(label + " mixer " + std::to_string(i), from_device_bf16(dx, x.size()), expected,
                                     bf16_store());
    }
    return failures;
}

// The stack entry's and mixers' columns in calls of up to 64 columns are one-column calls' bytes.
int run_stack_width_invariance(std::int32_t streams, std::int32_t hidden, std::int32_t rank, std::int32_t columns,
                               ops::LoopStackForm form, std::uint32_t seed) {
    form.streams             = streams;
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack width invariance W=" + std::to_string(width) + " T=" +
                              std::to_string(columns) + form_label(form);
    const auto anchor   = uniform(std::size_t(width) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(width) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto x        = uniform(std::size_t(width) * columns, seed + 2, -8.0F, 8.0F, true);
    const auto ws = uniform(width, seed + 3, 0.2F, 1.8F), wa = uniform(width, seed + 4, 0.2F, 1.8F);
    const auto entry_down = uniform(std::size_t(2 * width) * rank, seed + 5, -0.03F, 0.03F);
    const auto mix_down   = uniform(std::size_t(width) * rank, seed + 6, -0.03F, 0.03F);
    const auto up         = uniform(std::size_t(rank) * width, seed + 7, -0.1F, 0.1F);
    const GateRow gs(width, seed + 8, 0.8F, true), gm(width, seed + 11, 0.5F, true);
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer ded = to_device_f32(entry_down), dmd = to_device_f32(mix_down), du = to_device_f32(up);
    DeviceBuffer entry_sliced(std::size_t(width) * columns * 2), entry_alone(std::size_t(width) * columns * 2);
    DeviceBuffer mix_sliced = to_device_bf16(x), mix_alone = to_device_bf16(x);
    DeviceBuffer ubuf(std::size_t(rank) * 64 * 4), sbuf(std::size_t(streams) * 64 * 4);
    const std::int32_t widest = std::min(columns, std::int32_t{64});
    Workspace scratch(std::max(ops::loop_stack_entry_workspace_bytes(form, width, rank, 1, widest),
                               ops::loop_stack_mix_apply_workspace_bytes(form, width, 1, widest)));
    const auto column = [&](const void* base, std::int32_t first, std::int32_t n) {
        return Tensor(static_cast<std::uint8_t*>(const_cast<void*>(base)) + std::size_t(first) * width * 2, DType::BF16,
                      {width, n});
    };
    const std::array mixers{ops::LoopMixDown{Tensor(dws.p, DType::FP32, {width}),
                                             Tensor(dmd.p, DType::FP32, {width, rank})}};
    const auto run = [&](std::int32_t first, std::int32_t n, void* entry_out, void* mix_x) {
        WorkspaceArena arena = scratch.arena();
        Tensor out           = column(entry_out, first, n);
        ops::loop_stack_entry(column(da.p, first, n), column(dm.p, first, n), form, Tensor(dws.p, DType::FP32, {width}),
                              Tensor(dwa.p, DType::FP32, {width}), Tensor(ded.p, DType::FP32, {2 * width, rank}),
                              Tensor(du.p, DType::FP32, {rank, width}), gs.row(width), gm.row(width), out, arena,
                              nullptr);
        Tensor ut(ubuf.p, DType::FP32, {rank, n}), st(sbuf.p, DType::FP32, {streams * n});
        ops::loop_stack_mix_project(column(dm.p, first, n), streams, mixers, ut, st, nullptr);
        WorkspaceArena mix_arena = scratch.arena();
        Tensor xt                = column(mix_x, first, n);
        ops::loop_stack_mix_apply(xt, ut, 0, Tensor(du.p, DType::FP32, {rank, width}), gs.row(width), gm.row(width),
                                  form, mix_arena, nullptr);
    };
    for (std::int32_t first = 0; first < columns; first += 64) {
        run(first, std::min(std::int32_t{64}, columns - first), entry_sliced.p, mix_sliced.p);
    }
    for (std::int32_t t = 0; t < columns; ++t) { run(t, 1, entry_alone.p, mix_alone.p); }
    cuda_synchronize();
    const std::size_t count = std::size_t(width) * columns;
    int failures            = 0;
    if (from_device<std::uint16_t>(entry_sliced, count) != from_device<std::uint16_t>(entry_alone, count)) {
        std::cerr << label << ": loop_stack_entry's columns differ from one-column calls\n";
        ++failures;
    }
    if (from_device<std::uint16_t>(mix_sliced, count) != from_device<std::uint16_t>(mix_alone, count)) {
        std::cerr << label << ": the stack mixer's columns differ from one-column calls\n";
        ++failures;
    }
    return failures;
}

int run_stack_cd(std::int32_t streams, std::int32_t hidden, std::int32_t groups, std::int32_t columns,
                 const std::vector<float>& lane_omega, const std::vector<int>& rows, std::uint32_t seed) {
    const std::int32_t width = streams * hidden;
    const std::string label  = "loop_stack_cd_hidden W=" + std::to_string(width) + " groups=" + std::to_string(groups);
    const auto m             = uniform(std::size_t(width) * columns, seed, -10.0F, 10.0F, true);
    const auto reference     = uniform(std::size_t(width) * columns, seed + 1, -10.0F, 10.0F, true);
    std::vector<double> expected(m.begin(), m.end());
    const std::int32_t length = width / groups;
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane     = rows[t];
        const double omega = lane >= 0 && lane < int(lane_omega.size()) ? lane_omega[lane] : 0.0;
        if (omega == 0.0) { continue; }
        for (std::int32_t g = 0; g < groups; ++g) {
            std::vector<double> mv(length), h(length);
            for (std::int32_t i = 0; i < length; ++i) {
                const std::size_t index = std::size_t(t) * width + std::size_t(g) * length + i;
                mv[i]                   = m[index];
                h[i]                    = mv[i] + omega * (mv[i] - double(reference[index]));
            }
            const double scale = std::sqrt(mean_square(mv) + 1e-6) / std::sqrt(mean_square(h) + 1e-6);
            for (std::int32_t i = 0; i < length; ++i) {
                expected[std::size_t(t) * width + std::size_t(g) * length + i] = h[i] * scale;
            }
        }
    }
    DeviceBuffer dm = to_device_bf16(m), dr = to_device_bf16(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    Tensor mt(dm.p, DType::BF16, {width, columns});
    const ops::LoopLaneOmega lanes{
        .lane_omega = Tensor(domega.p, DType::FP32, {static_cast<std::int32_t>(lane_omega.size())}),
        .rows       = Tensor(drows.p, DType::I32, {static_cast<std::int32_t>(rows.size())}),
        .row_width  = 1};
    ops::loop_stack_cd_hidden(mt, Tensor(dr.p, DType::BF16, {width, columns}), groups, lanes, true, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(dm, m.size());
    int failures   = verify_pointwise(label, got, expected, bf16_store());
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane = rows[t];
        if (lane >= 0 && lane < int(lane_omega.size()) && lane_omega[lane] != 0.0F) { continue; }
        for (std::int32_t i = 0; i < width; ++i) {
            if (got[std::size_t(t) * width + i] != double(m[std::size_t(t) * width + i])) {
                std::cerr << label << ": a column of omega zero changed\n";
                return failures + 1;
            }
        }
    }
    return failures;
}

// --- lowrank_project and lowrank_expand_add ------------------------------------------------------

// One product of x through `ranks.size()` down matrices, then one expansion each into its own destination (BF16 or
// FP32, columns `stride` elements apart when larger than its rows, the rows past its own left untouched): u against
// FP64 and each destination against fl(dest + sum_r B[n, r] g[r] u[r]) evaluated in FP64.
int run_lowrank(std::int32_t inputs, const std::vector<std::int32_t>& ranks, const std::vector<std::int32_t>& outputs,
                std::int32_t columns, bool gated, bool fp32_out, std::int32_t stride, std::uint32_t seed) {
    const std::string label = "lowrank K=" + std::to_string(inputs) + " T=" + std::to_string(columns) +
                              (gated ? " gated" : " ungated") + (fp32_out ? " fp32" : "");
    const auto count = ranks.size();
    const auto x     = uniform(std::size_t(inputs) * columns, seed, -4.0F, 4.0F, true);
    std::int32_t total = 0;
    std::vector<std::vector<float>> downs, ups, passes, remainings, destinations;
    for (std::size_t e = 0; e < count; ++e) {
        downs.push_back(uniform(std::size_t(ranks[e]) * inputs, seed + 10 * std::uint32_t(e) + 1, -0.05F, 0.05F));
        ups.push_back(uniform(std::size_t(outputs[e]) * ranks[e], seed + 10 * std::uint32_t(e) + 2, -0.2F, 0.2F));
        passes.push_back(uniform(ranks[e], seed + 10 * std::uint32_t(e) + 3, -0.5F, 0.5F));
        remainings.push_back(uniform(ranks[e], seed + 10 * std::uint32_t(e) + 4, -0.5F, 0.5F));
        const std::int32_t width = std::max(outputs[e], stride);
        destinations.push_back(uniform(std::size_t(width) * columns, seed + 10 * std::uint32_t(e) + 5, -8.0F, 8.0F, true));
        total += ranks[e];
    }
    constexpr float kScale = 2.0F; // alpha 32 over rank 16
    // FP64 u and each destination.
    std::vector<double> u(std::size_t(total) * columns), u_magnitude(u.size());
    for (std::int32_t t = 0, offset = 0; t < columns; ++t, offset = 0) {
        for (std::size_t e = 0; e < count; ++e) {
            for (std::int32_t r = 0; r < ranks[e]; ++r) {
                double sum = 0.0, magnitude = 0.0;
                for (std::int32_t k = 0; k < inputs; ++k) {
                    const double p = double(downs[e][std::size_t(r) * inputs + k]) * x[std::size_t(t) * inputs + k];
                    sum += p;
                    magnitude += std::abs(p);
                }
                u[std::size_t(t) * total + offset + r]           = sum;
                u_magnitude[std::size_t(t) * total + offset + r] = magnitude;
            }
            offset += ranks[e];
        }
    }
    std::vector<DeviceBuffer> d_downs, d_ups, d_pass, d_rem, d_dest;
    std::vector<Tensor> down_tensors, dest_tensors(count);
    std::vector<ops::LowRankExpansion> expansions;
    for (std::size_t e = 0; e < count; ++e) {
        d_downs.push_back(to_device_f32(downs[e]));
        d_ups.push_back(to_device_f32(ups[e]));
        d_pass.push_back(to_device_f32(passes[e]));
        d_rem.push_back(to_device_f32(remainings[e]));
        d_dest.push_back(fp32_out ? to_device_f32(destinations[e]) : to_device_bf16(destinations[e]));
    }
    std::int32_t offset = 0;
    for (std::size_t e = 0; e < count; ++e) {
        down_tensors.push_back(Tensor(d_downs[e].p, DType::FP32, {inputs, ranks[e]}));
        const std::int32_t width = std::max(outputs[e], stride);
        dest_tensors[e] = Tensor(d_dest[e].p, fp32_out ? DType::FP32 : DType::BF16, {width, columns}).slice(0, 0, outputs[e]);
        ops::LowRankGate gate{.scale = kScale};
        if (gated) {
            gate.pass      = Tensor(d_pass[e].p, DType::FP32, {ranks[e]});
            gate.remaining = Tensor(d_rem[e].p, DType::FP32, {ranks[e]});
        }
        expansions.push_back({.rank_offset = offset,
                              .up          = Tensor(d_ups[e].p, DType::FP32, {ranks[e], outputs[e]}),
                              .gate        = gate,
                              .destination = &dest_tensors[e]});
        offset += ranks[e];
    }
    DeviceBuffer du(std::size_t(total) * columns * sizeof(float));
    Tensor ut(du.p, DType::FP32, {total, columns});
    DeviceBuffer dx = to_device_bf16(x);
    ops::lowrank_project(Tensor(dx.p, DType::BF16, {inputs, columns}), down_tensors, ut, nullptr);
    // Expansions sharing a rank go in one launch (all of these do).
    ops::lowrank_expand_add(ut, expansions, nullptr);
    cuda_synchronize();
    int failures = verify_sums(label + " u", from_device_f32(du, u.size()), u, u_magnitude);
    offset       = 0;
    for (std::size_t e = 0; e < count; ++e) {
        const std::int32_t width = std::max(outputs[e], stride);
        std::vector<double> expected(std::size_t(width) * columns), magnitude(expected.size());
        for (std::int32_t t = 0; t < columns; ++t) {
            for (std::int32_t n = 0; n < width; ++n) {
                const std::size_t i = std::size_t(t) * width + n;
                double value = destinations[e][i], mag = std::abs(value);
                if (n < outputs[e]) {
                    for (std::int32_t r = 0; r < ranks[e]; ++r) {
                        const double g = kScale * (1.0 + (gated ? double(passes[e][r]) + remainings[e][r] : 0.0));
                        const double p = double(ups[e][std::size_t(n) * ranks[e] + r]) * g *
                                         u[std::size_t(t) * total + offset + r];
                        value += p;
                        mag += std::abs(double(ups[e][std::size_t(n) * ranks[e] + r]) * g) *
                               u_magnitude[std::size_t(t) * total + offset + r];
                    }
                }
                expected[i]  = value;
                magnitude[i] = mag;
            }
        }
        const std::string which = label + " expansion " + std::to_string(e);
        failures += fp32_out ? verify_sums(which, from_device_f32(d_dest[e], expected.size()), expected, magnitude)
                             : verify_pointwise(which, from_device_bf16(d_dest[e], expected.size()), expected, bf16_store());
        offset += ranks[e];
    }
    return failures;
}

// A column's bytes from lowrank_project and lowrank_expand_add in a call of up to 64 columns are a one-column call's
// (a decode or verification call runs them in slices of at most 64).
int run_lowrank_width_invariance(std::int32_t inputs, std::int32_t rank, std::int32_t outputs, std::int32_t columns,
                                 std::uint32_t seed) {
    const std::string label = "lowrank width invariance T=" + std::to_string(columns);
    const auto x    = uniform(std::size_t(inputs) * columns, seed, -4.0F, 4.0F, true);
    const auto down = uniform(std::size_t(rank) * inputs, seed + 1, -0.05F, 0.05F);
    const auto up   = uniform(std::size_t(outputs) * rank, seed + 2, -0.2F, 0.2F);
    const auto pass = uniform(rank, seed + 3, -0.5F, 0.5F), remaining = uniform(rank, seed + 4, -0.5F, 0.5F);
    const auto y    = uniform(std::size_t(outputs) * columns, seed + 5, -8.0F, 8.0F, true);
    DeviceBuffer dx = to_device_bf16(x), dd = to_device_f32(down), du = to_device_f32(up);
    DeviceBuffer dp = to_device_f32(pass), dr = to_device_f32(remaining);
    DeviceBuffer sliced = to_device_bf16(y), alone = to_device_bf16(y);
    DeviceBuffer u(std::size_t(rank) * columns * sizeof(float));
    const auto run = [&](std::int32_t first, std::int32_t width, void* out) {
        const Tensor xt(static_cast<std::uint8_t*>(dx.p) + std::size_t(first) * inputs * 2, DType::BF16, {inputs, width});
        const Tensor down_t(dd.p, DType::FP32, {inputs, rank});
        Tensor ut(u.p, DType::FP32, {rank, width});
        ops::lowrank_project(xt, std::span<const Tensor>(&down_t, 1), ut, nullptr);
        Tensor yt(static_cast<std::uint8_t*>(out) + std::size_t(first) * outputs * 2, DType::BF16, {outputs, width});
        const ops::LowRankExpansion expansion{
            .rank_offset = 0,
            .up          = Tensor(du.p, DType::FP32, {rank, outputs}),
            .gate        = {.pass = Tensor(dp.p, DType::FP32, {rank}), .remaining = Tensor(dr.p, DType::FP32, {rank}),
                            .scale = 2.0F},
            .destination = &yt};
        ops::lowrank_expand_add(ut, std::span<const ops::LowRankExpansion>(&expansion, 1), nullptr);
    };
    for (std::int32_t first = 0; first < columns; first += 64) { run(first, std::min(std::int32_t{64}, columns - first), sliced.p); }
    for (std::int32_t t = 0; t < columns; ++t) { run(t, 1, alone.p); }
    cuda_synchronize();
    const std::size_t count = std::size_t(outputs) * columns;
    if (from_device<std::uint16_t>(sliced, count) != from_device<std::uint16_t>(alone, count)) {
        std::cerr << label << ": columns differ from one-column calls\n";
        return 1;
    }
    return 0;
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
    refuse("loop_entry out aliases anchor", [&] {
        Tensor anchor(a.p, DType::BF16, {64, 4}), previous(f.p, DType::BF16, {64, 4});
        ops::loop_entry(anchor, previous, Tensor(f.p, DType::FP32, {64}), Tensor(f.p, DType::FP32, {64}),
                        Tensor(f.p, DType::FP32, {128, 8}), Tensor(f.p, DType::FP32, {8, 64}), {}, {}, anchor, arena,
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
    return failures;
}

} // namespace

INFERNIX_OP_TEST(loop) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (const std::int32_t columns : {1, 9, 70, 130}) {
        failures += run_entry(5120, 128, columns, columns != 9, 30 + columns);
        failures += run_mix(5120, 128, columns, columns != 9, 40 + columns);
    }
    failures += run_entry(5120, 64, 3, true, 37);
    failures += run_mix(2048, 32, 5, true, 47);
    // A column's bytes in a call of up to 64 columns are a one-column call's; a wider verification call runs in slices.
    failures += run_width_invariance(5120, 128, 9, 140);
    failures += run_width_invariance(5120, 128, 64, 141);
    failures += run_width_invariance(5120, 128, 130, 142);
    // A pass's sixteen mixers of the 27B adapter at decode and verification widths, seventeen
    // over two launches, and the prompt tiles past 64 columns.
    failures += run_mix_together(5120, 16, 128, 1, 70);
    failures += run_mix_together(5120, 16, 128, 9, 71);
    failures += run_mix_together(2048, 17, 32, 64, 72);
    failures += run_mix_together(1024, 3, 16, 65, 73);
    failures += run_mix_together(2048, 4, 128, 130, 74);
    failures += run_cd(5120, 6, 1, {0.15F, 0.0F, 0.3F}, {0, 1, 2, 0, 5, 2}, true, 50);
    failures += run_cd(5120, 8, 2, {0.15F}, {0, 0, 0, 0}, true, 51);
    failures += run_cd(5120, 3, 1, {-0.2F, 0.4F}, {0, 1, 1}, false, 52);
    // Hyper-connection stacks: Qwen3.8-Flash-Next's (four streams of 2560; alesha-pro's version 3: the anchor's RMS
    // times the normed state, raw deltas, sixteen mixers, LoopCD over the stack) and Qwen4-35B-A3B's (four of 2048;
    // RMS-matched state and deltas, four mixers, LoopCD per stream) at decode, verification and prompt widths.
    using ops::LoopDeltaScale;
    using ops::LoopEntryScale;
    const ops::LoopStackForm flash{.entry_scale = LoopEntryScale::ReferenceRms, .delta_scale = LoopDeltaScale::Raw};
    const ops::LoopStackForm a3b{.entry_scale = LoopEntryScale::RmsMatch, .delta_scale = LoopDeltaScale::RmsMatch};
    for (const std::int32_t columns : {1, 9, 70}) {
        failures += run_stack_entry(4, 2560, 128, columns, flash, 120 + columns);
        failures += run_stack_entry(4, 2048, 128, columns, a3b, 220 + columns);
    }
    failures += run_stack_entry(4, 2048, 128, 5,
                                {.entry_scale = LoopEntryScale::ReferenceRms, .delta_scale = LoopDeltaScale::RmsMatch},
                                130);
    failures += run_stack_entry(2, 12, 8, 130, {.entry_scale = LoopEntryScale::RmsMatch}, 131);
    failures += run_stack_mix(4, 2560, 16, 128, 1, flash, 132);
    failures += run_stack_mix(4, 2048, 4, 128, 9, a3b, 133);
    failures += run_stack_mix(4, 2048, 4, 128, 70, a3b, 134);
    // Qwen4-35B-A3B's prompt calls: wide products in slices of up to 1,024 columns, an uneven one among them.
    failures += run_stack_entry(4, 2048, 128, 515, a3b, 140);
    failures += run_stack_entry(4, 2048, 128, 1024, a3b, 141);
    failures += run_stack_mix(4, 2048, 4, 128, 515, a3b, 142);
    failures += run_stack_mix(2, 16, 17, 8, 3, flash, 135);
    failures += run_stack_width_invariance(4, 2560, 128, 9, flash, 136);
    failures += run_stack_width_invariance(4, 2048, 128, 130, a3b, 137);
    failures += run_stack_cd(4, 2560, 1, 4, {0.15F, 0.0F}, {0, 1, 0, 3}, 138);
    failures += run_stack_cd(4, 2048, 4, 3, {0.15F}, {0, 0, 0}, 139);
    // Qwen3.8-Flash-Next's low-rank updates (rank 16, alpha 32): the Gated DeltaNet input projections' four from one
    // product (qkv 10240, z 6144, a and b 48 rows), the attention's q/k/v, the output projections (6144 and the shared
    // expert's 640 inputs) and the router's 512 FP32 logits in a plane of 513 rows; gated (a core visit) and ungated
    // (a coda visit) at decode, verification and prompt widths.
    failures += run_lowrank(2560, {16, 16, 16, 16}, {10240, 6144, 48, 48}, 1, true, false, 0, 300);
    failures += run_lowrank(2560, {16, 16, 16, 16}, {10240, 6144, 48, 48}, 9, true, false, 0, 301);
    failures += run_lowrank(2560, {16, 16, 16}, {12288, 512, 512}, 70, false, false, 0, 302);
    failures += run_lowrank(6144, {16}, {2560}, 64, true, false, 0, 303);
    failures += run_lowrank(640, {16}, {2560}, 515, true, false, 0, 304);
    failures += run_lowrank(2560, {16, 16, 16}, {512, 640, 640}, 3, true, false, 0, 305);
    failures += run_lowrank(2560, {16}, {512}, 9, true, true, 513, 306);
    failures += run_lowrank(2560, {16}, {512}, 130, false, true, 513, 307);
    failures += run_lowrank(2560, {16, 16}, {10240, 6144}, 7, true, false, 16384, 308);
    failures += run_lowrank_width_invariance(2560, 16, 6144, 130, 309);
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " loop\n";
    return failures ? 1 : 0;
}
