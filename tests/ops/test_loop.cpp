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

// --- the hyper-connection form ----------------------------------------------------------------

// FP64 per-stream RMS, sqrt(mean over [first, first + width) of v^2 + 1e-6).
double stream_rms(const std::vector<double>& v, std::int32_t first, std::int32_t width) {
    double sum = 0.0;
    for (std::int32_t i = first; i < first + width; ++i) { sum += v[i] * v[i]; }
    return std::sqrt(sum / width + 1e-6);
}

// up FP32 [R, H] (row i contiguous over R) -> its per-stream Gram matrix on the device, FP32 [R, R, G].
DeviceBuffer stream_gram(const DeviceBuffer& up, std::int32_t rank, std::int32_t hidden, std::int32_t streams) {
    DeviceBuffer gram(std::size_t(rank) * rank * streams * sizeof(float));
    Tensor out(gram.p, DType::FP32, {rank, rank, streams});
    ops::loop_stream_gram(Tensor(up.p, DType::FP32, {rank, hidden}), streams, out, nullptr);
    return gram;
}

int run_gram(std::int32_t hidden, std::int32_t rank, std::int32_t streams, std::uint32_t seed) {
    const std::string label = "loop_stream_gram H=" + std::to_string(hidden) + " G=" + std::to_string(streams);
    const auto up = uniform(std::size_t(rank) * hidden, seed, -0.1F, 0.1F);
    std::vector<double> expected(std::size_t(rank) * rank * streams), magnitude(expected.size());
    const std::int32_t width = hidden / streams;
    for (std::int32_t g = 0; g < streams; ++g) {
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t c = 0; c < rank; ++c) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t i = g * width; i < (g + 1) * width; ++i) {
                    const double term = double(up[std::size_t(i) * rank + r]) * double(up[std::size_t(i) * rank + c]);
                    sum += term;
                    size += std::abs(term);
                }
                expected[(std::size_t(g) * rank + r) * rank + c]  = sum;
                magnitude[(std::size_t(g) * rank + r) * rank + c] = size;
            }
        }
    }
    const DeviceBuffer dup  = to_device_f32(up);
    const DeviceBuffer gram = stream_gram(dup, rank, hidden, streams);
    cuda_synchronize();
    const auto got = from_device<float>(gram, expected.size());
    return verify_sums(label, std::vector<double>(got.begin(), got.end()), expected, magnitude);
}

// The trainer's FourStreamWorkspaceEntry (loop_math.py) in FP64.
int run_entry_streams(std::int32_t hidden, std::int32_t streams, std::int32_t rank, std::int32_t columns,
                      ops::LoopStreamForm form, std::uint32_t seed) {
    form.streams            = streams;
    const std::string label = "loop_entry_streams H=" + std::to_string(hidden) + " G=" + std::to_string(streams) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns) +
                              (form.delta_rms_match ? " v4" : "") + (form.mul_ref_rms ? " mul_ref_rms" : "");
    const std::int32_t width = hidden / streams;
    // Streams of different scales, as a hyper-connection residual has them.
    auto anchor   = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F);
    auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F);
    for (std::size_t k = 0; k < anchor.size(); ++k) {
        const float stream_scale = 1.0F + 0.75F * float((k % hidden) / width);
        anchor[k] *= stream_scale;
        previous[k] *= 2.0F - 0.3F * float((k % hidden) / width);
    }
    round_to_bf16(anchor);
    round_to_bf16(previous);
    const auto ws   = uniform(hidden, seed + 2, 0.9F, 1.1F);
    const auto wa   = uniform(hidden, seed + 3, 0.9F, 1.1F);
    const auto down = uniform(std::size_t(2 * hidden) * rank, seed + 4, -0.03F, 0.03F);
    const auto up   = uniform(std::size_t(rank) * hidden, seed + 5, -0.1F, 0.1F);
    const GateRow gs(hidden, seed + 6, 0.8F, true), gm(hidden, seed + 9, 0.5F, true);
    std::vector<double> expected(std::size_t(hidden) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden), a(hidden), ns(hidden), cat(2 * hidden), delta(hidden, 0.0);
        for (std::int32_t i = 0; i < hidden; ++i) {
            m[i] = previous[std::size_t(t) * hidden + i];
            a[i] = anchor[std::size_t(t) * hidden + i];
        }
        for (std::int32_t g = 0; g < streams; ++g) {
            const double rs = stream_rms(m, g * width, width), ra = stream_rms(a, g * width, width);
            for (std::int32_t i = g * width; i < (g + 1) * width; ++i) {
                ns[i]           = m[i] / rs * double(ws[i]);
                cat[i]          = ns[i];
                cat[hidden + i] = a[i] / ra * double(wa[i]);
            }
        }
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < 2 * hidden; ++k) { u[r] += double(down[std::size_t(r) * 2 * hidden + k]) * cat[k]; }
        }
        for (std::int32_t i = 0; i < hidden; ++i) {
            for (std::int32_t r = 0; r < rank; ++r) { delta[i] += double(up[std::size_t(i) * rank + r]) * u[r]; }
        }
        for (std::int32_t g = 0; g < streams; ++g) {
            const double ra      = stream_rms(a, g * width, width);
            const double s_scale = form.mul_ref_rms ? ra : ra / stream_rms(ns, g * width, width);
            const double d_scale = form.delta_rms_match ? ra / stream_rms(delta, g * width, width) : 1.0;
            for (std::int32_t i = g * width; i < (g + 1) * width; ++i) {
                const double s_hat = ns[i] * s_scale;
                const double mix   = form.delta_rms_match ? std::tanh(gm.value(i)) : gm.value(i);
                expected[std::size_t(t) * hidden + i] =
                    a[i] + std::tanh(gs.value(i)) * (s_hat - a[i]) + mix * delta[i] * d_scale;
            }
        }
    }
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    const DeviceBuffer gram = stream_gram(du, rank, hidden, streams);
    GuardedDeviceBuffer dout(expected.size() * sizeof(std::uint16_t));
    Workspace scratch(ops::loop_entry_streams_workspace_bytes(rank, streams, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor out(dout.data(), DType::BF16, {hidden, columns});
    ops::loop_entry_streams(Tensor(da.p, DType::BF16, {hidden, columns}), Tensor(dm.p, DType::BF16, {hidden, columns}),
                            Tensor(dws.p, DType::FP32, {hidden}), Tensor(dwa.p, DType::FP32, {hidden}),
                            Tensor(dd.p, DType::FP32, {2 * hidden, rank}), Tensor(du.p, DType::FP32, {rank, hidden}),
                            Tensor(gram.p, DType::FP32, {rank, rank, streams}), gs.row(hidden), gm.row(hidden), form,
                            out, arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dout.data(), expected.size()), expected, bf16_store()) +
           dout.verify_guards(label);
}

// The trainer's GroupedCrossPassMixer in FP64: a pass's mixers projected together, each applied in turn; and the
// columns of a call of up to 64 columns are one-column calls' bytes.
int run_mix_streams(std::int32_t hidden, std::int32_t streams, std::int32_t mixers, std::int32_t rank,
                    std::int32_t columns, ops::LoopStreamForm form, std::uint32_t seed) {
    form.streams            = streams;
    const std::string label = "loop_mix_streams H=" + std::to_string(hidden) + " G=" + std::to_string(streams) +
                              " mixers=" + std::to_string(mixers) + " T=" + std::to_string(columns) +
                              (form.delta_rms_match ? " v4" : "");
    const std::int32_t width = hidden / streams;
    auto x        = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F);
    auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F);
    for (std::size_t k = 0; k < x.size(); ++k) {
        x[k] *= 1.0F + 0.5F * float((k % hidden) / width);
        previous[k] *= 2.5F - 0.4F * float((k % hidden) / width);
    }
    round_to_bf16(x);
    round_to_bf16(previous);
    struct Mixer {
        std::vector<float> w, down, up;
        GateRow kappa, gamma;
        DeviceBuffer dw, dd, du, gram;
        Mixer(std::int32_t hidden, std::int32_t rank, std::int32_t streams, std::uint32_t seed)
            : w(uniform(hidden, seed, 0.9F, 1.1F)), down(uniform(std::size_t(hidden) * rank, seed + 1, -0.03F, 0.03F)),
              up(uniform(std::size_t(rank) * hidden, seed + 2, -0.1F, 0.1F)), kappa(hidden, seed + 3, 0.2F, true),
              gamma(hidden, seed + 6, 0.5F, true), dw(to_device_f32(w)), dd(to_device_f32(down)),
              du(to_device_f32(up)), gram(stream_gram(du, rank, hidden, streams)) {}
    };
    std::vector<std::unique_ptr<Mixer>> all;
    for (std::int32_t i = 0; i < mixers; ++i) {
        all.push_back(std::make_unique<Mixer>(hidden, rank, streams, seed + 10 + 10 * std::uint32_t(i)));
    }
    std::vector<double> expected(x.begin(), x.end());
    // The largest value each element held along the mixers' chain (its input, every mixer's output).
    std::vector<double> chain(expected.size());
    for (std::size_t k = 0; k < chain.size(); ++k) { chain[k] = std::abs(expected[k]); }
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden);
        for (std::int32_t k = 0; k < hidden; ++k) { m[k] = previous[std::size_t(t) * hidden + k]; }
        for (const auto& mixer : all) {
            std::vector<double> u(rank, 0.0), delta(hidden, 0.0), xt(hidden);
            for (std::int32_t g = 0; g < streams; ++g) {
                const double rs = stream_rms(m, g * width, width);
                for (std::int32_t r = 0; r < rank; ++r) {
                    for (std::int32_t k = g * width; k < (g + 1) * width; ++k) {
                        u[r] += double(mixer->down[std::size_t(r) * hidden + k]) * m[k] / rs * double(mixer->w[k]);
                    }
                }
            }
            for (std::int32_t i = 0; i < hidden; ++i) {
                xt[i] = expected[std::size_t(t) * hidden + i];
                for (std::int32_t r = 0; r < rank; ++r) { delta[i] += double(mixer->up[std::size_t(i) * rank + r]) * u[r]; }
            }
            for (std::int32_t g = 0; g < streams; ++g) {
                const double d_scale =
                    form.delta_rms_match ? stream_rms(xt, g * width, width) / stream_rms(delta, g * width, width) : 1.0;
                for (std::int32_t i = g * width; i < (g + 1) * width; ++i) {
                    const double dk = form.delta_rms_match ? std::tanh(mixer->kappa.value(i)) : mixer->kappa.value(i);
                    const double gv = form.delta_rms_match ? std::tanh(mixer->gamma.value(i)) : mixer->gamma.value(i);
                    // Each mixer's update is stored as BF16 before the next reads it.
                    const std::size_t k = std::size_t(t) * hidden + i;
                    expected[k] = double(bf16_to_f32(f32_to_bf16(float(xt[i] + dk * xt[i] + gv * delta[i] * d_scale))));
                    chain[k]    = std::max(chain[k], std::abs(expected[k]));
                }
            }
        }
    }
    DeviceBuffer dm = to_device_bf16(previous), together = to_device_bf16(x), alone = to_device_bf16(x);
    const std::int32_t total = mixers * rank;
    DeviceBuffer du(std::size_t(total) * columns * sizeof(float)), stats(std::size_t(streams) * columns * 4),
        scale(std::size_t(streams) * columns * 4);
    std::vector<ops::LoopMixDown> downs;
    for (const auto& mixer : all) {
        downs.push_back({Tensor(mixer->dw.p, DType::FP32, {hidden}), Tensor(mixer->dd.p, DType::FP32, {hidden, rank})});
    }
    const auto apply = [&](void* xbase, std::int32_t first, std::int32_t n) {
        auto* const xs = static_cast<std::uint8_t*>(xbase) + std::size_t(first) * hidden * 2;
        auto* const ms = static_cast<std::uint8_t*>(dm.p) + std::size_t(first) * hidden * 2;
        Tensor u(du.p, DType::FP32, {total, n}), st(stats.p, DType::FP32, {streams * n}),
            sc(scale.p, DType::FP32, {streams * n});
        ops::loop_mix_streams_project(Tensor(ms, DType::BF16, {hidden, n}), downs, streams, u, st, nullptr);
        Tensor xt(xs, DType::BF16, {hidden, n});
        for (std::int32_t i = 0; i < mixers; ++i) {
            ops::loop_mix_streams_apply(xt, u, i * rank, Tensor(all[i]->du.p, DType::FP32, {rank, hidden}),
                                        Tensor(all[i]->gram.p, DType::FP32, {rank, rank, streams}),
                                        all[i]->kappa.row(hidden), all[i]->gamma.row(hidden), form, sc, nullptr);
        }
    };
    apply(together.p, 0, columns);
    if (columns <= 64) {
        for (std::int32_t t = 0; t < columns; ++t) { apply(alone.p, t, 1); }
    }
    cuda_synchronize();
    // The mixers' updates in turn: a BF16 store each, so one rounding a mixer, each at the scale of the value it
    // rounds. A later mixer may cancel a column far below that scale (a one-ulp difference at |x| = 10 is 0.06), so
    // each element's bound is taken against the largest value its chain held, not its final value.
    const std::vector<double> got = from_device_bf16(together, x.size());
    int failures                  = 0;
    for (std::size_t k = 0; k < got.size(); ++k) {
        const double limit = 2e-3 * mixers + 3.95e-3 * mixers * chain[k];
        const double error = std::abs(got[k] - expected[k]);
        if (!(error <= limit)) {
            if (failures < 3) {
                std::cerr << label << ": element " << k << " is " << got[k] << ", expected " << expected[k]
                          << " (chain magnitude " << chain[k] << ")\n";
            }
            ++failures;
        }
    }
    failures = failures == 0 ? 0 : 1;
    if (columns <= 64 && from_device<std::uint16_t>(together, x.size()) != from_device<std::uint16_t>(alone, x.size())) {
        std::cerr << label << ": columns differ from one-column calls\n";
        ++failures;
    }
    return failures;
}

int run_cd_streams(std::int32_t hidden, std::int32_t streams, std::int32_t columns, std::uint32_t seed) {
    const std::string label = "loop_cd_hidden_streams H=" + std::to_string(hidden) + " G=" + std::to_string(streams);
    const std::int32_t width = hidden / streams;
    auto m         = uniform(std::size_t(hidden) * columns, seed, -10.0F, 10.0F);
    auto reference = uniform(std::size_t(hidden) * columns, seed + 1, -10.0F, 10.0F);
    for (std::size_t k = 0; k < m.size(); ++k) { m[k] *= 1.0F + float((k % hidden) / width); }
    round_to_bf16(m);
    round_to_bf16(reference);
    const std::vector<float> lane_omega{0.15F, 0.0F};
    const std::vector<int> rows{0, 1, 0};
    std::vector<double> expected(m.begin(), m.end());
    for (std::int32_t t = 0; t < columns; ++t) {
        const double omega = lane_omega[rows[t]];
        if (omega == 0.0) { continue; }
        std::vector<double> mt(hidden), h(hidden);
        for (std::int32_t i = 0; i < hidden; ++i) {
            mt[i] = m[std::size_t(t) * hidden + i];
            h[i]  = mt[i] + omega * (mt[i] - double(reference[std::size_t(t) * hidden + i]));
        }
        for (std::int32_t g = 0; g < streams; ++g) {
            const double scale = stream_rms(mt, g * width, width) / stream_rms(h, g * width, width);
            for (std::int32_t i = g * width; i < (g + 1) * width; ++i) { expected[std::size_t(t) * hidden + i] = h[i] * scale; }
        }
    }
    DeviceBuffer dm = to_device_bf16(m), dr = to_device_bf16(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    Tensor mt(dm.p, DType::BF16, {hidden, columns});
    const ops::LoopLaneOmega lanes{.lane_omega = Tensor(domega.p, DType::FP32, {2}),
                                   .rows       = Tensor(drows.p, DType::I32, {3}),
                                   .row_width  = 1};
    ops::loop_cd_hidden_streams(mt, Tensor(dr.p, DType::BF16, {hidden, columns}), lanes, true, streams, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dm, m.size()), expected, bf16_store());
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
    // The hyper-connection form: Looped-Qwen4-35B-A3B's shapes (G 4, D 2048, ranks 128), v4 and the v3 forms.
    failures += run_gram(8192, 128, 4, 80);
    const ops::LoopStreamForm v4{.delta_rms_match = true}, v3{}, v3_ref{.mul_ref_rms = true};
    for (const std::int32_t columns : {1, 9, 70}) {
        failures += run_entry_streams(8192, 4, 128, columns, v4, 81 + columns);
        failures += run_mix_streams(8192, 4, 4, 128, columns, v4, 82 + columns);
    }
    failures += run_entry_streams(2048, 4, 32, 5, v3, 83);
    failures += run_entry_streams(2048, 4, 32, 5, v3_ref, 84);
    failures += run_mix_streams(2048, 4, 2, 32, 5, v3, 85);
    failures += run_mix_streams(5120, 1, 2, 64, 3, v4, 86);
    failures += run_cd_streams(8192, 4, 3, 87);
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " loop\n";
    return failures ? 1 : 0;
}
