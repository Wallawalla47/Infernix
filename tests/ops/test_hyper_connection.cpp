// hyper_connection_mix against an FP64 oracle (docs/maintainer/qwen3_8-flash-next-design.md §8.3,
// §19.3.3 Phase 1b), for Q8_G32_FP16 weights (Dense8) and BF16 weights (the bit-exact artifact), each
// with a BF16 norm weight and with a full-precision FP32 one (NVIDIA FP4-Local). The oracle evaluates
// the closed formula in FP64 from the represented BF16 residual and norm weight and
// the weights decoded independently from their payload:
//
//   Rn = R * (mean R^2 + eps)^-1/2 * (1 + w) per stream; z = W_down Rn; m = SiLU(z[:rank] / S);
//   inject = 2 sigmoid(z[rank:] / S); u = W_up m; x = (1/S) sum_s sigmoid(u[sH + d]) Rn[sH + d].
//
// Cases: Flash-Next's geometry (S = 4, H = 2560, rank 320) and Qwen4-35B-A3B's (H = 2048, rank 256) with and
// without injects at T = 1, 4, 5,
// 8, 9, 16 (the fused route) and 17, 64, 96, 97, 129, 193 (the composed route; with Q8 weights and
// more than 96 columns its up projection and collapse run as one kernel, whose tile changes at 129
// columns and leaves partial token tiles at 97, 129 and 193); column invariance of the fused route
// (each column of a 16-column call bit-identical to that column alone, and a 5-column call equal to
// the 16-column call's first five); one graph-captured call bit-identical to the eager call; the
// workspace capacity covers every T; hyper_connection_repack_q8 (--a8-activations) rewriting the BF16 problem's
// matrices as Q8 (every code and scale exactly its rule), then the mix on them against the oracle over the
// repacked values. Criteria: the fused route rounds only x to BF16 (FP32
// intermediates), so |x - ref| <= 2^-8 |ref| + 2^-12 rms(ref), and injects to 1e-5 relative + 1e-6; the
// composed route rounds Rn, z, m and u to BF16, so its bound is 2^-5 |ref| + 2^-6 rms(ref) and
// injects to 2^-7 relative + 2^-9.
//
// The up projection and collapse of more than 96 columns run as one kernel for a Q8 W_up; it claims the
// bits of the separate linear and collapse, so it is compared with them exactly at T = 97, 128, 129, 192,
// 256, 300 and 1025 (each tile width, full and partial token tiles). A BF16 W_up takes the separate steps.
//
// The BF16 problem's matrices packed at load (bf16_p12): past 16 columns they give the BF16 matrices' x and inject bits, exactly, on the
// composed route (the matrices decoded into the workspace). In calls of 1 to 16 columns they take the tensor-core route
// (hyper_connection_mix_mma.cu), held to the fused route's criteria against the oracle, column invariance and a captured graph, at both
// geometries, with the injection rows under down and as a packed matrix of their own (hyper_connection_mix_split), which give the same bits.
//
// hyper_connection_mix_split (a GGUF import's Q8_0 down beside its injection rows stored as BF16, their own
// projection): the composed route against the same oracle over down's rows then the injection rows, at T = 1, 5, 16,
// 17, 97 and 129, its workspace capacity covering each T; a call that asks for no injects runs hyper_connection_mix
// over down alone.
//
// The prefill route (Qwen4-35B-A3B's geometry past 96 columns; its widths 97, 129 and 193 are also in the sweep above)
// against the oracle at 97 to 16,384 columns under its own criteria (kPrefill16, kPrefill8 below), for Dense8's form
// (Q8 down with the injection rows; the default operand and --a8-activations' LinearRoutes::Q8Int8), BF16 and bf16_p12 forms
// with the injection rows under down, and
// the bit-exact artifact's (bf16_p12 down, injection rows of their own and up), with and without injects; one
// arithmetic at every width (a wide call's first 97 and last 129 columns alone give its bits); repeated calls under
// a side stream's traffic give the same bits; hyper_connection_inject_mix (the residual gets hyper_connection_inject's
// bits, the mix of it within the criteria, its injects written over the pending coefficients).

#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/ggml/ggml_a8.h"
#include "ops/op_family.h"
#include "ops/hyper_connection/hyper_connection_prefill.h"
#include "ops/hyper_connection/hyper_connection_up_collapse.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;

constexpr int kS = 4;
// The geometry under test: Flash-Next's (H 2560, rank 320) or Qwen4-35B-A3B's (H 2048, rank 256).
int kH = 2560, kRank = 320, kW = kS * kH;
constexpr float kEps = 1e-6F;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) / static_cast<float>(1 << 23);
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) { t::cuda_check(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

struct Reference {
    std::vector<double> x;      // [T][H]
    std::vector<double> inject; // [T][S]
};

// `w`: the norm weight's represented values (BF16 widened, or FP32).
Reference oracle(const std::vector<std::uint16_t>& r, const std::vector<double>& w, const std::vector<float>& down,
                 int down_rows, const std::vector<float>& up, int T) {
    Reference out;
    out.x.assign(static_cast<std::size_t>(T) * kH, 0.0);
    out.inject.assign(static_cast<std::size_t>(T) * kS, 0.0);
    std::vector<double> rn(kW), z(down_rows), m(kRank);
    for (int c = 0; c < T; ++c) {
        for (int s = 0; s < kS; ++s) {
            double ss = 0;
            for (int d = 0; d < kH; ++d) {
                const double v = t::bf16_to_f32(r[static_cast<std::size_t>(c) * kW + s * kH + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / kH + kEps);
            for (int d = 0; d < kH; ++d) {
                const std::size_t i = static_cast<std::size_t>(s) * kH + d;
                rn[i] = t::bf16_to_f32(r[static_cast<std::size_t>(c) * kW + i]) * inv * (1.0 + w[i]);
            }
        }
        for (int k = 0; k < down_rows; ++k) {
            double acc = 0;
            for (int i = 0; i < kW; ++i) { acc += static_cast<double>(down[static_cast<std::size_t>(k) * kW + i]) * rn[i]; }
            z[k] = acc / kS;
        }
        for (int k = 0; k < kRank; ++k) { m[k] = z[k] / (1.0 + std::exp(-z[k])); }
        for (int k = kRank; k < down_rows; ++k) { out.inject[static_cast<std::size_t>(c) * kS + (k - kRank)] = 2.0 / (1.0 + std::exp(-z[k])); }
        for (int d = 0; d < kH; ++d) {
            double sum = 0;
            for (int s = 0; s < kS; ++s) {
                const std::size_t row = static_cast<std::size_t>(s) * kH + d;
                double u = 0;
                for (int k = 0; k < kRank; ++k) { u += static_cast<double>(up[row * kRank + k]) * m[k]; }
                sum += rn[row] / (1.0 + std::exp(-u));
            }
            out.x[static_cast<std::size_t>(c) * kH + d] = sum / kS;
        }
    }
    return out;
}

// The weight's values decoded independently from its payload: int8 code times its group's FP16
// scale (codes [n][padded_k], then FP16 scales [n][padded_k / 32]).
float half_to_float(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    double value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<double>(mantissa), -24);
    } else if (exponent == 31) {
        value = mantissa == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(static_cast<double>(mantissa + 1024), exponent - 25);
    }
    return static_cast<float>(sign ? -value : value);
}

std::vector<float> decode_q8(const infernix::test::quantized_weight::PackedWeight& w) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::vector<float> out(static_cast<std::size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            const std::size_t scale_at =
                static_cast<std::size_t>(w.scale_plane_offset) + (static_cast<std::size_t>(r) * (padded / 32) + c / 32) * 2;
            const auto bits = static_cast<std::uint16_t>(w.payload[scale_at] | (w.payload[scale_at + 1] << 8));
            const auto code = static_cast<std::int8_t>(w.payload[static_cast<std::size_t>(r) * padded + c]);
            out[static_cast<std::size_t>(r) * k + c] = static_cast<float>(code) * half_to_float(bits);
        }
    }
    return out;
}

// Random weights of the model's scale written into the fixture's payload layout: codes uniform in
// [-127, 127] (0 in the padding), each group's FP16 scale g / (127 sqrt(K)) with g in [2, 6), so
// z / S and u stay of order one as in the model (the fixture's patterned codes are structured and
// push the gates into saturation, where any intermediate rounding flips them).
std::uint16_t half_bits(double value) {
    int exponent = 0;
    const double mantissa = std::frexp(value, &exponent); // value = mantissa * 2^exponent, 0.5 <= mantissa < 1
    const int e = exponent - 1;                           // value = (2 * mantissa) * 2^e
    const auto fraction = static_cast<int>(std::lround((2.0 * mantissa - 1.0) * 1024.0));
    if (e < -14 || e > 15) { throw std::logic_error("scale outside FP16's normal range"); }
    return static_cast<std::uint16_t>(((e + 15) << 10) | std::min(fraction, 1023));
}

void randomize_q8(infernix::test::quantized_weight::PackedWeight& w, std::uint32_t seed) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::uint32_t state = seed;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < padded; ++c) {
            const auto code = c < k ? static_cast<std::int32_t>(next(state) % 255U) - 127 : 0;
            w.payload[static_cast<std::size_t>(r) * padded + c] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
        }
        for (int g = 0; g < padded / 32; ++g) {
            const double gain  = 2.0 + 4.0 * static_cast<double>(next(state) >> 8) / static_cast<double>(1 << 24);
            const auto bits    = half_bits(gain / (127.0 * std::sqrt(static_cast<double>(k))));
            const std::size_t at = static_cast<std::size_t>(w.scale_plane_offset) +
                                   (static_cast<std::size_t>(r) * (padded / 32) + g) * 2;
            w.payload[at]     = static_cast<std::uint8_t>(bits & 0xFFU);
            w.payload[at + 1] = static_cast<std::uint8_t>(bits >> 8);
        }
    }
}

// BF16 weights of the same scale as randomize_q8's: per 32-element group a gain g in [2, 6), values
// uniform in (-1, 1) * g / sqrt(K), rounded to BF16 (the oracle reads the rounded values).
void randomize_bf16(infernix::test::quantized_weight::PackedWeight& w, std::uint32_t seed) {
    const int n = w.weight.n, k = w.weight.k;
    std::uint32_t state = seed;
    for (int r = 0; r < n; ++r) {
        double gain = 0;
        for (int c = 0; c < k; ++c) {
            if (c % 32 == 0) { gain = 2.0 + 4.0 * static_cast<double>(next(state) >> 8) / static_cast<double>(1 << 24); }
            const auto bits = t::f32_to_bf16(static_cast<float>(uniform(state) * gain / std::sqrt(static_cast<double>(k))));
            const std::size_t at = (static_cast<std::size_t>(r) * k + c) * 2;
            w.payload[at]        = static_cast<std::uint8_t>(bits & 0xFFU);
            w.payload[at + 1]    = static_cast<std::uint8_t>(bits >> 8);
        }
    }
}

std::vector<float> decode_bf16(const infernix::test::quantized_weight::PackedWeight& w) {
    std::vector<float> out(static_cast<std::size_t>(w.weight.n) * w.weight.k);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = t::bf16_to_f32(static_cast<std::uint16_t>(w.payload[2 * i] | (w.payload[2 * i + 1] << 8)));
    }
    return out;
}

enum class Codec { Q8, Bf16 };

struct Problem {
    int down_rows = 0;
    infernix::test::quantized_weight::PackedWeight down, up;
    std::vector<float> down_values, up_values; // decoded independently
    std::unique_ptr<Device> down_payload, up_payload;
    infernix::Weight down_w, up_w;
    std::vector<std::uint16_t> norm;
    std::unique_ptr<Device> norm_device;
    // An FP32 norm weight of full precision (NVIDIA FP4-Local's trained norms).
    std::vector<float> norm32;
    std::unique_ptr<Device> norm32_device;

    std::vector<double> norm_values(bool fp32) const {
        std::vector<double> out(kW);
        for (int i = 0; i < kW; ++i) { out[i] = fp32 ? norm32[i] : t::bf16_to_f32(norm[i]); }
        return out;
    }
};

Problem make_problem(bool inject, Codec codec) {
    Problem p;
    p.down_rows = kRank + (inject ? kS : 0);
    if (codec == Codec::Q8) {
        p.down = t::linear::make_q8_g32_fp16_weight(p.down_rows, kW, inject ? 501U : 503U);
        p.up   = t::linear::make_q8_g32_fp16_weight(kW, kRank, 509U);
        randomize_q8(p.down, inject ? 601U : 603U);
        randomize_q8(p.up, 607U);
        p.down_values = decode_q8(p.down);
        p.up_values   = decode_q8(p.up);
    } else {
        p.down = t::linear::make_bf16_weight(p.down_rows, kW, inject ? 511U : 513U);
        p.up   = t::linear::make_bf16_weight(kW, kRank, 519U);
        randomize_bf16(p.down, inject ? 611U : 613U);
        randomize_bf16(p.up, 617U);
        p.down_values = decode_bf16(p.down);
        p.up_values   = decode_bf16(p.up);
    }
    p.down_payload = std::make_unique<Device>(p.down.payload.size());
    p.up_payload   = std::make_unique<Device>(p.up.payload.size());
    t::cuda_check(cudaMemcpy(p.down_payload->p, p.down.payload.data(), p.down.payload.size(), cudaMemcpyHostToDevice), "down");
    t::cuda_check(cudaMemcpy(p.up_payload->p, p.up.payload.data(), p.up.payload.size(), cudaMemcpyHostToDevice), "up");
    p.down_w = p.down.device_weight(p.down_payload->p);
    p.up_w   = p.up.device_weight(p.up_payload->p);
    std::uint32_t state = 77U;
    p.norm.resize(kW);
    for (auto& v : p.norm) { v = t::f32_to_bf16(0.25F * uniform(state)); }
    p.norm_device = std::make_unique<Device>(kW * 2);
    t::cuda_check(cudaMemcpy(p.norm_device->p, p.norm.data(), kW * 2, cudaMemcpyHostToDevice), "norm");
    p.norm32.resize(kW);
    for (auto& v : p.norm32) { v = 0.25F * uniform(state) + 0x1p-20F * uniform(state); } // below BF16's resolution
    p.norm32_device = std::make_unique<Device>(kW * 4);
    t::cuda_check(cudaMemcpy(p.norm32_device->p, p.norm32.data(), kW * 4, cudaMemcpyHostToDevice), "norm32");
    return p;
}

std::vector<std::uint16_t> residual(int T, std::uint32_t seed) {
    std::vector<std::uint16_t> r(static_cast<std::size_t>(T) * kW);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < r.size(); ++i) {
        // Streams at different scales, so the per-stream norms matter.
        const int s = static_cast<int>((i % kW) / kH);
        r[i]        = t::f32_to_bf16(uniform(state) * static_cast<float>(1 << s));
    }
    return r;
}

struct Result {
    std::vector<std::uint16_t> x;
    std::vector<float> inject;
};

// `composed`: the composed route (detail::hc_mix_composed) in place of hyper_connection_mix's choice.
Result run(Problem& p, const std::vector<std::uint16_t>& r, int T, bool inject, infernix::WorkspaceArena& ws,
           cudaStream_t stream, bool graph = false, bool fp32_norm = false, bool composed = false) {
    Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
    t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
    const Tensor R(rd.p, DType::BF16, {kW, T});
    const Tensor w = fp32_norm ? Tensor(p.norm32_device->p, DType::FP32, {kW}) : Tensor(p.norm_device->p, DType::BF16, {kW});
    Tensor x(xd.p, DType::BF16, {kH, T});
    Tensor inj(id.p, DType::FP32, {kS, T});
    const auto call = [&] {
        constexpr auto policy = infernix::ops::LinearPolicy::A16Only;
        if (composed) {
            infernix::ops::detail::hc_mix_composed(R, w, p.down_w, nullptr, p.up_w, policy, policy, kS, kRank, kEps, x,
                                                   inject ? &inj : nullptr, ws, stream);
            return;
        }
        infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, policy, kS, kRank, kEps, x, inject ? &inj : nullptr,
                                            ws, stream);
    };
    if (graph) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        t::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        call();
        t::cuda_check(cudaStreamEndCapture(stream, &g), "end capture");
        t::cuda_check(cudaGraphInstantiate(&exec, g, 0), "instantiate");
        t::cuda_check(cudaGraphLaunch(exec, stream), "launch");
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    } else {
        call();
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
    }
    Result out;
    out.x.resize(static_cast<std::size_t>(kH) * T);
    t::cuda_check(cudaMemcpy(out.x.data(), xd.p, out.x.size() * 2, cudaMemcpyDeviceToHost), "x");
    if (inject) {
        out.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(out.inject.data(), id.p, out.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
    }
    return out;
}

void compare(const Result& got, const Reference& ref, bool fused, bool inject, const std::string& label) {
    double ss = 0;
    for (const double v : ref.x) { ss += v * v; }
    const double rms = std::sqrt(ss / static_cast<double>(ref.x.size()));
    const double rel = fused ? std::ldexp(1.0, -8) : std::ldexp(1.0, -5);
    // The composed route rounds Rn, z, m and u to BF16; where the S streams cancel, x is small against
    // their sizes, hence its absolute floor (first set to 2^-7 rms: 4 of 163,840 outputs at T = 64 reached
    // 1.15 of that bound).
    const double abs = rms * (fused ? std::ldexp(1.0, -12) : std::ldexp(1.0, -6));
    double worst = 0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ref.x.size(); ++i) {
        const double e = std::fabs(static_cast<double>(t::bf16_to_f32(got.x[i])) - ref.x[i]);
        worst          = std::max(worst, e / (rel * std::fabs(ref.x[i]) + abs));
        bad += e > rel * std::fabs(ref.x[i]) + abs ? 1U : 0U;
    }
    check(bad == 0, label + ": x within its bound (" + std::to_string(bad) + " outside, worst " + std::to_string(worst) +
                        " of the bound)");
    if (inject) {
        // inject lies in (0, 2): a relative bound plus an absolute floor where it saturates toward 0.
        const double irel = fused ? 1e-5 : std::ldexp(1.0, -7);
        const double iabs = fused ? 1e-6 : std::ldexp(1.0, -9);
        double iworst     = 0;
        for (std::size_t i = 0; i < ref.inject.size(); ++i) {
            iworst = std::max(iworst, std::fabs(got.inject[i] - ref.inject[i]) / (irel * std::fabs(ref.inject[i]) + iabs));
        }
        check(iworst <= 1.0, label + ": inject within its bound (worst " + std::to_string(iworst) + " of the bound)");
    }
}

// hyper_connection_repack_q8 (--a8-activations): a BF16 matrix rewritten as Q8 in its own bytes. Every code and
// scale is compared exactly with the rule evaluated here (s = fl16(fl32(m / 127)), m the group's largest magnitude;
// q = rne(fl32(v / s)) clamped to [-127, 127]; a zero group and the padding past K: 0), and the repacked values
// decoded from the read-back bytes are returned for the oracle.
std::vector<float> repack_and_check(infernix::Weight& w, const std::vector<float>& values, cudaStream_t stream,
                                    const std::string& what) {
    const int n = w.n, k = w.k;
    const std::size_t scratch = infernix::ops::hyper_connection_repack_q8_scratch_bytes(w);
    check(scratch > 0, what + ": repackable");
    if (scratch == 0) { return values; }
    Device s(scratch);
    const infernix::Weight bf16 = w;
    infernix::ops::hyper_connection_repack_q8(w, s.p, stream);
    t::cuda_check(cudaStreamSynchronize(stream), "repack");
    // A later reader of the same bytes (a kept Model's next Parameters, RX-1211) describes them as the repack did.
    const infernix::Weight view = infernix::ops::hyper_connection_q8_view(bf16);
    check(view.qtype == w.qtype && view.layout == w.layout && view.qdata == w.qdata && view.scales == w.scales &&
              view.payload_bytes == w.payload_bytes && view.padded_shape[1] == w.padded_shape[1] &&
              view.scale_nb[1] == w.scale_nb[1] && view.group_size == w.group_size,
          what + ": the Q8 view of the rewritten bytes is the repack's Weight");
    const int padded = w.padded_shape[1];
    check(w.qtype == infernix::QType::Q8_G32_FP16 && w.layout == infernix::QuantLayout::RowSplit && padded % 128 == 0 &&
              padded >= k && w.scales == static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::size_t>(n) * padded,
          what + ": a Q8_G32_FP16 RowSplit Weight with its scales after the codes");
    const int groups = padded / 32;
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n) * padded + static_cast<std::size_t>(n) * groups * 2);
    t::cuda_check(cudaMemcpy(bytes.data(), w.qdata, bytes.size(), cudaMemcpyDeviceToHost), "read back");
    std::vector<float> decoded(static_cast<std::size_t>(n) * k);
    std::size_t bad = 0;
    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < groups; ++g) {
            float m = 0.0F;
            for (int j = 0; j < 32; ++j) {
                const int c = 32 * g + j;
                if (c < k) { m = std::max(m, std::fabs(values[static_cast<std::size_t>(r) * k + c])); }
            }
            const std::uint16_t s16 = __half_as_ushort(__float2half_rn(m / 127.0F));
            const float scale       = half_to_float(s16);
            const std::size_t at    = static_cast<std::size_t>(n) * padded + (static_cast<std::size_t>(r) * groups + g) * 2;
            const auto stored       = static_cast<std::uint16_t>(bytes[at] | (bytes[at + 1] << 8));
            bad += stored != (scale > 0.0F ? s16 : std::uint16_t{0}) ? 1U : 0U;
            for (int j = 0; j < 32; ++j) {
                const int c = 32 * g + j;
                int q       = 0;
                if (c < k && scale > 0.0F) {
                    q = static_cast<int>(std::nearbyint(values[static_cast<std::size_t>(r) * k + c] / scale));
                    q = std::clamp(q, -127, 127);
                }
                const auto code = static_cast<std::int8_t>(bytes[static_cast<std::size_t>(r) * padded + c]);
                bad += code != q ? 1U : 0U;
                if (c < k) { decoded[static_cast<std::size_t>(r) * k + c] = static_cast<float>(q) * scale; }
            }
        }
    }
    check(bad == 0, what + ": every code and scale is the rule's (" + std::to_string(bad) + " differ)");
    return decoded;
}

// A BF16 problem's matrices repacked, then the mix on them (its Q8 routes, fused and composed) against the FP64
// oracle over the repacked values, with the Q8 problem's bounds.
void repack_q8(bool inject, cudaStream_t stream) {
    Problem p = make_problem(inject, Codec::Bf16);
    const std::string tag = std::string("repacked q8 ") + (inject ? "inject" : "no inject");
    const std::vector<float> down = repack_and_check(p.down_w, p.down_values, stream, tag + " down");
    const std::vector<float> up   = repack_and_check(p.up_w, p.up_values, stream, tag + " up");
    const std::size_t capacity    = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
        p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, 129);
    infernix::WorkspaceArena ws(capacity);
    const std::vector<double> norm = p.norm_values(false);
    for (const int T : {1, 8, 16, 17, 97, 129}) {
        const auto r = residual(T, 3000U + static_cast<std::uint32_t>(T));
        compare(run(p, r, T, inject, ws, stream), oracle(r, norm, down, p.down_rows, up, T), T <= 16, inject,
                tag + " T=" + std::to_string(T));
    }
}

// A BF16 matrix packed (the loader's count and pack passes) and bound as the loader binds it.
struct PackedMatrix {
    std::unique_ptr<Device> storage;
    infernix::WeightParent parent;
    infernix::Weight weight;
    std::uint32_t escapes = 0;
};

std::unique_ptr<PackedMatrix> pack_matrix(const infernix::Weight& w, cudaStream_t stream) {
    auto out = std::make_unique<PackedMatrix>();
    Device scratch(infernix::ops::bf16_p12_pack_scratch_bytes(w.n)), count(4);
    infernix::ops::bf16_p12_count(w.qdata, w.n, w.k, scratch.p, static_cast<std::uint32_t*>(count.p), stream);
    t::cuda_check(cudaMemcpyAsync(&out->escapes, count.p, 4, cudaMemcpyDeviceToHost, stream), "escapes");
    t::cuda_check(cudaStreamSynchronize(stream), "count");
    const infernix::WeightGeometry g = infernix::bf16_p12_geometry(w.n, w.k, out->escapes);
    out->storage                     = std::make_unique<Device>(g.bytes);
    infernix::ops::bf16_p12_pack(w.qdata, w.n, w.k, out->escapes, scratch.p, out->storage->p, stream);
    t::cuda_check(cudaStreamSynchronize(stream), "pack");
    out->parent.geometry = g;
    out->parent.data = out->parent.device = static_cast<const std::byte*>(out->storage->p);
    const auto n = static_cast<std::uint64_t>(w.n), k = static_cast<std::uint64_t>(w.k);
    out->weight  = infernix::native_weight(infernix::WeightView{{n, k}, {{&out->parent, 0, n * k}}});
    return out;
}

void packed_bit_identity(bool inject, cudaStream_t stream) {
    Problem p             = make_problem(inject, Codec::Bf16);
    const std::string tag = std::string("bf16_p12 ") + (inject ? "inject" : "no inject");
    const auto down = pack_matrix(p.down_w, stream), up = pack_matrix(p.up_w, stream);
    check(down->escapes > 0 && up->escapes > 0, tag + ": the packed matrices hold escapes");
    const infernix::Weight bf16_down = p.down_w, bf16_up = p.up_w;
    const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
        down->weight, up->weight, infernix::ops::LinearPolicy::A16Only, kS, kRank, 193);
    infernix::WorkspaceArena ws(capacity);
    std::size_t differ = 0; // values of the narrow calls that round apart on the two routes: at one column there may be none
    for (const int T : {1, 5, 16, 17, 64, 193}) {
        const auto r = residual(T, 5000U + static_cast<std::uint32_t>(T));
        p.down_w = bf16_down, p.up_w = bf16_up;
        const Result want = run(p, r, T, inject, ws, stream);
        p.down_w = down->weight, p.up_w = up->weight;
        const Result got = run(p, r, T, inject, ws, stream);
        if (T <= 16) {
            compare(got, oracle(r, p.norm_values(false), p.down_values, p.down_rows, p.up_values, T), true, inject, tag + " T=" + std::to_string(T));
            for (std::size_t i = 0; i < got.x.size(); ++i) { differ += got.x[i] != want.x[i] ? 1 : 0; }
        } else {
            check(got.x == want.x && got.inject == want.inject,
                  tag + " T=" + std::to_string(T) + ": the packed matrices give the BF16 matrices' bits");
        }
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers T=" + std::to_string(T));
    }
    check(differ > 0, tag + ": the packed matrices take a route of their own up to 16 columns");
}

// The packed matrices' tensor-core route: every width against the oracle, a column's bits at every width, a captured graph, and the same bits
// with the injection rows as a matrix of their own.
void packed_tensor_cores(cudaStream_t stream) {
    const std::string tag = "H=" + std::to_string(kH) + " bf16_p12 tensor cores";
    Problem p             = make_problem(true, Codec::Bf16);
    const auto down = pack_matrix(p.down_w, stream), up = pack_matrix(p.up_w, stream);
    // The same rows as two matrices.
    infernix::Weight rank_rows = p.down_w, own_rows = p.down_w;
    rank_rows.n = kRank, own_rows.n = kS;
    own_rows.qdata      = static_cast<const std::byte*>(p.down_w.qdata) + static_cast<std::size_t>(kRank) * kW * 2;
    const auto split    = pack_matrix(rank_rows, stream), injects = pack_matrix(own_rows, stream);
    const auto policy   = infernix::ops::LinearPolicy::A16Only;
    p.down_w = down->weight, p.up_w = up->weight;
    infernix::WorkspaceArena ws(std::max(
        infernix::ops::hyper_connection_mix_workspace_capacity_bytes(down->weight, up->weight, policy, kS, kRank, 16),
        infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(split->weight, injects->weight, up->weight, policy, policy, kS, kRank, 16)));
    const auto r16   = residual(16, 6161U);
    const Result all = run(p, r16, 16, true, ws, stream);
    for (const int T : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16}) {
        const std::string label = tag + " T=" + std::to_string(T);
        const std::vector<std::uint16_t> r(r16.begin(), r16.begin() + static_cast<std::ptrdiff_t>(T) * kW);
        const Result got = run(p, r, T, true, ws, stream);
        compare(got, oracle(r, p.norm_values(false), p.down_values, p.down_rows, p.up_values, T), true, true, label);
        check(std::equal(got.x.begin(), got.x.end(), all.x.begin()) && std::equal(got.inject.begin(), got.inject.end(), all.inject.begin()),
              label + ": the first columns of the 16-column call");
        Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
        const Tensor R(rd.p, DType::BF16, {kW, T}), w(p.norm_device->p, DType::BF16, {kW});
        Tensor x(xd.p, DType::BF16, {kH, T}), inj(id.p, DType::FP32, {kS, T});
        infernix::ops::hyper_connection_mix_split(R, w, split->weight, injects->weight, up->weight, policy, policy, kS, kRank, kEps, x, inj, ws, stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        Result apart;
        apart.x.resize(got.x.size()), apart.inject.resize(got.inject.size());
        t::cuda_check(cudaMemcpy(apart.x.data(), xd.p, apart.x.size() * 2, cudaMemcpyDeviceToHost), "x");
        t::cuda_check(cudaMemcpy(apart.inject.data(), id.p, apart.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
        check(apart.x == got.x && apart.inject == got.inject, label + ": injection rows of their own give the same bits");
    }
    for (int c = 0; c < 16; c += 5) {
        const std::vector<std::uint16_t> one(r16.begin() + static_cast<std::ptrdiff_t>(c) * kW, r16.begin() + static_cast<std::ptrdiff_t>(c + 1) * kW);
        const Result alone = run(p, one, 1, true, ws, stream);
        check(std::equal(alone.x.begin(), alone.x.end(), all.x.begin() + static_cast<std::ptrdiff_t>(c) * kH), tag + ": column " + std::to_string(c) + " alone");
    }
    const std::vector<std::uint16_t> r5(r16.begin(), r16.begin() + 5 * kW);
    const Result captured = run(p, r5, 5, true, ws, stream, true);
    check(std::equal(captured.x.begin(), captured.x.end(), all.x.begin()), tag + ": a graph-captured call equals the eager one");
    check(ws.peak_used() <= ws.capacity(), tag + ": the workspace capacity covers the calls");
}

// The fused up + collapse against the separate linear (A16Only) and collapse, bit for bit. m is of a
// SiLU output's range and normalized of a normed residual's.
void up_collapse_bit_identity(Codec codec, cudaStream_t stream) {
    Problem p                = make_problem(false, codec);
    const std::string tag    = codec == Codec::Q8 ? "q8 up+collapse" : "bf16 up+collapse";
    constexpr int kMaxTokens = 1025;
    infernix::WorkspaceArena ws(std::max<std::size_t>(infernix::ops::linear_workspace_capacity_bytes(
        p.up_w.qtype, p.up_w.n, p.up_w.k, infernix::ops::LinearPolicy::A16Only, 1, kMaxTokens), 256));
    for (const int T : {97, 128, 129, 192, 256, 300, kMaxTokens}) {
        const std::string label = tag + " T=" + std::to_string(T);
        if (!infernix::ops::detail::hc_up_collapse_supported(p.up_w, kH, kS, T)) {
            check(false, label + ": the fused route serves this call");
            continue;
        }
        std::uint32_t state = 9000U + static_cast<std::uint32_t>(T);
        std::vector<std::uint16_t> m(static_cast<std::size_t>(kRank) * T), normalized(static_cast<std::size_t>(kW) * T);
        for (auto& v : m) { v = t::f32_to_bf16(0.6F + 0.9F * uniform(state)); }
        for (auto& v : normalized) { v = t::f32_to_bf16(2.0F * uniform(state)); }
        Device md(m.size() * 2), nd(normalized.size() * 2), ud(static_cast<std::size_t>(kW) * T * 2),
            composed_d(static_cast<std::size_t>(kH) * T * 2), fused_d(static_cast<std::size_t>(kH) * T * 2);
        t::cuda_check(cudaMemcpy(md.p, m.data(), m.size() * 2, cudaMemcpyHostToDevice), "m");
        t::cuda_check(cudaMemcpy(nd.p, normalized.data(), normalized.size() * 2, cudaMemcpyHostToDevice), "normalized");
        const Tensor mt(md.p, DType::BF16, {kRank, T}), nt(nd.p, DType::BF16, {kW, T});
        Tensor u(ud.p, DType::BF16, {kW, T}), composed(composed_d.p, DType::BF16, {kH, T}),
            fused(fused_d.p, DType::BF16, {kH, T});
        {
            auto scope = ws.scope();
            infernix::ops::linear(mt, p.up_w, u, infernix::ops::LinearPolicy::A16Only, ws, stream);
        }
        infernix::ops::detail::hc_collapse(u, nt, kS, composed, stream);
        infernix::ops::detail::hc_up_collapse(mt, p.up_w, nt, kS, fused, stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        std::vector<std::uint16_t> a(static_cast<std::size_t>(kH) * T), b(a.size());
        t::cuda_check(cudaMemcpy(a.data(), composed_d.p, a.size() * 2, cudaMemcpyDeviceToHost), "composed");
        t::cuda_check(cudaMemcpy(b.data(), fused_d.p, b.size() * 2, cudaMemcpyDeviceToHost), "fused");
        std::size_t differ = 0;
        for (std::size_t i = 0; i < a.size(); ++i) { differ += a[i] != b[i] ? 1U : 0U; }
        check(differ == 0, label + ": the fused kernel's bits equal the linear + collapse (" + std::to_string(differ) +
                               " of " + std::to_string(a.size()) + " differ)");
    }
}

// hyper_connection_mix_a8_encoded (--a8-activations): x and inject bit for bit hyper_connection_mix's, and the 8-bit
// columns word for word ops/ggml/ggml_a8.h's codec over that x (what ggml_linear's 8-bit route encodes), with and
// without slice sums, at the fused route's two-to-sixteen-column widths; a one-column call is declined.
void a8_encoded(Codec codec, cudaStream_t stream) {
    namespace a8 = infernix::ggml::a8;
    Problem p = make_problem(true, codec);
    const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
        p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, 16);
    infernix::WorkspaceArena ws(capacity);
    const Tensor w(p.norm_device->p, DType::BF16, {kW});
    for (const bool sums : {false, true}) {
        const int stride = static_cast<int>((a8::column_words(kH, sums) + 3) / 4 * 4);
        for (const int T : {1, 2, 3, 4, 5, 8, 16}) {
            const std::string tag = std::string(codec == Codec::Q8 ? "q8" : "bf16") + " a8 copy" + (sums ? " sums" : "") +
                                    " T=" + std::to_string(T);
            const auto r      = residual(T, 5000U + static_cast<std::uint32_t>(T));
            const Result want = run(p, r, T, true, ws, stream);
            Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4),
                ed(static_cast<std::size_t>(stride) * T * 4);
            t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
            const Tensor R(rd.p, DType::BF16, {kW, T});
            Tensor x(xd.p, DType::BF16, {kH, T}), inj(id.p, DType::FP32, {kS, T}), encoded(ed.p, DType::I32, {stride, T});
            const bool served = infernix::ops::hyper_connection_mix_a8_encoded(R, w, p.down_w, p.up_w, kS, kRank, kEps, x,
                                                                               &inj, encoded, sums, ws, stream);
            t::cuda_check(cudaStreamSynchronize(stream), "a8 mix");
            if (T == 1) {
                check(!served, tag + ": a one-column call is declined");
                continue;
            }
            check(served, tag + ": served");
            Result got;
            got.x.resize(static_cast<std::size_t>(kH) * T);
            got.inject.resize(static_cast<std::size_t>(kS) * T);
            std::vector<std::int32_t> words(static_cast<std::size_t>(stride) * T);
            t::cuda_check(cudaMemcpy(got.x.data(), xd.p, got.x.size() * 2, cudaMemcpyDeviceToHost), "x");
            t::cuda_check(cudaMemcpy(got.inject.data(), id.p, got.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
            t::cuda_check(cudaMemcpy(words.data(), ed.p, words.size() * 4, cudaMemcpyDeviceToHost), "words");
            check(got.x == want.x && got.inject == want.inject, tag + ": x and inject are hyper_connection_mix's bits");
            std::size_t bad = 0;
            for (int c = 0; c < T; ++c) {
                const std::int32_t* column = words.data() + static_cast<std::size_t>(c) * stride;
                for (int s = 0; s < kH / 32; ++s) {
                    const std::uint16_t* v = want.x.data() + static_cast<std::size_t>(c) * kH + 32 * s;
                    unsigned key           = 0;
                    for (int j = 0; j < 32; ++j) { key = std::max(key, static_cast<unsigned>(v[j] & 0x7FFFU)); }
                    const a8::SliceScale sc = a8::slice_scale(key);
                    int sum                 = 0;
                    for (int g = 0; g < 8; ++g) {
                        std::uint32_t word = 0;
                        for (int j = 0; j < 4; ++j) {
                            const int q = a8::code(v[4 * g + j], sc.inv);
                            sum += q;
                            word |= (static_cast<std::uint32_t>(q) & 0xFFU) << (8 * j);
                        }
                        bad += static_cast<std::uint32_t>(column[s * a8::kSliceWords + g]) != word ? 1U : 0U;
                    }
                    float d = 0.0F;
                    std::memcpy(&d, column + a8::scales_offset(kH) + s, 4);
                    bad += !(d == sc.d || (std::isnan(d) && std::isnan(sc.d))) ? 1U : 0U;
                    if (sums) { bad += column[a8::sums_offset(kH) + s] != sum ? 1U : 0U; }
                }
            }
            check(bad == 0, tag + ": every word is the codec's (" + std::to_string(bad) + " differ)");
        }
    }
}

// hyper_connection_mix_split: a Q8 down of the rank rows and BF16 injection rows of their own (Unsloth's dynamic
// quants: down Q8_0, inject the GGUF's plain values), against the oracle over both matrices' rows.
void split_inject(cudaStream_t stream) {
    Problem p = make_problem(false, Codec::Q8); // down: the rank rows only
    auto rows = t::linear::make_bf16_weight(kS, kW, 521U);
    randomize_bf16(rows, 621U);
    const std::vector<float> rows_values = decode_bf16(rows);
    Device rows_payload(rows.payload.size());
    t::cuda_check(cudaMemcpy(rows_payload.p, rows.payload.data(), rows.payload.size(), cudaMemcpyHostToDevice), "inject rows");
    const infernix::Weight rows_w = rows.device_weight(rows_payload.p);
    std::vector<float> down = p.down_values;
    down.insert(down.end(), rows_values.begin(), rows_values.end());
    const auto policy          = infernix::ops::LinearPolicy::A16Only;
    const std::size_t capacity = infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
        p.down_w, rows_w, p.up_w, policy, policy, kS, kRank, 129);
    infernix::WorkspaceArena ws(capacity);
    const std::vector<double> norm = p.norm_values(false);
    for (const int T : {1, 5, 16, 17, 97, 129}) {
        const auto r = residual(T, 5000U + static_cast<std::uint32_t>(T));
        Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
        const Tensor R(rd.p, DType::BF16, {kW, T});
        const Tensor w(p.norm_device->p, DType::BF16, {kW});
        Tensor x(xd.p, DType::BF16, {kH, T});
        Tensor inj(id.p, DType::FP32, {kS, T});
        infernix::ops::hyper_connection_mix_split(R, w, p.down_w, rows_w, p.up_w, policy, policy, kS, kRank, kEps, x, inj,
                                                  ws, stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        Result got;
        got.x.resize(static_cast<std::size_t>(kH) * T);
        got.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(got.x.data(), xd.p, got.x.size() * 2, cudaMemcpyDeviceToHost), "x");
        t::cuda_check(cudaMemcpy(got.inject.data(), id.p, got.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
        const std::string tag = "split inject T=" + std::to_string(T);
        compare(got, oracle(r, norm, down, kRank + kS, p.up_values, T), false, true, tag);
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers it");
        // Without injects the caller runs hyper_connection_mix over down alone, within the same workspace; past the
        // fused route's 16 columns it takes the same composed steps, so the same x.
        const Result plain = run(p, r, T, false, ws, stream);
        if (T > 16) { check(plain.x == got.x, tag + ": x equals the composed mix over down alone"); }
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers the mix over down alone");
    }
}

// ---- The prefill route (Qwen4-35B-A3B's geometry past 96 columns) ----------------------------------------------------
//
// Its criteria, by the operand of its down GEMM (hc_prefill_activations). The 16-bit operands (BF16 Rn, or the
// q8-dual-int8 codec's two limbs on a Q8 W_down) round Rn (BF16: 2^-9 relative; limbs: 2^-16 of the group's largest)
// and m to BF16 for the GEMMs, and the Q8 matrices to bf16(code * scale) where BF16 tensor cores read them, with FP32
// z, u and f: a subset of the composed route's roundings (Rn, z, m, u), so the composed route's bound 2^-5 |ref| +
// 2^-6 rms(ref). (A tighter 2^-7 |ref| + 2^-9 rms(ref), set without that analysis, was exceeded up to 2.2x by every
// 16-bit form, BF16 and bf16_p12 included, 2026-12-05.) The 8-bit operand (--a8-activations, LOSSY) rounds Rn and m
// to one int8 code per 32 values (half a step: 2^-8 of the group's largest, against BF16's 2^-9 of the value: about 8x
// a typical value's error at a quarter of its group's largest), so 8x the 16-bit bound: 2^-2 |ref| + 2^-3 rms(ref).
// The injects are FP32 dots over FP32 f with the injection rows' exact values on every operand: 1e-5 relative + 1e-6.
// No output may be non-finite. The RMS error against the oracle is printed beside the composed route's.
struct PrefillCriterion {
    const char* name;
    double rel, abs_rms, inject_rel, inject_abs;
};
constexpr PrefillCriterion kPrefill16{"16-bit operand", 0x1p-5, 0x1p-6, 1e-5, 1e-6};
constexpr PrefillCriterion kPrefill8{"8-bit operand", 0x1p-2, 0x1p-3, 1e-5, 1e-6};

// The oracle over the listed columns of a call (their x [cols][H] and injects [cols][S]).
Reference oracle_columns(const std::vector<std::uint16_t>& r, const std::vector<double>& w, const std::vector<float>& down,
                         int down_rows, const std::vector<float>& up, const std::vector<int>& columns) {
    std::vector<std::uint16_t> picked(columns.size() * static_cast<std::size_t>(kW));
    for (std::size_t i = 0; i < columns.size(); ++i) {
        std::copy_n(r.begin() + static_cast<std::ptrdiff_t>(columns[i]) * kW, kW,
                    picked.begin() + static_cast<std::ptrdiff_t>(i) * kW);
    }
    return oracle(picked, w, down, down_rows, up, static_cast<int>(columns.size()));
}

// The columns of a T-column call the oracle checks: all up to 200, else the first 9, each side of the 64- and 128-column
// tile seams near the start, the middle and the last 9 (a partial last tile included).
std::vector<int> checked_columns(int T) {
    std::vector<int> out;
    if (T <= 200) {
        for (int c = 0; c < T; ++c) { out.push_back(c); }
        return out;
    }
    for (int c = 0; c < 9; ++c) { out.push_back(c); }
    for (const int c : {63, 64, 65, 127, 128, 129, T / 2, T / 2 + 1}) { out.push_back(c); }
    for (int c = T - 9; c < T; ++c) { out.push_back(c); }
    return out;
}

void compare_prefill(const Result& got, const std::vector<int>& columns, const Reference& ref, bool inject,
                     const PrefillCriterion& criterion, const std::string& label) {
    double ss = 0;
    for (const double v : ref.x) { ss += v * v; }
    const double abs = std::sqrt(ss / static_cast<double>(ref.x.size())) * criterion.abs_rms;
    double worst = 0, err2 = 0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < columns.size(); ++i) {
        for (int d = 0; d < kH; ++d) {
            const double want = ref.x[i * kH + d];
            const double have = t::bf16_to_f32(got.x[static_cast<std::size_t>(columns[i]) * kH + d]);
            const double e    = std::isfinite(have) ? std::fabs(have - want) : INFINITY;
            worst             = std::max(worst, e / (criterion.rel * std::fabs(want) + abs));
            err2 += e * e;
            bad += e > criterion.rel * std::fabs(want) + abs ? 1U : 0U;
        }
    }
    check(bad == 0, label + ": x within the " + criterion.name + " bound (" + std::to_string(bad) + " outside, worst " +
                        std::to_string(worst) + " of the bound)");
    std::printf("  %s: x worst %.3f of the %s bound, RMS error %.3e of RMS x\n", label.c_str(), worst, criterion.name,
                std::sqrt(err2 / ss));
    if (inject) {
        double iworst = 0;
        for (std::size_t i = 0; i < columns.size(); ++i) {
            for (int s = 0; s < kS; ++s) {
                const double want = ref.inject[i * kS + s];
                const double have = got.inject[static_cast<std::size_t>(columns[i]) * kS + s];
                const double e    = std::isfinite(have) ? std::fabs(have - want) : INFINITY;
                iworst = std::max(iworst, e / (criterion.inject_rel * std::fabs(want) + criterion.inject_abs));
            }
        }
        check(iworst <= 1.0, label + ": injects within their bound (worst " + std::to_string(iworst) + ")");
    }
}

// A prefill problem: Dense8's mixers (Q8 down with the injection rows, Q8 up), a BF16 one, or the bit-exact
// artifact's (bf16_p12 down of the rank rows, bf16_p12 injection rows of their own, bf16_p12 up).
enum class PrefillForm { Q8, Bf16, Packed, PackedSplit };

struct PrefillProblem {
    Problem p;
    std::unique_ptr<PackedMatrix> down, up, rows;
    std::unique_ptr<Device> rows_payload;
    std::vector<float> all_down; // the oracle's down rows: down's, then the injection rows'
    bool split = false;
};

PrefillProblem make_prefill(PrefillForm form, bool inject, cudaStream_t stream) {
    PrefillProblem q;
    q.split = form == PrefillForm::PackedSplit;
    q.p     = make_problem(inject && !q.split, form == PrefillForm::Q8 ? Codec::Q8 : Codec::Bf16);
    q.all_down = q.p.down_values;
    if (form == PrefillForm::Packed) { // one bf16_p12 down holding the injection rows
        q.down = pack_matrix(q.p.down_w, stream), q.up = pack_matrix(q.p.up_w, stream);
        q.p.down_w = q.down->weight, q.p.up_w = q.up->weight;
    }
    if (q.split) {
        auto rows = t::linear::make_bf16_weight(kS, kW, 523U);
        randomize_bf16(rows, 623U);
        const std::vector<float> rows_values = decode_bf16(rows);
        q.rows_payload = std::make_unique<Device>(rows.payload.size());
        t::cuda_check(cudaMemcpy(q.rows_payload->p, rows.payload.data(), rows.payload.size(), cudaMemcpyHostToDevice),
                      "rows");
        q.down = pack_matrix(q.p.down_w, stream), q.up = pack_matrix(q.p.up_w, stream);
        q.rows = pack_matrix(rows.device_weight(q.rows_payload->p), stream);
        q.p.down_w = q.down->weight, q.p.up_w = q.up->weight;
        if (inject) { q.all_down.insert(q.all_down.end(), rows_values.begin(), rows_values.end()); }
    }
    return q;
}

// One call of the problem's mix (hyper_connection_mix, or hyper_connection_mix_split with injection rows of their own),
// or hyper_connection_inject_mix with a pending inject (y, a) whose injects land in `a` itself; the residual's bits after
// the call land in `updated`.
Result run_prefill(PrefillProblem& q, const std::vector<std::uint16_t>& r, int T, bool inject, bool fp32_norm,
                   infernix::ops::LinearRoutes routes, infernix::WorkspaceArena& ws, cudaStream_t stream,
                   const std::vector<std::uint16_t>* y = nullptr, const std::vector<float>* a = nullptr,
                   std::vector<std::uint16_t>* updated = nullptr) {
    Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4),
        yd(y != nullptr ? y->size() * 2 : 2);
    t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
    if (y != nullptr) {
        t::cuda_check(cudaMemcpy(yd.p, y->data(), y->size() * 2, cudaMemcpyHostToDevice), "y");
        t::cuda_check(cudaMemcpy(id.p, a->data(), a->size() * 4, cudaMemcpyHostToDevice), "pending");
    }
    Tensor R(rd.p, DType::BF16, {kW, T});
    const Tensor w = fp32_norm ? Tensor(q.p.norm32_device->p, DType::FP32, {kW}) : Tensor(q.p.norm_device->p, DType::BF16, {kW});
    Tensor x(xd.p, DType::BF16, {kH, T});
    Tensor inj(id.p, DType::FP32, {kS, T});
    const Tensor yt(yd.p, DType::BF16, {kH, T});
    constexpr auto policy = infernix::ops::LinearPolicy::A16Only;
    const infernix::Weight* rows = q.split && inject ? &q.rows->weight : nullptr;
    if (y != nullptr) {
        infernix::ops::hyper_connection_inject_mix(yt, inj, R, w, q.p.down_w, rows, q.p.up_w, policy, kS, kRank, kEps, x,
                                                   inject ? &inj : nullptr, ws, stream, routes);
    } else if (rows != nullptr) {
        infernix::ops::hyper_connection_mix_split(R, w, q.p.down_w, *rows, q.p.up_w, policy, policy, kS, kRank, kEps, x,
                                                  inj, ws, stream, routes);
    } else {
        infernix::ops::hyper_connection_mix(R, w, q.p.down_w, q.p.up_w, policy, kS, kRank, kEps, x, inject ? &inj : nullptr,
                                            ws, stream, routes);
    }
    t::cuda_check(cudaStreamSynchronize(stream), "sync");
    Result out;
    out.x.resize(static_cast<std::size_t>(kH) * T);
    t::cuda_check(cudaMemcpy(out.x.data(), xd.p, out.x.size() * 2, cudaMemcpyDeviceToHost), "x");
    if (inject) {
        out.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(out.inject.data(), id.p, out.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
    }
    if (updated != nullptr) {
        updated->resize(r.size());
        t::cuda_check(cudaMemcpy(updated->data(), rd.p, r.size() * 2, cudaMemcpyDeviceToHost), "updated residual");
    }
    return out;
}

std::size_t prefill_capacity(const PrefillProblem& q, bool inject, int max_tokens, infernix::ops::LinearRoutes routes) {
    constexpr auto policy = infernix::ops::LinearPolicy::A16Only;
    return q.split && inject ? infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
                                   q.p.down_w, q.rows->weight, q.p.up_w, policy, policy, kS, kRank, max_tokens, routes)
                             : infernix::ops::hyper_connection_mix_workspace_capacity_bytes(q.p.down_w, q.p.up_w, policy, kS,
                                                                                            kRank, max_tokens, routes);
}

// The prefill route against the FP64 oracle at 97 to 16,384 columns (checked_columns of the wide calls), every
// production operand (the default routes; a Q8 problem also with LinearRoutes::Q8Int8), a BF16 and (at 129 columns) an
// FP32 norm weight; one arithmetic at every width (a call's first 97 and last 129 columns alone give the wide call's
// bits); repeated calls under a side stream's traffic give the same bits; the workspace capacity covers each call.
void prefill_oracle(PrefillForm form, bool inject, cudaStream_t stream) {
    const char* name = form == PrefillForm::Q8     ? "q8"
                       : form == PrefillForm::Bf16 ? "bf16"
                       : form == PrefillForm::Packed ? "bf16_p12"
                                                     : "bf16_p12 split";
    PrefillProblem q = make_prefill(form, inject, stream);
    std::vector<infernix::ops::LinearRoutes> route_sets{infernix::ops::LinearRoutes::Exact};
    if (form == PrefillForm::Q8) { route_sets.push_back(infernix::ops::LinearRoutes::Q8Int8); }
    constexpr int kMaxTokens = 16384;
    const std::vector<double> norm = q.p.norm_values(false), norm32 = q.p.norm_values(true);
    for (const auto routes : route_sets) {
        const bool a8 = routes == infernix::ops::LinearRoutes::Q8Int8;
        const PrefillCriterion& criterion = a8 ? kPrefill8 : kPrefill16;
        const std::string tag = std::string("prefill ") + name + (inject ? " inject" : " no inject") + (a8 ? " a8" : "");
        std::printf("%s\n", tag.c_str());
        const std::size_t capacity = prefill_capacity(q, inject, kMaxTokens, routes);
        infernix::WorkspaceArena ws(capacity);
        for (const int T : {97, 128, 129, 200, 1000, 4096, kMaxTokens}) {
            for (const bool fp32_norm : {false, true}) {
                if (fp32_norm && T != 129) { continue; }
                const std::string label = tag + (fp32_norm ? " fp32-norm" : "") + " T=" + std::to_string(T);
                const auto r      = residual(T, 7000U + static_cast<std::uint32_t>(T));
                const Result got  = run_prefill(q, r, T, inject, fp32_norm, routes, ws, stream);
                const auto cols   = checked_columns(T);
                compare_prefill(got, cols, oracle_columns(r, fp32_norm ? norm32 : norm, q.all_down,
                                                          kRank + (inject ? kS : 0), q.p.up_values, cols),
                                inject, criterion, label);
                check(ws.peak_used() <= capacity, label + ": the workspace capacity covers it");
                if (T < 1000 || fp32_norm) { continue; }
                // One arithmetic at every width: the first 97 columns and the last 129 alone.
                for (const auto [first, count] : {std::pair{0, 97}, std::pair{T - 129, 129}}) {
                    const std::vector<std::uint16_t> part(r.begin() + static_cast<std::ptrdiff_t>(first) * kW,
                                                          r.begin() + static_cast<std::ptrdiff_t>(first + count) * kW);
                    const Result alone = run_prefill(q, part, count, inject, false, routes, ws, stream);
                    const bool same =
                        std::equal(alone.x.begin(), alone.x.end(), got.x.begin() + static_cast<std::ptrdiff_t>(first) * kH) &&
                        (!inject || std::equal(alone.inject.begin(), alone.inject.end(),
                                               got.inject.begin() + static_cast<std::ptrdiff_t>(first) * kS));
                    check(same, label + ": columns [" + std::to_string(first) + ", " + std::to_string(first + count) +
                                    ") alone give the wide call's bits");
                }
            }
        }
        // Repeated calls under a side stream's traffic (the TMA and cp.async rings).
        constexpr int T = 4096;
        const auto r = residual(T, 7700U);
        Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
        const Tensor R(rd.p, DType::BF16, {kW, T});
        const Tensor w(q.p.norm_device->p, DType::BF16, {kW});
        Tensor x(xd.p, DType::BF16, {kH, T}), inj(id.p, DType::FP32, {kS, T});
        const auto policy = infernix::ops::LinearPolicy::A16Only;
        const int bad = t::verify_repeatable(
            tag + " repeat", 4, stream,
            [&] {
                auto scope = ws.scope();
                if (q.split && inject) {
                    infernix::ops::hyper_connection_mix_split(R, w, q.p.down_w, q.rows->weight, q.p.up_w, policy, policy,
                                                              kS, kRank, kEps, x, inj, ws, stream, routes);
                } else {
                    infernix::ops::hyper_connection_mix(R, w, q.p.down_w, q.p.up_w, policy, kS, kRank, kEps, x,
                                                        inject ? &inj : nullptr, ws, stream, routes);
                }
            },
            {{xd.p, static_cast<std::size_t>(kH) * T * 2}, {id.p, inject ? static_cast<std::size_t>(kS) * T * 4 : 0}});
        check(bad == 0, tag + ": repeated calls give the same bits");
    }
}

// hyper_connection_inject_mix: the residual after the call has hyper_connection_inject's bits (bf16(R + a y)), and x and
// the injects (written over the pending coefficients) are the mix of that residual within the prefill criteria, for
// Dense8's form (with and without --a8-activations' route) and the bit-exact artifact's split form.
void inject_mix_oracle(cudaStream_t stream) {
    std::printf("inject mix\n");
    for (const PrefillForm form : {PrefillForm::Q8, PrefillForm::PackedSplit}) {
        PrefillProblem q = make_prefill(form, true, stream);
        std::vector<infernix::ops::LinearRoutes> route_sets{infernix::ops::LinearRoutes::Exact};
        if (form == PrefillForm::Q8) { route_sets.push_back(infernix::ops::LinearRoutes::Q8Int8); }
        const std::vector<double> norm = q.p.norm_values(false);
        for (const auto routes : route_sets) {
            const bool a8 = routes == infernix::ops::LinearRoutes::Q8Int8;
            for (const int T : {97, 1000}) {
                const std::string label = std::string("inject mix ") + (form == PrefillForm::Q8 ? "q8" : "bf16_p12 split") +
                                          (a8 ? " a8" : "") + " T=" + std::to_string(T);
                infernix::WorkspaceArena ws(prefill_capacity(q, true, T, routes));
                std::uint32_t state = 4600U + static_cast<std::uint32_t>(T);
                const auto r = residual(T, 4500U + static_cast<std::uint32_t>(T));
                std::vector<std::uint16_t> y(static_cast<std::size_t>(kH) * T), updated;
                std::vector<float> a(static_cast<std::size_t>(kS) * T);
                for (auto& v : y) { v = t::f32_to_bf16(2.0F * uniform(state)); }
                for (auto& v : a) { v = 1.0F + uniform(state); }
                const Result got = run_prefill(q, r, T, true, false, routes, ws, stream, &y, &a, &updated);
                std::vector<std::uint16_t> want(r.size());
                for (int c = 0; c < T; ++c) {
                    for (int s = 0; s < kS; ++s) {
                        for (int d = 0; d < kH; ++d) {
                            const std::size_t i = static_cast<std::size_t>(c) * kW + static_cast<std::size_t>(s) * kH + d;
                            // The kernels' contracted a * y + R (one rounding before the BF16 one).
                            const float v = std::fma(a[static_cast<std::size_t>(c) * kS + s],
                                                     t::bf16_to_f32(y[static_cast<std::size_t>(c) * kH + d]),
                                                     t::bf16_to_f32(r[i]));
                            want[i] = t::f32_to_bf16(v);
                        }
                    }
                }
                check(updated == want, label + ": the residual has hyper_connection_inject's bits");
                const auto cols = checked_columns(T);
                compare_prefill(got, cols, oracle_columns(updated, norm, q.all_down, kRank + kS, q.p.up_values, cols), true,
                                a8 ? kPrefill8 : kPrefill16, label);
            }
        }
    }
}

// hyper_connection_combine_mix: moe_combine_inject then the mix, in one pass. The residual, x and the injects have the
// separate Ops' bits exactly (both operand forms, both norm weight dtypes, Dense8's form with its injection rows in down,
// the bit-exact artifact's split form and a BF16 form without injects), the shared output as its own tensor and as the
// routed outputs' tail, and with an adapter's down terms (CombineLora) those of expert_lora_down before the separate Ops; calls of 96 columns or fewer are not served (the predicate), so they keep the separate Ops.
void combine_mix_identity(cudaStream_t stream) {
    std::printf("combine mix\n");
    constexpr int kTopK = infernix::ops::kHyperConnectionCombineTopK;
    for (const PrefillForm form : {PrefillForm::Q8, PrefillForm::PackedSplit, PrefillForm::Bf16}) {
        const bool inject = form != PrefillForm::Bf16;
        PrefillProblem q  = make_prefill(form, inject, stream);
        std::vector<infernix::ops::LinearRoutes> route_sets{infernix::ops::LinearRoutes::Exact};
        if (form == PrefillForm::Q8) { route_sets.push_back(infernix::ops::LinearRoutes::Q8Int8); }
        constexpr auto policy        = infernix::ops::LinearPolicy::A16Only;
        const infernix::Weight* rows = q.split && inject ? &q.rows->weight : nullptr;
        // 9-17: the decode-sized calls either side of the fused mix route's 16 columns keep the separate Ops; 96 / 97:
        // the fold's own boundary.
        for (const int T : {2, 9, 13, 16, 17, 37, 96, 97, 300, 4096}) {
            const std::string name = std::string(form == PrefillForm::Q8 ? "q8" : form == PrefillForm::Bf16 ? "bf16" : "split") +
                                     " T=" + std::to_string(T);
            const bool served = infernix::ops::hyper_connection_combine_mix_supported(q.p.down_w, rows, q.p.up_w, policy, kS,
                                                                                       kRank, T, kTopK);
            check(served == (T > 96), "combine mix " + name + ": served exactly past 96 columns");
            check(!infernix::ops::hyper_connection_combine_mix_supported(q.p.down_w, rows, q.p.up_w, policy, kS, kRank, T, 10),
                  "combine mix " + name + ": a top-k of 10 is not served");
            if (!served) { continue; }
            for (const auto routes : route_sets) {
                for (const bool fp32_norm : {false, true}) {
                    if (fp32_norm && (T != 300 || routes != infernix::ops::LinearRoutes::Exact)) { continue; }
                    for (const int variant : {0, 1, 2, 3}) { // the shared output's place; 2, 3: with the terms, A per expert and common
                        const bool tail = variant % 2 == 1, adapted = variant >= 2;
                        if (variant != 0 && T != 300 && T != 4096) { continue; }
                        const std::string label = "combine mix " + name + (routes != infernix::ops::LinearRoutes::Exact ? " a8" : "") +
                                                  (fp32_norm ? " fp32 norm" : "") + (tail ? " shared tail" : "") + (adapted ? " adapted" : "");
                        std::uint32_t state = 9100U + static_cast<std::uint32_t>(T);
                        const auto r = residual(T, 9200U + static_cast<std::uint32_t>(T));
                        std::vector<std::uint16_t> outputs(static_cast<std::size_t>(kH) * (kTopK + 1) * T);
                        std::vector<float> weights(static_cast<std::size_t>(kTopK) * T), gate(static_cast<std::size_t>(T)),
                            a(static_cast<std::size_t>(kS) * T);
                        for (auto& v : outputs) { v = t::f32_to_bf16(2.0F * uniform(state)); }
                        for (auto& v : weights) { v = 0.5F * (1.0F + uniform(state)); }
                        for (auto& v : gate) { v = 1.0F / (1.0F + std::exp(-uniform(state))); }
                        for (auto& v : a) { v = 1.0F + uniform(state); }
                        Device rd(r.size() * 2), rr(r.size() * 2), od(outputs.size() * 2), sd(static_cast<std::size_t>(kH) * T * 2),
                            wd(weights.size() * 4), gd(gate.size() * 4), ad(a.size() * 4), ar(a.size() * 4),
                            xd(static_cast<std::size_t>(kH) * T * 2), xr(static_cast<std::size_t>(kH) * T * 2),
                            oi(a.size() * 4);
                        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
                        t::cuda_check(cudaMemcpy(rr.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual ref");
                        t::cuda_check(cudaMemcpy(od.p, outputs.data(), outputs.size() * 2, cudaMemcpyHostToDevice), "outputs");
                        t::cuda_check(cudaMemcpy(sd.p, outputs.data() + static_cast<std::size_t>(kH) * kTopK * T,
                                                 static_cast<std::size_t>(kH) * T * 2, cudaMemcpyHostToDevice),
                                      "shared");
                        t::cuda_check(cudaMemcpy(wd.p, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice), "weights");
                        t::cuda_check(cudaMemcpy(gd.p, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "gate");
                        t::cuda_check(cudaMemcpy(ad.p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "pending");
                        t::cuda_check(cudaMemcpy(ar.p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "pending ref");
                        const Tensor all(od.p, DType::BF16, {kH, (kTopK + 1) * T});
                        infernix::ops::MoeCombinePending moe{all.slice(1, 0, kTopK * T),
                                                             Tensor(wd.p, DType::FP32, {kTopK, T}),
                                                             Tensor(gd.p, DType::FP32, {T}),
                                                             tail ? all.slice(1, kTopK * T, T)
                                                                  : Tensor(sd.p, DType::BF16, {kH, T})};
                        // The adapter: random h and factors, two ranks on the routed outputs and three on the shared one.
                        constexpr int kI = 128, kPool = 6, kRoutedRank = 2, kSharedRank = 3;
                        struct Halves : Device {
                            Halves(std::size_t n, float size, std::uint32_t& state) : Device(n * 2) {
                                std::vector<std::uint16_t> v(n);
                                for (auto& e : v) { e = t::f32_to_bf16(size * uniform(state)); }
                                t::cuda_check(cudaMemcpy(p, v.data(), n * 2, cudaMemcpyHostToDevice), "adapter");
                            }
                            [[nodiscard]] std::uint16_t* at() const { return static_cast<std::uint16_t*>(p); }
                        };
                        const Halves hd(static_cast<std::size_t>(kI) * (kTopK + 1) * T, 1.0F, state), fa(static_cast<std::size_t>(kPool) * kRoutedRank * kI, 0.1F, state),
                            fb(static_cast<std::size_t>(kRoutedRank) * kH, 0.5F, state), ga(static_cast<std::size_t>(kSharedRank) * kI, 0.1F, state),
                            gb(static_cast<std::size_t>(kSharedRank) * kH, 0.5F, state);
                        std::vector<std::int32_t> ids(static_cast<std::size_t>(kTopK) * T);
                        for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>((i * 7 + i / 5) % kPool); }
                        Device idd(ids.size() * 4), oa(outputs.size() * 2);
                        t::cuda_check(cudaMemcpy(idd.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
                        t::cuda_check(cudaMemcpy(oa.p, outputs.data(), outputs.size() * 2, cudaMemcpyHostToDevice), "outputs with terms");
                        infernix::ops::MoeCombinePending reference = moe;
                        if (adapted) {
                            infernix::ops::MoeExpertLora call;
                            call.factors.down_a = fa.at(), call.factors.down_b = fb.at();
                            call.factors.down_rank = kRoutedRank, call.factors.down_a_shared = variant == 3, call.factors.down_b_shared = true;
                            call.shared.down_a = ga.at(), call.shared.down_b = gb.at();
                            call.shared.down_rank = kSharedRank, call.shared.down_a_shared = call.shared.down_b_shared = true;
                            call.ids = static_cast<const std::int32_t*>(idd.p);
                            Tensor with_terms(oa.p, DType::BF16, {kH, (kTopK + 1) * T});
                            infernix::ops::expert_lora_down(Tensor(hd.p, DType::BF16, {kI, (kTopK + 1) * T}), Tensor(idd.p, DType::I32, {kTopK, T}), call.factors, {}, with_terms,
                                                            stream, {.shared = &call.shared});
                            reference.routed = with_terms.slice(1, 0, kTopK * T), reference.shared = with_terms.slice(1, kTopK * T, T);
                            moe.lora = infernix::ops::combine_lora(call, {.h = hd.at(), .entries = (kTopK + 1) * T, .inter = kI}, kTopK, T);
                        }
                        const Tensor w = fp32_norm ? Tensor(q.p.norm32_device->p, DType::FP32, {kW})
                                                   : Tensor(q.p.norm_device->p, DType::BF16, {kW});
                        Tensor R(rd.p, DType::BF16, {kW, T}), Rr(rr.p, DType::BF16, {kW, T});
                        Tensor x(xd.p, DType::BF16, {kH, T}), xref(xr.p, DType::BF16, {kH, T});
                        Tensor pending(ad.p, DType::FP32, {kS, T}), pending_ref(ar.p, DType::FP32, {kS, T});
                        Tensor out_ref(oi.p, DType::FP32, {kS, T});
                        infernix::WorkspaceArena ws(prefill_capacity(q, inject, T, routes));
                        // The separate Ops.
                        infernix::ops::MoeRouting routing{};
                        routing.weights     = moe.weights;
                        routing.shared_gate = moe.shared_gate;
                        infernix::ops::moe_combine_inject(reference.routed, routing, reference.shared, pending_ref, Rr, stream);
                        if (rows != nullptr) {
                            infernix::ops::hyper_connection_mix_split(Rr, w, q.p.down_w, *rows, q.p.up_w, policy, policy, kS,
                                                                      kRank, kEps, xref, out_ref, ws, stream, routes);
                        } else {
                            infernix::ops::hyper_connection_mix(Rr, w, q.p.down_w, q.p.up_w, policy, kS, kRank, kEps, xref,
                                                                inject ? &out_ref : nullptr, ws, stream, routes);
                        }
                        // The combined Op, its injects written over the pending coefficients.
                        infernix::ops::hyper_connection_combine_mix(moe, pending, R, w, q.p.down_w, rows, q.p.up_w, policy, kS,
                                                                    kRank, kEps, x, inject ? &pending : nullptr, ws, stream,
                                                                    routes);
                        t::cuda_check(cudaStreamSynchronize(stream), "sync");
                        const auto fetch = [](const void* p, std::size_t bytes) {
                            std::vector<unsigned char> v(bytes);
                            t::cuda_check(cudaMemcpy(v.data(), p, bytes, cudaMemcpyDeviceToHost), "fetch");
                            return v;
                        };
                        check(fetch(rd.p, r.size() * 2) == fetch(rr.p, r.size() * 2), label + ": the residual has the combine's bits");
                        check(fetch(xd.p, static_cast<std::size_t>(kH) * T * 2) == fetch(xr.p, static_cast<std::size_t>(kH) * T * 2),
                              label + ": x has the separate Ops' bits");
                        if (inject) {
                            check(fetch(ad.p, a.size() * 4) == fetch(oi.p, a.size() * 4), label + ": the injects have the separate Ops' bits");
                        }
                    }
                }
            }
        }
    }
}

} // namespace

INFERNIX_OP_TEST(hyper_connection) {
    try {
        if (!t::linear::cuda_available()) {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreate(&stream), "stream");
        // Both geometries and codecs, with a BF16 norm weight and with an FP32 one (NVIDIA FP4-Local's).
        for (const auto [hidden, rank] : {std::pair{2560, 320}, std::pair{2048, 256}})
        for (const Codec codec : {Codec::Q8, Codec::Bf16}) {
            kH = hidden, kRank = rank, kW = kS * hidden;
        for (const bool fp32_norm : {false, true})
        for (const bool inject : {true, false}) {
            Problem p = make_problem(inject, codec);
            const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
                p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, 193);
            infernix::WorkspaceArena ws(capacity);
            const std::string tag = "H=" + std::to_string(kH) + " " + std::string(codec == Codec::Q8 ? "q8 " : "bf16 ") +
                                    (fp32_norm ? "fp32-norm " : "") + (inject ? "inject" : "no inject");
            std::printf("%s\n", tag.c_str());
            const std::vector<double> norm = p.norm_values(fp32_norm);
            // The up kernel's token groups (four, then two and one at two halves; two, then one at one half) and their
            // tails: 6, 10 and 14 end on a group of two, 7, 11 and 15 on two and one.
            for (const int T : {1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 64, 96, 97, 129, 193}) {
                const auto r     = residual(T, 1000U + static_cast<std::uint32_t>(T));
                const Result got = run(p, r, T, inject, ws, stream, false, fp32_norm);
                compare(got, oracle(r, norm, p.down_values, p.down_rows, p.up_values, T), T <= 16, inject,
                        tag + " T=" + std::to_string(T));
                check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers T=" + std::to_string(T));
            }
            // Column invariance of the fused route.
            const auto r16    = residual(16, 4242U);
            const Result all  = run(p, r16, 16, inject, ws, stream, false, fp32_norm);
            bool same         = true;
            for (int c = 0; c < 16 && same; ++c) {
                const std::vector<std::uint16_t> one(r16.begin() + static_cast<std::ptrdiff_t>(c) * kW,
                                                     r16.begin() + static_cast<std::ptrdiff_t>(c + 1) * kW);
                const Result alone = run(p, one, 1, inject, ws, stream, false, fp32_norm);
                same = std::equal(alone.x.begin(), alone.x.end(), all.x.begin() + static_cast<std::ptrdiff_t>(c) * kH) &&
                       (!inject || std::equal(alone.inject.begin(), alone.inject.end(),
                                              all.inject.begin() + static_cast<std::ptrdiff_t>(c) * kS));
            }
            check(same, tag + ": each column of a 16-column call equals that column alone");
            const std::vector<std::uint16_t> r5(r16.begin(), r16.begin() + 5 * kW);
            const Result five = run(p, r5, 5, inject, ws, stream, false, fp32_norm);
            check(std::equal(five.x.begin(), five.x.end(), all.x.begin()), tag + ": a 5-column call equals the first five");
            for (const int T : {6, 7, 11, 15}) {
                const std::vector<std::uint16_t> head(r16.begin(), r16.begin() + static_cast<std::ptrdiff_t>(T) * kW);
                const Result part = run(p, head, T, inject, ws, stream, false, fp32_norm);
                check(std::equal(part.x.begin(), part.x.end(), all.x.begin()),
                      tag + ": a " + std::to_string(T) + "-column call equals the first " + std::to_string(T));
            }
            const Result captured = run(p, r5, 5, inject, ws, stream, true, fp32_norm);
            check(captured.x == five.x && captured.inject == five.inject, tag + ": a graph-captured call equals the eager call");
        }
        }
        for (const auto [hidden, rank] : {std::pair{2560, 320}, std::pair{2048, 256}}) {
            kH = hidden, kRank = rank, kW = kS * hidden;
            packed_tensor_cores(stream);
        }
        kH = 2048, kRank = 256, kW = kS * kH; // the prefill route: Qwen4-35B-A3B's geometry
        for (const bool inject : {true, false}) {
            prefill_oracle(PrefillForm::Q8, inject, stream);
            prefill_oracle(PrefillForm::PackedSplit, inject, stream);
        }
        prefill_oracle(PrefillForm::Bf16, true, stream);
        prefill_oracle(PrefillForm::Packed, true, stream);
        inject_mix_oracle(stream);
        combine_mix_identity(stream);
        kH = 2560, kRank = 320, kW = kS * kH; // the remaining checks: Flash-Next's geometry
        up_collapse_bit_identity(Codec::Q8, stream);
        repack_q8(true, stream);
        repack_q8(false, stream);
        a8_encoded(Codec::Q8, stream);
        a8_encoded(Codec::Bf16, stream);
        split_inject(stream);
        packed_bit_identity(true, stream);
        packed_bit_identity(false, stream);
        // Shapes that disagree are refused.
        {
            Problem p = make_problem(true, Codec::Q8);
            infernix::WorkspaceArena ws(1 << 20);
            Device rd(static_cast<std::size_t>(kW) * 2), xd(kH * 2);
            const Tensor R(rd.p, DType::BF16, {kW, 1});
            const Tensor w(p.norm_device->p, DType::BF16, {kW});
            Tensor x(xd.p, DType::BF16, {kH, 1});
            bool threw = false;
            try {
                // The down projection carries injection rows the call does not ask for.
                infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank,
                                                  kEps, x, nullptr, ws, stream);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "a down projection with unused injection rows is refused");
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::printf(failures == 0 ? "hyper_connection checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
