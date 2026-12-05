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
// The BF16 problem's matrices packed at load (bf16_p12) give the BF16 matrices' x and inject bits, exactly, on the
// fused route (its codec decodes the same chunks) and the composed route (the matrices decoded into the workspace).
//
// hyper_connection_mix_split (a GGUF import's Q8_0 down beside its injection rows stored as BF16, their own
// projection): the composed route against the same oracle over down's rows then the injection rows, at T = 1, 5, 16,
// 17, 97 and 129, its workspace capacity covering each T; a call that asks for no injects runs hyper_connection_mix
// over down alone.
//
// The prefill route (Qwen4-35B-A3B's geometry past 96 columns; its widths 97, 129 and 193 are in the sweep above
// against the oracle) against the composed route bit for bit for Q8, BF16 and bf16_p12 matrices at full and partial
// token tiles up to 4,096 columns; the split route on it (x the composed split route's bits, injects against the
// oracle); hyper_connection_inject_norm against hyper_connection_inject + hyper_connection_normalize bit for bit at
// both geometries; and the mixes given that normalized residual against the same mixes forming their own.

#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/hyper_connection.h"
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
    infernix::ops::hyper_connection_repack_q8(w, s.p, stream);
    t::cuda_check(cudaStreamSynchronize(stream), "repack");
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
    for (const int T : {1, 5, 16, 17, 64, 193}) {
        const auto r = residual(T, 5000U + static_cast<std::uint32_t>(T));
        p.down_w = bf16_down, p.up_w = bf16_up;
        const Result want = run(p, r, T, inject, ws, stream);
        p.down_w = down->weight, p.up_w = up->weight;
        const Result got = run(p, r, T, inject, ws, stream);
        check(got.x == want.x && got.inject == want.inject,
              tag + " T=" + std::to_string(T) + ": the packed matrices give the BF16 matrices' bits");
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers T=" + std::to_string(T));
    }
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

// The prefill route (Qwen4-35B-A3B's geometry past 96 columns: the matrices decoded to BF16, the down GEMM with the
// gates in its store, the up GEMM with the collapse in its epilogue) against the composed route, bit for bit: x and
// inject at full and partial token tiles of both GEMMs (128 and 64 columns), for Q8, BF16 and bf16_p12 (`packed`)
// matrices, with and without injects, with a BF16 and an FP32 norm weight.
void prefill_bit_identity(Codec codec, bool packed, cudaStream_t stream) {
    std::printf("prefill route against the composed route (%s)\n", packed ? "bf16_p12" : codec == Codec::Q8 ? "q8" : "bf16");
    constexpr int kMaxTokens = 4096;
    for (const bool inject : {true, false}) {
        Problem p = make_problem(inject, codec);
        std::unique_ptr<PackedMatrix> down, up;
        if (packed) {
            down = pack_matrix(p.down_w, stream), up = pack_matrix(p.up_w, stream);
            p.down_w = down->weight, p.up_w = up->weight;
        }
        const std::string tag = std::string("prefill ") + (packed ? "bf16_p12 " : codec == Codec::Q8 ? "q8 " : "bf16 ") +
                                (inject ? "inject" : "no inject");
        const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
            p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, kMaxTokens);
        infernix::WorkspaceArena ws(capacity);
        // The composed route past 96 columns (its own norm, z, m and u at the widest call) runs only here.
        infernix::WorkspaceArena composed_ws(capacity + 4 * static_cast<std::size_t>(kW) * kMaxTokens * 2);
        for (const bool fp32_norm : {false, true}) {
            for (const int T : {97, 127, 128, 129, 200, 256, 1000, kMaxTokens}) {
                const std::string label = tag + (fp32_norm ? " fp32-norm" : "") + " T=" + std::to_string(T);
                check(infernix::ops::detail::hc_prefill_supported(p.down_w, nullptr, p.up_w, kH, kS, kRank, T,
                                                                  infernix::ops::LinearPolicy::A16Only),
                      label + ": the prefill route serves the call");
                const auto r      = residual(T, 7000U + static_cast<std::uint32_t>(T));
                const Result got  = run(p, r, T, inject, ws, stream, false, fp32_norm);
                const Result want = run(p, r, T, inject, composed_ws, stream, false, fp32_norm, true);
                std::size_t differ = 0;
                for (std::size_t i = 0; i < got.x.size(); ++i) { differ += got.x[i] != want.x[i] ? 1U : 0U; }
                check(differ == 0 && got.inject == want.inject,
                      label + ": the composed route's bits (" + std::to_string(differ) + " of " +
                          std::to_string(got.x.size()) + " x differ" +
                          (got.inject == want.inject ? "" : ", injects differ") + ")");
                check(ws.peak_used() <= capacity, label + ": the workspace capacity covers it");
            }
        }
    }
}

// hyper_connection_inject_norm against hyper_connection_inject followed by the mix's own norm, bit for bit (the updated
// residual and the normalized residual), at the current geometry with a BF16 and an FP32 norm weight, T = 1, 7, 129 and
// 4,096; then (Qwen4-35B-A3B's geometry) hyper_connection_mix and hyper_connection_mix_split given that normalized
// residual against the same calls forming their own, at T = 129.
void inject_norm_identity(cudaStream_t stream) {
    std::printf("inject norm at H=%d\n", kH);
    for (const bool fp32_norm : {false, true}) {
        std::uint32_t state = 4400U;
        std::vector<std::uint16_t> w16(kW);
        std::vector<float> w32(kW);
        for (int i = 0; i < kW; ++i) {
            w16[i] = t::f32_to_bf16(0.25F * uniform(state));
            w32[i] = 0.25F * uniform(state) + 0x1p-20F * uniform(state);
        }
        Device wd(static_cast<std::size_t>(kW) * 4);
        t::cuda_check(cudaMemcpy(wd.p, fp32_norm ? static_cast<const void*>(w32.data()) : w16.data(),
                                 static_cast<std::size_t>(kW) * (fp32_norm ? 4 : 2), cudaMemcpyHostToDevice),
                      "norm weight");
        const Tensor w = fp32_norm ? Tensor(wd.p, DType::FP32, {kW}) : Tensor(wd.p, DType::BF16, {kW});
        for (const int T : {1, 7, 129, 4096}) {
            const std::string tag = "inject norm H=" + std::to_string(kH) + (fp32_norm ? " fp32-norm" : "") +
                                    " T=" + std::to_string(T);
            const auto r = residual(T, 4500U + static_cast<std::uint32_t>(T));
            std::vector<std::uint16_t> y(static_cast<std::size_t>(kH) * T);
            std::vector<float> a(static_cast<std::size_t>(kS) * T);
            for (auto& v : y) { v = t::f32_to_bf16(2.0F * uniform(state)); }
            for (auto& v : a) { v = 1.0F + uniform(state); }
            const std::size_t rbytes = r.size() * 2;
            Device ra(rbytes), rb(rbytes), na(rbytes), nb(rbytes), yd(y.size() * 2), ad(a.size() * 4);
            t::cuda_check(cudaMemcpy(ra.p, r.data(), rbytes, cudaMemcpyHostToDevice), "residual");
            t::cuda_check(cudaMemcpy(rb.p, r.data(), rbytes, cudaMemcpyHostToDevice), "residual");
            t::cuda_check(cudaMemcpy(yd.p, y.data(), y.size() * 2, cudaMemcpyHostToDevice), "y");
            t::cuda_check(cudaMemcpy(ad.p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "inject");
            const Tensor yt(yd.p, DType::BF16, {kH, T}), at(ad.p, DType::FP32, {kS, T});
            Tensor rat(ra.p, DType::BF16, {kW, T}), rbt(rb.p, DType::BF16, {kW, T});
            Tensor nat(na.p, DType::BF16, {kW, T}), nbt(nb.p, DType::BF16, {kW, T});
            infernix::ops::hyper_connection_inject(yt, at, rat, stream);
            infernix::ops::hyper_connection_normalize(rat, w, kS, kEps, nat, stream);
            infernix::ops::hyper_connection_inject_norm(yt, at, rbt, w, kEps, nbt, stream);
            t::cuda_check(cudaStreamSynchronize(stream), "sync");
            std::vector<std::uint16_t> h[4];
            for (auto& v : h) { v.resize(r.size()); }
            t::cuda_check(cudaMemcpy(h[0].data(), ra.p, rbytes, cudaMemcpyDeviceToHost), "read");
            t::cuda_check(cudaMemcpy(h[1].data(), rb.p, rbytes, cudaMemcpyDeviceToHost), "read");
            t::cuda_check(cudaMemcpy(h[2].data(), na.p, rbytes, cudaMemcpyDeviceToHost), "read");
            t::cuda_check(cudaMemcpy(h[3].data(), nb.p, rbytes, cudaMemcpyDeviceToHost), "read");
            check(h[0] == h[1], tag + ": the residual has hyper_connection_inject's bits");
            check(h[2] == h[3], tag + ": the normalized residual has the mix's own norm's bits");
        }
    }
}

// The mixes given a caller's normalized residual (hyper_connection_inject_norm's) against the same calls forming their
// own, bit for bit, at Qwen4-35B-A3B's geometry and T = 129: hyper_connection_mix with injects (Q8) and
// hyper_connection_mix_split (bf16_p12).
void mix_given_normalized(cudaStream_t stream) {
    std::printf("mixes given a normalized residual\n");
    constexpr int T = 129;
    const auto policy = infernix::ops::LinearPolicy::A16Only;
    Problem p         = make_problem(true, Codec::Q8);
    const auto r      = residual(T, 4800U);
    const std::size_t rbytes = r.size() * 2;
    Device rd(rbytes), nd(rbytes), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
    t::cuda_check(cudaMemcpy(rd.p, r.data(), rbytes, cudaMemcpyHostToDevice), "residual");
    const Tensor R(rd.p, DType::BF16, {kW, T});
    const Tensor w(p.norm_device->p, DType::BF16, {kW});
    Tensor N(nd.p, DType::BF16, {kW, T}), x(xd.p, DType::BF16, {kH, T}), inj(id.p, DType::FP32, {kS, T});
    infernix::ops::hyper_connection_normalize(R, w, kS, kEps, N, stream);
    const auto read = [&] {
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        Result out;
        out.x.resize(static_cast<std::size_t>(kH) * T);
        out.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(out.x.data(), xd.p, out.x.size() * 2, cudaMemcpyDeviceToHost), "x");
        t::cuda_check(cudaMemcpy(out.inject.data(), id.p, out.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
        return out;
    };
    {
        check(infernix::ops::hyper_connection_mix_takes_normalized(p.down_w, nullptr, p.up_w, policy, kS, kRank, T),
              "mix given normalized: the mix takes it");
        const std::size_t capacity =
            infernix::ops::hyper_connection_mix_workspace_capacity_bytes(p.down_w, p.up_w, policy, kS, kRank, T, true);
        infernix::WorkspaceArena ws(capacity);
        infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, policy, kS, kRank, kEps, x, &inj, ws, stream, &N);
        const Result given = read();
        check(ws.peak_used() <= capacity, "mix given normalized: the workspace capacity covers it");
        infernix::WorkspaceArena own_ws(
            infernix::ops::hyper_connection_mix_workspace_capacity_bytes(p.down_w, p.up_w, policy, kS, kRank, T));
        infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, policy, kS, kRank, kEps, x, &inj, own_ws, stream);
        const Result own = read();
        check(given.x == own.x && given.inject == own.inject, "mix given normalized: the bits of the mix's own norm");
    }
    {
        Problem q = make_problem(false, Codec::Bf16);
        auto rows = t::linear::make_bf16_weight(kS, kW, 525U);
        randomize_bf16(rows, 625U);
        Device rows_payload(rows.payload.size());
        t::cuda_check(cudaMemcpy(rows_payload.p, rows.payload.data(), rows.payload.size(), cudaMemcpyHostToDevice), "rows");
        const auto down = pack_matrix(q.down_w, stream), up = pack_matrix(q.up_w, stream);
        const auto inject_rows = pack_matrix(rows.device_weight(rows_payload.p), stream);
        const Tensor qw(q.norm_device->p, DType::BF16, {kW});
        infernix::ops::hyper_connection_normalize(R, qw, kS, kEps, N, stream);
        check(infernix::ops::hyper_connection_mix_takes_normalized(down->weight, &inject_rows->weight, up->weight, policy,
                                                                   kS, kRank, T),
              "split mix given normalized: the mix takes it");
        const std::size_t capacity = infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
            down->weight, inject_rows->weight, up->weight, policy, policy, kS, kRank, T, true);
        infernix::WorkspaceArena ws(capacity);
        infernix::ops::hyper_connection_mix_split(R, qw, down->weight, inject_rows->weight, up->weight, policy, policy, kS,
                                                  kRank, kEps, x, inj, ws, stream, &N);
        const Result given = read();
        check(ws.peak_used() <= capacity, "split mix given normalized: the workspace capacity covers it");
        infernix::WorkspaceArena own_ws(infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
            down->weight, inject_rows->weight, up->weight, policy, policy, kS, kRank, T));
        infernix::ops::hyper_connection_mix_split(R, qw, down->weight, inject_rows->weight, up->weight, policy, policy, kS,
                                                  kRank, kEps, x, inj, own_ws, stream);
        const Result own = read();
        check(given.x == own.x && given.inject == own.inject, "split mix given normalized: the bits of its own norm");
    }
}

// hyper_connection_mix_split on the prefill route (the bit-exact artifact's mixers: down, injection rows and up each
// bf16_p12): the injection rows decoded under down's, so one GEMM sums all of z. x keeps the composed split route's
// bits (z's rank rows are the same GEMM's); the injects, summed in the MMA's order rather than the injection rows' own
// projection's, are held to the oracle at T = 97 and 129, and the call is checked again at 4,096 columns for x.
void split_prefill(cudaStream_t stream) {
    std::printf("split mix on the prefill route\n");
    Problem p = make_problem(false, Codec::Bf16); // down: the rank rows only
    auto rows = t::linear::make_bf16_weight(kS, kW, 523U);
    randomize_bf16(rows, 623U);
    const std::vector<float> rows_values = decode_bf16(rows);
    Device rows_payload(rows.payload.size());
    t::cuda_check(cudaMemcpy(rows_payload.p, rows.payload.data(), rows.payload.size(), cudaMemcpyHostToDevice), "rows");
    const auto down_packed = pack_matrix(p.down_w, stream), up_packed = pack_matrix(p.up_w, stream);
    const auto rows_packed = pack_matrix(rows.device_weight(rows_payload.p), stream);
    std::vector<float> down = p.down_values;
    down.insert(down.end(), rows_values.begin(), rows_values.end());
    const auto policy          = infernix::ops::LinearPolicy::A16Only;
    const std::size_t capacity = infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
        down_packed->weight, rows_packed->weight, up_packed->weight, policy, policy, kS, kRank, 4096);
    infernix::WorkspaceArena ws(capacity);
    const std::vector<double> norm = p.norm_values(false);
    for (const int T : {97, 129, 4096}) {
        const std::string tag = "split prefill T=" + std::to_string(T);
        check(infernix::ops::detail::hc_prefill_supported(down_packed->weight, &rows_packed->weight, up_packed->weight,
                                                          kH, kS, kRank, T, policy),
              tag + ": the prefill route serves the call");
        const auto r = residual(T, 8000U + static_cast<std::uint32_t>(T));
        Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
        const Tensor R(rd.p, DType::BF16, {kW, T});
        const Tensor w(p.norm_device->p, DType::BF16, {kW});
        Tensor x(xd.p, DType::BF16, {kH, T});
        Tensor inj(id.p, DType::FP32, {kS, T});
        const auto read = [&] {
            t::cuda_check(cudaStreamSynchronize(stream), "sync");
            Result out;
            out.x.resize(static_cast<std::size_t>(kH) * T);
            out.inject.resize(static_cast<std::size_t>(kS) * T);
            t::cuda_check(cudaMemcpy(out.x.data(), xd.p, out.x.size() * 2, cudaMemcpyDeviceToHost), "x");
            t::cuda_check(cudaMemcpy(out.inject.data(), id.p, out.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
            return out;
        };
        infernix::ops::hyper_connection_mix_split(R, w, down_packed->weight, rows_packed->weight, up_packed->weight,
                                                  policy, policy, kS, kRank, kEps, x, inj, ws, stream);
        const Result got = read();
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers it");
        infernix::WorkspaceArena composed_ws(capacity + 4 * static_cast<std::size_t>(kW) * T * 2);
        infernix::ops::detail::hc_mix_composed(R, w, down_packed->weight, &rows_packed->weight, up_packed->weight,
                                               policy, policy, kS, kRank, kEps, x, &inj, composed_ws, stream);
        const Result want = read();
        check(got.x == want.x, tag + ": x keeps the composed split route's bits");
        if (T <= 129) { compare(got, oracle(r, norm, down, kRank + kS, p.up_values, T), false, true, tag); }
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
            for (const int T : {1, 4, 5, 8, 9, 16, 17, 64, 96, 97, 129, 193}) {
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
            const Result captured = run(p, r5, 5, inject, ws, stream, true, fp32_norm);
            check(captured.x == five.x && captured.inject == five.inject, tag + ": a graph-captured call equals the eager call");
        }
        }
        kH = 2048, kRank = 256, kW = kS * kH; // the prefill route: Qwen4-35B-A3B's geometry
        prefill_bit_identity(Codec::Q8, false, stream);
        prefill_bit_identity(Codec::Bf16, false, stream);
        prefill_bit_identity(Codec::Bf16, true, stream);
        split_prefill(stream);
        inject_norm_identity(stream);
        mix_given_normalized(stream);
        kH = 2560, kRank = 320, kW = kS * kH; // the remaining checks: Flash-Next's geometry
        inject_norm_identity(stream);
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
