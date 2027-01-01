#include "infernix/ops/gated_delta_net.h"
#include "ops/op_family.h"
#include "infernix/ops/gdn_gating.h"

#include "core/device.h"
#include "ops/gdn_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {
DeviceExecutionView execution(cudaStream_t stream = nullptr) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    return {stream, props.multiProcessorCount};
}

constexpr int kStateDim = 128;

enum class PrecisionProfile { Recurrent, ChunkedNormalized, ChunkedRaw, ChunkedFp16Accumulate };

struct Criteria {
    const char* name;
    ReductionCriterion out;
    ReductionCriterion state;
};

// Engineering limits for the represented public inputs, not universal forward-error
// bounds. The chunked profiles are GdnChunkArithmetic::Compensated: the packet keeps the
// represented BF16 Q/K in FP16, each row scaled by a power of two (its remaining factor, with the
// inverse norm when normalized, applied in FP32 after the products), the prediction takes S and the
// state update the scaled Delta as FP16 pairs (high accumulated in FP32, the remainder scaled by 2^8
// in FP16), the control-matrix products run in FP32 FMAs, the readout takes S rounded to FP16, and
// the master state stays FP32; the output has a final BF16 conversion. These profile-wide regression
// limits retain margin around the qualified error envelope and apply uniformly across head counts,
// sequence lengths and gate values (candidates NQ-10, 2026-11-09, over every case here: output
// relative L2 at most 2.45e-3 normalized and 2.46e-3 raw, state 6.0e-5 and 3.4e-6 with TF32 pairs in
// the prediction and control products, also within those maxima for weak decay at 32,769 and 131,073
// tokens; 2026-12-05, BF16 pairs: output unchanged, state 6.0e-5 and 3.9e-6; 2026-12-08, this
// arithmetic: output 1.86e-3 and 2.04e-3, state 3.0e-5 and 3.9e-6, the raw maximum from rows of
// near-zero norm, 5.3e-7 without them; the uncompensated TF32/BF16 route measured 4.44e-3 / 3.24e-3
// and 3.56e-3 / 2.35e-3, NInfer's single-term arithmetic 3.40e-3 / 3.67e-3 and 2.66e-3 / 2.63e-3).
// The unchanged recurrent profile retains its limits.
//
// chunked-fp16acc is GdnChunkArithmetic::Fp16Accumulate (normalized Q/K only; the same packet since
// 2026-12-08, before which it rounded the normalized Q/K). It rounds S and the scaled Delta to
// FP16 (unit roundoff 2^-11), and each FP16 partial sum spans
// 32 products (two k16 MMAs before the FP32 carry) and is rounded once, so a 128-term readout or
// prediction carries four such roundings in FP32 and the 16-token state update one per chunk.
// Unit Q/K rows keep every packet value inside FP16's range; S and Delta follow V's magnitude,
// which the inputs keep far below 65504. It keeps its limits of 2026-10-16 (measured then at the
// 27B's shapes: output relative RMS 2.08e-3 against the uncompensated route's 3.60e-3, state
// 8.6e-4 against 2.6e-3; 2026-11-08 over every case: 2.25e-3 and 9.8e-4).
constexpr std::array<Criteria, 4> kCriteria{{
    {"recurrent", {4.1e-3, 5.0e-6, 5.5e-3}, {2.7e-3, 1.0e-5, 3.9e-3}},
    {"chunked-normalized", {3.5e-3, 5.0e-6, 8.0e-3}, {1.2e-4, 1.0e-5, 9.0e-3}},
    {"chunked-raw", {3.5e-3, 5.0e-6, 7.0e-3}, {1.2e-4, 1.0e-5, 4.0e-3}},
    {"chunked-fp16acc", {6.0e-3, 5.0e-6, 8.0e-3}, {4.5e-3, 1.0e-5, 9.0e-3}},
}};

PrecisionProfile prefill_profile(int tokens, bool normalize_qk) {
    // Qualify the current public prefill boundary explicitly, including T=15/16/17.
    if (tokens < 16) return PrecisionProfile::Recurrent;
    return normalize_qk ? PrecisionProfile::ChunkedNormalized : PrecisionProfile::ChunkedRaw;
}

enum class InputPattern {
    Reset,
    Ordinary,
    WeakDecay,
    ZeroDecay,
    SmallBeta,
    StrongDecay,
    NearCollinear,
    ZeroState,
    ZeroQuery,
    ZeroSignal,
    ZeroBeta,
    UnitBeta,
    LargeState,
};

struct Case {
    const char* name;
    int qk_heads;
    int value_heads;
    int tokens;
    bool normalize_qk;
    bool near_zero_qk = false;
};

void fill_uniform(std::vector<float>& values, std::mt19937& generator, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = distribution(generator); }
}

void normalize_rows(std::vector<float>& values, int width) {
    const std::size_t rows = values.size() / static_cast<std::size_t>(width);
    for (std::size_t row = 0; row < rows; ++row) {
        float* base  = values.data() + row * static_cast<std::size_t>(width);
        double sumsq = 0.0;
        for (int d = 0; d < width; ++d) {
            const double value = static_cast<double>(base[d]);
            sumsq += value * value;
        }
        const double inv = 1.0 / std::sqrt(sumsq);
        for (int d = 0; d < width; ++d) {
            base[d] = static_cast<float>(static_cast<double>(base[d]) * inv);
        }
    }
}

gdn_ref::Inputs make_inputs(const Case& test_case, std::uint32_t seed,
                            InputPattern pattern = InputPattern::Ordinary) {
    gdn_ref::Inputs in;
    in.key_dim     = kStateDim;
    in.value_dim   = kStateDim;
    in.qk_heads    = test_case.qk_heads;
    in.value_heads = test_case.value_heads;
    in.tokens      = test_case.tokens;

    const std::size_t qk_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * test_case.tokens);
    const std::size_t value_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * test_case.tokens);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);
    in.q.resize(qk_size);
    in.k.resize(qk_size);
    in.v.resize(value_size);
    in.g.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.beta.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.state.resize(state_size);

    std::mt19937 generator(seed);
    fill_uniform(in.q, generator, -1.0f, 1.0f);
    fill_uniform(in.k, generator, -1.0f, 1.0f);
    fill_uniform(in.v, generator, -0.5f, 0.5f);
    fill_uniform(in.g, generator, -0.10f, -0.005f);
    fill_uniform(in.beta, generator, 0.05f, 0.95f);
    fill_uniform(in.state, generator, -0.02f, 0.02f);

    if (test_case.near_zero_qk) {
        for (float& value : in.q) { value *= 1.0e-4f; }
        for (float& value : in.k) { value *= 1.0e-4f; }
    } else if (!test_case.normalize_qk) {
        // Raw-Q/K mode still receives a stable, entirely valid public input. This host-side
        // generation choice is not part of the oracle.
        normalize_rows(in.q, kStateDim);
        normalize_rows(in.k, kStateDim);
    }

    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);
    switch (pattern) {
    case InputPattern::Reset:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        for (int start : {0, 9, 16}) {
            if (start + 1 >= in.tokens) { break; }
            in.g[start * in.value_heads] = -33554432.0F;
            in.g[(start + 1) * in.value_heads] = -1.0F;
        }
        break;
    case InputPattern::Ordinary:
        break;
    case InputPattern::WeakDecay:
        std::fill(in.g.begin(), in.g.end(), -1.0e-6F);
        break;
    case InputPattern::ZeroDecay:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        break;
    case InputPattern::SmallBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.002F);
        break;
    case InputPattern::StrongDecay:
        std::fill(in.g.begin(), in.g.end(), -80.0F);
        break;
    case InputPattern::NearCollinear: {
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.98F);
        for (float& value : in.state) value *= 50.0F;
        const std::vector<float> base(in.k.begin(), in.k.begin() + test_case.qk_heads * kStateDim);
        for (int t = 0; t < test_case.tokens; ++t) {
            for (int qh = 0; qh < test_case.qk_heads; ++qh) {
                for (int d = 0; d < kStateDim; ++d) {
                    const auto offset = (t * test_case.qk_heads + qh) * kStateDim + d;
                    in.k[offset]      = base[qh * kStateDim + d] + 0.002F * in.k[offset];
                }
            }
        }
        round_to_bf16(in.k);
        // Make V close to the prediction from the initial state. This stresses cancellation
        // in the update; it does not change the independent mathematical oracle.
        for (int t = 0; t < test_case.tokens; ++t) {
            for (int h = 0; h < test_case.value_heads; ++h) {
                const int qh      = h / (test_case.value_heads / test_case.qk_heads);
                const auto offset = (t * test_case.qk_heads + qh) * kStateDim;
                double sum        = 1.0e-6;
                for (int d = 0; d < kStateDim; ++d)
                    sum += double(in.k[offset + d]) * in.k[offset + d];
                const double inv = test_case.normalize_qk ? 1.0 / std::sqrt(sum) : 1.0;
                for (int row = 0; row < kStateDim; ++row) {
                    double prediction = 0.0;
                    for (int d = 0; d < kStateDim; ++d)
                        prediction += double(in.state[(h * kStateDim + row) * kStateDim + d]) *
                                      in.k[offset + d] * inv;
                    in.v[(t * test_case.value_heads + h) * kStateDim + row] =
                        static_cast<float>(prediction);
                }
            }
        }
        round_to_bf16(in.v);
        break;
    }
    case InputPattern::ZeroState:
        std::fill(in.state.begin(), in.state.end(), 0.0F);
        break;
    case InputPattern::ZeroQuery:
        std::fill(in.q.begin(), in.q.end(), 0.0F);
        break;
    case InputPattern::ZeroSignal:
        std::fill(in.state.begin(), in.state.end(), 0.0F);
        std::fill(in.v.begin(), in.v.end(), 0.0F);
        break;
    case InputPattern::ZeroBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.0F);
        break;
    case InputPattern::UnitBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 1.0F);
        break;
    case InputPattern::LargeState:
        // Powers of two keep V representable in BF16: the state up to +-1,310, V up to +-4,096.
        std::fill(in.g.begin(), in.g.end(), -1.0e-4F);
        for (float& value : in.state) value *= 65536.0F;
        for (float& value : in.v) value *= 8192.0F;
        break;
    }
    return in;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<double> doubles(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

template <typename T>
int verify_exact(const std::string& label, const std::vector<T>& got,
                 const std::vector<T>& expected) {
    return infernix::test::verify_exact(label.c_str(), got, expected);
}

struct WorstError {
    double value = 0.0;
    std::string label;

    void include(double candidate, const std::string& name) {
        if (label.empty() || candidate > value) {
            value = candidate;
            label = name;
        }
    }
};

struct ProfileSummary {
    std::size_t heads_checked = 0;
    WorstError relative_l2;
    WorstError gross_ratio;
};

std::array<std::array<ProfileSummary, 2>, kCriteria.size()> summaries;

int verify_heads(const std::string& label, std::span<const double> got,
                 std::span<const double> expected, int value_heads, int tokens,
                 PrecisionProfile profile, bool state) {
    const auto profile_index = static_cast<std::size_t>(profile);
    const auto& criteria     = kCriteria[profile_index];
    const auto& criterion    = state ? criteria.state : criteria.out;
    const std::size_t head_size =
        static_cast<std::size_t>(kStateDim) * (state ? kStateDim : tokens);
    if (got.size() != head_size * value_heads || got.size() != expected.size()) {
        throw std::logic_error("GDN per-head comparison shape mismatch");
    }
    std::vector<double> head_got(head_size), head_ref(head_size);
    int failures = 0;
    for (int h = 0; h < value_heads; ++h) {
        if (state) {
            std::copy_n(got.data() + h * head_size, head_size, head_got.data());
            std::copy_n(expected.data() + h * head_size, head_size, head_ref.data());
        } else {
            for (int t = 0; t < tokens; ++t) {
                const auto source = (static_cast<std::size_t>(t) * value_heads + h) * kStateDim;
                std::copy_n(got.data() + source, kStateDim, head_got.data() + t * kStateDim);
                std::copy_n(expected.data() + source, kStateDim, head_ref.data() + t * kStateDim);
            }
        }
        const std::string head_label = label + " head=" + std::to_string(h);
        const auto stats = compute_reduction_stats(head_got.data(), head_ref.data(), head_size);
        const double gross_limit = gross_error_limit(stats, criterion);
        auto& summary            = summaries[profile_index][state ? 1 : 0];
        ++summary.heads_checked;
        summary.relative_l2.include(stats.relative_l2, head_label);
        summary.gross_ratio.include(stats.maximum_absolute_error / gross_limit, head_label);
        report_reduction_stats(head_label, head_size, stats, criterion);
        if (!reduction_passes(stats, head_size, criterion)) {
            std::cerr << head_label << ": " << criteria.name << " rel_l2=" << stats.relative_l2
                      << " limit=" << criterion.relative_l2
                      << " max_abs=" << stats.maximum_absolute_error
                      << " gross_limit=" << gross_limit << " non_finite=" << stats.first_non_finite
                      << '\n';
            ++failures;
        }
    }
    return failures;
}

void print_summaries() {
    for (std::size_t p = 0; p < kCriteria.size(); ++p) {
        for (int state = 0; state < 2; ++state) {
            const auto& summary   = summaries[p][state];
            const auto& criterion = state ? kCriteria[p].state : kCriteria[p].out;
            std::cout << "GDN_PROFILE profile=" << kCriteria[p].name
                      << " kind=" << (state ? "state" : "out")
                      << " heads_checked=" << summary.heads_checked << std::setprecision(10)
                      << " max_rel_l2=" << summary.relative_l2.value
                      << " rel_l2_limit=" << criterion.relative_l2
                      << " max_gross_ratio=" << summary.gross_ratio.value
                      << " l2_case=" << summary.relative_l2.label
                      << " gross_case=" << summary.gross_ratio.label << '\n';
        }
    }
}

std::vector<double> read_f32(const void* device, std::size_t count) {
    return doubles(from_device<float>(device, count));
}

int verify_common_inputs_unchanged(const std::string& label, const gdn_ref::Inputs& in,
                                   const DeviceBuffer& q, const DeviceBuffer& k,
                                   const DeviceBuffer& v, const DeviceBuffer& g,
                                   const DeviceBuffer& beta) {
    int failures = 0;
    failures += verify_exact(label + " q unchanged", from_device<std::uint16_t>(q, in.q.size()),
                             bf16_bits(in.q));
    failures += verify_exact(label + " k unchanged", from_device<std::uint16_t>(k, in.k.size()),
                             bf16_bits(in.k));
    failures += verify_exact(label + " v unchanged", from_device<std::uint16_t>(v, in.v.size()),
                             bf16_bits(in.v));
    failures += verify_exact(label + " g unchanged", from_device<float>(g, in.g.size()), in.g);
    failures +=
        verify_exact(label + " beta unchanged", from_device<float>(beta, in.beta.size()), in.beta);
    return failures;
}

struct DeviceInputs {
    explicit DeviceInputs(const gdn_ref::Inputs& in)
        : q(to_device_bf16(in.q)), k(to_device_bf16(in.k)), v(to_device_bf16(in.v)),
          g(to_device_f32(in.g)), beta(to_device_f32(in.beta)) {}

    DeviceBuffer q;
    DeviceBuffer k;
    DeviceBuffer v;
    DeviceBuffer g;
    DeviceBuffer beta;
};

gdn_ref::Result reference_prefix(const gdn_ref::Inputs& in, int tokens, float scale,
                                 bool normalize_qk) {
    if (tokens == in.tokens) return gdn_ref::evaluate(in, scale, normalize_qk);
    gdn_ref::Inputs prefix;
    prefix.key_dim     = in.key_dim;
    prefix.value_dim   = in.value_dim;
    prefix.qk_heads    = in.qk_heads;
    prefix.value_heads = in.value_heads;
    prefix.tokens      = tokens;
    prefix.q.assign(in.q.begin(), in.q.begin() + tokens * in.qk_heads * kStateDim);
    prefix.k.assign(in.k.begin(), in.k.begin() + tokens * in.qk_heads * kStateDim);
    prefix.v.assign(in.v.begin(), in.v.begin() + tokens * in.value_heads * kStateDim);
    prefix.g.assign(in.g.begin(), in.g.begin() + tokens * in.value_heads);
    prefix.beta.assign(in.beta.begin(), in.beta.begin() + tokens * in.value_heads);
    prefix.state = in.state;
    // Re-evaluate a few logical prefixes from the original public state. Neither GPU state nor
    // a cast of an earlier FP64 result is fed back into the oracle at a call boundary.
    return gdn_ref::evaluate(prefix, scale, normalize_qk);
}

int run_case(const Case& test_case, std::uint32_t seed,
             InputPattern pattern = InputPattern::Ordinary, bool inplace = false,
             std::vector<int> partitions = {}) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed, pattern);
    if (partitions.empty()) partitions.push_back(test_case.tokens);
    if (std::accumulate(partitions.begin(), partitions.end(), 0) != test_case.tokens ||
        *std::min_element(partitions.begin(), partitions.end()) <= 0) {
        throw std::logic_error("invalid GDN continuation partition");
    }
    const std::string label =
        std::string(test_case.name) + " H=" + std::to_string(test_case.qk_heads) + "/" +
        std::to_string(test_case.value_heads) + " T=" + std::to_string(test_case.tokens) +
        (test_case.normalize_qk ? " normalized" : " raw") +
        (inplace ? " inplace" : " distinct-state");
    std::cout << "GDN_CASE " << label << " calls=" << partitions.size() << std::endl;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    GuardedDeviceBuffer state_a(in.state.size() * sizeof(float));
    GuardedDeviceBuffer state_b(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state_a.copy_from_host(in.state.data(), state_a.bytes());
    out.fill(0xff);
    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor output(out.data(), DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});

    const int maximum_call     = *std::max_element(partitions.begin(), partitions.end());
    const auto workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, 1, maximum_call);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 256));
    scratch.fill(0xff);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    const auto device_execution = execution();

    GuardedDeviceBuffer* current = &state_a;
    int failures                 = 0;
    int begin                    = 0;
    bool consumed_chunked        = false;
    for (int length : partitions) {
        auto* destination = inplace ? current : (current == &state_a ? &state_b : &state_a);
        std::vector<float> source_before;
        if (!inplace) {
            source_before = from_device<float>(current->data(), in.state.size());
            destination->fill(0xff);
        }
        Tensor input_state(current->data(), DType::FP32,
                           {kStateDim, kStateDim, test_case.value_heads});
        Tensor output_state(destination->data(), DType::FP32,
                            {kStateDim, kStateDim, test_case.value_heads});
        Tensor qs = q.slice(2, begin, length), ks = k.slice(2, begin, length);
        Tensor vs = v.slice(2, begin, length), gs = g.slice(1, begin, length);
        Tensor bs = beta.slice(1, begin, length), os = output.slice(2, begin, length);
        if (inplace) {
            ops::gated_delta_net(qs, ks, vs, gs, bs, scale, test_case.normalize_qk, workspace,
                                 output_state, os, device_execution);
        } else {
            ops::gated_delta_net(qs, ks, vs, gs, bs, scale, test_case.normalize_qk, workspace,
                                 input_state, output_state, os, device_execution);
        }
        cuda_synchronize();
        begin += length;
        consumed_chunked |=
            prefill_profile(length, test_case.normalize_qk) != PrecisionProfile::Recurrent;
        // A recurrent suffix inherits earlier chunked error. Check the complete prefix against
        // the sequence's arithmetic profile; do not reset its error by seeding the oracle with
        // the GPU's intermediate state.
        const auto profile           = consumed_chunked
                                           ? prefill_profile(test_case.tokens, test_case.normalize_qk)
                                           : PrecisionProfile::Recurrent;
        const std::string checkpoint = label + " prefix=" + std::to_string(begin);
        const auto ref               = reference_prefix(in, begin, scale, test_case.normalize_qk);
        const auto output_count =
            static_cast<std::size_t>(begin) * test_case.value_heads * kStateDim;
        const auto got_output = from_device_bf16(out.data(), output_count);
        const auto got_state  = read_f32(destination->data(), in.state.size());
        failures += verify_heads(checkpoint + " out", got_output, ref.out, test_case.value_heads,
                                 begin, profile, false);
        if (partitions.size() > 1) {
            const auto offset =
                static_cast<std::size_t>(begin - length) * test_case.value_heads * kStateDim;
            failures += verify_heads(checkpoint + " current out",
                                     std::span<const double>(got_output).subspan(offset),
                                     std::span<const double>(ref.out).subspan(offset),
                                     test_case.value_heads, length, profile, false);
        }
        failures += verify_heads(checkpoint + " state", got_state, ref.final_state,
                                 test_case.value_heads, 1, profile, true);
        if (pattern == InputPattern::ZeroQuery || pattern == InputPattern::ZeroSignal) {
            failures += verify_exact(checkpoint + " exact zero output", got_output,
                                     std::vector<double>(output_count, 0.0));
        }
        if (pattern == InputPattern::ZeroSignal) {
            failures += verify_exact(checkpoint + " exact zero state", got_state,
                                     std::vector<double>(in.state.size(), 0.0));
        }
        if (pattern == InputPattern::ZeroBeta) {
            failures += verify_exact(checkpoint + " identity state", got_state, doubles(in.state));
        }
        if (!inplace) {
            failures +=
                verify_exact(checkpoint + " source state unchanged",
                             from_device<float>(current->data(), in.state.size()), source_before);
        }
        if (output_count < in.v.size()) {
            const auto* suffix = static_cast<const std::uint16_t*>(out.data()) + output_count;
            failures +=
                verify_exact(checkpoint + " unconsumed output unchanged",
                             from_device<std::uint16_t>(suffix, in.v.size() - output_count),
                             std::vector<std::uint16_t>(in.v.size() - output_count, 0xffffU));
        }
        failures += state_a.verify_guards(checkpoint + " state-a");
        failures += state_b.verify_guards(checkpoint + " state-b");
        failures += out.verify_guards(checkpoint + " out");
        failures += scratch.verify_guards(checkpoint + " workspace");
        if (workspace.used() != 0) {
            std::cerr << checkpoint << ": workspace was not released\n";
            ++failures;
        }
        current = destination;
    }
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta);
    if (workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

// GdnChunkArithmetic::Fp16Accumulate through the public Op (distinct states), against the same
// FP64 oracle as run_case, with the exact-zero and identity properties of the special inputs.
int fp16_accumulate_case(const Case& test_case, std::uint32_t seed, InputPattern pattern = InputPattern::Ordinary) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed, pattern);
    const float scale        = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    const auto ref           = gdn_ref::evaluate(in, scale, true);
    DeviceInputs device(in);
    DeviceBuffer state_in = to_device_f32(in.state);
    GuardedDeviceBuffer state_out(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state_out.fill(0xff);
    out.fill(0xff);
    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor output(out.data(), DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor input_state(state_in.p, DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
    Tensor output_state(state_out.data(), DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
    const auto workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.tokens, test_case.tokens);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    const std::string label = std::string(test_case.name) + " fp16acc H=" + std::to_string(test_case.qk_heads) + "/" +
                              std::to_string(test_case.value_heads) + " T=" + std::to_string(test_case.tokens);
    std::cout << "GDN_CASE " << label << std::endl;
    ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, input_state, output_state, output, execution(),
                         ops::GdnChunkArithmetic::Fp16Accumulate);
    cuda_synchronize();
    const auto profile    = test_case.tokens < 16 ? PrecisionProfile::Recurrent : PrecisionProfile::ChunkedFp16Accumulate;
    const auto got_output = from_device_bf16(out.data(), in.v.size());
    const auto got_state  = read_f32(state_out.data(), in.state.size());
    int failures          = 0;
    failures += verify_heads(label + " out", got_output, ref.out, test_case.value_heads, test_case.tokens, profile, false);
    failures += verify_heads(label + " state", got_state, ref.final_state, test_case.value_heads, 1, profile, true);
    if (pattern == InputPattern::ZeroQuery || pattern == InputPattern::ZeroSignal) {
        failures += verify_exact(label + " exact zero output", got_output, std::vector<double>(got_output.size(), 0.0));
    }
    if (pattern == InputPattern::ZeroSignal) {
        failures += verify_exact(label + " exact zero state", got_state, std::vector<double>(got_state.size(), 0.0));
    }
    if (pattern == InputPattern::ZeroBeta) { failures += verify_exact(label + " identity state", got_state, doubles(in.state)); }
    failures += state_out.verify_guards(label + " state");
    failures += out.verify_guards(label + " out");
    failures += scratch.verify_guards(label + " workspace");
    failures += verify_exact(label + " source state unchanged", from_device<float>(state_in, in.state.size()), in.state);
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g, device.beta);
    return failures;
}

// Call-split bits of a chunked arithmetic: the tokens in one call against the same tokens cut into
// calls at `cuts` (the state carried between them), compared bit for bit. Qwen3.8-Flash-Next's prefill
// calls start on the prefill chunk grid unless free-cache-resume runs, so a resume or a walk group moves no
// call start off it; where both arithmetics give the same bits for cuts on that grid (multiples of 64),
// gdn-f16-accumulate couples no requests (qwen4 FastPathSelection::request_invariant, P4A-02).
// Returns the number of differing output and state elements.
std::size_t split_bits_case(const Case& test_case, const std::vector<int>& cuts, std::uint32_t seed,
                            ops::GdnChunkArithmetic arithmetic) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed, InputPattern::Ordinary);
    const float scale        = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    const int tokens = test_case.tokens;
    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, tokens});
    const auto workspace_bytes =
        ops::gated_delta_net_workspace_capacity_bytes(test_case.qk_heads, test_case.value_heads, 1, tokens);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    const auto run = [&](const std::vector<int>& calls) {
        DeviceBuffer state_a = to_device_f32(in.state);
        DeviceBuffer state_b = to_device_f32(in.state);
        DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
        Tensor output(out.p, DType::BF16, {kStateDim, test_case.value_heads, tokens});
        DeviceBuffer* current = &state_a;
        DeviceBuffer* next    = &state_b;
        int begin             = 0;
        for (int length : calls) {
            Tensor input_state(current->p, DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
            Tensor output_state(next->p, DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
            Tensor os = output.slice(2, begin, length);
            ops::gated_delta_net(q.slice(2, begin, length), k.slice(2, begin, length), v.slice(2, begin, length),
                                 g.slice(1, begin, length), beta.slice(1, begin, length), scale, true, workspace,
                                 input_state, output_state, os, execution(), arithmetic);
            std::swap(current, next);
            begin += length;
        }
        cuda_synchronize();
        return std::pair{from_device<std::uint16_t>(out.p, in.v.size()), from_device<std::uint32_t>(current->p, in.state.size())};
    };
    std::vector<int> calls;
    int previous = 0;
    for (int cut : cuts) {
        calls.push_back(cut - previous);
        previous = cut;
    }
    calls.push_back(tokens - previous);
    const auto whole = run({tokens});
    const auto split = run(calls);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < whole.first.size(); ++i) { differing += whole.first[i] != split.first[i] ? 1U : 0U; }
    for (std::size_t i = 0; i < whole.second.size(); ++i) { differing += whole.second[i] != split.second[i] ? 1U : 0U; }
    std::cout << "GDN_SPLIT " << test_case.name << " T=" << tokens << " calls=" << calls.size()
              << (arithmetic == ops::GdnChunkArithmetic::Fp16Accumulate ? " fp16acc" : " compensated") << ": "
              << differing << " of " << whole.first.size() + whole.second.size() << " elements differ\n";
    return differing;
}

int batch_update_case(const Case& test_case, const std::vector<int>& source_slots,
                      const std::vector<int>& destination_slots, int slots, std::uint32_t seed) {
    if (test_case.tokens != 1) { throw std::logic_error("batch_update_case requires W=1"); }
    if (source_slots.size() != destination_slots.size()) {
        throw std::logic_error("batch_update_case selector sizes differ");
    }
    const int batch   = static_cast<int>(source_slots.size());
    const int width   = 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t qk_row_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * width);
    const std::size_t value_row_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * width);
    const std::size_t gate_row_size = static_cast<std::size_t>(test_case.value_heads * width);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);

    gdn_ref::Inputs aggregate;
    aggregate.key_dim     = kStateDim;
    aggregate.value_dim   = kStateDim;
    aggregate.qk_heads    = test_case.qk_heads;
    aggregate.value_heads = test_case.value_heads;
    aggregate.tokens      = static_cast<std::int64_t>(width) * batch;
    aggregate.q.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.k.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.v.reserve(value_row_size * static_cast<std::size_t>(batch));
    aggregate.g.reserve(gate_row_size * static_cast<std::size_t>(batch));
    aggregate.beta.reserve(gate_row_size * static_cast<std::size_t>(batch));

    std::vector<gdn_ref::Inputs> rows;
    rows.reserve(static_cast<std::size_t>(batch));
    std::vector<float> initial_states(state_size * static_cast<std::size_t>(slots), 0.125f);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Inputs input =
            make_inputs(test_case, seed + static_cast<std::uint32_t>(row) * 97U);
        aggregate.q.insert(aggregate.q.end(), input.q.begin(), input.q.end());
        aggregate.k.insert(aggregate.k.end(), input.k.begin(), input.k.end());
        aggregate.v.insert(aggregate.v.end(), input.v.begin(), input.v.end());
        aggregate.g.insert(aggregate.g.end(), input.g.begin(), input.g.end());
        aggregate.beta.insert(aggregate.beta.end(), input.beta.begin(), input.beta.end());
        std::copy(input.state.begin(), input.state.end(),
                  initial_states.begin() +
                      static_cast<std::size_t>(source_slots[static_cast<std::size_t>(row)]) *
                          state_size);
        rows.push_back(std::move(input));
    }

    std::vector<gdn_ref::Result> references;
    references.reserve(static_cast<std::size_t>(batch));
    std::vector<bool> written_slots(static_cast<std::size_t>(slots), false);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Result reference =
            gdn_ref::evaluate(rows[static_cast<std::size_t>(row)], static_cast<double>(scale),
                              test_case.normalize_qk);
        written_slots[static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)])] =
            true;
        references.push_back(std::move(reference));
    }

    DeviceInputs device(aggregate);
    GuardedDeviceBuffer states(initial_states.size() * sizeof(float));
    GuardedDeviceBuffer out(aggregate.v.size() * sizeof(std::uint16_t));
    states.copy_from_host(initial_states.data(), states.bytes());
    out.fill(0xff);
    DeviceBuffer device_source_slots      = to_device(source_slots);
    DeviceBuffer device_destination_slots = to_device(destination_slots);

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor states_tensor(states.data(), DType::FP32,
                         {kStateDim, kStateDim, test_case.value_heads, slots});
    Tensor source_slots_tensor(device_source_slots.p, DType::I32, {batch});
    Tensor destination_slots_tensor(device_destination_slots.p, DType::I32, {batch});
    Tensor out_tensor(out.data(), DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    ops::gated_delta_net_batch_update(q, k, v, g, beta, scale, test_case.normalize_qk,
                                      states_tensor, source_slots_tensor, destination_slots_tensor,
                                      out_tensor, nullptr);
    cuda_synchronize();

    const std::string label =
        std::string(test_case.name) + " batch update B=" + std::to_string(batch);
    int failures                         = 0;
    const std::vector<double> got_output = from_device_bf16(out.data(), aggregate.v.size());
    const std::vector<float> got_states  = from_device<float>(states.data(), initial_states.size());
    for (int row = 0; row < batch; ++row) {
        const auto row_label = label + " row=" + std::to_string(row);
        failures += verify_heads(
            row_label + " out",
            std::span<const double>(got_output).subspan(row * value_row_size, value_row_size),
            references[static_cast<std::size_t>(row)].out, test_case.value_heads, 1,
            PrecisionProfile::Recurrent, false);
        const std::size_t begin =
            static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)]) * state_size;
        failures +=
            verify_heads(row_label + " state",
                         doubles(std::vector<float>(got_states.begin() + begin,
                                                    got_states.begin() + begin + state_size)),
                         references[static_cast<std::size_t>(row)].final_state,
                         test_case.value_heads, 1, PrecisionProfile::Recurrent, true);
    }
    for (int slot = 0; slot < slots; ++slot) {
        if (written_slots[static_cast<std::size_t>(slot)]) continue;
        const std::size_t begin = static_cast<std::size_t>(slot) * state_size;
        failures += verify_exact(
            label + " untouched slot " + std::to_string(slot),
            std::vector<float>(got_states.begin() + begin, got_states.begin() + begin + state_size),
            std::vector<float>(initial_states.begin() + begin,
                               initial_states.begin() + begin + state_size));
    }
    failures +=
        verify_exact(label + " source selectors unchanged",
                     from_device_i32(device_source_slots, source_slots.size()), source_slots);
    failures += verify_exact(label + " destination selectors unchanged",
                             from_device_i32(device_destination_slots, destination_slots.size()),
                             destination_slots);
    failures += states.verify_guards((label + " states").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, aggregate, device.q, device.k, device.v,
                                               device.g, device.beta);
    return failures;
}

// gated_delta_net_batch_update_gating against gdn_gating followed by gated_delta_net_batch_update
// (each qualified against its own oracle): out and the written state slots bit-equal, untouched
// slots unchanged, with a and b strided row slices of one [2 Hv, B] control projection. Hv = 48,
// gdn_gating's geometry; the inputs span softplus's linear branch (a + dt_bias > 20).
int batch_update_gating_case(int batch, std::uint32_t seed) {
    constexpr int qk_heads = 16, value_heads = 48;
    const int slots    = 2 * batch + 1; // sources and destinations disjoint, one slot untouched
    const float scale  = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    std::vector<float> q(static_cast<std::size_t>(kStateDim) * qk_heads * batch);
    std::vector<float> k(q.size()), v(static_cast<std::size_t>(kStateDim) * value_heads * batch);
    std::vector<float> control(static_cast<std::size_t>(2 * value_heads) * batch), a_log(value_heads),
        dt_bias(value_heads);
    std::vector<float> states(static_cast<std::size_t>(kStateDim) * kStateDim * value_heads * slots);
    std::mt19937 generator(seed);
    fill_uniform(q, generator, -1.0f, 1.0f);
    fill_uniform(k, generator, -1.0f, 1.0f);
    fill_uniform(v, generator, -1.0f, 1.0f);
    fill_uniform(control, generator, -6.0f, 24.0f);
    fill_uniform(a_log, generator, -3.0f, 1.0f);
    fill_uniform(dt_bias, generator, -1.0f, 1.0f);
    fill_uniform(states, generator, -0.5f, 0.5f);
    std::vector<int> source(batch), destination(batch);
    for (int i = 0; i < batch; ++i) {
        source[i]      = i;
        destination[i] = 2 * batch - i;
    }
    DeviceBuffer dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v);
    DeviceBuffer dcontrol = to_device_bf16(control), da_log = to_device_f32(a_log), ddt = to_device_f32(dt_bias);
    DeviceBuffer dsource = to_device_i32(source), ddestination = to_device_i32(destination);
    DeviceBuffer dg(sizeof(float) * value_heads * batch), dbeta(sizeof(float) * value_heads * batch);
    DeviceBuffer split_states = to_device_f32(states), fused_states = to_device_f32(states);
    DeviceBuffer split_out(sizeof(std::uint16_t) * v.size()), fused_out(sizeof(std::uint16_t) * v.size());

    const Tensor tq(dq.p, DType::BF16, {kStateDim, qk_heads, 1, batch});
    const Tensor tk(dk.p, DType::BF16, {kStateDim, qk_heads, 1, batch});
    const Tensor tv(dv.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    const Tensor ab(dcontrol.p, DType::BF16, {2 * value_heads, batch});
    const Tensor ta = ab.slice(0, 0, value_heads), tb = ab.slice(0, value_heads, value_heads);
    const Tensor ta_log(da_log.p, DType::FP32, {value_heads}), tdt(ddt.p, DType::FP32, {value_heads});
    Tensor tg(dg.p, DType::FP32, {value_heads, batch}), tbeta(dbeta.p, DType::FP32, {value_heads, batch});
    const Tensor tsource(dsource.p, DType::I32, {batch}), tdestination(ddestination.p, DType::I32, {batch});
    Tensor split_state_tensor(split_states.p, DType::FP32, {kStateDim, kStateDim, value_heads, slots});
    Tensor fused_state_tensor(fused_states.p, DType::FP32, {kStateDim, kStateDim, value_heads, slots});
    Tensor split_out_tensor(split_out.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    Tensor fused_out_tensor(fused_out.p, DType::BF16, {kStateDim, value_heads, 1, batch});

    ops::gdn_gating(ta, tb, ta_log, tdt, tg, tbeta, nullptr);
    ops::gated_delta_net_batch_update(tq, tk, tv, tg.view({value_heads, 1, batch}), tbeta.view({value_heads, 1, batch}),
                                      scale, true, split_state_tensor, tsource, tdestination, split_out_tensor,
                                      nullptr);
    ops::gated_delta_net_batch_update_gating(tq, tk, tv, ta, tb, ta_log, tdt, scale, true, fused_state_tensor,
                                             tsource, tdestination, fused_out_tensor, nullptr);
    cuda_synchronize();
    const bool same_out = from_device<std::uint16_t>(split_out, v.size()) == from_device<std::uint16_t>(fused_out, v.size());
    const bool same_states =
        from_device<float>(split_states, states.size()) == from_device<float>(fused_states, states.size());
    std::cout << "batch update gating B=" << batch << ": out " << (same_out ? "bit-equal" : "DIFFERS")
              << ", states " << (same_states ? "bit-equal" : "DIFFER") << " to gdn_gating + batch update\n";
    // GdnHeadNorm: the same call with the gated norm in it gives gated_rmsnorm's bits and leaves its arrivals at zero.
    std::vector<float> weights(kStateDim), z(v.size());
    fill_uniform(weights, generator, 0.2f, 1.8f);
    fill_uniform(z, generator, -6.0f, 6.0f);
    DeviceContext device;
    DeviceBuffer dweights = to_device_bf16(weights), dz = to_device_bf16(z), joined_states = to_device_f32(states);
    DeviceBuffer want(sizeof(std::uint16_t) * v.size()), normed(sizeof(std::uint16_t) * v.size()), joined_out(sizeof(std::uint16_t) * v.size());
    DeviceBuffer arrivals(sizeof(std::int32_t) * value_heads * batch);
    arrivals.fill(0);
    const std::vector<std::int32_t> none(static_cast<std::size_t>(value_heads) * batch, 0);
    const Tensor tw(dweights.p, DType::BF16, {kStateDim}), tz(dz.p, DType::BF16, {kStateDim, value_heads * batch});
    Tensor twant(want.p, DType::BF16, {kStateDim, value_heads * batch});
    ops::gated_rmsnorm(Tensor(split_out.p, DType::BF16, {kStateDim, value_heads * batch}), tw, tz, ops::RmsGate::Silu, 1e-6f, twant,
                       device.execution_view().on_stream(nullptr));
    const ops::GdnHeadNorm norm{tw, tz, Tensor(normed.p, DType::BF16, {kStateDim, value_heads * batch}),
                                Tensor(arrivals.p, DType::I32, {value_heads, batch}), ops::RmsGate::Silu, 1e-6f};
    Tensor joined_state_tensor(joined_states.p, DType::FP32, {kStateDim, kStateDim, value_heads, slots});
    Tensor joined_out_tensor(joined_out.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    ops::gated_delta_net_batch_update_gating(tq, tk, tv, ta, tb, ta_log, tdt, scale, true, joined_state_tensor, tsource, tdestination,
                                             joined_out_tensor, nullptr, &norm);
    cuda_synchronize();
    const bool same_norm = from_device<std::uint16_t>(normed, v.size()) == from_device<std::uint16_t>(want, v.size()) &&
                           from_device<std::uint16_t>(joined_out, v.size()) == from_device<std::uint16_t>(split_out, v.size()) &&
                           from_device<float>(joined_states, states.size()) == from_device<float>(split_states, states.size()) &&
                           from_device<std::int32_t>(arrivals, none.size()) == none;
    std::cout << "batch update gating with the head norm B=" << batch << ": " << (same_norm ? "bit-equal" : "DIFFERS")
              << " to batch update + gated_rmsnorm\n";
    return same_out && same_states && same_norm ? 0 : 1;
}

// fp16-gdn-state: the state stored as FP16. From an initial state that FP16 represents exactly, every form
// runs the FP32-state call's arithmetic on the same FP32 master state and rounds only the state it
// publishes, so its outputs are bit-identical to the FP32-state call's (qualified against the FP64 oracle
// above) and its state is that call's state rounded once to nearest FP16 (saturating). In place and
// distinct states.
int fp16_state_case(const Case& test_case, std::uint32_t seed, InputPattern pattern = InputPattern::Ordinary,
                    ops::GdnChunkArithmetic arithmetic = ops::GdnChunkArithmetic::Compensated) {
    gdn_ref::Inputs in = make_inputs(test_case, seed, pattern);
    round_to_fp16(in.state);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    DeviceBuffer fp32_in = to_device_f32(in.state), fp16_in = to_device(fp16_saturated_bits(in.state));
    DeviceBuffer fp16_inplace = to_device(fp16_saturated_bits(in.state));
    DeviceBuffer fp32_out(in.state.size() * sizeof(float)), fp16_out(in.state.size() * sizeof(std::uint16_t));
    DeviceBuffer out_fp32(in.v.size() * sizeof(std::uint16_t)), out_fp16(in.v.size() * sizeof(std::uint16_t));
    DeviceBuffer out_inplace(in.v.size() * sizeof(std::uint16_t));
    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    const auto state = [&](void* data, DType dtype) {
        return Tensor(data, dtype, {kStateDim, kStateDim, test_case.value_heads});
    };
    const auto output = [&](DeviceBuffer& buffer) {
        return Tensor(buffer.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    };
    const auto workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.tokens, test_case.tokens);
    DeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    const bool normalize = test_case.normalize_qk;
    Tensor fp32_state_in = state(fp32_in.p, DType::FP32), fp32_state_out = state(fp32_out.p, DType::FP32);
    Tensor fp16_state_in = state(fp16_in.p, DType::FP16), fp16_state_out = state(fp16_out.p, DType::FP16);
    Tensor fp16_state_inplace = state(fp16_inplace.p, DType::FP16);
    Tensor fp32_output = output(out_fp32), fp16_output = output(out_fp16), inplace_output = output(out_inplace);
    ops::gated_delta_net(q, k, v, g, beta, scale, normalize, workspace, fp32_state_in, fp32_state_out, fp32_output,
                         execution(), arithmetic);
    ops::gated_delta_net(q, k, v, g, beta, scale, normalize, workspace, fp16_state_in, fp16_state_out, fp16_output,
                         execution(), arithmetic);
    ops::gated_delta_net(q, k, v, g, beta, scale, normalize, workspace, fp16_state_inplace, inplace_output, execution(),
                         arithmetic);
    cuda_synchronize();
    const std::string label = std::string(test_case.name) + " fp16 state H=" + std::to_string(test_case.qk_heads) + "/" +
                              std::to_string(test_case.value_heads) + " T=" + std::to_string(test_case.tokens) +
                              (arithmetic == ops::GdnChunkArithmetic::Fp16Accumulate ? " fp16acc" : "");
    std::cout << "GDN_CASE " << label << std::endl;
    const std::vector<std::uint16_t> reference_out = from_device<std::uint16_t>(out_fp32, in.v.size());
    const std::vector<std::uint16_t> rounded_state =
        fp16_saturated_bits(from_device<float>(fp32_out, in.state.size()));
    int failures = 0;
    failures += verify_exact(label + " out", from_device<std::uint16_t>(out_fp16, in.v.size()), reference_out);
    failures += verify_exact(label + " in-place out", from_device<std::uint16_t>(out_inplace, in.v.size()), reference_out);
    failures += verify_exact(label + " state", from_device<std::uint16_t>(fp16_out, in.state.size()), rounded_state);
    failures += verify_exact(label + " in-place state", from_device<std::uint16_t>(fp16_inplace, in.state.size()),
                             rounded_state);
    failures += verify_exact(label + " source state unchanged", from_device<std::uint16_t>(fp16_in, in.state.size()),
                             fp16_saturated_bits(in.state));
    return failures;
}

// The decode update with an FP16 state pool: each written slot is the FP32 pool's state rounded once, the
// outputs and untouched slots bit-equal, for in-place and forked destinations.
int fp16_batch_update_case(const std::vector<int>& source, const std::vector<int>& destination, int slots,
                           std::uint32_t seed) {
    constexpr int qk_heads = 16, value_heads = 48;
    const int batch   = static_cast<int>(source.size());
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    std::vector<float> q(static_cast<std::size_t>(kStateDim) * qk_heads * batch), k(q.size());
    std::vector<float> v(static_cast<std::size_t>(kStateDim) * value_heads * batch);
    std::vector<float> gate(static_cast<std::size_t>(value_heads) * batch), beta_values(gate.size());
    std::vector<float> states(static_cast<std::size_t>(kStateDim) * kStateDim * value_heads * slots);
    std::mt19937 generator(seed);
    fill_uniform(q, generator, -1.0f, 1.0f);
    fill_uniform(k, generator, -1.0f, 1.0f);
    fill_uniform(v, generator, -0.5f, 0.5f);
    fill_uniform(gate, generator, -0.10f, -0.005f);
    fill_uniform(beta_values, generator, 0.05f, 0.95f);
    fill_uniform(states, generator, -0.5f, 0.5f);
    round_to_fp16(states);
    DeviceBuffer dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v);
    DeviceBuffer dg = to_device_f32(gate), dbeta = to_device_f32(beta_values);
    DeviceBuffer dsource = to_device_i32(source), ddestination = to_device_i32(destination);
    DeviceBuffer fp32_states = to_device_f32(states), fp16_states = to_device(fp16_saturated_bits(states));
    DeviceBuffer fp32_out(sizeof(std::uint16_t) * v.size()), fp16_out(sizeof(std::uint16_t) * v.size());
    const Tensor tq(dq.p, DType::BF16, {kStateDim, qk_heads, 1, batch});
    const Tensor tk(dk.p, DType::BF16, {kStateDim, qk_heads, 1, batch});
    const Tensor tv(dv.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    const Tensor tg(dg.p, DType::FP32, {value_heads, 1, batch}), tbeta(dbeta.p, DType::FP32, {value_heads, 1, batch});
    const Tensor tsource(dsource.p, DType::I32, {batch}), tdestination(ddestination.p, DType::I32, {batch});
    Tensor fp32_pool(fp32_states.p, DType::FP32, {kStateDim, kStateDim, value_heads, slots});
    Tensor fp16_pool(fp16_states.p, DType::FP16, {kStateDim, kStateDim, value_heads, slots});
    Tensor fp32_output(fp32_out.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    Tensor fp16_output(fp16_out.p, DType::BF16, {kStateDim, value_heads, 1, batch});
    ops::gated_delta_net_batch_update(tq, tk, tv, tg, tbeta, scale, true, fp32_pool, tsource, tdestination,
                                      fp32_output, nullptr);
    ops::gated_delta_net_batch_update(tq, tk, tv, tg, tbeta, scale, true, fp16_pool, tsource, tdestination,
                                      fp16_output, nullptr);
    cuda_synchronize();
    const std::string label = "fp16 state batch update B=" + std::to_string(batch);
    int failures = verify_exact(label + " out", from_device<std::uint16_t>(fp16_out, v.size()),
                                from_device<std::uint16_t>(fp32_out, v.size()));
    // Written slots hold the FP32 pool's state rounded once; untouched ones their FP16 initial state, which
    // the FP32 pool holds exactly.
    failures += verify_exact(label + " pool", from_device<std::uint16_t>(fp16_states, states.size()),
                             fp16_saturated_bits(from_device<float>(fp32_states, states.size())));
    return failures;
}

int contract_rejection_cases() {
    DeviceBuffer q_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer k_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer v_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer g_buffer(8 * sizeof(float));
    DeviceBuffer beta_buffer(8 * sizeof(float));
    DeviceBuffer state_buffer(kStateDim * kStateDim * 8 * sizeof(float));
    DeviceBuffer out_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    WorkspaceArena workspace(256);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));

    auto is_rejected = [&](int activation_dim, int state_dim, int qk_heads, int value_heads) {
        Tensor q(q_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor k(k_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor v(v_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        Tensor g(g_buffer.p, DType::FP32, {value_heads, 1});
        Tensor beta(beta_buffer.p, DType::FP32, {value_heads, 1});
        Tensor state(state_buffer.p, DType::FP32, {state_dim, state_dim, value_heads});
        Tensor out(out_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        try {
            ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state, out, execution());
        } catch (const std::invalid_argument&) { return true; }
        cuda_synchronize();
        return false;
    };

    int failures = 0;
    if (!is_rejected(64, kStateDim, 4, 8)) {
        std::cerr << "gated_delta_net accepted Q/K/V head dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, 64, 4, 8)) {
        std::cerr << "gated_delta_net accepted state dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, kStateDim, 4, 6)) {
        std::cerr << "gated_delta_net accepted a non-divisible head map\n";
        ++failures;
    }
    return failures;
}

// The call that clears the chunked kernel's flags and its work counter is lost, which only a later wait reports (IC-D384). Whatever stands
// there then, the kernel ends within seconds, keeps to its arrays, and marks a chunk that never came with NaN; the next call is right again.
int run_lost_clearing() {
    const Case test_case{"lost clearing", 16, 48, 2048, true};
    const gdn_ref::Inputs in = make_inputs(test_case, 92048U, InputPattern::Ordinary);
    DeviceInputs device(in);
    GuardedDeviceBuffer state(in.state.size() * sizeof(float)), out(in.v.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer scratch(ops::gated_delta_net_workspace_capacity_bytes(16, 48, 1, test_case.tokens));
    Tensor q(device.q.p, DType::BF16, {kStateDim, 16, test_case.tokens}), k(device.k.p, DType::BF16, {kStateDim, 16, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, 48, test_case.tokens}), g(device.g.p, DType::FP32, {48, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {48, test_case.tokens}), output(out.data(), DType::BF16, {kStateDim, 48, test_case.tokens});
    Tensor recurrent(state.data(), DType::FP32, {kStateDim, kStateDim, 48});
    constexpr int kCounterAlone = -1;
    std::vector<std::uint8_t> flags_clear(scratch.bytes()); // the first chunks' flags are clear, the counter near the end is not
    std::fill(flags_clear.end() - 4096, flags_clear.end(), std::uint8_t{0x7f}); // past every item, so no block prepares a chunk
    const auto call = [&](int left) { // `left`: what stands in the workspace before
        state.copy_from_host(in.state.data(), state.bytes());
        if (left == kCounterAlone) {
            scratch.copy_from_host(flags_clear.data(), flags_clear.size());
        } else {
            scratch.fill(left);
        }
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        ops::gated_delta_net(q, k, v, g, beta, 1.0F / std::sqrt(static_cast<float>(kStateDim)), true, workspace, recurrent, output, execution());
    };
    call(0xff);
    cuda_synchronize();
    const auto want = from_device<std::uint16_t>(out.data(), in.v.size());
    int failures    = 0;
    for (const int left : {kCounterAlone, 0x01, 0x7f, 0xff}) {
        testing::arm_memory_exhausted_here(1, testing::MemoryFault::FillAtWait);
        const auto begin = std::chrono::steady_clock::now();
        bool reported    = false;
        call(left);
        try {
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        } catch (const DeviceMemoryExhausted&) { reported = true; }
        testing::disarm_memory_exhausted_everywhere();
        cuda_synchronize(); // the kernel itself
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const auto got       = from_device<std::uint16_t>(out.data(), in.v.size());
        const bool marked    = std::ranges::any_of(got, [](std::uint16_t x) { return (x & 0x7fffU) > 0x7f80U; });
        call(left);
        cuda_synchronize();
        const bool right = from_device<std::uint16_t>(out.data(), in.v.size()) == want;
        const bool ok    = reported && seconds < 10.0 && (left != kCounterAlone || marked) && right;
        std::cout << "GDN_LOST_CLEARING left " << left << ": " << (reported ? "reported" : "NOT REPORTED") << ", ended after " << seconds << " s, "
                  << (marked ? "marked" : "not marked") << ", the next call " << (right ? "right" : "WRONG") << std::endl;
        failures += ok ? 0 : 1;
    }
    failures += state.verify_guards("lost clearing state") + out.verify_guards("lost clearing output") + scratch.verify_guards("lost clearing workspace");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gated_delta_net) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;

    const std::size_t interval = ops::gated_delta_net_workspace_capacity_bytes(16, 48, 15, 17);
    const std::size_t witness  = ops::gated_delta_net_workspace_capacity_bytes(16, 48, 17, 17);
    if (interval != witness) {
        std::cerr << "gated_delta_net interval capacity missed the chunk boundary\n";
        ++failures;
    }
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(16, 48, 0, 65);
        std::cerr << "gated_delta_net accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(4, 6, 1, 65);
        std::cerr << "gated_delta_net workspace accepted a non-divisible head map\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += contract_rejection_cases();
    for (const int batch : {1, 3, 8}) { failures += batch_update_gating_case(batch, 31000U + batch); }

    failures += run_lost_clearing();
    failures += run_case({"27b recurrent", 16, 48, 1, true}, 12001U, InputPattern::Ordinary, true);
    failures += run_case({"27b recurrent", 16, 48, 7, false}, 12007U);
    failures += run_case({"35b recurrent", 16, 32, 15, true}, 12015U);

    struct Geometry {
        const char* name;
        int qk_heads, value_heads, tokens;
    };

    for (const auto geometry :
         {Geometry{"qwen-27b", 16, 48, 1025}, Geometry{"qwen-35b-a3b", 16, 32, 1025},
          Geometry{"kimi-k3", 96, 96, 1025}, Geometry{"glm5.3-flash", 64, 64, 1025},
          Geometry{"single-head", 1, 1, 65}, Geometry{"shared-qk", 1, 3, 65},
          Geometry{"generic-grouped-map", 5, 15, 65}}) {
        for (bool normalize : {false, true}) {
            failures += run_case({geometry.name, geometry.qk_heads, geometry.value_heads,
                                  geometry.tokens, normalize},
                                 16180U + geometry.value_heads, InputPattern::Ordinary, !normalize);
        }
    }
    for (int tokens : {15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 4095, 4096}) {
        failures += run_case({"prefill boundary", 1, 3, tokens, true}, 90000U + tokens,
                             InputPattern::Ordinary, tokens % 2 != 0);
    }
    for (int tokens : {15, 16, 17}) {
        failures += run_case({"raw prefill boundary", 5, 15, tokens, false}, 91000U + tokens);
    }

    struct Stress {
        const char* name;
        InputPattern pattern;
        int tokens;
        std::uint32_t seed;
    };

    // Retain the previously observed error cases, including long weak/zero decay. The limits
    // above are fixed before qualification, shared by every geometry and every input pattern.
    for (const auto stress :
         {Stress{"weak decay", InputPattern::WeakDecay, 16385, 332211U},
          Stress{"zero decay", InputPattern::ZeroDecay, 16385, 332212U},
          Stress{"small beta", InputPattern::SmallBeta, 16385, 332213U},
          Stress{"strong decay", InputPattern::StrongDecay, 16385, 332214U},
          Stress{"near collinear", InputPattern::NearCollinear, 4097, 332215U}}) {
        failures += run_case({stress.name, 1, 3, stress.tokens, true}, stress.seed, stress.pattern);
    }
    for (const auto stress : {Stress{"raw weak decay", InputPattern::WeakDecay, 16385, 332211U},
                              Stress{"raw zero decay", InputPattern::ZeroDecay, 16385, 332212U}}) {
        failures +=
            run_case({stress.name, 1, 3, stress.tokens, false}, stress.seed, stress.pattern, true);
    }
    failures += run_case({"35b zero decay", 16, 32, 4097, true}, 16032U, InputPattern::ZeroDecay);
    // 96 value heads (the 122B-A10B's GDN shape) need more 64-column stripes than the fused kernel can keep
    // resident with a prepare CTA, so prepare and the recurrence run as two kernels (launch_chunked).
    failures += run_case({"two-kernel route", 16, 96, 257, true}, 16096U);
    failures += run_case({"raw two-kernel route", 16, 96, 257, false}, 16097U);
    failures +=
        run_case({"35b weak decay", 16, 32, 4097, true}, 16032U, InputPattern::WeakDecay, true);
    failures += run_case({"27b strong tail", 16, 48, 65, true}, 12065U, InputPattern::StrongDecay);
    // The first checkpoint is the aligned T=64 prefix of the identical T=65 stress input.
    failures += run_case({"27b strong continuation", 16, 48, 65, true}, 12065U,
                         InputPattern::StrongDecay, true, {64, 1});

    failures += run_case({"27b prefill continuation", 16, 48, 2049, true}, 14249U,
                         InputPattern::ZeroState, false, {1024, 1024, 1});
    failures += run_case({"weak prefill continuation", 1, 3, 4097, true}, 14297U,
                         InputPattern::WeakDecay, true, {1024, 1024, 1024, 1024, 1});
    failures += run_case({"raw uneven continuation", 5, 15, 1025, false}, 14125U,
                         InputPattern::ZeroDecay, false, {15, 17, 992, 1});
    for (int tokens : {15, 16, 19}) {
        const Case reset{"finite reset and following decay", 1, 3, tokens, true};
        failures += run_case(reset, 13417U, InputPattern::Reset);
        if (tokens >= 16) { failures += fp16_accumulate_case(reset, 13417U, InputPattern::Reset); }
    }
    failures += run_case({"near-zero normalization", 1, 3, 17, true, true}, 14017U);
    // Rows of tiny norm without normalization: the packet's power-of-two row scale and its reciprocal factor.
    failures += run_case({"near-zero raw rows", 1, 3, 257, false, true}, 14018U);
    for (bool normalize : {false, true}) {
        // State and values in the thousands: the FP16 pairs' high halves well inside FP16's range, their scaled
        // remainders near the top of it.
        failures += run_case({"large state", 1, 3, 4097, normalize}, 14777U, InputPattern::LargeState, true);
    }
    for (bool normalize : {false, true}) {
        failures += run_case({"zero query", 1, 3, 17, normalize}, 14317U, InputPattern::ZeroQuery);
        failures +=
            run_case({"zero signal", 1, 3, 17, normalize}, 14417U, InputPattern::ZeroSignal, true);
        failures += run_case({"zero beta", 1, 3, 17, normalize}, 14517U, InputPattern::ZeroBeta);
        failures +=
            run_case({"unit beta", 1, 3, 257, normalize}, 14657U, InputPattern::UnitBeta, true);
    }

    // The production decode path updates selected state-pool slots in place at width one.
    failures += batch_update_case({"27b selected-slot fused-qk-norm", 16, 48, 1, true}, {7}, {7}, 8,
                                  12101u);
    failures += batch_update_case({"35b selected-slot near-zero", 16, 32, 1, true, true}, {6}, {6},
                                  8, 12201u);
    failures += batch_update_case({"35b ordinary", 16, 32, 1, true}, {8, 9, 10, 11, 12, 13, 14, 15},
                                  {8, 9, 10, 11, 12, 13, 14, 15}, 16, 13001u);
    failures += batch_update_case({"35b mixed fork destinations", 16, 32, 1, true}, {0, 2, 4, 6},
                                  {1, 3, 5, 7}, 8, 13101u);

    // FP16 accumulation (gdn-f16-accumulate) on every value tile (64, 32, 16 and 8 columns on 170
    // SMs), at the chunked route's boundaries and on the stress inputs.
    for (const auto geometry :
         {Geometry{"qwen-27b", 16, 48, 1025}, Geometry{"qwen-35b-a3b", 16, 32, 1025},
          Geometry{"generic-grouped-map", 5, 15, 65}, Geometry{"shared-qk", 1, 3, 65}}) {
        failures += fp16_accumulate_case({geometry.name, geometry.qk_heads, geometry.value_heads, geometry.tokens, true},
                                         16180U + geometry.value_heads);
    }
    for (int tokens : {15, 16, 17, 33, 4096}) {
        failures += fp16_accumulate_case({"fp16acc prefill boundary", 1, 3, tokens, true}, 90000U + tokens);
    }
    for (const auto stress : {Stress{"weak decay", InputPattern::WeakDecay, 16385, 332211U},
                              Stress{"zero decay", InputPattern::ZeroDecay, 16385, 332212U},
                              Stress{"small beta", InputPattern::SmallBeta, 16385, 332213U},
                              Stress{"strong decay", InputPattern::StrongDecay, 16385, 332214U},
                              Stress{"near collinear", InputPattern::NearCollinear, 4097, 332215U}}) {
        failures += fp16_accumulate_case({stress.name, 1, 3, stress.tokens, true}, stress.seed, stress.pattern);
    }
    failures += fp16_accumulate_case({"27b weak decay", 16, 48, 2049, true}, 16048U, InputPattern::WeakDecay);
    failures += fp16_accumulate_case({"near-zero normalization", 1, 3, 17, true, true}, 14017U);
    failures += fp16_accumulate_case({"zero query", 1, 3, 17, true}, 14317U, InputPattern::ZeroQuery);
    failures += fp16_accumulate_case({"zero signal", 1, 3, 17, true}, 14417U, InputPattern::ZeroSignal);
    failures += fp16_accumulate_case({"zero beta", 1, 3, 17, true}, 14517U, InputPattern::ZeroBeta);
    failures += fp16_accumulate_case({"unit beta", 1, 3, 257, true}, 14657U, InputPattern::UnitBeta);

    // Call cuts on the prefill chunk grid (multiples of 64) leave both chunked arithmetics' bits unchanged
    // (split_bits_case): the Flash-Next and 27B geometries, cuts at 512-multiples and at 64-multiples off them (one
    // chunk in, and three cuts of which the last leaves one chunk and one token).
    for (const auto arithmetic : {ops::GdnChunkArithmetic::Compensated, ops::GdnChunkArithmetic::Fp16Accumulate}) {
        for (const auto geometry : {Geometry{"flash-next", 16, 32, 2049}, Geometry{"qwen-27b", 16, 48, 2049}}) {
            const Case split_case{geometry.name, geometry.qk_heads, geometry.value_heads, geometry.tokens, true};
            for (const auto& cuts : {std::vector<int>{1024}, std::vector<int>{512, 1536}, std::vector<int>{64},
                                     std::vector<int>{192, 1088, 1984}}) {
                if (split_bits_case(split_case, cuts, 93000U + geometry.value_heads, arithmetic) != 0) {
                    std::cerr << "GDN split " << geometry.name << ": call cuts on the chunk grid changed the bits\n";
                    ++failures;
                }
            }
        }
    }

    // fp16-gdn-state on the recurrent route (T < 16), across the chunked boundary and on the 27B, 35B and
    // 122B geometries, with both chunk arithmetics, and through the decode update.
    for (int tokens : {1, 7, 15, 16, 17, 1025}) {
        failures += fp16_state_case({"fp16 state", 16, 48, tokens, true}, 92000U + tokens);
    }
    failures += fp16_state_case({"fp16 state 35b", 16, 32, 1025, true}, 92100U);
    failures += fp16_state_case({"fp16 state 122b", 16, 64, 1025, true}, 92200U);
    failures += fp16_state_case({"fp16 state raw", 5, 15, 65, false}, 92300U);
    failures += fp16_state_case({"fp16 state fp16acc", 16, 48, 1025, true}, 92400U, InputPattern::Ordinary,
                                ops::GdnChunkArithmetic::Fp16Accumulate);
    failures += fp16_state_case({"fp16 state weak decay", 1, 3, 4097, true}, 92500U, InputPattern::WeakDecay);
    failures += fp16_batch_update_case({7}, {7}, 8, 92600U);
    failures += fp16_batch_update_case({0, 2, 4, 6}, {1, 3, 5, 7}, 9, 92700U);

    print_summaries();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_net correctness\n";
    return failures == 0 ? 0 : 1;
}
