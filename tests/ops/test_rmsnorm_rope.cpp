#include "infernix/ops/rmsnorm_rope.h"
#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

// The rotation Op sizes its launch from the device's SM count.
DeviceExecutionView execution_on(cudaStream_t stream) {
    static const std::int32_t multiprocessors = [] {
        int device = 0;
        int count  = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) !=
                cudaSuccess) {
            throw std::runtime_error("cannot query the device's multiprocessor count");
        }
        return static_cast<std::int32_t>(count);
    }();
    return {stream, multiprocessors};
}


constexpr int kHeadDim         = 128;
constexpr int kQueryHeads      = 32;
constexpr int kKeyHeads        = 8;
// The pair form's head profile under test: the DFlash drafters' 32/8, Mistral 5 Nano's 24/8, or
// Qwen4-35B-A3B's DFlash2 drafter's 16/2.
int g_pair_q = kQueryHeads, g_pair_k = kKeyHeads;
constexpr double kEpsilon      = 1.0e-6;
// The prepared pair form's epsilon (Muse Glimmer 1.5's drafter: 1e-5) and the pair cases' input half range.
double g_epsilon               = kEpsilon;
float g_range                  = 4.0F;
constexpr double kTheta        = 1.0e7;
// The prepared (PreparedRope) forms' theta: kTheta, or Qwen3.8-Flash-Next's DFlash2 1e4.
double g_theta = kTheta;
constexpr double kRelativeL2   = 1.85e-3;
constexpr double kPairRelative = 6.9e-3;

// Text profile: wider head, narrower rotation, out of place.
constexpr int kTextHeadDim   = 256;
constexpr int kTextRotaryDim = 64;
// The text profile normalizes over twice as many channels, so its FP32 reduction sits further
// from the FP64 oracle than the D128 profile does. Both limits are the measured worst case over
// the cases below with margin (relative L2 1.99e-3, pair ratio 1.17e-2). They are properties of
// this route rather than of the fusion: the fused result is bit-identical to
// rmsnorm -> rmsnorm -> rope, which the same limits therefore have to admit, and the test checks
// that equality separately.
constexpr double kTextRelativeL2   = 2.5e-3;
constexpr double kTextPairRelative = 1.4e-2;

struct OracleResult {
    std::vector<double> output;
    std::vector<double> pair_scale;
};

std::size_t dense_index(int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * heads + head) * kHeadDim + dim;
}

std::vector<float> make_bf16_values(std::size_t count, std::uint32_t seed, float low, float high) {
    std::vector<float> values(count);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = bf16_to_f32(f32_to_bf16(distribution(generator))); }
    return values;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return f32_to_bf16(value); });
    return bits;
}

std::vector<std::int32_t> make_positions(int tokens, int first_position) {
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int token = 0; token < tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = first_position + token;
    }
    return positions;
}

// Independent FP64 oracle for the complete public formula. It does not call either standalone Op
// or reproduce the production warp reduction, coefficient table, or range reduction.
OracleResult fused_oracle(const std::vector<float>& input, const std::vector<float>& weight,
                          const std::vector<std::int32_t>& positions, int heads,
                          const ops::RopeScaling& scaling = {}) {
    const int tokens = static_cast<int>(positions.size());
    OracleResult result{
        .output     = std::vector<double>(input.size()),
        .pair_scale = std::vector<double>(input.size()),
    };
    std::vector<double> normalized(kHeadDim);
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            double sum_squares = 0.0;
            for (int dim = 0; dim < kHeadDim; ++dim) {
                const double value = input[dense_index(heads, token, head, dim)];
                sum_squares += value * value;
            }
            const double inverse =
                1.0 / std::sqrt(sum_squares / static_cast<double>(kHeadDim) + g_epsilon);
            for (int dim = 0; dim < kHeadDim; ++dim) {
                normalized[static_cast<std::size_t>(dim)] =
                    static_cast<double>(input[dense_index(heads, token, head, dim)]) * inverse *
                    static_cast<double>(weight[static_cast<std::size_t>(dim)]);
            }
            for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                const double exponent = -2.0 * static_cast<double>(pair) / kHeadDim;
                double frequency = std::pow(g_theta, exponent);
                double attention = 1.0;
                if (scaling.factor != 1.0F) {
                    const double pi = std::acos(-1.0);
                    const double low = std::max(0.0, std::floor(64.0 *
                        std::log(scaling.original_max_positions / (64.0 * pi)) / std::log(g_theta)));
                    double high = std::min(127.0, std::ceil(64.0 *
                        std::log(scaling.original_max_positions / (2.0 * pi)) / std::log(g_theta)));
                    if (low == high) { high += 0.001; }
                    const double ramp = std::clamp((pair - low) / (high - low), 0.0, 1.0);
                    frequency = (1.0 - ramp) * frequency + ramp * frequency / scaling.factor;
                    attention = 1.0 + 0.1 * std::log(static_cast<double>(scaling.factor));
                }
                const double phase = positions[static_cast<std::size_t>(token)] * frequency;
                const double cosine = attention * std::cos(phase);
                const double sine   = attention * std::sin(phase);
                const double first  = normalized[static_cast<std::size_t>(pair)];
                const double second = normalized[static_cast<std::size_t>(pair + kHeadDim / 2)];
                const double scale  = std::hypot(first, second);
                const std::size_t first_index = dense_index(heads, token, head, pair);
                const std::size_t second_index =
                    dense_index(heads, token, head, pair + kHeadDim / 2);
                result.output[first_index]      = first * cosine - second * sine;
                result.output[second_index]     = second * cosine + first * sine;
                result.pair_scale[first_index]  = scale;
                result.pair_scale[second_index] = scale;
            }
        }
    }
    return result;
}

int verify_profile(const std::string& label, const std::vector<double>& got,
                   const OracleResult& expected, double pair_relative = kPairRelative,
                   double relative_l2_limit = kRelativeL2) {
    if (got.size() != expected.output.size() || got.size() != expected.pair_scale.size()) {
        std::cerr << label << ": result size mismatch\n";
        return 1;
    }
    double error_square_sum     = 0.0;
    double reference_square_sum = 0.0;
    double maximum_ratio        = 0.0;
    int violations              = 0;
    for (std::size_t index = 0; index < got.size(); ++index) {
        if (!std::isfinite(got[index]) || !std::isfinite(expected.output[index])) {
            std::cerr << label << ": non-finite value at index " << index << '\n';
            return 1;
        }
        const double error = std::abs(got[index] - expected.output[index]);
        const double scale = expected.pair_scale[index];
        const double limit = pair_relative * scale;
        const double ratio = limit == 0.0
                                 ? (error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                                 : error / limit;
        maximum_ratio      = std::max(maximum_ratio, ratio);
        if (error > limit) {
            ++violations;
            if (violations == 1) {
                std::cerr << label << ": pair-scaled mismatch at index " << index
                          << " error=" << error << " scale=" << scale << '\n';
            }
        }
        error_square_sum += error * error;
        reference_square_sum += expected.output[index] * expected.output[index];
    }
    const double relative_l2 = std::sqrt(error_square_sum / reference_square_sum);
    if (relative_l2 > relative_l2_limit) {
        std::cerr << label << ": relative L2=" << relative_l2 << " exceeds " << relative_l2_limit
                  << '\n';
        ++violations;
    }
    if (error_stats_enabled()) {
        std::cout << "OP_ERROR_STATS kind=rmsnorm_rope count=" << got.size()
                  << " relative_l2=" << relative_l2 << " max_pair_limit_ratio=" << maximum_ratio
                  << " case=" << label << '\n';
    }
    if (violations != 0) {
        std::cerr << label << ": " << violations << " numerical violations\n";
        return 1;
    }
    return 0;
}

template <class Launch, class Reset>
void execute(Launch launch, Reset reset, bool graph) {
    if (!graph) {
        launch(nullptr);
        cuda_synchronize();
        return;
    }
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { launch(stream); });
        executable.instantiate(definition);
        for (int i = 0; i < 2; ++i) {
            reset(stream);
            executable.launch(stream);
            cuda_check(cudaStreamSynchronize(stream), "graph replay synchronize");
        }
    }
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
}

int run_pair_case(int width, int batch, int first_position, std::uint32_t seed,
                  bool graph = false, const ops::RopeScaling& scaling = {}, bool scaled_api = false) {
    const int tokens              = width * batch;
    const std::size_t q_count     = static_cast<std::size_t>(kHeadDim) * g_pair_q * tokens;
    const std::size_t k_count     = static_cast<std::size_t>(kHeadDim) * g_pair_k * tokens;
    const auto q                  = make_bf16_values(q_count, seed, -g_range, g_range);
    const auto k                  = make_bf16_values(k_count, seed + 1U, -g_range, g_range);
    const auto q_weight           = make_bf16_values(kHeadDim, seed + 2U, 0.25F, 1.75F);
    const auto k_weight           = make_bf16_values(kHeadDim, seed + 3U, 0.25F, 1.75F);
    const auto positions          = make_positions(tokens, first_position);
    const OracleResult q_expected = fused_oracle(q, q_weight, positions, g_pair_q, scaling);
    const OracleResult k_expected = fused_oracle(k, k_weight, positions, g_pair_k, scaling);
    const auto q_bits             = bf16_bits(q);
    const auto k_bits             = bf16_bits(k);
    const auto q_weight_bits      = bf16_bits(q_weight);
    const auto k_weight_bits      = bf16_bits(k_weight);

    GuardedDeviceBuffer q_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_count * sizeof(std::uint16_t));
    q_device.copy_from_host(q_bits.data(), q_device.bytes());
    k_device.copy_from_host(k_bits.data(), k_device.bytes());
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    Tensor q_tensor(q_device.data(), DType::BF16, {kHeadDim, g_pair_q, width, batch});
    Tensor k_tensor(k_device.data(), DType::BF16, {kHeadDim, g_pair_k, width, batch});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {width, batch});
    const auto prepared = ops::prepare_rope(128, static_cast<float>(g_theta), scaling);
    execute(
        [&](cudaStream_t stream) {
            if (scaled_api) {
                ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, prepared,
                                  q_tensor, k_tensor, stream, static_cast<float>(g_epsilon));
            } else {
                ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_tensor, k_tensor,
                                  stream);
            }
        },
        [&](cudaStream_t stream) {
            cuda_check(cudaMemcpyAsync(q_device.data(), q_bits.data(), q_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset q");
            cuda_check(cudaMemcpyAsync(k_device.data(), k_bits.data(), k_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset k");
        },
        graph);

    const std::string label = "rmsnorm_rope pair W=" + std::to_string(width) +
                              " graph=" + std::to_string(graph) + " B=" + std::to_string(batch) +
                              " P=" + std::to_string(first_position);
    int failures =
        verify_profile(label + " q", from_device_bf16(q_device.data(), q_count), q_expected);
    failures +=
        verify_profile(label + " k", from_device_bf16(k_device.data(), k_count), k_expected);
    if (scaled_api && scaling.factor == 1.0F && g_theta == kTheta && g_epsilon == kEpsilon) {
        const auto prepared_q = from_device<std::uint16_t>(q_device.data(), q_count);
        const auto prepared_k = from_device<std::uint16_t>(k_device.data(), k_count);
        q_device.copy_from_host(q_bits.data(), q_device.bytes());
        k_device.copy_from_host(k_bits.data(), k_device.bytes());
        ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_tensor, k_tensor, nullptr);
        cuda_synchronize();
        failures += verify_exact("prepared fused factor1 q identity",
                                 from_device<std::uint16_t>(q_device.data(), q_count), prepared_q);
        failures += verify_exact("prepared fused factor1 k identity",
                                 from_device<std::uint16_t>(k_device.data(), k_count), prepared_k);
    }
    failures += q_device.verify_guards(label + " q guards");
    failures += k_device.verify_guards(label + " k guards");
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    failures += verify_exact((label + " q weight").c_str(),
                             from_device<std::uint16_t>(q_weight_device, q_weight_bits.size()),
                             q_weight_bits);
    failures += verify_exact((label + " k weight").c_str(),
                             from_device<std::uint16_t>(k_weight_device, k_weight_bits.size()),
                             k_weight_bits);
    return failures;
}

int run_single_case(int tokens, int first_position, std::uint32_t seed, bool graph = false,
                    const ops::RopeScaling& scaling = {}, bool scaled_api = false) {
    const std::size_t count     = static_cast<std::size_t>(kHeadDim) * kKeyHeads * tokens;
    const auto input            = make_bf16_values(count, seed, -4.0F, 4.0F);
    const auto weight           = make_bf16_values(kHeadDim, seed + 1U, 0.25F, 1.75F);
    const auto positions        = make_positions(tokens, first_position);
    const OracleResult expected = fused_oracle(input, weight, positions, kKeyHeads, scaling);
    const auto input_bits       = bf16_bits(input);
    const auto weight_bits      = bf16_bits(weight);

    GuardedDeviceBuffer input_device(count * sizeof(std::uint16_t));
    input_device.copy_from_host(input_bits.data(), input_device.bytes());
    DeviceBuffer weight_device   = to_device(weight_bits);
    DeviceBuffer position_device = to_device(positions);
    Tensor input_tensor(input_device.data(), DType::BF16, {kHeadDim, kKeyHeads, tokens});
    Tensor weight_tensor(weight_device.p, DType::BF16, {kHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    const auto prepared = ops::prepare_rope(128, static_cast<float>(g_theta), scaling);
    execute(
        [&](cudaStream_t stream) {
            if (scaled_api) {
                ops::rmsnorm_rope(position_tensor, weight_tensor, prepared, input_tensor, stream);
            } else {
                ops::rmsnorm_rope(position_tensor, weight_tensor, input_tensor, stream);
            }
        },
        [&](cudaStream_t stream) {
            cuda_check(cudaMemcpyAsync(input_device.data(), input_bits.data(), input_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset K");
        },
        graph);

    const std::string label = "rmsnorm_rope single graph=" + std::to_string(graph) +
                              " T=" + std::to_string(tokens) +
                              " P=" + std::to_string(first_position);
    int failures = verify_profile(label, from_device_bf16(input_device.data(), count), expected);
    if (scaled_api && scaling.factor == 1.0F && g_theta == kTheta) {
        const auto prepared_bits = from_device<std::uint16_t>(input_device.data(), count);
        input_device.copy_from_host(input_bits.data(), input_device.bytes());
        ops::rmsnorm_rope(position_tensor, weight_tensor, input_tensor, nullptr);
        cuda_synchronize();
        failures += verify_exact("prepared fused factor1 single identity",
                                 from_device<std::uint16_t>(input_device.data(), count), prepared_bits);
    }
    failures += input_device.verify_guards(label + " guards");
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    failures +=
        verify_exact((label + " weight").c_str(),
                     from_device<std::uint16_t>(weight_device, weight_bits.size()), weight_bits);
    return failures;
}

std::size_t text_index(int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * heads + head) * kTextHeadDim + dim;
}

// Independent FP64 oracle for the text formula: RMSNorm over 256 channels, split-half rotation
// over the first 64 channels, pass-through for the remaining 192.
OracleResult text_oracle(const std::vector<float>& input, const std::vector<float>& weight,
                         const std::vector<std::int32_t>& positions, int heads) {
    const int tokens = static_cast<int>(positions.size());
    OracleResult result{
        .output     = std::vector<double>(input.size()),
        .pair_scale = std::vector<double>(input.size()),
    };
    std::vector<double> normalized(kTextHeadDim);
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            double sum_squares = 0.0;
            for (int dim = 0; dim < kTextHeadDim; ++dim) {
                const double value = input[text_index(heads, token, head, dim)];
                sum_squares += value * value;
            }
            const double inverse =
                1.0 / std::sqrt(sum_squares / static_cast<double>(kTextHeadDim) + kEpsilon);
            for (int dim = 0; dim < kTextHeadDim; ++dim) {
                // Offset epilogue: the stored weight is a delta around one.
                normalized[static_cast<std::size_t>(dim)] =
                    static_cast<double>(input[text_index(heads, token, head, dim)]) * inverse *
                    (static_cast<double>(weight[static_cast<std::size_t>(dim)]) + 1.0);
            }
            for (int dim = kTextRotaryDim; dim < kTextHeadDim; ++dim) {
                const std::size_t index  = text_index(heads, token, head, dim);
                const double value       = normalized[static_cast<std::size_t>(dim)];
                result.output[index]     = value;
                result.pair_scale[index] = std::abs(value);
            }
            for (int pair = 0; pair < kTextRotaryDim / 2; ++pair) {
                const double exponent = -2.0 * static_cast<double>(pair) / kTextRotaryDim;
                const double phase =
                    static_cast<double>(positions[static_cast<std::size_t>(token)]) *
                    std::pow(kTheta, exponent);
                const double cosine = std::cos(phase);
                const double sine   = std::sin(phase);
                const double first  = normalized[static_cast<std::size_t>(pair)];
                const double second =
                    normalized[static_cast<std::size_t>(pair + kTextRotaryDim / 2)];
                const double scale            = std::hypot(first, second);
                const std::size_t first_index = text_index(heads, token, head, pair);
                const std::size_t second_index =
                    text_index(heads, token, head, pair + kTextRotaryDim / 2);
                result.output[first_index]      = first * cosine - second * sine;
                result.output[second_index]     = second * cosine + first * sine;
                result.pair_scale[first_index]  = scale;
                result.pair_scale[second_index] = scale;
            }
        }
    }
    return result;
}

// One text case, with two independent verdicts on the same inputs:
//   (a) the FP64 oracle, which says the Op computes the documented formula;
//   (b) bit equality against rmsnorm -> rmsnorm -> rope, which says it computes it the same way
//       the three calls it replaces do. (b) is the property a caller relies on when it swaps one
//       for the other, and no tolerance can stand in for it.
int run_text_case(int query_heads, int key_heads, int tokens, int first_position,
                  std::uint32_t seed, bool graph = false) {
    const std::size_t q_count     = static_cast<std::size_t>(kTextHeadDim) * query_heads * tokens;
    const std::size_t k_count     = static_cast<std::size_t>(kTextHeadDim) * key_heads * tokens;
    const auto q                  = make_bf16_values(q_count, seed, -4.0F, 4.0F);
    const auto k                  = make_bf16_values(k_count, seed + 1U, -4.0F, 4.0F);
    const auto q_weight           = make_bf16_values(kTextHeadDim, seed + 2U, 0.25F, 1.75F);
    const auto k_weight           = make_bf16_values(kTextHeadDim, seed + 3U, 0.25F, 1.75F);
    const auto positions          = make_positions(tokens, first_position);
    const OracleResult q_expected = text_oracle(q, q_weight, positions, query_heads);
    const OracleResult k_expected = text_oracle(k, k_weight, positions, key_heads);
    const auto q_bits             = bf16_bits(q);
    const auto k_bits             = bf16_bits(k);
    const auto q_weight_bits      = bf16_bits(q_weight);
    const auto k_weight_bits      = bf16_bits(k_weight);

    DeviceBuffer q_in_device     = to_device(q_bits);
    DeviceBuffer k_in_device     = to_device(k_bits);
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    GuardedDeviceBuffer q_out_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_out_device(k_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_split_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_split_device(k_count * sizeof(std::uint16_t));

    Tensor q_in(q_in_device.p, DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_in(k_in_device.p, DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    Tensor q_out(q_out_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_out(k_out_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_split(q_split_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_split(k_split_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});

    execute(
        [&](cudaStream_t stream) {
            ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_in, k_in, q_out,
                              k_out, stream);
        },
        [](cudaStream_t) {}, graph);

    // The route this replaces, on the same inputs.
    ops::rmsnorm(q_in, q_weight_tensor, static_cast<float>(kEpsilon), true, q_split, nullptr);
    ops::rmsnorm(k_in, k_weight_tensor, static_cast<float>(kEpsilon), true, k_split, nullptr);
    ops::rope(position_tensor, kTextRotaryDim, static_cast<float>(kTheta), q_split, k_split,
              execution_on(nullptr));
    cuda_synchronize();

    const std::string label = "rmsnorm_rope text Q=" + std::to_string(query_heads) +
                              " K=" + std::to_string(key_heads) +
                              " graph=" + std::to_string(graph) + " T=" + std::to_string(tokens) +
                              " P=" + std::to_string(first_position);
    int failures = verify_profile(label + " q", from_device_bf16(q_out_device.data(), q_count),
                                  q_expected, kTextPairRelative, kTextRelativeL2);
    failures += verify_profile(label + " k", from_device_bf16(k_out_device.data(), k_count),
                               k_expected, kTextPairRelative, kTextRelativeL2);
    failures += verify_exact((label + " q equals split route").c_str(),
                             from_device<std::uint16_t>(q_out_device.data(), q_count),
                             from_device<std::uint16_t>(q_split_device.data(), q_count));
    failures += verify_exact((label + " k equals split route").c_str(),
                             from_device<std::uint16_t>(k_out_device.data(), k_count),
                             from_device<std::uint16_t>(k_split_device.data(), k_count));
    failures += q_out_device.verify_guards(label + " q guards");
    failures += k_out_device.verify_guards(label + " k guards");
    failures += verify_exact((label + " q input unchanged").c_str(),
                             from_device<std::uint16_t>(q_in_device, q_bits.size()), q_bits);
    failures += verify_exact((label + " k input unchanged").c_str(),
                             from_device<std::uint16_t>(k_in_device, k_bits.size()), k_bits);
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    return failures;
}

// A prefill chunk may be any positive multiple of 128, so the Op has to take widths far past the
// ones the oracle can afford to check. Here the reference is the split route only: the FP64 oracle
// already covers the arithmetic at the widths above, and what is at stake here is dispatch.
int run_text_wide_case(int query_heads, int key_heads, int tokens, std::uint32_t seed) {
    const std::size_t q_count = static_cast<std::size_t>(kTextHeadDim) * query_heads * tokens;
    const std::size_t k_count = static_cast<std::size_t>(kTextHeadDim) * key_heads * tokens;
    const auto q_bits         = bf16_bits(make_bf16_values(q_count, seed, -4.0F, 4.0F));
    const auto k_bits         = bf16_bits(make_bf16_values(k_count, seed + 1U, -4.0F, 4.0F));
    const auto q_weight_bits  = bf16_bits(make_bf16_values(kTextHeadDim, seed + 2U, 0.25F, 1.75F));
    const auto k_weight_bits  = bf16_bits(make_bf16_values(kTextHeadDim, seed + 3U, 0.25F, 1.75F));
    const auto positions      = make_positions(tokens, 0);

    DeviceBuffer q_in_device     = to_device(q_bits);
    DeviceBuffer k_in_device     = to_device(k_bits);
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    GuardedDeviceBuffer q_out_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_out_device(k_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_split_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_split_device(k_count * sizeof(std::uint16_t));

    Tensor q_in(q_in_device.p, DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_in(k_in_device.p, DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    Tensor q_out(q_out_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_out(k_out_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_split(q_split_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_split(k_split_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});

    ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_in, k_in, q_out, k_out,
                      nullptr);
    ops::rmsnorm(q_in, q_weight_tensor, static_cast<float>(kEpsilon), true, q_split, nullptr);
    ops::rmsnorm(k_in, k_weight_tensor, static_cast<float>(kEpsilon), true, k_split, nullptr);
    ops::rope(position_tensor, kTextRotaryDim, static_cast<float>(kTheta), q_split, k_split,
              execution_on(nullptr));
    cuda_synchronize();

    const std::string label =
        "rmsnorm_rope text wide Q=" + std::to_string(query_heads) + " T=" + std::to_string(tokens);
    int failures = verify_exact((label + " q equals split route").c_str(),
                                from_device<std::uint16_t>(q_out_device.data(), q_count),
                                from_device<std::uint16_t>(q_split_device.data(), q_count));
    failures += verify_exact((label + " k equals split route").c_str(),
                             from_device<std::uint16_t>(k_out_device.data(), k_count),
                             from_device<std::uint16_t>(k_split_device.data(), k_count));
    failures += q_out_device.verify_guards((label + " q guards").c_str());
    failures += k_out_device.verify_guards((label + " k guards").c_str());
    return failures;
}

// The pair form's 24/8 profile (Mistral 5 Nano's DFlash2 drafter, prepared coefficients of theta 1e4). Position 0 is
// also its unrotated layer's call.
int run_nano_pairs() {
    int failures = 0;
    g_theta      = 1.0e4;
    g_pair_q = 24, g_pair_k = 8;
    for (int position : {0, 4095, 262143, 1048559}) {
        for (int width : {2, 8, 15, 16}) { failures += run_pair_case(width, 1, position, 0x8001U + width, width == 16, {}, true); }
        failures += run_pair_case(16, 8, position, 0x8100U, false, {}, true);
    }
    g_pair_q = kQueryHeads, g_pair_k = kKeyHeads;
    g_theta  = kTheta;
    return failures;
}

} // namespace

INFERNIX_OP_TEST(rmsnorm_rope) {
    if (cuda_unavailable()) {
        std::cout << "rmsnorm_rope: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = run_nano_pairs();
    if (argc == 2 && std::string(argv[1]) == "--mistral5") {
        std::cout << "rmsnorm_rope --mistral5: " << (failures == 0 ? "PASS" : "FAIL") << '\n';
        return failures == 0 ? 0 : 1;
    }
    for (int width = 2; width <= 16; ++width)
        for (int batch = 1; batch <= 8; ++batch)
            failures += run_pair_case(width, batch, width == 2 && batch == 1 ? 0 : 262000,
                                      0x1000U + width * 8 + batch);
    failures += run_pair_case(3, 3, 0, 0x1001U, true);
    failures += run_pair_case(16, 8, 262000, 0x1002U, true);
    failures += run_single_case(1, 0, 0x2001U, true);
    failures += run_single_case(2048, 260000, 0x2002U, true);
    failures += run_single_case(1, 0, 0x2001U);
    failures += run_single_case(8, 131'069, 0x2002U);
    failures += run_single_case(64, 262'080, 0x2003U);
    failures += run_single_case(1024, 130'048, 0x2004U);
    failures += run_single_case(2048, 260'032, 0x2005U);

    for (float factor : {1.0F, 1.5F, 2.0F, 4.0F}) {
        for (int position : {0, 262143, 524288, 1048575}) {
            failures += run_pair_case(2, 1, position, 0x4001U, false, {factor, 262144}, true);
            failures += run_pair_case(16, 8, position, 0x4002U, true, {factor, 262144}, true);
            failures += run_single_case(1, position, 0x4003U, false, {factor, 262144}, true);
            failures += run_single_case(2048, position, 0x4004U, true, {factor, 262144}, true);
        }
    }
    failures += run_single_case(8, 131071, 0x5001U, false, {4.0F, 32768}, true);

    // Qwen3.8-Flash-Next's DFlash2 rotates by theta 1e4 (prepared coefficients, unscaled).
    g_theta = 1.0e4;
    for (int position : {0, 2047, 262143}) {
        failures += run_pair_case(2, 1, position, 0x6001U, false, {}, true);
        failures += run_pair_case(8, 1, position, 0x6002U, true, {}, true);
        failures += run_pair_case(16, 8, position, 0x6003U, true, {}, true);
        failures += run_single_case(1, position, 0x6004U, false, {}, true);
        failures += run_single_case(2048, position, 0x6005U, true, {}, true);
    }
    // Muse Glimmer 1.5's drafter: theta 5e5 and epsilon 1e-5, also on inputs whose mean square is near the epsilon;
    // and 1e-5 at theta 1e7, which must not take the native route's fixed 1e-6.
    g_epsilon = 1.0e-5;
    for (const double theta : {5.0e5, kTheta}) {
        g_theta = theta;
        for (const float range : {4.0F, 0.004F}) {
            g_range = range;
            for (int position : {0, 2047, 1048560}) {
                failures += run_pair_case(2, 1, position, 0x6011U, false, {}, true);
                failures += run_pair_case(16, 1, position, 0x6012U, true, {}, true);
                failures += run_pair_case(16, 8, position, 0x6013U, false, {}, true);
            }
        }
    }
    g_epsilon = kEpsilon;
    g_range   = 4.0F;
    g_theta = kTheta;

    // Text profile: both registered head geometries, widths from one token to a prefill chunk,
    // and both graph modes.
    for (const int tokens : {1, 2, 3, 4, 7, 8, 16, 17, 64, 128, 129, 1024, 4096}) {
        failures += run_text_case(16, 2, tokens, tokens == 1 ? 0 : 131'072, 0x3000U + tokens);
        failures += run_text_case(24, 4, tokens, tokens == 1 ? 0 : 262'000, 0x4000U + tokens);
        failures += run_text_case(32, 2, tokens, tokens == 1 ? 0 : 200'000, 0x6000U + tokens);
    }
    failures += run_text_case(16, 2, 4, 0, 0x3101U, true);
    failures += run_text_case(24, 4, 16, 262'000, 0x4101U, true);
    // Long positions (candidates RX-94: FP32 angles failed the criterion from ~218K): 512 tokens below 256K and 1M,
    // against the FP64 oracle and bit for bit against the split route.
    for (const int end : {262144, 1048576}) {
        failures += run_text_case(16, 2, 512, end - 512, 0x3200U);
        failures += run_text_case(24, 4, 512, end - 512, 0x4200U);
        failures += run_text_case(32, 2, 512, end - 512, 0x6200U);
    }
    // Past the widths the FP64 oracle can afford, and past any ceiling of our own: a prefill
    // chunk is only required to be a positive multiple of 128.
    failures += run_text_wide_case(16, 2, 8320, 0x5001U);
    failures += run_text_wide_case(24, 4, 16384, 0x5002U);
    failures += run_text_wide_case(32, 2, 8320, 0x5003U);

    // The pair form's 16/2 profile (Qwen4-35B-A3B's DFlash2 drafter, theta 1e7 on the native route): every width and
    // batch, graph replay, the prepared API's identity and a scaled rotation.
    g_pair_q = 16, g_pair_k = 2;
    for (int width = 2; width <= 16; ++width)
        for (int batch = 1; batch <= 8; ++batch)
            failures += run_pair_case(width, batch, width == 2 && batch == 1 ? 0 : 262000, 0x7000U + width * 8 + batch);
    failures += run_pair_case(8, 8, 262000, 0x7101U, true);
    failures += run_pair_case(8, 1, 0, 0x7102U, true, {}, true);
    failures += run_pair_case(8, 8, 1048575, 0x7103U, true, {4.0F, 262144}, true);
    g_pair_q = kQueryHeads, g_pair_k = kKeyHeads;

    if (failures != 0) {
        std::cerr << "rmsnorm_rope failures=" << failures << '\n';
        return 1;
    }
    std::cout << "rmsnorm_rope: PASS\n";
    return 0;
}
