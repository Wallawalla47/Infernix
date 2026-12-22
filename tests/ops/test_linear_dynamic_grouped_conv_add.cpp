#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "core/decode_graph.h"

#include "ops/input_projection_test_common.h"
#include "ops/linear/column_terms_oracle.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

// The drafter geometry under test (run_profile): hidden width H and G = H / 16 groups.
std::int32_t g_hidden = 0;
constexpr std::int32_t kMaximumWidth = 16;
std::int32_t g_groups = 0;
std::int32_t g_taps = 2;
constexpr std::int32_t kSides        = 2;
constexpr std::int32_t kMaximumBatch = 8;
constexpr std::int32_t kMaximumCols  = kMaximumWidth * kMaximumBatch;

// Sampled output rows: the candidates below H, then H - 1.
std::vector<std::int32_t> g_sampled_rows;
constexpr std::array<std::int32_t, 27> kRowCandidates{
    0,   7,   8,   15,  16,   17,   31,   32,   63,   64,   127,  128,  255, 256,
    319, 320, 639, 640, 1023, 1024, 2047, 2048, 2559, 2560, 4095, 4096, 5119};
constexpr ReductionCriterion kCriterion{/*relative_l2=*/3.2e-3,
                                        /*gross_absolute=*/1.0e-3,
                                        /*gross_relative=*/2.0e-3};

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float signed_pattern(std::uint32_t index, std::uint32_t seed, float scale) {
    const std::uint32_t mixed = mix32(index ^ (seed * 0x9e3779b9U));
    int centered              = static_cast<int>((mixed >> 8) & 0xffU) - 128;
    if (centered == 0) { centered = (index & 1U) == 0 ? 1 : -1; }
    return static_cast<float>(centered) * scale;
}

std::vector<float> make_activation(std::int32_t input_rows) {
    std::vector<float> result(static_cast<std::size_t>(input_rows) * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t row = 0; row < input_rows; ++row) {
            result[static_cast<std::size_t>(col) * input_rows + row] = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * input_rows + row),
                101U + static_cast<std::uint32_t>(input_rows), 1.0F / 32768.0F);
        }
    }
    round_to_bf16(result);
    return result;
}

std::vector<std::uint16_t> make_base_kernel() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_hidden) * g_taps * kSides);
    for (std::int32_t side = 0; side < kSides; ++side) {
        for (std::int32_t tap = 0; tap < g_taps; ++tap) {
            for (std::int32_t row = 0; row < g_hidden; ++row) {
                const float center =
                    side == 1 ? (tap == 0 ? 0.375F : -0.15625F) : (tap == 0 ? -0.25F : 0.0625F);
                const float variation =
                    signed_pattern(static_cast<std::uint32_t>((side * g_taps + tap) * g_hidden + row),
                                   211U, 1.0F / 32768.0F);
                result[static_cast<std::size_t>(side * g_taps + tap) * g_hidden + row] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_finish_delta() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_groups) * g_taps * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t tap = 0; tap < g_taps; ++tap) {
            for (std::int32_t group = 0; group < g_groups; ++group) {
                const float center    = tap == 0 ? 0.046875F : -0.03125F;
                const float variation = signed_pattern(
                    static_cast<std::uint32_t>((col * g_taps + tap) * g_groups + group), 307U,
                    1.0F / 65536.0F);
                result[(static_cast<std::size_t>(col) * g_taps + tap) * g_groups + group] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_residual() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_hidden) * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t row = 0; row < g_hidden; ++row) {
            const float value = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * g_hidden + row), 401U,
                1.0F / 4096.0F);
            result[static_cast<std::size_t>(col) * g_hidden + row] = f32_to_bf16(value);
        }
    }
    return result;
}

std::vector<double> projection_oracle(const quantized_weight::PackedWeight& weight,
                                      const std::vector<float>& activation,
                                      std::int32_t input_rows) {
    std::vector<double> projection(g_sampled_rows.size() * kMaximumCols);
    for (std::size_t sample = 0; sample < g_sampled_rows.size(); ++sample) {
        for (std::int32_t col = 0; col < kMaximumCols; ++col) {
            projection[sample * kMaximumCols + col] = quantized_weight::dot_fp64(
                weight, g_sampled_rows[sample],
                activation.data() + static_cast<std::size_t>(col) * input_rows, input_rows);
        }
    }
    return projection;
}

std::vector<double> result_oracle(const std::vector<double>& projection,
                                  const std::vector<std::uint16_t>& base_kernel,
                                  const std::vector<std::uint16_t>& finish_delta,
                                  const std::vector<std::uint16_t>& residual, std::int32_t width,
                                  std::int32_t batch_size) {
    const std::int32_t cols = width * batch_size;
    std::vector<double> result;
    result.reserve(g_sampled_rows.size() * static_cast<std::size_t>(cols));
    for (std::size_t sample = 0; sample < g_sampled_rows.size(); ++sample) {
        const std::int32_t row   = g_sampled_rows[sample];
        const std::int32_t group = row / 16;
        for (std::int32_t col = 0; col < cols; ++col) {
            const std::size_t residual_offset = static_cast<std::size_t>(col) * g_hidden + row;
            const std::size_t delta0_offset =
                (static_cast<std::size_t>(col) * g_taps) * g_groups + group;
            double value = static_cast<double>(bf16_to_f32(residual[residual_offset]));
            for (std::int32_t tap = 0; tap < g_taps && tap <= col % width; ++tap) {
                const double coefficient =
                    static_cast<double>(bf16_to_f32(base_kernel[static_cast<std::size_t>(g_taps + tap) * g_hidden + row])) +
                    static_cast<double>(bf16_to_f32(finish_delta[delta0_offset + static_cast<std::size_t>(tap) * g_groups]));
                value += coefficient * projection[sample * kMaximumCols + col - tap];
            }
            result.push_back(value);
        }
    }
    return result;
}

std::vector<double> gather_actual(const void* device, std::int32_t width, std::int32_t batch_size) {
    const std::int32_t cols = width * batch_size;
    const std::vector<double> full =
        from_device_bf16(device, static_cast<std::size_t>(g_hidden) * cols);
    std::vector<double> result;
    result.reserve(g_sampled_rows.size() * static_cast<std::size_t>(cols));
    for (const std::int32_t row : g_sampled_rows) {
        for (std::int32_t col = 0; col < cols; ++col) {
            result.push_back(full[static_cast<std::size_t>(col) * g_hidden + row]);
        }
    }
    return result;
}

int verify_preserved(std::string_view label, const DeviceBuffer& device,
                     std::span<const std::uint16_t> expected) {
    const std::string owned(label);
    return verify_exact(owned.c_str(), from_device<std::uint16_t>(device, expected.size()),
                        std::vector<std::uint16_t>(expected.begin(), expected.end()));
}

int run_profile(std::int32_t hidden, std::int32_t input_rows, QType qtype = QType::Q8_G32_FP16, std::int32_t taps = 2,
                ops::LinearPolicy policy = ops::LinearPolicy::A16Only) {
    const bool terms = policy == ops::LinearPolicy::AllowA4Residual; // the drafters' blocks of 17 columns and more
    g_taps   = taps;
    g_hidden = hidden;
    g_groups = hidden / 16;
    g_sampled_rows.clear();
    for (const std::int32_t row : kRowCandidates) {
        if (row < hidden - 1) { g_sampled_rows.push_back(row); }
    }
    g_sampled_rows.push_back(hidden - 1);
    const std::vector<float> activation = make_activation(input_rows);
    std::vector<std::uint16_t> activation_bits(activation.size());
    std::transform(activation.begin(), activation.end(), activation_bits.begin(), f32_to_bf16);
    const std::vector<std::uint16_t> base_kernel  = make_base_kernel();
    const std::vector<std::uint16_t> finish_delta = make_finish_delta();
    const std::vector<std::uint16_t> residual     = make_residual();

    quantized_weight::PatternedWeightOptions weight_options;
    if (qtype == QType::Q8_G32_FP16) {
        weight_options.row_split_scale = quantized_weight::RowSplitScalePattern::Tiny;
        weight_options.row_split_codes = quantized_weight::RowSplitCodePattern::Hashed;
    } else {
        // NVFP4 (block_scale_k16_m128x4): a matrix divisor as the linear tests' NVFP4 fixture has (16-bit
        // activations: no input divisor is read).
        // H 6656 halves the weights: its 19,968 inputs give projections past 1, where the BF16 roundings of the
        // projection (times its 0.42 coefficient) and of the result add up to 2.6e-3, over the absolute criterion
        // that the narrower geometries' projections stay under.
        weight_options.weight_scale_divisor = hidden == 6656 ? 0.25F : 0.125F;
        weight_options.input_scale_divisor  = 3.5F;
    }
    input_projection::DevicePackedWeight projection_weight(quantized_weight::make_patterned_weight(
        qtype, g_hidden, input_rows, 503U + static_cast<std::uint32_t>(input_rows), weight_options));
    std::vector<float> represented = activation; // what the projection multiplies
    for (std::int32_t col = 0; terms && col < kMaximumCols; ++col) {
        const std::size_t at = static_cast<std::size_t>(col) * input_rows;
        std::vector<float> second(static_cast<std::size_t>(input_rows));
        linear::represented_terms(&activation[at], input_rows, &represented[at], second.data());
        for (std::size_t i = 0; i < second.size(); ++i) { represented[at + i] += second[i]; } // exact: both are multiples of one step
    }
    const std::vector<double> projection =
        projection_oracle(projection_weight.host, represented, input_rows);

    DeviceBuffer activation_device = to_device(activation_bits);
    DeviceBuffer base_device       = to_device(base_kernel);
    DeviceBuffer delta_device      = to_device(finish_delta);
    const std::size_t capacity     = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        g_hidden, input_rows, 2, 16, 1, kMaximumBatch, qtype, policy);

    Tensor base(base_device.p, DType::BF16, {g_hidden, g_taps, kSides});
    const Weight weight = projection_weight.view();
    int failures        = 0;
    for (int width = 2; width <= 16; ++width) {
        // Q8: calls of at most eight columns finish in the projection (candidates RX-104). Each window's result equals
        // the same window's in a wider call of this width that its own kernel finishes, bit for bit: the widest with
        // the eight-column tile's K split (eight K warps up to 32 columns, TiledSchedule).
        std::vector<std::pair<int, std::vector<double>>> fused_results;
        const bool q8_projection = qtype == QType::Q8_G32_FP16;
        const int compare_batch  = std::min(8, 32 / width);
        for (int batch_size = 1; batch_size <= 8; ++batch_size) {
            if (terms && width * batch_size < 17) { continue; }
            const std::size_t bytes =
                static_cast<std::size_t>(g_hidden) * width * batch_size * sizeof(std::uint16_t);
            const auto exact = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                g_hidden, input_rows, width, width, batch_size, batch_size, qtype, policy);
            if (exact > capacity)
                throw std::runtime_error("workspace interval does not cover exact shape");
            GuardedDeviceBuffer scratch(exact);
            WorkspaceArena workspace(DeviceSpan{scratch.data(), exact});
            GuardedDeviceBuffer residual_device(bytes);
            Tensor x(activation_device.p, DType::BF16, {input_rows, width, batch_size});
            Tensor delta(delta_device.p, DType::BF16, {g_groups, g_taps, width, batch_size});
            Tensor residual_view(residual_device.data(), DType::BF16, {g_hidden, width, batch_size});
            const auto expected =
                result_oracle(projection, base_kernel, finish_delta, residual, width, batch_size);
            const bool graph_case =
                (width == 3 && batch_size == 3) || (width == 13 && batch_size == 5) ||
                (width == 11 && batch_size == 7) || (width == 14 && batch_size == 6) ||
                (width == 15 && batch_size == 6) || (width == 16 && batch_size == 8);
            for (int replay = 0; replay < (graph_case ? 2 : 1); ++replay) {
                residual_device.copy_from_host(residual.data(), bytes);
                workspace.reset_peak();
                const auto launch = [&](cudaStream_t stream) {
                    ops::linear_dynamic_grouped_conv_add(x, weight, base, delta, residual_view,
                                                         workspace, stream, policy);
                };
                if (replay) {
                    cudaStream_t stream = nullptr;
                    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                               "create stream");
                    {
                        DecodeGraphDefinition definition;
                        DecodeGraphExecutable executable;
                        definition.capture(stream, [&] { launch(stream); });
                        executable.instantiate(definition);
                        for (int iteration = 0; iteration < 2; ++iteration) {
                            cuda_check(cudaMemcpyAsync(residual_device.data(), residual.data(),
                                                       bytes, cudaMemcpyHostToDevice, stream),
                                       "reset graph residual");
                            executable.launch(stream);
                            cuda_check(cudaStreamSynchronize(stream), "graph synchronize");
                        }
                    }
                    cuda_check(cudaStreamDestroy(stream), "destroy stream");
                } else
                    launch(nullptr);
                cuda_synchronize();
                const std::string label = "dynamic conv add H=" + std::to_string(g_hidden) +
                                          " C=" + std::to_string(input_rows) +
                                          (qtype == QType::NVFP4 ? " NVFP4" : "") + (terms ? " A4 terms" : "") + " taps=" + std::to_string(g_taps) +
                                          " W=" + std::to_string(width) +
                                          " B=" + std::to_string(batch_size) +
                                          " graph=" + std::to_string(replay);
                failures += verify_reduction(
                    label, gather_actual(residual_device.data(), width, batch_size), expected,
                    kCriterion);
                const std::vector<double> whole = from_device_bf16(
                    residual_device.data(), static_cast<std::size_t>(g_hidden) * width * batch_size);
                if (q8_projection && replay == 0 && width * batch_size <= 8) {
                    fused_results.emplace_back(batch_size, whole);
                } else if (q8_projection && replay == 0 && batch_size == compare_batch) {
                    for (const auto& [fused_batch, fused] : fused_results) {
                        if (!std::equal(fused.begin(), fused.end(), whole.begin())) {
                            std::cerr << label << ": the " << fused_batch
                                      << "-lane call's windows differ from this call's\n";
                            ++failures;
                        }
                    }
                }
                failures += residual_device.verify_guards(label);
                failures += scratch.verify_guards(label + " workspace");
                if (workspace.used() != 0 || workspace.peak_used() != exact) {
                    std::cerr << label << ": workspace mismatch\n";
                    ++failures;
                }
            }
        }
    }

    failures +=
        verify_preserved("linear dynamic grouped conv add x", activation_device, activation_bits);
    failures += verify_preserved("linear dynamic grouped conv add base", base_device, base_kernel);
    failures +=
        verify_preserved("linear dynamic grouped conv add delta", delta_device, finish_delta);
    failures += projection_weight.verify_preserved("linear dynamic grouped conv add weight");
    return failures;
}

// Candidates RX-103's witness: rows whose projection is exactly 257/256 (codes 127, 127, 3 at group scale 1/256 over
// unit activations), the current tap 1, every other base and delta 0, residuals -1, -1/2 and 0. The exact results
// 1/256, 129/256 and 257/256 (BF16: 1, the tie to even) must come out exactly on both schedules (8, 88, 96 and 128
// columns); a projection rounded to BF16 first gave 0, 1/2 and 1.
int exact_finish_case() {
    constexpr std::int32_t H = 2048, C = 2048;
    g_taps   = 2;
    g_hidden = H;
    g_groups = H / 16;
    quantized_weight::PackedWeight packed =
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, H, C, 7U, quantized_weight::PatternedWeightOptions{});
    const std::size_t groups_per_row = C / 32;
    std::fill(packed.payload.begin(), packed.payload.begin() + static_cast<std::ptrdiff_t>(packed.code_plane_bytes), 0);
    for (std::int32_t row = 0; row < H; ++row) {
        std::uint8_t* codes = packed.payload.data() + static_cast<std::size_t>(row) * groups_per_row * 32;
        codes[0] = 127;
        codes[1] = 127;
        codes[2] = 3;
        for (std::size_t g = 0; g < groups_per_row; ++g) {
            const std::size_t at = packed.scale_plane_offset + (static_cast<std::size_t>(row) * groups_per_row + g) * 2;
            packed.payload[at]     = 0x00;
            packed.payload[at + 1] = 0x1C; // FP16 2^-8
        }
    }
    input_projection::DevicePackedWeight weight_device(std::move(packed));
    const Weight weight = weight_device.view();
    const std::vector<std::uint16_t> ones(static_cast<std::size_t>(C) * kMaximumCols, f32_to_bf16(1.0F));
    std::vector<std::uint16_t> base(static_cast<std::size_t>(H) * g_taps * kSides, f32_to_bf16(0.0F));
    for (std::int32_t row = 0; row < H; ++row) { base[2 * static_cast<std::size_t>(H) + row] = f32_to_bf16(1.0F); }
    const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(g_groups) * g_taps * kMaximumCols, f32_to_bf16(0.0F));
    DeviceBuffer x_device     = to_device(ones);
    DeviceBuffer base_device  = to_device(base);
    DeviceBuffer delta_device = to_device(zeros);
    constexpr std::array<float, 3> kStart{-1.0F, -0.5F, 0.0F};
    constexpr std::array<float, 3> kExact{1.0F / 256.0F, 129.0F / 256.0F, 1.0F};
    int failures = 0;
    for (const auto [width, batch] : std::array<std::pair<int, int>, 4>{{{8, 1}, {11, 8}, {12, 8}, {16, 8}}}) {
        const std::int32_t cols = width * batch;
        std::vector<std::uint16_t> residual(static_cast<std::size_t>(H) * cols);
        for (std::int32_t col = 0; col < cols; ++col)
            for (std::int32_t row = 0; row < H; ++row)
                residual[static_cast<std::size_t>(col) * H + row] = f32_to_bf16(kStart[static_cast<std::size_t>((col + row) % 3)]);
        DeviceBuffer residual_device = to_device(residual);
        const std::size_t exact = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, C, width, width, batch, batch);
        GuardedDeviceBuffer scratch(exact);
        WorkspaceArena workspace(DeviceSpan{scratch.data(), exact});
        Tensor x(x_device.p, DType::BF16, {C, width, batch});
        Tensor base_view(base_device.p, DType::BF16, {H, g_taps, kSides});
        Tensor delta(delta_device.p, DType::BF16, {g_groups, g_taps, width, batch});
        Tensor out(residual_device.p, DType::BF16, {H, width, batch});
        ops::linear_dynamic_grouped_conv_add(x, weight, base_view, delta, out, workspace, nullptr);
        cuda_synchronize();
        const auto got = from_device<std::uint16_t>(residual_device, residual.size());
        std::size_t wrong = 0;
        for (std::int32_t col = 0; col < cols; ++col)
            for (std::int32_t row = 0; row < H; ++row)
                if (got[static_cast<std::size_t>(col) * H + row] != f32_to_bf16(kExact[static_cast<std::size_t>((col + row) % 3)])) ++wrong;
        if (wrong != 0) {
            std::cerr << "FAIL exact finish W=" << width << " B=" << batch << ": " << wrong << " of " << H * cols
                      << " outputs differ from the exact result\n";
            ++failures;
        }
        failures += scratch.verify_guards("exact finish workspace");
    }
    if (failures == 0) { std::cout << "OK exact finish (RX-103 witness, 8-128 columns)\n"; }
    return failures;
}

// The planning contract (candidates RX-101): the capacity query and linear_dynamic_grouped_conv_add_supported agree
// with the routes the Op runs. A supported (H, C, format) gets its exact capacity; a registered shape in another
// format (BF16, Q4; the query returned the Q8 capacity for them) and NVFP4 where no NVFP4 parent is registered throw.
int planning_contract() {
    struct Shape { int h, c; bool nvfp4; };
    const std::array<Shape, 12> shapes{{{5120, 4096, false}, {5120, 17408, false}, {2560, 4096, false},
                                        {2560, 7680, false}, {3072, 4096, false}, {3072, 9216, false},
                                        {2304, 4096, false}, {2304, 6912, true},  {2048, 2048, false},
                                        {2048, 6144, true},  {3072, 3072, true},  {3072, 12288, true}}};
    int failures = 0;
    const auto refused = [](int h, int c, QType q) {
        try {
            (void)ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(h, c, 2, 16, 1, 8, q);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    for (const Shape& s : shapes) {
        const std::string at = "(" + std::to_string(s.h) + ", " + std::to_string(s.c) + ")";
        const std::size_t q8 = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(s.h, s.c, 2, 16, 1, 8);
        if (!ops::linear_dynamic_grouped_conv_add_supported(s.h, s.c, QType::Q8_G32_FP16) ||
            q8 != static_cast<std::size_t>(s.h) * 16 * 8 * 4) {
            std::cerr << "FAIL planning: Q8 at " << at << " capacity " << q8 << '\n';
            ++failures;
        }
        for (const QType other : {QType::BF16, QType::Q4_G64_FP16}) {
            if (ops::linear_dynamic_grouped_conv_add_supported(s.h, s.c, other) || !refused(s.h, s.c, other)) {
                std::cerr << "FAIL planning: format " << static_cast<int>(other) << " accepted at " << at << '\n';
                ++failures;
            }
        }
        if (ops::linear_dynamic_grouped_conv_add_supported(s.h, s.c, QType::NVFP4) != s.nvfp4 ||
            refused(s.h, s.c, QType::NVFP4) == s.nvfp4) {
            std::cerr << "FAIL planning: NVFP4 support at " << at << '\n';
            ++failures;
        }
    }
    // Muse Glimmer 1.5's drafter has NVFP4 parents only.
    for (const int c : {4096, 19968}) {
        if (!ops::linear_dynamic_grouped_conv_add_supported(6656, c, QType::NVFP4) || refused(6656, c, QType::NVFP4) ||
            ops::linear_dynamic_grouped_conv_add_supported(6656, c, QType::Q8_G32_FP16) ||
            !refused(6656, c, QType::Q8_G32_FP16)) {
            std::cerr << "FAIL planning: (6656, " << c << ") must be NVFP4 only\n";
            ++failures;
        }
    }
    // An unregistered shape has no route in any format.
    if (ops::linear_dynamic_grouped_conv_add_supported(4096, 4096, QType::Q8_G32_FP16) ||
        !refused(4096, 4096, QType::Q8_G32_FP16)) {
        std::cerr << "FAIL planning: an unregistered (H, C) was accepted\n";
        ++failures;
    }
    if (failures == 0) { std::cout << "OK planning contract (12 shapes, 4 formats)\n"; }
    return failures;
}

// Mistral 5 Nano's drafter: four taps, 24 query heads.
int run_nano() {
    return run_profile(3072, 3072, QType::Q8_G32_FP16, 4) + run_profile(3072, 3072, QType::NVFP4, 4) +
           run_profile(3072, 12288, QType::Q8_G32_FP16, 4) + run_profile(3072, 12288, QType::NVFP4, 4);
}

} // namespace

INFERNIX_OP_TEST(linear_dynamic_grouped_conv_add) {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        // Qwen3.8-27B's drafter, Qwen3.8-Flash-Next's, Qwen3.5-122B-A10B's, Inkling 2 Mini's and Qwen4-35B-A3B's (16
        // query heads: C 2048); the last two's MLP down also NVFP4 (the NVFP4 linear's route, then the finish).
        // --mistral5: the planning contract and Nano's shapes alone.
        const bool nano    = argc == 2 && std::string(argv[1]) == "--mistral5";
        const int failures = nano ? planning_contract() + run_nano()
                                  : planning_contract() + exact_finish_case() + run_profile(5120, 4096) + run_profile(5120, 17408) +
                             run_profile(2560, 4096) + run_profile(2560, 7680) +
                             run_profile(3072, 4096) + run_profile(3072, 9216) +
                             run_profile(2304, 4096) + run_profile(2304, 6912) +
                             run_profile(2304, 6912, QType::NVFP4) + run_profile(2048, 2048) +
                             run_profile(2048, 6144) + run_profile(2048, 6144, QType::NVFP4) +
                             run_profile(6656, 4096, QType::NVFP4) + run_profile(6656, 19968, QType::NVFP4) +
                             run_profile(6656, 19968, QType::NVFP4, 2, ops::LinearPolicy::AllowA4Residual) +
                             run_profile(6656, 4096, QType::NVFP4, 2, ops::LinearPolicy::AllowA4Residual) +
                             run_profile(2304, 6912, QType::NVFP4, 2, ops::LinearPolicy::AllowA4Residual) + run_nano();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_dynamic_grouped_conv_add\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear_dynamic_grouped_conv_add test: " << error.what() << '\n';
        return 1;
    }
}
