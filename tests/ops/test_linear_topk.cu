#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/linear_topk.h"

#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;

// The head width under test (main): Qwen3.8-27B's 5120, Qwen3.5-122B-A10B's 3072 or
// Qwen3.8-Flash-Next's 2560, Qwen4-35B-A3B's 2048.
std::int32_t g_hidden = 5120;
constexpr std::int32_t kFullRows  = 248320;
constexpr std::int32_t kValidRows = 248077;
constexpr std::int32_t kShortRows = 131072;
constexpr std::int32_t kTopK      = 16;
constexpr int kMaxColumns         = 257;

constexpr ReductionCriterion kA16ScoreCriterion{
    /*relative_l2=*/1.0 / 256.0,
    /*gross_absolute=*/1.0 / 256.0,
    /*gross_relative_to_max_reference=*/2.0 / 256.0,
};

struct FixtureWeight {
    DeviceBuffer payload;
    Weight weight;
    std::uint64_t scale_offset = 0;
};

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

FixtureWeight make_rowsplit(QType qtype, std::int32_t rows) {
    const std::int32_t group         = qtype == QType::Q8_G32_FP16 ? 32 : 64;
    const std::uint64_t groups       = static_cast<std::uint64_t>(rows) * (g_hidden / group);
    const std::uint64_t code_bytes   = qtype == QType::Q8_G32_FP16
                                           ? static_cast<std::uint64_t>(rows) * g_hidden
                                           : static_cast<std::uint64_t>(rows) * g_hidden / 2;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = groups * sizeof(std::uint16_t);
    FixtureWeight result{
        DeviceBuffer(static_cast<std::size_t>(scale_offset + scale_bytes)), {}, scale_offset};
    result.payload.fill(0);
    result.weight.payload          = result.payload.p;
    result.weight.payload_bytes    = result.payload.bytes;
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = qtype;
    result.weight.group_size       = group;
    result.weight.shape[0]         = rows;
    result.weight.shape[1]         = g_hidden;
    result.weight.padded_shape[0]  = rows;
    result.weight.padded_shape[1]  = g_hidden;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.p;
    result.weight.qhigh            = nullptr;
    result.weight.scales           = static_cast<std::uint8_t*>(result.payload.p) + scale_offset;
    result.weight.n                = rows;
    result.weight.k                = g_hidden;
    result.weight.group            = group;
    result.weight.layout           = QuantLayout::RowSplit;
    result.weight.scale_dtype      = DType::FP16;
    return result;
}

// A row-scaled FP8 head: BF16 row words, or FP32 ones (Qwen3.5-122B-A10B's per-row FP8 head).
FixtureWeight make_fp8(QType qtype = QType::FP8_E4M3FN_ROW_BF16) {
    const std::int64_t word          = qtype == QType::FP8_E4M3FN_ROW_F32 ? 4 : 2;
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kFullRows) * g_hidden;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kFullRows) * word;
    FixtureWeight result{
        DeviceBuffer(static_cast<std::size_t>(scale_offset + scale_bytes)), {}, scale_offset};
    result.payload.fill(0);
    result.weight.payload          = result.payload.p;
    result.weight.payload_bytes    = result.payload.bytes;
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = qtype;
    result.weight.group_size       = g_hidden;
    result.weight.shape[0]         = kFullRows;
    result.weight.shape[1]         = g_hidden;
    result.weight.padded_shape[0]  = kFullRows;
    result.weight.padded_shape[1]  = g_hidden;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.p;
    result.weight.qhigh            = nullptr;
    result.weight.scales           = static_cast<std::uint8_t*>(result.payload.p) + scale_offset;
    result.weight.n                = kFullRows;
    result.weight.k                = g_hidden;
    result.weight.group            = g_hidden;
    result.weight.layout           = QuantLayout::RowScale;
    result.weight.scale_dtype      = word == 4 ? DType::FP32 : DType::BF16;
    result.weight.scale_ne[0]      = kFullRows;
    result.weight.scale_ne[1]      = 1;
    result.weight.scale_ne[2]      = 1;
    result.weight.scale_ne[3]      = 1;
    result.weight.scale_nb[0]      = word;
    result.weight.scale_nb[1]      = static_cast<std::int64_t>(kFullRows) * word;
    result.weight.scale_nb[2]      = result.weight.scale_nb[1];
    result.weight.scale_nb[3]      = result.weight.scale_nb[1];
    return result;
}

// NVIDIA's NVFP4-QAD 27B head, stored as NVFP4 (block_scale_k16_m128x4_v1 with an FP32 multiplier) and run as
// QType::NVFP4: linear's A16 route, then the grouped selection. A zero payload whose winner rows hold the same sixteen
// codes in every group and an E4M3 scale of 1.0 in their first `factor` groups (0 in the rest), so a winner's logit is
// exactly factor times its one-group sums: every factor is exact, where an E4M3 scale of 17 is not.
constexpr float kNvfp4Multiplier = 0.1F; // 24 significant bits, as ModelOpt's weight_scale_2

std::uint8_t nvfp4_code(std::int32_t k) {
    constexpr std::uint8_t codes[]{1, 2, 3, 4, 5, 6, 7, 2, 3, 1, 4, 6, 2, 5, 3, 7}; // positive E2M1 values
    return codes[k % 16];
}

FixtureWeight make_nvfp4() {
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kFullRows) * g_hidden / 2;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kFullRows) * g_hidden / 16;
    FixtureWeight result{DeviceBuffer(static_cast<std::size_t>(scale_offset + scale_bytes + sizeof(float))), {},
                         scale_offset};
    result.payload.fill(0);
    result.payload.copy_from_host(&kNvfp4Multiplier, sizeof(float), static_cast<std::size_t>(scale_offset + scale_bytes));
    result.weight.payload             = result.payload.p;
    result.weight.payload_bytes       = result.payload.bytes;
    result.weight.high_plane_bytes    = 0;
    result.weight.qtype               = QType::NVFP4;
    result.weight.layout              = QuantLayout::BlockScaleK16M128x4;
    result.weight.scale_dtype         = DType::FP8_E4M3FN;
    result.weight.group_size          = 16;
    result.weight.group               = 16;
    result.weight.shape[0]            = kFullRows;
    result.weight.shape[1]            = g_hidden;
    result.weight.padded_shape[0]     = kFullRows;
    result.weight.padded_shape[1]     = g_hidden;
    result.weight.ndim                = 2;
    result.weight.qdata               = result.payload.p;
    result.weight.qhigh               = nullptr;
    result.weight.scales              = static_cast<std::uint8_t*>(result.payload.p) + scale_offset;
    result.weight.n                   = kFullRows;
    result.weight.k                   = g_hidden;
    result.weight.weight_multiplier   = kNvfp4Multiplier;
    result.weight.input_scale         = 0.0625F; // the A4 input scale the multiplier form carries; unused on A16
    result.weight.input_scale_divisor = 16.0F;
    return result;
}

// A row of the block-scaled plane (quantized_weight.h's layout): the codes row-major, each 16-value group's E4M3
// scale in its 128-row x 4-group tile.
void patch_nvfp4_row(FixtureWeight& fixture, std::int32_t row, int factor) {
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(g_hidden) / 2);
    for (std::int32_t pair = 0; pair < g_hidden / 2; ++pair) {
        codes[static_cast<std::size_t>(pair)] =
            static_cast<std::uint8_t>(nvfp4_code(pair * 2) | (nvfp4_code(pair * 2 + 1) << 4));
    }
    fixture.payload.copy_from_host(codes.data(), codes.size(), static_cast<std::size_t>(row) * codes.size());
    const std::int32_t k_tiles = g_hidden / 64, row_tile = row / 128, row_inner = row % 128;
    for (std::int32_t tile = 0; tile < k_tiles; ++tile) {
        std::array<std::uint8_t, 4> words{};
        for (int lane = 0; lane < 4; ++lane) { words[lane] = tile * 4 + lane < factor ? 0x38 : 0x00; } // 1.0 or 0
        const std::size_t at = static_cast<std::size_t>(fixture.scale_offset) +
                               static_cast<std::size_t>(row_tile * k_tiles + tile) * 512U +
                               static_cast<std::size_t>(row_inner % 32) * 16U + static_cast<std::size_t>(row_inner / 32) * 4U;
        fixture.payload.copy_from_host(words.data(), words.size(), at);
    }
}

const std::array<std::int32_t, 17> kFullWinnerRows{
    3,     127,   511,   512,   1023,   4095,   8191,   15872,  16383,
    16384, 16895, 32767, 65535, 131071, 196607, 247808, 248076,
};

const std::array<std::int32_t, 17> kShortWinnerRows{
    3,     127,   511,   512,   1023,  4095,  8191,   15872,  16383,
    16384, 16895, 32767, 32768, 65535, 65536, 130560, 131071,
};

float factor_for(std::size_t index) { return index >= 15 ? 17.0F : static_cast<float>(index + 1); }

float group_base_scale(std::int32_t group) {
    return 0.0137F + static_cast<float>(group % 7) * 0.0071F;
}

std::int32_t rowsplit_code(QType qtype, std::int32_t k) {
    const int value = 1 + k % (qtype == QType::Q8_G32_FP16 ? 113 : 7);
    return k % 5 == 0 ? -value : value;
}

std::uint8_t fp8_code(std::int32_t k) {
    constexpr std::uint8_t codes[]{0x30, 0x32, 0x34, 0x38}; // 0.5, 0.625, 0.75, 1.0
    return codes[k & 3] | (k % 5 == 0 ? 0x80 : 0);
}

void patch_rowsplit_row(FixtureWeight& fixture, QType qtype, std::int32_t row, float factor) {
    const std::size_t code_row_bytes = qtype == QType::Q8_G32_FP16 ? g_hidden : g_hidden / 2;
    std::vector<std::uint8_t> codes(code_row_bytes);
    if (qtype == QType::Q8_G32_FP16) {
        for (std::int32_t k = 0; k < g_hidden; ++k) {
            codes[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(rowsplit_code(qtype, k));
        }
    } else {
        for (std::int32_t pair = 0; pair < g_hidden / 2; ++pair) {
            const std::uint8_t low  = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2));
            const std::uint8_t high = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2 + 1));
            codes[static_cast<std::size_t>(pair)] =
                static_cast<std::uint8_t>((low & 15) | (high << 4));
        }
    }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * code_row_bytes);
    const std::int32_t groups = g_hidden / (qtype == QType::Q8_G32_FP16 ? 32 : 64);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups));
    for (std::int32_t group = 0; group < groups; ++group) {
        scales[static_cast<std::size_t>(group)] =
            quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
    }
    fixture.payload.copy_from_host(scales.data(), scales.size() * sizeof(std::uint16_t),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * groups *
                                           sizeof(std::uint16_t));
}

void patch_fp8_row(FixtureWeight& fixture, std::int32_t row, float factor) {
    std::vector<std::uint8_t> codes(g_hidden);
    for (std::int32_t k = 0; k < g_hidden; ++k) { codes[static_cast<std::size_t>(k)] = fp8_code(k); }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * g_hidden);
    if (fixture.weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        fixture.payload.copy_from_host(&factor, sizeof(factor),
                                       static_cast<std::size_t>(fixture.scale_offset) +
                                           static_cast<std::size_t>(row) * sizeof(factor));
        return;
    }
    const std::uint16_t scale = f32_to_bf16(factor);
    fixture.payload.copy_from_host(&scale, sizeof(scale),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * sizeof(scale));
}

std::vector<std::uint16_t> make_hidden() {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(g_hidden) * kMaxColumns);
    for (std::int32_t column = 0; column < kMaxColumns; ++column) {
        for (std::int32_t k = 0; k < g_hidden; ++k) {
            const float source = 0.25F + static_cast<float>(k & 7) * 0.125F +
                                 static_cast<float>(column % 17) * 0.0625F;
            const std::uint16_t bits                               = f32_to_bf16(source);
            hidden[static_cast<std::size_t>(column) * g_hidden + k] = bits;
        }
    }
    return hidden;
}

// Decode the actual represented signed code and stored scale, without staging BF16 casts.
std::vector<double> base_scores(QType qtype, const std::vector<std::uint16_t>& hidden) {
    std::vector<double> scores(18 * kMaxColumns);
    for (int factor = 1; factor <= 17; ++factor)
        for (int column = 0; column < kMaxColumns; ++column) {
            double sum = 0;
            for (int k = 0; k < g_hidden; ++k) {
                double weight;
                if (qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_F32) {
                    // The factors 1..17 are exact in both row words.
                    weight =
                        quantized_weight::detail::decode_e4m3fn(fp8_code(k)) *
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(factor))));
                } else if (qtype == QType::NVFP4) {
                    weight = k / 16 < factor ? quantized_weight::detail::decode_e2m1(nvfp4_code(k)) *
                                                   static_cast<double>(kNvfp4Multiplier)
                                             : 0.0;
                } else {
                    const int group = k / (qtype == QType::Q8_G32_FP16 ? 32 : 64);
                    const auto scale =
                        quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
                    weight = static_cast<double>(rowsplit_code(qtype, k)) *
                             quantized_weight::detail::f16_to_f32(scale);
                }
                sum += weight * bf16_to_f32(hidden[static_cast<std::size_t>(column) * g_hidden + k]);
            }
            scores[factor * kMaxColumns + column] = sum;
        }
    return scores;
}

template <std::size_t N>
std::vector<std::pair<float, std::int32_t>>
expected_order(const std::array<std::int32_t, N>& rows, const std::vector<std::int32_t>* id_map) {
    std::vector<std::pair<float, std::int32_t>> candidates;
    candidates.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const std::int32_t id = id_map == nullptr ? rows[index] : (*id_map)[rows[index]];
        candidates.emplace_back(factor_for(index), id);
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    candidates.resize(kTopK);
    return candidates;
}

int verify_invocation(const char* profile, std::int32_t columns, const Tensor& ids_tensor,
                      const Tensor& scores_tensor, const std::vector<double>& base_score,
                      const std::vector<std::pair<float, std::int32_t>>& expected) {
    const std::size_t count = static_cast<std::size_t>(kTopK) * columns;
    const auto ids          = from_device<std::int32_t>(ids_tensor.data, count);
    const auto scores       = from_device<float>(scores_tensor.data, count);
    std::vector<double> actual_scores(count);
    std::vector<double> reference_scores(count);
    int failures = 0;
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t rank = 0; rank < kTopK; ++rank) {
            const std::size_t offset       = static_cast<std::size_t>(column) * kTopK + rank;
            const std::int32_t expected_id = expected[rank].second;
            const double expected_score =
                base_score[static_cast<int>(expected[rank].first) * kMaxColumns + column];
            if (ids[offset] != expected_id) {
                std::cerr << profile << " U=" << columns << " column=" << column << " rank=" << rank
                          << " id got=" << ids[offset] << " expected=" << expected_id << '\n';
                ++failures;
            }
            actual_scores[offset]    = static_cast<double>(scores[offset]);
            reference_scores[offset] = expected_score;
        }
    }
    failures += verify_reduction(std::string(profile) + " U=" + std::to_string(columns) + " scores",
                                 actual_scores, reference_scores, kA16ScoreCriterion);
    return failures;
}

template <class Launch>
void replay_graph_twice(Launch&& launch, cudaStream_t stream) {
    cudaGraph_t graph         = nullptr;
    cudaGraphExec_t execution = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "linear_topk begin capture");
    launch(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "linear_topk end capture");
    cuda_check(cudaGraphInstantiate(&execution, graph, 0), "linear_topk instantiate graph");
    cuda_check(cudaGraphLaunch(execution, stream), "linear_topk first graph replay");
    cuda_check(cudaGraphLaunch(execution, stream), "linear_topk second graph replay");
    cuda_synchronize(stream);
    cuda_check(cudaGraphExecDestroy(execution), "linear_topk destroy graph execution");
    cuda_check(cudaGraphDestroy(graph), "linear_topk destroy graph");
}

std::vector<int> test_columns() {
    std::vector<int> result;
    for (int n = 1; n <= 120; ++n) result.push_back(n);
    for (int n : {121, 127, 128, 129, 257}) result.push_back(n);
    return result;
}

int verify_zero_ties(const FixtureWeight& fixture, const Tensor* id_map,
                     const std::vector<std::int32_t>* host_map) {
    constexpr int columns = 3;
    DeviceBuffer hidden(static_cast<std::size_t>(g_hidden) * columns * 2);
    hidden.fill(0);
    GuardedDeviceBuffer ids(kTopK * columns * 4), scores(kTopK * columns * 4);
    Tensor x(hidden.p, DType::BF16, {g_hidden, columns});
    Tensor out_ids(ids.data(), DType::I32, {kTopK, columns});
    Tensor out_scores(scores.data(), DType::FP32, {kTopK, columns});
    WorkspaceArena workspace(ops::linear_topk_workspace_capacity_bytes(
        fixture.weight.qtype, fixture.weight.n, g_hidden, columns, columns));
    if (id_map)
        ops::linear_topk(x, fixture.weight, *id_map, out_ids, out_scores, workspace, nullptr);
    else
        ops::linear_topk(x, fixture.weight, kValidRows, out_ids, out_scores, workspace, nullptr);
    cuda_synchronize();
    std::vector<int> expected;
    if (host_map) {
        expected = *host_map;
        std::sort(expected.begin(), expected.end());
        expected.resize(kTopK);
    } else
        for (int rank = 0; rank < kTopK; ++rank) expected.push_back(rank);
    const auto got_ids    = from_device<int>(ids.data(), kTopK * columns);
    const auto got_scores = from_device<float>(scores.data(), kTopK * columns);
    int failures          = 0;
    for (int i = 0; i < kTopK * columns; ++i)
        if (got_ids[i] != expected[i % kTopK] || got_scores[i] != 0) ++failures;
    if (failures) std::cerr << "linear_topk full-vocabulary zero tie failure\n";
    return failures + ids.verify_guards("zero-tie ids") + scores.verify_guards("zero-tie scores");
}

int run_full(QType qtype, const char* profile, const DeviceBuffer& hidden,
             const std::vector<double>& base_score) {
    FixtureWeight fixture = qtype == QType::Q8_G32_FP16 ? make_rowsplit(qtype, kFullRows)
                            : qtype == QType::NVFP4     ? make_nvfp4()
                                                        : make_fp8(qtype);
    const auto patch = [&](std::int32_t row, float factor) {
        if (qtype == QType::Q8_G32_FP16) {
            patch_rowsplit_row(fixture, qtype, row, factor);
        } else if (qtype == QType::NVFP4) {
            patch_nvfp4_row(fixture, row, static_cast<int>(factor));
        } else {
            patch_fp8_row(fixture, row, factor);
        }
    };
    for (std::size_t index = 0; index < kFullWinnerRows.size(); ++index) {
        patch(kFullWinnerRows[index], factor_for(index));
    }
    // A row past the valid rows that would win every column.
    patch(kFullRows - 1, 64.0F);

    const auto expected = expected_order(kFullWinnerRows, nullptr);
    const std::size_t capacity =
        ops::linear_topk_workspace_capacity_bytes(qtype, kFullRows, g_hidden, 1, kMaxColumns);
    GuardedDeviceBuffer graph_scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{graph_scratch.data(), graph_scratch.bytes()});
    DeviceBuffer ids(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    int failures = 0;
    for (int columns : test_columns()) {
        GuardedDeviceBuffer x(static_cast<std::size_t>(g_hidden) * columns * 2);
        GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
        GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
        cuda_check(cudaMemcpy(x.data(), hidden.p, x.bytes(), cudaMemcpyDeviceToDevice),
                   "copy input fixture");
        const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
        const auto exact  = ops::linear_topk_workspace_capacity_bytes(
            fixture.weight.qtype, fixture.weight.n, g_hidden, columns, columns);
        GuardedDeviceBuffer scratch(exact);
        WorkspaceArena point_workspace(DeviceSpan{scratch.data(), exact});
        Tensor hidden_tensor(x.data(), DType::BF16, {g_hidden, columns});
        Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
        out_ids.fill(0xcd);
        out_scores.fill(0xff);
        ops::linear_topk(hidden_tensor, fixture.weight, kValidRows, ids_tensor, scores_tensor,
                         point_workspace, nullptr);
        cuda_synchronize();
        failures +=
            verify_invocation(profile, columns, ids_tensor, scores_tensor, base_score, expected);
        failures += out_ids.verify_guards("ids tail");
        failures += out_scores.verify_guards("scores tail");
        failures += scratch.verify_guards("workspace tail");
        failures += x.verify_guards("hidden guards");
        if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
            std::cerr << "linear_topk modified hidden\n";
            ++failures;
        }
        if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
            std::cerr << "linear_topk workspace scope/peak failure\n";
            ++failures;
        }
    }

    for (int graph_columns : {1,  8,  9,  16, 17, 24, 25, 32,  33,  48,  49, 64,
                              65, 80, 81, 88, 89, 96, 97, 112, 113, 120, 129}) {
        Tensor graph_hidden(hidden.p, DType::BF16, {g_hidden, graph_columns});
        Tensor graph_ids(ids.p, DType::I32, {kTopK, graph_columns});
        Tensor graph_scores(scores.p, DType::FP32, {kTopK, graph_columns});
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "linear_topk create graph stream");
        replay_graph_twice(
            [&](cudaStream_t captured_stream) {
                ops::linear_topk(graph_hidden, fixture.weight, kValidRows, graph_ids, graph_scores,
                                 workspace, captured_stream);
            },
            stream);
        cuda_check(cudaStreamDestroy(stream), "linear_topk destroy graph stream");
        failures += verify_invocation(profile, graph_columns, graph_ids, graph_scores, base_score,
                                      expected);
    }
    failures += graph_scratch.verify_guards("graph workspace tail");
    failures += verify_zero_ties(fixture, nullptr, nullptr);
    return failures;
}

int run_q4(const DeviceBuffer& hidden, const std::vector<double>& base_score) {
    FixtureWeight fixture = make_rowsplit(QType::Q4_G64_FP16, kShortRows);
    for (std::size_t index = 0; index < kShortWinnerRows.size(); ++index) {
        patch_rowsplit_row(fixture, QType::Q4_G64_FP16, kShortWinnerRows[index], factor_for(index));
    }
    std::vector<std::int32_t> host_map(kShortRows);
    for (std::int32_t row = 0; row < kShortRows; ++row) { host_map[row] = kValidRows - 1 - row; }
    DeviceBuffer map(host_map.size() * sizeof(std::int32_t));
    map.copy_from_host(host_map.data(), map.bytes);
    const auto expected = expected_order(kShortWinnerRows, &host_map);

    const std::size_t capacity = ops::linear_topk_workspace_capacity_bytes(
        QType::Q4_G64_FP16, kShortRows, g_hidden, 1, kMaxColumns);
    GuardedDeviceBuffer graph_scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{graph_scratch.data(), graph_scratch.bytes()});
    DeviceBuffer ids(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    Tensor map_tensor(map.p, DType::I32, {kShortRows});
    int failures = 0;
    for (int columns : test_columns()) {
        GuardedDeviceBuffer x(static_cast<std::size_t>(g_hidden) * columns * 2);
        GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
        GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
        cuda_check(cudaMemcpy(x.data(), hidden.p, x.bytes(), cudaMemcpyDeviceToDevice),
                   "copy input fixture");
        const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
        const auto exact  = ops::linear_topk_workspace_capacity_bytes(
            fixture.weight.qtype, fixture.weight.n, g_hidden, columns, columns);
        GuardedDeviceBuffer scratch(exact);
        WorkspaceArena point_workspace(DeviceSpan{scratch.data(), exact});
        Tensor hidden_tensor(x.data(), DType::BF16, {g_hidden, columns});
        Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
        out_ids.fill(0xcd);
        out_scores.fill(0xff);
        ops::linear_topk(hidden_tensor, fixture.weight, map_tensor, ids_tensor, scores_tensor,
                         point_workspace, nullptr);
        cuda_synchronize();
        failures += verify_invocation("q4-optimized", columns, ids_tensor, scores_tensor,
                                      base_score, expected);
        failures += out_ids.verify_guards("ids tail");
        failures += out_scores.verify_guards("scores tail");
        failures += scratch.verify_guards("workspace tail");
        failures += x.verify_guards("hidden guards");
        if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
            std::cerr << "linear_topk modified hidden\n";
            ++failures;
        }
        if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
            std::cerr << "linear_topk workspace scope/peak failure\n";
            ++failures;
        }
    }

    for (int graph_columns : {1,  8,  9,  16, 17, 24, 25, 32,  33,  48,  49, 64,
                              65, 80, 81, 88, 89, 96, 97, 112, 113, 120, 129}) {
        Tensor graph_hidden(hidden.p, DType::BF16, {g_hidden, graph_columns});
        Tensor graph_ids(ids.p, DType::I32, {kTopK, graph_columns});
        Tensor graph_scores(scores.p, DType::FP32, {kTopK, graph_columns});
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "linear_topk create graph stream");
        replay_graph_twice(
            [&](cudaStream_t captured_stream) {
                ops::linear_topk(graph_hidden, fixture.weight, map_tensor, graph_ids, graph_scores,
                                 workspace, captured_stream);
            },
            stream);
        cuda_check(cudaStreamDestroy(stream), "linear_topk destroy graph stream");
        failures += verify_invocation("q4-optimized graph", graph_columns, graph_ids, graph_scores,
                                      base_score, expected);
    }
    failures += graph_scratch.verify_guards("graph workspace tail");
    failures += verify_zero_ties(fixture, &map_tensor, &host_map);
    if (from_device<std::int32_t>(map.p, host_map.size()) != host_map) {
        std::cerr << "linear_topk modified id map\n";
        ++failures;
    }
    return failures;
}

} // namespace

// logits_topk (candidates YK-01, the DFlash2 head without a fused head): every column's 16 largest FP32 logits of
// rows [0, valid_rows), descending, equal values by lower row, the logits themselves as scores. Exact oracle: a host
// sort of the same values. Values are drawn from few levels so ties are common; rows past valid_rows hold the
// largest values and must never appear. Row counts: a small head, the 131,072-row proposal head, the full head
// (248,077 valid of 248,320); column counts across one, several and two 128-column chunks.
int run_logits_topk(std::int32_t rows, std::int32_t valid_rows, int columns) {
    std::mt19937 rng(static_cast<std::uint32_t>(rows * 131 + columns));
    std::uniform_int_distribution<int> level(-40, 40);
    std::vector<float> host(static_cast<std::size_t>(rows) * columns);
    for (int c = 0; c < columns; ++c) {
        for (std::int32_t r = 0; r < rows; ++r) {
            host[static_cast<std::size_t>(c) * rows + r] = r < valid_rows ? 0.25F * static_cast<float>(level(rng)) : 1.0e6F;
        }
    }
    GuardedDeviceBuffer logits(host.size() * sizeof(float));
    cuda_check(cudaMemcpy(logits.data(), host.data(), logits.bytes(), cudaMemcpyHostToDevice), "copy logits");
    GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
    GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
    const std::size_t exact = ops::logits_topk_workspace_capacity_bytes(rows, columns, columns);
    GuardedDeviceBuffer scratch(exact);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), exact});
    Tensor logits_tensor(logits.data(), DType::FP32, {rows, columns});
    Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
    Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
    ops::logits_topk(logits_tensor, valid_rows, ids_tensor, scores_tensor, workspace, nullptr);
    cuda_synchronize();
    const auto ids    = from_device<std::int32_t>(out_ids.data(), static_cast<std::size_t>(kTopK) * columns);
    const auto scores = from_device<float>(out_scores.data(), static_cast<std::size_t>(kTopK) * columns);
    int failures = 0;
    std::vector<std::int32_t> order(static_cast<std::size_t>(valid_rows));
    for (int c = 0; c < columns && failures == 0; ++c) {
        const float* column = host.data() + static_cast<std::size_t>(c) * rows;
        for (std::int32_t r = 0; r < valid_rows; ++r) { order[static_cast<std::size_t>(r)] = r; }
        std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](std::int32_t a, std::int32_t b) {
            return column[a] != column[b] ? column[a] > column[b] : a < b;
        });
        for (int k = 0; k < kTopK; ++k) {
            const std::size_t at = static_cast<std::size_t>(c) * kTopK + k;
            if (ids[at] != order[static_cast<std::size_t>(k)] || scores[at] != column[order[static_cast<std::size_t>(k)]]) {
                std::cerr << "logits_topk rows " << rows << " valid " << valid_rows << " columns " << columns
                          << ": column " << c << " rank " << k << " gave " << ids[at] << " (" << scores[at]
                          << "), expected " << order[static_cast<std::size_t>(k)] << '\n';
                ++failures;
                break;
            }
        }
    }
    failures += out_ids.verify_guards("logits_topk ids tail");
    failures += out_scores.verify_guards("logits_topk scores tail");
    failures += scratch.verify_guards("logits_topk workspace tail");
    if (from_device<float>(logits.data(), host.size()) != host) {
        std::cerr << "logits_topk modified its logits\n";
        ++failures;
    }
    if (workspace.used() != 0 || workspace.peak_used() > exact) {
        std::cerr << "logits_topk workspace scope/peak failure\n";
        ++failures;
    }
    std::cout << "logits_topk rows " << rows << " valid " << valid_rows << " columns " << columns << ": "
              << (failures == 0 ? "exact" : "WRONG") << '\n';
    return failures;
}

INFERNIX_OP_TEST(logits_topk) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = 0;
        for (const int columns : {1, 2, 7, 16, 32}) { failures += run_logits_topk(1000, 777, columns); }
        for (const int columns : {1, 14, 129}) { failures += run_logits_topk(kShortRows, kShortRows, columns); }
        for (const int columns : {1, 7, 56}) { failures += run_logits_topk(kFullRows, kValidRows, columns); }
        // Inkling 2's DFlash2 shortlist (65,536 rows): one row's 7 drafts and four rows' 28.
        for (const int columns : {7, 28}) { failures += run_logits_topk(65536, 65536, columns); }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " logits_topk\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "logits_topk: " << error.what() << '\n';
        return 1;
    }
}

INFERNIX_OP_TEST(linear_topk) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const std::vector<std::uint16_t> host_hidden = make_hidden();
        DeviceBuffer hidden(host_hidden.size() * sizeof(std::uint16_t));
        hidden.copy_from_host(host_hidden.data(), hidden.bytes);

        int failures = 0;
        failures += run_full(QType::Q8_G32_FP16, "q8-full", hidden,
                             base_scores(QType::Q8_G32_FP16, host_hidden));
        failures += run_full(QType::FP8_E4M3FN_ROW_BF16, "fp8-full", hidden,
                             base_scores(QType::FP8_E4M3FN_ROW_BF16, host_hidden));
        failures += run_q4(hidden, base_scores(QType::Q4_G64_FP16, host_hidden));
        // NVIDIA's NVFP4-QAD 27B head (the DFlash2 full head): NVFP4 with an FP32 multiplier.
        failures += run_full(QType::NVFP4, "nvfp4-full", hidden, base_scores(QType::NVFP4, host_hidden));
        // Qwen3.5-122B-A10B's Q4 proposal head (--lm-head-draft).
        g_hidden = 3072;
        const std::vector<std::uint16_t> mid_hidden = make_hidden();
        DeviceBuffer mid(mid_hidden.size() * sizeof(std::uint16_t));
        mid.copy_from_host(mid_hidden.data(), mid.bytes);
        failures += run_q4(mid, base_scores(QType::Q4_G64_FP16, mid_hidden));
        // Its per-row FP8 head (dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4: FP32 row multipliers).
        failures += run_full(QType::FP8_E4M3FN_ROW_F32, "fp8-f32-full H=3072", mid,
                             base_scores(QType::FP8_E4M3FN_ROW_F32, mid_hidden));
        // Qwen3.8-Flash-Next's heads: the Q8 full head and the Q4 proposal head (--lm-head-draft).
        g_hidden = 2560;
        const std::vector<std::uint16_t> narrow_hidden = make_hidden();
        DeviceBuffer narrow(narrow_hidden.size() * sizeof(std::uint16_t));
        narrow.copy_from_host(narrow_hidden.data(), narrow.bytes);
        failures += run_full(QType::Q8_G32_FP16, "q8-full H=2560", narrow,
                             base_scores(QType::Q8_G32_FP16, narrow_hidden));
        failures += run_q4(narrow, base_scores(QType::Q4_G64_FP16, narrow_hidden));
        // Qwen4-35B-A3B's heads: the Q8 full head (Dense8) and the Q4 proposal head (--lm-head-draft).
        g_hidden = 2048;
        const std::vector<std::uint16_t> h35_hidden = make_hidden();
        DeviceBuffer h35(h35_hidden.size() * sizeof(std::uint16_t));
        h35.copy_from_host(h35_hidden.data(), h35.bytes);
        failures += run_full(QType::Q8_G32_FP16, "q8-full H=2048", h35, base_scores(QType::Q8_G32_FP16, h35_hidden));
        failures += run_q4(h35, base_scores(QType::Q4_G64_FP16, h35_hidden));
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_topk\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear_topk: " << error.what() << '\n';
        return 1;
    }
}
