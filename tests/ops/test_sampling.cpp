// Public-contract qualification for sample().
//
// The deterministic branch is checked exactly against an independent CPU
// argmax.  The stochastic branch is checked against one FP64 mathematical
// distribution oracle built from the BF16 or FP32 values represented at the
// public input.  The test never reproduces the device RNG algorithm or uses another
// production path as a golden.
#include "infernix/ops/sampling.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

struct Candidate {
    double adjusted = 0.0;
    int token       = 0;
};

struct Distribution {
    std::vector<int> tokens;
    std::vector<double> probabilities;
};

struct RunResult {
    std::vector<int> tokens;
    std::vector<std::vector<int>> counts;
    int integrity_failures = 0;
};

bool same_config(const ops::SamplingConfig& a, const ops::SamplingConfig& b) {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p &&
           a.min_p == b.min_p && a.presence_penalty == b.presence_penalty &&
           a.frequency_penalty == b.frequency_penalty && a.seed == b.seed &&
           a.token_counts == b.token_counts && a.mask.words == b.mask.words &&
           a.mask.stride == b.mask.stride && a.nonfinite == b.nonfinite && a.reasoning_close == b.reasoning_close &&
           a.reasoning_ends[0] == b.reasoning_ends[0] && a.reasoning_ends[1] == b.reasoning_ends[1] &&
           a.reasoning_withheld == b.reasoning_withheld;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

// The logits' bytes as the device reads them: the FP32 values, or each value's BF16 bits.
std::vector<std::uint8_t> logit_bytes(const std::vector<float>& values, DType dtype) {
    std::vector<std::uint8_t> bytes;
    if (dtype == DType::FP32) {
        bytes.resize(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
    } else {
        const std::vector<std::uint16_t> bits = bf16_bits(values);
        bytes.resize(bits.size() * sizeof(std::uint16_t));
        std::memcpy(bytes.data(), bits.data(), bytes.size());
    }
    return bytes;
}

std::vector<float> repeat_column(const std::vector<float>& column, int columns) {
    std::vector<float> logits(column.size() * static_cast<std::size_t>(columns));
    for (int t = 0; t < columns; ++t) {
        std::copy(column.begin(), column.end(),
                  logits.begin() + static_cast<std::ptrdiff_t>(t) * column.size());
    }
    return logits;
}

std::vector<int> greedy_oracle(const std::vector<float>& logits, int physical_rows,
                               int token_domain, int columns, const ops::SamplingConfig& config,
                               const std::vector<int>& counts) {
    std::vector<int> expected(static_cast<std::size_t>(columns));
    for (int t = 0; t < columns; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * physical_rows;
        int best               = 0;
        for (int token = 1; token < token_domain; ++token) {
            const auto adjusted = [&](int candidate) {
                const int count = counts[static_cast<std::size_t>(candidate)];
                return logits[base + candidate] - config.presence_penalty * (count > 0) -
                       config.frequency_penalty * count;
            };
            if (adjusted(token) > adjusted(best)) { best = token; }
        }
        expected[static_cast<std::size_t>(t)] = best;
    }
    return expected;
}

Distribution distribution_oracle(const std::vector<float>& column, int token_domain,
                                 const ops::SamplingConfig& config,
                                 const std::vector<int>* counts         = nullptr,
                                 const std::vector<std::uint32_t>* mask = nullptr) {
    std::vector<Candidate> candidates;
    candidates.reserve(token_domain);
    for (int token = 0; token < token_domain; ++token) {
        if (mask && !((*mask)[token / 32] & (1u << (token % 32)))) { continue; }
        const int count = counts == nullptr ? 0 : (*counts)[static_cast<std::size_t>(token)];
        double adjusted = static_cast<double>(column[static_cast<std::size_t>(token)]);
        if (count > 0) { adjusted -= static_cast<double>(config.presence_penalty); }
        adjusted -= static_cast<double>(config.frequency_penalty) * static_cast<double>(count);
        candidates.push_back({adjusted, token});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.adjusted != b.adjusted) { return a.adjusted > b.adjusted; }
        return a.token < b.token;
    });

    int cap = 20;
    if (config.top_k > 0 && config.top_k < 20) { cap = config.top_k; }
    cap = std::min(cap, static_cast<int>(candidates.size()));
    candidates.resize(static_cast<std::size_t>(cap));

    std::vector<double> weights(static_cast<std::size_t>(cap));
    const double max_scaled = candidates.front().adjusted / config.temperature;
    double total_weight     = 0.0;
    for (int rank = 0; rank < cap; ++rank) {
        const double weight = std::exp(
            candidates[static_cast<std::size_t>(rank)].adjusted / config.temperature - max_scaled);
        weights[static_cast<std::size_t>(rank)] = weight;
        total_weight += weight;
    }

    const bool use_min_p     = config.min_p > 0.0f;
    const bool use_top_p     = config.top_p < 1.0f;
    const double min_weight  = static_cast<double>(config.min_p) * weights.front();
    const double top_p_limit = static_cast<double>(config.top_p) * total_weight;
    double cumulative        = 0.0;
    int support              = 0;
    for (int rank = 0; rank < cap; ++rank) {
        if (use_min_p && weights[static_cast<std::size_t>(rank)] < min_weight) { break; }
        cumulative += weights[static_cast<std::size_t>(rank)];
        support = rank + 1;
        if (use_top_p && cumulative >= top_p_limit) { break; }
    }
    support = std::max(support, 1);

    Distribution out;
    out.tokens.reserve(static_cast<std::size_t>(support));
    out.probabilities.reserve(static_cast<std::size_t>(support));
    double kept_weight = 0.0;
    for (int rank = 0; rank < support; ++rank) {
        kept_weight += weights[static_cast<std::size_t>(rank)];
    }
    for (int rank = 0; rank < support; ++rank) {
        out.tokens.push_back(candidates[static_cast<std::size_t>(rank)].token);
        out.probabilities.push_back(weights[static_cast<std::size_t>(rank)] / kept_weight);
    }
    return out;
}

// sample()'s full_vocabulary_rows: declared when a row sets full_vocabulary, unless `declare_full` says otherwise.
bool any_full_vocabulary(const std::vector<ops::SamplingConfig>& configs) {
    return std::any_of(configs.begin(), configs.end(), [](const ops::SamplingConfig& c) { return c.full_vocabulary; });
}

RunResult run_batch(const std::vector<float>& logits, int physical_rows, int token_domain,
                    std::vector<ops::SamplingConfig> configs,
                    const std::vector<int>& logical_positions, int purpose,
                    const std::vector<std::vector<int>>& initial_counts = {},
                    DType logits_dtype = DType::BF16, std::optional<bool> declare_full = std::nullopt) {
    const int batch = static_cast<int>(configs.size());
    const bool full = declare_full.value_or(any_full_vocabulary(configs));
    if (batch <= 0 || logical_positions.size() != configs.size() ||
        logits.size() != static_cast<std::size_t>(physical_rows) * configs.size() ||
        (!initial_counts.empty() && initial_counts.size() != configs.size())) {
        throw std::invalid_argument("invalid sample batch fixture");
    }
    const std::vector<std::uint8_t> input_bytes = logit_bytes(logits, logits_dtype);
    DeviceBuffer device_logits                  = to_device(input_bytes);
    GuardedDeviceBuffer device_out(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    const std::vector<int> output_sentinel(static_cast<std::size_t>(batch), -777777);
    device_out.copy_from_host(output_sentinel.data(),
                              output_sentinel.size() * sizeof(std::int32_t));

    std::vector<std::unique_ptr<GuardedDeviceBuffer>> device_counts;
    if (!initial_counts.empty()) {
        device_counts.reserve(configs.size());
        for (std::size_t row = 0; row < configs.size(); ++row) {
            if (initial_counts[row].size() != static_cast<std::size_t>(token_domain)) {
                throw std::invalid_argument("invalid sample token-count fixture");
            }
            auto counts = std::make_unique<GuardedDeviceBuffer>(initial_counts[row].size() *
                                                                sizeof(std::int32_t));
            counts->copy_from_host(initial_counts[row].data(), counts->bytes());
            configs[row].token_counts = static_cast<std::int32_t*>(counts->data());
            device_counts.push_back(std::move(counts));
        }
    }
    const std::vector<ops::SamplingConfig> expected_configs = configs;
    DeviceBuffer device_configs                             = to_device(configs);
    DeviceBuffer device_positions                           = to_device(logical_positions);

    Tensor logits_tensor(device_logits.p, logits_dtype, {physical_rows, batch});
    Tensor out_tensor(device_out.data(), DType::I32, {batch});
    Tensor positions_tensor(device_positions.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::sampling_workspace_capacity_bytes(token_domain, batch, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::sample(logits_tensor, out_tensor, token_domain,
                static_cast<const ops::SamplingConfig*>(device_configs.p), positions_tensor,
                purpose, workspace, nullptr, full);
    cuda_synchronize();

    RunResult result;
    result.tokens = from_device<int>(device_out.data(), static_cast<std::size_t>(batch));
    result.integrity_failures += device_out.verify_guards("sample output");
    result.integrity_failures +=
        verify_exact("sample read-only logits",
                     from_device<std::uint8_t>(device_logits, input_bytes.size()), input_bytes);

    const std::vector<ops::SamplingConfig> actual_configs =
        from_device<ops::SamplingConfig>(device_configs, configs.size());
    for (std::size_t row = 0; row < configs.size(); ++row) {
        if (!same_config(actual_configs[row], expected_configs[row])) {
            std::cerr << "sample modified SamplingConfig row " << row << '\n';
            ++result.integrity_failures;
        }
    }
    result.integrity_failures += verify_exact(
        "sample read-only logical positions",
        from_device<std::int32_t>(device_positions, configs.size()), logical_positions);

    result.counts.reserve(device_counts.size());
    for (std::size_t row = 0; row < device_counts.size(); ++row) {
        result.counts.push_back(
            from_device<int>(device_counts[row]->data(), static_cast<std::size_t>(token_domain)));
        result.integrity_failures += device_counts[row]->verify_guards("sample token_counts");
    }
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "sample workspace query/execution high-water mismatch\n";
        ++result.integrity_failures;
    }
    return result;
}

RunResult run_homogeneous_batch(const std::vector<float>& logits, int physical_rows,
                                int token_domain, int batch, ops::SamplingConfig config,
                                int first_position, int purpose,
                                const std::vector<int>* initial_counts = nullptr,
                                DType logits_dtype = DType::BF16) {
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch), config);
    std::vector<int> positions(static_cast<std::size_t>(batch));
    for (int row = 0; row < batch; ++row) {
        positions[static_cast<std::size_t>(row)] = first_position + row;
    }
    std::vector<std::vector<int>> row_counts;
    if (initial_counts != nullptr) {
        row_counts.assign(static_cast<std::size_t>(batch), *initial_counts);
    }
    return run_batch(logits, physical_rows, token_domain, std::move(configs), positions, purpose,
                     row_counts, logits_dtype);
}

RunResult run_repeated(const std::vector<float>& column, int token_domain, int total, int batch,
                       ops::SamplingConfig config, int position, int purpose,
                       DType logits_dtype = DType::BF16) {
    if (batch <= 0 || total <= 0 || total % batch != 0) {
        throw std::invalid_argument("repeated sample count must be a positive batch multiple");
    }
    const int physical_rows                     = static_cast<int>(column.size());
    const std::vector<float> logits             = repeat_column(column, batch);
    const std::vector<std::uint8_t> input_bytes = logit_bytes(logits, logits_dtype);
    DeviceBuffer device_logits                  = to_device(input_bytes);
    GuardedDeviceBuffer collected(static_cast<std::size_t>(total) * sizeof(std::int32_t));
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch), config);
    const std::vector<ops::SamplingConfig> expected_configs = configs;
    DeviceBuffer device_configs                             = to_device(configs);
    std::vector<int> positions(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i) { positions[static_cast<std::size_t>(i)] = position + i; }
    DeviceBuffer device_positions = to_device(positions);

    Tensor logits_tensor(device_logits.p, logits_dtype, {physical_rows, batch});
    const std::size_t workspace_bytes =
        ops::sampling_workspace_capacity_bytes(token_domain, batch, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));

    for (int produced = 0; produced < total; produced += batch) {
        auto* out = static_cast<std::int32_t*>(collected.data()) + produced;
        auto* pos = static_cast<std::int32_t*>(device_positions.p) + produced;
        Tensor out_tensor(out, DType::I32, {batch});
        Tensor positions_tensor(pos, DType::I32, {batch});
        ops::sample(logits_tensor, out_tensor, token_domain,
                    static_cast<const ops::SamplingConfig*>(device_configs.p), positions_tensor,
                    purpose, workspace, nullptr, config.full_vocabulary);
    }
    cuda_synchronize();

    RunResult result;
    result.tokens = from_device<int>(collected.data(), static_cast<std::size_t>(total));
    result.integrity_failures += collected.verify_guards("sample repeated output");
    result.integrity_failures +=
        verify_exact("sample repeated read-only logits",
                     from_device<std::uint8_t>(device_logits, input_bytes.size()), input_bytes);
    const std::vector<ops::SamplingConfig> actual_configs =
        from_device<ops::SamplingConfig>(device_configs, configs.size());
    for (std::size_t row = 0; row < configs.size(); ++row) {
        if (!same_config(actual_configs[row], expected_configs[row])) {
            std::cerr << "sample repeated modified SamplingConfig row " << row << '\n';
            ++result.integrity_failures;
        }
    }
    result.integrity_failures +=
        verify_exact("sample repeated read-only logical positions",
                     from_device<std::int32_t>(device_positions, positions.size()), positions);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "sample repeated workspace query/execution high-water mismatch\n";
        ++result.integrity_failures;
    }
    return result;
}

int verify_distribution(const char* label, const std::vector<int>& samples,
                        const Distribution& expected) {
    std::vector<int> observed(expected.tokens.size(), 0);
    for (int token : samples) {
        const auto it = std::find(expected.tokens.begin(), expected.tokens.end(), token);
        if (it == expected.tokens.end()) {
            std::cerr << label << ": sampled token " << token << " outside oracle support\n";
            return 1;
        }
        ++observed[static_cast<std::size_t>(it - expected.tokens.begin())];
    }

    const double n              = static_cast<double>(samples.size());
    double max_standardized_gap = 0.0;
    for (std::size_t i = 0; i < expected.tokens.size(); ++i) {
        const double probability = expected.probabilities[i];
        const double frequency   = static_cast<double>(observed[i]) / n;
        const double sigma       = std::sqrt(probability * (1.0 - probability) / n);
        const double limit       = 7.0 * sigma + 2.0 / n;
        const double gap         = std::abs(frequency - probability);
        if (gap > limit) {
            std::cerr << label << ": token=" << expected.tokens[i] << " frequency=" << frequency
                      << " oracle=" << probability << " gap=" << gap << " limit=" << limit << '\n';
            return 1;
        }
        if (sigma > 0.0) { max_standardized_gap = std::max(max_standardized_gap, gap / sigma); }
    }
    std::cout << "    " << label << " FP64 distribution match (max z=" << max_standardized_gap
              << ")\n";
    return 0;
}

int greedy_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 8;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -9.0f);
    for (int row = 0; row < batch; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * physical_rows;
        int first              = (17 + 7919 * row) % token_domain;
        int second             = token_domain - 1 - ((31 + 65537 * row) % token_domain);
        if (second == first) { second = (first + 1) % token_domain; }
        if (second < first) { std::swap(first, second); }
        logits[base + first]             = row == 0 ? -0.0f : 16.0f + row;
        logits[base + second]            = row == 0 ? 0.0f : 16.0f + row;
        logits[base + token_domain]      = 100.0f;
        logits[base + physical_rows - 1] = 200.0f;
    }
    round_to_bf16(logits);

    std::vector<int> counts(static_cast<std::size_t>(token_domain), 0);
    counts[17] = 9;
    ops::SamplingConfig config;
    config.temperature       = 0.0f;
    config.top_k             = 1;
    config.top_p             = 0.01f;
    config.min_p             = 0.99f;
    config.presence_penalty  = 100.0f;
    config.frequency_penalty = 100.0f;
    config.seed              = 12345;

    const RunResult result = run_homogeneous_batch(logits, physical_rows, token_domain, batch,
                                                   config, 77, ops::kSamplePurposeDecode, &counts);
    int failures           = result.integrity_failures;
    failures +=
        verify_exact("sample greedy mathematical result", result.tokens,
                     greedy_oracle(logits, physical_rows, token_domain, batch, config, counts));
    for (std::size_t row = 0; row < result.counts.size(); ++row) {
        std::vector<int> expected_counts = counts;
        ++expected_counts[static_cast<std::size_t>(result.tokens[row])];
        failures += verify_exact("sample greedy increments selected token", result.counts[row],
                                 expected_counts);
    }
    return failures;
}

int deterministic_stochastic_contract() {
    std::vector<float> column = {5.0f, 4.5f, 4.0f, 3.0f, -1.0f};
    round_to_bf16(column);
    int failures = 0;

    struct Case {
        const char* label;
        float presence;
        float frequency;
        std::vector<int> counts;
    };

    const Case cases[] = {
        {"sample positive-temperature presence penalty", 1.0f, 0.0f, {1, 0, 0, 0, 0}},
        {"sample positive-temperature frequency penalty", 0.0f, 0.5f, {2, 0, 0, 0, 0}},
        {"sample adjusted-logit tie break", 0.5f, 0.0f, {1, 0, 0, 0, 0}},
    };
    for (const Case& test_case : cases) {
        ops::SamplingConfig config;
        config.temperature       = 0.8f;
        config.top_k             = 1;
        config.presence_penalty  = test_case.presence;
        config.frequency_penalty = test_case.frequency;
        config.seed              = 9981;
        const Distribution oracle =
            distribution_oracle(column, static_cast<int>(column.size()), config, &test_case.counts);
        RunResult result = run_homogeneous_batch(column, static_cast<int>(column.size()),
                                                 static_cast<int>(column.size()), 1, config, 11,
                                                 ops::kSamplePurposeDecode, &test_case.counts);

        std::vector<int> expected_counts = test_case.counts;
        ++expected_counts[static_cast<std::size_t>(oracle.tokens.front())];
        failures += result.integrity_failures;
        failures += verify_exact(test_case.label, result.tokens, {oracle.tokens.front()});
        failures += verify_exact("sample increments only selected token", result.counts.front(),
                                 expected_counts);
    }
    return failures;
}

// A row in open reasoning (SamplingConfig::reasoning_close): its end-of-turn tokens and its withheld token (the
// tool-call opener) take no probability, greedy and sampled alike, on the one-tile route (domain <= 256) and the
// multi-block one, FP32 and BF16 logits; a row without it, or whose ends or withheld token name other tokens, keeps
// them.
int reasoning_end_ban_contract() {
    int failures = 0;
    for (const int token_domain : {200, 248320}) {
        for (const DType dtype : {DType::BF16, DType::FP32}) {
            const int physical_rows = token_domain + 3;
            constexpr int batch     = 6;
            std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -8.0f);
            for (int row = 0; row < batch; ++row) {
                logits[static_cast<std::size_t>(row) * physical_rows + 7]   = 6.0f; // an end of turn, the best
                logits[static_cast<std::size_t>(row) * physical_rows + 20]  = 5.5f; // the withheld call opener
                logits[static_cast<std::size_t>(row) * physical_rows + 150] = 5.0f; // the second end, next
                logits[static_cast<std::size_t>(row) * physical_rows + 3]   = 4.0f; // the best other token
            }
            round_to_bf16(logits);
            std::vector<ops::SamplingConfig> configs(batch);
            for (auto& config : configs) {
                config.reasoning_close    = 11;
                config.reasoning_ends[0]  = 7;
                config.reasoning_ends[1]  = 150;
                config.reasoning_withheld = 20;
            }
            configs[1].temperature = 0.7f; // sampled, top-1: the best allowed token
            configs[1].top_k       = 1;
            configs[1].seed        = 9;
            configs[2].reasoning_close = -1; // no open reasoning
            configs[3].reasoning_ends[0] = 9; // only 150 is an end here
            configs[4].presence_penalty = 0.5f; // with a penalty too
            configs[5].reasoning_withheld = -1; // ends banned, nothing withheld
            const RunResult result = run_batch(logits, physical_rows, token_domain, std::move(configs),
                                               {1, 2, 3, 4, 5, 6}, ops::kSamplePurposeDecode, {}, dtype);
            failures += result.integrity_failures;
            failures += verify_exact("sample open-reasoning end-of-turn exclusion", result.tokens, {3, 3, 7, 7, 3, 20});
        }
    }
    return failures;
}

int heterogeneous_batch_contract() {
    constexpr int physical_rows = 260;
    constexpr int token_domain  = 257;
    constexpr int batch         = 4;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -8.0f);
    const auto set = [&](int row, int token, float value) {
        logits[static_cast<std::size_t>(row) * physical_rows + token] = value;
    };
    set(0, 5, 4.0f);
    set(0, 7, 3.0f);
    set(1, 11, 4.0f);
    set(1, 12, 3.0f);
    set(2, 13, 5.0f);
    set(2, 17, 4.5f);
    set(3, 19, 2.0f);
    set(3, 23, 2.0f);
    for (int row = 0; row < batch; ++row) { set(row, physical_rows - 1, 100.0f); }
    round_to_bf16(logits);

    std::vector<ops::SamplingConfig> configs(batch);
    configs[0].temperature      = 0.0f;
    configs[1].temperature      = 0.7f;
    configs[1].top_k            = 1;
    configs[1].seed             = 101;
    configs[2].temperature      = 0.7f;
    configs[2].top_k            = 1;
    configs[2].presence_penalty = 1.0f;
    configs[2].seed             = 202;
    configs[3].temperature      = 0.0f;

    std::vector<std::vector<int>> counts(batch, std::vector<int>(token_domain, 0));
    counts[0][5]           = 9;
    counts[2][13]          = 1;
    const RunResult result = run_batch(logits, physical_rows, token_domain, std::move(configs),
                                       {7, 103, 999, 41}, ops::kSamplePurposeDecode, counts);

    int failures = result.integrity_failures;
    failures += verify_exact("sample heterogeneous batch tokens", result.tokens, {5, 11, 17, 19});
    std::vector<std::vector<int>> expected = counts;
    for (int row = 0; row < batch; ++row) {
        ++expected[static_cast<std::size_t>(row)]
                  [static_cast<std::size_t>(result.tokens[static_cast<std::size_t>(row)])];
    }
    for (int row = 0; row < batch; ++row) {
        failures += verify_exact("sample heterogeneous batch isolated token counts",
                                 result.counts[static_cast<std::size_t>(row)],
                                 expected[static_cast<std::size_t>(row)]);
    }
    return failures;
}

int filtered_distribution_contract() {
    std::vector<float> column = {3.0f, 2.7f,  2.7f,  2.1f,  1.5f,  0.7f,
                                 0.1f, -0.4f, -1.0f, -2.0f, -3.0f, -4.0f};
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 0.75f;
    config.top_k       = 6;
    config.top_p       = 0.86f;
    config.min_p       = 0.12f;
    config.seed        = 20260726;

    const Distribution oracle =
        distribution_oracle(column, static_cast<int>(column.size()), config);
    if (oracle.tokens.size() < 2 || oracle.tokens.size() >= 6) {
        std::cerr << "filtered distribution fixture did not exercise both filters\n";
        return 1;
    }

    constexpr int samples  = 16384;
    const RunResult result = run_repeated(column, static_cast<int>(column.size()), samples, 8,
                                          config, 400, ops::kSamplePurposeDecode);
    return result.integrity_failures +
           verify_distribution("sample top-k/top-p/min-p", result.tokens, oracle);
}

int capped_distribution_contract() {
    std::vector<float> column(24, 0.0f);
    for (int token = 0; token < 24; ++token) {
        column[static_cast<std::size_t>(token)] = 2.0f - 0.1f * token;
    }
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 1.1f;
    config.top_k       = 64;
    config.seed        = 884422;

    const Distribution oracle =
        distribution_oracle(column, static_cast<int>(column.size()), config);
    if (oracle.tokens.size() != 20) {
        std::cerr << "top-k cap oracle fixture has unexpected support\n";
        return 1;
    }

    constexpr int samples  = 16384;
    const RunResult result = run_repeated(column, static_cast<int>(column.size()), samples, 8,
                                          config, 900, ops::kSamplePurposePrefill);
    return result.integrity_failures +
           verify_distribution("sample top-k public cap", result.tokens, oracle);
}

// A tie at the support's edge keeps the lower id, as the speculative verifier's target support does
// (FlashInfer #7921: a verifier that accepted a token tied with the boundary token): at the
// 20-candidate cap, and inside the top-p cut.
int tied_boundary_distribution_contract() {
    int failures = 0;
    {
        // Ids 5 and 20 tie at ranks 19 and 20; the 19 other leading ids are all larger.
        std::vector<float> column(24, -2.0f);
        int rank = 0;
        for (int token = 0; token < 20; ++token) {
            if (token != 5) { column[static_cast<std::size_t>(token)] = 2.0f - 0.1f * static_cast<float>(rank++); }
        }
        column[5] = column[20] = 0.0f;
        round_to_bf16(column);
        ops::SamplingConfig config;
        config.temperature = 1.0f;
        config.top_k       = 64;
        config.top_p       = 1.0f;
        config.seed        = 20261030;
        const Distribution oracle = distribution_oracle(column, static_cast<int>(column.size()), config);
        const auto has = [&](int token) {
            return std::find(oracle.tokens.begin(), oracle.tokens.end(), token) != oracle.tokens.end();
        };
        if (oracle.tokens.size() != 20 || !has(5) || has(20)) {
            std::cerr << "top-k tie fixture did not put the tie at the cap\n";
            return 1;
        }
        const RunResult result = run_repeated(column, static_cast<int>(column.size()), 16384, 8, config, 910,
                                              ops::kSamplePurposeDecode);
        failures += result.integrity_failures + verify_distribution("sample top-k cap tie", result.tokens, oracle);
    }
    {
        // Ids 1 and 3 tie after id 0; the top-p cut falls between them.
        std::vector<float> column(8, -3.0f);
        column[0] = 2.0f;
        column[1] = column[3] = 1.0f;
        round_to_bf16(column);
        ops::SamplingConfig config;
        config.temperature = 1.0f;
        config.top_k       = 64;
        config.top_p       = 0.65f;
        config.seed        = 20261031;
        const Distribution oracle = distribution_oracle(column, static_cast<int>(column.size()), config);
        if (oracle.tokens != std::vector<int>{0, 1}) {
            std::cerr << "top-p tie fixture did not cut inside the tie\n";
            return failures + 1;
        }
        const RunResult result = run_repeated(column, static_cast<int>(column.size()), 16384, 8, config, 920,
                                              ops::kSamplePurposeDecode);
        failures += result.integrity_failures + verify_distribution("sample top-p cut tie", result.tokens, oracle);
    }
    return failures;
}

// RX-09: at a positive temperature so low that the top logit over it overflows (1.2e-38, and the smallest subnormal),
// two tied best tokens still share the draws and nothing is flagged non-finite, on the CDF and the Gumbel routes of the
// capped support. The scaled normalizer made every weight NaN there: the CDF fell to the last retained token (id 3)
// and Gumbel-max to the first.
// RX-113: the same at a finite scaled maximum whose float step is coarse. Tied logits of 19 or 23 (not a power of two,
// so v / T rounds) at T 1e-9 left m's rounding error (-512 for 19) in every contracted weight, each then 0: the CDF
// drew the third token (8 logits below the best) every time and Gumbel-max the first. 16 rounds exactly and passed.
// BF16 and FP32 storage, a 24-row column (the one-tile route) and the real vocabulary (the multi-block route, the
// padding rows past the domain at +100).
int low_temperature_tie_contract() {
    int failures = 0;
    struct Case {
        float best;
        float temperature;
        bool vocabulary;
        DType dtype;
        const char* name;
    };
    const Case cases[] = {
        {16.0f, 1.2e-38f, false, DType::BF16, "T 1.2e-38"},
        {16.0f, std::numeric_limits<float>::denorm_min(), false, DType::BF16, "subnormal T"},
        {19.0f, 1e-9f, false, DType::BF16, "19, T 1e-9"},
        {23.0f, 1e-9f, false, DType::BF16, "23, T 1e-9"},
        {19.0f, 1.1e-9f, false, DType::FP32, "19, T 1.1e-9, FP32"},
        {19.0f, 1e-9f, true, DType::BF16, "19, T 1e-9, real vocabulary"},
        {23.0f, 1e-9f, true, DType::FP32, "23, T 1e-9, real vocabulary, FP32"},
    };
    for (const Case& c : cases) {
        constexpr int kPhysicalRows = 248320;
        constexpr int kTokenDomain  = 248077;
        std::vector<float> column(c.vocabulary ? kPhysicalRows : 24, c.vocabulary ? -50.0f : -8.0f);
        const int domain = c.vocabulary ? kTokenDomain : static_cast<int>(column.size());
        for (std::size_t row = static_cast<std::size_t>(domain); row < column.size(); ++row) { column[row] = 100.0f; }
        column[1] = column[2] = c.best;
        column[3]             = c.best - 8.0f;
        for (const bool gumbel : {false, true}) {
            GuardedDeviceBuffer flag(sizeof(std::int32_t));
            const int zero = 0;
            flag.copy_from_host(&zero, sizeof(zero));
            ops::SamplingConfig config;
            config.temperature = c.temperature;
            config.top_k       = 3;
            config.top_p       = 1.0f;
            config.gumbel_max  = gumbel;
            config.seed        = 20261213;
            config.nonfinite   = static_cast<std::int32_t*>(flag.data());
            const Distribution oracle = distribution_oracle(column, domain, config);
            const std::string label   = std::string("low temperature tie, ") + (gumbel ? "Gumbel, " : "CDF, ") + c.name;
            const RunResult r =
                run_repeated(column, domain, 4096, 8, config, 700, ops::kSamplePurposeDecode, c.dtype);
            failures += r.integrity_failures + verify_distribution(label.c_str(), r.tokens, oracle);
            failures += verify_exact((label + ": no flag").c_str(), from_device<int>(flag.data(), 1),
                                     std::vector<int>{0});
        }
    }
    return failures;
}

int real_shape_distribution_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    std::vector<float> column(physical_rows, -20.0f);
    const int ids[]      = {17, 7919, 65537, 200003};
    const float logits[] = {3.0f, 2.0f, 1.0f, 0.0f};
    for (int i = 0; i < 4; ++i) { column[ids[i]] = logits[i]; }
    column[token_domain]      = 100.0f;
    column[physical_rows - 1] = 200.0f;
    round_to_bf16(column);

    ops::SamplingConfig config;
    config.temperature        = 1.0f;
    config.top_k              = 4;
    config.seed               = 7654321;
    const Distribution oracle = distribution_oracle(column, token_domain, config);

    constexpr int samples = 4096;
    RunResult result =
        run_repeated(column, token_domain, samples, 8, config, 2000, ops::kSamplePurposeDecode);
    return result.integrity_failures +
           verify_distribution("sample real token-domain B=8", result.tokens, oracle);
}

// FP32 logits at the real vocabulary, greedy (the multi-block route): each row's two leaders differ
// by 2^-12, far below BF16's step at 16-23 (2^-3) and exact in FP32, the higher id the larger in half
// the rows, so they would tie in BF16. The FP32 argmax wins, and the frequency penalty applies to the
// FP32 values (row 3's larger leader falls below the other).
int fp32_greedy_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 8;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -9.0f);
    std::vector<int> counts(static_cast<std::size_t>(token_domain), 0);
    for (int row = 0; row < batch; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * physical_rows;
        const int low          = (17 + 7919 * row) % (token_domain / 2);
        const int high         = token_domain / 2 + (31 + 65537 * row) % (token_domain / 2);
        const float leader     = 16.0f + static_cast<float>(row);
        logits[base + low]     = row % 2 == 0 ? leader : leader + 0x1p-12f;
        logits[base + high]    = row % 2 == 0 ? leader + 0x1p-12f : leader;
        if (row == 3) { counts[static_cast<std::size_t>(low)] = 1; }
        logits[base + token_domain]      = 100.0f;
        logits[base + physical_rows - 1] = 200.0f;
    }
    ops::SamplingConfig config;
    config.temperature       = 0.0f;
    config.frequency_penalty = 0x1p-11f;
    config.seed              = 2468;

    const RunResult result = run_homogeneous_batch(logits, physical_rows, token_domain, batch, config, 91,
                                                   ops::kSamplePurposeDecode, &counts, DType::FP32);
    const std::vector<int> expected = greedy_oracle(logits, physical_rows, token_domain, batch, config, counts);
    std::vector<float> rounded      = logits;
    round_to_bf16(rounded);
    int failures = result.integrity_failures;
    if (greedy_oracle(rounded, physical_rows, token_domain, batch, config, counts) == expected) {
        std::cerr << "sample FP32 greedy fixture: the leaders do not tie in BF16\n";
        ++failures;
    }
    return failures + verify_exact("sample FP32 greedy mathematical result", result.tokens, expected);
}

// FP32 logits at the real vocabulary, sampled (the multi-block route): the FP64 distribution of the
// FP32 values, leaders closer than a BF16 step.
int fp32_distribution_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    std::vector<float> column(physical_rows, -20.0f);
    const int ids[]      = {17, 7919, 65537, 200003, 248076};
    const float logits[] = {3.0f, 3.0f + 0x1p-9f, 2.0f, 1.0f + 0x1p-10f, 1.0f};
    for (int i = 0; i < 5; ++i) { column[ids[i]] = logits[i]; }
    column[token_domain]      = 100.0f;
    column[physical_rows - 1] = 200.0f;

    ops::SamplingConfig config;
    config.temperature        = 1.0f;
    config.top_k              = 5;
    config.seed               = 1357911;
    const Distribution oracle = distribution_oracle(column, token_domain, config);

    constexpr int samples = 4096;
    int failures          = 0;
    for (const int batch : {1, 8}) {
        RunResult result = run_repeated(column, token_domain, samples, batch, config, 3000 + batch,
                                        ops::kSamplePurposeDecode, DType::FP32);
        failures += result.integrity_failures +
                    verify_distribution(batch == 1 ? "sample FP32 real token-domain B=1"
                                                   : "sample FP32 real token-domain B=8",
                                        result.tokens, oracle);
    }
    return failures;
}

// Candidates RX-176: twelve tied logits and one far below them (its weight exp(-200) underflows to 0) with top_k 13,
// top_p 1 and min_p 0: the normalised twelve sum to 0.999999881 in FP32, and the top 24-bit draw (0.99999994, seed
// 9230397 at decode position 700) fell through the inverse CDF to the support's last entry, the zero-weight token 12.
// A zero-weight entry is never drawn, on the one-tile and the real-vocabulary routes, BF16 and FP32.
int zero_weight_tail_contract() {
    int failures = 0;
    for (const bool vocabulary : {false, true}) {
        for (const DType dtype : {DType::BF16, DType::FP32}) {
            constexpr int kPhysicalRows = 248320;
            constexpr int kTokenDomain  = 248077;
            std::vector<float> column(vocabulary ? kPhysicalRows : 24, -300.0f);
            const int domain = vocabulary ? kTokenDomain : static_cast<int>(column.size());
            for (std::size_t row = static_cast<std::size_t>(domain); row < column.size(); ++row) { column[row] = 100.0f; }
            for (int token = 0; token < 12; ++token) { column[static_cast<std::size_t>(token)] = 0.0f; }
            column[12] = -200.0f;
            ops::SamplingConfig config;
            config.temperature = 1.0f;
            config.top_k       = 13;
            config.top_p       = 1.0f;
            config.min_p       = 0.0f;
            config.seed        = 9230397;
            const RunResult r  = run_repeated(column, domain, 1, 1, config, 700, ops::kSamplePurposeDecode, dtype);
            const std::string label = std::string("zero-weight tail, ") + (vocabulary ? "real vocabulary, " : "24 rows, ") +
                                      (dtype == DType::FP32 ? "FP32" : "BF16");
            failures += r.integrity_failures;
            if (r.tokens.size() != 1 || r.tokens[0] < 0 || r.tokens[0] >= 12) {
                std::cerr << label << ": the top draw took token " << (r.tokens.empty() ? -1 : r.tokens[0])
                          << ", not one of the twelve with mass\n";
                ++failures;
            }
        }
    }
    return failures;
}

int rng_key_contract() {
    std::vector<float> column = {0.0f, 0.0f};
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 1.0f;
    config.top_k       = 2;
    config.seed        = 424242;

    constexpr int samples = 128;
    const RunResult baseline =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposeDecode);
    const RunResult repeat =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposeDecode);
    const RunResult rechunked =
        run_repeated(column, 2, samples, 1, config, 100, ops::kSamplePurposeDecode);
    const RunResult shifted =
        run_repeated(column, 2, samples, 8, config, 101, ops::kSamplePurposeDecode);
    const RunResult other_purpose =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposePrefill);
    ops::SamplingConfig other_seed_config = config;
    ++other_seed_config.seed;
    const RunResult other_seed =
        run_repeated(column, 2, samples, 8, other_seed_config, 100, ops::kSamplePurposeDecode);

    int failures = baseline.integrity_failures + repeat.integrity_failures +
                   rechunked.integrity_failures + shifted.integrity_failures +
                   other_purpose.integrity_failures + other_seed.integrity_failures;
    failures += verify_exact("sample identical counter key is reproducible", repeat.tokens,
                             baseline.tokens);
    failures += verify_exact("sample RNG does not depend on compact row", rechunked.tokens,
                             baseline.tokens);
    failures += verify_exact("sample position selects the corresponding counter",
                             std::vector<int>(shifted.tokens.begin(), shifted.tokens.end() - 1),
                             std::vector<int>(baseline.tokens.begin() + 1, baseline.tokens.end()));
    if (other_purpose.tokens == baseline.tokens) {
        std::cerr << "sample purpose did not separate the counter stream\n";
        ++failures;
    }
    if (other_seed.tokens == baseline.tokens) {
        std::cerr << "sample seed did not separate the counter stream\n";
        ++failures;
    }
    return failures;
}

int workspace_route_boundary_contract() {
    constexpr int token_domain = 257;
    constexpr int batch        = 8;
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * batch, 0.0f);
    const RunResult result =
        run_homogeneous_batch(logits, token_domain, token_domain, batch, ops::SamplingConfig{}, 0,
                              ops::kSamplePurposeDecode);
    int failures = result.integrity_failures;
    failures +=
        verify_exact("sample workspace route boundary", result.tokens, std::vector<int>(batch, 0));
    return failures;
}

int grammar_mask_contract() {
    int failures = 0;
    for (int domain : {64, 257, 248077}) {
        // Legal candidates rank below the unmasked top-20. Only two legal tokens remain.
        std::vector<float> column(domain + 3, 10.0f);
        column[domain - 1] = 1.0f;
        column[domain - 2] = 0.0f;
        std::vector<std::uint32_t> mask((domain + 31) / 32, 0);
        for (int token : {domain - 1, domain - 2}) mask[token / 32] |= 1u << (token % 32);
        auto device_mask = to_device(mask);
        ops::SamplingConfig config;
        config.mask       = {static_cast<const std::uint32_t*>(device_mask.p),
                             static_cast<int>(mask.size())};
        const auto greedy = run_homogeneous_batch(repeat_column(column, 8), domain + 3, domain, 8,
                                                  config, 0, ops::kSamplePurposeDecode);
        failures += greedy.integrity_failures;
        failures += verify_exact("masked greedy", greedy.tokens, std::vector<int>(8, domain - 1));
        config.temperature = 0.75f;
        config.seed        = 713179;
        const auto oracle  = distribution_oracle(column, domain, config, nullptr, &mask);
        const auto sampled =
            run_repeated(column, domain, 4096, 8, config, 100, ops::kSamplePurposeDecode);
        failures += sampled.integrity_failures;
        failures += verify_distribution("masked distribution", sampled.tokens, oracle);
    }
    return failures;
}

// A row without a finite selection (an all-NaN column, an infinite greedy winner, a sampled column
// with no finite candidate) sets its SamplingConfig::nonfinite flag and publishes token 0, on the
// single-block route and on the real-vocabulary multi-block route; finite rows of the same launch
// keep their oracle tokens and leave their flags clear. The Op never traps.
int nonfinite_contract() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct Shape {
        int physical_rows;
        int token_domain;
    };
    int failures = 0;
    for (const Shape shape : {Shape{64, 64}, Shape{248320, 248077}}) {
        constexpr int batch = 5;
        const int rows      = shape.physical_rows;
        const int domain    = shape.token_domain;
        std::vector<float> logits(static_cast<std::size_t>(rows) * batch, -4.0f);
        const auto at = [&](int row, int token) -> float& {
            return logits[static_cast<std::size_t>(row) * rows + token];
        };
        const int greedy_token  = domain / 3;
        const int sampled_token = domain - 5;
        at(0, greedy_token) = 6.0f; // greedy, finite
        for (int token = 0; token < rows; ++token) {
            at(1, token) = nan; // greedy, every logit NaN
            at(2, token) = nan; // sampled, no finite candidate
        }
        at(3, sampled_token) = 6.0f; // sampled top-1, finite
        at(4, 7)             = inf;  // greedy, an infinite winner
        if (rows > domain) {
            at(0, domain) = 100.0f; // rows past the token domain take no part
            at(3, domain) = 100.0f;
        }

        std::vector<ops::SamplingConfig> configs(batch);
        configs[2].temperature = 0.8f;
        configs[2].top_k       = 4;
        configs[2].seed        = 31337;
        configs[3].temperature = 0.8f;
        configs[3].top_k       = 1;
        configs[3].seed        = 4242;

        const std::vector<std::uint16_t> input_bits = bf16_bits(logits);
        DeviceBuffer device_logits                  = to_device(input_bits);
        GuardedDeviceBuffer device_out(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
        GuardedDeviceBuffer device_flags(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
        const std::vector<int> zeros(static_cast<std::size_t>(batch), 0);
        const std::vector<int> sentinel(static_cast<std::size_t>(batch), -777777);
        device_out.copy_from_host(sentinel.data(), sentinel.size() * sizeof(std::int32_t));
        device_flags.copy_from_host(zeros.data(), zeros.size() * sizeof(std::int32_t));
        for (int row = 0; row < batch; ++row) {
            configs[static_cast<std::size_t>(row)].nonfinite =
                static_cast<std::int32_t*>(device_flags.data()) + row;
        }
        DeviceBuffer device_configs = to_device(configs);
        const std::vector<int> positions{3, 5, 7, 9, 11};
        DeviceBuffer device_positions = to_device(positions);

        Tensor logits_tensor(device_logits.p, DType::BF16, {rows, batch});
        Tensor out_tensor(device_out.data(), DType::I32, {batch});
        Tensor positions_tensor(device_positions.p, DType::I32, {batch});
        const std::size_t workspace_bytes =
            ops::sampling_workspace_capacity_bytes(domain, batch, batch);
        WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
        ops::sample(logits_tensor, out_tensor, domain,
                    static_cast<const ops::SamplingConfig*>(device_configs.p), positions_tensor,
                    ops::kSamplePurposeDecode, workspace, nullptr);
        cuda_synchronize();

        failures += verify_exact("sample non-finite rows publish token 0, finite rows the oracle",
                                 from_device<int>(device_out.data(), batch),
                                 {greedy_token, 0, 0, sampled_token, 0});
        failures += verify_exact("sample non-finite flags mark exactly the failed rows",
                                 from_device<int>(device_flags.data(), batch), {0, 1, 1, 0, 1});
        failures += device_out.verify_guards("sample non-finite output");
        failures += device_flags.verify_guards("sample non-finite flags");
    }
    return failures;
}

// RX-426: greedy NaN policy. A NaN score never wins; among the other scores the larger wins, ties to the lowest id,
// +inf above every finite value and -inf below; a row whose best non-NaN score is not finite (no non-NaN score, or an
// infinity) publishes token 0 and sets its nonfinite flag. The same rows give the same tokens alone (the multi-block
// route at this vocabulary) and in a 17-row launch (the single-block route), for both logit dtypes, with either NaN sign,
// and through a grammar mask and penalties.
struct NanCase {
    const char* label;
    float fill;
    std::vector<std::pair<int, float>> sets;
    int stripes = 0; // 1: every third token is a NaN of alternating sign before `sets` apply
    std::vector<int> allowed; // a grammar mask of exactly these tokens when not empty
    float presence  = 0.0f;
    std::vector<int> counted; // tokens with a count of 1
};

int nan_policy_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    const float pos_nan = std::numeric_limits<float>::quiet_NaN();
    const float neg_nan = [] {
        const std::uint32_t bits = 0xffc00000u;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<NanCase> cases = {
        {"+NaN beside finite", -4.0f, {{0, pos_nan}, {100, 1.0f}, {200, 0.5f}}},
        {"-NaN beside finite", -4.0f, {{0, neg_nan}, {248076, neg_nan}, {100, 1.0f}, {200, 0.5f}}},
        {"NaN stripes, finite tie", -4.0f, {{200001, 6.0f}, {150000, 6.0f}, {248074, 6.0f}}, 1},
        {"finite tie after a NaN", -4.0f, {{299, pos_nan}, {300, 3.0f}, {70000, 3.0f}}},
        {"+inf beside NaN", -4.0f, {{5, pos_nan}, {1234, inf}, {2000, 9.0f}}},
        {"-inf field, one finite", -inf, {{5, pos_nan}, {70001, neg_nan}, {777, -1000.0f}}},
        {"all NaN", pos_nan, {{3, neg_nan}, {248076, neg_nan}, {70000, neg_nan}}},
        {"-inf field and NaN", -inf, {{5, pos_nan}, {248076, neg_nan}}},
        {"NaN at the domain's last token", -4.0f, {{248076, pos_nan}, {248075, 2.0f}}},
        {"zeros tie beside NaN", -4.0f, {{5, pos_nan}, {900, 0.0f}, {400, -0.0f}}},
        {"mask: NaN and finite allowed", -4.0f, {{5, pos_nan}, {100, 1.0f}, {200, 2.0f}, {300, 50.0f}}, 0, {5, 100, 200}},
        {"mask: only a NaN allowed", -4.0f, {{5, neg_nan}, {100, 1.0f}}, 0, {5}},
        {"penalty: NaN and finite", -4.0f, {{5, pos_nan}, {100, 3.0f}, {200, 2.5f}}, 0, {}, 1.0f, {100}},
    };

    struct Expected {
        int token;
        int flag;
    };
    const auto build = [&](const NanCase& c) {
        std::vector<float> column(static_cast<std::size_t>(physical_rows), c.fill);
        for (int v = 0; v < token_domain; ++v) {
            if (c.stripes != 0 && v % 3 != 2) { column[static_cast<std::size_t>(v)] = v % 3 == 0 ? pos_nan : neg_nan; }
        }
        for (const auto& [token, value] : c.sets) { column[static_cast<std::size_t>(token)] = value; }
        for (int v = token_domain; v < physical_rows; ++v) { column[static_cast<std::size_t>(v)] = 100.0f; }
        round_to_bf16(column);
        return column;
    };
    // The independent oracle: scan the non-NaN scores, larger wins, the lowest id on a tie.
    const auto oracle = [&](const NanCase& c, const std::vector<float>& column) {
        int best    = -1;
        double top  = 0.0;
        for (int v = 0; v < token_domain; ++v) {
            double score = column[static_cast<std::size_t>(v)];
            if (!c.allowed.empty() && std::find(c.allowed.begin(), c.allowed.end(), v) == c.allowed.end()) {
                score = -std::numeric_limits<double>::infinity();
            } else if (std::find(c.counted.begin(), c.counted.end(), v) != c.counted.end()) {
                score -= c.presence;
            }
            if (std::isnan(score)) { continue; }
            if (best < 0 || score > top) {
                best = v;
                top  = score;
            }
        }
        return best >= 0 && std::isfinite(top) ? Expected{best, 0} : Expected{0, 1};
    };

    int failures = 0;
    for (const DType dtype : {DType::FP32, DType::BF16}) {
        const char* dtype_name = dtype == DType::FP32 ? "FP32" : "BF16";
        for (const int rows : {1, 17}) {
            // 1: each case alone; 17: the cases cycled over 17 rows of one launch.
            const int launches = rows == 1 ? static_cast<int>(cases.size()) : 1;
            for (int launch = 0; launch < launches; ++launch) {
                std::vector<float> logits;
                std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(rows));
                std::vector<std::vector<int>> counts(static_cast<std::size_t>(rows),
                                                     std::vector<int>(static_cast<std::size_t>(token_domain), 0));
                std::vector<DeviceBuffer> masks;
                std::vector<Expected> expected;
                GuardedDeviceBuffer flags(static_cast<std::size_t>(rows) * sizeof(std::int32_t));
                const std::vector<int> zeros(static_cast<std::size_t>(rows), 0);
                flags.copy_from_host(zeros.data(), zeros.size() * sizeof(std::int32_t));
                masks.reserve(static_cast<std::size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    const NanCase& c = cases[static_cast<std::size_t>(rows == 1 ? launch : r % static_cast<int>(cases.size()))];
                    const std::vector<float> column = build(c);
                    logits.insert(logits.end(), column.begin(), column.end());
                    expected.push_back(oracle(c, column));
                    ops::SamplingConfig& config = configs[static_cast<std::size_t>(r)];
                    config.nonfinite            = static_cast<std::int32_t*>(flags.data()) + r;
                    config.presence_penalty     = c.presence;
                    for (const int token : c.counted) { counts[static_cast<std::size_t>(r)][static_cast<std::size_t>(token)] = 1; }
                    if (!c.allowed.empty()) {
                        std::vector<std::uint32_t> words((token_domain + 31) / 32, 0);
                        for (const int token : c.allowed) { words[static_cast<std::size_t>(token / 32)] |= 1u << (token % 32); }
                        masks.push_back(to_device(words));
                        config.mask = {static_cast<const std::uint32_t*>(masks.back().p), static_cast<int>(words.size())};
                    }
                }
                std::vector<int> positions(static_cast<std::size_t>(rows));
                for (int r = 0; r < rows; ++r) { positions[static_cast<std::size_t>(r)] = 3 + r; }
                const RunResult result = run_batch(logits, physical_rows, token_domain, configs, positions,
                                                   ops::kSamplePurposeDecode, counts, dtype);
                failures += result.integrity_failures;
                std::vector<int> want_tokens;
                std::vector<int> want_flags;
                for (const Expected& e : expected) {
                    want_tokens.push_back(e.token);
                    want_flags.push_back(e.flag);
                }
                std::ostringstream label;
                label << "sample greedy NaN policy " << dtype_name << ' ' << rows << " row(s)";
                if (rows == 1) { label << ": " << cases[static_cast<std::size_t>(launch)].label; }
                failures += verify_exact((label.str() + " tokens").c_str(), result.tokens, want_tokens);
                failures += verify_exact((label.str() + " flags").c_str(), from_device<int>(flags.data(), rows), want_flags);
                failures += flags.verify_guards("sample NaN policy flags");
            }
        }
    }
    return failures;
}

int workspace_route_rng_contract() {
    std::vector<float> column(257, -100.0f);
    for (int i = 0; i < 4; ++i) { column[i] = static_cast<float>(i) * 0.25f; }
    ops::SamplingConfig config;
    config.temperature = 1.0f;
    config.top_k       = 4;
    config.seed        = 424242;
    int failures       = 0;
    for (int width : {15, 16, 17}) {
        const auto single =
            run_repeated(column, 257, width * 2, 1, config, 100, ops::kSamplePurposeDecode);
        const auto wide =
            run_repeated(column, 257, width * 2, width, config, 100, ops::kSamplePurposeDecode);
        failures += single.integrity_failures + wide.integrity_failures;
        failures +=
            verify_exact("sampler routes preserve counter keys", wide.tokens, single.tokens);
    }
    return failures;
}

// FP32 logits at the real vocabulary, Gumbel-max draws (the reproducible and lossless routes' sampler):
// one column and sixteen take the multi-block route, seventeen the single-block route, and every route
// draws the same token at each position, top-p and min-p cuts included.
int fp32_gumbel_route_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    std::vector<float> column(physical_rows, -30.0f);
    std::mt19937 rng(97);
    std::normal_distribution<float> normal(0.0f, 1.5f);
    for (int v = 0; v < token_domain; v += 997) {
        column[static_cast<std::size_t>(v)] = normal(rng) + 0x1p-17f * static_cast<float>(v % 7);
    }
    column[token_domain]      = 100.0f;
    column[physical_rows - 1] = 200.0f;
    ops::SamplingConfig config;
    config.temperature = 0.9f;
    config.top_p       = 0.9f;
    config.min_p       = 0.02f;
    config.gumbel_max  = true;
    config.seed        = 86420;

    constexpr int samples = 16 * 17;
    const RunResult one =
        run_repeated(column, token_domain, samples, 1, config, 500, ops::kSamplePurposeDecode, DType::FP32);
    const RunResult multi =
        run_repeated(column, token_domain, samples, 16, config, 500, ops::kSamplePurposeDecode, DType::FP32);
    const RunResult single =
        run_repeated(column, token_domain, samples, 17, config, 500, ops::kSamplePurposeDecode, DType::FP32);
    int failures = one.integrity_failures + multi.integrity_failures + single.integrity_failures;
    failures += verify_exact("sample FP32 Gumbel draws: 16 columns", multi.tokens, one.tokens);
    failures += verify_exact("sample FP32 Gumbel draws: 17 columns (single-block)", single.tokens, one.tokens);
    std::vector<int> distinct = one.tokens;
    std::sort(distinct.begin(), distinct.end());
    if (std::unique(distinct.begin(), distinct.end()) - distinct.begin() < 3) {
        std::cerr << "sample FP32 Gumbel fixture: the draws do not spread over the support\n";
        ++failures;
    }
    return failures;
}

// Gumbel-max draws (SamplingConfig::gumbel_max, the reproducible and lossless routes) never take a token the noise
// cannot reach: one token holds all the mass, nineteen more of the support sit 40 below it (probability e^-40 each),
// more than any finite noise difference can make up. A noise mapping that reached u = 1 gave such a token infinite noise
// whenever its key drew the top 24-bit value (19 x 2^-24 a draw: about 4.8 times in these 2^22 draws).
int gumbel_bounded_noise_contract() {
    std::vector<float> column(32, -1000.0f);
    column[0] = 0.0f;
    for (int t = 1; t < 20; ++t) { column[static_cast<std::size_t>(t)] = -40.0f; }
    ops::SamplingConfig config;
    config.temperature = 1.0f;
    config.gumbel_max  = true;
    config.seed        = 99;
    const RunResult r  = run_repeated(column, 32, 1 << 22, 1024, config, 0, ops::kSamplePurposeDecode);
    const auto taken   = std::count_if(r.tokens.begin(), r.tokens.end(), [](int token) { return token != 0; });
    std::cout << "    Gumbel-max: " << taken << " of " << r.tokens.size() << " draws took an e^-40 token\n";
    return r.integrity_failures + (taken == 0 ? 0 : 1);
}

// The FP64 law of a full_vocabulary row: the softmax of every legal token's value / temperature.
Distribution full_vocabulary_oracle(const std::vector<float>& column, int token_domain, float temperature,
                                    const std::vector<std::uint32_t>* mask = nullptr) {
    Distribution out;
    double max_scaled = -std::numeric_limits<double>::infinity();
    for (int token = 0; token < token_domain; ++token) {
        if (mask && !((*mask)[token / 32] & (1u << (token % 32)))) { continue; }
        max_scaled = std::max(max_scaled, static_cast<double>(column[static_cast<std::size_t>(token)]) / temperature);
    }
    double total = 0.0;
    for (int token = 0; token < token_domain; ++token) {
        if (mask && !((*mask)[token / 32] & (1u << (token % 32)))) { continue; }
        const double w =
            std::exp(static_cast<double>(column[static_cast<std::size_t>(token)]) / temperature - max_scaled);
        out.tokens.push_back(token);
        out.probabilities.push_back(w);
        total += w;
    }
    for (double& p : out.probabilities) { p /= total; }
    return out;
}

// SamplingConfig::full_vocabulary (candidates JM-40): a positive-temperature row draws from the whole token domain,
// against the FP64 softmax of every token with most of the mass outside the top 20, on the single-block route (64
// tokens) and the multi-block route (4,096), and through a mask that removes the most probable tokens; its draws are
// the same token at each position on one column, sixteen (multi-block) and seventeen (single-block); in a launch
// beside greedy and top-20 rows every row draws what it draws alone; a NaN logit sets the row's non-finite flag.
int full_vocabulary_contract() {
    int failures = 0;
    for (const int domain : {64, 4096}) {
        std::vector<float> column(static_cast<std::size_t>(domain), -2.0f);
        for (int t = 0; t < std::min(domain, 256); ++t) {
            column[static_cast<std::size_t>(t)] = 0.0625f * static_cast<float>((t * 37) % 24);
        }
        round_to_bf16(column);
        ops::SamplingConfig config;
        config.temperature     = 1.0f;
        config.full_vocabulary = true;
        config.seed            = 20261124;
        const Distribution oracle = full_vocabulary_oracle(column, domain, config.temperature);
        std::vector<double> sorted = oracle.probabilities;
        std::sort(sorted.rbegin(), sorted.rend());
        double top20 = 0.0;
        for (std::size_t i = 0; i < 20 && i < sorted.size(); ++i) { top20 += sorted[i]; }
        if (top20 > 0.6) {
            std::cerr << "full-vocabulary fixture keeps too much mass in the top 20: " << top20 << '\n';
            ++failures;
        }
        const RunResult sampled = run_repeated(column, domain, 16384, 8, config, 300, ops::kSamplePurposeDecode);
        failures += sampled.integrity_failures;
        failures += verify_distribution(domain == 64 ? "full vocabulary (single-block)" : "full vocabulary (multi-block)",
                                        sampled.tokens, oracle);
        if (domain == 4096) {
            // The eight most probable tokens masked out.
            std::vector<std::uint32_t> mask((static_cast<std::size_t>(domain) + 31) / 32, 0xffffffffu);
            std::vector<int> order(static_cast<std::size_t>(domain));
            for (int t = 0; t < domain; ++t) { order[static_cast<std::size_t>(t)] = t; }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return column[static_cast<std::size_t>(a)] > column[static_cast<std::size_t>(b)];
            });
            for (int i = 0; i < 8; ++i) { mask[order[i] / 32] &= ~(1u << (order[i] % 32)); }
            auto device_mask   = to_device(mask);
            ops::SamplingConfig masked = config;
            masked.mask = {static_cast<const std::uint32_t*>(device_mask.p), static_cast<int>(mask.size())};
            const RunResult m = run_repeated(column, domain, 16384, 8, masked, 700, ops::kSamplePurposeDecode);
            failures += m.integrity_failures;
            failures += verify_distribution("full vocabulary through a mask", m.tokens,
                                            full_vocabulary_oracle(column, domain, config.temperature, &mask));
            // Column invariance: 1, 16 (multi-block) and 17 (single-block) columns.
            const RunResult one    = run_repeated(column, domain, 16 * 17, 1, config, 900, ops::kSamplePurposeDecode);
            const RunResult multi  = run_repeated(column, domain, 16 * 17, 16, config, 900, ops::kSamplePurposeDecode);
            const RunResult single = run_repeated(column, domain, 16 * 17, 17, config, 900, ops::kSamplePurposeDecode);
            failures += one.integrity_failures + multi.integrity_failures + single.integrity_failures;
            failures += verify_exact("full vocabulary: 16 columns", multi.tokens, one.tokens);
            failures += verify_exact("full vocabulary: 17 columns (single-block)", single.tokens, one.tokens);
            // A mixed launch: greedy, top-20 at T 1, full at T 1 and at T 0.7; each row as alone.
            std::vector<ops::SamplingConfig> mixed(4);
            mixed[1].temperature = 1.0f;
            mixed[1].seed        = 5;
            mixed[2]             = config;
            mixed[3]             = config;
            mixed[3].temperature = 0.7f;
            const std::vector<int> positions{40, 41, 42, 43};
            const RunResult together = run_batch(repeat_column(column, 4), domain, domain, mixed, positions,
                                                 ops::kSamplePurposeDecode);
            failures += together.integrity_failures;
            for (std::size_t row = 0; row < mixed.size(); ++row) {
                const RunResult alone = run_batch(column, domain, domain, {mixed[row]}, {positions[row]},
                                                  ops::kSamplePurposeDecode);
                failures += alone.integrity_failures;
                failures += verify_exact("full vocabulary: a mixed launch's row as alone",
                                         std::vector<int>{together.tokens[row]}, alone.tokens);
            }
        }
    }
    {
        // The real vocabulary: no draw is ever non-finite (a noise mapping that reached u = 1 flagged about one draw
        // in 84 there), and the draws spread.
        constexpr int physical_rows = 248320;
        constexpr int token_domain  = 248077;
        std::vector<float> column(physical_rows, 0.0f);
        for (int v = 0; v < token_domain; ++v) {
            column[static_cast<std::size_t>(v)] = -4.0f + 0.25f * static_cast<float>(v % 13);
        }
        round_to_bf16(column);
        GuardedDeviceBuffer flag(sizeof(std::int32_t));
        const int zero = 0;
        flag.copy_from_host(&zero, sizeof(zero));
        ops::SamplingConfig config;
        config.temperature     = 1.0f;
        config.full_vocabulary = true;
        config.seed            = 77;
        config.nonfinite       = static_cast<std::int32_t*>(flag.data());
        const RunResult r = run_repeated(column, token_domain, 4096, 16, config, 1000, ops::kSamplePurposeDecode);
        failures += r.integrity_failures;
        failures += verify_exact("full vocabulary: no real-vocabulary draw is non-finite",
                                 from_device<int>(flag.data(), 1), std::vector<int>{0});
        std::vector<int> distinct = r.tokens;
        std::sort(distinct.begin(), distinct.end());
        if (std::unique(distinct.begin(), distinct.end()) - distinct.begin() < 1000) {
            std::cerr << "full vocabulary: the real-vocabulary draws do not spread\n";
            ++failures;
        }
    }
    {
        std::vector<float> column(4096, 0.0f);
        column[17] = std::numeric_limits<float>::quiet_NaN();
        GuardedDeviceBuffer flag(sizeof(std::int32_t));
        const int zero = 0;
        flag.copy_from_host(&zero, sizeof(zero));
        ops::SamplingConfig config;
        config.temperature     = 1.0f;
        config.full_vocabulary = true;
        config.nonfinite       = static_cast<std::int32_t*>(flag.data());
        const RunResult r = run_batch(column, 4096, 4096, {config}, {5}, ops::kSamplePurposeDecode);
        failures += r.integrity_failures;
        // RX-426: a NaN never wins, so the draw is a finite token and the row is not flagged; 17 identical rows
        // (the single-block route) draw the same token as one row (the multi-block route).
        if (r.tokens.size() != 1 || r.tokens[0] == 17 || r.tokens[0] < 0 || r.tokens[0] >= 4096) {
            std::cerr << "full vocabulary: a NaN logit won the draw\n";
            ++failures;
        }
        failures += verify_exact("full vocabulary: a NaN logit leaves the flag clear", from_device<int>(flag.data(), 1),
                                 std::vector<int>{0});
        const RunResult wide = run_batch(repeat_column(column, 17), 4096, 4096,
                                         std::vector<ops::SamplingConfig>(17, config), std::vector<int>(17, 5),
                                         ops::kSamplePurposeDecode);
        failures += wide.integrity_failures;
        failures += verify_exact("full vocabulary: a NaN logit, 17 rows as one", wide.tokens,
                                 std::vector<int>(17, r.tokens.empty() ? -1 : r.tokens[0]));
        // A row with no non-NaN logit is reported on either route.
        const std::vector<float> all_nan(4096, std::numeric_limits<float>::quiet_NaN());
        flag.copy_from_host(&zero, sizeof(zero));
        for (const int rows : {1, 17}) {
            const RunResult dead = run_batch(repeat_column(all_nan, rows), 4096, 4096,
                                             std::vector<ops::SamplingConfig>(static_cast<std::size_t>(rows), config),
                                             std::vector<int>(static_cast<std::size_t>(rows), 5), ops::kSamplePurposeDecode);
            failures += dead.integrity_failures;
            failures += verify_exact("full vocabulary: an all-NaN row publishes token 0", dead.tokens,
                                     std::vector<int>(static_cast<std::size_t>(rows), 0));
        }
        failures += verify_exact("full vocabulary: an all-NaN row sets the flag", from_device<int>(flag.data(), 1),
                                 std::vector<int>{1});
    }
    {
        // A call that does not declare full_vocabulary rows runs the kernels without that route: such a row draws
        // exactly what it draws with the flag unset, on the multi-block (4,096) and single-block (64) routes.
        for (const int domain : {4096, 64}) {
            std::vector<float> column(static_cast<std::size_t>(domain));
            for (int v = 0; v < domain; ++v) { column[static_cast<std::size_t>(v)] = 0.125f * static_cast<float>(v % 17); }
            round_to_bf16(column);
            ops::SamplingConfig plain;
            plain.temperature = 1.0f;
            plain.seed        = 4242;
            ops::SamplingConfig flagged = plain;
            flagged.full_vocabulary     = true;
            const std::vector<int> positions{11, 12, 13, 14};
            const std::vector<float> logits = repeat_column(column, 4);
            const RunResult a = run_batch(logits, domain, domain, std::vector<ops::SamplingConfig>(4, plain), positions,
                                          ops::kSamplePurposeDecode);
            const RunResult b = run_batch(logits, domain, domain, std::vector<ops::SamplingConfig>(4, flagged), positions,
                                          ops::kSamplePurposeDecode, {}, DType::BF16, false);
            failures += a.integrity_failures + b.integrity_failures;
            failures += verify_exact("an undeclared full_vocabulary row samples as top-20", b.tokens, a.tokens);
        }
    }
    return failures;
}

// RX-09: a full_vocabulary row at a positive temperature so low that its keys lose the noise (|logit| / T of 2^16 or
// more) still draws its FP64 law, on the single-block (64) and multi-block (4,096 and the real vocabulary) routes, with
// FP32 logits: two tied best tokens share the draws at T 1e-7, 1e-9, 1.2e-38 and the smallest subnormal (the
// uncentred keys gave the lower token every draw, and flagged the row non-finite where the quotient overflowed), and a
// pair one float step apart at T of that step keeps its e : 1 odds. Nothing is flagged.
int full_vocabulary_low_temperature_contract() {
    int failures = 0;
    for (const int domain : {64, 4096, 248077}) {
        std::vector<float> column(static_cast<std::size_t>(domain), -8.0f);
        column[1] = column[2] = 16.0f;
        column[3]             = 8.0f;
        const float step      = 16.0f - std::nextafter(16.0f, 0.0f); // 2^-20
        const std::vector<float> temperatures =
            domain == 248077 ? std::vector<float>{1e-7f, step}
                             : std::vector<float>{1e-7f, 1e-9f, 1.2e-38f, std::numeric_limits<float>::denorm_min(), step};
        for (const float temperature : temperatures) {
            std::vector<float> fixture = column;
            if (temperature == step) { fixture[2] = std::nextafter(16.0f, 0.0f); }
            GuardedDeviceBuffer flag(sizeof(std::int32_t));
            const int zero = 0;
            flag.copy_from_host(&zero, sizeof(zero));
            ops::SamplingConfig config;
            config.temperature     = temperature;
            config.full_vocabulary = true;
            config.seed            = 20261213;
            config.nonfinite       = static_cast<std::int32_t*>(flag.data());
            std::ostringstream at;
            at << std::scientific << std::setprecision(2) << temperature;
            const std::string label = "full vocabulary at T " + at.str() + " over " +
                                      std::to_string(domain) + (temperature == step ? " (one step apart)" : " (tied)");
            const int draws  = domain == 248077 ? 1024 : 4096;
            const RunResult r = run_repeated(fixture, domain, draws, 8, config, 600, ops::kSamplePurposeDecode,
                                             DType::FP32);
            failures += r.integrity_failures;
            failures += verify_distribution(label.c_str(), r.tokens,
                                            full_vocabulary_oracle(fixture, domain, config.temperature));
            failures += verify_exact((label + ": no flag").c_str(), from_device<int>(flag.data(), 1),
                                     std::vector<int>{0});
        }
    }
    {
        // At T 1e-7 (the exact pass) a row draws the same token at each position on one column, sixteen (multi-block)
        // and seventeen (the single-block route over 4,096 tokens), and beside greedy, top-20 and ordinary
        // full-vocabulary rows it draws what it draws alone.
        constexpr int domain = 4096;
        std::vector<float> column(static_cast<std::size_t>(domain), -8.0f);
        column[1] = column[2] = 16.0f;
        column[3]             = 8.0f;
        ops::SamplingConfig tiny;
        tiny.temperature     = 1e-7f;
        tiny.full_vocabulary = true;
        tiny.seed            = 4711;
        const RunResult one    = run_repeated(column, domain, 16 * 17, 1, tiny, 900, ops::kSamplePurposeDecode, DType::FP32);
        const RunResult multi  = run_repeated(column, domain, 16 * 17, 16, tiny, 900, ops::kSamplePurposeDecode, DType::FP32);
        const RunResult single = run_repeated(column, domain, 16 * 17, 17, tiny, 900, ops::kSamplePurposeDecode, DType::FP32);
        failures += one.integrity_failures + multi.integrity_failures + single.integrity_failures;
        failures += verify_exact("full vocabulary at T 1e-7: 16 columns", multi.tokens, one.tokens);
        failures += verify_exact("full vocabulary at T 1e-7: 17 columns (single-block)", single.tokens, one.tokens);
        std::vector<ops::SamplingConfig> mixed(4);
        mixed[1].temperature = 1.0f;
        mixed[1].seed        = 5;
        mixed[2]             = tiny;
        mixed[2].temperature = 1.0f;
        mixed[3]             = tiny;
        const std::vector<int> positions{40, 41, 42, 43};
        const RunResult together = run_batch(repeat_column(column, 4), domain, domain, mixed, positions,
                                             ops::kSamplePurposeDecode, {}, DType::FP32);
        failures += together.integrity_failures;
        for (std::size_t row = 0; row < mixed.size(); ++row) {
            const RunResult alone = run_batch(column, domain, domain, {mixed[row]}, {positions[row]},
                                              ops::kSamplePurposeDecode, {}, DType::FP32, true);
            failures += alone.integrity_failures;
            failures += verify_exact("full vocabulary at T 1e-7: a mixed launch's row as alone",
                                     std::vector<int>{together.tokens[row]}, alone.tokens);
        }
    }
    return failures;
}

int increment_counts_contract() {
    const std::vector<std::int32_t> ids{1, 3, 1, 7};
    const std::vector<std::int32_t> initial{0, 2, 0, 4, 0, 0, 0, 1};
    const std::vector<std::int32_t> expected{0, 4, 0, 5, 0, 0, 0, 2};
    DeviceBuffer device_ids = to_device(ids);
    GuardedDeviceBuffer device_counts(initial.size() * sizeof(std::int32_t));
    device_counts.copy_from_host(initial.data(), initial.size() * sizeof(std::int32_t));
    Tensor token_ids(device_ids.p, DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor counts(device_counts.data(), DType::I32, {static_cast<std::int32_t>(initial.size())});
    ops::increment_token_counts(token_ids, counts, nullptr);
    cuda_synchronize();

    int failures =
        verify_exact("increment token counts",
                     from_device<std::int32_t>(device_counts.data(), initial.size()), expected);
    failures += verify_exact("increment token counts read-only ids",
                             from_device<std::int32_t>(device_ids, ids.size()), ids);
    failures += device_counts.verify_guards("increment token counts guards");
    return failures;
}

// Rows of a [K+1 = 4, B = 3] acceptance: row 0 licenses 2 tokens, row 1 has no count array, row 2's
// count is past the width (clamped to 4); the oracle adds each row's licensed prefix on the host.
int increment_licensed_counts_contract() {
    constexpr std::int32_t kWidth = 4, kDomain = 8;
    const std::vector<std::int32_t> licensed{3, 5, 0, 0, /**/ 1, 1, 0, 0, /**/ 2, 2, 7, 6};
    const std::vector<std::int32_t> counts{2, 2, 9};
    const std::vector<std::vector<std::int32_t>> initial{{0, 1, 0, 0, 0, 0, 0, 0}, {}, {1, 0, 0, 0, 0, 0, 0, 3}};
    std::vector<std::vector<std::int32_t>> expected = initial;
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (expected[row].empty()) { continue; }
        const std::int32_t n = std::clamp(counts[row], 0, kWidth);
        for (std::int32_t j = 0; j < n; ++j) { ++expected[row][static_cast<std::size_t>(licensed[row * kWidth + j])]; }
    }
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> device_counts;
    std::vector<ops::SamplingConfig> configs(counts.size());
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (initial[row].empty()) {
            device_counts.push_back(nullptr);
            continue;
        }
        auto buffer = std::make_unique<GuardedDeviceBuffer>(kDomain * sizeof(std::int32_t));
        buffer->copy_from_host(initial[row].data(), buffer->bytes());
        configs[row].token_counts = static_cast<std::int32_t*>(buffer->data());
        device_counts.push_back(std::move(buffer));
    }
    DeviceBuffer device_licensed = to_device(licensed);
    DeviceBuffer device_row_counts = to_device(counts);
    DeviceBuffer device_configs  = to_device(configs);
    const Tensor licensed_tensor(device_licensed.p, DType::I32, {kWidth, static_cast<std::int32_t>(counts.size())});
    const Tensor counts_tensor(device_row_counts.p, DType::I32, {static_cast<std::int32_t>(counts.size())});
    ops::increment_licensed_token_counts(licensed_tensor, counts_tensor,
                                         static_cast<const ops::SamplingConfig*>(device_configs.p), nullptr);
    cuda_synchronize();

    int failures = 0;
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (!device_counts[row]) { continue; }
        const std::string name = "increment licensed token counts row " + std::to_string(row);
        failures += verify_exact(name.c_str(), from_device<std::int32_t>(device_counts[row]->data(), kDomain), expected[row]);
        failures += device_counts[row]->verify_guards(name + " guards");
    }
    failures += verify_exact("increment licensed token counts read-only tokens",
                             from_device<std::int32_t>(device_licensed, licensed.size()), licensed);
    return failures;
}

} // namespace

INFERNIX_OP_TEST(sampling) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures            = 0;
    const std::size_t at_16 = ops::sampling_workspace_capacity_bytes(257, 16, 16);
    if (ops::sampling_workspace_capacity_bytes(256, 1, 16) != 0 || at_16 == 0 ||
        ops::sampling_workspace_capacity_bytes(257, 17, 17) != 0 ||
        ops::sampling_workspace_capacity_bytes(257, 1, 17) != at_16) {
        std::cerr << "sampling workspace route boundary contract failed\n";
        ++failures;
    }
    try {
        (void)ops::sampling_workspace_capacity_bytes(257, 0, 16);
        std::cerr << "sampling workspace accepted an invalid lane interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += greedy_contract();
    failures += deterministic_stochastic_contract();
    failures += heterogeneous_batch_contract();
    failures += reasoning_end_ban_contract();
    failures += filtered_distribution_contract();
    failures += capped_distribution_contract();
    failures += tied_boundary_distribution_contract();
    failures += low_temperature_tie_contract();
    failures += zero_weight_tail_contract();
    failures += real_shape_distribution_contract();
    failures += fp32_greedy_contract();
    failures += fp32_distribution_contract();
    failures += rng_key_contract();
    failures += workspace_route_boundary_contract();
    failures += workspace_route_rng_contract();
    failures += fp32_gumbel_route_contract();
    failures += full_vocabulary_contract();
    failures += full_vocabulary_low_temperature_contract();
    failures += gumbel_bounded_noise_contract();
    failures += increment_counts_contract();
    failures += increment_licensed_counts_contract();
    failures += grammar_mask_contract();
    failures += nonfinite_contract();
    failures += nan_policy_contract();

    std::cout << (failures == 0 ? "OK" : "FAIL") << " sample public contract\n";
    return failures == 0 ? 0 : 1;
}
