#include "infernix/ops/speculative_round.h"
#include "ops/op_family.h"
#include "infernix/ops/argmax.h"
#include "ops/host_parallel.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include <string_view>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

template <typename T>
void initialize(GuardedDeviceBuffer& buffer, const std::vector<T>& values) {
    buffer.copy_from_host(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> read(const GuardedDeviceBuffer& buffer, std::size_t count) {
    return from_device<T>(buffer.data(), count);
}

DeviceBuffer device_config(const ops::SamplingConfig& config) {
    return to_device(std::vector<ops::SamplingConfig>{config});
}

// The verification logits' dtype: FP32 under --fp32-logits (the fixtures' BF16 values widened exactly, so
// every oracle stands), else BF16.
DType g_logits_dtype = DType::BF16;

// The logits' device bytes in g_logits_dtype.
std::vector<std::uint8_t> logit_bytes(const std::vector<std::uint16_t>& bits) {
    std::vector<std::uint8_t> bytes;
    if (g_logits_dtype == DType::FP32) {
        bytes.resize(bits.size() * sizeof(float));
        for (std::size_t i = 0; i < bits.size(); ++i) {
            const float value = bf16_to_f32(bits[i]);
            std::memcpy(bytes.data() + i * sizeof(float), &value, sizeof(float));
        }
    } else {
        bytes.resize(bits.size() * sizeof(std::uint16_t));
        std::memcpy(bytes.data(), bits.data(), bytes.size());
    }
    return bytes;
}

DeviceBuffer upload_logits(const std::vector<std::uint16_t>& bits) { return to_device(logit_bytes(bits)); }

void reupload_logits(DeviceBuffer& device, const std::vector<std::uint16_t>& bits) {
    const std::vector<std::uint8_t> bytes = logit_bytes(bits);
    device.copy_from_host(bytes.data(), bytes.size());
}

int verify_logits_unchanged(const std::string& label, const DeviceBuffer& device,
                            const std::vector<std::uint16_t>& bits) {
    const std::vector<std::uint8_t> bytes = logit_bytes(bits);
    return verify_exact(label.c_str(), from_device<std::uint8_t>(device, bytes.size()), bytes);
}

int prepare_verify_case(int k, int batch) {
    const int width = k + 1;
    std::vector<std::int32_t> anchors(batch), lengths(batch), extents(batch), drafts(k * batch);
    for (int b = 0; b < batch; ++b) {
        anchors[b] = 70000 + 11 * b;
        lengths[b] = 131072 + 1009 * b;
        for (int j = 0; j < k; ++j) drafts[b * k + j] = 37 + 257 * b + 7919 * j;
    }
    DeviceBuffer d_anchors = to_device(anchors), d_lengths = to_device(lengths),
                 d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device(extents);
    GuardedDeviceBuffer d_full(width * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_ids(d_full.bytes()), d_positions(d_full.bytes());
    Tensor a(d_anchors.p, DType::I32, {batch}), l(d_lengths.p, DType::I32, {batch});
    Tensor d(d_drafts.p, DType::I32, {k, batch}), e(d_extents.p, DType::I32, {batch});
    Tensor full(d_full.data(), DType::I32, {width, batch}),
        ids(d_ids.data(), DType::I32, {width, batch});
    Tensor positions(d_positions.data(), DType::I32, {width, batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] {
        ops::speculative_prepare_verify_inputs(a, d, l, e, full, positions, context.stream);
        ops::speculative_prepare_verify_ids(a, d, e, ids, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (k == 15 && batch == 8) {
        definition.capture(context.stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase <= k; ++phase) {
        for (int b = 0; b < batch; ++b) extents[b] = (phase + 3 * b) % width;
        CUDA_CHECK(cudaMemcpyAsync(d_extents.p, extents.data(), d_extents.bytes,
                                   cudaMemcpyHostToDevice, context.stream));
        if (graph.ready())
            graph.launch(context.stream);
        else
            launch();
        context.synchronize();
        std::vector<std::int32_t> expected_ids(width * batch), expected_positions(width * batch);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < width; ++j) {
                expected_ids[b * width + j] =
                    j > 0 && j <= extents[b] ? drafts[b * k + j - 1] : anchors[b];
                expected_positions[b * width + j] = lengths[b] + std::min(j, extents[b]);
            }
        failures += verify_exact("verify ids", read<std::int32_t>(d_ids, expected_ids.size()),
                                 expected_ids);
        failures += verify_exact("verify full ids", read<std::int32_t>(d_full, expected_ids.size()),
                                 expected_ids);
        failures += verify_exact("verify positions",
                                 read<std::int32_t>(d_positions, expected_positions.size()),
                                 expected_positions);
        failures +=
            verify_exact("extents unchanged", from_device<std::int32_t>(d_extents, batch), extents);
    }
    failures +=
        verify_exact("anchors unchanged", from_device<std::int32_t>(d_anchors, batch), anchors);
    failures +=
        verify_exact("lengths unchanged", from_device<std::int32_t>(d_lengths, batch), lengths);
    failures += verify_exact("drafts unchanged", from_device<std::int32_t>(d_drafts, drafts.size()),
                             drafts);
    failures += d_full.verify_guards("verify full ids");
    failures += d_ids.verify_guards("verify ids");
    failures += d_positions.verify_guards("verify positions");
    return failures;
}

// Exact oracle: a flagged row takes every copy element, an unflagged row keeps its own. One graph
// capture replays every row mixture because the selection is read on the device.
int overlay_case(int k, int batch, bool sparse) {
    const int slots = ops::kSparseSpeculativeCandidates;
    const int plane = sparse ? slots * k * batch : 0;
    std::vector<std::int32_t> copy_drafts(k * batch), own_drafts(k * batch);
    std::vector<std::int32_t> copy_candidates(plane), own_candidates(plane);
    std::vector<float> copy_q(plane), own_q(plane);
    for (int i = 0; i < k * batch; ++i) {
        copy_drafts[i] = 100000 + 7 * i;
        own_drafts[i]  = 200000 + 13 * i;
    }
    for (int i = 0; i < plane; ++i) {
        copy_candidates[i] = 300000 + 3 * i;
        own_candidates[i]  = 400000 + 5 * i;
        copy_q[i]          = i % slots == 0 ? 1.0F : 0.0F;
        own_q[i]           = 0.25F + static_cast<float>(i) * 1.0e-4F;
    }
    std::vector<std::int32_t> rows(batch, 0);
    DeviceBuffer d_rows = to_device(rows), d_copy_drafts = to_device(copy_drafts);
    DeviceBuffer d_copy_candidates, d_copy_q;
    GuardedDeviceBuffer d_drafts(own_drafts.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_candidates(std::max<std::size_t>(1, plane) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_q(std::max<std::size_t>(1, plane) * sizeof(float));
    if (sparse) {
        d_copy_candidates = to_device(copy_candidates);
        d_copy_q          = to_device(copy_q);
    }
    Tensor t_rows(d_rows.p, DType::I32, {batch});
    Tensor t_copy_drafts(d_copy_drafts.p, DType::I32, {k, batch});
    Tensor t_drafts(d_drafts.data(), DType::I32, {k, batch});
    Tensor t_copy_candidates, t_copy_q, t_candidates, t_q;
    if (sparse) {
        t_copy_candidates = Tensor(d_copy_candidates.p, DType::I32, {slots, k, batch});
        t_copy_q          = Tensor(d_copy_q.p, DType::FP32, {slots, k, batch});
        t_candidates      = Tensor(d_candidates.data(), DType::I32, {slots, k, batch});
        t_q               = Tensor(d_q.data(), DType::FP32, {slots, k, batch});
    }
    DeviceContext context;
    const auto launch = [&] {
        ops::speculative_overlay_copy_proposals(t_rows, t_copy_drafts, t_copy_candidates, t_copy_q,
                                                t_drafts, t_candidates, t_q, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, launch);
    graph.instantiate(definition);

    int failures = 0;
    for (int mask = 0; mask < (1 << batch); mask += batch == 8 ? 37 : 1) {
        d_drafts.copy_from_host(own_drafts.data(), own_drafts.size() * sizeof(std::int32_t));
        if (sparse) {
            d_candidates.copy_from_host(own_candidates.data(), plane * sizeof(std::int32_t));
            d_q.copy_from_host(own_q.data(), plane * sizeof(float));
        }
        for (int b = 0; b < batch; ++b) rows[b] = (mask >> b) & 1 ? (b + 1) : 0;
        CUDA_CHECK(cudaMemcpyAsync(d_rows.p, rows.data(), d_rows.bytes, cudaMemcpyHostToDevice,
                                   context.stream));
        graph.launch(context.stream);
        context.synchronize();
        std::vector<std::int32_t> expected_drafts = own_drafts;
        std::vector<std::int32_t> expected_candidates = own_candidates;
        std::vector<float> expected_q                 = own_q;
        for (int b = 0; b < batch; ++b) {
            if (rows[b] == 0) continue;
            for (int j = 0; j < k; ++j) expected_drafts[b * k + j] = copy_drafts[b * k + j];
            for (int i = 0; sparse && i < slots * k; ++i) {
                expected_candidates[b * slots * k + i] = copy_candidates[b * slots * k + i];
                expected_q[b * slots * k + i]          = copy_q[b * slots * k + i];
            }
        }
        const std::string label = "overlay K=" + std::to_string(k) + " B=" + std::to_string(batch) +
                                  (sparse ? " sparse" : " tokens") + " mask=" +
                                  std::to_string(mask);
        failures += verify_exact((label + " drafts").c_str(),
                                 read<std::int32_t>(d_drafts, expected_drafts.size()),
                                 expected_drafts);
        if (sparse) {
            failures += verify_exact((label + " candidates").c_str(),
                                     read<std::int32_t>(d_candidates, expected_candidates.size()),
                                     expected_candidates);
            failures +=
                verify_exact((label + " q").c_str(), read<float>(d_q, expected_q.size()), expected_q);
        }
    }
    failures += verify_exact("overlay copy drafts unchanged",
                             from_device<std::int32_t>(d_copy_drafts, copy_drafts.size()),
                             copy_drafts);
    failures += d_drafts.verify_guards("overlay drafts");
    failures += d_candidates.verify_guards("overlay candidates");
    failures += d_q.verify_guards("overlay q");
    return failures;
}

// Exact oracle: an unskipped row's drafts get the one-hot law of a deterministic draft (ids wrapped at
// the token domain, which some drafts sit next to), a skipped row keeps its laws; an empty selection
// writes every row.
int one_hot_proposals_case(int k, int batch, bool all_rows) {
    constexpr int kDomain = 248077;
    const int slots       = ops::kSparseSpeculativeCandidates;
    const int plane       = slots * k * batch;
    std::vector<std::int32_t> drafts(k * batch), own_candidates(plane);
    std::vector<float> own_q(plane);
    for (int i = 0; i < k * batch; ++i) drafts[i] = i % 3 == 0 ? kDomain - 1 - i % 7 : 1000 + 11 * i;
    for (int i = 0; i < plane; ++i) {
        own_candidates[i] = 500000 + i;
        own_q[i]          = 0.5F + static_cast<float>(i) * 1.0e-4F;
    }
    std::vector<std::int32_t> skip(batch);
    for (int b = 0; b < batch; ++b) skip[b] = all_rows ? 0 : (b % 2 == 1 ? b : 0);
    DeviceBuffer d_skip = to_device(skip), d_drafts = to_device(drafts);
    GuardedDeviceBuffer d_candidates(plane * sizeof(std::int32_t)), d_q(plane * sizeof(float));
    d_candidates.copy_from_host(own_candidates.data(), plane * sizeof(std::int32_t));
    d_q.copy_from_host(own_q.data(), plane * sizeof(float));
    Tensor t_skip = all_rows ? Tensor{} : Tensor(d_skip.p, DType::I32, {batch});
    Tensor t_drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor t_candidates(d_candidates.data(), DType::I32, {slots, k, batch});
    Tensor t_q(d_q.data(), DType::FP32, {slots, k, batch});
    ops::speculative_one_hot_proposals(t_skip, t_drafts, kDomain, t_candidates, t_q, nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> expected_candidates = own_candidates;
    std::vector<float> expected_q                 = own_q;
    for (int b = 0; b < batch; ++b) {
        if (skip[b] != 0) continue;
        for (int j = 0; j < k; ++j)
            for (int s = 0; s < slots; ++s) {
                const int at             = (b * k + j) * slots + s;
                expected_candidates[at]  = (drafts[b * k + j] + s) % kDomain;
                expected_q[at]           = s == 0 ? 1.0F : 0.0F;
            }
    }
    const std::string label = "one-hot proposals K=" + std::to_string(k) + " B=" + std::to_string(batch) +
                              (all_rows ? " all rows" : " skipping odd rows");
    int failures = verify_exact((label + " candidates").c_str(), read<std::int32_t>(d_candidates, plane),
                                expected_candidates);
    failures += verify_exact((label + " q").c_str(), read<float>(d_q, plane), expected_q);
    failures += d_candidates.verify_guards(label.c_str()) + d_q.verify_guards(label.c_str());
    return failures;
}

struct AcceptExpected {
    std::vector<std::int32_t> sampled;
    std::int32_t num_sampled;
    std::int32_t accepted;
    std::int32_t length;
    std::int32_t token;
};

constexpr int kSparsePhysicalRows = 248320;
constexpr int kSparseTokenDomain  = 248077;
constexpr int kSparseCandidates   = 16;
constexpr int kTargetCandidateCap = 20;

struct SparseAcceptSuite {
    const int kSparseTokenDomain;
    const int kSparsePhysicalRows;
    const int kSparseDrafts;
    const int kSparseColumns;
    const int kSparseBatch;
    std::size_t observed_workspace = 0;
    std::vector<std::uint32_t> masks;
    const int mask_words = (kSparseTokenDomain + 31) / 32;

    SparseAcceptSuite(int drafts, int batch, int domain = 248077, int physical = 248320)
        : kSparseTokenDomain(domain), kSparsePhysicalRows(physical), kSparseDrafts(drafts),
          kSparseColumns(drafts + 1), kSparseBatch(batch) {}

    std::size_t sparse_logit_index(int row, int column, int token) {
        return (static_cast<std::size_t>(row) * kSparseColumns + column) * kSparsePhysicalRows +
               token;
    }

    std::size_t sparse_candidate_index(int row, int draft, int candidate) {
        return (static_cast<std::size_t>(row) * kSparseDrafts + draft) * kSparseCandidates +
               candidate;
    }

    std::uint64_t oracle_splitmix64(std::uint64_t value) {
        value += 0x9E3779B97F4A7C15ull;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
        return value ^ (value >> 31);
    }

    float oracle_uniform(std::uint64_t seed, int position, int purpose, std::uint32_t sub = 0) {
        std::uint64_t key = seed;
        key               = oracle_splitmix64(key ^
                                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                                 0xD1B54A32D192ED03ull));
        key               = oracle_splitmix64(
            key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21) ^
            (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
        const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
        return static_cast<float>(bits) * (1.0f / 16777216.0f);
    }

    std::uint64_t find_seed_for_uniform(int position, int purpose, float lower, float upper) {
        for (std::uint64_t seed = 1; seed < 1000000; ++seed) {
            const float value = oracle_uniform(seed, position, purpose);
            if (value > lower && value < upper) { return seed; }
        }
        throw std::runtime_error("failed to find deterministic sparse-accept seed");
    }

    struct TargetDistribution {
        std::vector<std::int32_t> ids;
        std::vector<double> probabilities;
    };

    // `draft_counts` is caller scratch of kSparseTokenDomain zeros, returned zeroed: it holds how
    // often each token occurs among the row's drafts before `column` while the distribution is
    // built.
    TargetDistribution sparse_target_distribution(const std::vector<std::uint16_t>& logits, int row,
                                                  int column, const ops::SamplingConfig& config,
                                                  const std::vector<std::int32_t>& token_counts,
                                                  const std::vector<std::int32_t>& drafts,
                                                  std::vector<std::int32_t>& draft_counts) {
        const auto previous_drafts = [&](int delta) {
            for (int previous = 0; previous < column; ++previous) {
                const int token = drafts[static_cast<std::size_t>(row) * kSparseDrafts + previous];
                if (token >= 0 && token < kSparseTokenDomain)
                    draft_counts[static_cast<std::size_t>(token)] += delta;
            }
        };
        previous_drafts(1);
        const auto adjusted = [&](int token) {
            if (!masks.empty() &&
                !(masks[(row * kSparseColumns + column) * mask_words + token / 32] &
                  (1u << (token % 32))))
                return -std::numeric_limits<double>::infinity();
            double value = bf16_to_f32(logits[sparse_logit_index(row, column, token)]);
            const int count =
                token_counts[static_cast<std::size_t>(row) * kSparseTokenDomain + token] +
                draft_counts[static_cast<std::size_t>(token)];
            if (count > 0) value -= config.presence_penalty;
            value -= config.frequency_penalty * static_cast<double>(count);
            return value;
        };

        struct Restore {
            const decltype(previous_drafts)& undo;

            ~Restore() { undo(-1); }
        } restore{previous_drafts};
        const auto better = [](const auto& lhs, const auto& rhs) {
            return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
        };

        if (!(config.temperature > 0.0f)) {
            std::pair<double, std::int32_t> best{-std::numeric_limits<double>::infinity(), 0};
            for (int token = 0; token < kSparseTokenDomain; ++token) {
                const std::pair<double, std::int32_t> candidate{adjusted(token), token};
                if (better(candidate, best)) best = candidate;
            }
            return {{best.second}, {1.0}};
        }

        int cap = kTargetCandidateCap;
        if (config.top_k > 0 && config.top_k < cap) cap = config.top_k;
        cap = std::min(cap, kSparseTokenDomain);
        std::vector<std::pair<double, std::int32_t>> ranked(
            static_cast<std::size_t>(kSparseTokenDomain));
        for (int token = 0; token < kSparseTokenDomain; ++token) {
            ranked[static_cast<std::size_t>(token)] = {adjusted(token), token};
        }
        std::partial_sort(ranked.begin(), ranked.begin() + cap, ranked.end(), better);
        ranked.resize(static_cast<std::size_t>(cap));

        std::vector<double> weights(static_cast<std::size_t>(cap));
        const double inverse_temperature = 1.0 / static_cast<double>(config.temperature);
        const double maximum             = ranked.front().first * inverse_temperature;
        double total                     = 0.0;
        for (int item = 0; item < cap; ++item) {
            weights[static_cast<std::size_t>(item)] = std::exp(
                ranked[static_cast<std::size_t>(item)].first * inverse_temperature - maximum);
            total += weights[static_cast<std::size_t>(item)];
        }

        const double min_p_threshold = config.min_p > 0.0f ? config.min_p * weights.front() : -1.0;
        const bool top_p_active      = config.top_p < 1.0f;
        const double top_p_target    = config.top_p * total;
        double cumulative            = 0.0;
        int support                  = 0;
        for (int item = 0; item < cap; ++item) {
            if (min_p_threshold >= 0.0 &&
                weights[static_cast<std::size_t>(item)] < min_p_threshold) {
                break;
            }
            cumulative += weights[static_cast<std::size_t>(item)];
            support = item + 1;
            if (top_p_active && cumulative >= top_p_target) break;
        }
        support            = std::max(1, support);
        double support_sum = 0.0;
        for (int item = 0; item < support; ++item) {
            support_sum += weights[static_cast<std::size_t>(item)];
        }

        TargetDistribution distribution;
        distribution.ids.resize(static_cast<std::size_t>(support));
        distribution.probabilities.resize(static_cast<std::size_t>(support));
        for (int item = 0; item < support; ++item) {
            distribution.ids[static_cast<std::size_t>(item)] =
                ranked[static_cast<std::size_t>(item)].second;
            distribution.probabilities[static_cast<std::size_t>(item)] =
                weights[static_cast<std::size_t>(item)] / support_sum;
        }
        return distribution;
    }

    double distribution_probability(const TargetDistribution& distribution, int token) {
        for (std::size_t item = 0; item < distribution.ids.size(); ++item) {
            if (distribution.ids[item] == token) return distribution.probabilities[item];
        }
        return 0.0;
    }

    double sparse_proposal_probability(const std::vector<std::int32_t>& candidate_ids,
                                       const std::vector<float>& proposal_q, int row, int draft,
                                       int token) {
        for (int candidate = 0; candidate < kSparseCandidates; ++candidate) {
            const std::size_t index = sparse_candidate_index(row, draft, candidate);
            if (candidate_ids[index] == token) return proposal_q[index];
        }
        return 0.0;
    }

    int sample_target_distribution(const TargetDistribution& distribution, double uniform) {
        double cumulative = 0.0;
        for (std::size_t item = 0; item < distribution.ids.size(); ++item) {
            cumulative += distribution.probabilities[item];
            if (uniform < cumulative) return distribution.ids[item];
        }
        return distribution.ids.back();
    }

    int sample_sparse_residual(const TargetDistribution& target,
                               const std::vector<std::int32_t>& candidate_ids,
                               const std::vector<float>& proposal_q, int row, int draft,
                               double uniform, bool subtract_q) {
        const auto proposal = [&](int token) {
            return subtract_q
                       ? sparse_proposal_probability(candidate_ids, proposal_q, row, draft, token)
                       : 0.0;
        };
        double mass = 0.0;
        for (std::size_t item = 0; item < target.ids.size(); ++item) {
            const double q = proposal(target.ids[item]);
            mass += std::max(target.probabilities[item] - q, 0.0);
        }
        if (!(mass > 0.0)) return target.ids.front();
        const double goal = uniform * mass;
        double cumulative = 0.0;
        int selected      = target.ids.back();
        for (std::size_t item = 0; item < target.ids.size(); ++item) {
            const double q = proposal(target.ids[item]);
            const double residual = std::max(target.probabilities[item] - q, 0.0);
            if (!(residual > 0.0)) continue;
            cumulative += residual;
            selected = target.ids[item];
            if (goal < cumulative) return selected;
        }
        return selected;
    }

    struct SparseExpected {
        std::vector<std::int32_t> licensed_tokens;
        std::vector<std::int32_t> licensed_counts;
        std::vector<std::int32_t> accepted;
        std::vector<std::int32_t> lengths;
        std::vector<std::int32_t> anchors;
    };

    // Block verification's host form (speculative_round.h) for one sampled row of `extent` drafts:
    // its accepted count and terminal token, from FP64 laws of the same processed targets.
    std::pair<int, int> sparse_block_row(const std::vector<std::uint16_t>& logits, int row, int extent,
                                         const std::vector<std::int32_t>& drafts,
                                         const std::vector<std::int32_t>& candidate_ids,
                                         const std::vector<float>& proposal_q,
                                         const ops::SamplingConfig& config,
                                         const std::vector<std::int32_t>& token_counts, int length,
                                         std::vector<std::int32_t>& draft_counts) {
        std::vector<TargetDistribution> targets;
        for (int column = 0; column <= extent; ++column) {
            targets.push_back(sparse_target_distribution(logits, row, column, config, token_counts, drafts,
                                                         draft_counts));
        }
        double weight = 1.0, accepted_weight = 1.0;
        int tau       = 0;
        for (int i = 1; i <= extent; ++i) {
            const int column = i - 1;
            const int draft  = drafts[static_cast<std::size_t>(row) * kSparseDrafts + column];
            const double p   = distribution_probability(targets[static_cast<std::size_t>(column)], draft);
            const double q   = sparse_proposal_probability(candidate_ids, proposal_q, row, column, draft);
            weight           = q > 0.0 ? std::min(weight * p / q, 1.0) : 0.0;
            double threshold = weight;
            if (i < extent) {
                const TargetDistribution& next = targets[static_cast<std::size_t>(i)];
                double s                       = 0.0;
                for (std::size_t item = 0; item < next.ids.size(); ++item) {
                    s += std::max(weight * next.probabilities[item] -
                                      sparse_proposal_probability(candidate_ids, proposal_q, row, i, next.ids[item]),
                                  0.0);
                }
                const double denominator = s + 1.0 - weight;
                threshold                = denominator > 0.0 ? s / denominator : 1.0;
            }
            if (oracle_uniform(config.seed, length + i, ops::kSamplePurposeSpeculativeBlockAccept,
                               static_cast<std::uint32_t>(i)) < threshold) {
                tau             = i;
                accepted_weight = weight;
            }
        }
        const TargetDistribution& at = targets[static_cast<std::size_t>(tau)];
        if (tau == extent) {
            return {tau, sample_target_distribution(
                             at, oracle_uniform(config.seed, length + extent + 1, ops::kSamplePurposeSpeculativeBonus))};
        }
        const auto residual = [&](std::size_t item) {
            return std::max(accepted_weight * at.probabilities[item] -
                                sparse_proposal_probability(candidate_ids, proposal_q, row, tau, at.ids[item]),
                            0.0);
        };
        double mass = 0.0;
        for (std::size_t item = 0; item < at.ids.size(); ++item) mass += residual(item);
        if (!(mass > 0.0)) return {tau, at.ids.front()};
        const double goal = oracle_uniform(config.seed, length + tau + 1, ops::kSamplePurposeSpeculativeCorrection) * mass;
        double cumulative = 0.0;
        int selected      = at.ids.back();
        for (std::size_t item = 0; item < at.ids.size(); ++item) {
            const double value = residual(item);
            if (!(value > 0.0)) continue;
            cumulative += value;
            selected = at.ids[item];
            if (goal < cumulative) return {tau, selected};
        }
        return {tau, selected};
    }

    SparseExpected sparse_accept_oracle(const std::vector<std::uint16_t>& logits,
                                        const std::vector<std::int32_t>& drafts,
                                        const std::vector<std::int32_t>& candidate_ids,
                                        const std::vector<float>& proposal_q,
                                        const std::vector<std::int32_t>& extents,
                                        const std::vector<std::int32_t>& initial_lengths,
                                        const std::vector<ops::SamplingConfig>& configs,
                                        const std::vector<std::int32_t>& token_counts,
                                        bool block = false) {
        SparseExpected expected{
            .licensed_tokens = std::vector<std::int32_t>(kSparseColumns * kSparseBatch, 0),
            .licensed_counts = std::vector<std::int32_t>(kSparseBatch),
            .accepted        = std::vector<std::int32_t>(kSparseBatch),
            .lengths         = initial_lengths,
            .anchors         = std::vector<std::int32_t>(kSparseBatch),
        };
        // Rows are independent; each worker owns its draft-count scratch.
        parallel_ranges(kSparseBatch, kSparseBatch, [&](std::int64_t begin, std::int64_t end) {
            std::vector<std::int32_t> draft_counts(static_cast<std::size_t>(kSparseTokenDomain), 0);
            for (auto row = static_cast<int>(begin); row < end; ++row) {
                const int extent =
                    std::clamp(extents[static_cast<std::size_t>(row)], 0, kSparseDrafts);
                int accepted_count = 0;
                int terminal_token = 0;
                const bool block_row =
                    block && configs[static_cast<std::size_t>(row)].temperature > 0.0f &&
                    !configs[static_cast<std::size_t>(row)].gumbel_max;
                if (block_row) {
                    std::tie(accepted_count, terminal_token) = sparse_block_row(
                        logits, row, extent, drafts, candidate_ids, proposal_q,
                        configs[static_cast<std::size_t>(row)], token_counts,
                        initial_lengths[static_cast<std::size_t>(row)], draft_counts);
                }
                for (int column = 0; !block_row && column <= extent; ++column) {
                    const TargetDistribution target = sparse_target_distribution(
                        logits, row, column, configs[static_cast<std::size_t>(row)], token_counts,
                        drafts, draft_counts);
                    if (column == extent) {
                        const double uniform = oracle_uniform(
                            configs[static_cast<std::size_t>(row)].seed,
                            initial_lengths[static_cast<std::size_t>(row)] + extent + 1,
                            ops::kSamplePurposeSpeculativeBonus);
                        terminal_token = sample_target_distribution(target, uniform);
                        break;
                    }

                    const int draft =
                        drafts[static_cast<std::size_t>(row) * kSparseDrafts + column];
                    if (!(configs[static_cast<std::size_t>(row)].temperature > 0.0f)) {
                        if (target.ids.front() == draft) {
                            ++accepted_count;
                            continue;
                        }
                        terminal_token = target.ids.front();
                        break;
                    }

                    const double p = distribution_probability(target, draft);
                    const double q =
                        sparse_proposal_probability(candidate_ids, proposal_q, row, column, draft);
                    const double uniform =
                        oracle_uniform(configs[static_cast<std::size_t>(row)].seed,
                                       initial_lengths[static_cast<std::size_t>(row)] + column + 1,
                                       ops::kSamplePurposeSpeculativeAccept);
                    // A draft missing from its candidates (q = 0) is rejected and corrected
                    // from p itself.
                    if (q > 0.0 && (p >= q || uniform * q < p)) {
                        ++accepted_count;
                        continue;
                    }
                    const double correction_uniform =
                        oracle_uniform(configs[static_cast<std::size_t>(row)].seed,
                                       initial_lengths[static_cast<std::size_t>(row)] + column + 1,
                                       ops::kSamplePurposeSpeculativeCorrection);
                    terminal_token = sample_sparse_residual(target, candidate_ids, proposal_q, row,
                                                            column, correction_uniform, q > 0.0);
                    break;
                }

                const std::size_t row_base   = static_cast<std::size_t>(row) * kSparseColumns;
                const std::size_t draft_base = static_cast<std::size_t>(row) * kSparseDrafts;
                for (int item = 0; item < accepted_count; ++item) {
                    expected.licensed_tokens[row_base + item] = drafts[draft_base + item];
                }
                expected.licensed_tokens[row_base + accepted_count]     = terminal_token;
                expected.licensed_counts[static_cast<std::size_t>(row)] = accepted_count + 1;
                expected.accepted[static_cast<std::size_t>(row)]        = accepted_count;
                expected.lengths[static_cast<std::size_t>(row)] += accepted_count + 1;
                expected.anchors[static_cast<std::size_t>(row)] = terminal_token;
            }
        });
        return expected;
    }

    int execute_sparse_accept_case(
        const std::string& label, const std::vector<std::int32_t>& target_tokens,
        const std::vector<std::uint16_t>& logits, const std::vector<std::int32_t>& drafts,
        const std::vector<std::int32_t>& candidate_ids, const std::vector<float>& proposal_q,
        const std::vector<std::int32_t>& extents, const std::vector<std::int32_t>& initial_lengths,
        const std::vector<std::int32_t>& initial_anchors,
        const std::vector<ops::SamplingConfig>& host_configs,
        const std::vector<std::int32_t>& token_counts,
        ops::SpeculativeAcceptExecutionEnvelope envelope, bool mtp_onehot = false) {
        const SparseExpected expected =
            sparse_accept_oracle(logits, drafts, candidate_ids, proposal_q, extents,
                                 initial_lengths, host_configs, token_counts, envelope.block_verification);

        DeviceBuffer d_target_tokens                    = to_device(target_tokens);
        DeviceBuffer d_logits                           = upload_logits(logits);
        DeviceBuffer d_drafts                           = to_device(drafts);
        DeviceBuffer d_candidate_ids                    = to_device(candidate_ids);
        DeviceBuffer d_proposal_q                       = to_device(proposal_q);
        DeviceBuffer d_extents                          = to_device(extents);
        DeviceBuffer d_token_counts                     = to_device(token_counts);
        std::vector<ops::SamplingConfig> device_configs = host_configs;
        for (int row = 0; row < kSparseBatch; ++row) {
            device_configs[static_cast<std::size_t>(row)].token_counts =
                static_cast<std::int32_t*>(d_token_counts.p) +
                static_cast<std::size_t>(row) * kSparseTokenDomain;
        }
        std::optional<DeviceBuffer> d_masks;
        if (!masks.empty()) {
            d_masks.emplace(to_device(masks));
            for (int row = 0; row < kSparseBatch; ++row) {
                device_configs[row].mask = {static_cast<const std::uint32_t*>(d_masks->p) +
                                                row * kSparseColumns * mask_words,
                                            mask_words};
            }
        }
        DeviceBuffer d_configs = to_device(device_configs);

        GuardedDeviceBuffer d_lengths(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_anchors(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_licensed(kSparseColumns * kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_licensed_counts(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_accepted(kSparseBatch * sizeof(std::int32_t));
        initialize(d_lengths, initial_lengths);
        initialize(d_anchors, initial_anchors);
        d_licensed.fill(0xcd);
        d_licensed_counts.fill(0xef);
        d_accepted.fill(0xab);

        Tensor target_tensor(d_target_tokens.p, DType::I32, {kSparseColumns, kSparseBatch});
        Tensor logits_tensor(d_logits.p, g_logits_dtype,
                             {kSparsePhysicalRows, kSparseColumns, kSparseBatch});
        Tensor drafts_tensor(d_drafts.p, DType::I32, {kSparseDrafts, kSparseBatch});
        Tensor candidate_tensor(d_candidate_ids.p, DType::I32,
                                {kSparseCandidates, kSparseDrafts, kSparseBatch});
        Tensor q_tensor(d_proposal_q.p, DType::FP32,
                        {kSparseCandidates, kSparseDrafts, kSparseBatch});
        Tensor extent_tensor(d_extents.p, DType::I32, {kSparseBatch});
        Tensor lengths_tensor(d_lengths.data(), DType::I32, {kSparseBatch});
        Tensor anchors_tensor(d_anchors.data(), DType::I32, {kSparseBatch});
        Tensor licensed_tensor(d_licensed.data(), DType::I32, {kSparseColumns, kSparseBatch});
        Tensor licensed_counts_tensor(d_licensed_counts.data(), DType::I32, {kSparseBatch});
        Tensor accepted_tensor(d_accepted.data(), DType::I32, {kSparseBatch});
        const std::size_t workspace_bytes =
            mtp_onehot
                ? ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                      kSparseTokenDomain, kSparseDrafts, kSparseDrafts, kSparseBatch, kSparseBatch)
                : ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                      kSparseTokenDomain, envelope, kSparseDrafts, kSparseDrafts, kSparseBatch,
                      kSparseBatch);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 1));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        const auto launch = [&](cudaStream_t stream) {
            if (mtp_onehot) {
                ops::speculative_accept_greedy_drafts(
                    target_tensor, logits_tensor, drafts_tensor, extent_tensor, lengths_tensor,
                    anchors_tensor, licensed_tensor, licensed_counts_tensor, accepted_tensor,
                    kSparseTokenDomain, static_cast<const ops::SamplingConfig*>(d_configs.p),
                    workspace, stream);
                return;
            }
            ops::speculative_accept_sparse_drafts(
                target_tensor, logits_tensor, drafts_tensor, candidate_tensor, q_tensor,
                extent_tensor, lengths_tensor, anchors_tensor, licensed_tensor,
                licensed_counts_tensor, accepted_tensor, kSparseTokenDomain,
                static_cast<const ops::SamplingConfig*>(d_configs.p), envelope, workspace, stream);
        };
        launch(nullptr);
        cuda_synchronize();

        const auto check_result = [&](const SparseExpected& wanted, const std::string& phase) {
            int checks = verify_exact((label + phase + " licensed tokens").c_str(),
                                      read<std::int32_t>(d_licensed, wanted.licensed_tokens.size()),
                                      wanted.licensed_tokens);
            checks += verify_exact((label + phase + " licensed counts").c_str(),
                                   read<std::int32_t>(d_licensed_counts, kSparseBatch),
                                   wanted.licensed_counts);
            checks += verify_exact((label + phase + " accepted drafts").c_str(),
                                   read<std::int32_t>(d_accepted, kSparseBatch), wanted.accepted);
            checks += verify_exact((label + phase + " provisional lengths").c_str(),
                                   read<std::int32_t>(d_lengths, kSparseBatch), wanted.lengths);
            checks += verify_exact((label + phase + " provisional anchors").c_str(),
                                   read<std::int32_t>(d_anchors, kSparseBatch), wanted.anchors);
            if (mtp_onehot) {
                auto committed_counts = token_counts;
                for (int row = 0; row < kSparseBatch; ++row) {
                    for (int col = 0; col < wanted.licensed_counts[row]; ++col) {
                        ++committed_counts[static_cast<std::size_t>(row) * kSparseTokenDomain +
                                           wanted.licensed_tokens[row * kSparseColumns + col]];
                    }
                }
                checks += verify_exact((label + phase + " licensed history only").c_str(),
                                       from_device<int>(d_token_counts, committed_counts.size()),
                                       committed_counts);
            }
            return checks;
        };
        int failures = check_result(expected, " eager");
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) ++failures;
        failures += scratch.verify_guards(label + " workspace");
        observed_workspace = std::max(observed_workspace, workspace.peak_used());
        if (kSparseBatch == 1 || kSparseBatch == 8) {
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "sparse graph stream");
            {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable executable;
                definition.capture(stream, [&] { launch(stream); });
                executable.instantiate(definition);
                for (int pass = 0; pass < 3; ++pass) {
                    auto next_extents = extents;
                    auto next_lengths = initial_lengths;
                    if (pass == 1)
                        for (int row = 0; row < kSparseBatch; ++row) {
                            next_extents[row] = (row + kSparseDrafts / 2) % (kSparseDrafts + 1);
                            next_lengths[row] += 4096;
                        }
                    const bool change_inputs =
                        !mtp_onehot && !envelope.all_rows_greedy_without_penalties &&
                        kSparseBatch == 8 &&
                        (kSparseDrafts == 1 || kSparseDrafts == 7 || kSparseDrafts == 15);
                    std::vector<std::uint16_t> replay_logits;
                    std::vector<float> replay_q;
                    if (change_inputs) {
                        replay_logits = logits;
                        replay_q      = proposal_q;
                        if (pass == 1) {
                            for (auto& value : replay_logits)
                                value = f32_to_bf16(2.0f * bf16_to_f32(value));
                            for (int row = 0; row < kSparseBatch; ++row)
                                if (host_configs[row].temperature > 0.0f)
                                    for (int column = 0; column < kSparseDrafts; ++column) {
                                        const int base = sparse_candidate_index(row, column, 0);
                                        int rank       = 0;
                                        while (rank < 16 &&
                                               candidate_ids[base + rank] !=
                                                   drafts[row * kSparseDrafts + column])
                                            ++rank;
                                        // A proposal-miss fixture keeps its q.
                                        if (rank == 16) continue;
                                        std::fill_n(replay_q.begin() + base, 16, 0.0f);
                                        replay_q[base + rank]            = 0.75f;
                                        replay_q[base + (rank + 1) % 16] = 0.25f;
                                    }
                        }
                        reupload_logits(d_logits, replay_logits);
                        d_proposal_q.copy_from_host(replay_q.data(),
                                                    replay_q.size() * sizeof(float));
                    }
                    const auto& current_logits = change_inputs ? replay_logits : logits;
                    const auto& current_q      = change_inputs ? replay_q : proposal_q;
                    initialize(d_lengths, next_lengths);
                    initialize(d_anchors, initial_anchors);
                    if (mtp_onehot) {
                        d_token_counts.copy_from_host(token_counts.data(),
                                                      token_counts.size() * sizeof(int));
                    }
                    d_extents.copy_from_host(next_extents.data(),
                                             next_extents.size() * sizeof(int));
                    cuda_synchronize();
                    executable.launch(stream);
                    cuda_synchronize(stream);
                    const auto wanted = sparse_accept_oracle(current_logits, drafts, candidate_ids,
                                                             current_q, next_extents, next_lengths,
                                                             host_configs, token_counts,
                                                             envelope.block_verification);
                    failures += check_result(wanted, " replay " + std::to_string(pass));
                    if (change_inputs) {
                        failures += verify_logits_unchanged("replay logits readonly", d_logits, current_logits);
                        failures += verify_exact("replay q readonly",
                                                 from_device<float>(d_proposal_q, current_q.size()),
                                                 current_q);
                    }
                    failures += verify_exact("sparse extent readonly",
                                             from_device<int>(d_extents, next_extents.size()),
                                             next_extents);
                    failures += scratch.verify_guards(label + " replay workspace");
                    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes)
                        ++failures;
                }
            }
            cuda_check(cudaStreamDestroy(stream), "destroy sparse graph stream");
        }
        failures += verify_logits_unchanged("sparse logits readonly", d_logits, logits);
        failures +=
            verify_exact("sparse targets readonly",
                         from_device<int>(d_target_tokens, target_tokens.size()), target_tokens);
        failures += verify_exact("sparse drafts readonly",
                                 from_device<int>(d_drafts, drafts.size()), drafts);
        failures +=
            verify_exact("sparse candidate ids readonly",
                         from_device<int>(d_candidate_ids, candidate_ids.size()), candidate_ids);
        failures += verify_exact("sparse actual q readonly",
                                 from_device<float>(d_proposal_q, proposal_q.size()), proposal_q);
        const auto* config_bytes = reinterpret_cast<const std::uint8_t*>(device_configs.data());
        failures += verify_exact(
            "sparse configs readonly", from_device<std::uint8_t>(d_configs, d_configs.bytes),
            std::vector<std::uint8_t>(config_bytes, config_bytes + d_configs.bytes));
        if (!mtp_onehot) {
            failures += verify_exact((label + " token counts read-only").c_str(),
                                     from_device<std::int32_t>(d_token_counts, token_counts.size()),
                                     token_counts);
        }
        failures += d_lengths.verify_guards((label + " lengths guards").c_str());
        failures += d_anchors.verify_guards((label + " anchors guards").c_str());
        failures += d_licensed.verify_guards((label + " licensed guards").c_str());
        failures += d_licensed_counts.verify_guards((label + " licensed-count guards").c_str());
        failures += d_accepted.verify_guards((label + " accepted guards").c_str());
        return failures;
    }

    int sparse_greedy_direct_case(int pattern = 0, bool general = false, int fixed_reject = -1,
                                  int fixed_extent = -1) {
        std::vector<std::int32_t> targets(kSparseColumns * kSparseBatch),
            drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch), lengths(kSparseBatch), anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 3);
        for (int row = 0; row < kSparseBatch; ++row) {
            const int kind = (row + pattern) % 7;
            extents[row]   = kind == 0   ? kSparseDrafts
                             : kind == 1 ? 0
                             : kind == 5 ? -2
                             : kind == 6 ? kSparseDrafts + 3
                                         : kSparseDrafts;
            if (fixed_extent >= 0) extents[row] = fixed_extent;
            const int extent = std::clamp(extents[row], 0, kSparseDrafts);
            const int reject = fixed_reject >= 0 ? fixed_reject
                               : kind == 2       ? 0
                               : kind == 3       ? kSparseDrafts / 2
                               : kind == 4       ? kSparseDrafts - 1
                                                 : extent;
            lengths[row]     = 4096 + row * 13;
            for (int col = 0; col < kSparseColumns; ++col) {
                const int target                             = 100000 + row * 128 + col;
                targets[row * kSparseColumns + col]          = target;
                logits[sparse_logit_index(row, col, target)] = f32_to_bf16(20.0f);
                for (int v = kSparseTokenDomain; v < kSparsePhysicalRows; ++v)
                    logits[sparse_logit_index(row, col, v)] = f32_to_bf16(100.0f);
            }
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < kSparseCandidates; ++rank)
                    ids[base + rank] = 30000 + row * 1024 + col * 16 + rank;
                ids[base]                         = targets[row * kSparseColumns + col];
                const int rank                    = col == reject && reject < extent ? 15 : 0;
                drafts[row * kSparseDrafts + col] = ids[base + rank];
                q[base + rank]                    = 1.0f;
            }
        }
        return execute_sparse_accept_case("sparse greedy K=" + std::to_string(kSparseDrafts) +
                                              " B=" + std::to_string(kSparseBatch),
                                          targets, logits, drafts, ids, q, extents, lengths,
                                          anchors, configs, history, {!general});
    }

    // block: the sampled rows accept by block verification (the greedy rows are unchanged).
    int generated_general_case(bool one_hot = false, bool mtp_onehot = false, int variant = 0,
                               bool block = false) {
        std::vector<int> targets(kSparseColumns * kSparseBatch),
            drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch), lengths(kSparseBatch), anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        for (int row = 0; row < kSparseBatch; ++row) {
            const int kind        = (row + kSparseDrafts + variant) % 4;
            auto& cfg             = configs[row];
            cfg.temperature       = (kind == 1 || kind == 2) ? 0.0f : 0.75f;
            cfg.top_k             = kind == 3 ? 13 : 20;
            cfg.top_p             = kind == 3 ? 0.78f : 1.0f;
            cfg.min_p             = kind == 3 ? 0.3f : 0.0f;
            cfg.presence_penalty  = kind == 1 || kind == 3 ? 0.5f : 0.0f;
            cfg.frequency_penalty = kind == 1 || kind == 3 ? 0.125f : 0.0f;
            if (variant >= 4) {
                cfg.presence_penalty *= -1.0f;
                cfg.frequency_penalty *= -1.0f;
            }
            cfg.seed         = 10007 + 31 * row + 17 * kSparseDrafts;
            lengths[row]     = 9000 + 37 * row;
            const int extent = row == kSparseBatch - 1 ? kSparseDrafts
                               : row % 4 == 0          ? 0
                                                       : std::max(1, kSparseDrafts - row % 3);
            extents[row]     = extent;
            const int style  = (2 * row + kSparseDrafts + variant) % 5;
            const int reject = style == 0 || style == 4 ? extent
                               : style == 1             ? 0
                               : style == 2             ? extent / 2
                                                        : std::max(0, extent - 1);
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < 16; ++rank) {
                    ids[base + rank] = 10000 + row * 4096 + col * 32 + rank;
                    q[base + rank]   = cfg.temperature > 0.0f && !one_hot ? 1.0f / 16.0f
                                       : rank == 0                        ? 1.0f
                                                                          : 0.0f;
                    history[row * kSparseTokenDomain + ids[base + rank]] = (col + rank) % 3;
                }
                drafts[row * kSparseDrafts + col] = ids[base];
                if (!one_hot && kind == 0 && col == reject && reject < extent)
                    drafts[row * kSparseDrafts + col] = ids[base + 9];
            }
            for (int col = 0; col < kSparseColumns; ++col) {
                const int base = 10000 + row * 4096 + col * 32;
                if (col < reject && col < kSparseDrafts) {
                    targets[row * kSparseColumns + col] = drafts[row * kSparseDrafts + col];
                    logits[sparse_logit_index(row, col, targets[row * kSparseColumns + col])] =
                        f32_to_bf16(16.0f);
                } else {
                    for (int rank = 0; rank < 20; ++rank)
                        logits[sparse_logit_index(row, col, base + 1 + rank)] =
                            f32_to_bf16(2.0f - rank * 0.0625f);
                    targets[row * kSparseColumns + col] = base + 1;
                }
                for (int v = kSparseTokenDomain; v < kSparsePhysicalRows; ++v)
                    logits[sparse_logit_index(row, col, v)] = f32_to_bf16(100.0f);
            }
        }
        return execute_sparse_accept_case(std::string(mtp_onehot ? "MTP onehot" : "sparse") +
                                              (block ? " block" : "") +
                                              " general K=" + std::to_string(kSparseDrafts) +
                                              " B=" + std::to_string(kSparseBatch) +
                                              " variant=" + std::to_string(variant),
                                          targets, logits, drafts, ids, q, extents, lengths,
                                          anchors, configs, history,
                                          {.all_rows_greedy_without_penalties = false, .block_verification = block},
                                          mtp_onehot);
    }

    int grammar_mask_case() {
        std::vector<int> targets(kSparseColumns * kSparseBatch, 42),
            drafts(kSparseDrafts * kSparseBatch),
            ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch, kSparseDrafts), lengths(kSparseBatch, 70),
            anchors(kSparseBatch, 0);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(12.0f));
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        masks.assign(kSparseColumns * kSparseBatch * mask_words, 0);
        const int a = kSparseTokenDomain - 2, b = kSparseTokenDomain - 1, x = 42;
        for (int row = 0; row < kSparseBatch; ++row) {
            configs[row].temperature = row < kSparseBatch / 2 ? 0.0f : 1.0f;
            configs[row].seed        = 8123 + row;
            for (int col = 0; col < kSparseColumns; ++col) {
                for (int token : {a, b}) {
                    masks[(row * kSparseColumns + col) * mask_words + token / 32] |=
                        1u << (token % 32);
                    logits[sparse_logit_index(row, col, token)] = f32_to_bf16(0.0f);
                }
                if (col < kSparseDrafts) {
                    const int base = sparse_candidate_index(row, col, 0);
                    for (int c = 0; c < 16; ++c) ids[base + c] = c + 100;
                    ids[base]     = a;
                    ids[base + 1] = x;
                    q[base] = q[base + 1]             = 0.5f;
                    drafts[row * kSparseDrafts + col] = (row + col) % 2 ? x : a;
                }
            }
        }
        // p(a)=p(b)=.5, q(a)=q(x)=.5: a accepts, invalid x corrects to b with probability 1.
        return execute_sparse_accept_case("sparse grammar mask", targets, logits, drafts, ids, q,
                                          extents, lengths, anchors, configs, history, {false});
    }

    // A rejection whose residual rounds to zero under a grammar mask (candidates UV-42; vLLM #65176 emitted token 0
    // from a logit gap of ~14). The mask allows a and b only, logit(a) = 0 and logit(b) = -gap; one draft, b, with
    // q(b) above p(b) (twice it, at least 2^-25) and q(a) = 1 - q(b). The draft is rejected (its uniform above 0.6),
    // and the correction max(p - q, 0) has mass ~ q(b) - p(b): positive in FP32 at the small gaps, rounded to zero
    // from about 17 (p(a) and q(a) both 1.0f), where the rule falls back to the support's first token. Both give a,
    // never b, the masked token 0 or a token outside the mask, on the token rule and on block verification.
    int zero_residual_mask_case(bool block) {
        constexpr int kGaps[] = {10, 14, 17, 18, 24, 40, 64, 87};
        std::vector<int> targets(kSparseColumns * kSparseBatch, 0), drafts(kSparseDrafts * kSparseBatch, 0),
            ids(kSparseCandidates * kSparseDrafts * kSparseBatch), extents(kSparseBatch, 1),
            lengths(kSparseBatch, 300), anchors(kSparseBatch, 0);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * kSparseColumns *
                                              kSparseBatch,
                                          f32_to_bf16(12.0f));
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        masks.assign(kSparseColumns * kSparseBatch * mask_words, 0);
        const int a = kSparseTokenDomain - 2, b = kSparseTokenDomain - 1;
        for (int row = 0; row < kSparseBatch; ++row) {
            const double gap = kGaps[row % 8];
            const double pb  = std::exp(-gap) / (1.0 + std::exp(-gap));
            const auto qb    = static_cast<float>(std::max(2.0 * pb, std::ldexp(1.0, -25)));
            configs[row].temperature = 1.0f;
            std::uint64_t seed       = 1;
            while (!(oracle_uniform(seed, lengths[row] + 1, ops::kSamplePurposeSpeculativeAccept) > 0.6f &&
                     oracle_uniform(seed, lengths[row] + 1, ops::kSamplePurposeSpeculativeBlockAccept, 1) > 0.6f)) {
                ++seed;
            }
            configs[row].seed = seed;
            for (int col = 0; col < kSparseColumns; ++col) {
                for (int token : {a, b}) {
                    masks[(row * kSparseColumns + col) * mask_words + token / 32] |= 1u << (token % 32);
                }
                logits[sparse_logit_index(row, col, a)] = f32_to_bf16(0.0f);
                logits[sparse_logit_index(row, col, b)] = f32_to_bf16(static_cast<float>(-gap));
                targets[row * kSparseColumns + col]     = a;
            }
            for (int col = 0; col < kSparseDrafts; ++col) {
                const std::size_t base = sparse_candidate_index(row, col, 0);
                for (int c = 0; c < kSparseCandidates; ++c) { ids[base + c] = 100 + c; }
                ids[base]     = a;
                ids[base + 1] = b;
                q[base]       = 1.0f - qb;
                q[base + 1]   = qb;
            }
            drafts[row * kSparseDrafts] = b;
        }
        const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = false,
                                                               .block_verification         = block};
        const SparseExpected oracle =
            sparse_accept_oracle(logits, drafts, ids, q, extents, lengths, configs, history, block);
        int failures = 0;
        for (int row = 0; row < kSparseBatch; ++row) {
            if (oracle.accepted[row] != 0 || oracle.anchors[row] != a) {
                std::cerr << "zero-residual oracle row " << row << ": accepted " << oracle.accepted[row] << ", token "
                          << oracle.anchors[row] << " (expected 0 and the support's a)\n";
                ++failures;
            }
        }
        return failures + execute_sparse_accept_case(std::string("sparse zero residual under a mask") +
                                                         (block ? " block" : ""),
                                                     targets, logits, drafts, ids, q, extents, lengths, anchors,
                                                     configs, history, envelope);
    }

    // Block verification with a zero draw (RX-10): one draft b that the target's mask excludes (P(b) = 0, so the
    // chain's threshold p_1 is 0) and a seed whose block uniform at that position is exactly 0 on the 24-bit grid.
    // The chain must fail (accepted 0, the correction a: the only token the target allows); eta <= threshold accepted
    // b, a token the target gives no probability.
    int zero_draw_block_case() {
        std::vector<int> targets(kSparseColumns * kSparseBatch, 0), drafts(kSparseDrafts * kSparseBatch, 0),
            ids(kSparseCandidates * kSparseDrafts * kSparseBatch), extents(kSparseBatch, 1),
            lengths(kSparseBatch, 300), anchors(kSparseBatch, 0);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * kSparseColumns *
                                              kSparseBatch,
                                          f32_to_bf16(12.0f));
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        masks.assign(kSparseColumns * kSparseBatch * mask_words, 0);
        const int a = kSparseTokenDomain - 2, b = kSparseTokenDomain - 1;
        // The uniform's key holds no row: one seed serves every row at the same position. About 2^24 seeds a hit.
        std::uint64_t seed = 1;
        while (oracle_uniform(seed, lengths[0] + 1, ops::kSamplePurposeSpeculativeBlockAccept, 1) != 0.0f) { ++seed; }
        for (int row = 0; row < kSparseBatch; ++row) {
            configs[row].temperature = 1.0f;
            configs[row].seed        = seed;
            for (int col = 0; col < kSparseColumns; ++col) {
                masks[(row * kSparseColumns + col) * mask_words + a / 32] |= 1u << (a % 32);
                logits[sparse_logit_index(row, col, a)] = f32_to_bf16(0.0f);
                logits[sparse_logit_index(row, col, b)] = f32_to_bf16(1.0f);
                targets[row * kSparseColumns + col]     = a;
            }
            for (int col = 0; col < kSparseDrafts; ++col) {
                const std::size_t base = sparse_candidate_index(row, col, 0);
                for (int c = 0; c < kSparseCandidates; ++c) { ids[base + c] = 100 + c; }
                ids[base]     = a;
                ids[base + 1] = b;
                q[base]       = 0.5f;
                q[base + 1]   = 0.5f;
            }
            drafts[row * kSparseDrafts] = b;
        }
        const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = false,
                                                               .block_verification         = true};
        const SparseExpected oracle =
            sparse_accept_oracle(logits, drafts, ids, q, extents, lengths, configs, history, true);
        int failures = 0;
        for (int row = 0; row < kSparseBatch; ++row) {
            if (oracle.accepted[row] != 0 || oracle.anchors[row] != a) {
                std::cerr << "zero-draw block oracle row " << row << ": accepted " << oracle.accepted[row]
                          << ", token " << oracle.anchors[row] << " (expected 0 and the allowed a)\n";
                ++failures;
            }
        }
        std::cout << "zero-draw block case: seed " << seed << '\n';
        return failures + execute_sparse_accept_case("sparse block zero draw against a zero threshold", targets, logits,
                                                     drafts, ids, q, extents, lengths, anchors, configs, history,
                                                     envelope);
    }

    int repeated_history_case(bool stochastic, bool mtp_onehot = false) {
        std::vector<int> targets(kSparseColumns * kSparseBatch, 100),
            drafts(kSparseDrafts * kSparseBatch, 100);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch, kSparseDrafts), lengths(kSparseBatch, 7000),
            anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        for (int row = 0; row < kSparseBatch; ++row) {
            auto& cfg                               = configs[row];
            cfg.temperature                         = stochastic ? 1.0f : 0.0f;
            cfg.top_k                               = 2;
            cfg.frequency_penalty                   = 1.0f;
            cfg.seed                                = 523 + row;
            history[row * kSparseTokenDomain + 100] = 2;
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < 16; ++rank) ids[base + rank] = 100 + rank;
                q[base] = 1.0f;
            }
            for (int col = 0; col < kSparseColumns; ++col) {
                logits[sparse_logit_index(row, col, 100)] = f32_to_bf16(5.0f);
                logits[sparse_logit_index(row, col, 101)] = f32_to_bf16(0.5f);
            }
        }
        return execute_sparse_accept_case(
            std::string(mtp_onehot ? "MTP onehot" : "sparse") + " repeated-history K=" +
                std::to_string(kSparseDrafts) + (stochastic ? " stochastic" : " greedy"),
            targets, logits, drafts, ids, q, extents, lengths, anchors, configs, history, {false},
            mtp_onehot);
    }

    int sparse_general_mixed_case() {
        std::vector<std::int32_t> targets(kSparseColumns * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<std::int32_t> drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::int32_t> candidate_ids(kSparseCandidates * kSparseDrafts * kSparseBatch);
        std::vector<float> proposal_q(candidate_ids.size(), 0.0f);
        std::vector<std::int32_t> extents{2, 1, 1, kSparseDrafts, 0, 3, 2, 4};
        for (auto& extent : extents) extent = std::min(extent, kSparseDrafts);
        std::vector<std::int32_t> lengths(kSparseBatch);
        std::vector<std::int32_t> anchors(kSparseBatch, -1);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<std::int32_t> token_counts(
            static_cast<std::size_t>(kSparseTokenDomain) * kSparseBatch, 0);

        for (int row = 0; row < kSparseBatch; ++row) {
            lengths[static_cast<std::size_t>(row)]             = 4000 + 31 * row;
            configs[static_cast<std::size_t>(row)].temperature = 1.0f;
            configs[static_cast<std::size_t>(row)].top_k       = 1;
            configs[static_cast<std::size_t>(row)].top_p       = 1.0f;
            configs[static_cast<std::size_t>(row)].seed        = 100 + row;
            for (int draft = 0; draft < kSparseDrafts; ++draft) {
                for (int candidate = 0; candidate < kSparseCandidates; ++candidate) {
                    candidate_ids[sparse_candidate_index(row, draft, candidate)] =
                        1000 + row * 2048 + draft * kSparseCandidates + candidate;
                }
                const std::size_t base = sparse_candidate_index(row, draft, 0);
                drafts[static_cast<std::size_t>(row) * kSparseDrafts + draft] = candidate_ids[base];
                proposal_q[base]                                              = 0.5f;
                proposal_q[base + 1]                                          = 0.5f;
            }

            const int extent = extents[static_cast<std::size_t>(row)];
            for (int column = 0; column < kSparseColumns; ++column) {
                const int token =
                    column < extent ? drafts[static_cast<std::size_t>(row) * kSparseDrafts + column]
                                    : 200000 + row * 8 + column;
                targets[static_cast<std::size_t>(row) * kSparseColumns + column] = token;
                logits[sparse_logit_index(row, column, token)] = f32_to_bf16(12.0f);
                if (column > extent) {
                    const int poison = 240000 + row * kSparseColumns + column;
                    logits[sparse_logit_index(row, column, poison)] = f32_to_bf16(24.0f);
                    targets[static_cast<std::size_t>(row) * kSparseColumns + column] = poison;
                }
            }
        }

        // A committed-history penalty changes row 0's first target argmax.
        configs[0].temperature      = 0.0f;
        configs[0].presence_penalty = 2.0f;
        const int row0_draft        = drafts[0];
        const int row0_alternative  = candidate_ids[sparse_candidate_index(0, 0, 1)];
        logits[sparse_logit_index(0, 0, row0_draft)]       = f32_to_bf16(5.0f);
        logits[sparse_logit_index(0, 0, row0_alternative)] = f32_to_bf16(4.0f);
        targets[0]                                         = row0_draft;
        token_counts[static_cast<std::size_t>(row0_draft)] = 1;

        // p(d)=1/4, q(d)=1/2, and u is inside (p,p/q): row 1 must accept by p/q.
        configs[1].top_k         = 4;
        const int previous_draft = candidate_ids[sparse_candidate_index(1, 0, 0)];
        logits[sparse_logit_index(1, 0, previous_draft)] = f32_to_bf16(-20.0f);
        candidate_ids[sparse_candidate_index(1, 0, 0)]   = kSparseTokenDomain - 1;
        drafts[kSparseDrafts]                            = kSparseTokenDomain - 1;
        targets[kSparseColumns] = candidate_ids[sparse_candidate_index(1, 0, 1)];
        for (int candidate = 0; candidate < 4; ++candidate) {
            const int token = candidate_ids[sparse_candidate_index(1, 0, candidate)];
            logits[sparse_logit_index(1, 0, token)] = f32_to_bf16(0.0f);
        }
        configs[1].seed = find_seed_for_uniform(lengths[1] + 1,
                                                ops::kSamplePurposeSpeculativeAccept, 0.30f, 0.45f);

        // Row 2's draft has p=0. Sparse q removes the two larger target masses, so candidate 3 is
        // the only positive residual correction.
        configs[2].top_k     = 3;
        const int row2_draft = candidate_ids[sparse_candidate_index(2, 0, 0)];
        const int row2_a     = candidate_ids[sparse_candidate_index(2, 0, 1)];
        const int row2_b     = candidate_ids[sparse_candidate_index(2, 0, 2)];
        const int row2_c     = candidate_ids[sparse_candidate_index(2, 0, 3)];
        logits[sparse_logit_index(2, 0, row2_draft)] = f32_to_bf16(-20.0f);
        logits[sparse_logit_index(2, 0, row2_a)]     = f32_to_bf16(3.0f);
        logits[sparse_logit_index(2, 0, row2_b)]     = f32_to_bf16(2.0f);
        logits[sparse_logit_index(2, 0, row2_c)]     = f32_to_bf16(1.0f);
        targets[2 * kSparseColumns]                  = row2_a;
        const std::size_t row2_q                     = sparse_candidate_index(2, 0, 0);
        std::fill_n(proposal_q.begin() + static_cast<std::ptrdiff_t>(row2_q), kSparseCandidates,
                    0.0f);
        proposal_q[row2_q]     = 0.05f;
        proposal_q[row2_q + 1] = 0.70f;
        proposal_q[row2_q + 2] = 0.25f;

        // Row 5 is raw greedy inside the general mixed-batch route.
        configs[5].temperature = 0.0f;

        // Proposal misses: a first draft outside its 16 candidates has q = 0 and must be rejected
        // even when p >= q. Row 6's miss has p = 0 (once accepted unconditionally) over the target
        // p(a) = p(b) = 1/2 with q(a) = 0.9, q(b) = 0.1: the residual max(p - q, 0) would always
        // give b, but the correction is drawn from p, and u < 1/2 gives a. Row 7's miss is the
        // target's only token (p = 1): it is rejected and redrawn from p, which emits the same
        // token with no draft accepted.
        const int row6_miss = 230000 + 6;
        const int row6_a    = candidate_ids[sparse_candidate_index(6, 0, 0)];
        const int row6_b    = candidate_ids[sparse_candidate_index(6, 0, 1)];
        drafts[6 * kSparseDrafts]                 = row6_miss;
        configs[6].top_k                          = 2;
        logits[sparse_logit_index(6, 0, row6_a)]  = f32_to_bf16(1.0f);
        logits[sparse_logit_index(6, 0, row6_b)]  = f32_to_bf16(1.0f);
        targets[6 * kSparseColumns]               = row6_a;
        proposal_q[sparse_candidate_index(6, 0, 0)] = 0.9f;
        proposal_q[sparse_candidate_index(6, 0, 1)] = 0.1f;
        configs[6].seed = find_seed_for_uniform(
            lengths[6] + 1, ops::kSamplePurposeSpeculativeCorrection, 0.10f, 0.40f);
        const int row7_miss = 230000 + 7;
        logits[sparse_logit_index(7, 0, drafts[7 * kSparseDrafts])] = f32_to_bf16(-20.0f);
        drafts[7 * kSparseDrafts]                                   = row7_miss;
        logits[sparse_logit_index(7, 0, row7_miss)]                 = f32_to_bf16(12.0f);
        targets[7 * kSparseColumns]                                 = row7_miss;

        return execute_sparse_accept_case(
            "sparse speculative general mixed B=8", targets, logits, drafts, candidate_ids,
            proposal_q, extents, lengths, anchors, configs, token_counts,
            ops::SpeculativeAcceptExecutionEnvelope{.all_rows_greedy_without_penalties = false});
    }
};

// The unpadded vocabulary has one more sampler group. Include the two
// highest IDs under a mask and a correction outside proposal support.
int unpadded_sparse_cases() {
    constexpr int domain = 262144;
    int failures = 0;
    for (const auto [k, batch] : {std::pair{1, 8}, {2, 5}, {3, 4}, {7, 2}, {7, 1}, {15, 1}, {63, 1}}) {
        SparseAcceptSuite suite(k, batch, domain, domain);
        failures += suite.sparse_greedy_direct_case();
        failures += suite.generated_general_case();
        failures += suite.generated_general_case(false, false, 5);
        failures += suite.generated_general_case(false, false, 2, true);
        if (batch == 8) { failures += suite.sparse_general_mixed_case(); }
        failures += SparseAcceptSuite(k, batch, domain, domain).grammar_mask_case();
        failures += SparseAcceptSuite(k, batch, domain, domain).repeated_history_case(false);
    }
    try {
        (void)ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(domain - 1, {}, 1, 1, 1, 1);
        std::cerr << "sparse query admitted a truncated token domain\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

AcceptExpected accept_state_oracle(const std::vector<std::int32_t>& drafts, std::int32_t accepted,
                                   std::int32_t terminal_token, std::int32_t initial_length) {
    const int k = static_cast<int>(drafts.size());
    AcceptExpected expected{
        .sampled     = std::vector<std::int32_t>(static_cast<std::size_t>(k + 1), 0),
        .num_sampled = accepted + 1,
        .accepted    = accepted,
        .length      = initial_length + accepted + 1,
        .token       = terminal_token,
    };
    for (int i = 0; i < accepted; ++i) {
        expected.sampled[static_cast<std::size_t>(i)] = drafts[static_cast<std::size_t>(i)];
    }
    expected.sampled[static_cast<std::size_t>(accepted)] = terminal_token;
    return expected;
}

int execute_accept_case(const std::string& label, const std::vector<std::int32_t>& target_tokens,
                        const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                        const std::vector<std::int32_t>& drafts, std::int32_t initial_length,
                        int token_domain, ops::SamplingConfig config,
                        const std::vector<std::int32_t>& initial_token_counts,
                        const AcceptExpected& expected) {
    const int k              = static_cast<int>(drafts.size());
    DeviceBuffer d_targets   = to_device(target_tokens);
    DeviceBuffer d_logits    = upload_logits(logits_bits);
    DeviceBuffer d_drafts    = to_device(drafts);
    DeviceBuffer d_counts    = to_device(initial_token_counts);
    config.token_counts      = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config    = device_config(config);
    const auto config_before = from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig));

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_token, std::vector<std::int32_t>{-1234567});
    d_sampled.fill(0x9d);
    initialize(d_num, std::vector<std::int32_t>{-11});
    initialize(d_accepted, std::vector<std::int32_t>{-13});

    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits(d_logits.p, g_logits_dtype, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(
        targets, logits, draft_tensor, extent, length, token, sampled, num_sampled, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " sampled").c_str(), read<std::int32_t>(d_sampled, k + 1),
                                expected.sampled);
    failures += verify_exact((label + " num sampled").c_str(), read<std::int32_t>(d_num, 1),
                             {expected.num_sampled});
    failures += verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                             {expected.accepted});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {expected.length});
    failures +=
        verify_exact((label + " token").c_str(), read<std::int32_t>(d_token, 1), {expected.token});

    failures +=
        verify_exact((label + " target tokens unchanged").c_str(),
                     from_device<std::int32_t>(d_targets, target_tokens.size()), target_tokens);
    failures += verify_logits_unchanged(label + " logits unchanged", d_logits, logits_bits);
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " config unchanged").c_str(),
                             from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig)),
                             config_before);

    auto expected_counts = initial_token_counts;
    for (int i = 0; i < expected.num_sampled; ++i) {
        ++expected_counts[static_cast<std::size_t>(expected.sampled[static_cast<std::size_t>(i)])];
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);

    failures += d_length.verify_guards((label + " length guards").c_str());
    failures += d_token.verify_guards((label + " token guards").c_str());
    failures += d_sampled.verify_guards((label + " sampled guards").c_str());
    failures += d_num.verify_guards((label + " num guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_accept_case(int k, int accepted_count, int token_domain = 64) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)];
    }
    if (accepted_count < k) {
        drafts[static_cast<std::size_t>(accepted_count)] =
            targets[static_cast<std::size_t>(accepted_count)] + 1;
    }
    const std::int32_t initial_length = 200 + k;
    const auto expected               = accept_state_oracle(
        drafts, accepted_count, targets[static_cast<std::size_t>(accepted_count)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) token_counts[static_cast<std::size_t>(i)] = i % 5;
    return execute_accept_case("speculative greedy K=" + std::to_string(k) +
                                   " A=" + std::to_string(accepted_count),
                               targets, logits, token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected);
}

int deterministic_sampling_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    config.top_p       = 0.9f;
    config.min_p       = 0.5f;
    config.seed        = 0x123456789abcdef0ull;
    return execute_accept_case("speculative sampling deterministic support", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int grammar_onehot_case(int domain, float temperature) {
    constexpr int k = 3;
    const std::vector<int> drafts{11, 12, 13};
    const std::vector<int> targets(k + 1, 0);
    std::vector<std::uint16_t> logits((domain + 2) * (k + 1), f32_to_bf16(12.0f));
    const int words = (domain + 31) / 32;
    std::vector<std::uint32_t> masks(words * (k + 1), 0);
    for (int col = 0; col <= k; ++col) {
        const int allowed = col < 2 ? drafts[col] : 51;
        masks[col * words + allowed / 32] |= 1u << (allowed % 32);
        logits[col * (domain + 2) + allowed] = f32_to_bf16(-2.0f);
    }
    auto device_masks = to_device(masks);
    ops::SamplingConfig config;
    config.temperature  = temperature;
    config.mask         = {static_cast<const std::uint32_t*>(device_masks.p), words};
    const auto expected = accept_state_oracle(drafts, 2, 51, 73);
    return execute_accept_case("one-hot grammar mask", targets, logits, domain + 2, drafts, 73,
                               domain, config, std::vector<int>(domain, 0), expected);
}

int greedy_penalty_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 1};
    const std::vector<std::int32_t> raw_targets{1, 1, 3};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[1]                    = 5.0F;
    logits[token_domain + 1]     = 5.0F;
    logits[token_domain + 4]     = 4.5F;
    logits[2 * token_domain + 3] = 5.0F;
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        bits[index] = f32_to_bf16(logits[index]);
    }

    ops::SamplingConfig config{};
    config.temperature      = 0.0F;
    config.presence_penalty = 1.0F;
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected = accept_state_oracle(drafts, 1, 4, 100);
    return execute_accept_case(
        "speculative greedy penalty token-domain=" + std::to_string(token_domain), raw_targets,
        bits, token_domain, drafts, 100, token_domain, config, counts, expected);
}

// A row in open reasoning (SamplingConfig::reasoning_close 11, ends 7 and 9): an end-of-turn token is refused at a
// verify column unless a draft before the column is the close token. Drafts {11, 7}: column 1 follows the close, so
// its best token 7 verifies the second draft, and column 2 adds 3. Drafts {5, 7}: column 1's 7 is refused, so its
// next best 2 corrects the second draft. Single-block (64) and multi-block (257) routes.
int reasoning_ban_accept_case(int token_domain, bool closed) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{closed ? 11 : 5, 7};
    const std::vector<std::int32_t> raw_targets{drafts[0], 7, 3};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[static_cast<std::size_t>(drafts[0])] = 5.0F;
    logits[7]                                   = 4.0F;
    logits[token_domain + 7]                    = 5.0F;
    logits[token_domain + 2]                    = 4.5F;
    logits[2 * token_domain + 3]                = 5.0F;
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) { bits[index] = f32_to_bf16(logits[index]); }
    ops::SamplingConfig config{};
    config.temperature       = 0.0F;
    config.reasoning_close   = 11;
    config.reasoning_ends[0] = 7;
    config.reasoning_ends[1] = 9;
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected = closed ? accept_state_oracle(drafts, 2, 3, 100) : accept_state_oracle(drafts, 1, 2, 100);
    return execute_accept_case("speculative open-reasoning end-of-turn token-domain=" + std::to_string(token_domain) +
                                   (closed ? " after a drafted close" : " without a close"),
                               raw_targets, bits, token_domain, drafts, 100, token_domain, config, counts, expected);
}

// A ban that never lifts (Inkling 2's thinking opener once its budget is spent: SamplingConfig::reasoning_close and
// reasoning_ends[0] are the same token, 7). Drafts {7, 4}: column 0 has no draft before it, so its best token 7 is
// refused and its next best 2 corrects the first draft; the drafted 7 the later columns' overlay holds is never
// accepted, so their lifted ban changes nothing.
int reasoning_opener_ban_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{7, 4};
    const std::vector<std::int32_t> raw_targets{7, 4, 3};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[7]                    = 5.0F;
    logits[2]                    = 4.5F;
    logits[token_domain + 4]     = 5.0F;
    logits[2 * token_domain + 3] = 5.0F;
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) { bits[index] = f32_to_bf16(logits[index]); }
    ops::SamplingConfig config{};
    config.temperature       = 0.0F;
    config.reasoning_close   = 7;
    config.reasoning_ends[0] = 7;
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected = accept_state_oracle(drafts, 0, 2, 100);
    return execute_accept_case("speculative opener ban that never lifts token-domain=" + std::to_string(token_domain),
                               raw_targets, bits, token_domain, drafts, 100, token_domain, config, counts, expected);
}

// A verification column without a finite logit (every value NaN) sets the row's
// SamplingConfig::nonfinite flag and selects token 0 in its place, on the single-block (64) and
// multi-block (257) routes; the finite column before it is still verified and accepted.
int nonfinite_column_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 1};
    const std::vector<std::int32_t> raw_targets{1, 1, 1};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[1] = 5.0F;
    for (int token = 0; token < token_domain; ++token) {
        logits[static_cast<std::size_t>(token_domain + token)] = std::numeric_limits<float>::quiet_NaN();
    }
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        bits[index] = f32_to_bf16(logits[index]);
    }

    GuardedDeviceBuffer flag(sizeof(std::int32_t));
    initialize(flag, std::vector<std::int32_t>{0});
    ops::SamplingConfig config{};
    config.temperature      = 0.0F;
    config.presence_penalty = 1.0F; // the general route, which selects from the logits
    config.nonfinite        = static_cast<std::int32_t*>(flag.data());
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected     = accept_state_oracle(drafts, 1, 0, 100);
    const std::string label = "speculative non-finite column token-domain=" + std::to_string(token_domain);
    int failures = execute_accept_case(label, raw_targets, bits, token_domain, drafts, 100, token_domain,
                                       config, counts, expected);
    failures += verify_exact((label + " flag").c_str(), read<std::int32_t>(flag, 1), {1});
    failures += flag.verify_guards((label + " flag guards").c_str());
    return failures;
}

// RX-426: a NaN logit of either sign never wins a greedy column (the general route, which selects from the logits), on
// the single-block (64) and multi-block (257) routes; the row's flag stays clear and every column is verified.
int nan_beside_finite_column_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 7};
    const std::vector<std::int32_t> raw_targets{1, 7, 9};
    const float pos_nan = std::numeric_limits<float>::quiet_NaN();
    const float neg_nan = -pos_nan;
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    const auto at = [&](int column, int token) -> float& {
        return logits[static_cast<std::size_t>(column) * token_domain + token];
    };
    at(0, 0) = pos_nan;
    at(0, 1) = 5.0F;
    at(1, 0) = pos_nan;
    at(1, 2) = neg_nan;
    at(1, 7) = 5.0F;
    at(2, 0) = neg_nan;
    at(2, 9) = 3.0F;
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) { bits[index] = f32_to_bf16(logits[index]); }

    GuardedDeviceBuffer flag(sizeof(std::int32_t));
    initialize(flag, std::vector<std::int32_t>{0});
    ops::SamplingConfig config{};
    config.temperature      = 0.0F;
    config.presence_penalty = 1.0F; // the general route, which selects from the logits
    config.nonfinite        = static_cast<std::int32_t*>(flag.data());
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected     = accept_state_oracle(drafts, 2, 9, 100);
    const std::string label = "speculative NaN beside finite token-domain=" + std::to_string(token_domain);
    int failures = execute_accept_case(label, raw_targets, bits, token_domain, drafts, 100, token_domain, config,
                                       counts, expected);
    failures += verify_exact((label + " flag").c_str(), read<std::int32_t>(flag, 1), {0});
    failures += flag.verify_guards((label + " flag guards").c_str());
    return failures;
}

// The raw greedy route takes its targets as given (ops::argmax publishes row 0 for an all-NaN
// column). A reached column whose target's logit is NaN sets the row's flag with the tokens
// unchanged; the same NaN column left unreached by an earlier rejection, and a finite round, do
// not. Single-block (64) and multi-block (257) routes.
int raw_greedy_nonfinite_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 1};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[1] = 5.0F;
    for (int token = 0; token < token_domain; ++token) {
        logits[static_cast<std::size_t>(token_domain + token)] = std::numeric_limits<float>::quiet_NaN();
    }
    std::vector<std::uint16_t> nan_bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        nan_bits[index] = f32_to_bf16(logits[index]);
    }
    std::vector<std::uint16_t> finite_bits = nan_bits;
    for (int token = 0; token < token_domain; ++token) {
        finite_bits[static_cast<std::size_t>(token_domain + token)] = f32_to_bf16(-20.0F);
    }
    finite_bits[static_cast<std::size_t>(token_domain)] = f32_to_bf16(5.0F); // column 1 argmax: 0

    struct Case {
        const char* name;
        std::vector<std::int32_t> targets;
        const std::vector<std::uint16_t>* bits;
        int accepted;
        std::int32_t terminal;
        int flag;
    };
    const Case cases[] = {
        {"reached NaN column", {1, 0, 0}, &nan_bits, 1, 0, 1},
        {"unreached NaN column", {2, 0, 0}, &nan_bits, 0, 2, 0},
        {"finite round", {1, 0, 0}, &finite_bits, 1, 0, 0},
    };
    int failures = 0;
    for (const Case& c : cases) {
        GuardedDeviceBuffer flag(sizeof(std::int32_t));
        initialize(flag, std::vector<std::int32_t>{0});
        ops::SamplingConfig config{};
        config.nonfinite = static_cast<std::int32_t*>(flag.data());
        const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
        const auto expected = accept_state_oracle(drafts, c.accepted, c.terminal, 100);
        const std::string label =
            std::string("speculative raw greedy ") + c.name + " token-domain=" + std::to_string(token_domain);
        failures += execute_accept_case(label, c.targets, *c.bits, token_domain, drafts, 100, token_domain, config,
                                        counts, expected);
        failures += verify_exact((label + " flag").c_str(), read<std::int32_t>(flag, 1), {c.flag});
        failures += flag.verify_guards((label + " flag guards").c_str());
    }
    return failures;
}

// The sparse Op's raw greedy route (one warp per row) at the registered profile: row 0 reaches its
// all-NaN column 1 (flag set), row 1 rejects at column 0 before the same column (flag clear). The
// licensed tokens are the targets' either way.
int sparse_raw_greedy_nonfinite_case() {
    constexpr int k = 2, columns = k + 1, batch = 2;
    const std::vector<std::int32_t> drafts{11, 12, 11, 12};             // [K,B]
    const std::vector<std::int32_t> targets{11, 0, 7, 13, 0, 7};        // [K+1,B]
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * columns * batch,
                                      f32_to_bf16(-20.0F));
    const auto at = [&](int row, int column, int token) {
        return (static_cast<std::size_t>(row) * columns + column) * kSparsePhysicalRows + token;
    };
    for (int row = 0; row < batch; ++row) {
        for (int column = 0; column < columns; ++column) {
            logits[at(row, column, targets[static_cast<std::size_t>(row * columns + column)])] = f32_to_bf16(9.0F);
        }
        for (int token = 0; token < kSparsePhysicalRows; ++token) {
            logits[at(row, 1, token)] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
        }
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kSparseCandidates) * k * batch);
    for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(1000 + i); }
    std::vector<float> q(ids.size(), 0.0F);
    for (std::size_t i = 0; i < q.size(); i += kSparseCandidates) { q[i] = 1.0F; }

    GuardedDeviceBuffer flags(batch * sizeof(std::int32_t));
    initialize(flags, std::vector<std::int32_t>{0, 0});
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[static_cast<std::size_t>(row)].nonfinite = static_cast<std::int32_t*>(flags.data()) + row;
    }
    DeviceBuffer d_targets = to_device(targets), d_logits = to_device(logits), d_drafts = to_device(drafts);
    DeviceBuffer d_ids = to_device(ids), d_q = to_device(q), d_configs = to_device(configs);
    DeviceBuffer d_extents = to_device(std::vector<std::int32_t>{k, k});
    GuardedDeviceBuffer d_lengths(batch * sizeof(std::int32_t)), d_anchors(batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_licensed(columns * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_counts(batch * sizeof(std::int32_t)), d_accepted(batch * sizeof(std::int32_t));
    initialize(d_lengths, std::vector<std::int32_t>{50, 60});
    initialize(d_anchors, std::vector<std::int32_t>{-1, -1});

    Tensor target_tensor(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {kSparsePhysicalRows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor id_tensor(d_ids.p, DType::I32, {kSparseCandidates, k, batch});
    Tensor q_tensor(d_q.p, DType::FP32, {kSparseCandidates, k, batch});
    Tensor extent_tensor(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.data(), DType::I32, {batch});
    Tensor anchors(d_anchors.data(), DType::I32, {batch});
    Tensor licensed(d_licensed.data(), DType::I32, {columns, batch});
    Tensor counts(d_counts.data(), DType::I32, {batch});
    Tensor accepted(d_accepted.data(), DType::I32, {batch});
    const ops::SpeculativeAcceptExecutionEnvelope raw{true};
    WorkspaceArena workspace(std::max<std::size_t>(
        256, ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(kSparseTokenDomain, raw, k, k, batch,
                                                                             batch)));
    ops::speculative_accept_sparse_drafts(target_tensor, logits_tensor, draft_tensor, id_tensor, q_tensor,
                                          extent_tensor, lengths, anchors, licensed, counts, accepted,
                                          kSparseTokenDomain, static_cast<const ops::SamplingConfig*>(d_configs.p),
                                          raw, workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("sparse raw greedy non-finite licensed tokens", read<std::int32_t>(d_licensed, 6),
                                {11, 0, 0, 13, 0, 0});
    failures += verify_exact("sparse raw greedy non-finite accepted", read<std::int32_t>(d_accepted, 2), {1, 0});
    failures += verify_exact("sparse raw greedy non-finite flags", read<std::int32_t>(flags, 2), {1, 0});
    failures += flags.verify_guards("sparse raw greedy non-finite flag guards");
    failures += d_licensed.verify_guards("sparse raw greedy non-finite licensed guards");
    return failures;
}

// ops::argmax publishes row 0 for an all-NaN column on both of its routes (the raw greedy check
// above relies on an in-range target): one CTA per column (64 rows) and the tiled atomic route
// (the real vocabulary).
int argmax_nan_column_case() {
    int failures = 0;
    for (const auto [physical_rows, valid_rows] : {std::pair{64, 64}, std::pair{248320, 248077}}) {
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(physical_rows) * 2,
                                        f32_to_bf16(std::numeric_limits<float>::quiet_NaN()));
        for (int row = 0; row < physical_rows; ++row) { bits[static_cast<std::size_t>(physical_rows + row)] = f32_to_bf16(-1.0F); }
        bits[static_cast<std::size_t>(physical_rows + valid_rows / 2)] = f32_to_bf16(3.0F);
        DeviceBuffer d_logits = to_device(bits);
        GuardedDeviceBuffer d_out(2 * sizeof(std::int32_t));
        initialize(d_out, std::vector<std::int32_t>{-5, -5});
        Tensor logits(d_logits.p, DType::BF16, {physical_rows, 2});
        Tensor out(d_out.data(), DType::I32, {2});
        ops::argmax(logits, out, valid_rows, nullptr);
        cuda_synchronize();
        failures += verify_exact(("argmax all-NaN column rows=" + std::to_string(valid_rows)).c_str(),
                                 read<std::int32_t>(d_out, 2), {0, valid_rows / 2});
        failures += d_out.verify_guards("argmax all-NaN column guards");
    }
    return failures;
}

int batched_sampling_workspace_stride_case() {
    constexpr int physical_rows = 257;
    constexpr int token_domain  = 257;
    constexpr int k             = 3;
    constexpr int batch         = 2;
    constexpr int columns       = k + 1;

    const std::vector<std::int32_t> drafts{10, 11, 12, 30, 31, 32};
    const std::vector<std::int32_t> winners{10, 20, 21, 22, 30, 31, 32, 33};
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns * batch,
                                      f32_to_bf16(-20.0f));
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < columns; ++col) {
            const std::size_t base =
                (static_cast<std::size_t>(row) * columns + col) * physical_rows;
            logits[base + static_cast<std::size_t>(winners[row * columns + col])] =
                f32_to_bf16(20.0f);
        }
    }

    DeviceBuffer d_targets = to_device(winners);
    DeviceBuffer d_logits  = upload_logits(logits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device<std::int32_t>({k, k});
    DeviceBuffer d_lengths = to_device<std::int32_t>({100, 200});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    const std::vector<ops::SamplingConfig> configs{config, config};
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, g_logits_dtype, {physical_rows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(workspace_bytes);
    ops::speculative_accept_greedy_drafts(
        targets, logits_tensor, draft_tensor, extents, lengths, anchors, licensed, counts, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("speculative sampling B=2 licensed",
                                from_device<std::int32_t>(d_licensed, columns * batch),
                                {10, 20, 0, 0, 30, 31, 32, 33});
    failures += verify_exact("speculative sampling B=2 counts",
                             from_device<std::int32_t>(d_counts, batch), {2, 4});
    failures += verify_exact("speculative sampling B=2 accepted",
                             from_device<std::int32_t>(d_accepted, batch), {1, 3});
    failures += verify_exact("speculative sampling B=2 lengths",
                             from_device<std::int32_t>(d_lengths, batch), {102, 204});
    failures += verify_exact("speculative sampling B=2 anchors",
                             from_device<std::int32_t>(d_anchors, batch), {20, 33});
    return failures;
}

int select_hidden_case(int rows, int columns, int accepted_value) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < rows; ++row) {
            hidden[static_cast<std::size_t>(col) * rows + row] =
                static_cast<std::uint16_t>(0x0100u + ((col * 257 + row * 13) & 0x7fffu));
        }
    }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows));
    std::copy_n(hidden.begin() + static_cast<std::ptrdiff_t>(accepted_value) * rows, rows,
                expected.begin());

    DeviceBuffer d_hidden   = to_device(hidden);
    DeviceBuffer d_accepted = to_device<std::int32_t>({accepted_value});
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    d_out.fill(0xcd);
    Tensor hidden_tensor(d_hidden.p, DType::BF16, {rows, columns});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    Tensor out(d_out.data(), DType::BF16, {rows, 1});
    ops::speculative_select_accepted_hidden(hidden_tensor, accepted, out, nullptr);
    cuda_synchronize();

    const std::string label =
        "speculative select D=" + std::to_string(rows) + " A=" + std::to_string(accepted_value);
    int failures = verify_exact((label + " output").c_str(),
                                read<std::uint16_t>(d_out, expected.size()), expected);
    failures += verify_exact((label + " hidden unchanged").c_str(),
                             from_device<std::uint16_t>(d_hidden, hidden.size()), hidden);
    failures += verify_exact((label + " accepted unchanged").c_str(),
                             from_device<std::int32_t>(d_accepted, 1), {accepted_value});
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

int batched_select_hidden_case(int width, int batch) {
    constexpr int rows = 5120;
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * width * batch);
    for (std::size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = static_cast<std::uint16_t>(i * 257 + i / rows * 6113);
    std::vector<std::int32_t> selectors(batch);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows) * batch);
    DeviceBuffer input = to_device(hidden), indices = to_device(selectors);
    GuardedDeviceBuffer output(expected.size() * sizeof(std::uint16_t));
    output.fill(0xcd);
    Tensor h(input.p, DType::BF16, {rows, width, batch}), i(indices.p, DType::I32, {batch});
    Tensor o(output.data(), DType::BF16, {rows, batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] { ops::speculative_select_accepted_hidden(h, i, o, context.stream); };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (width == 16 && batch == 8) {
        definition.capture(context.stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    // Final commit N is positive here; a zero commit never issues this gather with selector -1.
    for (int phase = 0; phase < width; ++phase) {
        for (int b = 0; b < batch; ++b) {
            selectors[b] = (phase + 3 * b) % width;
            std::copy_n(hidden.begin() + static_cast<std::size_t>(b * width + selectors[b]) * rows,
                        rows, expected.begin() + b * rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(indices.p, selectors.data(), indices.bytes,
                                   cudaMemcpyHostToDevice, context.stream));
        if (graph.ready())
            graph.launch(context.stream);
        else
            launch();
        context.synchronize();
        failures += verify_exact("committed hidden N-1",
                                 read<std::uint16_t>(output, expected.size()), expected);
        failures += verify_exact("selectors unchanged", from_device<std::int32_t>(indices, batch),
                                 selectors);
    }
    failures +=
        verify_exact("hidden unchanged", from_device<std::uint16_t>(input, hidden.size()), hidden);
    failures += output.verify_guards("committed hidden");
    return failures;
}

int remap_case(int token_count) {
    constexpr int map_size = 131072;
    std::vector<std::int32_t> id_map(map_size);
    for (int i = 0; i < map_size; ++i) {
        const auto value                    = 65537u * static_cast<std::uint32_t>(i) + 17u;
        id_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(value & (map_size - 1u));
    }
    std::vector<std::int32_t> proposals(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        proposals[static_cast<std::size_t>(i)] =
            i == 0 ? 0 : (i == token_count - 1 ? map_size - 1 : (7919 * i) & (map_size - 1));
    }
    std::vector<std::int32_t> expected(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        expected[i] = id_map[static_cast<std::size_t>(proposals[i])];
    }

    DeviceBuffer d_map = to_device(id_map);
    GuardedDeviceBuffer d_proposals(proposals.size() * sizeof(std::int32_t));
    initialize(d_proposals, proposals);
    Tensor proposal_tensor(d_proposals.data(), DType::I32, {token_count});
    ops::proposal_remap_token_ids(proposal_tensor, static_cast<const std::int32_t*>(d_map.p),
                                  map_size, nullptr);
    cuda_synchronize();

    const std::string label = "proposal remap T=" + std::to_string(token_count);
    int failures            = verify_exact((label + " in-place output").c_str(),
                                           read<std::int32_t>(d_proposals, proposals.size()), expected);
    failures += verify_exact((label + " map unchanged").c_str(),
                             from_device<std::int32_t>(d_map, id_map.size()), id_map);
    failures += d_proposals.verify_guards((label + " guards").c_str());
    return failures;
}

int transforms_conformance() {
    int failures = 0;
    for (int k = 1; k <= 31; ++k)
        for (int batch : {1, 8}) failures += prepare_verify_case(k, batch);
    for (int k : {1, 7, 15})
        for (int batch : {1, 2, 8})
            for (bool sparse : {false, true}) failures += overlay_case(k, batch, sparse);
    for (int k : {1, 15, 31})
        for (int batch : {1, 8})
            for (bool all_rows : {false, true}) failures += one_hot_proposals_case(k, batch, all_rows);
    for (int width = 2; width <= 32; ++width)
        for (int batch : {1, 8}) failures += batched_select_hidden_case(width, batch);
    failures += select_hidden_case(5120, 6, 0);
    failures += select_hidden_case(5120, 6, 5);
    failures += select_hidden_case(2048, 16, 7);
    failures += remap_case(1);
    failures += remap_case(15);
    failures += remap_case(120);
    return failures;
}

// block-verification's output distribution. Every column's target is the same four-token law and
// every draft is drawn on the host from a different proposal law over those tokens, so the block
// rule's acceptance and residual both matter. The emitted text must follow the target: the first
// token, and the second (the round's own, or for a round that emitted one token the next round's
// first, a fresh target draw since the columns repeat) with the first, by token and pair.
// `boundary_tie`: ids 2 and 3 tie at top_k = 3, so the target's support is {0, 1, 2} (the lower id
// wins a tie, as in the sampler): a proposed 3 must never be accepted or emitted (FlashInfer #7921).
int block_distribution_case(int k, bool boundary_tie = false) {
    constexpr int batch = 8, trials = 8192 / batch;
    const int width     = k + 1;
    const std::array<float, 4> requested = boundary_tie ? std::array<float, 4>{0.4F, 0.3F, 0.15F, 0.15F}
                                                        : std::array<float, 4>{0.6F, 0.25F, 0.1F, 0.05F};
    const std::array<double, 4> proposal{0.3, 0.4, 0.2, 0.1};
    const int support = boundary_tie ? 3 : 4;
    std::array<double, 4> probabilities{};
    double total = 0;
    for (int id = 0; id < support; ++id) {
        probabilities[id] = std::exp(bf16_to_f32(f32_to_bf16(std::log(requested[id]))));
        total += probabilities[id];
    }
    for (auto& probability : probabilities) { probability /= total; }
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * width * batch,
                                      f32_to_bf16(-std::numeric_limits<float>::infinity()));
    for (int row = 0; row < width * batch; ++row) {
        for (int id = 0; id < 4; ++id) {
            logits[static_cast<std::size_t>(row) * kSparsePhysicalRows + id] = f32_to_bf16(std::log(requested[id]));
        }
    }
    std::vector<int> ids(16 * k * batch), zero(width * batch, 0);
    std::vector<float> q(ids.size(), 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int>(i % 16);
        q[i]   = i % 16 < 4 ? static_cast<float>(proposal[i % 16]) : 0.0F;
    }
    auto d_logits = to_device(logits);
    auto d_ids    = to_device(ids);
    auto d_q      = to_device(q);
    auto d_zero   = to_device(zero);
    auto d_drafts = to_device(std::vector<int>(k * batch, 0));
    const std::vector<int> initial_anchors(batch, 0), initial_lengths(batch, 100);
    auto d_anchors = to_device(initial_anchors);
    auto d_extents = to_device(std::vector<int>(batch, k));
    auto d_lengths = to_device(initial_lengths);
    auto d_history = to_device(std::vector<int>(static_cast<std::size_t>(batch) * kSparseTokenDomain, 0));
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[row].temperature  = 1;
        configs[row].top_k        = support;
        configs[row].top_p        = 1;
        configs[row].token_counts = static_cast<int*>(d_history.p) + row * kSparseTokenDomain;
    }
    auto d_configs = to_device(configs);
    GuardedDeviceBuffer licensed(width * batch * sizeof(int)), counts(batch * sizeof(int)),
        accepted(batch * sizeof(int));
    Tensor target(d_zero.p, DType::I32, {width, batch});
    Tensor target_logits(d_logits.p, DType::BF16, {kSparsePhysicalRows, width, batch});
    Tensor drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor candidates(d_ids.p, DType::I32, {16, k, batch});
    Tensor proposal_q(d_q.p, DType::FP32, {16, k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor output(licensed.data(), DType::I32, {width, batch});
    Tensor output_counts(counts.data(), DType::I32, {batch});
    Tensor output_accepted(accepted.data(), DType::I32, {batch});
    const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = false,
                                                           .block_verification                = true};
    GuardedDeviceBuffer scratch(ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
        kSparseTokenDomain, envelope, k, k, batch, batch));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    std::mt19937_64 generator(20261023ULL + static_cast<std::uint64_t>(k));
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const auto draw = [&](const std::array<double, 4>& law) {
        double goal = uniform(generator), cumulative = 0;
        for (int id = 0; id < 4; ++id) {
            cumulative += law[id];
            if (goal < cumulative) return id;
        }
        return 3;
    };
    std::array<std::uint64_t, 4> first{}, second{};
    std::array<std::uint64_t, 16> pairs{};
    std::uint64_t accepted_total = 0;
    int failures                 = 0;
    for (int trial = 0; trial < trials; ++trial) {
        std::vector<int> host_drafts(static_cast<std::size_t>(k) * batch);
        for (auto& token : host_drafts) token = draw(proposal);
        d_drafts.copy_from_host(host_drafts.data(), host_drafts.size() * sizeof(int));
        for (int row = 0; row < batch; ++row) configs[row].seed = 777001ULL + trial * batch + row;
        d_configs.copy_from_host(configs.data(), configs.size() * sizeof(configs[0]));
        d_lengths.copy_from_host(initial_lengths.data(), initial_lengths.size() * sizeof(int));
        d_anchors.copy_from_host(initial_anchors.data(), initial_anchors.size() * sizeof(int));
        ops::speculative_accept_sparse_drafts(target, target_logits, drafts, candidates, proposal_q, extents,
                                              lengths, anchors, output, output_counts, output_accepted,
                                              kSparseTokenDomain, static_cast<const ops::SamplingConfig*>(d_configs.p),
                                              envelope, workspace, nullptr);
        cuda_synchronize();
        const auto tokens = read<int>(licensed, width * batch);
        const auto sizes  = read<int>(counts, batch);
        for (int row = 0; row < batch; ++row) {
            const int size = sizes[row];
            if (size < 1 || size > width) {
                ++failures;
                continue;
            }
            for (int i = 0; i + 1 < size; ++i) {
                if (tokens[row * width + i] != host_drafts[static_cast<std::size_t>(row) * k + i]) ++failures;
            }
            accepted_total += static_cast<std::uint64_t>(size - 1);
            const int a = tokens[row * width];
            const int b = size >= 2 ? tokens[row * width + 1] : draw(probabilities);
            if (a < 0 || a >= 4 || b < 0 || b >= 4) {
                ++failures;
                continue;
            }
            ++first[a];
            ++second[b];
            ++pairs[a * 4 + b];
        }
    }
    const std::uint64_t n = static_cast<std::uint64_t>(trials) * batch;
    const auto within     = [&](std::uint64_t observed, double probability) {
        const double expected = static_cast<double>(n) * probability;
        return std::abs(static_cast<double>(observed) - expected) <=
               6 * std::sqrt(static_cast<double>(n) * probability * (1 - probability)) + 2;
    };
    for (int id = 0; id < 4; ++id) {
        failures += within(first[id], probabilities[id]) ? 0 : 1;
        failures += within(second[id], probabilities[id]) ? 0 : 1;
        for (int other = 0; other < 4; ++other) {
            failures += within(pairs[id * 4 + other], probabilities[id] * probabilities[other]) ? 0 : 1;
        }
    }
    if (boundary_tie && (first[3] != 0 || second[3] != 0)) {
        std::cerr << "block distribution: the token tied at the top-k boundary with a lower id was emitted\n";
        ++failures;
    }
    failures += scratch.verify_guards("block distribution workspace");
    failures += licensed.verify_guards("block distribution output");
    std::cout << "block distribution K=" << k << (boundary_tie ? " (top-k boundary tie)" : "") << " trials=" << n
              << " accepted/round="
              << static_cast<double>(accepted_total) / static_cast<double>(n) << " first=";
    for (const auto count : first) { std::cout << count << ','; }
    std::cout << " second=";
    for (const auto count : second) { std::cout << count << ','; }
    std::cout << " failures=" << failures << '\n';
    return failures;
}

// Block verification chained over rounds under one seed per sequence, its drafts drawn by
// speculative_sample_sparse_drafts with the step as `draw`, as sampled MTP rounds draw them: every
// emitted token must be an independent draw from the target. Each round starts inside the previous
// round's drafts and prefix tests, so a key a later round met again (a draft or prefix-test uniform the
// previous outcome depended on) would bias these laws; with every draft keyed (position, 0) the most
// probable token's frequency falls from 0.600 to about 0.573, about 12 sigma of the pooled bound here.
int block_chain_distribution_case(int k) {
    constexpr int batch = 8, sequences = 8192, positions_checked = 12;
    constexpr int S     = ops::kSparseSpeculativeCandidates;
    const int width     = k + 1;
    const std::array<float, 4> requested{0.6F, 0.25F, 0.1F, 0.05F};
    std::array<double, 4> probabilities{};
    double total = 0;
    for (int id = 0; id < 4; ++id) {
        probabilities[id] = std::exp(bf16_to_f32(f32_to_bf16(std::log(requested[id]))));
        total += probabilities[id];
    }
    for (auto& probability : probabilities) { probability /= total; }
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * width * batch,
                                      f32_to_bf16(-std::numeric_limits<float>::infinity()));
    for (int row = 0; row < width * batch; ++row) {
        for (int id = 0; id < 4; ++id) {
            logits[static_cast<std::size_t>(row) * kSparsePhysicalRows + id] = f32_to_bf16(std::log(requested[id]));
        }
    }
    // The draft head's top rows in descending order: q = (0.3, 0.4, 0.2, 0.1) over tokens 0..3.
    constexpr int n = 4;
    const std::array<std::int32_t, n> head_rows{1, 0, 2, 3};
    const std::array<float, n> head_q{0.4F, 0.3F, 0.2F, 0.1F};
    std::vector<std::int32_t> rows(static_cast<std::size_t>(n) * batch);
    std::vector<float> logprobs(rows.size());
    for (int t = 0; t < batch; ++t) {
        for (int j = 0; j < n; ++j) {
            rows[static_cast<std::size_t>(t) * n + j]     = head_rows[j];
            logprobs[static_cast<std::size_t>(t) * n + j] = std::log(head_q[j]);
        }
    }
    DeviceContext context;
    auto d_logits  = to_device(logits);
    auto d_rows    = to_device(rows);
    auto d_lp      = to_device(logprobs);
    auto d_zero    = to_device(std::vector<int>(static_cast<std::size_t>(width) * batch, 0));
    auto d_extents = to_device(std::vector<int>(batch, k));
    auto d_history = to_device(std::vector<int>(static_cast<std::size_t>(batch) * kSparseTokenDomain, 0));
    DeviceBuffer d_positions(4ULL * batch), d_lengths(4ULL * batch), d_anchors(4ULL * batch);
    DeviceBuffer d_step_drafts(4ULL * batch), d_step_candidates(4ULL * S * batch), d_step_q(4ULL * S * batch);
    DeviceBuffer d_drafts(4ULL * k * batch), d_candidates(4ULL * S * k * batch), d_q(4ULL * S * k * batch);
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[row].temperature  = 1;
        configs[row].top_k        = 4;
        configs[row].top_p        = 1;
        configs[row].token_counts = static_cast<int*>(d_history.p) + row * kSparseTokenDomain;
    }
    auto d_configs = to_device(configs);
    GuardedDeviceBuffer licensed(4ULL * width * batch), counts(4ULL * batch), accepted(4ULL * batch);
    Tensor head(d_rows.p, DType::I32, {n, batch}), head_logprobs(d_lp.p, DType::FP32, {n, batch});
    Tensor positions(d_positions.p, DType::I32, {batch});
    Tensor step_drafts(d_step_drafts.p, DType::I32, {batch}), step_candidates(d_step_candidates.p, DType::I32, {S, batch});
    Tensor step_q(d_step_q.p, DType::FP32, {S, batch}), no_confidence;
    Tensor target(d_zero.p, DType::I32, {width, batch});
    Tensor target_logits(d_logits.p, DType::BF16, {kSparsePhysicalRows, width, batch});
    Tensor drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor candidates(d_candidates.p, DType::I32, {S, k, batch});
    Tensor proposal_q(d_q.p, DType::FP32, {S, k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor output(licensed.data(), DType::I32, {width, batch});
    Tensor output_counts(counts.data(), DType::I32, {batch});
    Tensor output_accepted(accepted.data(), DType::I32, {batch});
    const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = false,
                                                           .block_verification                = true};
    GuardedDeviceBuffer scratch(ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
        kSparseTokenDomain, envelope, k, k, batch, batch));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    // One step's [batch] draws into column `step` of the round's [k, batch] operands.
    const auto place = [&](int step, std::size_t element, const DeviceBuffer& from, DeviceBuffer& into) {
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(into.p) + step * element, k * element, from.p, element,
                                     element, batch, cudaMemcpyDeviceToDevice, context.stream));
    };
    std::vector<std::array<std::uint64_t, 4>> marginal(positions_checked);
    std::array<std::uint64_t, 16> pairs{};
    std::uint64_t rounds = 0, emitted = 0;
    int failures = 0;
    for (int group = 0; group < sequences / batch; ++group) {
        for (int row = 0; row < batch; ++row) configs[row].seed = 5100001ULL + group * batch + row;
        d_configs.copy_from_host(configs.data(), configs.size() * sizeof(configs[0]));
        std::vector<int> host_lengths(batch, 100);
        const std::vector<int> initial_anchors(batch, 0);
        d_lengths.copy_from_host(host_lengths.data(), host_lengths.size() * sizeof(int));
        d_anchors.copy_from_host(initial_anchors.data(), initial_anchors.size() * sizeof(int));
        std::vector<std::vector<int>> text(batch);
        while (std::any_of(text.begin(), text.end(),
                           [&](const std::vector<int>& t) { return static_cast<int>(t.size()) < positions_checked; })) {
            for (int step = 0; step < k; ++step) {
                std::vector<int> at(batch);
                for (int row = 0; row < batch; ++row) at[row] = host_lengths[row] + 1 + step;
                CUDA_CHECK(cudaMemcpyAsync(d_positions.p, at.data(), 4ULL * batch, cudaMemcpyHostToDevice,
                                           context.stream));
                ops::speculative_sample_sparse_drafts(head, head_logprobs, nullptr,
                                                      static_cast<const ops::SamplingConfig*>(d_configs.p), positions,
                                                      static_cast<std::uint32_t>(step), step_drafts, step_candidates,
                                                      step_q, no_confidence, context.stream);
                place(step, sizeof(int), d_step_drafts, d_drafts);
                place(step, sizeof(int) * S, d_step_candidates, d_candidates);
                place(step, sizeof(float) * S, d_step_q, d_q);
            }
            ops::speculative_accept_sparse_drafts(target, target_logits, drafts, candidates, proposal_q, extents,
                                                  lengths, anchors, output, output_counts, output_accepted,
                                                  kSparseTokenDomain, static_cast<const ops::SamplingConfig*>(d_configs.p),
                                                  envelope, workspace, context.stream);
            context.synchronize();
            const auto tokens = read<int>(licensed, static_cast<std::size_t>(width) * batch);
            const auto sizes  = read<int>(counts, batch);
            const auto after  = from_device<int>(d_lengths, batch);
            for (int row = 0; row < batch; ++row) {
                const int size = sizes[row];
                if (size < 1 || size > width || after[row] != host_lengths[row] + size) {
                    ++failures;
                    continue;
                }
                for (int i = 0; i < size; ++i) text[row].push_back(tokens[static_cast<std::size_t>(row) * width + i]);
                ++rounds;
                emitted += static_cast<std::uint64_t>(size);
            }
            host_lengths = after;
        }
        for (const auto& t : text) {
            for (int position = 0; position < positions_checked; ++position) {
                const int token = t[static_cast<std::size_t>(position)];
                if (token < 0 || token >= 4) {
                    ++failures;
                    continue;
                }
                ++marginal[static_cast<std::size_t>(position)][static_cast<std::size_t>(token)];
                if (position % 2 == 1) ++pairs[static_cast<std::size_t>(t[position - 1] * 4 + token)];
            }
        }
    }
    const auto within = [](std::uint64_t observed, double samples, double probability) {
        const double expected = samples * probability;
        return std::abs(static_cast<double>(observed) - expected) <=
               6 * std::sqrt(samples * probability * (1 - probability)) + 2;
    };
    std::array<std::uint64_t, 4> pooled{};
    for (const auto& at : marginal) {
        for (int id = 0; id < 4; ++id) {
            pooled[id] += at[id];
            failures += within(at[id], sequences, probabilities[id]) ? 0 : 1;
        }
    }
    const double pooled_samples = static_cast<double>(sequences) * positions_checked;
    const double pair_samples   = static_cast<double>(sequences) * (positions_checked / 2);
    for (int id = 0; id < 4; ++id) {
        failures += within(pooled[id], pooled_samples, probabilities[id]) ? 0 : 1;
        for (int other = 0; other < 4; ++other) {
            failures += within(pairs[id * 4 + other], pair_samples, probabilities[id] * probabilities[other]) ? 0 : 1;
        }
    }
    failures += scratch.verify_guards("block chain workspace");
    failures += licensed.verify_guards("block chain output");
    std::cout << "block chain distribution K=" << k << " sequences=" << sequences
              << " tokens/round=" << static_cast<double>(emitted) / static_cast<double>(rounds) << " pooled=";
    for (const auto count : pooled) { std::cout << count << ','; }
    std::cout << " failures=" << failures << '\n';
    return failures;
}

int onehot_distribution_case(int k, bool graph, bool mtp_onehot = false, int forced_prefix = 0) {
    if (forced_prefix < 0 || forced_prefix >= k) {
        throw std::invalid_argument("distribution prefix must leave at least one stochastic draft");
    }
    const int batch  = k > 31 ? 1 : 8;
    const int trials = 8192 / batch;
    const int width  = k + 1;
    const std::array<float, 4> requested{0.6F, 0.25F, 0.1F, 0.05F};
    std::array<double, 4> probabilities{};
    double total = 0;
    for (int id = 0; id < 4; ++id) {
        probabilities[id] = std::exp(bf16_to_f32(f32_to_bf16(std::log(requested[id]))));
        total += probabilities[id];
    }
    for (auto& probability : probabilities) { probability /= total; }
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * width * batch,
                                      f32_to_bf16(-std::numeric_limits<float>::infinity()));
    for (int row = 0; row < width * batch; ++row) {
        if (row % width < forced_prefix) {
            logits[static_cast<std::size_t>(row) * kSparsePhysicalRows] = f32_to_bf16(0);
            continue;
        }
        for (int id = 0; id < 4; ++id) {
            logits[static_cast<std::size_t>(row) * kSparsePhysicalRows + id] =
                f32_to_bf16(std::log(requested[id]));
        }
    }
    std::vector<int> ids(16 * k * batch), zero(width * batch, 0);
    std::vector<float> q(ids.size(), 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int>(i % 16);
        q[i]   = i % 16 == 0 ? 1.0F : 0.0F;
    }
    auto d_logits = upload_logits(logits);
    auto d_ids    = to_device(ids);
    auto d_q      = to_device(q);
    auto d_zero   = to_device(zero);
    auto d_drafts = to_device(std::vector<int>(k * batch, 0));
    const std::vector<int> initial_anchors(batch, 0), initial_lengths(batch, 100);
    auto d_anchors = to_device(initial_anchors);
    auto d_extents = to_device(std::vector<int>(batch, k));
    auto d_lengths = to_device(initial_lengths);
    auto d_history =
        to_device(std::vector<int>(static_cast<std::size_t>(batch) * kSparseTokenDomain, 0));
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[row].temperature  = 1;
        configs[row].top_k        = 4;
        configs[row].top_p        = 1;
        configs[row].token_counts = static_cast<int*>(d_history.p) + row * kSparseTokenDomain;
    }
    auto d_configs = to_device(configs);
    GuardedDeviceBuffer licensed(width * batch * sizeof(int)), counts(batch * sizeof(int)),
        accepted(batch * sizeof(int));
    licensed.fill(0xcd);
    counts.fill(0);
    accepted.fill(0);
    Tensor target(d_zero.p, DType::I32, {width, batch});
    Tensor target_logits(d_logits.p, g_logits_dtype, {kSparsePhysicalRows, width, batch});
    Tensor drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor candidates(d_ids.p, DType::I32, {16, k, batch});
    Tensor proposal_q(d_q.p, DType::FP32, {16, k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor output(licensed.data(), DType::I32, {width, batch});
    Tensor output_counts(counts.data(), DType::I32, {batch});
    Tensor output_accepted(accepted.data(), DType::I32, {batch});
    const auto bytes = mtp_onehot ? ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                        kSparseTokenDomain, k, k, batch, batch)
                                  : ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                                        kSparseTokenDomain, {false}, k, k, batch, batch);
    GuardedDeviceBuffer scratch(bytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "distribution stream");
    int failures = 0;
    {
        const auto launch = [&] {
            if (mtp_onehot) {
                ops::speculative_accept_greedy_drafts(
                    target, target_logits, drafts, extents, lengths, anchors, output, output_counts,
                    output_accepted, kSparseTokenDomain,
                    static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, stream);
                return;
            }
            ops::speculative_accept_sparse_drafts(
                target, target_logits, drafts, candidates, proposal_q, extents, lengths, anchors,
                output, output_counts, output_accepted, kSparseTokenDomain,
                static_cast<const ops::SamplingConfig*>(d_configs.p), {false}, workspace, stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        launch();
        cuda_synchronize(stream);
        if (graph) {
            definition.capture(stream, launch);
            executable.instantiate(definition);
        }
        std::array<std::uint64_t, 4> first{}, conditional_second{};
        std::uint64_t second_trials = 0;
        // Penalties are zero in this fixture; cumulative history must not affect sampling.
        std::vector<int> expected_history(static_cast<std::size_t>(batch) * kSparseTokenDomain, 0);
        cuda_check(cudaMemsetAsync(d_history.p, 0, d_history.bytes, stream),
                   "reset distribution history");
        cuda_synchronize(stream);
        SparseAcceptSuite oracle(k, batch);
        for (int trial = 0; trial < trials; ++trial) {
            for (int row = 0; row < batch; ++row) {
                configs[row].seed = 555001ULL + trial * batch + row;
            }
            d_configs.copy_from_host(configs.data(), configs.size() * sizeof(configs[0]));
            d_lengths.copy_from_host(initial_lengths.data(), initial_lengths.size() * sizeof(int));
            d_anchors.copy_from_host(initial_anchors.data(), initial_anchors.size() * sizeof(int));
            if (graph) {
                executable.launch(stream);
            } else {
                launch();
            }
            cuda_synchronize(stream);
            const auto tokens          = read<int>(licensed, width * batch);
            const auto sizes           = read<int>(counts, batch);
            const auto accepted_counts = read<int>(accepted, batch);
            for (int row = 0; row < batch; ++row) {
                if (sizes[row] < 1 || sizes[row] > width ||
                    accepted_counts[row] != sizes[row] - 1) {
                    ++failures;
                    continue;
                }
                std::vector<int> expected_tokens;
                for (int column = 0; column <= k; ++column) {
                    if (column < forced_prefix) {
                        expected_tokens.push_back(0);
                        continue;
                    }
                    const int position = 101 + column;
                    if (column < k && oracle.oracle_uniform(configs[row].seed, position,
                                                            ops::kSamplePurposeSpeculativeAccept) <
                                          probabilities[0]) {
                        expected_tokens.push_back(0);
                        continue;
                    }
                    const bool correction = column < k;
                    const double uniform =
                        oracle.oracle_uniform(configs[row].seed, position,
                                              correction ? ops::kSamplePurposeSpeculativeCorrection
                                                         : ops::kSamplePurposeSpeculativeBonus);
                    const double normalizer = correction ? 1 - probabilities[0] : 1;
                    double cumulative       = 0;
                    int sampled             = 3;
                    for (int id = correction ? 1 : 0; id < 4; ++id) {
                        cumulative += probabilities[id] / normalizer;
                        if (uniform < cumulative) {
                            sampled = id;
                            break;
                        }
                    }
                    expected_tokens.push_back(sampled);
                    break;
                }
                if (mtp_onehot) {
                    for (const int token : expected_tokens) {
                        ++expected_history[static_cast<std::size_t>(row) * kSparseTokenDomain +
                                           token];
                    }
                }
                if (sizes[row] != static_cast<int>(expected_tokens.size()) ||
                    !std::equal(expected_tokens.begin(), expected_tokens.end(),
                                tokens.begin() + row * width)) {
                    ++failures;
                    if (failures < 4) {
                        std::cerr << "onehot per-seed oracle mismatch seed=" << configs[row].seed
                                  << '\n';
                    }
                }
                if (sizes[row] <= forced_prefix) {
                    ++failures;
                    continue;
                }
                const int id = tokens[row * width + forced_prefix];
                if (id < 0 || id >= 4) {
                    ++failures;
                    continue;
                }
                ++first[id];
                if (id == 0) {
                    const int next = tokens[row * width + forced_prefix + 1];
                    if (sizes[row] < forced_prefix + 2 || next < 0 || next >= 4) {
                        ++failures;
                        continue;
                    }
                    ++second_trials;
                    ++conditional_second[next];
                } else if (sizes[row] != forced_prefix + 1) {
                    ++failures;
                }
            }
        }
        const auto check = [&](const auto& observed, std::uint64_t n) {
            for (int id = 0; id < 4; ++id) {
                const double expected = n * probabilities[id];
                const double bound =
                    6 * std::sqrt(n * probabilities[id] * (1 - probabilities[id])) + 2;
                if (std::abs(static_cast<double>(observed[id]) - expected) > bound) { ++failures; }
            }
        };
        check(first, trials * batch);
        check(conditional_second, second_trials);
        failures += scratch.verify_guards("onehot distribution workspace");
        failures += licensed.verify_guards("onehot distribution output");
        failures += counts.verify_guards("onehot distribution counts");
        failures += accepted.verify_guards("onehot distribution accepted");
        failures +=
            verify_exact("onehot distribution history",
                         from_device<int>(d_history, expected_history.size()), expected_history);
        std::cout << (mtp_onehot ? "MTP" : "sparse") << " onehot distribution K=" << k
                  << " graph=" << graph << " forced_prefix=" << forced_prefix
                  << " trials=" << trials * batch << " first=";
        for (const auto count : first) { std::cout << count << ','; }
        std::cout << " conditional_second=";
        for (const auto count : conditional_second) { std::cout << count << ','; }
        std::cout << " failures=" << failures << '\n';
    }
    cuda_check(cudaStreamDestroy(stream), "distribution stream cleanup");
    return failures;
}

// sampling_uniform's host oracle (SparseAcceptSuite::oracle_uniform with a sub-key).
float draft_uniform(std::uint64_t seed, int position, int purpose, std::uint32_t sub) {
    const auto mix = [](std::uint64_t value) {
        value += 0x9E3779B97F4A7C15ull;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
        return value ^ (value >> 31);
    };
    std::uint64_t key = mix(seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                                    0xD1B54A32D192ED03ull));
    key = mix(key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21) ^
              (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<std::uint32_t>(key >> 40)) * (1.0f / 16777216.0f);
}

// speculative_sample_sparse_drafts against an FP64 oracle of its contract: candidates and fillers
// exactly, q within 2e-6, and each draft the oracle's rank for the same uniform (a draw within 1e-5
// of a cumulative boundary may round either way). Then 20,000 draws of one column against q.
int sample_sparse_drafts_case() {
    constexpr int S            = ops::kSparseSpeculativeCandidates;
    constexpr std::uint32_t kDraw = 3; // a chained draft step's sub-key
    int failures    = 0;
    DeviceContext context;
    struct Column {
        float temperature;
        std::int32_t top_k;
        float top_p, min_p;
    };
    const std::vector<Column> columns{{0.0F, 20, 1.0F, 0.0F}, {1.0F, 20, 0.95F, 0.0F}, {0.7F, 2, 1.0F, 0.3F},
                                      {1.3F, 0, 0.5F, 0.0F},  {1.0F, 0, 1.0F, 0.2F},   {0.6F, 3, 0.9F, 0.0F},
                                      {2.0F, 0, 1.0F, 0.0F},  {1.0F, 1, 1.0F, 0.0F}};
    const auto oracle_q = [](const Column& c, const float* lp, int n, std::vector<double>& q) {
        q.assign(S, 0.0);
        if (!(c.temperature > 0.0F)) {
            q[0] = 1.0;
            return 1;
        }
        const int ranks = c.top_k > 0 && c.top_k < n ? c.top_k : n;
        std::vector<double> w(ranks);
        double total = 0;
        for (int j = 0; j < ranks; ++j) {
            w[j] = std::exp((static_cast<double>(lp[j]) - lp[0]) / c.temperature);
            total += w[j];
        }
        double mass = 0;
        int support = 0;
        for (int j = 0; j < ranks; ++j) {
            if (c.min_p > 0.0F && w[j] < c.min_p * w[0]) { break; }
            mass += w[j];
            support = j + 1;
            if (c.top_p < 1.0F && mass >= c.top_p * total) { break; }
        }
        if (support == 0) {
            support = 1;
            mass    = w[0];
        }
        for (int j = 0; j < support; ++j) { q[j] = w[j] / mass; }
        return support;
    };
    for (const int n : {4, 16}) {
        const int T = static_cast<int>(columns.size());
        std::vector<std::int32_t> rows(n * T), positions(T), map(64);
        std::vector<float> lp(n * T);
        std::vector<ops::SamplingConfig> configs(T);
        for (int i = 0; i < 64; ++i) { map[i] = 1000 + 37 * i; }
        for (int t = 0; t < T; ++t) {
            float value = -0.3F - 0.05F * t;
            for (int j = 0; j < n; ++j) {
                rows[t * n + j] = (7 * j + 3 * t) % 64;
                lp[t * n + j]   = value;
                value -= 0.15F + 0.11F * static_cast<float>((j * 5 + t) % 7);
            }
            positions[t]             = 4096 + 17 * t;
            configs[t].temperature   = columns[t].temperature;
            configs[t].top_k         = columns[t].top_k;
            configs[t].top_p         = columns[t].top_p;
            configs[t].min_p         = columns[t].min_p;
            configs[t].seed          = 911 + t;
        }
        const bool mapped = n == 4;
        DeviceBuffer d_rows = to_device(rows), d_lp = to_device(lp), d_positions = to_device(positions),
                     d_configs = to_device(configs), d_map = to_device(map);
        GuardedDeviceBuffer d_drafts(4ULL * T), d_candidates(4ULL * S * T), d_q(4ULL * S * T), d_confidence(4ULL * T);
        Tensor r(d_rows.p, DType::I32, {n, T}), l(d_lp.p, DType::FP32, {n, T}), p(d_positions.p, DType::I32, {T});
        Tensor drafts(d_drafts.data(), DType::I32, {T}), candidates(d_candidates.data(), DType::I32, {S, T});
        Tensor q(d_q.data(), DType::FP32, {S, T}), confidence(d_confidence.data(), DType::FP32, {T});
        ops::speculative_sample_sparse_drafts(r, l, mapped ? static_cast<const std::int32_t*>(d_map.p) : nullptr,
                                              static_cast<const ops::SamplingConfig*>(d_configs.p), p, kDraw,
                                              drafts, candidates, q, confidence, context.stream);
        context.synchronize();
        const auto got_drafts     = read<std::int32_t>(d_drafts, T);
        const auto got_candidates = read<std::int32_t>(d_candidates, S * T);
        const auto got_q          = read<float>(d_q, S * T);
        const auto got_confidence = read<float>(d_confidence, T);
        std::vector<double> want_q;
        for (int t = 0; t < T; ++t) {
            std::vector<std::int32_t> ids(S);
            for (int j = 0; j < n; ++j) { ids[j] = mapped ? map[rows[t * n + j]] : rows[t * n + j]; }
            for (int j = n, next = 0; j < S; ++j) {
                while (std::find(ids.begin(), ids.begin() + j, next) != ids.begin() + j) { ++next; }
                ids[j] = next++;
            }
            const int support = oracle_q(columns[t], &lp[t * n], n, want_q);
            bool ok           = got_confidence[t] == lp[t * n];
            for (int s = 0; s < S; ++s) {
                ok = ok && got_candidates[t * S + s] == ids[s] && std::abs(got_q[t * S + s] - want_q[s]) <= 2e-6;
            }
            const double u = draft_uniform(configs[t].seed, positions[t], ops::kSamplePurposeDFlash2Proposal, kDraw);
            int pick = support - 1;
            double cumulative = 0, nearest = 1;
            for (int j = 0; j < support; ++j) {
                cumulative += want_q[j];
                nearest = std::min(nearest, std::abs(u - cumulative));
                if (u < cumulative) {
                    pick = j;
                    break;
                }
            }
            const bool draft_ok = !(columns[t].temperature > 0.0F) ? got_drafts[t] == ids[0]
                                                                   : got_drafts[t] == ids[pick] || nearest < 1e-5;
            if (!ok || !draft_ok) {
                ++failures;
                std::cerr << "sample_sparse_drafts n=" << n << " column " << t << " mismatch (draft "
                          << got_drafts[t] << ", oracle " << ids[pick] << ")\n";
            }
        }
        failures += d_drafts.verify_guards("sample_sparse_drafts drafts");
        failures += d_candidates.verify_guards("sample_sparse_drafts candidates");
        failures += d_q.verify_guards("sample_sparse_drafts q");
        failures += d_confidence.verify_guards("sample_sparse_drafts confidence");
    }
    // Underflowed tail (NInfer #349): twelve equal leaders and four weights that underflow to zero,
    // with top-p and min-p off, so all sixteen are support. q = fl(1/12) sums in FP32 to 1 - 2^-23,
    // and a uniform of 1 - 2^-24 lies past it: the fallback must be the last positive candidate
    // (rank 11), never a q = 0 rank.
    {
        constexpr int n = S, leaders = 12;
        float cumulative = 0.0F;
        for (int j = 0; j < leaders; ++j) cumulative += 1.0F / static_cast<float>(leaders);
        int position = 0;
        while (draft_uniform(1, position, ops::kSamplePurposeDFlash2Proposal, kDraw) < cumulative) {
            if (++position == (1 << 30)) { throw std::runtime_error("no tail uniform found"); }
        }
        std::vector<std::int32_t> rows(n), positions{position};
        std::vector<float> lp(n);
        for (int j = 0; j < n; ++j) {
            rows[j] = j;
            lp[j]   = j < leaders ? 0.0F : -200.0F;
        }
        std::vector<ops::SamplingConfig> configs(1);
        configs[0].temperature = 1.0F;
        configs[0].top_k       = 0;
        configs[0].top_p       = 1.0F;
        configs[0].min_p       = 0.0F;
        configs[0].seed        = 1;
        DeviceBuffer d_rows = to_device(rows), d_lp = to_device(lp), d_positions = to_device(positions),
                     d_configs = to_device(configs);
        GuardedDeviceBuffer d_drafts(4ULL), d_candidates(4ULL * S), d_q(4ULL * S);
        Tensor r(d_rows.p, DType::I32, {n, 1}), l(d_lp.p, DType::FP32, {n, 1}), p(d_positions.p, DType::I32, {1});
        Tensor drafts(d_drafts.data(), DType::I32, {1}), candidates(d_candidates.data(), DType::I32, {S, 1});
        Tensor q(d_q.data(), DType::FP32, {S, 1}), none;
        ops::speculative_sample_sparse_drafts(r, l, nullptr, static_cast<const ops::SamplingConfig*>(d_configs.p), p,
                                              kDraw, drafts, candidates, q, none, context.stream);
        context.synchronize();
        const auto got_draft = read<std::int32_t>(d_drafts, 1)[0];
        const auto got_q     = read<float>(d_q, S);
        bool ok              = got_draft == leaders - 1;
        for (int j = 0; j < S; ++j) { ok = ok && (got_q[j] > 0.0F) == (j < leaders); }
        if (!ok) {
            ++failures;
            std::cerr << "sample_sparse_drafts underflowed tail drew rank " << got_draft << " (want "
                      << leaders - 1 << ")\n";
        }
        failures += d_drafts.verify_guards("sample_sparse_drafts tail drafts");
        failures += d_q.verify_guards("sample_sparse_drafts tail q");
    }
    // Tiny temperatures (RX-127): two tied leaders, the rest 0.5 and 3 below, at T 1e-30 (1 / T finite) and at
    // subnormal T 1e-40 and 1e-45 (1 / T infinite). The law is the leaders' alone, q = 0.5 each and 0 for the rest, and
    // the draft one of the two; an infinite 1 / T times a tie's zero difference made every q NaN.
    {
        constexpr int n = 6;
        const float temperatures[] = {1e-30F, 1e-40F, 1e-45F};
        constexpr int T = static_cast<int>(sizeof(temperatures) / sizeof(temperatures[0]));
        std::vector<std::int32_t> rows(n * T), positions(T);
        std::vector<float> lp(n * T);
        std::vector<ops::SamplingConfig> configs(T);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < n; ++j) {
                rows[t * n + j] = j;
                lp[t * n + j]   = j < 2 ? -0.25F : (j < 4 ? -0.75F : -3.25F);
            }
            positions[t]           = 77 + t;
            configs[t].temperature = temperatures[t];
            configs[t].top_k       = 0;
            configs[t].top_p       = 1.0F;
            configs[t].min_p       = 0.0F;
            configs[t].seed        = 5 + t;
        }
        DeviceBuffer d_rows = to_device(rows), d_lp = to_device(lp), d_positions = to_device(positions),
                     d_configs = to_device(configs);
        GuardedDeviceBuffer d_drafts(4ULL * T), d_candidates(4ULL * S * T), d_q(4ULL * S * T);
        Tensor r(d_rows.p, DType::I32, {n, T}), l(d_lp.p, DType::FP32, {n, T}), p(d_positions.p, DType::I32, {T});
        Tensor drafts(d_drafts.data(), DType::I32, {T}), candidates(d_candidates.data(), DType::I32, {S, T});
        Tensor q(d_q.data(), DType::FP32, {S, T}), none;
        ops::speculative_sample_sparse_drafts(r, l, nullptr, static_cast<const ops::SamplingConfig*>(d_configs.p), p,
                                              kDraw, drafts, candidates, q, none, context.stream);
        context.synchronize();
        const auto got_drafts = read<std::int32_t>(d_drafts, T);
        const auto got_q      = read<float>(d_q, S * T);
        for (int t = 0; t < T; ++t) {
            bool ok = got_drafts[t] == 0 || got_drafts[t] == 1;
            for (int j = 0; j < S; ++j) { ok = ok && got_q[t * S + j] == (j < 2 ? 0.5F : 0.0F); }
            if (!ok) {
                ++failures;
                std::cerr << "sample_sparse_drafts tiny temperature " << temperatures[t] << ": q " << got_q[t * S]
                          << ", " << got_q[t * S + 1] << ", " << got_q[t * S + 2] << ", draft " << got_drafts[t]
                          << " (want 0.5, 0.5, 0 and draft 0 or 1)\n";
            }
        }
        failures += d_drafts.verify_guards("sample_sparse_drafts tiny-temperature drafts");
        failures += d_q.verify_guards("sample_sparse_drafts tiny-temperature q");
    }
    // Frequencies: 8 identical columns at consecutive positions, 2,500 launches.
    {
        constexpr int T = 8, n = 6, launches = 2500;
        const Column column{0.8F, 0, 0.97F, 0.0F};
        std::vector<std::int32_t> rows(n * T), positions(T);
        std::vector<float> lp(n * T);
        std::vector<ops::SamplingConfig> configs(T);
        const float base[n] = {-0.4F, -1.2F, -1.5F, -2.3F, -3.0F, -4.5F};
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < n; ++j) {
                rows[t * n + j] = j;
                lp[t * n + j]   = base[j];
            }
            configs[t].temperature = column.temperature;
            configs[t].top_p       = column.top_p;
            configs[t].top_k       = 0;
            configs[t].seed        = 77;
        }
        std::vector<double> q;
        oracle_q(column, base, n, q);
        DeviceBuffer d_rows = to_device(rows), d_lp = to_device(lp), d_configs = to_device(configs);
        DeviceBuffer d_positions(4ULL * T), d_drafts(4ULL * T), d_candidates(4ULL * S * T), d_q(4ULL * S * T);
        Tensor r(d_rows.p, DType::I32, {n, T}), l(d_lp.p, DType::FP32, {n, T}), p(d_positions.p, DType::I32, {T});
        Tensor drafts(d_drafts.p, DType::I32, {T}), candidates(d_candidates.p, DType::I32, {S, T});
        Tensor proposal(d_q.p, DType::FP32, {S, T}), none;
        std::vector<std::uint64_t> counts(S, 0);
        std::vector<std::int32_t> got(T);
        for (int launch = 0; launch < launches; ++launch) {
            for (int t = 0; t < T; ++t) { positions[t] = launch * T + t; }
            CUDA_CHECK(cudaMemcpyAsync(d_positions.p, positions.data(), 4ULL * T, cudaMemcpyHostToDevice, context.stream));
            ops::speculative_sample_sparse_drafts(r, l, nullptr, static_cast<const ops::SamplingConfig*>(d_configs.p), p,
                                                  0, drafts, candidates, proposal, none, context.stream);
            CUDA_CHECK(cudaMemcpyAsync(got.data(), d_drafts.p, 4ULL * T, cudaMemcpyDeviceToHost, context.stream));
            context.synchronize();
            for (const std::int32_t id : got) { ++counts[id >= 0 && id < S ? id : S - 1]; }
        }
        const double draws = static_cast<double>(launches) * T;
        for (int j = 0; j < S; ++j) {
            const double expected = draws * q[j];
            const double bound    = 6 * std::sqrt(draws * q[j] * (1 - q[j])) + 2;
            if (std::abs(static_cast<double>(counts[j]) - expected) > bound) {
                ++failures;
                std::cerr << "sample_sparse_drafts frequency of rank " << j << ": " << counts[j] << " for "
                          << expected << " expected\n";
            }
        }
    }
    std::cout << "sample_sparse_drafts failures=" << failures << '\n';
    return failures;
}

// A row with a positive temperature never reads target_tokens: the caller may skip the raw argmax for a
// batch of such rows. The batch runs once with the real argmax winners and once with poisoned words (ids
// outside the token domain and negative ids), through the general sparse Op and the greedy-draft Op; the
// licensed ids, counts, accepted counts, provisional lengths and anchors, nonfinite flags and token counts
// must be bit-identical. With a greedy row in the batch (the control) the poison must change the result,
// which shows that the words reach the kernels and the comparison can fail.
int sampled_rows_ignore_raw_winners_case(int k, int batch, bool sparse_route, bool greedy_control) {
    const int width = k + 1;
    constexpr int S = kSparseCandidates;
    std::mt19937_64 generator(0x5a17ULL + 131ULL * k + 7ULL * batch);
    std::normal_distribution<float> normal(0.0F, 1.5F);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) * width * batch);
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * batch);
    std::vector<std::int32_t> candidate_ids(static_cast<std::size_t>(S) * k * batch);
    std::vector<float> proposal_q(candidate_ids.size(), 0.0F);
    std::vector<std::int32_t> extents(batch), lengths(batch), anchors(batch, 0);
    std::vector<ops::SamplingConfig> configs(batch);
    std::vector<std::int32_t> token_counts(static_cast<std::size_t>(kSparseTokenDomain) * batch, 0);
    for (int row = 0; row < batch; ++row) {
        extents[row] = row == 0 ? k : (row * 3 + 1) % (k + 1);
        lengths[row] = 4000 + 31 * row;
        auto& cfg       = configs[row];
        cfg.temperature = 0.7F + 0.1F * static_cast<float>(row % 3);
        cfg.top_k       = row % 2 == 0 ? 8 : 40;
        cfg.top_p       = row % 3 == 0 ? 0.9F : 1.0F;
        cfg.seed        = 9000ULL + static_cast<std::uint64_t>(row);
        if (row == 1) {
            cfg.presence_penalty  = 0.5F;
            cfg.frequency_penalty = 0.25F;
            for (int t = 0; t < 64; ++t) { token_counts[static_cast<std::size_t>(row) * kSparseTokenDomain + t * 977 % 5000] = 1 + t % 3; }
        }
        for (int column = 0; column < width; ++column) {
            const std::size_t base = (static_cast<std::size_t>(row) * width + column) * kSparsePhysicalRows;
            for (int v = 0; v < kSparseTokenDomain; ++v) { logits[base + v] = f32_to_bf16(normal(generator)); }
            for (int v = kSparseTokenDomain; v < kSparsePhysicalRows; ++v) { logits[base + v] = f32_to_bf16(-30.0F); }
            const int top    = (row * 7919 + column * 104729 + 17) % kSparseTokenDomain;
            const int second = (top + 12345) % kSparseTokenDomain;
            logits[base + top]    = f32_to_bf16(12.0F);
            logits[base + second] = f32_to_bf16(11.0F);
        }
        for (int j = 0; j < k; ++j) {
            const int top    = (row * 7919 + j * 104729 + 17) % kSparseTokenDomain;
            const int second = (top + 12345) % kSparseTokenDomain;
            const int draft  = (j + row) % 5 == 4 ? second : top;
            drafts[static_cast<std::size_t>(row) * k + j] = draft;
            const std::size_t at = (static_cast<std::size_t>(row) * k + j) * S;
            for (int c = 0; c < S; ++c) {
                candidate_ids[at + c] = c == 0 ? draft : (draft + c * 977) % kSparseTokenDomain;
            }
            proposal_q[at]     = 0.5F;
            proposal_q[at + 1] = 0.5F;
        }
    }
    // A non-finite logit at the terminal column's top token of row 0 (its flag is part of the comparison).
    {
        const int top = (17) % kSparseTokenDomain;
        logits[(static_cast<std::size_t>(0) * width + extents[0]) * kSparsePhysicalRows +
               (extents[0] * 104729 + top) % kSparseTokenDomain] = 0x7fc0;
    }
    if (greedy_control) {
        // The last row decodes greedily: its drafts are the raw winners.
        configs[batch - 1].temperature      = 0.0F;
        configs[batch - 1].presence_penalty = 0.0F;
        extents[batch - 1]                  = k;
        for (int j = 0; j < k; ++j) {
            drafts[static_cast<std::size_t>(batch - 1) * k + j] = ((batch - 1) * 7919 + j * 104729 + 17) % kSparseTokenDomain;
        }
    }
    struct Outcome {
        std::vector<std::int32_t> licensed, counts, accepted, lengths, anchors, flags, history;
    };
    const auto run = [&](bool real_argmax) {
        DeviceBuffer d_logits = upload_logits(logits);
        std::vector<std::int32_t> poison(static_cast<std::size_t>(width) * batch);
        for (std::size_t i = 0; i < poison.size(); ++i) {
            poison[i] = i % 4 == 0 ? -1 : i % 4 == 1 ? std::numeric_limits<std::int32_t>::max()
                      : i % 4 == 2 ? kSparseTokenDomain + 17 : kSparsePhysicalRows + 5;
        }
        DeviceBuffer d_target = to_device(poison);
        Tensor target(d_target.p, DType::I32, {width, batch});
        if (real_argmax) {
            Tensor flat_logits(d_logits.p, g_logits_dtype, {kSparsePhysicalRows, width * batch});
            Tensor flat_target(d_target.p, DType::I32, {width * batch});
            ops::argmax(flat_logits, flat_target, kSparseTokenDomain, nullptr);
        }
        DeviceBuffer d_drafts = to_device(drafts), d_ids = to_device(candidate_ids), d_q = to_device(proposal_q),
                     d_extents = to_device(extents), d_history = to_device(token_counts);
        GuardedDeviceBuffer d_flags(batch * sizeof(std::int32_t));
        d_flags.fill(0);
        auto device_configs = configs;
        for (int row = 0; row < batch; ++row) {
            device_configs[row].token_counts =
                static_cast<std::int32_t*>(d_history.p) + static_cast<std::size_t>(row) * kSparseTokenDomain;
            device_configs[row].nonfinite = static_cast<std::int32_t*>(d_flags.data()) + row;
        }
        DeviceBuffer d_configs = to_device(device_configs);
        GuardedDeviceBuffer d_lengths(batch * sizeof(std::int32_t)), d_anchors(batch * sizeof(std::int32_t)),
            d_licensed(width * batch * sizeof(std::int32_t)), d_counts(batch * sizeof(std::int32_t)),
            d_accepted(batch * sizeof(std::int32_t));
        initialize(d_lengths, lengths);
        initialize(d_anchors, anchors);
        d_licensed.fill(0xcd);
        d_counts.fill(0xef);
        d_accepted.fill(0xab);
        Tensor t_logits(d_logits.p, g_logits_dtype, {kSparsePhysicalRows, width, batch});
        Tensor t_drafts(d_drafts.p, DType::I32, {k, batch});
        Tensor t_ids(d_ids.p, DType::I32, {S, k, batch});
        Tensor t_q(d_q.p, DType::FP32, {S, k, batch});
        Tensor t_extents(d_extents.p, DType::I32, {batch});
        Tensor t_lengths(d_lengths.data(), DType::I32, {batch});
        Tensor t_anchors(d_anchors.data(), DType::I32, {batch});
        Tensor t_licensed(d_licensed.data(), DType::I32, {width, batch});
        Tensor t_counts(d_counts.data(), DType::I32, {batch});
        Tensor t_accepted(d_accepted.data(), DType::I32, {batch});
        const auto* device_cfg = static_cast<const ops::SamplingConfig*>(d_configs.p);
        if (sparse_route) {
            const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = false,
                                                                   .block_verification                = false};
            GuardedDeviceBuffer scratch(std::max<std::size_t>(
                ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(kSparseTokenDomain, envelope, k, k,
                                                                                batch, batch), 1));
            WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
            ops::speculative_accept_sparse_drafts(target, t_logits, t_drafts, t_ids, t_q, t_extents, t_lengths,
                                                  t_anchors, t_licensed, t_counts, t_accepted, kSparseTokenDomain,
                                                  device_cfg, envelope, workspace, nullptr);
        } else {
            GuardedDeviceBuffer scratch(std::max<std::size_t>(
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(kSparseTokenDomain, k, k, batch,
                                                                               batch), 1));
            WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
            ops::speculative_accept_greedy_drafts(target, t_logits, t_drafts, t_extents, t_lengths, t_anchors,
                                                  t_licensed, t_counts, t_accepted, kSparseTokenDomain, device_cfg,
                                                  workspace, nullptr);
        }
        cuda_synchronize();
        return Outcome{read<std::int32_t>(d_licensed, static_cast<std::size_t>(width) * batch),
                       read<std::int32_t>(d_counts, batch), read<std::int32_t>(d_accepted, batch),
                       read<std::int32_t>(d_lengths, batch), read<std::int32_t>(d_anchors, batch),
                       read<std::int32_t>(d_flags, batch),
                       from_device<std::int32_t>(d_history, token_counts.size())};
    };
    const Outcome with_argmax = run(true);
    const Outcome poisoned    = run(false);
    const std::string label = std::string("raw winners unused ") + (sparse_route ? "sparse" : "greedy-draft") +
                              " K=" + std::to_string(k) + " B=" + std::to_string(batch) +
                              (greedy_control ? " control" : "");
    int failures = 0;
    const bool same = with_argmax.licensed == poisoned.licensed && with_argmax.counts == poisoned.counts &&
                      with_argmax.accepted == poisoned.accepted && with_argmax.lengths == poisoned.lengths &&
                      with_argmax.anchors == poisoned.anchors && with_argmax.flags == poisoned.flags &&
                      with_argmax.history == poisoned.history;
    if (greedy_control) {
        if (same) {
            std::cerr << label << ": poisoning a greedy row's raw winners changed nothing\n";
            ++failures;
        }
    } else {
        failures += verify_exact((label + " licensed").c_str(), poisoned.licensed, with_argmax.licensed);
        failures += verify_exact((label + " counts").c_str(), poisoned.counts, with_argmax.counts);
        failures += verify_exact((label + " accepted").c_str(), poisoned.accepted, with_argmax.accepted);
        failures += verify_exact((label + " lengths").c_str(), poisoned.lengths, with_argmax.lengths);
        failures += verify_exact((label + " anchors").c_str(), poisoned.anchors, with_argmax.anchors);
        failures += verify_exact((label + " nonfinite flags").c_str(), poisoned.flags, with_argmax.flags);
        failures += verify_exact((label + " token counts").c_str(), poisoned.history, with_argmax.history);
        std::int64_t accepted_total = 0;
        for (const auto a : with_argmax.accepted) { accepted_total += a; }
        if (accepted_total == 0 && k > 1) {
            std::cerr << label << ": no draft was accepted, the case does not exercise acceptance\n";
            ++failures;
        }
    }
    std::cout << label << " failures=" << failures << '\n';
    return failures;
}

} // namespace

INFERNIX_OP_TEST(speculative_round) {
    if (cuda_unavailable()) {
        std::cout << "speculative_round: SKIP (CUDA unavailable)\n";
        return 77;
    }
    // --fp32-logits [mode]: the same suites on FP32 verification logits.
    if (argc >= 2 && std::string_view(argv[1]) == "--fp32-logits") {
        g_logits_dtype = DType::FP32;
        argv[1]        = argv[0];
        ++argv;
        --argc;
    }

    if (argc == 2 && std::string_view(argv[1]) == "--unpadded") {
        const int failures = unpadded_sparse_cases() + sample_sparse_drafts_case();
        std::cout << "unpadded sparse acceptance failures=" << failures << '\n';
        return failures == 0 ? 0 : 1;
    }
    // --raw-winners: only the unused-raw-winner cases of the default suite.
    if (argc == 2 && std::string_view(argv[1]) == "--raw-winners") {
        int failures = 0;
        for (const bool sparse_route : {true, false}) {
            for (const auto [k, batch] : {std::pair{1, 1}, std::pair{3, 2}, std::pair{7, 4}, std::pair{7, 8}}) {
                failures += sampled_rows_ignore_raw_winners_case(k, batch, sparse_route, false);
            }
            failures += sampled_rows_ignore_raw_winners_case(7, 4, sparse_route, true);
        }
        std::cout << (failures == 0 ? "speculative_round raw-winners: PASS\n" : "speculative_round raw-winners: FAIL\n");
        return failures == 0 ? 0 : 1;
    }

    if (argc == 2 && std::string_view(argv[1]) == "--wide-accept") {
        int failures     = 0;
        std::size_t peak = 0;
        for (const int k : {31, 32, 33, 47, 63}) {
            SparseAcceptSuite suite(k, 1);
            for (int reject = 0; reject <= k; ++reject)
                failures += suite.sparse_greedy_direct_case(0, false, reject, k);
            for (const int extent : {0, 1, 30, 31, 32, k, k + 2})
                failures += suite.sparse_greedy_direct_case(0, false, k, extent);
            for (int variant = 0; variant < 8; ++variant) {
                failures += suite.generated_general_case(false, false, variant);
                failures += suite.generated_general_case(true, false, variant);
                failures += suite.generated_general_case(true, true, variant);
            }
            failures += suite.repeated_history_case(false);
            failures += suite.repeated_history_case(true);
            peak = std::max(peak, suite.observed_workspace);
        }
        if (ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                kSparseTokenDomain, {false}, 1, 63, 1, 1) != peak) {
            std::cerr << "wide workspace interval mismatch\n";
            ++failures;
        }
        // Batched ngram copy rounds above 31 drafts.
        for (const auto [k, batch] : {std::pair{32, 2}, std::pair{47, 4}, std::pair{63, 8}}) {
            SparseAcceptSuite suite(k, batch);
            for (int variant = 0; variant < 4; ++variant) {
                failures += suite.generated_general_case(false, false, variant);
                failures += suite.generated_general_case(true, false, variant);
                failures += suite.generated_general_case(true, true, variant);
            }
            failures += suite.repeated_history_case(false);
            failures += suite.repeated_history_case(true);
        }
        for (const bool greedy : {false, true}) {
            for (const auto [k, batch] : {std::pair{63, 9}, std::pair{64, 2}, std::pair{64, 1}}) {
                try {
                    (void)ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                        kSparseTokenDomain, {greedy}, 1, k, 1, batch);
                    std::cerr << "wide unsupported profile admitted\n";
                    ++failures;
                } catch (const std::invalid_argument&) {}
            }
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " wide acceptance and graph replay\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--wide-distribution") {
        int failures = 0;
        for (const int prefix : {31, 62}) {
            for (const bool mtp : {false, true}) {
                for (const bool graph : {false, true}) {
                    failures += onehot_distribution_case(63, graph, mtp, prefix);
                }
            }
        }
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--ngram-only") {
        int failures = transforms_conformance();
        for (const int k : {1, 5, 15, 16, 31}) {
            SparseAcceptSuite suite(k, 1);
            failures += suite.generated_general_case(true);
            failures += suite.repeated_history_case(false);
            failures += suite.repeated_history_case(true);
            failures += greedy_accept_case(k, k / 2, 257);
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " ngram acceptance paths\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--onehot-distribution") {
        int failures = 0;
        for (const int k : {1, 15, 31}) {
            for (const bool graph : {false, true}) {
                failures += onehot_distribution_case(k, graph);
            }
        }
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--mtp-onehot") {
        int failures = 0;
        for (const int k : {1, 5, 15, 16, 31}) {
            for (const int batch : {1, 8}) {
                SparseAcceptSuite suite(k, batch);
                for (int variant = 0; variant < 4; ++variant) {
                    failures += suite.generated_general_case(true, true, variant);
                }
                failures += suite.repeated_history_case(false, true);
                failures += suite.repeated_history_case(true, true);
            }
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " MTP onehot oracle and graph replay\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--ngram-negative-penalties") {
        int failures = 0;
        for (const int k : {1, 5, 15, 16, 31}) {
            for (const int batch : {1, 8}) {
                SparseAcceptSuite suite(k, batch);
                for (const bool mtp : {false, true}) {
                    for (int variant = 4; variant < 8; ++variant) {
                        failures += suite.generated_general_case(true, mtp, variant);
                    }
                }
            }
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL")
                  << " ngram negative-penalty oracle and graph replay\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--mtp-distribution") {
        int failures = 0;
        for (const int k : {1, 15, 31}) {
            for (const bool graph : {false, true}) {
                failures += onehot_distribution_case(k, graph, true);
            }
        }
        return failures == 0 ? 0 : 1;
    }
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--transforms-only")) {
        std::cerr << "usage: infernix_speculative_round_test [--fp32-logits] "
                     "[--transforms-only|--ngram-only|--onehot-distribution|--mtp-onehot|--mtp-"
                     "distribution|--ngram-negative-penalties|--wide-accept|--wide-distribution|--unpadded]\n";
        return 2;
    }
    int failures = transforms_conformance();
    if (argc == 2) {
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative transforms\n";
        return failures == 0 ? 0 : 1;
    }
    const std::size_t k15 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 1);
    const std::size_t k31 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 31, 31, 1, 1);
    const std::size_t k63 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 63, 63, 1, 1);
    if (k15 == 0 || k15 != ops::sampling_workspace_capacity_bytes(257, 16, 16) || k31 <= k15 ||
        k63 <= k31 || ops::sampling_workspace_capacity_bytes(257, 32, 32) != 0 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 64, 64, 1, 1) != 0 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 1, 64, 1, 1) != k63 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 2) !=
            2 * k15) {
        std::cerr << "speculative accept workspace did not close over K+1 sampling columns\n";
        ++failures;
    }
    try {
        (void)ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 0, 15, 1, 1);
        std::cerr << "speculative accept workspace accepted an invalid draft interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += greedy_accept_case(1, 0);
    failures += greedy_accept_case(5, 2);
    failures += greedy_accept_case(5, 5);
    failures += greedy_accept_case(15, 7, 257);
    for (int domain : {64, 257, 248077})
        for (float temperature : {0.0f, 1.0f}) failures += grammar_onehot_case(domain, temperature);
    failures += greedy_accept_case(31, 31, 257);
    failures += greedy_accept_case(31, 30, 257);
    failures += greedy_penalty_case(64);
    failures += greedy_penalty_case(257);
    for (const int domain : {64, 257}) {
        failures += reasoning_ban_accept_case(domain, true);
        failures += reasoning_ban_accept_case(domain, false);
        failures += reasoning_opener_ban_case(domain);
    }
    failures += nonfinite_column_case(64);
    failures += nonfinite_column_case(257);
    failures += nan_beside_finite_column_case(64);
    failures += nan_beside_finite_column_case(257);
    failures += raw_greedy_nonfinite_case(64);
    failures += raw_greedy_nonfinite_case(257);
    failures += sparse_raw_greedy_nonfinite_case();
    failures += argmax_nan_column_case();
    failures += deterministic_sampling_case();
    failures += batched_sampling_workspace_stride_case();
    failures += sample_sparse_drafts_case();
    failures += unpadded_sparse_cases();
    for (const bool sparse_route : {true, false}) {
        for (const auto [k, batch] : {std::pair{1, 1}, std::pair{3, 2}, std::pair{7, 4}, std::pair{7, 8}}) {
            failures += sampled_rows_ignore_raw_winners_case(k, batch, sparse_route, false);
        }
        failures += sampled_rows_ignore_raw_winners_case(7, 4, sparse_route, true);
    }
    std::size_t sparse_peak = 0;
    for (int k = 1; k <= 31; ++k) {
        for (int batch = 1; batch <= 8; ++batch) {
            SparseAcceptSuite suite(k, batch);
            failures += suite.sparse_greedy_direct_case();
            failures += suite.generated_general_case();
            if (batch == 1) { failures += suite.generated_general_case(true); }
            sparse_peak = std::max(sparse_peak, suite.observed_workspace);
            if (batch == 1)
                for (int pattern = 1; pattern < 7; ++pattern)
                    failures += suite.sparse_greedy_direct_case(pattern);
        }
    }
    if (ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
            kSparseTokenDomain, {false}, 1, 31, 1, 8) != sparse_peak ||
        ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(kSparseTokenDomain, {true},
                                                                       1, 31, 1, 8) != 0) {
        std::cerr << "sparse interval workspace does not cover the observed domain\n";
        ++failures;
    }
    for (bool raw : {false, true}) {
        try {
            (void)ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                kSparseTokenDomain, {raw}, 1, 64, 1, 8);
            std::cerr << "sparse query admitted K=64 at B=8\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    // block-verification: its output distribution, then its sampled rows against the block rule's
    // host oracle, greedy rows unchanged.
    for (const int k : {1, 3, 7}) failures += block_distribution_case(k);
    failures += block_distribution_case(3, true);
    for (const int k : {4, 7}) failures += block_chain_distribution_case(k);
    for (const int k : {1, 3, 7, 15, 31}) {
        for (const int batch : {1, 8}) {
            SparseAcceptSuite suite(k, batch);
            for (int variant = 0; variant < 4; ++variant) {
                failures += suite.generated_general_case(false, false, variant, true);
            }
        }
    }
    for (int k : {1, 7, 15, 16, 31}) {
        SparseAcceptSuite suite(k, 8);
        failures += suite.sparse_general_mixed_case();
        failures += SparseAcceptSuite(k, 8).grammar_mask_case();
        failures += SparseAcceptSuite(k, 8).zero_residual_mask_case(false);
        failures += SparseAcceptSuite(k, 8).zero_residual_mask_case(true);
        failures += SparseAcceptSuite(k, 8).zero_draw_block_case();
        failures += suite.sparse_greedy_direct_case(0, true);
        failures += SparseAcceptSuite(k, 1).repeated_history_case(false);
        failures += SparseAcceptSuite(k, 1).repeated_history_case(true);
    }

    if (failures != 0) {
        std::cerr << "speculative_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "speculative_round: PASS\n";
    return 0;
}
