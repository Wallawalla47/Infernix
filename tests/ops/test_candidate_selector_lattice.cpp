// candidate_selector_lattice against a naive FP64 oracle: every candidate's law after every predecessor of every step, for greedy and
// sampled rows, with limits, at the drafter's widths; a config's penalties change nothing. The oracle takes the represented BF16 codebooks and hidden
// rows, sums each edge in FP64, and draws the noise's 32 bits as sample()'s full-vocabulary draw does (test_sample_top_k's oracle).
//
// Criterion: |law - law_ref| <= 2e-6 + 4e-4 law_ref with greedy rows' and sampled rows' scores of the same size: an FP32 edge of
// magnitude up to 8 is within 2^-18 of the FP64 one, which moves a softmax term by as much relatively, and the noise's logarithms by
// 2^-20 of theirs. The members of a sampled row's support are exact; the fixture keeps its boundaries farther away than that error.
// The chain of best edges is candidate_selector_path's own greedy path.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/sampling.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int kC = 16, kR = 256, kVocabulary = 202048;

template <class T>
DeviceBuffer device(const std::vector<T>& host) {
    DeviceBuffer out(host.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
    return out;
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}
double noise(std::uint64_t seed, int position, int token) {
    std::uint64_t key = splitmix64(seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) * 0xD1B54A32D192ED03ULL));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeGumbel) << 21) ^
                     (static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)) * 0x2545F4914F6CDD1DULL));
    const double w = std::min((static_cast<double>(static_cast<float>(static_cast<std::uint32_t>(key >> 32))) + 0.5) * 0x1p-32, static_cast<double>(0x1.fffffep-1F));
    return -std::log(-std::log1p(-w));
}

struct Case {
    int steps, batch;
    std::vector<ops::SamplingConfig> configs; // [batch]
    std::vector<bool> counted;                // [batch]: the row has token counts
};

bool run(const char* name, const Case& c, unsigned seed) {
    const int columns = c.steps * c.batch;
    std::mt19937 random(seed);
    const auto normal = [&](double scale) {
        double sum = 0;
        for (int i = 0; i < 12; ++i) { sum += static_cast<double>(random()) / 4294967296.0; }
        return static_cast<float>((sum - 6) * scale);
    };
    // Codebooks of the vocabulary's size with random rows; the ids of a step are distinct.
    std::vector<std::uint16_t> predecessor(static_cast<std::size_t>(kVocabulary) * kR), successor(predecessor.size()), hidden(static_cast<std::size_t>(columns) * kR);
    for (auto* table : {&predecessor, &successor}) {
        for (auto& x : *table) { x = f32_to_bf16((static_cast<float>(random() % 4096) - 2047.5F) / 4096.0F); }
    }
    for (auto& x : hidden) { x = f32_to_bf16(normal(0.6)); }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns) * kC), anchors(c.batch), bases(c.batch), counts(static_cast<std::size_t>(kVocabulary) * c.batch);
    std::vector<float> unary(ids.size());
    for (int t = 0; t < columns; ++t) {
        for (int k = 0; k < kC; ++k) {
            ids[t * kC + k]   = static_cast<std::int32_t>((random() % (kVocabulary / kC)) * kC + k);
            unary[t * kC + k] = 6.0F - 0.4F * static_cast<float>(k) + normal(0.3);
        }
    }
    for (int b = 0; b < c.batch; ++b) {
        anchors[b] = static_cast<std::int32_t>(random() % kVocabulary), bases[b] = 1000 + 977 * b;
        for (int i = 0; i < c.steps * kC; ++i) { counts[static_cast<std::size_t>(b) * kVocabulary + ids[(b * c.steps) * kC + i]] = static_cast<std::int32_t>(random() % 3); }
    }
    const auto d_ids = device(ids), d_anchors = device(anchors), d_bases = device(bases), d_counts = device(counts);
    const auto d_unary = device(unary);
    const auto d_hidden = device(hidden), d_predecessor = device(predecessor), d_successor = device(successor);
    std::vector<ops::SamplingConfig> configs = c.configs;
    for (int b = 0; b < c.batch; ++b) {
        if (c.counted[b]) { configs[b].token_counts = static_cast<std::int32_t*>(d_counts.p) + static_cast<std::ptrdiff_t>(b) * kVocabulary; }
    }
    const auto d_configs = device(configs);
    DeviceBuffer d_law(static_cast<std::size_t>(columns) * kC * kC * 4);
    CUDA_CHECK(cudaMemset(d_law.p, 0xFF, d_law.bytes));
    const Tensor t_ids(d_ids.p, DType::I32, {kC, c.steps, c.batch}), t_unary(d_unary.p, DType::FP32, {kC, c.steps, c.batch}),
        t_hidden(d_hidden.p, DType::BF16, {kR, c.steps, c.batch}), t_anchors(d_anchors.p, DType::I32, {c.batch}), t_bases(d_bases.p, DType::I32, {c.batch}),
        t_predecessor(d_predecessor.p, DType::BF16, {kR, kVocabulary}), t_successor(d_successor.p, DType::BF16, {kR, kVocabulary});
    Tensor t_law(d_law.p, DType::FP32, {kC, kC, c.steps, c.batch});
    ops::candidate_selector_lattice(t_ids, t_unary, t_hidden, t_anchors, t_predecessor, t_successor, t_bases, static_cast<const ops::SamplingConfig*>(d_configs.p),
                                    t_law, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(static_cast<std::size_t>(columns) * kC * kC);
    CUDA_CHECK(cudaMemcpy(got.data(), d_law.p, d_law.bytes, cudaMemcpyDeviceToHost));

    std::size_t wrong = 0, close = 0;
    double worst = 0;
    std::vector<int> best(ids.size(), -1); // [column][predecessor]: the greedy choice
    for (int b = 0; b < c.batch; ++b) {
        const auto& config = c.configs[b];
        for (int i = 0; i < c.steps; ++i) {
            const int t = b * c.steps + i;
            for (int p = 0; p < kC; ++p) {
                const float* const law = &got[(static_cast<std::size_t>(t) * kC + p) * kC];
                if (i == 0 && p > 0) {
                    for (int k = 0; k < kC; ++k) { wrong += law[k] != 0.0F ? 1 : 0; }
                    continue;
                }
                const std::int32_t before = i == 0 ? anchors[b] : ids[(t - 1) * kC + p];
                std::array<double, kC> edge{};
                for (int k = 0; k < kC; ++k) {
                    const std::int32_t id = ids[t * kC + k];
                    double sum            = unary[t * kC + k];
                    for (int r = 0; r < kR; ++r) {
                        sum += static_cast<double>(bf16_to_f32(predecessor[static_cast<std::size_t>(before) * kR + r])) * bf16_to_f32(hidden[static_cast<std::size_t>(t) * kR + r]) *
                               bf16_to_f32(successor[static_cast<std::size_t>(id) * kR + r]);
                    }
                    edge[k] = sum;
                }
                best[t * kC + p] = static_cast<int>(std::max_element(edge.begin(), edge.end()) - edge.begin());
                std::array<bool, kC> kept;
                kept.fill(true);
                std::array<double, kC> score = edge;
                if (config.temperature > 0) {
                    std::array<int, kC> order{};
                    std::iota(order.begin(), order.end(), 0);
                    std::ranges::sort(order, [&](int x, int y) { return edge[x] > edge[y]; });
                    std::array<double, kC> weight{};
                    double total = 0, mass = 0;
                    for (int k = 0; k < kC; ++k) { total += weight[k] = std::exp((edge[k] - edge[order[0]]) / config.temperature); }
                    for (int rank = 0; rank < kC; ++rank) {
                        const int k = order[rank];
                        const bool in_k = config.top_k <= 0 || rank < config.top_k, in_p = config.top_p >= 1 || mass < config.top_p * total,
                                   in_min = config.min_p <= 0 || weight[k] >= config.min_p;
                        kept[k] = rank == 0 || (in_k && in_p && in_min);
                        close += config.top_p < 1 && std::abs(mass / total - config.top_p) < 1e-5 ? 1 : 0;
                        close += config.min_p > 0 && std::abs(weight[k] - config.min_p) < 1e-5 ? 1 : 0;
                        close += rank != 0 && edge[order[rank - 1]] - edge[k] < 1e-5 ? 1 : 0;
                        mass += weight[k];
                    }
                    for (int k = 0; k < kC; ++k) { score[k] = edge[k] + config.temperature * noise(config.seed, bases[b] + i + 1, ids[t * kC + k]); }
                }
                double most = -1e300, total = 0;
                for (int k = 0; k < kC; ++k) { most = kept[k] ? std::max(most, score[k]) : most; }
                for (int k = 0; k < kC; ++k) { total += kept[k] ? std::exp(score[k] - most) : 0.0; }
                for (int k = 0; k < kC; ++k) {
                    const double want = kept[k] ? std::exp(score[k] - most) / total : 0.0, error = std::abs(law[k] - want);
                    worst             = std::max(worst, error / (2e-6 + 4e-4 * want));
                    wrong += !(error <= 2e-6 + 4e-4 * want) || (!kept[k] && law[k] != 0.0F) ? 1 : 0;
                }
            }
        }
    }
    if (close != 0) { throw std::logic_error("the fixture's support has a boundary within the edges' error"); }

    // The best edges after one another are the greedy path.
    std::vector<ops::SamplingConfig> greedy(static_cast<std::size_t>(c.batch));
    const auto d_greedy = device(greedy);
    DeviceBuffer d_drafts(static_cast<std::size_t>(columns) * 4), d_path_law(static_cast<std::size_t>(columns) * kC * 4),
        work(ops::candidate_selector_path_workspace_capacity_bytes(1, c.steps, 1, c.batch) + 4096);
    WorkspaceArena arena(DeviceSpan{work.p, work.bytes});
    Tensor t_drafts(d_drafts.p, DType::I32, {c.steps, c.batch}), t_path_law(d_path_law.p, DType::FP32, {kC, c.steps, c.batch});
    ops::candidate_selector_path(t_ids, t_unary, t_hidden, t_anchors, t_predecessor, t_successor, t_bases, static_cast<const ops::SamplingConfig*>(d_greedy.p),
                                 t_drafts, t_path_law, nullptr, arena, nullptr, 0.0F, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(columns));
    CUDA_CHECK(cudaMemcpy(drafts.data(), d_drafts.p, d_drafts.bytes, cudaMemcpyDeviceToHost));
    for (int b = 0; b < c.batch; ++b) {
        int p = 0;
        for (int i = 0; i < c.steps; ++i) {
            const int t = b * c.steps + i;
            p           = best[t * kC + p];
            wrong += drafts[t] != ids[t * kC + p] ? 1 : 0;
        }
    }
    std::printf("%s: %d steps, %d rows: %zu wrong, worst error %.3f of its bound\n", name, c.steps, c.batch, wrong, worst);
    return wrong == 0;
}

} // namespace

INFERNIX_OP_TEST(candidate_selector_lattice) {
    const auto config = [](float temperature, int top_k = 0, float top_p = 1, float min_p = 0, float presence = 0, float frequency = 0) {
        ops::SamplingConfig c;
        c.temperature       = temperature;
        c.top_k             = top_k;
        c.top_p             = top_p;
        c.min_p             = min_p;
        c.seed              = 0x123456789ABCDEFULL + static_cast<std::uint64_t>(top_k);
        c.presence_penalty  = presence;
        c.frequency_penalty = frequency;
        return c;
    };
    bool ok = run("greedy", {15, 1, {config(0)}, {false}}, 1);
    ok      = run("sampled", {15, 2, {config(1), config(0.6F)}, {false, false}}, 2) && ok;
    ok      = run("limited", {7, 4, {config(0.8F, 5), config(1, 0, 0.9F), config(0.7F, 0, 1, 0.05F), config(1.3F, 8, 0.95F, 0.01F)}, {false, false, false, false}}, 3) && ok;
    ok      = run("penalties unread", {3, 8,
                                {config(0, 0, 1, 0, 0.5F), config(1, 0, 1, 0, 0, 0.7F), config(0.9F, 6, 1, 0, 1.5F, -0.4F), config(0), config(1), config(0, 0, 1, 0, -0.3F, 0.2F),
                                 config(0.5F), config(0)},
                                {true, true, true, false, false, true, true, true}}, 4) && ok;
    ok      = run("one step", {1, 1, {config(1)}, {false}}, 5) && ok;
    std::printf(ok ? "candidate_selector_lattice: all checks passed\n" : "candidate_selector_lattice: FAILED\n");
    return ok ? 0 : 1;
}
