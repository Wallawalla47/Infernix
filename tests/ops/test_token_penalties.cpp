// apply_token_penalties against host FP32 arithmetic, bit for bit, and against what it stands for: each column drawn after the
// penalties is sample()'s own draw with the counts a serial run would hold there.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/token_penalties.h"
#include "ops/op_family.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace infernix;

template <class T>
DeviceBuffer device(const std::vector<T>& host) {
    DeviceBuffer out(host.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
    return out;
}

bool run(int domain, int width, const std::vector<ops::TokenPenalty>& rows, unsigned seed) {
    const int batch = static_cast<int>(rows.size()), columns = width * batch, physical = domain + 8;
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> logits(static_cast<std::size_t>(physical) * columns);
    for (float& x : logits) { x = normal(random); }
    logits[5] = -std::numeric_limits<float>::infinity(); // a masked token stays so
    std::vector<std::int32_t> counts(static_cast<std::size_t>(domain) * batch), inputs(columns);
    for (auto& c : counts) { c = random() % 5 == 0 ? static_cast<std::int32_t>(random() % 4) : 0; }
    for (auto& id : inputs) { id = static_cast<std::int32_t>(random() % 6) * (domain / 6); } // drafts repeat each other
    const auto d_counts = device(counts), d_inputs = device(inputs);
    std::vector<ops::TokenPenalty> penalties;
    for (int c = 0; c < columns; ++c) {
        ops::TokenPenalty p = rows[static_cast<std::size_t>(c / width)];
        p.drafts            = c % width;
        if (p.presence != 0 || p.frequency != 0) { p.token_counts = static_cast<const std::int32_t*>(d_counts.p) + static_cast<std::ptrdiff_t>(c / width) * domain; }
        penalties.push_back(p);
    }
    const auto d_logits = device(logits), d_penalties = device(penalties);
    Tensor tensor(d_logits.p, DType::FP32, {physical, columns});
    ops::apply_token_penalties(tensor, domain, static_cast<const ops::TokenPenalty*>(d_penalties.p),
                               width == 1 ? nullptr : static_cast<const std::int32_t*>(d_inputs.p), nullptr);
    std::vector<float> got(logits.size());
    std::vector<std::int32_t> after(counts.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_logits.p, d_logits.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(after.data(), d_counts.p, d_counts.bytes, cudaMemcpyDeviceToHost));

    std::vector<std::int32_t> serial(static_cast<std::size_t>(domain) * columns);
    std::size_t wrong = after != counts ? 1 : 0;
    for (int c = 0; c < columns; ++c) {
        const int row = c / width, drafts = c % width;
        const auto& p = rows[static_cast<std::size_t>(row)];
        auto* const own = serial.data() + static_cast<std::ptrdiff_t>(c) * domain;
        std::copy_n(counts.begin() + static_cast<std::ptrdiff_t>(row) * domain, domain, own);
        for (int i = 1; i <= drafts; ++i) { ++own[inputs[static_cast<std::size_t>(row * width + i)]]; }
        for (int v = 0; v < physical; ++v) {
            const std::size_t at = static_cast<std::size_t>(c) * physical + v;
            float want = logits[at];
            if (v < domain && (p.presence != 0 || p.frequency != 0)) {
                if (own[v] > 0) { want -= p.presence; }
                if (p.frequency != 0) { want = std::fma(-p.frequency, static_cast<float>(own[v]), want); }
            }
            wrong += std::bit_cast<std::uint32_t>(want) != std::bit_cast<std::uint32_t>(got[at]) ? 1 : 0;
        }
    }

    // sample() over the serial counts, and over the penalised logits without a penalty.
    const auto draw = [&](const DeviceBuffer& from, bool penalised, bool stochastic) {
        const auto d_serial = device(serial);
        std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(columns));
        std::vector<std::int32_t> positions(static_cast<std::size_t>(columns));
        for (int c = 0; c < columns; ++c) {
            auto& config           = configs[static_cast<std::size_t>(c)];
            config.temperature     = stochastic ? 0.8F : 0.0F;
            config.top_k           = 0;
            config.seed            = 77;
            config.gumbel_max      = true;
            config.full_vocabulary = stochastic;
            if (penalised) {
                config.presence_penalty  = rows[static_cast<std::size_t>(c / width)].presence;
                config.frequency_penalty = rows[static_cast<std::size_t>(c / width)].frequency;
                config.token_counts      = static_cast<std::int32_t*>(d_serial.p) + static_cast<std::ptrdiff_t>(c) * domain;
            }
            positions[static_cast<std::size_t>(c)] = 100 + c;
        }
        const auto d_configs = device(configs), d_positions = device(positions);
        DeviceBuffer out(static_cast<std::size_t>(columns) * 4), work(ops::sampling_workspace_capacity_bytes(domain, 1, columns) + 4096);
        WorkspaceArena arena(DeviceSpan{work.p, work.bytes});
        Tensor tokens(out.p, DType::I32, {columns});
        ops::sample(Tensor(from.p, DType::FP32, {physical, columns}), tokens, domain, static_cast<const ops::SamplingConfig*>(d_configs.p),
                    Tensor(d_positions.p, DType::I32, {columns}), ops::kSamplePurposeDecode, arena, nullptr, stochastic);
        std::vector<std::int32_t> host(static_cast<std::size_t>(columns));
        CUDA_CHECK(cudaMemcpy(host.data(), out.p, out.bytes, cudaMemcpyDeviceToHost));
        return host;
    };
    const auto d_raw = device(logits);
    for (const bool stochastic : {false, true}) { wrong += draw(d_raw, true, stochastic) != draw(d_logits, false, stochastic) ? 1 : 0; }
    if (wrong != 0) { std::printf("FAILED: domain %d, width %d, %d rows: %zu differences\n", domain, width, batch, wrong); }
    return wrong == 0;
}

// The columns of a tree of drafts: each counts the drafts on its own path, wherever they lie in the call.
bool run_paths(int domain, unsigned seed, const std::vector<int>& parent) { // parent: of the lane's nodes
    constexpr int kFirst = 4; // the lane's columns from the fifth on
    const int kColumns   = kFirst + static_cast<int>(parent.size());
    constexpr std::size_t kStride = ops::kTokenPenaltyPath;
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> logits(static_cast<std::size_t>(domain) * kColumns);
    for (float& x : logits) { x = normal(random); }
    std::vector<std::int32_t> counts(static_cast<std::size_t>(domain)), inputs(static_cast<std::size_t>(kColumns));
    for (auto& c : counts) { c = random() % 5 == 0 ? static_cast<std::int32_t>(random() % 4) : 0; }
    for (auto& id : inputs) { id = static_cast<std::int32_t>(random() % 3) * (domain / 3); } // drafts repeat each other
    std::vector<std::uint8_t> paths(static_cast<std::size_t>(kColumns) * kStride);
    std::vector<int> depth(parent.size());
    for (std::size_t n = 0; n < parent.size(); ++n) {
        depth[n] = n == 0 ? 0 : depth[static_cast<std::size_t>(parent[n])] + 1;
        for (int at = static_cast<int>(n), d = depth[n]; d >= 0; at = parent[static_cast<std::size_t>(at)], --d) {
            paths[(kFirst + n) * kStride + static_cast<std::size_t>(d)] = static_cast<std::uint8_t>(at);
        }
    }
    const auto d_logits = device(logits);
    const auto d_counts = device(counts), d_inputs = device(inputs);
    const auto d_paths = device(paths);
    std::vector<ops::TokenPenalty> penalties(static_cast<std::size_t>(kColumns));
    for (std::size_t n = 0; n < parent.size(); ++n) {
        penalties[kFirst + n] = {static_cast<const std::int32_t*>(d_counts.p), 0.4F, 0.9F, depth[n], static_cast<const std::uint8_t*>(d_paths.p) + (kFirst + n) * kStride, kFirst};
    }
    const auto d_penalties = device(penalties);
    Tensor tensor(d_logits.p, DType::FP32, {domain, kColumns});
    ops::apply_token_penalties(tensor, domain, static_cast<const ops::TokenPenalty*>(d_penalties.p), static_cast<const std::int32_t*>(d_inputs.p), nullptr);
    std::vector<float> got(logits.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_logits.p, d_logits.bytes, cudaMemcpyDeviceToHost));
    std::size_t wrong = 0;
    for (int c = 0; c < kColumns; ++c) {
        const int n = c - kFirst;
        std::vector<std::int32_t> own = counts;
        for (int at = n; at > 0; at = parent[static_cast<std::size_t>(at)]) { ++own[static_cast<std::size_t>(inputs[static_cast<std::size_t>(kFirst + at)])]; }
        for (int v = 0; v < domain; ++v) {
            const std::size_t at = static_cast<std::size_t>(c) * domain + v;
            float want           = logits[at];
            if (n >= 0) {
                if (own[static_cast<std::size_t>(v)] > 0) { want -= 0.4F; }
                want = std::fma(-0.9F, static_cast<float>(own[static_cast<std::size_t>(v)]), want);
            }
            wrong += std::bit_cast<std::uint32_t>(want) != std::bit_cast<std::uint32_t>(got[at]) ? 1 : 0;
        }
    }
    if (wrong != 0) { std::printf("FAILED: paths, domain %d: %zu differences\n", domain, wrong); }
    return wrong == 0;
}

} // namespace

INFERNIX_OP_TEST(token_penalties) {
    bool ok = true;
    for (const int domain : {96, 8192, 202048}) {
        ok = run(domain, 1, {{nullptr, 0.5F, 0.0F}}, 1) && ok;
        ok = run(domain, 1, {{nullptr, 0.0F, 0.0F}, {nullptr, 0.3F, -0.7F}}, 2) && ok;
        ok = run(domain, 16, {{nullptr, 0.0F, 1.1F}}, 3) && ok;
        ok = run(domain, 6, {{nullptr, -0.9F, 0.0F}, {nullptr, 0.0F, 0.0F}, {nullptr, 1.5F, 0.4F}}, 4) && ok;
        ok = run_paths(domain, 5, {-1, 0, 0, 1, 1, 3, 2, 6}) && ok;
        std::vector<int> longest(ops::kTokenPenaltyPath); // a path of the most drafts, one node after another
        std::iota(longest.begin(), longest.end(), -1);
        ok = run_paths(domain, 6, longest) && ok;
    }
    std::printf(ok ? "token penalties: all checks passed\n" : "token penalties: FAILED\n");
    return ok ? 0 : 1;
}
