// The filtered support against a full host sort and FP64 masses.
// Check all columns, including verification columns that will not commit.
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "infernix/ops/vocabulary_filter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;
namespace t = infernix::test;

constexpr float excluded = -std::numeric_limits<float>::infinity();

void run(int n, int width, float temp, float top, float floor, bool ties = false) {
    const int stride = (n + 31) / 32;
    std::vector<int> drafts{5, 7, 5, 0, 7, 5, 1, 0, 12, 5, 7, 1, 12, 0, 5}, counts(n);
    std::vector<unsigned> mask(width * stride, ~0U);
    std::vector<float> values(n * width), expected(n * width, excluded);
    for (int id = 0; id < n; ++id) { counts[id] = ties ? 0 : (id % 5); }
    int smallest = n;
    for (int j = 0; j < width; ++j) {
        std::vector<std::pair<double, int>> order;
        for (int id = 0; id < n; ++id) {
            auto& value = values[j * n + id];
            value = ties ? 19.0F : (((id * 117 + j * 541) % 997) - 516) / 32.0F;
            if (!ties && (id + j) % 37 == 19) {
                mask[j * stride + id / 32] &= ~(1U << (id % 32));
                continue;
            }
            if (!ties && (id == 4 || id == 11 || id == 18)) {
                value = 16;
                if (j <= 1) { continue; } // 7 is the second draft
            }
            if (!ties && id == 20) {
                value = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            if (!ties && id == 5) { value = 16; }
            const int cnt = counts[id] + static_cast<int>(std::count(drafts.begin(), drafts.begin() + j, id));
            const double adjusted = value - (!ties && cnt ? 0.5 : 0.0) - (ties ? 0.0 : 0.25 * cnt);
            order.emplace_back(-adjusted, id);
        }
        std::sort(order.begin(), order.end());
        const auto weight = [&](double negative) {
            return std::exp((order.front().first - negative) / temp);
        };
        double sum = 0;
        for (auto [neg, id] : order) { sum += weight(neg); }
        double mass = 0;
        int keep = 0;
        for (auto [neg, id] : order) {
            const auto p = weight(neg);
            if (p < floor) { break; }
            expected[j * n + id] = static_cast<float>(-neg);
            mass += p;
            ++keep;
            if (top < 1 && mass >= top * sum) { break; }
        }
        smallest = std::min(smallest, keep);
    }
    if (n == 262144 && temp == 1 && top == 1 && smallest <= 20) {
        throw std::runtime_error("fixture did not distinguish a top-20 cap");
    }
    auto dc = t::to_device(counts), dm = t::to_device(mask), dd = t::to_device(drafts);
    auto dx = t::to_device(values);
    ops::SamplingConfig cfg;
    cfg.temperature = temp;
    cfg.top_k = 0;
    cfg.top_p = top;
    cfg.min_p = floor;
    if (!ties) {
        cfg.mask = {static_cast<unsigned*>(dm.p), stride};
        cfg.token_counts = static_cast<int*>(dc.p);
        cfg.presence_penalty = 0.5F;
        cfg.frequency_penalty = 0.25F;
        cfg.reasoning_close = 7;
        cfg.reasoning_ends[0] = 4;
        cfg.reasoning_ends[1] = 11;
        cfg.reasoning_withheld = 18;
    }
    const auto bytes = std::max(ops::vocabulary_filter_workspace_bytes(n),
                                ops::sampling_workspace_capacity_bytes(n, 1, width));
    t::GuardedDeviceBuffer scratch(bytes);
    WorkspaceArena work(DeviceSpan{scratch.data(), bytes});
    Tensor x(dx.p, DType::FP32, {n, width});
    Tensor prefix(dd.p, DType::I32, {std::max(1, width - 1)});
    ops::vocabulary_filter(x, cfg, width > 1 ? &prefix : nullptr, work, nullptr);
    t::cuda_synchronize(nullptr);
    auto actual = t::from_device<float>(dx, values.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "filter n=%d column=%zu token=%zu actual=%g expected=%g\n",
                         n, i / n, i % n, actual[i], expected[i]);
            throw std::runtime_error("full vocabulary filter");
        }
    }
    if (work.used() || t::from_device<int>(dc, counts.size()) != counts) {
        throw std::runtime_error("filter changed counts or retained scratch");
    }
    // Draw on the complete retained support using the public sampler.
    if (ties && n == 262144) {
        std::vector<ops::SamplingConfig> config(width);
        std::vector<int> pos(width);
        std::iota(pos.begin(), pos.end(), 73);
        for (auto& row : config) { row.full_vocabulary = true; row.temperature = temp; row.seed = 417; row.top_k = 0; }
        auto defs = t::to_device(config), positions = t::to_device(pos);
        DeviceBuffer out(width * sizeof(int));
        Tensor p(positions.p, DType::I32, {width}), y(out.p, DType::I32, {width});
        ops::sample(x, y, n, static_cast<ops::SamplingConfig*>(defs.p), p, ops::kSamplePurposeDecode, work, nullptr, true);
        t::cuda_synchronize(nullptr);
        auto result = t::from_device<int>(out, width);
        int tail = 0;
        for (int j = 0; j < width; ++j) {
            const int token = result[j];
            if (token < 0 || token >= n || !std::isfinite(expected[j * n + token])) {
                throw std::runtime_error("sample escaped nucleus");
            }
            tail += token >= 20;
        }
        if (smallest > 1024 && !tail) { throw std::runtime_error("whole-vocabulary sampling silently capped"); }
    }
    if (scratch.verify_guards("vocabulary filter")) { throw std::runtime_error("filter overrun"); }
    if (width > 1) {
        bool rejected = false;
        try { ops::vocabulary_filter(x, cfg, nullptr, work, nullptr); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("accepted missing history"); }
    }
    std::printf("PASS filter n=%d width=%d T=%g p=%g min=%g support>=%d peak=%zu bytes\n",
                n, width, temp, top, floor, smallest, work.peak_used());
}

void nonfinite() {
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    // Every candidate must stay non-finite on failed columns so
    // raw acceptance can check even sample()'s safe token 0.
    for (float top : {1.0F, 0.9F}) {
        auto x = t::to_device(std::vector<float>{9, inf, nan, -inf, nan, -inf, -inf, nan});
        auto d = t::to_device(std::vector<int>{1});
        Tensor logits(x.p, DType::FP32, {4, 2}), drafts(d.p, DType::I32, {1});
        ops::SamplingConfig cfg;
        cfg.top_k = 0;
        cfg.temperature = 0.9F;
        cfg.top_p = top;
        DeviceBuffer buffer(ops::vocabulary_filter_workspace_bytes(4));
        WorkspaceArena work(DeviceSpan{buffer.p, buffer.bytes});
        ops::vocabulary_filter(logits, cfg, &drafts, work, nullptr);
        t::cuda_synchronize(nullptr);
        for (float y : t::from_device<float>(x, 8)) {
            if (std::isfinite(y)) { throw std::runtime_error("lost nonfinite column"); }
        }
    }
}

} // namespace

INFERNIX_OP_TEST(vocabulary_filter) {
    if (t::cuda_unavailable()) { return 77; }
    nonfinite();
    run(31, 1, 1, 1, 0.005F);
    run(1025, 8, 0.75F, 0.91F, 0.025F);
    run(1025, 16, 0.75F, 0.91F, 0.025F); // Mistral 5 Nano's longest copy and the target's own column
    run(131072, 16, 0.8F, 1, 0.01F);
    run(131072, 9, 0.8F, 0.95F, 0);
    run(262144, 8, 1, 1, 0.005F);
    run(262144, 3, 0.6F, 0.98F, 0);
    run(262144, 8, 1, 1, 1, true);
    run(262144, 4, 1e-9F, 0.625F, 0, true);
    run(262144, 1, 1, 0, 0, true);
    return 0;
}
