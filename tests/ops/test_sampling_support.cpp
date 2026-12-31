// sampling_support against an FP64 sort: the support is the prefix of the (value, id) order that top_k, top_p and min_p
// keep, for any top_k. The Op's FP32 weights may move a top_p cut only where the cumulative weight meets the threshold
// within their rounding, and a min_p cut only where a weight meets min_p within it. Rows of a call are independent.

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling_support.h"
#include "ops/op_family.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::ops::SamplingConfig;

struct Case {
    std::string name;
    std::vector<float> logits;
    SamplingConfig cfg;
    std::vector<std::uint32_t> mask; // the row's own mask, or empty
    std::vector<std::int32_t> counts;
    std::size_t exact = 0;
};

struct Entry {
    float x;
    int id;
    double weight;
};

// The finite adjusted values in order, with their FP64 weights.
std::vector<Entry> ordered(const Case& c) {
    std::vector<Entry> out;
    for (int v = 0; v < static_cast<int>(c.logits.size()); ++v) {
        if (!c.mask.empty() && !(c.mask[v / 32] >> (v % 32) & 1U)) { continue; }
        if (c.cfg.reasoning_close >= 0 && (v == c.cfg.reasoning_ends[0] || v == c.cfg.reasoning_ends[1])) { continue; }
        float x = c.logits[v];
        const int count = c.counts.empty() ? 0 : c.counts[v];
        if (count > 0) { x -= c.cfg.presence_penalty; }
        if (c.cfg.frequency_penalty != 0.0F) { x -= c.cfg.frequency_penalty * static_cast<float>(count); }
        if (std::isfinite(x)) { out.push_back({x, v, 0.0}); }
    }
    std::ranges::sort(out, [](const Entry& a, const Entry& b) { return a.x != b.x ? a.x > b.x : a.id < b.id; });
    for (Entry& e : out) {
        e.weight = std::exp((static_cast<double>(e.x) - out.front().x) / static_cast<double>(c.cfg.temperature));
    }
    return out;
}

// The shortest and longest prefix the Op may keep.
std::pair<std::size_t, std::size_t> extent(const Case& c, const std::vector<Entry>& order) {
    constexpr double kTolerance = 2e-6;
    std::size_t n = order.size();
    if (c.cfg.top_k > 0) { n = std::min(n, static_cast<std::size_t>(c.cfg.top_k)); }
    double total = 0;
    for (std::size_t i = 0; i < n; ++i) { total += order[i].weight; }
    std::size_t shortest = n, longest = n;
    if (c.cfg.top_p < 1.0F) {
        const double wanted = static_cast<double>(c.cfg.top_p) * total;
        double sum = 0;
        bool near = false;
        for (std::size_t i = 0; i < n; ++i) {
            sum += order[i].weight;
            if (!near && sum >= wanted - kTolerance * total) { shortest = i + 1, near = true; }
            if (sum >= wanted + kTolerance * total) {
                longest = i + 1;
                break;
            }
        }
    }
    if (c.cfg.min_p > 0.0F) {
        std::size_t low = 1, high = 1;
        while (low < n && order[low].weight >= c.cfg.min_p * (1 + kTolerance)) { ++low; }
        while (high < n && order[high].weight >= c.cfg.min_p * (1 - kTolerance)) { ++high; }
        shortest = std::min(shortest, low), longest = std::min(longest, high);
    }
    return {shortest, longest};
}

bool run(std::vector<Case> cases, int domain) {
    const int rows = static_cast<int>(cases.size()), words = infernix::ops::sampling_support_words(domain);
    const int physical = domain + 24;
    std::vector<float> logits(static_cast<std::size_t>(physical) * rows, 1e9F); // rows past the domain never win
    std::vector<std::uint32_t> masks(static_cast<std::size_t>(words) * rows);
    std::vector<std::int32_t> counts(static_cast<std::size_t>(domain) * rows);
    std::vector<SamplingConfig> configs(rows);
    void *d_logits = nullptr, *d_masks = nullptr, *d_counts = nullptr, *d_configs = nullptr, *d_words = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, logits.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_masks, masks.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_counts, counts.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_configs, configs.size() * sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMalloc(&d_words, masks.size() * 4));
    for (int b = 0; b < rows; ++b) {
        Case& c = cases[b];
        std::ranges::copy(c.logits, logits.begin() + static_cast<std::ptrdiff_t>(b) * physical);
        std::ranges::copy(c.mask, masks.begin() + static_cast<std::ptrdiff_t>(b) * words);
        std::ranges::copy(c.counts, counts.begin() + static_cast<std::ptrdiff_t>(b) * domain);
        configs[b] = c.cfg;
        if (!c.mask.empty()) { configs[b].mask = {static_cast<std::uint32_t*>(d_masks) + static_cast<std::ptrdiff_t>(b) * words, 0}; }
        if (!c.counts.empty()) { configs[b].token_counts = static_cast<std::int32_t*>(d_counts) + static_cast<std::ptrdiff_t>(b) * domain; }
    }
    CUDA_CHECK(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_masks, masks.data(), masks.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_counts, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_configs, configs.data(), configs.size() * sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_words, 0xA5, masks.size() * 4));

    Tensor support(d_words, DType::I32, {words, rows});
    infernix::ops::sampling_support(Tensor(d_logits, DType::FP32, {physical, rows}), domain,
                                    static_cast<SamplingConfig*>(d_configs), support, nullptr);
    std::vector<std::uint32_t> got(masks.size());
    std::vector<SamplingConfig> after(rows);
    CUDA_CHECK(cudaMemcpy(got.data(), d_words, got.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(after.data(), d_configs, after.size() * sizeof(SamplingConfig), cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int b = 0; b < rows; ++b) {
        const Case& c             = cases[b];
        const std::uint32_t* kept = got.data() + static_cast<std::ptrdiff_t>(b) * words;
        const bool narrowed = c.cfg.temperature > 0 && (c.cfg.top_k > 0 || c.cfg.top_p < 1 || c.cfg.min_p > 0);
        const auto* own     = static_cast<std::uint32_t*>(d_words) + static_cast<std::ptrdiff_t>(b) * words;
        bool good = after[b].mask.words == (narrowed ? own : configs[b].mask.words);
        std::size_t length = 0, shortest = 0, longest = 0;
        if (!narrowed) {
            good = good && std::all_of(kept, kept + words, [](std::uint32_t w) { return w == 0xA5A5A5A5U; });
        } else {
            for (int w = 0; w < words; ++w) { length += static_cast<std::size_t>(std::popcount(kept[w])); }
            const auto order = ordered(c);
            if (!order.empty()) { std::tie(shortest, longest) = extent(c, order); }
            if (c.exact) { shortest = longest = c.exact; }
            good = good && length >= shortest && length <= longest;
            for (std::size_t i = 0; good && i < length; ++i) { good = kept[order[i].id / 32] >> (order[i].id % 32) & 1U; }
        }
        if (!good) {
            std::printf("FAILED %s (domain %d): %zu tokens kept, expected the first %zu-%zu\n", c.name.c_str(), domain, length,
                        shortest, longest);
            ok = false;
        }
    }
    for (void* p : {d_logits, d_masks, d_counts, d_configs, d_words}) { CUDA_CHECK(cudaFree(p)); }
    return ok;
}

std::vector<float> gaussian(int domain, float mean, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> normal(mean, sigma);
    std::vector<float> out(domain);
    for (float& x : out) { x = normal(rng); }
    return out;
}

} // namespace

INFERNIX_OP_TEST(sampling_support) {
    std::mt19937 rng(20261219);
    bool ok = true;
    for (const int n : {513, 1024, 202048}) {
        Case c;
        c.cfg.temperature = 1;
        c.cfg.top_k = 0;
        c.cfg.top_p = 0.5F;
        c.name = "adjacent normal logits";
        c.logits.assign(n, 1e-32F);
        std::fill_n(c.logits.begin() + n / 2, n - n / 2, std::nextafter(1e-32F, 1.0F));
        c.exact = (n + 1) / 2;
        Case rank = c;
        rank.cfg.top_k = 257;
        rank.cfg.top_p = 1;
        rank.exact = 257;
        ok &= run({c, rank}, n);
    }
    Case tail;
    tail.name = "half of 2^54 + 1";
    tail.cfg.temperature = 1;
    tail.cfg.top_k = 0;
    tail.cfg.top_p = 0.5F;
    tail.logits.assign(16385, 0.0F);
    tail.logits.back() = -40.0F * std::log(2.0F);
    tail.exact = 8193;
    ok &= run({tail}, 16385);
    for (const int domain : {202048, 5000, 31}) {
        struct Limits { int top_k; float top_p, min_p, temperature; };
        std::vector<Case> cases;
        const auto add = [&](const std::string& name, const std::vector<float>& logits, const Limits& l) -> Case& {
            Case c;
            c.logits          = logits;
            c.cfg.top_k       = l.top_k;
            c.cfg.top_p       = l.top_p;
            c.cfg.min_p       = l.min_p;
            c.cfg.temperature = l.temperature;
            c.name = name + " k " + std::to_string(l.top_k) + " p " + std::to_string(l.top_p) + " min_p " +
                     std::to_string(l.min_p) + " T " + std::to_string(l.temperature);
            return cases.emplace_back(std::move(c));
        };
        const Limits all[] = {{64, 0.95F, 0, 1},  {0, 0.95F, 0, 1},   {64, 1, 0, 1},       {1, 0.5F, 0, 1},    {300, 0.8F, 0.02F, 0.7F},
                              {0, 0.999F, 0, 5},  {0, 1, 0.05F, 1},   {0, 0, 0, 1},        {50000, 0.9F, 0, 1}, {1 << 30, 1, 0, 1},
                              {64, 0.95F, 0, 1e-6F}, {64, 0.95F, 0, 0}, {0, 1, 0, 1}};
        auto model = gaussian(domain, 0, 2.5F, rng); // a flat tail and a few likely tokens
        for (int i = 0; i < 12 && i < domain; ++i) { model[(i * 7919) % domain] = 14.0F - 0.9F * static_cast<float>(i); }
        auto quantized = gaussian(domain, 3, 1.5F, rng); // thousands of ties at every value
        for (float& x : quantized) { x = std::round(x * 4) / 4; }
        const std::vector<float> equal(domain, 2.5F);
        auto holes = model;
        for (int v = 0; v < domain; v += 5) {
            holes[v] = v % 3 == 0 ? std::numeric_limits<float>::quiet_NaN() : (v % 2 ? 1.0F : -1.0F) * std::numeric_limits<float>::infinity();
        }
        auto outlier = quantized; // equal bins of the whole range hold almost every token in one bin
        outlier[domain / 2] = -3.0e38F;
        for (const Limits& l : all) {
            add("model", model, l);
            add("quantized", quantized, l);
            add("equal", equal, l);
            add("non-finite values", holes, l);
            add("outlier", outlier, l);
            Case& limited = add("mask, penalties, reasoning", model, l);
            limited.mask.assign(infernix::ops::sampling_support_words(domain), 0x5DB6DB6DU);
            limited.counts.assign(domain, 0);
            for (int v = 0; v < domain; v += 3) { limited.counts[v] = v % 7; }
            limited.cfg.presence_penalty  = 0.5F;
            limited.cfg.frequency_penalty = 0.25F;
            limited.cfg.reasoning_close   = 3;
            limited.cfg.reasoning_ends[0] = 0;
            limited.cfg.reasoning_ends[1] = 2;
        }
        add("nothing finite", std::vector<float>(domain, std::numeric_limits<float>::quiet_NaN()), all[0]);
        const std::size_t count = cases.size();
        ok = run(std::move(cases), domain) && ok;
        std::printf("sampling_support: %zu rows over %d tokens\n", count, domain);
    }
    return ok ? 0 : 1;
}
