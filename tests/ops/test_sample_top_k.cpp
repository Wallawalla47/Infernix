// sample_top_k against an FP64 sort and draw on the host, and bit for bit against sampling_support with sample(), the route for
// any top_k. With an argument: the two routes' times.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sample_top_k.h"
#include "infernix/ops/sampling_support.h"
#include "ops/op_family.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using ops::SamplingConfig;

struct Case {
    std::string name;
    std::vector<float> logits;
    SamplingConfig cfg;
    std::vector<std::uint32_t> mask;
};

template <class T>
DeviceBuffer device(const std::vector<T>& host) {
    DeviceBuffer out(std::max<std::size_t>(host.size(), 1) * sizeof(T));
    CUDA_CHECK(cudaMemcpy(out.p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return out;
}

std::uint64_t splitmix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
// The noise of a token at a produced position, from its 32 random bits in FP64.
double noise(std::uint64_t seed, int position, int token) {
    std::uint64_t key = splitmix(seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) * 0xD1B54A32D192ED03ULL));
    key = splitmix(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeGumbel) << 21) ^
                   (static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)) * 0x2545F4914F6CDD1DULL));
    const double w = std::min((static_cast<double>(key >> 32) + 0.5) * 0x1p-32, 1.0 - 0x1p-24);
    return -std::log(-std::log1p(-w));
}

struct Entry {
    float x;
    int id;
    double weight;
};

// The token the definition gives, -1 where no value is finite, or -2 where FP32 rounding may decide it.
int expected(const Case& c, int produced) {
    const auto& cfg = c.cfg;
    std::vector<Entry> order;
    bool infinite = false;
    for (int v = 0; v < static_cast<int>(c.logits.size()); ++v) {
        if (!c.mask.empty() && !(c.mask[static_cast<std::size_t>(v / 32)] >> (v % 32) & 1U)) { continue; }
        if (cfg.reasoning_close >= 0 && (v == cfg.reasoning_ends[0] || v == cfg.reasoning_ends[1])) { continue; }
        const float x = c.logits[static_cast<std::size_t>(v)];
        infinite      = infinite || x == std::numeric_limits<float>::infinity();
        if (std::isfinite(x)) { order.push_back({x, v, 0}); }
    }
    const bool greedy = !(cfg.temperature > 0);
    if (order.empty() || (greedy && infinite)) { return -1; }
    std::ranges::sort(order, [](const Entry& a, const Entry& b) { return a.x != b.x ? a.x > b.x : a.id < b.id; });
    if (greedy) { return order.front().id; }
    order.resize(std::min(order.size(), static_cast<std::size_t>(cfg.top_k)));
    double total = 0;
    for (Entry& e : order) { total += e.weight = std::exp((static_cast<double>(e.x) - order.front().x) / static_cast<double>(cfg.temperature)); }
    std::size_t n = order.size();
    constexpr double kNear = 2e-6;
    if (cfg.top_p < 1) {
        const double wanted = std::max(0.0, static_cast<double>(cfg.top_p)) * total;
        double sum          = 0;
        for (std::size_t i = 0; i < order.size(); ++i) {
            sum += order[i].weight;
            if (std::abs(sum - wanted) < kNear * total && sum != total) { return -2; }
            if (sum >= wanted) {
                n = i + 1;
                break;
            }
        }
    }
    double best = -std::numeric_limits<double>::infinity(), second = best;
    int picked = -1;
    for (std::size_t i = 0; i < n; ++i) {
        const Entry& e = order[i];
        if (cfg.min_p > 0 && i != 0 && e.x != order.front().x) {
            if (std::abs(e.weight - cfg.min_p) < kNear) { return -2; }
            if (e.weight < cfg.min_p) { break; }
        }
        const double score = (static_cast<double>(e.x) - order.front().x) / static_cast<double>(cfg.temperature) + noise(cfg.seed, produced, e.id);
        if (score > best) {
            second = best, best = score, picked = e.id;
        } else {
            second = std::max(second, score);
        }
    }
    const double scale = std::max(1.0, std::abs(static_cast<double>(order.front().x) / static_cast<double>(cfg.temperature)));
    return best - second < 1e-5 * std::min(scale, 65536.0) ? -2 : picked;
}

struct Rows {
    int domain, physical, count;
    DeviceBuffer logits, masks, configs, positions, status, out, top_work, work, support;
    std::vector<SamplingConfig> host;

    Rows(const std::vector<Case>& cases, int domain_)
        : domain(domain_), physical(domain_ + 24), count(static_cast<int>(cases.size())),
          top_work(ops::sample_top_k_workspace_bytes(domain_, static_cast<int>(cases.size()))),
          work(ops::sampling_workspace_capacity_bytes(domain_, 1, static_cast<int>(cases.size())) + 4096) {
        const int words = ops::sampling_support_words(domain);
        std::vector<float> values(static_cast<std::size_t>(physical) * count, 1e9F); // rows past the domain never win
        std::vector<std::uint32_t> bits(static_cast<std::size_t>(words) * count);
        std::vector<std::int32_t> at;
        for (int b = 0; b < count; ++b) {
            std::ranges::copy(cases[b].logits, values.begin() + static_cast<std::ptrdiff_t>(b) * physical);
            std::ranges::copy(cases[b].mask, bits.begin() + static_cast<std::ptrdiff_t>(b) * words);
            at.push_back(500 + b);
        }
        logits = device(values), masks = device(bits), positions = device(at);
        status = device(std::vector<std::int32_t>(count)), out = device(std::vector<std::int32_t>(count));
        support = DeviceBuffer(bits.size() * 4);
        for (int b = 0; b < count; ++b) {
            SamplingConfig c   = cases[b].cfg;
            c.gumbel_max       = true;
            c.full_vocabulary  = c.temperature > 0;
            c.nonfinite        = static_cast<std::int32_t*>(status.p) + b;
            if (!cases[b].mask.empty()) { c.mask = {static_cast<std::uint32_t*>(masks.p) + static_cast<std::ptrdiff_t>(b) * words, 0}; }
            host.push_back(c);
        }
        configs = DeviceBuffer(host.size() * sizeof(SamplingConfig));
        reset();
    }
    void reset() {
        CUDA_CHECK(cudaMemcpy(configs.p, host.data(), configs.bytes, cudaMemcpyHostToDevice));
        status.fill(0);
    }
    void launch(bool top, cudaStream_t stream) {
        const Tensor values(logits.p, DType::FP32, {physical, count}), at(positions.p, DType::I32, {count});
        Tensor tokens(out.p, DType::I32, {count});
        auto* const own = static_cast<SamplingConfig*>(configs.p);
        if (top) {
            ops::sample_top_k(values, tokens, domain, own, at, ops::kSamplePurposeDecode, top_work.p, top_work.bytes, stream);
            return;
        }
        Tensor words(support.p, DType::I32, {ops::sampling_support_words(domain), count});
        ops::sampling_support(values, domain, own, words, stream);
        WorkspaceArena arena(DeviceSpan{work.p, work.bytes});
        ops::sample(values, tokens, domain, own, at, ops::kSamplePurposeDecode, arena, stream, true);
    }
    std::vector<std::int32_t> draw(bool top) { // the tokens, then the rows reported
        reset();
        launch(top, nullptr);
        std::vector<std::int32_t> got(static_cast<std::size_t>(2 * count));
        CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got.data() + count, status.p, status.bytes, cudaMemcpyDeviceToHost));
        return got;
    }
};

std::vector<float> gaussian(int domain, float mean, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> normal(mean, sigma);
    std::vector<float> out(static_cast<std::size_t>(domain));
    for (float& x : out) { x = normal(rng); }
    return out;
}

void time_routes(std::mt19937& rng) {
    for (const int columns : {1, 8, 16, 48, 128}) {
        std::vector<Case> cases;
        for (int c = 0; c < columns; ++c) {
            Case one{"model", gaussian(202048, 0, 2.5F, rng), {}, {}};
            for (int i = 0; i < 12; ++i) { one.logits[static_cast<std::size_t>(i * 7919)] = 14.0F - 0.9F * static_cast<float>(i); }
            one.cfg.temperature = 1, one.cfg.top_k = 64, one.cfg.top_p = 0.95F, one.cfg.seed = static_cast<unsigned long long>(c);
            cases.push_back(std::move(one));
        }
        Rows rows(cases, 202048);
        for (const bool top : {false, true, false, true}) {
            constexpr int kRuns = 200;
            for (int warm = 0; warm < 20; ++warm) { rows.launch(top, nullptr); }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto began = std::chrono::steady_clock::now();
            for (int run = 0; run < kRuns; ++run) { rows.launch(top, nullptr); }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::printf("%3d columns, %s: %.1f us\n", columns, top ? "sample_top_k           " : "sampling_support, sample",
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count() / kRuns);
        }
    }
}

} // namespace

INFERNIX_OP_TEST(sample_top_k) {
    std::mt19937 rng(20261220);
    if (argc > 1) {
        time_routes(rng);
        return 0;
    }
    bool ok = true;
    for (const int domain : {202048, 5000, 64, 31, 1}) {
        std::vector<Case> cases;
        struct Limits { int top_k; float top_p, min_p, temperature; };
        const Limits all[] = {{64, 0.95F, 0, 1}, {64, 1, 0, 1}, {1, 0.5F, 0, 1}, {20, 0.8F, 0.02F, 0.7F}, {63, 0.999F, 0, 5}, {64, 0, 0, 1},
                              {64, 0.95F, 0.05F, 1}, {64, 0.95F, 0, 1e-6F}, {64, 0.95F, 0, 0}, {40, 0.9F, 0, 30}};
        auto model = gaussian(domain, 0, 2.5F, rng);
        for (int i = 0; i < 12 && i < domain; ++i) { model[static_cast<std::size_t>((static_cast<long long>(i) * 7919) % domain)] = 14.0F - 0.9F * static_cast<float>(i); }
        auto quantized = gaussian(domain, 3, 1.5F, rng); // ties across groups and at rank 64
        for (float& x : quantized) { x = std::round(x * 4) / 4; }
        const std::vector<float> equal(static_cast<std::size_t>(domain), 2.5F);
        auto run = gaussian(domain, 0, 1, rng); // the best 80 tokens lie together
        for (int i = 0; i < 80 && i < domain; ++i) { run[static_cast<std::size_t>((domain / 3 + i) % domain)] = 9.0F + 0.01F * static_cast<float>(i % 37); }
        auto holes = model;
        for (int v = 0; v < domain; v += 5) { holes[static_cast<std::size_t>(v)] = v % 3 == 0 ? std::numeric_limits<float>::quiet_NaN() : -std::numeric_limits<float>::infinity(); }
        auto infinite = model;
        infinite[static_cast<std::size_t>(domain / 2)] = std::numeric_limits<float>::infinity();
        for (int seed = 0; seed < 6; ++seed) {
            for (const Limits& l : all) {
                const auto add = [&](const char* name, const std::vector<float>& logits) -> Case& {
                    Case c{std::string(name) + " k " + std::to_string(l.top_k) + " p " + std::to_string(l.top_p) + " min_p " + std::to_string(l.min_p) + " T " +
                               std::to_string(l.temperature), logits, {}, {}};
                    c.cfg.top_k = l.top_k, c.cfg.top_p = l.top_p, c.cfg.min_p = l.min_p, c.cfg.temperature = l.temperature;
                    c.cfg.seed  = 1000ULL * static_cast<unsigned long long>(seed) + cases.size();
                    return cases.emplace_back(std::move(c));
                };
                add("model", model), add("quantized", quantized), add("equal", equal), add("together", run);
                add("holes", holes), add("an infinity", infinite);
                add("nothing finite", std::vector<float>(static_cast<std::size_t>(domain), std::numeric_limits<float>::quiet_NaN()));
                Case& limited = add("mask and reasoning", model);
                limited.mask.assign(static_cast<std::size_t>(ops::sampling_support_words(domain)), 0x5DB6DB6DU);
                limited.cfg.reasoning_close = 3, limited.cfg.reasoning_ends[0] = 0, limited.cfg.reasoning_ends[1] = 2;
                Case& few = add("a mask of three tokens", model);
                few.mask.assign(static_cast<std::size_t>(ops::sampling_support_words(domain)), 0U);
                for (const int v : {0, domain / 2, domain - 1}) { few.mask[static_cast<std::size_t>(v / 32)] |= 1U << (v % 32); }
            }
        }
        std::size_t judged = 0, wrong = 0;
        constexpr std::size_t kBatch = 96;
        for (std::size_t from = 0; from < cases.size(); from += kBatch) {
            const std::vector<Case> part(cases.begin() + static_cast<std::ptrdiff_t>(from), cases.begin() + static_cast<std::ptrdiff_t>(std::min(cases.size(), from + kBatch)));
            Rows rows(part, domain);
            const auto got = rows.draw(true), general = rows.draw(false);
            const auto n   = part.size();
            for (std::size_t b = 0; b < n; ++b) {
                const int want = expected(part[b], 500 + static_cast<int>(b) + 1); // a decode round's column produces the next position
                judged += want != -2 ? 1U : 0U;
                const bool right = want == -2 || (want == -1 ? got[n + b] != 0 : got[n + b] == 0 && got[b] == want);
                if (!right || got[b] != general[b] || got[n + b] != general[n + b]) {
                    ++wrong;
                    if (wrong < 20) {
                        std::printf("FAILED %s (domain %d): token %d (reported %d), the definition's %d, the general route's %d (%d)\n", part[b].name.c_str(), domain,
                                    got[b], got[n + b], want, general[b], general[n + b]);
                    }
                }
            }
        }
        std::printf("sample_top_k: %zu rows over %d tokens, %zu judged by the host, %zu wrong\n", cases.size(), domain, judged, wrong);
        ok = ok && wrong == 0 && judged * 2 > cases.size();
    }
    return ok ? 0 : 1;
}
