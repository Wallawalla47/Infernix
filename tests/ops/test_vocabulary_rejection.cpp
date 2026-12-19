// Compare every decision against a dense FP64 CPU law over the
// represented filtered FP32 scores and normalized sparse q.
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "infernix/ops/vocabulary_rejection.h"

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
using U64 = std::uint64_t;

U64 mix(U64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double uniform(U64 seed, int position, int purpose) {
    const auto counter = mix(seed ^ (U64(position) * 0xd1b54a32d192ed03ULL));
    return (mix(counter ^ (U64(purpose) << 21)) >> 40) / 16777216.0;
}

constexpr float inf = std::numeric_limits<float>::infinity();

int oracle(const float* x, int n, int draft, const int* ids, const float* q,
           double temp, U64 seed, int pos) {
    const int best = static_cast<int>(std::max_element(x, x + n) - x);
    if (!std::isfinite(x[best])) { return best; }
    std::vector<double> p(n), proposal(n);
    for (int i = 0; i < n; ++i) { p[i] = std::exp((double(x[i]) - x[best]) / temp); }
    const double sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (auto& v : p) { v /= sum; }
    const bool bonus = draft < 0;
    if (!bonus) {
        for (int r = 0; r < 16; ++r) { proposal[ids[r]] = q[r]; }
        if (proposal[draft] > 0) {
            if (uniform(seed, pos, ops::kSamplePurposeSpeculativeAccept) < p[draft] / proposal[draft]) {
                return draft;
            }
            for (int i = 0; i < n; ++i) { p[i] = std::max(0., p[i] - proposal[i]); }
        }
    }
    const int purpose = bonus ? ops::kSamplePurposeSpeculativeBonus : ops::kSamplePurposeSpeculativeCorrection;
    const double goal = uniform(seed, pos, purpose) * std::accumulate(p.begin(), p.end(), 0.0);
    double cdf = 0;
    for (int i = 0; i < n; ++i) {
        cdf += p[i];
        if (cdf > goal) { return i; }
    }
    return best;
}

void run(int n, int k, float temperature, int iterations) {
    const int width = k + 1;
    std::vector<float> logits(width * n, -inf), q(16 * k);
    std::vector<int> ids(16 * k), drafts(k);
    for (int j = 0; j < k; ++j) {
        auto* x = logits.data() + j * n;
        auto* rows = ids.data() + j * 16;
        auto* prob = q.data() + j * 16;
        for (int r = 0; r < 16; ++r) { rows[r] = (n - 1 - r * 7 + j * 3 + n) % n; }
        drafts[j] = rows[0];
        prob[0] = .75F;
        prob[1] = .25F;
        switch (j) {
        case 0: // Rejection leaves residual both on and off the shortlist.
            for (int id = 3; id < n; id += 23) { x[id] = .125F * ((id % 23 + id / 23) % 9) - 9; }
            x[rows[0]] = 0;
            x[rows[1]] = 1;
            x[n / 2] = 1;
            break;
        case 1: // Equal distributions must never reject.
            prob[0] = prob[1] = .5F;
            x[rows[0]] = x[rows[1]] = 3;
            break;
        case 2: // Every candidate removed by the target mask.
            x[n / 2] = 7;
            break;
        case 3: // No proposal mass: sample p directly.
            prob[0] = prob[1] = 0;
            x[rows[0]] = x[n / 2] = 8;
            break;
        case 4: // The head rounds to one in FP32 while the tail
                // stays drawable. Only the off-list residual survives.
            prob[0] = 1;
            prob[1] = 0x1p-25F;
            x[rows[0]] = 10;
            x[n / 2] = -35;
            drafts[j] = rows[1];
            break;
        case 5: // A later fault must still select a nonfinite logit.
            x[0] = 0;
            x[n - 1] = inf;
            break;
        default: break; // All masked.
        }
    }
    for (int id = 0; id < n; ++id) { logits[k * n + id] = ((id * 31) % 17) * .125F; }

    auto dx = t::to_device(logits), dd = t::to_device(drafts), di = t::to_device(ids), dq = t::to_device(q);
    DeviceBuffer output(width * sizeof(int));
    Tensor x(dx.p, DType::FP32, {n, width}), d(dd.p, DType::I32, {k});
    Tensor candidates(di.p, DType::I32, {16, k}), probabilities(dq.p, DType::FP32, {16, k});
    Tensor y(output.p, DType::I32, {width});
    const auto bytes = ops::vocabulary_rejection_workspace_bytes(n);
    t::GuardedDeviceBuffer scratch(bytes);
    WorkspaceArena work(DeviceSpan{scratch.data(), bytes});
    int accept = 0, reject = 0, outside = 0;
    for (int trial = 0; trial < iterations; ++trial) {
        const U64 seed = 123456789123ULL + trial;
        const int position = 1022 + trial;
        ops::vocabulary_rejection(x, d, candidates, probabilities, temperature, seed, position, y, work, nullptr);
        t::cuda_synchronize(nullptr);
        const auto actual = t::from_device<int>(output, width);
        for (int j = 0; j < width; ++j) {
            const int expected = oracle(logits.data() + j * n, n, j == k ? -1 : drafts[j],
                                        ids.data() + 16 * j, q.data() + 16 * j, temperature, seed, position + j);
            if (actual[j] != expected) {
                std::fprintf(stderr, "n=%d k=%d trial=%d column=%d actual=%d expected=%d\n",
                             n, k, trial, j, actual[j], expected);
                throw std::runtime_error("full target rejection mismatch");
            }
        }
        if (actual[0] == drafts[0]) { ++accept; } else { ++reject; }
        if (std::find(ids.begin(), ids.begin() + 16, actual[0]) == ids.begin() + 16) { ++outside; }
    }
    if (n == 1025 && !(accept && reject && outside)) { throw std::runtime_error("vacuous rejection trial"); }
    if (work.used() || scratch.verify_guards("rejection") || t::from_device<int>(di, ids.size()) != ids ||
        t::from_device<int>(dd, drafts.size()) != drafts || t::from_device<float>(dq, q.size()) != q ||
        t::from_device<float>(dx, logits.size()) != logits) {
        throw std::runtime_error("rejection scratch or operand mutation");
    }
    bool refused = false;
    try { ops::vocabulary_rejection(x, d, candidates, probabilities, 0, 1, 1, y, work, nullptr); }
    catch (const std::invalid_argument&) { refused = true; }
    if (!refused) { throw std::runtime_error("zero temperature accepted"); }
    std::printf("rejection n=%d k=%d first accepted=%d rejected=%d off-list=%d\n", n, k, accept, reject, outside);
}

} // namespace

INFERNIX_OP_TEST(vocabulary_rejection) {
    if (t::cuda_unavailable()) { return 77; }
    run(1025, 7, 1, 1024);
    run(262144, 1, 1, 24);
    run(262144, 3, .8F, 24);
    run(262144, 7, 1e-9F, 8);
    return 0;
}
