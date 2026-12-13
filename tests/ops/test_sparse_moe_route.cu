// The resident sparse-MoE router's top-8 (sparse_moe_select_top8_warp, ops/sparse_moe/sparse_moe_route.cuh) against
// an exact oracle: the logits rounded once to BF16, a NaN ranked as -inf, ties to the lower id (the offloaded router's
// rule, offloaded_sparse_moe/cuda/moe_layer.cu). Candidates CU-09 (2026-12-13): NaN compared as never better, so the
// insertion sort and the merges dropped a finite expert of the top eight in 30 of 256 one-NaN columns.
//
// Cases (one warp a column, 256 experts and the shared expert's score): finite columns (the control: set and order as
// before), equal values (ties to the lower id), one NaN at every position, eight NaNs, half NaN, a real -inf beside
// NaNs, every logit NaN. Each column's eight ids are valid, distinct and the oracle's in order; no NaN expert is
// selected while eight logits are above -inf (NaN ties with -inf by id, so past those the oracle may pick one); a
// column with a finite logit has finite weights summing to 1 (the -inf picks weigh 0).

#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/sparse_moe/sparse_moe_route.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace infernix::ops::detail;

constexpr int kE = kSparseMoeExperts; // 256
constexpr int kK = kSparseMoeTopK;    // 8

__global__ void select_kernel(const float* scores, int* ids, float* alpha, float* shared_scale) {
    __shared__ float selected[kK];
    const int c = static_cast<int>(blockIdx.x);
    sparse_moe_select_top8_warp(scores + c * (kE + 1), ids + c * kK, alpha + c * kK, shared_scale + c, selected);
}

float bf16_round(float v) {
    if (std::isnan(v)) { return v; }
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    u &= 0xFFFF0000U;
    float r = 0.0F;
    std::memcpy(&r, &u, 4);
    return r;
}

float rank_value(float v) {
    const float r = bf16_round(v);
    return std::isnan(r) ? -std::numeric_limits<float>::infinity() : r;
}

std::vector<int> oracle(const float* s) {
    std::vector<int> order(kE);
    for (int i = 0; i < kE; ++i) { order[static_cast<std::size_t>(i)] = i; }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float ka = rank_value(s[a]), kb = rank_value(s[b]);
        return ka > kb || (ka == kb && a < b);
    });
    order.resize(kK);
    return order;
}

struct Case {
    std::string family;
    std::vector<float> scores; // kE + 1 (the last: the shared expert's gate score)
};

} // namespace

INFERNIX_OP_TEST(sparse_moe_route) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::mt19937 rng(20261213);
    std::normal_distribution<float> normal(0.0F, 2.0F);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const auto finite = [&] {
        std::vector<float> s(kE + 1);
        for (float& v : s) { v = normal(rng); }
        return s;
    };
    std::vector<Case> cases;
    for (int t = 0; t < 64; ++t) { cases.push_back({"finite", finite()}); }
    for (int t = 0; t < 8; ++t) { // ties: sixteen experts share the best value, eight more the next
        std::vector<float> s = finite();
        for (int j = 0; j < 16; ++j) { s[static_cast<std::size_t>((t * 37 + j * 13) % kE)] = 9.0F; }
        cases.push_back({"ties", s});
    }
    for (int pos = 0; pos < kE; ++pos) {
        std::vector<float> s = finite();
        s[static_cast<std::size_t>(pos)] = nan;
        cases.push_back({"one NaN", s});
    }
    for (int t = 0; t < 64; ++t) {
        std::vector<float> s = finite();
        for (int j = 0; j < 8; ++j) { s[rng() % kE] = nan; }
        cases.push_back({"eight NaNs", s});
    }
    for (int t = 0; t < 64; ++t) {
        std::vector<float> s = finite();
        for (int i = 0; i < kE; i += 2) { s[static_cast<std::size_t>((i + t) % kE)] = nan; }
        cases.push_back({"half NaN", s});
    }
    for (int t = 0; t < 8; ++t) { // five finite logits, real -inf ones and NaNs: -inf and NaN tie by id
        std::vector<float> s(kE + 1, nan);
        for (int i = 0; i < kE; i += 3) { s[static_cast<std::size_t>(i)] = -inf; }
        for (int j = 0; j < 5; ++j) { s[static_cast<std::size_t>((t * 41 + j * 29 + 1) % kE)] = normal(rng); }
        cases.push_back({"-inf and NaN", s});
    }
    for (int t = 0; t < 4; ++t) { cases.push_back({"all NaN", std::vector<float>(kE + 1, nan)}); }

    const int n = static_cast<int>(cases.size());
    std::vector<float> host(static_cast<std::size_t>(n) * (kE + 1));
    for (int c = 0; c < n; ++c) {
        std::copy(cases[static_cast<std::size_t>(c)].scores.begin(), cases[static_cast<std::size_t>(c)].scores.end(),
                  host.begin() + static_cast<std::ptrdiff_t>(c) * (kE + 1));
    }
    float *scores = nullptr, *alpha = nullptr, *shared = nullptr;
    int* ids      = nullptr;
    if (cudaMalloc(&scores, host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ids, static_cast<std::size_t>(n) * kK * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&alpha, static_cast<std::size_t>(n) * kK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&shared, static_cast<std::size_t>(n) * sizeof(float)) != cudaSuccess) {
        std::cerr << "sparse_moe_route: allocation failed\n";
        return 1;
    }
    cudaMemcpy(scores, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
    select_kernel<<<n, 32>>>(scores, ids, alpha, shared);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::cerr << "sparse_moe_route: " << cudaGetErrorString(e) << '\n';
        return 1;
    }
    std::vector<int> got_ids(static_cast<std::size_t>(n) * kK);
    std::vector<float> got_alpha(static_cast<std::size_t>(n) * kK);
    cudaMemcpy(got_ids.data(), ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_alpha.data(), alpha, got_alpha.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(scores);
    cudaFree(ids);
    cudaFree(alpha);
    cudaFree(shared);

    int failures = 0;
    int reported = 0;
    std::vector<std::pair<std::string, int>> per_family;
    for (int c = 0; c < n; ++c) {
        const Case& kase = cases[static_cast<std::size_t>(c)];
        const int* got   = &got_ids[static_cast<std::size_t>(c) * kK];
        const float* w   = &got_alpha[static_cast<std::size_t>(c) * kK];
        const std::vector<int> want = oracle(kase.scores.data());
        int above = 0, finite_count = 0; // above: logits greater than -inf (finite or +inf)
        for (int i = 0; i < kE; ++i) {
            const float v = bf16_round(kase.scores[static_cast<std::size_t>(i)]);
            above += v > -std::numeric_limits<float>::infinity();
            finite_count += std::isfinite(v);
        }
        bool ok = std::equal(want.begin(), want.end(), got);
        std::set<int> distinct;
        for (int k = 0; k < kK; ++k) {
            ok = ok && got[k] >= 0 && got[k] < kE;
            distinct.insert(got[k]);
            if (above >= kK && got[k] >= 0 && got[k] < kE && std::isnan(kase.scores[static_cast<std::size_t>(got[k])])) {
                ok = false; // a NaN expert while eight logits are above -inf
            }
        }
        ok = ok && static_cast<int>(distinct.size()) == kK;
        if (finite_count > 0) {
            double sum = 0.0;
            for (int k = 0; k < kK; ++k) {
                ok = ok && std::isfinite(w[k]);
                sum += w[k];
            }
            ok = ok && std::abs(sum - 1.0) < 1e-5;
        }
        auto family = std::find_if(per_family.begin(), per_family.end(), [&](const auto& p) { return p.first == kase.family; });
        if (family == per_family.end()) {
            per_family.push_back({kase.family, 0});
            family = per_family.end() - 1;
        }
        if (!ok) {
            ++failures;
            ++family->second;
            if (reported++ < 6) {
                std::cerr << "sparse_moe_route " << kase.family << " column " << c << ": got";
                for (int k = 0; k < kK; ++k) { std::cerr << ' ' << got[k]; }
                std::cerr << " | oracle";
                for (int k = 0; k < kK; ++k) { std::cerr << ' ' << want[static_cast<std::size_t>(k)]; }
                std::cerr << '\n';
            }
        }
    }
    for (const auto& [name, wrong] : per_family) {
        std::cout << "  " << name << ": " << (wrong == 0 ? "every column the oracle's top eight in order" : "FAILED")
                  << (wrong == 0 ? "" : " (" + std::to_string(wrong) + " columns)") << '\n';
    }
    return failures == 0 ? 0 : 1;
}
