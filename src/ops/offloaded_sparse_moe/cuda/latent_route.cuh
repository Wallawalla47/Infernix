#pragma once

// Mistral 5's expert choice for short calls, on blocks of eight warps: the narrow route kernel (latent.cu) and the block that
// plans a call in latent_front.cuh. A column's ten experts are the largest sigmoid(logit) + bias, ties to the lower id.
//
// The one-warp route computes 16 sigmoids in turn and compares 16 keys ten times: 11 us of every expert layer of a one-column
// round and 20 beside the other stream's projection, all of it on the experts' path (RTX 5090 timeline of 2026-12-20). Here
// each of eight warps orders the first ten of its 64 experts, then one warp the first ten of those 80. Keys, ties and the
// order of the sum are the other kernel's, so are the bits.

#include "ops/common/canonical_math.h"

#include <cuda_runtime.h>

namespace infernix::ops::latent_route {

constexpr int kThreads    = 256;
constexpr int kWarps      = kThreads / 32;
constexpr int kExperts    = 512;
constexpr int kTop        = 10;
constexpr int kCandidates = kWarps * kTop;
static_assert(kExperts == 2 * kThreads, "a thread holds two experts of a column");

// Positive ordered keys, with zero reserved for experts already selected.
// Signed zeros tie. Non-finite columns still yield distinct, valid IDs.
__device__ __forceinline__ unsigned rank_key(float x) {
    if (isnan(x)) { return 0x007fffffU; }
    const unsigned bits = x == 0.0F ? 0U : __float_as_uint(x);
    return bits >> 31 ? ~bits : bits ^ 0x80000000U;
}

// One column's candidates in shared memory: ten a warp, best first.
struct Candidates {
    unsigned key[kCandidates];
    float probability[kCandidates];
    int expert[kCandidates];
};

// The first ten of each warp's 64 experts in the columns c < n. Thread t holds experts t (index 0) and t + kThreads (1) of
// every column; its keys are used up. Columns take each step together, so one's reductions hide behind another's.
template <int Columns>
__device__ __forceinline__ void first_ten(const float (&prob)[Columns][2], unsigned (&key)[Columns][2], int n,
                                          Candidates (&out)[Columns]) {
    const unsigned t = threadIdx.x;
    const int warp   = static_cast<int>(t) / 32;
#pragma unroll 1
    for (int r = 0; r < kTop; ++r) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (c >= n) { continue; }
            const bool second   = key[c][1] > key[c][0];
            const unsigned best = second ? key[c][1] : key[c][0];
            const unsigned id   = t + (second ? kThreads : 0);
            const unsigned top  = __reduce_max_sync(0xFFFFFFFFU, best);
            const unsigned won  = __reduce_min_sync(0xFFFFFFFFU, best == top ? id : static_cast<unsigned>(kExperts));
            if (id == won && best == top) {
                const int at           = warp * kTop + r;
                out[c].key[at]         = top;
                out[c].probability[at] = second ? prob[c][1] : prob[c][0];
                out[c].expert[at]      = static_cast<int>(id);
                (second ? key[c][1] : key[c][0]) = 0U;
            }
        }
    }
}

// The first ten of a column's candidates by one warp: lane r < 10 gets the r-th expert and its probability, every lane the
// probabilities' sum in that order.
__device__ __forceinline__ void merge(const Candidates& in, int& expert, float& selected, float& sum) {
    constexpr int kHeld = (kCandidates + 31) / 32;
    const int lane      = static_cast<int>(threadIdx.x) % 32;
    unsigned key[kHeld];
    int id[kHeld];
    float prob[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int at = lane + 32 * j;
        key[j]       = at < kCandidates ? in.key[at] : 0U;
        id[j]        = at < kCandidates ? in.expert[at] : kExperts;
        prob[j]      = at < kCandidates ? in.probability[at] : 0.0F;
    }
    sum      = 0;
    selected = 0;
    expert   = 0;
#pragma unroll 1
    for (int r = 0; r < kTop; ++r) {
        unsigned best = key[0];
        int own       = id[0];
#pragma unroll
        for (int j = 1; j < kHeld; ++j) {
            const bool over = key[j] > best || (key[j] == best && id[j] < own);
            best            = over ? key[j] : best;
            own             = over ? id[j] : own;
        }
        const unsigned top = __reduce_max_sync(0xFFFFFFFFU, best);
        const int won = static_cast<int>(__reduce_min_sync(0xFFFFFFFFU, best == top ? static_cast<unsigned>(own) : static_cast<unsigned>(kExperts)));
        const bool mine = best == top && own == won;
        float value     = 0;
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (mine && id[j] == won) {
                value  = prob[j];
                key[j] = 0U;
            }
        }
        value = __shfl_sync(0xFFFFFFFFU, value, __ffs(static_cast<int>(__ballot_sync(0xFFFFFFFFU, mine))) - 1);
        sum   = canon::add_rn(sum, value);
        if (lane == r) {
            expert   = won;
            selected = value;
        }
    }
}

} // namespace infernix::ops::latent_route
