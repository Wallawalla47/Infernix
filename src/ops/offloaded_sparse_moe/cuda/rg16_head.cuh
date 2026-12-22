#pragma once

// What the two forms of Muse Glimmer 1.5's output head share (include/infernix/ops/rg16_linear.h): the epilogue of a CTA's logits and
// the winners over the CTAs. The exact sums are rg16_linear.cu's, the 4-bit terms rg16_head_terms.cu's.

#include "infernix/ops/rg16_linear.h"

#include "ops/common/softcap.cuh"
#include "ops/kernel/sampling_device.cuh"

namespace infernix::ops::detail {

struct Rg16HeadArgs {
    HeadCap cap;
    const HeadColumn* columns; // [n]
    unsigned long long* best;  // [CTAs][n]
};

// The order key of token `id`'s logit among its column's candidates; 0: out of play.
__device__ __forceinline__ unsigned long long rg16_head_key(const HeadColumn& asked, float logit, int id) {
    const bool out_of_play = id == asked.excluded[0] || id == asked.excluded[1] || id == asked.excluded[2] || id == asked.excluded[3];
    return out_of_play ? 0ULL : sampling_greedy_key(sampling_sort_key(logit, id));
}

// Each column's winner over the CTAs' (HeadWinner), a CTA a column.
inline constexpr int kRg16WinnerThreads = 256;
template <int Threads = kRg16WinnerThreads>
__global__ void __launch_bounds__(Threads) rg16_winner_kernel(const unsigned long long* best, int ctas, int n, HeadWinner* winners) {
    __shared__ unsigned long long warps[Threads / 32];
    const int column = static_cast<int>(blockIdx.x);
    unsigned long long key = 0ULL;
    for (int cta = static_cast<int>(threadIdx.x); cta < ctas; cta += Threads) { key = max(key, best[static_cast<std::size_t>(cta) * n + column]); }
    key = sampling_block_max_key(key, warps);
    if (threadIdx.x == 0) { winners[column] = {key == 0ULL ? 0.F : sampling_key_float(key), key == 0ULL ? -1 : sampling_key_index(key)}; }
}

} // namespace infernix::ops::detail
