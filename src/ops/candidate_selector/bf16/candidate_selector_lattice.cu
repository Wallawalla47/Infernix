// Implements candidate_selector_lattice (include/infernix/ops/candidate_selector.h).
//
// A CTA a step and row. Every warp owns one candidate and sums its edges after the 16 predecessors in turn, over shared copies of both
// codebooks' rows, in candidate_selector_path's order of additions, so an edge has the bits the path walk gives it. Then a warp a
// predecessor turns the 16 edges into its law.

#include "core/device.h"
#include "core/pdl.cuh"
#include "infernix/ops/candidate_selector.h"
#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

namespace infernix::ops::detail {
namespace {

constexpr int kCandidates = 16, kRank = 256, kThreads = 512, kChunks = kRank / 8; // a chunk: 16 bytes of a row

struct LatticeArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* hidden;
    const std::int32_t* anchors;
    const __nv_bfloat16* predecessor;
    const __nv_bfloat16* successor;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    float* law;
    int steps;
};

struct alignas(16) LatticeShared {
    __nv_bfloat16 successors[kCandidates * kRank], predecessors[kCandidates * kRank], hidden[kRank];
    float edges[kCandidates][kCandidates]; // [predecessor][candidate]
};

// The law of one predecessor's row (a warp-wide call; lanes past the candidates get 0).
__device__ __forceinline__ float lattice_law(float edge, const SamplingConfig& c, int token, int position) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const bool candidate = lane < kCandidates;
    if (!candidate) { edge = -CUDART_INF_F; }
    bool drawn = candidate;
    float score = edge;
    if (c.temperature > 0.0F) {
        // The target draws from the support of its own logits: the edges' over the sixteen stands for it.
        const float best   = warp_max(edge);
        const float weight = candidate ? __expf((edge - best) / c.temperature) : 0.0F;
        const float total  = warp_sum(weight);
        float before = 0.0F; // the mass of the better candidates, and their number
        int better   = 0;
#pragma unroll
        for (int other = 0; other < kCandidates; ++other) {
            const float e = __shfl_sync(kFullWarpMask, edge, other), w = __shfl_sync(kFullWarpMask, weight, other);
            if (e > edge || (e == edge && other < lane)) { before += w, ++better; }
        }
        drawn = candidate && (better == 0 || ((c.top_k <= 0 || better < c.top_k) && (c.top_p >= 1.0F || before < c.top_p * total) &&
                                              (c.min_p <= 0.0F || weight >= c.min_p)));
        score = candidate ? edge + c.temperature * sampling_full_noise(c.seed, position, token) : -CUDART_INF_F;
    }
    if (!drawn) { score = -CUDART_INF_F; }
    const float most  = warp_max(score);
    const float power = drawn ? __expf(score - most) : 0.0F;
    return power / warp_sum(power);
}

__global__ void __launch_bounds__(kThreads, 2) selector_lattice_law_kernel(LatticeArgs a) {
    pdl::enter();
    __shared__ LatticeShared shared;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int column = static_cast<int>(blockIdx.x), step = column % a.steps, row = column / a.steps;
    const int rows   = step == 0 ? 1 : kCandidates; // the predecessors
    int token = lane == 0 ? a.ids[column * kCandidates + warp] : 0;
    int prior = lane != 0 ? 0 : step == 0 ? a.anchors[row] : a.ids[(column - 1) * kCandidates + warp];
    token     = __shfl_sync(kFullWarpMask, token, 0);
    prior     = __shfl_sync(kFullWarpMask, prior, 0);
    static_assert(kChunks == 32);
    cp_async<16, Cache::cg>(&shared.successors[warp * kRank + lane * 8], a.successor + static_cast<std::int64_t>(token) * kRank + lane * 8);
    if (warp < rows) {
        cp_async<16, Cache::cg>(&shared.predecessors[warp * kRank + lane * 8], a.predecessor + static_cast<std::int64_t>(prior) * kRank + lane * 8);
    }
    if (tid < kChunks) { cp_async<16, Cache::cg>(&shared.hidden[tid * 8], a.hidden + static_cast<std::int64_t>(column) * kRank + tid * 8); }
    cp_commit();
    const float unary = a.unary[column * kCandidates + warp];
    cp_wait<0>();
    __syncthreads();
    float own[kRank / 32]; // the lane's terms of its candidate
    float state[kRank / 32];
#pragma unroll
    for (int i = 0; i < kRank / 32; ++i) {
        own[i]   = __bfloat162float(shared.successors[warp * kRank + lane + 32 * i]);
        state[i] = __bfloat162float(shared.hidden[lane + 32 * i]);
    }
#pragma unroll 1
    for (int p = 0; p < rows; ++p) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kRank / 32; ++i) {
            sum = fmaf(__bfloat162float(shared.predecessors[p * kRank + lane + 32 * i]) * state[i], own[i], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) { shared.edges[p][warp] = unary + sum; }
    }
    __syncthreads();
    const SamplingConfig config = a.configs[row];
    const int id    = lane < kCandidates ? a.ids[column * kCandidates + lane] : 0;
    const float law = lattice_law(warp < rows && lane < kCandidates ? shared.edges[warp][lane] : 0.0F, config, id, a.positions[row] + step + 1);
    if (lane < kCandidates) { a.law[(static_cast<std::int64_t>(column) * kCandidates + warp) * kCandidates + lane] = warp < rows ? law : 0.0F; }
}

} // namespace

void candidate_selector_lattice_launch(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& projected_hidden,
                                       const Tensor& anchors, const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                                       const Tensor& base_positions, const SamplingConfig* configs, Tensor& law, cudaStream_t stream) {
    const LatticeArgs args{static_cast<const std::int32_t*>(candidate_ids.data),
                           static_cast<const float*>(unary_scores.data),
                           static_cast<const __nv_bfloat16*>(projected_hidden.data),
                           static_cast<const std::int32_t*>(anchors.data),
                           static_cast<const __nv_bfloat16*>(predecessor_codebook.data),
                           static_cast<const __nv_bfloat16*>(successor_codebook.data),
                           static_cast<const std::int32_t*>(base_positions.data),
                           configs,
                           static_cast<float*>(law.data),
                           candidate_ids.ne[1]};
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(candidate_ids.ne[1] * candidate_ids.ne[2])), dim3(kThreads), 0, stream},
                                    selector_lattice_law_kernel, args));
}

} // namespace infernix::ops::detail
