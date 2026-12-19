#include "infernix/ops/vocabulary_rejection.h"

#include "core/device.h"
#include "infernix/ops/speculative_round.h"
#include "ops/kernel/sampling_device.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int threads = 256, per_thread = 4, tile = threads * per_thread;
constexpr int ranks = kSparseSpeculativeCandidates;

struct Partial {
    double outside;
    float peak;
    int infinity;
};

struct MaxIndex {
    __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__device__ double relative_mass(float value, float peak, double t) {
    return isfinite(value) ? exp((double(value) - peak) / t) : 0.0;
}

// Keep the unlisted mass separate. Subtracting candidate probabilities
// from a nearly saturated tile can erase a small residual entirely.
__global__ void summarize(const float* logits, const int* ids, int n, int k, double t, Partial* partials) {
    using Max = cub::BlockReduce<float, threads>;
    using Sum = cub::BlockReduce<double, threads, cub::BLOCK_REDUCE_RAKING>;
    __shared__ Max::TempStorage max_temp;
    __shared__ Sum::TempStorage sum_temp;
    __shared__ float peak, values[tile];
    const int j = blockIdx.y, b = blockIdx.x, lane = threadIdx.x;
    const int start = b * tile;
    float best = -CUDART_INF_F;
    int infinity = -1;
#pragma unroll
    for (int a = 0; a < per_thread; ++a) {
        const int r = a * threads + lane;
        const float v = start + r < n ? logits[j * n + start + r] : -CUDART_INF_F;
        if (v == CUDART_INF_F) { infinity = start + r; }
        best = fmaxf(best, v);
        values[r] = v;
    }
    const auto high = Max(max_temp).Reduce(best, Maximum{});
    if (!lane) { peak = high; }
    __syncthreads();
    if (j < k && lane < ranks) {
        const int pos = ids[j * ranks + lane] - start;
        if (pos >= 0 && pos < tile) { values[pos] = -CUDART_INF_F; }
    }
    __syncthreads();
    double subtotal = 0;
#pragma unroll
    for (int a = 0; a < per_thread; ++a) { subtotal += relative_mass(values[a * threads + lane], peak, t); }
    const auto mass = Sum(sum_temp).Sum(subtotal);
    // Only a column with a positive infinity needs to locate its sentinel.
    int invalid = -1;
    if (peak == CUDART_INF_F) {
        using Index = cub::BlockReduce<int, threads>;
        __shared__ Index::TempStorage slot;
        invalid = Index(slot).Reduce(infinity, MaxIndex{});
    }
    if (!lane) { partials[j * gridDim.x + b] = {mass, peak, invalid}; }
}

// Once the sparse support is known only the one crossing tile has
// to be read a second time. A single CTA owns each target column.
__global__ void draw(const float* logits, const int* drafts, const int* ids, const float* q,
                     int n, int k, double t, unsigned long long seed, int first,
                     const Partial* partials, int blocks, int* winners) {
    using Sum = cub::BlockReduce<double, threads, cub::BLOCK_REDUCE_RAKING>;
    using Max = cub::BlockReduce<float, threads>;
    using Scan = cub::BlockScan<double, threads>;
    __shared__ Max::TempStorage max_scratch;
    __shared__ Sum::TempStorage sum_scratch;
    __shared__ Scan::TempStorage scan_scratch;
    __shared__ float peak;
    __shared__ double weights[tile], listed[ranks], total, threshold;
    __shared__ int decision, chosen;
    const int j = blockIdx.x, lane = threadIdx.x, position = first + j;
    const bool bonus = j == k;
    logits += j * n;
    ids += j * ranks;
    q += j * ranks;
    const Partial part = lane < blocks ? partials[j * blocks + lane] : Partial{0, -CUDART_INF_F, -1};
    const float best = Max(max_scratch).Reduce(part.peak, Maximum{});
    if (!lane) { peak = best; chosen = tile; decision = 0; }
    __syncthreads();
    if (!isfinite(peak)) {
        if (part.infinity >= 0) { atomicMin(&chosen, lane); }
        __syncthreads();
        if (!lane) { winners[j] = chosen == tile ? 0 : partials[j * blocks + chosen].infinity; }
        return;
    }

    double mass = part.outside * relative_mass(part.peak, peak, t);
    double candidate = 0;
    if (!bonus && lane < ranks) {
        candidate = relative_mass(logits[ids[lane]], peak, t);
        listed[lane] = candidate;
    }
    const double sum = Sum(sum_scratch).Sum(mass + candidate);
    if (!lane) { total = sum; }
    __syncthreads();
    if (!bonus) {
        const int d = drafts[j];
        if (lane < ranks && ids[lane] == d && q[lane] > 0) {
            const double u = sampling_uniform(seed, position, kSamplePurposeSpeculativeAccept, 0);
            decision = u * (double(q[lane]) * total) < candidate ? 1 : -1;
        }
        __syncthreads();
        if (decision > 0) {
            if (!lane) { winners[j] = d; }
            return;
        }
        // A missed proposal carries no distribution for correction.
        if (lane < ranks && decision < 0) {
            listed[lane] = fmax(0.0, candidate - double(q[lane]) * total);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < ranks; ++r) {
            if (ids[r] / tile == lane) { mass += listed[r]; }
        }
    }

    double before, residual;
    Scan(scan_scratch).ExclusiveSum(mass, before, residual);
    const auto purpose = bonus ? kSamplePurposeSpeculativeBonus : kSamplePurposeSpeculativeCorrection;
    const double goal = double(sampling_uniform(seed, position, purpose, 0)) * residual;
    if (mass > 0 && before + mass > goal) { atomicMin(&chosen, lane); }
    __syncthreads();
    if (chosen == tile) {
        // A proposal law rounded above p at every supported ID can
        // leave a zero FP64 residual. Keep the finite target mode.
        int token = n;
        for (int id = lane; id < n; id += threads) {
            if (logits[id] == peak) { token = id; break; }
        }
        using Mode = cub::BlockReduce<int, threads>;
        __shared__ Mode::TempStorage indices;
        const int mode = Mode(indices).Reduce(-token, MaxIndex{});
        if (!lane) { winners[j] = -mode; }
        return;
    }
    const int start = chosen * tile;
    if (lane == chosen) { threshold = goal - before; }
#pragma unroll
    for (int a = 0; a < per_thread; ++a) {
        const int r = a * threads + lane;
        weights[r] = start + r < n ? relative_mass(logits[start + r], peak, t) : 0.0;
    }
    __syncthreads();
    if (!bonus && lane < ranks) {
        const int at = ids[lane] - start;
        if (at >= 0 && at < tile) { weights[at] = listed[lane]; }
    }
    __syncthreads();
    double local = 0;
#pragma unroll
    for (int a = 0; a < per_thread; ++a) { local += weights[per_thread * lane + a]; }
    if (!lane) { chosen = tile; }
    Scan(scan_scratch).ExclusiveSum(local, before);
    __syncthreads();
    if (local > 0 && before + local > threshold) {
        int last = -1;
        for (int a = 0; a < per_thread; ++a) {
            const int r = per_thread * lane + a;
            if (weights[r] > 0) {
                last = r;
                before += weights[r];
                if (before > threshold) { break; }
            }
        }
        atomicMin(&chosen, last);
    }
    __syncthreads();
    if (!lane) {
        if (chosen == tile) {
            int r = tile - 1;
            while (r && !weights[r]) { --r; }
            chosen = r;
        }
        winners[j] = start + chosen;
    }
}

} // namespace

std::size_t vocabulary_rejection_workspace_bytes(int tokens) {
    if (tokens < ranks || tokens > tile * threads) {
        throw std::invalid_argument("vocabulary rejection token count");
    }
    return sizeof(Partial) * ((tokens + tile - 1) / tile) * 8;
}

void vocabulary_rejection(const Tensor& logits, const Tensor& drafts, const Tensor& candidate_ids,
                          const Tensor& q, float temperature, std::uint64_t seed, int first_position,
                          Tensor& winners, WorkspaceArena& work, cudaStream_t stream) {
    const int n = logits.ne[0], width = logits.ne[1];
    const auto bytes = vocabulary_rejection_workspace_bytes(n);
    const auto valid = [](const Tensor& x, DType type, int rows, int cols) {
        return x.data && x.dtype == type && x.is_contiguous() && x.ne[0] == rows && x.ne[1] == cols &&
               x.numel() == rows * cols;
    };
    if (width < 2 || width > 8 || !(temperature > 0) || !std::isfinite(temperature) ||
        first_position < 0 || first_position > std::numeric_limits<int>::max() - (width - 1) ||
        !valid(logits, DType::FP32, n, width) || !valid(drafts, DType::I32, width - 1, 1) ||
        !valid(candidate_ids, DType::I32, ranks, width - 1) || !valid(q, DType::FP32, ranks, width - 1) ||
        !valid(winners, DType::I32, width, 1)) {
        throw std::invalid_argument("invalid vocabulary rejection operands");
    }
    auto scope = work.scope();
    auto* partials = static_cast<Partial*>(work.alloc_bytes(bytes).data);
    const int blocks = (n + tile - 1) / tile;
    const auto* x = static_cast<const float*>(logits.data);
    const auto* ids = static_cast<const int*>(candidate_ids.data);
    summarize<<<dim3(blocks, width), threads, 0, stream>>>(x, ids, n, width - 1, temperature, partials);
    CUDA_CHECK(cudaGetLastError());
    draw<<<width, threads, 0, stream>>>(x, static_cast<const int*>(drafts.data), ids,
                                       static_cast<const float*>(q.data), n, width - 1, temperature,
                                       seed, first_position, partials, blocks, static_cast<int*>(winners.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
