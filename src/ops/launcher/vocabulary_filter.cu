#include "infernix/ops/vocabulary_filter.h"

#include "core/device.h"
#include "ops/kernel/sampling_device.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::ops {
namespace {

using Key = std::uint64_t;
constexpr int kThreads = 256;
constexpr int kTile = 4 * kThreads;
constexpr int kMaxTokens = kTile * kThreads;
constexpr int kColumns = 16;

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template<bool Sort>
__global__ void prepare(float* logits, int n, SamplingConfig cfg, const int* drafts, int first,
                        float* maxima, Key* keys) {
    const int column = first + blockIdx.y;
    const int start = blockIdx.x * kTile + threadIdx.x;
    float best = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int id = start + j * kThreads;
        if (id >= n) { break; }
        float& x = logits[column * n + id];
        const auto y = sampling_adjusted_logit(x, id, cfg, drafts, column);
        x = isnan(y) ? -CUDART_INF_F : y;
        if constexpr (Sort) { keys[id] = score_id_order_key(x, id); }
        else { best = fmaxf(best, x); }
    }
    if constexpr (!Sort) {
        using Reduce = cub::BlockReduce<float, kThreads>;
        __shared__ typename Reduce::TempStorage temp;
        const auto m = Reduce(temp).Reduce(best, Maximum{});
        if (!threadIdx.x) { maxima[column * gridDim.x + blockIdx.x] = m; }
    }
}

// Compare the FP32 logit with the ceiling of the threshold. Work in
// FP64 to preserve close competitors and avoid taking 1/T at tiny T.
__device__ float minimum(float best, float t, float min_p) {
    if (!isfinite(best)) { return best; }
    if (!(min_p > 0)) { return -CUDART_INF_F; }
    return __double2float_ru(double(best) + double(t) * log(double(min_p)));
}

__global__ void min_filter(float* logits, int n, const float* maxima, float t, float min_p) {
    const int i = threadIdx.x;
    const int column = blockIdx.y;
    using Reduce = cub::BlockReduce<float, kThreads>;
    __shared__ typename Reduce::TempStorage temp;
    __shared__ float cutoff;
    const auto value = i < gridDim.x ? maxima[column * gridDim.x + i] : -CUDART_INF_F;
    const auto m = Reduce(temp).Reduce(value, Maximum{});
    if (!i) { cutoff = minimum(m, t, min_p); }
    __syncthreads();
    for (int id = blockIdx.x * kTile + i; id < n && id < (blockIdx.x + 1) * kTile; id += kThreads) {
        auto& v = logits[column * n + id];
        if (v < cutoff) { v = -CUDART_INF_F; }
    }
}

__device__ double weight(const Key* sorted, int id, int n, double best, float t) {
    if (id >= n) { return 0; }
    const auto x = score_from_order_key(sorted[id]);
    return x == best ? 1.0 : exp((double(x) - best) / double(t));
}

__global__ void masses(const Key* sorted, int n, float t, double* sums) {
    const auto best = score_from_order_key(sorted[0]);
    double sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum += weight(sorted, blockIdx.x * kTile + i * kThreads + threadIdx.x, n, best, t);
    }
    using Reduce = cub::BlockReduce<double, kThreads, cub::BLOCK_REDUCE_RAKING>;
    __shared__ typename Reduce::TempStorage storage;
    const double mass = Reduce(storage).Sum(sum);
    if (!threadIdx.x) { sums[blockIdx.x] = mass; }
}

// At most 256 tile masses and 1024 entries in the crossing tile.
// A fixed summation order gives the same prefix under every batch.
__global__ void nucleus(const Key* sorted, int n, float t, float top_p, float min_p,
                        const double* sums, int tiles, Key* cutoff) {
    __shared__ double weights[kTile];
    __shared__ int start;
    __shared__ double goal, before;
    const int tid = threadIdx.x;
    const float best = score_from_order_key(sorted[0]);
    if (!tid) {
        double total = 0;
        for (int i = 0; i < tiles; ++i) { total += sums[i]; }
        goal = total * double(top_p);
        double prefix = 0;
        int tile = 0;
        while (tile + 1 < tiles && prefix + sums[tile] < goal) { prefix += sums[tile++]; }
        before = prefix;
        start = tile * kTile;
    }
    __syncthreads();
    for (int j = tid; j < kTile; j += kThreads) {
        weights[j] = weight(sorted, start + j, n, best, t);
    }
    __syncthreads();
    if (!tid) {
        double prefix = before;
        int j = 0;
        while (j + 1 < kTile && start + j + 1 < n && (prefix += weights[j]) < goal) { ++j; }
        const auto rank = sorted[start + j];
        const auto floor = score_id_order_key(minimum(best, t, min_p), n - 1);
        *cutoff = rank > floor ? rank : floor;
    }
}

__global__ void truncate_scores(float* logits, int n, const Key* cutoff) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n && score_id_order_key(logits[i], i) < *cutoff) { logits[i] = -CUDART_INF_F; }
}

std::size_t sort_bytes(int n) {
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(nullptr, bytes, static_cast<const Key*>(nullptr),
                                                        static_cast<Key*>(nullptr), n));
    return bytes;
}

} // namespace

std::size_t vocabulary_filter_workspace_bytes(int n) {
    if (n < 1 || n > kMaxTokens) { throw std::invalid_argument("vocabulary filter size"); }
    const auto keys = ((n * sizeof(Key) + 255) / 256) * 256;
    return std::max(kColumns * kThreads * sizeof(float),
                    2 * keys + kThreads * sizeof(double) + 256 + sort_bytes(n));
}

void vocabulary_filter(Tensor& logits, SamplingConfig cfg, const Tensor* drafts,
                       WorkspaceArena& work, cudaStream_t stream) {
    const int n = logits.ne[0], width = logits.ne[1];
    if (!logits.data || logits.dtype != DType::FP32 || !logits.is_contiguous() ||
        n < 1 || n > kMaxTokens || width < 1 || width > kColumns || logits.numel() != n * width ||
        cfg.top_k || !(cfg.temperature > 0) || !std::isfinite(cfg.temperature) ||
        !(cfg.min_p >= 0 && cfg.min_p <= 1 && cfg.top_p >= 0 && cfg.top_p <= 1) ||
        (cfg.mask.words && cfg.mask.stride < (n + 31) / 32) || bool(drafts) != (width > 1) ||
        (drafts && (!drafts->data || drafts->dtype != DType::I32 || !drafts->is_contiguous() ||
                    drafts->ne[0] != width - 1 || drafts->numel() != width - 1))) {
        throw std::invalid_argument("invalid full vocabulary filter operands");
    }
    auto scope = work.scope();
    auto* x = static_cast<float*>(logits.data);
    const auto* ids = drafts ? static_cast<const int*>(drafts->data) : nullptr;
    const int tiles = (n + kTile - 1) / kTile;
    if (cfg.top_p >= 1) {
        auto* maxima = static_cast<float*>(work.alloc_bytes(tiles * width * sizeof(float)).data);
        const dim3 grid(tiles, width);
        prepare<false><<<grid, kThreads, 0, stream>>>(x, n, cfg, ids, 0, maxima, nullptr);
        min_filter<<<grid, kThreads, 0, stream>>>(x, n, maxima, cfg.temperature, cfg.min_p);
    } else {
        auto* a = static_cast<Key*>(work.alloc_bytes(n * sizeof(Key)).data);
        auto* b = static_cast<Key*>(work.alloc_bytes(n * sizeof(Key)).data);
        auto* sums = static_cast<double*>(work.alloc_bytes(kThreads * sizeof(double)).data);
        auto* cutoff = static_cast<Key*>(work.alloc_bytes(sizeof(Key)).data);
        const auto scratch = work.alloc_bytes(sort_bytes(n));
        for (int i = 0; i < width; ++i) {
            prepare<true><<<tiles, kThreads, 0, stream>>>(x, n, cfg, ids, i, nullptr, a);
            auto bytes = scratch.bytes;
            CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(scratch.data, bytes, a, b, n, 0, 64, stream));
            masses<<<tiles, kThreads, 0, stream>>>(b, n, cfg.temperature, sums);
            nucleus<<<1, kThreads, 0, stream>>>(b, n, cfg.temperature, cfg.top_p, cfg.min_p, sums, tiles, cutoff);
            truncate_scores<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x + i * n, n, cutoff);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
