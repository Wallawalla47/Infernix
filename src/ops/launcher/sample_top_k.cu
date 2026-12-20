// Implements: include/infernix/ops/sample_top_k.h
//
// The first kernel leaves the best (value, id) key of every group of 64 tokens. The second, one CTA a row, takes the 64 best
// groups, the top_k best of their 4,096 tokens, and draws.

#include "infernix/ops/sample_top_k.h"

#include "core/device.h"
#include "core/grid_rows.h"
#include "ops/kernel/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using U64 = unsigned long long;

constexpr int kThreads = 256, kWarps = kThreads / 32, kGroup = 64, kKept = kSampleTopKMaximum;
constexpr int kWarpGroups = 8, kTile = kWarps * kWarpGroups * kGroup; // of the first kernel
constexpr int kItems      = kSampleTopKMaxDomain / kGroup / kThreads; // a thread's, of the second
static_assert(kItems == kKept * kGroup / kThreads);
constexpr float kOne = 1099511627776.0F; // sampling_support's weight unit, 2^40

__device__ __forceinline__ U64 token_key(const float* row, int v, const SamplingConfig& cfg, bool greedy) {
    const float x = sampling_adjusted_logit(row[v], v, cfg);
    if (greedy) { return sampling_greedy_key(sampling_sort_key(x, v)); } // an infinity wins, and is reported
    return isfinite(x) ? sampling_sort_key(x, v) : 0ULL;
}

__global__ void __launch_bounds__(kThreads)
    group_best_kernel(const float* __restrict__ logits, std::int32_t physical_rows, std::int32_t domain,
                      const SamplingConfig* __restrict__ configs, U64* __restrict__ best, std::int32_t groups) {
    const int column = static_cast<int>(blockIdx.y), warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const SamplingConfig cfg = configs[column];
    const bool greedy        = !(cfg.temperature > 0.0F);
    const float* const row   = logits + static_cast<std::size_t>(column) * physical_rows;
    for (int g = 0; g < kWarpGroups; ++g) {
        const int group = static_cast<int>(blockIdx.x) * (kTile / kGroup) + warp * kWarpGroups + g;
        if (group >= groups) { return; }
        U64 key = 0;
#pragma unroll
        for (int v = group * kGroup + lane; v < (group + 1) * kGroup; v += 32) {
            if (v < domain) { key = max(key, token_key(row, v, cfg, greedy)); }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) { key = max(key, __shfl_xor_sync(0xFFFFFFFFU, key, d)); }
        if (lane == 0) { best[static_cast<std::size_t>(column) * groups + group] = key; }
    }
}

struct Shared {
    unsigned counts[kWarps][2];
    U64 warp_keys[kWarps];
    U64 kept[kKept];
    U64 weight[kKept];
    int listed;
    int exceptional;
};

// The `wanted`-th largest of the block's keys, or 0 when fewer are set. A key is a value above 0xFFFFFFFF - id: only the low 18
// bits of that half vary.
__device__ U64 select(const U64 (&keys)[kItems], unsigned wanted, Shared& s) {
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    constexpr U64 kIds = 0xFFFC0000ULL;
    U64 found = kIds;
    const auto narrow = [&](int shift) {
        unsigned two = 0, rest = 0; // how many keys reach found + 2, then found + 1 and found + 3, in units of 1 << shift
        const U64 one = found | (1ULL << shift), half = found | (2ULL << shift), three = found | (3ULL << shift);
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            two += keys[i] >= half ? 1U : 0U;
            rest += (keys[i] >= one ? 1U : 0U) + (keys[i] >= three ? 1U << 16U : 0U);
        }
        two = __reduce_add_sync(0xFFFFFFFFU, two), rest = __reduce_add_sync(0xFFFFFFFFU, rest);
        if (lane == 0) { s.counts[warp][0] = two, s.counts[warp][1] = rest; }
        __syncthreads();
        two = 0, rest = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { two += s.counts[w][0], rest += s.counts[w][1]; }
        __syncthreads();
        if (two >= wanted) {
            found = (rest >> 16U) >= wanted ? three : half;
        } else if ((rest & 0xFFFFU) >= wanted) {
            found = one;
        }
    };
    for (int shift = 62; shift >= 32; shift -= 2) { narrow(shift); }
    for (int shift = 16; shift >= 0; shift -= 2) { narrow(shift); }
    return found == kIds ? 0ULL : found;
}

// The keys from `least` on, at most kKept of them, into s.kept in any order.
__device__ __forceinline__ void keep(const U64 (&keys)[kItems], U64 least, Shared& s) {
    if (threadIdx.x == 0) { s.listed = 0; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        if (keys[i] != 0 && keys[i] >= least) { s.kept[atomicAdd(&s.listed, 1)] = keys[i]; }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads)
    draw_kernel(const float* __restrict__ logits, std::int32_t physical_rows, std::int32_t domain,
                const SamplingConfig* __restrict__ configs, const std::int32_t* __restrict__ positions, std::int32_t purpose,
                const U64* __restrict__ best, std::int32_t groups, std::int32_t* __restrict__ out) {
    __shared__ Shared s;
    const int column = static_cast<int>(blockIdx.x), thread = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = configs[column];
    const float* const row   = logits + static_cast<std::size_t>(column) * physical_rows;
    const U64* const own     = best + static_cast<std::size_t>(column) * groups;
    U64 keys[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int g = thread + i * kThreads;
        keys[i]     = g < groups ? own[g] : 0ULL;
    }
    if (!(cfg.temperature > 0.0F)) {
        U64 top = 0;
#pragma unroll
        for (int i = 0; i < kItems; ++i) { top = max(top, keys[i]); }
        top = sampling_block_max_key(top, s.warp_keys);
        if (thread == 0) { out[column] = isfinite(sampling_key_float(top)) ? sampling_key_index(top) : sampling_report_nonfinite(cfg); }
        return;
    }
    keep(keys, select(keys, kKept, s), s);
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int at = thread + i * kThreads, g = at / kGroup;
        keys[i]      = 0;
        if (g >= s.listed) { continue; }
        const int v = sampling_key_index(s.kept[g]) / kGroup * kGroup + at % kGroup;
        if (v < domain) { keys[i] = token_key(row, v, cfg, false); }
    }
    __syncthreads();
    keep(keys, select(keys, static_cast<unsigned>(cfg.top_k), s), s);

    const int n = s.listed;
    U64 top     = 0;
    for (int i = 0; i < n; ++i) { top = max(top, s.kept[i]); }
    const float most       = sampling_key_float(top);
    const bool mine        = thread < n;
    const U64 key          = mine ? s.kept[thread] : 0ULL;
    const float x          = sampling_key_float(key);
    const float likelihood = mine ? expf((x - most) / cfg.temperature) : 0.0F;
    if (mine) { s.weight[thread] = static_cast<U64>(rintf(likelihood * kOne)); }
    __syncthreads();
    bool kept = mine;
    if (mine && cfg.top_p < 1.0F) {
        U64 before = 0, total = 0;
        for (int i = 0; i < n; ++i) {
            total += s.weight[i];
            if (s.kept[i] > key) { before += s.weight[i]; }
        }
        const double wanted = ceil(static_cast<double>(fmaxf(cfg.top_p, 0.0F)) * static_cast<double>(total));
        kept                = before < min(max(static_cast<U64>(wanted), 1ULL), total);
    }
    if (mine && cfg.min_p > 0.0F) { kept = kept && (x == most || likelihood >= cfg.min_p); }

    const int id = sampling_key_index(key), produced = sampling_produced_position(positions[column], purpose);
    const auto drawn = [&](bool centred) {
        U64 score = 0;
        if (kept) {
            const float value = centred ? sampling_full_centred_score(x, most, cfg, produced, id) : sampling_full_score(x, cfg, produced, id);
            score             = sampling_greedy_key(sampling_sort_key(value, id));
        }
        return sampling_block_max_key(score, s.warp_keys);
    };
    U64 winner = drawn(false);
    if (thread == 0) { s.exceptional = n != 0 && sampling_full_exceptional(sampling_key_float(winner)); }
    __syncthreads();
    if (s.exceptional) { winner = drawn(true); }
    if (thread == 0) {
        out[column] = n != 0 && isfinite(sampling_key_float(winner)) ? sampling_key_index(winner) : sampling_report_nonfinite(cfg);
    }
}

constexpr std::int32_t group_count(std::int32_t domain) { return (domain + kGroup - 1) / kGroup; }

} // namespace

std::size_t sample_top_k_workspace_bytes(std::int32_t token_domain, std::int32_t columns) noexcept {
    return static_cast<std::size_t>(group_count(token_domain)) * static_cast<std::size_t>(columns) * sizeof(U64);
}

void sample_top_k(const Tensor& logits, Tensor& out, std::int32_t token_domain, const SamplingConfig* configs,
                  const Tensor& logical_positions, std::int32_t purpose, void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream) {
    const auto require = [](bool condition, const char* message) {
        if (!condition) { throw std::invalid_argument(std::string("sample_top_k: ") + message); }
    };
    require(logits.dtype == DType::FP32 && logits.data != nullptr && logits.is_contiguous() && logits.ne[1] > 0 &&
                logits.ne[1] <= kMaxGridRows && logits.ne[2] == 1 && logits.ne[3] == 1,
            "logits must be contiguous FP32 [physical_rows, B]");
    const std::int32_t columns = logits.ne[1], groups = group_count(token_domain);
    require(token_domain > 0 && token_domain <= logits.ne[0] && token_domain <= kSampleTopKMaxDomain,
            "the token domain must be within the rows and at most 262,144");
    for (const Tensor* t : {static_cast<const Tensor*>(&out), &logical_positions}) {
        require(t->dtype == DType::I32 && t->data != nullptr && t->is_contiguous() && t->numel() == columns, "out and positions must be I32 [B]");
    }
    require(configs != nullptr, "configs must be non-null");
    require(workspace != nullptr && reinterpret_cast<std::uintptr_t>(workspace) % alignof(U64) == 0 &&
                workspace_bytes >= sample_top_k_workspace_bytes(token_domain, columns),
            "the workspace is too small or not aligned");
    const auto* const values = static_cast<const float*>(logits.data);
    const dim3 grid(static_cast<unsigned>((token_domain + kTile - 1) / kTile), static_cast<unsigned>(columns));
    group_best_kernel<<<grid, kThreads, 0, stream>>>(values, logits.ne[0], token_domain, configs, static_cast<U64*>(workspace), groups);
    CUDA_CHECK(cudaGetLastError());
    draw_kernel<<<static_cast<unsigned>(columns), kThreads, 0, stream>>>(values, logits.ne[0], token_domain, configs,
                                                                         static_cast<const std::int32_t*>(logical_positions.data), purpose,
                                                                         static_cast<const U64*>(workspace), groups,
                                                                         static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
