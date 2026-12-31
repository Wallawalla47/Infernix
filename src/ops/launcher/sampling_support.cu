// Implements: include/infernix/ops/sampling_support.h
//
// One 1,024-thread CTA a row. The support is a prefix of the (value descending, id ascending) order, so the kernel finds
// its last token instead of sorting: a histogram of the values over 1,024 equal bins gives the bin holding the cut, and the
// cut is ranked exactly inside that bin once it holds at most kListed tokens (a fuller bin is binned again over its own
// range; a bin of one repeated value is split by id). The passes read the row from L2.

#include "infernix/ops/sampling_support.h"

#include "core/device.h"
#include "core/grid_rows.h"
#include "ops/kernel/sampling_device.cuh"

#include <cfloat>
#include <climits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using U64 = unsigned long long;

constexpr int kThreads = 1024;
constexpr int kBins    = 1024;
constexpr int kListed  = 512;
constexpr float kOne   = 1099511627776.0F; // 2^40: 2^18 tokens' weights add to at most 2^58

struct Scratch {
    U64 weight[kBins];
    U64 group_weight[32];
    unsigned count[kBins];
    unsigned group_count[32];
    float lo[32], hi[32];
    float listed_x[kListed];
    int listed_id[kListed];
    int listed;
    // Broadcasts.
    int bin;
    unsigned bin_count;
    U64 before_count, before_weight;
    float range_lo, range_hi;
    float cut_x;
    int cut_id;
    U64 cut_weight;
};

struct Row {
    const float* logits;
    int domain;
    SamplingConfig cfg;
    float best; // M

    __device__ __forceinline__ bool value(int v, float& x) const {
        x = sampling_adjusted_logit(logits[v], v, cfg);
        return isfinite(x);
    }
    __device__ __forceinline__ float probability(float x) const { return expf((x - best) / cfg.temperature); }
    __device__ __forceinline__ U64 weight(float x) const { return static_cast<U64>(rintf(probability(x) * kOne)); }
};

// Equal bins of [lo, hi], the best value in bin 0: monotone in x, and lo and hi fall into different bins unless equal.
struct Bins {
    float hi, scale, unit, lower;
    bool tied;

    __device__ __forceinline__ Bins(float lo, float top) : hi(top), lower(lo), tied(!(lo < top)) {
        unit  = fmaxf(fabsf(lo), fabsf(top)) > 1e37F ? 0.25F : 1.0F; // the span itself stays finite
        scale = tied ? 0.0F : fminf(static_cast<float>(kBins) / (top * unit - lo * unit), FLT_MAX);
    }
    __device__ __forceinline__ int operator()(float x, int v) const {
        if (tied) { return v >> 8; }
        // The reciprocal can overflow even for adjacent normal logits. Separate the
        // endpoints explicitly so each refinement strictly shrinks the range.
        if (x == lower) { return kBins - 1; }
        if (x == hi) { return 0; }
        return min(static_cast<int>((hi * unit - x * unit) * scale), kBins - 1);
    }
};

// The range of the row's finite values x with keep(x, v); lo > hi when there is none.
template <class Keep>
__device__ __forceinline__ void value_range(const Row& row, Scratch& s, Keep keep) {
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int v = static_cast<int>(threadIdx.x); v < row.domain; v += kThreads) {
        float x;
        if (row.value(v, x) && keep(x, v)) { lo = fminf(lo, x), hi = fmaxf(hi, x); }
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFU, lo, d)), hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFU, hi, d));
    }
    if (lane == 0) { s.lo[warp] = lo, s.hi[warp] = hi; }
    __syncthreads();
    if (warp == 0) {
        lo = s.lo[lane], hi = s.hi[lane];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFU, lo, d)), hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFU, hi, d));
        }
        if (lane == 0) { s.range_lo = lo, s.range_hi = hi; }
    }
    __syncthreads();
}

// Warp 0: over 32 (count, weight) entries, one a lane, the first whose running measure reaches `amount`; the measures
// before it are added to before_count and before_weight.
__device__ __forceinline__ int find_entry(unsigned count, U64 weight, bool by_weight, U64 amount, U64& before_count,
                                          U64& before_weight) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    U64 c = count, w = weight;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const U64 cc = __shfl_up_sync(0xFFFFFFFFU, c, d), ww = __shfl_up_sync(0xFFFFFFFFU, w, d);
        if (lane >= d) { c += cc, w += ww; }
    }
    const bool reached = by_weight ? before_weight + w >= amount : before_count + c >= amount;
    const int at       = max(__ffs(static_cast<int>(__ballot_sync(0xFFFFFFFFU, reached))) - 1, 0);
    before_count += __shfl_sync(0xFFFFFFFFU, c - count, at);
    before_weight += __shfl_sync(0xFFFFFFFFU, w - weight, at);
    return at;
}

// The last token of the shortest prefix of the order whose measure (its tokens, or their weight) reaches `amount`, which
// the whole row reaches, into s.cut_x and s.cut_id, and the prefix's weight into s.cut_weight.
__device__ void find_cut(const Row& row, Scratch& s, bool by_weight, U64 amount, float lo, float hi) {
    const int thread = static_cast<int>(threadIdx.x), lane = thread & 31;
    U64 before_count = 0, before_weight = 0;
    for (;;) {
        const Bins bins(lo, hi);
        s.count[thread] = 0, s.weight[thread] = 0;
        if (thread == 0) { s.listed = 0; }
        __syncthreads();
        for (int v = thread; v < row.domain; v += kThreads) {
            float x;
            if (!row.value(v, x) || x < lo || x > hi) { continue; }
            const int b = bins(x, v);
            atomicAdd(&s.count[b], 1U);
            const U64 w = row.weight(x);
            if (w != 0) { atomicAdd(&s.weight[b], w); }
        }
        __syncthreads();
        {
            unsigned c = s.count[thread];
            U64 w      = s.weight[thread];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                c += __shfl_xor_sync(0xFFFFFFFFU, c, d), w += __shfl_xor_sync(0xFFFFFFFFU, w, d);
            }
            if (lane == 0) { s.group_count[thread >> 5] = c, s.group_weight[thread >> 5] = w; }
        }
        __syncthreads();
        if (thread < 32) {
            U64 c = before_count, w = before_weight;
            const int group = find_entry(s.group_count[lane], s.group_weight[lane], by_weight, amount, c, w);
            const int bin   = 32 * group + find_entry(s.count[32 * group + lane], s.weight[32 * group + lane], by_weight,
                                                      amount, c, w);
            if (lane == 0) { s.bin = bin, s.bin_count = s.count[bin], s.before_count = c, s.before_weight = w; }
        }
        __syncthreads();
        const int bin = s.bin;
        before_count = s.before_count, before_weight = s.before_weight;
        if (s.bin_count > kListed) { // never a tied split, whose bins hold 256 ids
            value_range(row, s, [&](float x, int v) { return x >= lo && x <= hi && bins(x, v) == bin; });
            lo = s.range_lo, hi = s.range_hi;
            continue;
        }
        for (int v = thread; v < row.domain; v += kThreads) {
            float x;
            if (!row.value(v, x) || x < lo || x > hi || bins(x, v) != bin) { continue; }
            const int at     = atomicAdd(&s.listed, 1);
            s.listed_x[at]   = x;
            s.listed_id[at]  = v;
        }
        __syncthreads();
        if (thread < s.listed) {
            const float x = s.listed_x[thread];
            const int id  = s.listed_id[thread];
            U64 c = before_count, w = before_weight;
            for (int i = 0; i < s.listed; ++i) {
                const float y = s.listed_x[i];
                if (y > x || (y == x && s.listed_id[i] < id)) { ++c, w += row.weight(y); }
            }
            const U64 own = row.weight(x);
            if (by_weight ? w < amount && w + own >= amount : c + 1 == amount) {
                s.cut_x = x, s.cut_id = id, s.cut_weight = w + own;
            }
        }
        __syncthreads();
        return;
    }
}

// Exact ceil(p * total) for 0 <= p < 1, with at least one unit retained.
// The product has at most 82 bits. Even the largest subnormal p needs only one unit.
__device__ U64 nucleus_weight(float p, U64 total) {
    if (!(p > 0.0F)) { return 1; }
    const unsigned bits = __float_as_uint(p);
    const int shift = 150 - static_cast<int>(bits >> 23);
    if (shift >= 82) { return 1; }
    const U64 m = (bits & 0x7FFFFFU) | 0x800000U;
    const U64 lo = total * m, hi = __umul64hi(total, m);
    if (shift >= 64) {
        const int n = shift - 64;
        return (hi >> n) + (lo != 0 || (hi & ((1ULL << n) - 1)) != 0);
    }
    return ((hi << (64 - shift)) | (lo >> shift)) + ((lo & ((1ULL << shift) - 1)) != 0);
}

__global__ void __launch_bounds__(kThreads, 1)
    support_kernel(const float* __restrict__ logits, std::int32_t physical_rows, std::int32_t domain,
                   SamplingConfig* __restrict__ configs, std::uint32_t* __restrict__ words) {
    __shared__ Scratch s;
    const int b = static_cast<int>(blockIdx.x), thread = static_cast<int>(threadIdx.x);
    Row row{logits + static_cast<std::size_t>(b) * physical_rows, domain, configs[b], 0.0F};
    const SamplingConfig& cfg = row.cfg;
    const bool top_p = cfg.top_p < 1.0F, min_p = cfg.min_p > 0.0F;
    if (!(cfg.temperature > 0.0F) || !(cfg.top_k > 0 || top_p || min_p)) { return; }

    value_range(row, s, [](float, int) { return true; });
    const float lo = s.range_lo, hi = s.range_hi;
    const bool any = lo <= hi;
    row.best       = hi;

    float cut_x = lo;
    int cut_id  = INT_MAX;
    if (any && (cfg.top_k > 0 || top_p)) {
        // The tokens and weight of the whole row.
        unsigned n = 0;
        U64 total  = 0;
        for (int v = thread; v < domain; v += kThreads) {
            float x;
            if (row.value(v, x)) { ++n, total += row.weight(x); }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            n += __shfl_xor_sync(0xFFFFFFFFU, n, d), total += __shfl_xor_sync(0xFFFFFFFFU, total, d);
        }
        if (thread % 32 == 0) { s.group_count[thread >> 5] = n, s.group_weight[thread >> 5] = total; }
        __syncthreads();
        n = 0, total = 0;
        for (int g = 0; g < 32; ++g) { n += s.group_count[g], total += s.group_weight[g]; }
        __syncthreads();

        if (cfg.top_k > 0 && static_cast<unsigned>(cfg.top_k) < n) {
            find_cut(row, s, false, static_cast<U64>(cfg.top_k), lo, hi);
            cut_x = s.cut_x, cut_id = s.cut_id, total = s.cut_weight;
            __syncthreads();
        }
        if (top_p) {
            find_cut(row, s, true, nucleus_weight(cfg.top_p, total), lo, hi);
            cut_x = s.cut_x, cut_id = s.cut_id;
            __syncthreads();
        }
    }

    // A warp's 32 ids are one word.
    std::uint32_t* const out = words + static_cast<std::size_t>(b) * ((domain + 31) / 32);
    for (int v = thread; v < (domain + 31) / 32 * 32; v += kThreads) {
        bool keep = false;
        float x;
        if (any && v < domain && row.value(v, x)) {
            keep = (x > cut_x || (x == cut_x && v <= cut_id)) && (!min_p || x == hi || row.probability(x) >= cfg.min_p);
        }
        const unsigned word = __ballot_sync(0xFFFFFFFFU, keep);
        if (v % 32 == 0) { out[v / 32] = word; }
    }
    __syncthreads();
    if (thread == 0) { configs[b].mask = {out, 0}; } // the row's own mask has been read by every thread
}

} // namespace

void sampling_support(const Tensor& logits, std::int32_t token_domain, SamplingConfig* configs, Tensor& words,
                      cudaStream_t stream) {
    const auto require = [](bool condition, const char* message) {
        if (!condition) { throw std::invalid_argument(std::string("sampling_support: ") + message); }
    };
    require(logits.dtype == DType::FP32 && logits.data != nullptr && logits.is_contiguous() && logits.ne[1] > 0 &&
                logits.ne[1] <= kMaxGridRows && logits.ne[2] == 1 && logits.ne[3] == 1,
            "logits must be contiguous FP32 [physical_rows, B]");
    require(token_domain > 0 && token_domain <= logits.ne[0] && token_domain <= kSamplingSupportMaxDomain,
            "the token domain must be within the rows and at most 262,144");
    require(words.dtype == DType::I32 && words.data != nullptr && words.is_contiguous() &&
                words.ne[0] == sampling_support_words(token_domain) && words.ne[1] == logits.ne[1],
            "words must be contiguous I32 [ceil(token_domain / 32), B]");
    require(configs != nullptr, "configs must be non-null");
    support_kernel<<<static_cast<unsigned>(logits.ne[1]), kThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<std::int32_t>(logits.ne[0]), token_domain, configs,
        static_cast<std::uint32_t*>(words.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
