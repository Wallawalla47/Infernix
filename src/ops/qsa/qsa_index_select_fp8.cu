#include "infernix/ops/qsa_index_select_fp8.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/fp_codec.cuh"
#include "ops/common/score_id_order.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/lossless/noise_scalar.cuh"
#include "ops/lossless/wide.cuh"

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kTop      = 2048;
constexpr int kShard    = 8192;
constexpr int kMergeFan = 4; // the lists a merge takes: 32 KiB of scores (a kernel's static shared memory ends at 48)
constexpr int kThreads  = 512;
constexpr int kWarps    = kThreads / kWarpSize;
constexpr int kMax      = 1 << 20;

struct alignas(8) Winner {
    unsigned score;
    int id;
};

struct Tile {
    const unsigned* scores;
    int first;

    __device__ unsigned score(int i) const { return scores[i]; }
    __device__ int id(int i) const { return first + i; }
};

struct Lists {
    const Winner* winners;

    __device__ unsigned score(int i) const { return winners[i].score; }
    __device__ int id(int i) const { return winners[i].id; }
};

// Lists whose scores were read into shared memory; only a selected winner's id is read again.
struct StagedLists {
    const unsigned* scores;
    const Winner* winners;

    __device__ unsigned score(int i) const { return scores[i]; }
    __device__ int id(int i) const { return winners[i].id; }
};

struct Output {
    Winner* intermediate;
    int* final_ids;

    __device__ void write(int rank, Winner w) const {
        if (intermediate) {
            intermediate[rank] = w;
        } else {
            final_ids[rank] = w.id;
        }
    }
};

struct Search {
    using Scan = cub::BlockScan<int, kThreads>;
    Scan::TempStorage temp;
    int bins[256];
    unsigned digit;
    int remaining;
};

// Sources are always in increasing logical id order. Four radix passes find
// the score and how many equal scores to take, without sorting or truncating
// a candidate buffer. Ties need no radix passes over the ids.
template <class Source>
__device__ void select_top(Source src, int n, Output dst, Search& s) {
    const int tid = threadIdx.x;
    if (n <= kTop) {
        for (int i = tid; i < n; i += kThreads) { dst.write(i, {src.score(i), src.id(i)}); }
        return;
    }

    unsigned prefix = 0, mask = 0;
    int need = kTop;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) { s.bins[tid] = 0; }
        __syncthreads();
        for (int i = tid; i < n; i += kThreads) {
            const unsigned x = src.score(i);
            if ((x & mask) == prefix) { atomicAdd(&s.bins[(x >> shift) & 255], 1); }
        }
        __syncthreads();
        const int count = tid < 256 ? s.bins[255 - tid] : 0;
        int before;
        Search::Scan(s.temp).ExclusiveSum(count, before);
        if (before < need && need <= before + count) {
            s.digit     = 255 - tid;
            s.remaining = need - before;
        }
        __syncthreads();
        prefix |= s.digit << shift;
        mask |= 255u << shift;
        need = s.remaining;
    }

    // One contiguous stripe per warp. Scan both counts at once. Neither
    // field carries into its neighbour, even for a full shard or kMergeFan full lists.
    static_assert(kShard < 65536 && kMergeFan * kTop < 65536);
    const int lane  = tid % kWarpSize;
    const int rows  = (n + kThreads - 1) / kThreads;
    const int begin = (tid / kWarpSize) * rows * kWarpSize;
    const int end   = min(begin + rows * kWarpSize, n);
    unsigned totals = 0;
    for (int i = begin + lane; i < end; i += kWarpSize) {
        const unsigned x = src.score(i);
        totals += ((x > prefix) << 16) + (x == prefix);
    }
    int preceding;
    Search::Scan(s.temp).ExclusiveSum(static_cast<int>(totals), preceding);
    const unsigned base = __shfl_sync(kFullWarpMask, static_cast<unsigned>(preceding), 0);
    int greater = base >> 16, equal = base & 65535;
    for (int i = begin; i < end; i += kWarpSize) {
        const unsigned x     = i + lane < end ? src.score(i + lane) : 0;
        const unsigned high  = __ballot_sync(kFullWarpMask, x > prefix);
        const unsigned tied  = __ballot_sync(kFullWarpMask, x == prefix);
        const unsigned lower = (1u << lane) - 1;
        const int eq         = equal + __popc(tied & lower);
        // The padding past the end scores 0, the least key: a tie with it lies after every real one.
        if (i + lane < end && (x > prefix || (x == prefix && eq < need))) {
            dst.write(greater + __popc(high & lower) + min(eq, need), {x, src.id(i + lane)});
        }
        greater += __popc(high);
        equal += __popc(tied);
    }
}

struct Inputs {
    const unsigned* q;
    const float* factors;
    const unsigned* k;
    const float* scales;
    const int* tables;
    const int* rows;
    const int* positions;
    int width;
    int stride;
};

struct Query {
    float2 values[4][4];
    float weights[4];
};

__device__ Query load_query(Inputs in, std::size_t column, int lane) {
    Query q;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        q.weights[h] = in.factors[4 * column + h];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned x       = in.q[(4 * column + h) * 32 + j * 16 + lane];
            q.values[h][2 * j]     = e4m3x2_to_float2(x & 65535);
            q.values[h][2 * j + 1] = e4m3x2_to_float2(x >> 16);
        }
    }
    return q;
}

// Two independent keys per warp. The last pair is padded by re-reading
// the last visible key, so even the partial warp uses a full shuffle mask.
template <bool Exact>
__device__ unsigned score(const Query& q, Inputs in, const int* table, int id, int lane) {
    const auto slot = paged_kv_element_offset<1, 1>(table, 0, id, 0);
    float2 key[4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned x = in.k[slot * 32 + j * 16 + lane];
        key[2 * j]       = e4m3x2_to_float2(x & 65535);
        key[2 * j + 1]   = e4m3x2_to_float2(x >> 16);
    }
    if constexpr (Exact) {
        // E4M3 values are multiples of 2^-9 and at most 448.
        // Every partial dot is an integer of at most 43 bits times
        // 2^-18, so binary64 adds and multiplies are exact here.
        lossless::F32Sum total;
        total.clear();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            double dot = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot += static_cast<double>(q.values[h][j].x) * key[j].x;
                dot += static_cast<double>(q.values[h][j].y) * key[j].y;
            }
#pragma unroll
            for (int offset = 8; offset; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffU, dot, offset, 16);
            }
            if (lane == 0) {
                total.add(lossless::mul_n(q.weights[h], fmaxf(0.0F, lossless::f32_n(dot))));
            }
        }
        return lane == 0 ? ordered_score_bits(lossless::mul_n(total.result(), in.scales[slot])) : 0;
    }
    float sum = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d = __fmaf_rn(q.values[h][j].x, key[j].x, d);
            d = __fmaf_rn(q.values[h][j].y, key[j].y, d);
        }
        d   = warp_sum<16>(d);
        sum = __fmaf_rn(q.weights[h], fmaxf(0.0F, d), sum);
    }
    return ordered_score_bits(__fmul_rn(sum, in.scales[slot]));
}

template <bool Exact>
__global__ void __launch_bounds__(kThreads)
    score_shards(Inputs in, int start, Winner* lists, int* ids, int* counts) {
    __shared__ unsigned scores[kShard];
    __shared__ Search search;
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = in.positions[column] + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) { counts[column] = visible <= kTop ? -1 : kTop; }
    const int first = blockIdx.x * kShard;
    if (visible <= kTop || visible <= first) { return; }
    const int n = min(kShard, visible - first);
    const auto* table =
        in.tables + static_cast<std::size_t>(in.rows[column / in.width]) * in.stride;
    const int lane = threadIdx.x % 16;
    const Query q  = load_query(in, column, lane);
    for (int pair = (threadIdx.x / kWarpSize) * 2; pair < n; pair += 2 * kWarps) {
        const int i      = pair + (threadIdx.x % kWarpSize) / 16;
        const unsigned x = score<Exact>(q, in, table, first + min(i, n - 1), lane);
        if (lane == 0 && i < n) { scores[i] = x; }
    }
    __syncthreads();
    const Output dst{lists ? lists + (blockIdx.y * gridDim.x + blockIdx.x) * kTop : nullptr,
                     ids + static_cast<std::size_t>(column) * kTop};
    select_top(Tile{scores, first}, n, dst, search);
}

// The top of at most kMergeFan lists. Each is in ascending id order, and every key it leaves out has at least kTop before it in its own
// span; the last one alone can be short, and its extent follows from the position, even on replay. The scores fit shared memory, where
// each pass of the selection reads them, so the lists cross the device memory once.
__global__ void __launch_bounds__(kThreads)
    merge_lists(const int* positions, int start, const Winner* src, int lists, int span, Winner* next, int* ids) {
    __shared__ unsigned scores[kMergeFan * kTop];
    __shared__ Search search;
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = positions[column] + 1;
    const int first   = blockIdx.x * kMergeFan;
    if (visible <= kTop || first >= lists || static_cast<long long>(first) * span >= visible) { return; }
    const int left      = visible - first * span;
    const int whole     = min(left / span, kMergeFan);
    const int n         = whole * kTop + (whole < kMergeFan ? min(kTop, left % span) : 0);
    const Winner* lists_here = src + (static_cast<std::size_t>(blockIdx.y) * lists + first) * kTop;
    for (int i = threadIdx.x; i < n; i += kThreads) { scores[i] = lists_here[i].score; }
    __syncthreads();
    const Output dst{next ? next + (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kTop : nullptr,
                     ids + static_cast<std::size_t>(column) * kTop};
    select_top(StagedLists{scores, lists_here}, n, dst, search);
}

__global__ void pack_mask(const int* selected, const int* counts, unsigned* mask, int words) {
    pdl::enter();
    const std::size_t t = blockIdx.x;
    const int count = counts[t];
    auto* bits = mask + t * words;
    for (int j = threadIdx.x; j < words; j += blockDim.x) { bits[j] = count < 0 ? ~0U : 0U; }
    if (count < 0) { return; }
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        const unsigned id = selected[t * kTop + j];
        atomicOr(bits + id / 32, 1U << (id % 32));
    }
}

bool dense(const Tensor& t, DType type, int x, int y = 1, int z = 1, int w = 1) {
    return t.data && reinterpret_cast<std::uintptr_t>(t.data) % 4 == 0 && t.dtype == type &&
           t.ne[0] == x && t.ne[1] == y && t.ne[2] == z && t.ne[3] == w && t.is_contiguous();
}

struct Plan {
    int shards;
    int group;
    std::size_t bytes;
};

// Every level's lists but the last, which goes to the ids: `shards` leaves, then a list for every kMergeFan below.
constexpr int merge_inputs(int shards) {
    int total = 0;
    for (int lists = shards; lists > 1; lists = (lists + kMergeFan - 1) / kMergeFan) { total += lists; }
    return total;
}

Plan plan(int columns, int bound) {
    if (columns < 1 || bound < 1 || bound > kMax) {
        throw std::invalid_argument("FP8 selection: invalid column or context extent");
    }
    const int shards   = (bound + kShard - 1) / kShard;
    // At most 34 MiB: 12 queries x 170 lists at one million keys.
    // Shorter contexts fit more independent queries per launch.
    // Size for all lists up to the cap, including a possible unused
    // remainder. Rounding the allocation down to a multiple of the
    // live list count would break monotonic sizing at tighter bounds.
    constexpr int max_lists = 2176;
    static_assert(max_lists >= merge_inputs((kMax + kShard - 1) / kShard));
    if (shards == 1) { return {1, std::min(columns, 65535), 0}; }
    const int per_query = merge_inputs(shards);
    const int group = std::min(columns, max_lists / per_query);
    const auto bytes = sizeof(Winner) * kTop *
                       std::min<std::size_t>(max_lists, std::size_t(columns) * per_query);
    return {shards, group, bytes};
}

} // namespace

std::size_t qsa_index_select_fp8_scratch_bytes(std::int32_t columns, std::int32_t max_context) {
    return plan(columns, max_context).bytes;
}

template <bool Exact>
static void select_index(const Tensor& queries, const Tensor& factors, const Tensor& keys,
                         const Tensor& scales, const QsaBatch& batch, std::int32_t max_context,
                         void* scratch, std::size_t scratch_bytes, Tensor& selected,
                         Tensor& counts, cudaStream_t stream) {
    if (batch.batch < 1 || batch.width < 1 || batch.batch > INT_MAX / batch.width ||
        max_context < 1 || max_context > kMax || batch.context_bound > max_context) {
        throw std::invalid_argument("FP8 selection: invalid batch or context");
    }
    const int columns = batch.batch * batch.width;
    const int bound   = batch.context_bound ? batch.context_bound : max_context;
    const Plan p      = plan(columns, bound);
    const int pages   = keys.ne[3];
    const int stride = batch.block_tables.ne[0], rows = batch.block_tables.ne[1];
    if (pages <= 0 || rows <= 0 || stride < (bound + kPagedKVPageSize - 1) / kPagedKVPageSize ||
        !dense(batch.block_tables, DType::I32, stride, rows) ||
        !dense(batch.table_rows, DType::I32, batch.batch) ||
        !dense(batch.positions, DType::I32, columns) ||
        !dense(queries, DType::FP8_E4M3FN, 128, 4, columns) ||
        !dense(factors, DType::FP32, 4, columns) ||
        !dense(keys, DType::FP8_E4M3FN, 128, kPagedKVPageSize, 1, pages) ||
        !dense(scales, DType::FP32, 1, kPagedKVPageSize, 1, pages) ||
        !dense(selected, DType::I32, kTop, columns) || !dense(counts, DType::I32, columns)) {
        throw std::invalid_argument("FP8 selection: invalid page, batch or tensor layout");
    }
    if (p.bytes && (!scratch || scratch_bytes < p.bytes ||
                    reinterpret_cast<std::uintptr_t>(scratch) % alignof(Winner))) {
        throw std::invalid_argument("FP8 selection: insufficient or misaligned scratch");
    }

    const Inputs in{static_cast<const unsigned*>(queries.data),
                    static_cast<const float*>(factors.data),
                    static_cast<const unsigned*>(keys.data),
                    static_cast<const float*>(scales.data),
                    static_cast<const int*>(batch.block_tables.data),
                    static_cast<const int*>(batch.table_rows.data),
                    static_cast<const int*>(batch.positions.data),
                    batch.width,
                    stride};
    auto* ids      = static_cast<int*>(selected.data);
    auto* leaves   = p.shards > 1 ? static_cast<Winner*>(scratch) : nullptr;
    for (int start = 0; start < columns;) {
        const int size = std::min(p.group, columns - start);
        CUDA_CHECK(pdl::launch_consumer({dim3(p.shards, size), dim3(kThreads), 0, stream},
                                        score_shards<Exact>, in, start, leaves, ids,
                                        static_cast<int*>(counts.data)));
        // One merge level after another, each into the scratch after its lists, the last into the ids.
        const Winner* source = leaves;
        Winner* free         = leaves ? leaves + static_cast<std::size_t>(size) * p.shards * kTop : nullptr;
        int span             = kShard;
        for (int lists = p.shards; lists > 1;) {
            const int merged = (lists + kMergeFan - 1) / kMergeFan;
            Winner* next     = merged > 1 ? free : nullptr;
            CUDA_CHECK(pdl::launch_consumer({dim3(merged, size), dim3(kThreads), 0, stream},
                                            merge_lists, in.positions, start, source, lists, span, next, ids));
            source = next;
            if (next) { free += static_cast<std::size_t>(size) * merged * kTop; }
            lists = merged;
            span *= kMergeFan;
        }
        start += size;
    }
}

void qsa_index_select_fp8(const Tensor& queries, const Tensor& factors, const Tensor& keys,
                          const Tensor& scales, const QsaBatch& batch, std::int32_t max_context,
                          void* scratch, std::size_t scratch_bytes, Tensor& selected,
                          Tensor& counts, cudaStream_t stream) {
    select_index<false>(queries, factors, keys, scales, batch, max_context, scratch, scratch_bytes,
                        selected, counts, stream);
}

void lossless_qsa_index_select_fp8(const Tensor& queries, const Tensor& factors, const Tensor& keys,
                                   const Tensor& scales, const QsaBatch& batch, std::int32_t max_context,
                                   void* scratch, std::size_t scratch_bytes, Tensor& selected,
                                   Tensor& counts, cudaStream_t stream) {
    select_index<true>(queries, factors, keys, scales, batch, max_context, scratch, scratch_bytes,
                       selected, counts, stream);
}

void lossless_qsa_index_mask(const Tensor& selected, const Tensor& counts, Tensor& mask, cudaStream_t stream) {
    const int words = mask.ne[0], columns = mask.ne[1];
    if (words < 1 || words > kMax / 32 || columns < 1 || !dense(mask, DType::I32, words, columns) ||
        !dense(selected, DType::I32, kTop, columns) || !dense(counts, DType::I32, columns)) {
        throw std::invalid_argument("FP8 selection mask dimensions or alignment");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(columns), dim3(256), 0, stream}, pack_mask,
                                   static_cast<const int*>(selected.data), static_cast<const int*>(counts.data),
                                   static_cast<unsigned*>(mask.data), words));
}

} // namespace infernix::ops

INFERNIX_LOSSLESS_NOISE_UNIT(index)
