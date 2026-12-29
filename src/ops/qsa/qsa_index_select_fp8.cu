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
// Five lists (40 KiB) remove a merge at 160K. Wide calls benefit more from
// keeping two blocks of four lists resident and using the raking scan.
constexpr int kWideFan   = 4;
constexpr int kNarrowFan = 5;
constexpr int kThreads  = 512;
constexpr int kWarps    = kThreads / kWarpSize;
constexpr int kMax      = 1 << 20;
constexpr int kPage     = kPagedKVPageSize; // the keys that are contiguous in memory
constexpr int kNarrow   = 16;               // the widest call whose keys small blocks score (score_tiles)
constexpr int kTileWarps = 8;               // a page of keys each
constexpr std::size_t kBudget = std::size_t{34} << 20;
static_assert(kShard % kPage == 0);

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

template <bool Narrow>
struct Search {
    using Scan = cub::BlockScan<int, kThreads, Narrow ? cub::BLOCK_SCAN_WARP_SCANS : cub::BLOCK_SCAN_RAKING>;
    typename Scan::TempStorage temp;
    int bins[256];
    unsigned digit;
    int remaining;
};

// Sources are always in increasing logical id order. Four radix passes find
// the score and how many equal scores to take, without sorting or truncating
// a candidate buffer. Ties need no radix passes over the ids.
template <class Source, bool Narrow>
__device__ void select_top(Source src, int n, Output dst, Search<Narrow>& s) {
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
        typename Search<Narrow>::Scan(s.temp).ExclusiveSum(count, before);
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
    // field carries into its neighbour, even for a full shard or five full lists.
    static_assert(kShard < 65536 && kNarrowFan * kTop < 65536);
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
    typename Search<Narrow>::Scan(s.temp).ExclusiveSum(static_cast<int>(totals), preceding);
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

// Two independent keys per warp, one for each half. A lane has eight components of its key: 4 * lane to 4 * lane + 3, and the same 64 on.
template <bool Exact>
__device__ unsigned score(const Query& q, unsigned low, unsigned high, float scale, int lane) {
    const float2 key[4] = {e4m3x2_to_float2(low & 65535), e4m3x2_to_float2(low >> 16),
                           e4m3x2_to_float2(high & 65535), e4m3x2_to_float2(high >> 16)};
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
        return lane == 0 ? ordered_score_bits(lossless::mul_n(total.result(), scale)) : 0;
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
    return ordered_score_bits(__fmul_rn(sum, scale));
}

// One warp scores the first n keys of a physical page into out. The loads of several pairs are in flight together: a pair that waited for
// the memory alone took most of a decode call's time. An odd n is padded by reading the last key again, so that the shuffles always have
// the whole warp.
template <bool Exact>
__device__ void score_page(const Query& q, Inputs in, int page, int n, unsigned* out) {
    constexpr int kPairs  = Exact ? 1 : 8; // the exact sums fill the registers of one pair
    const int lane        = threadIdx.x % 16;
    const int half        = threadIdx.x % kWarpSize / 16;
    const unsigned* codes = in.k + static_cast<std::size_t>(page) * kPage * 32;
    const float* scales   = in.scales + static_cast<std::size_t>(page) * kPage;
#pragma unroll 1
    for (int begin = 0; begin < n; begin += 2 * kPairs) {
        unsigned low[kPairs], high[kPairs];
        float scale[kPairs];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int i = min(begin + 2 * p + half, n - 1);
            low[p]      = codes[i * 32 + lane];
            high[p]     = codes[i * 32 + 16 + lane];
            scale[p]    = scales[i];
        }
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int i      = begin + 2 * p + half;
            const unsigned x = score<Exact>(q, low[p], high[p], scale[p], lane);
            if (lane == 0 && i < n) { out[i] = x; }
        }
    }
}

// Scores from device memory into shared memory, several loads of a thread in flight.
template <class Load>
__device__ void stage_scores(unsigned* scores, int n, Load load) {
    constexpr int kAhead = 8;
    for (int begin = threadIdx.x; begin < n; begin += kAhead * kThreads) {
        unsigned x[kAhead];
#pragma unroll
        for (int p = 0; p < kAhead; ++p) { x[p] = begin + p * kThreads < n ? load(begin + p * kThreads) : 0; }
#pragma unroll
        for (int p = 0; p < kAhead; ++p) {
            if (begin + p * kThreads < n) { scores[begin + p * kThreads] = x[p]; }
        }
    }
}

// The scores of a call of at most kNarrow columns. A shard's scoring in one block leaves most of the device idle at such a width, so every
// warp takes one page and the finished scores go to device memory, a row a column.
template <bool Exact>
__global__ void __launch_bounds__(kTileWarps * kWarpSize)
    score_tiles(Inputs in, int start, unsigned* scores, int row) {
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = in.positions[column] + 1;
    const int page    = blockIdx.x * kTileWarps + threadIdx.x / kWarpSize;
    if (visible <= kTop || visible <= page * kPage) { return; }
    const auto* table =
        in.tables + static_cast<std::size_t>(in.rows[column / in.width]) * in.stride;
    const Query q = load_query(in, column, threadIdx.x % 16);
    score_page<Exact>(q, in, table[page], min(kPage, visible - page * kPage),
                      scores + static_cast<std::size_t>(blockIdx.y) * row + page * kPage);
}

template <bool Exact>
__global__ void __launch_bounds__(kThreads)
    score_shards(Inputs in, int start, Winner* lists, int* ids, int* counts) {
    __shared__ unsigned scores[kShard];
    __shared__ Search<false> search;
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = in.positions[column] + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) { counts[column] = visible <= kTop ? -1 : kTop; }
    const int first = blockIdx.x * kShard;
    if (visible <= kTop || visible <= first) { return; }
    const int n = min(kShard, visible - first);
    const auto* table =
        in.tables + static_cast<std::size_t>(in.rows[column / in.width]) * in.stride;
    const Query q = load_query(in, column, threadIdx.x % 16);
    const int at  = (threadIdx.x / kWarpSize) * kPage;
    // The table's next entry is read ahead of the page before it.
    int page = at < n ? table[(first + at) / kPage] : 0;
#pragma unroll 1
    for (int i = at; i < n; i += kWarps * kPage) {
        const int next = i + kWarps * kPage < n ? table[(first + i) / kPage + kWarps] : 0;
        score_page<Exact>(q, in, page, min(kPage, n - i), scores + i);
        page = next;
    }
    __syncthreads();
    const Output dst{visible > kShard ? lists + (blockIdx.y * gridDim.x + blockIdx.x) * kTop : nullptr,
                     ids + static_cast<std::size_t>(column) * kTop};
    select_top(Tile{scores, first}, n, dst, search);
}

// score_shards for scores that score_tiles left in device memory.
__global__ void __launch_bounds__(kThreads)
    select_shards(const int* positions, int start, const unsigned* tiles, int row, Winner* lists, int* ids, int* counts) {
    __shared__ unsigned scores[kShard];
    __shared__ Search<true> search;
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = positions[column] + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) { counts[column] = visible <= kTop ? -1 : kTop; }
    const int first = blockIdx.x * kShard;
    if (visible <= kTop || visible <= first) { return; }
    const int n          = min(kShard, visible - first);
    const unsigned* mine = tiles + static_cast<std::size_t>(blockIdx.y) * row + first;
    stage_scores(scores, n, [&](int i) { return mine[i]; });
    __syncthreads();
    const Output dst{visible > kShard ? lists + (blockIdx.y * gridDim.x + blockIdx.x) * kTop : nullptr,
                     ids + static_cast<std::size_t>(column) * kTop};
    select_top(Tile{scores, first}, n, dst, search);
}

// The top of several lists. Each is in ascending id order, and every key it leaves out has at least kTop before it in its own
// span; the last one alone can be short, and its extent follows from the position, even on replay. The scores fit shared memory, where
// each pass of the selection reads them, so the lists cross the device memory once.
template <int Fan>
__global__ void __launch_bounds__(kThreads)
    merge_lists(const int* positions, int start, const Winner* src, int lists, int span, Winner* next, int* ids) {
    __shared__ unsigned scores[Fan * kTop];
    __shared__ Search<Fan == kNarrowFan> search;
    pdl::enter();
    const int column  = start + blockIdx.y;
    const int visible = positions[column] + 1;
    const int first   = blockIdx.x * Fan;
    // The first level that covers the whole visible prefix writes the final ids.
    // Later levels of a graph captured at a larger bound have nothing left to do.
    if (visible <= span || first >= lists || static_cast<long long>(first) * span >= visible) { return; }
    const int left      = visible - first * span;
    const int whole     = min(left / span, Fan);
    const int n         = whole * kTop + (whole < Fan ? min(kTop, left % span) : 0);
    const Winner* lists_here = src + (static_cast<std::size_t>(blockIdx.y) * lists + first) * kTop;
    stage_scores(scores, n, [&](int i) { return lists_here[i].score; });
    __syncthreads();
    const auto index = static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    const Output dst{visible > span * Fan ? next + index * kTop : nullptr,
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
    bool tiles; // score_tiles and select_shards take the place of score_shards
    std::size_t bytes;
};

// Every level's lists but the last, which goes to the ids: `shards` leaves, then a list for every fan inputs.
constexpr int merge_inputs(int shards, int fan) {
    int total = 0;
    for (int lists = shards; lists > 1; lists = (lists + fan - 1) / fan) { total += lists; }
    return total;
}

Plan plan(int columns, int bound) {
    if (columns < 1 || bound < 1 || bound > kMax) {
        throw std::invalid_argument("FP8 selection: invalid column or context extent");
    }
    const int shards   = (bound + kShard - 1) / kShard;
    if (shards == 1) { return {1, std::min(columns, 65535), false, 0}; }
    // At most kBudget: 12 queries x 170 lists at one million keys, or 5 with their scores.
    // Shorter contexts fit more independent queries per launch.
    static_assert(kBudget >= (std::size_t{merge_inputs((kMax + kShard - 1) / kShard, kWideFan)} * sizeof(Winner) * kTop + kMax * sizeof(unsigned)));
    const std::size_t lists  = sizeof(Winner) * kTop * merge_inputs(shards, kWideFan);
    const std::size_t scored = sizeof(Winner) * kTop * merge_inputs(shards, kNarrowFan) + sizeof(unsigned) * kShard * shards;
    const auto need          = [](std::size_t count, std::size_t each) { return std::min(kBudget, count * each); };
    // A call sized for more columns covers a narrow one, whose columns take more each.
    const auto bytes = std::max(need(columns, lists), need(std::min(columns, kNarrow), scored));
    const bool tiles = columns <= kNarrow;
    return {shards, static_cast<int>(std::min<std::size_t>(columns, kBudget / (tiles ? scored : lists))), tiles, bytes};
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
        if (p.tiles) {
            // The scores lie behind every level's lists.
            const int row = p.shards * kShard, blocks = (bound + kTileWarps * kPage - 1) / (kTileWarps * kPage);
            auto* scores = reinterpret_cast<unsigned*>(leaves + static_cast<std::size_t>(size) * merge_inputs(p.shards, kNarrowFan) * kTop);
            CUDA_CHECK(pdl::launch_consumer({dim3(blocks, size), dim3(kTileWarps * kWarpSize), 0, stream},
                                            score_tiles<Exact>, in, start, scores, row));
            CUDA_CHECK(pdl::launch_consumer({dim3(p.shards, size), dim3(kThreads), 0, stream},
                                            select_shards, in.positions, start, scores, row, leaves, ids,
                                            static_cast<int*>(counts.data)));
        } else {
            CUDA_CHECK(pdl::launch_consumer({dim3(p.shards, size), dim3(kThreads), 0, stream},
                                            score_shards<Exact>, in, start, leaves, ids,
                                            static_cast<int*>(counts.data)));
        }
        // One merge level after another, each into the scratch after its lists, the last into the ids.
        const Winner* source = leaves;
        Winner* free         = leaves ? leaves + static_cast<std::size_t>(size) * p.shards * kTop : nullptr;
        const int fan        = p.tiles ? kNarrowFan : kWideFan;
        const auto merge     = p.tiles ? merge_lists<kNarrowFan> : merge_lists<kWideFan>;
        int span             = kShard;
        for (int lists = p.shards; lists > 1;) {
            const int merged = (lists + fan - 1) / fan;
            Winner* next     = merged > 1 ? free : nullptr;
            CUDA_CHECK(pdl::launch_consumer({dim3(merged, size), dim3(kThreads), 0, stream},
                                            merge, in.positions, start, source, lists, span, next, ids));
            source = next;
            if (next) { free += static_cast<std::size_t>(size) * merged * kTop; }
            lists = merged;
            span *= fan;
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
