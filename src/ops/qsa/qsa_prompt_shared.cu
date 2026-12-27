// QSA prompt attention for 8 query heads a KV head over the columns before position kSharedBelow (4,096), with
// K/V staged once for 8 columns (see qsa_prompt.h); the later columns take qsa_prompt_column8.cu.
//
// The structure follows NInfer's qsa_shared_kv (src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu,
// Apache License 2.0): one CTA per 8 consecutive columns of a sequence and one KV head, one warp per column, the
// union of the columns' attended blocks staged once in shared memory, keys on the 16-row side of m16n8k16 and the
// column's 8 query heads on n = 8 (no padded MMA rows), P x V over the transposed values.
//
// Unlike NInfer's kernel, a column never iterates the union: its warp forms its own tiles from its own blocks
// through per-lane ldmatrix row addresses, so a column's arithmetic does not depend on the other columns of its
// CTA, on where the call starts or on its width (the prompt route's width-invariance, qsa_prompt.h):
//   - a column's attended blocks (its selected blocks and its incomplete tail block; every block while dense) are
//     taken in ascending order and cut into tiles of four blocks (16 keys) that restart at every span (16 blocks,
//     one 64-token page, for 8-bit KV; 8 blocks for BF16 KV), so a tile's composition depends on the column's own
//     list only. A span's union, at most a stage's rows, is always staged whole;
//   - key slots of a tile that are not the column's (past its last block, or tokens after its position) read a
//     zero row, so every MMA operand is the column's own data or zero;
//   - one warp sweeps all of a column's tiles in order with one online softmax: no merge.
// The span restarts cost tiles where selections are sparse (1.49x the list's tiles at 16K on real selections), so
// the kernel serves the columns before position 4,096 (dense, or selecting half their blocks or more), where it is
// 1.6-2x faster than the per-column kernels; the later columns take column8 (op bench on selections captured from
// a 16K prefill, 2026-12-05).
// The arithmetic is the per-column kernel's (qsa_prompt.cu): Q in FP16 (rotated into the keys' Hadamard domain
// for INT8 KV; BF16 for BF16 keys), INT8 codes widened exactly with their group scales applied to the FP32 partial
// of each group, FP32 online-softmax statistics, P x V of FP16 probabilities by FP16 values (INT8 codes times their
// scale) into FP32 accumulators. Not taken from NInfer: its INT8 keys decoded as code x scale rounded to FP16.

#include "ops/qsa/qsa_prompt.h"

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/bf16p_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/qsa/page_spaces.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <atomic>
#include <climits>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kD           = 256;
constexpr int kGroup       = 8;  // query heads a KV head (Qwen4-35B-A3B: 16 / 2)
constexpr int kColumns     = 8;  // columns a CTA, one warp each
constexpr int kThreads     = kColumns * 32;
constexpr int kRatio       = 4;  // tokens a block
constexpr int kWindowSpans = 64; // spans planned at once
constexpr unsigned kFull   = 0xffffffffu;
constexpr int kSharedBelow = 4096; // the columns this kernel serves: positions below it

template <KvCacheStorage Storage>
struct SharedShape;

// INT8-G64: 256 code bytes a row and four FP16 group scales; one 64-token page a span, two stages.
template <>
struct SharedShape<KvCacheStorage::Int8Group64> {
    static constexpr bool Int8      = true;
    static constexpr bool Packed    = false;
    static constexpr int KeyBytes   = kD;
    static constexpr int ValueBytes = kD;
    static constexpr int ScaleBytes = 8;
    static constexpr int SpanBlocks = 16;
    static constexpr int Stages     = 2;
};
// BF16 keys and FP16 values, 512 bytes a row; half a page a span so two stages fit.
template <>
struct SharedShape<KvCacheStorage::BFloat16> {
    static constexpr bool Int8      = false;
    static constexpr bool Packed    = false;
    static constexpr int KeyBytes   = 2 * kD;
    static constexpr int ValueBytes = 2 * kD;
    static constexpr int ScaleBytes = 0;
    static constexpr int SpanBlocks = 8;
    static constexpr int Stages     = 2;
};
// Packed BF16 (ops/kv_cache/bf16p_codec.cuh): each row's 384 bytes gather into the front of its bf16 row slot with
// its side record, then the stage is rewritten in place as the bf16 storage holds it (K as BF16, V as FP16,
// swizzled), so from there on the tiles, arithmetic and bits are the bf16 storage's.
template <>
struct SharedShape<KvCacheStorage::Bf16Packed> : SharedShape<KvCacheStorage::BFloat16> {
    static constexpr bool Packed = true;
};

template <KvCacheStorage Storage>
struct SharedLayout {
    using Shape                       = SharedShape<Storage>;
    static constexpr int SpanTokens   = Shape::SpanBlocks * kRatio;
    static constexpr int Rows         = SpanTokens; // a stage holds at least one span's union
    static constexpr int Values       = Rows * Shape::KeyBytes;
    static constexpr int KeyScales    = Values + Rows * Shape::ValueBytes;
    static constexpr int ValueScales  = KeyScales + Rows * Shape::ScaleBytes;
    static constexpr int Sides        = ValueScales + Rows * Shape::ScaleBytes; // packed: [K, V][row] records
    static constexpr int StageBytes   = Sides + (Shape::Packed ? 2 * Rows * kBf16pSideBytes : 0);
    static constexpr int QueryBytes   = kColumns * kGroup * 2 * kD; // aliases the stages before the first gather
    static constexpr int Buffers      = Shape::Stages * StageBytes;
    static_assert(Buffers >= QueryBytes, "the query rows are staged in the stage buffers");
    // The zero row: key, value and their scales.
    static constexpr int Zero         = Buffers;
    static constexpr int ZeroBytes    = Shape::KeyBytes + Shape::ValueBytes + 2 * 16;
    // The window plan.
    static constexpr int Masks        = Zero + ZeroBytes;                       // u32 [kColumns][kWindowSpans]
    static constexpr int Union        = Masks + 4 * kColumns * kWindowSpans;    // u32 [kWindowSpans]
    static constexpr int Prefix       = Union + 4 * kWindowSpans;               // i32 [kWindowSpans]
    static constexpr int Pages        = Prefix + 4 * kWindowSpans;              // i32 [kWindowSpans]
    static constexpr int StageEntry   = Pages + 4 * kWindowSpans;               // i32 [kWindowSpans + 1]
    static constexpr int StageSpan    = StageEntry + 4 * (kWindowSpans + 1);    // i32 [kWindowSpans + 1]
    static constexpr int Entries      = StageSpan + 4 * (kWindowSpans + 1);     // u16 [kWindowSpans * SpanBlocks]
    static constexpr int Scalars      = Entries + 2 * kWindowSpans * Shape::SpanBlocks; // i32: stages, p max
    static constexpr int Bytes        = Scalars + 16;
    static_assert(StageBytes % 16 == 0 && Zero % 16 == 0 && Masks % 16 == 0);
    static_assert(Bytes <= 99 * 1024, "one CTA's shared memory on sm_120");
};

// The transposed 8x8 b16 fragment (movmatrix): lane (g, l) receives elements [2l, 2l + 1][g] of the matrix whose
// [g][2l, 2l + 1] it holds.
__device__ __forceinline__ unsigned transpose_8x8(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

// Four INT8 codes (dimensions d..d+3 of one key) as {c0, c1} and {c2, c3} in FP16, exactly.
__device__ __forceinline__ void widen_codes(unsigned codes, unsigned& lo, unsigned& hi) {
    const unsigned biased = codes ^ 0x80808080u;
    const unsigned e      = __byte_perm(biased, 0x64646464u, 0x5140);
    const unsigned o      = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 l       = __hsub2(load_vec<__half2>(&e), offset);
    const __half2 h       = __hsub2(load_vec<__half2>(&o), offset);
    lo                    = load_vec<unsigned>(&l);
    hi                    = load_vec<unsigned>(&h);
}

// One ldmatrix.trans lane of an INT8 [key][d] tile, {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}, as the FP16
// halves {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code times its key's scale.
__device__ __forceinline__ void decode_values(unsigned codes, __half2 scales, unsigned& even, unsigned& odd) {
    const unsigned biased = codes ^ 0x80808080u;
    const unsigned e      = __byte_perm(biased, 0x64646464u, 0x4240);
    const unsigned o      = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 ve      = __hmul2(__hsub2(load_vec<__half2>(&e), offset), scales);
    const __half2 vo      = __hmul2(__hsub2(load_vec<__half2>(&o), offset), scales);
    even                  = load_vec<unsigned>(&ve);
    odd                   = load_vec<unsigned>(&vo);
}

// INT8 keys: the k positions {2t, 2t+1 | 2t+8, 2t+9} of a k step hold dimensions {4t, 4t+1 | 4t+2, 4t+3} (what
// one ldmatrix lane receives of a code row); the query rows are stored in that order.
__device__ __forceinline__ int int8_query_position(int d) {
    const int local = d & 15;
    const int p     = ((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1);
    return (d & ~15) + p;
}

// 16-byte chunk c of row r lives at chunk c ^ (r & 7).
__device__ __forceinline__ int swizzled(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

template <KvCacheStorage Storage>
__global__ void __launch_bounds__(kThreads, 1)
    qsa_prompt_shared_kernel(const bf16* __restrict__ q, int heads, int kv_heads, const void* __restrict__ k_pages,
                             const void* __restrict__ v_pages, const void* __restrict__ k_scales,
                             const void* __restrict__ v_scales, const std::int32_t* __restrict__ tables,
                             int table_stride, const std::int32_t* __restrict__ table_rows,
                             const std::int32_t* __restrict__ positions, int width, int groups_per_row,
                             int total_groups, const std::int32_t* __restrict__ selected,
                             const std::int32_t* __restrict__ counts, int top_blocks, float scale,
                             bf16* __restrict__ out, QsaPageSpaces spaces, int below) {
    using Shape                 = SharedShape<Storage>;
    using L                     = SharedLayout<Storage>;
    constexpr int SpanBlocks    = Shape::SpanBlocks;
    constexpr int SpanTokens    = L::SpanTokens;
    constexpr int KChunks       = Shape::KeyBytes / 16;
    constexpr int VChunks       = Shape::ValueBytes / 16;
    constexpr float Log2E       = 1.4426950408889634074f;
    extern __shared__ __align__(16) unsigned char smem[];

    // Later groups of a row attend more keys: they run first.
    const int g       = total_groups - 1 - static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int row     = g / groups_per_row;
    const int first   = row * width + (g % groups_per_row) * kColumns;
    const int n       = min(kColumns, width - (g % groups_per_row) * kColumns);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    // Columns at or past `below` are column8's.
    const bool live = warp < n && positions[first + warp] < below;
    if (__syncthreads_or(live) == 0) { return; }
    const int t     = first + (live ? warp : 0);
    const int p     = live ? positions[t] : -1;
    const int count = !live ? 0 : counts != nullptr ? counts[t] : -1;
    const std::int32_t* list  = selected + static_cast<std::size_t>(t) * top_blocks;
    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[row]) * table_stride;

    auto* masks        = reinterpret_cast<unsigned*>(smem + L::Masks);
    auto* uni          = reinterpret_cast<unsigned*>(smem + L::Union);
    auto* prefix       = reinterpret_cast<int*>(smem + L::Prefix);
    auto* pages        = reinterpret_cast<int*>(smem + L::Pages);
    auto* stage_entry  = reinterpret_cast<int*>(smem + L::StageEntry);
    auto* stage_span   = reinterpret_cast<int*>(smem + L::StageSpan);
    auto* entries      = reinterpret_cast<std::uint16_t*>(smem + L::Entries);
    auto* scalars      = reinterpret_cast<int*>(smem + L::Scalars);
    unsigned char* zero = smem + L::Zero;

    for (int i = tid; i < L::ZeroBytes / 16; i += kThreads) { reinterpret_cast<uint4*>(zero)[i] = make_uint4(0, 0, 0, 0); }
    if (tid == 0) { scalars[1] = -1; }
    __syncthreads();
    if (live && lane == 0) { atomicMax(&scalars[1], p); }

    // Query rows (rotated into the keys' Hadamard domain for INT8 KV), FP16 in the key code's k-step order (BF16
    // for BF16 keys), into the stage buffers, then into registers as the B fragments of the 16 k steps.
    unsigned qf[16][2];
    {
        unsigned char* q_s = smem + warp * kGroup * 2 * kD;
        if (live) {
            for (int h = 0; h < kGroup; ++h) {
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    v[k] = __bfloat162float(q[(static_cast<std::size_t>(t) * heads + kv_head * kGroup + h) * kD + lane + 32 * k]);
                }
                if constexpr (Shape::Int8) { normalized_hadamard_d256_inplace(v, lane); }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d       = lane + 32 * k;
                    const int e       = Shape::Int8 ? int8_query_position(d) : d;
                    unsigned char* at = q_s + swizzled(h, 2 * kD, e >> 3) + 2 * (e & 7);
                    if constexpr (Shape::Int8) {
                        *reinterpret_cast<__half*>(at) = __float2half_rn(v[k]);
                    } else {
                        *reinterpret_cast<bf16*>(at) = __float2bfloat16_rn(v[k]);
                    }
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int chunk = 4 * s + (lane >> 3);
            ldmatrix_x4(qf[2 * s][0], qf[2 * s][1], qf[2 * s + 1][0], qf[2 * s + 1][1],
                        smem_addr(q_s + swizzled(lane & 7, 2 * kD, chunk)));
        }
    }
    __syncthreads(); // every warp holds its query fragments and p max is final; the stages may be overwritten

    const int p_max     = scalars[1];
    const int last_span = p_max / SpanTokens;

    // O^T accumulators: INT8, [chunk pair][even, odd dims][4] (rows: dimensions 32 cp + 2 gid (+ 16), + 1 for the odd
    // tile; columns: heads 2 lid, 2 lid + 1); BF16, [16-dimension tile][4] packed into the same 64 registers.
    float acc[8][2][4];
#pragma unroll
    for (int a = 0; a < 8; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[a][b][i] = 0.0f; }
        }
    }
    float m_a = -CUDART_INF_F, m_b = -CUDART_INF_F, l_a = 0.0f, l_b = 0.0f;
    const float scale_l2 = scale * Log2E;
    int cursor           = 0; // the column's next selected entry

    for (int s0 = 0; s0 <= last_span; s0 += kWindowSpans) {
        const int spans = min(kWindowSpans, last_span + 1 - s0);
        // Each column's own blocks of the window's spans.
        for (int j = lane; j < kWindowSpans; j += 32) { masks[warp * kWindowSpans + j] = 0u; }
        __syncwarp();
        if (live) {
            if (count < 0) {
                const int last_block = p / kRatio;
                for (int j = lane; j < spans; j += 32) {
                    const int b0 = (s0 + j) * SpanBlocks;
                    unsigned m   = 0;
                    if (b0 + SpanBlocks - 1 <= last_block) {
                        m = (1u << SpanBlocks) - 1;
                    } else if (b0 <= last_block) {
                        m = (2u << (last_block - b0)) - 1;
                    }
                    masks[warp * kWindowSpans + j] = m;
                }
            } else {
                const int end_block = (s0 + spans) * SpanBlocks;
                while (cursor < count) {
                    const int i     = cursor + lane;
                    const int id    = i < count ? list[i] : INT_MAX;
                    const bool in   = i < count && id < end_block;
                    if (in) { atomicOr(&masks[warp * kWindowSpans + id / SpanBlocks - s0], 1u << (id % SpanBlocks)); }
                    const unsigned taken = __ballot_sync(kFull, in);
                    cursor += __popc(taken);
                    if (taken != kFull) { break; }
                }
                const int tail = (p + 1) / kRatio; // the incomplete block, when it holds tokens
                if (lane == 0 && (p + 1) % kRatio != 0 && tail / SpanBlocks >= s0 && tail / SpanBlocks < s0 + spans) {
                    atomicOr(&masks[warp * kWindowSpans + tail / SpanBlocks - s0], 1u << (tail % SpanBlocks));
                }
            }
        }
        __syncthreads();
        if (tid < kWindowSpans) {
            unsigned u = 0;
#pragma unroll
            for (int w = 0; w < kColumns; ++w) { u |= masks[w * kWindowSpans + tid]; }
            uni[tid]   = tid < spans ? u : 0u;
            pages[tid] = tid < spans ? table[((s0 + tid) * SpanTokens) >> kPagedKVPageShift] : 0;
        }
        __syncthreads();
        // Stages: consecutive spans whose union rows fit a stage (a span's union always does).
        if (tid == 0) {
            int total = 0, stages = 0, rows = 0;
            for (int j = 0; j < spans; ++j) {
                const int c = __popc(uni[j]);
                prefix[j]   = total;
                if (c == 0) { continue; }
                if (stages == 0 || rows + kRatio * c > L::Rows) {
                    stage_entry[stages] = total;
                    stage_span[stages]  = j;
                    ++stages;
                    rows = 0;
                }
                rows += kRatio * c;
                total += c;
            }
            stage_entry[stages] = total;
            stage_span[stages]  = spans;
            scalars[0]          = stages;
        }
        __syncthreads();
        if (tid < spans) {
            unsigned u = uni[tid];
            int e      = prefix[tid];
            while (u != 0) {
                entries[e++] = static_cast<std::uint16_t>((tid << 4) | (__ffs(u) - 1));
                u &= u - 1;
            }
        }
        __syncthreads();
        const int stages = scalars[0];

        // Gathers stage st's rows (its spans' union blocks in order) into buffer b as one cp.async group.
        const auto issue = [&](int st, int b) {
            unsigned char* k_s = smem + b * L::StageBytes;
            const int e0 = stage_entry[st], rows = kRatio * (stage_entry[st + 1] - e0);
            const auto source = [&](int r, int& page_row) {
                const int e     = entries[e0 + r / kRatio];
                const int j     = e >> 4;
                const int token = (s0 + j) * SpanTokens + (e & 15) * kRatio + r % kRatio;
                page_row        = token & kPagedKVPageMask;
                return j;
            };
            if constexpr (Shape::Packed) {
                // Each row's stored bytes in order at the front of its slot, and its side record.
                for (int i = tid; i < 2 * rows * kBf16pRowUnits; i += kThreads) {
                    const int role = i / (rows * kBf16pRowUnits), rest = i % (rows * kBf16pRowUnits);
                    const int r = rest / kBf16pRowUnits, c = rest % kBf16pRowUnits;
                    int page_row;
                    const int j = source(r, page_row);
                    int local;
                    const auto* plane = static_cast<const unsigned char*>(
                        role ? qsa_space_plane(spaces, v_pages, spaces.host_v, spaces.lent_v, pages[j], local)
                             : qsa_space_plane(spaces, k_pages, spaces.host_k, spaces.lent_k, pages[j], local));
                    const std::size_t at = static_cast<std::size_t>(kv_head + kv_heads * local) * kPagedKVPageSize + page_row;
                    cp_async<16, Cache::cg>(k_s + (role ? L::Values : 0) + r * Shape::KeyBytes + 16 * c,
                                            plane + at * kBf16pRowBytes + 16 * c);
                }
                for (int i = tid; i < 2 * rows; i += kThreads) {
                    const int r = i % rows, role = i / rows;
                    int page_row;
                    const int j = source(r, page_row);
                    int local;
                    const auto* plane = static_cast<const unsigned char*>(
                        role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, pages[j], local)
                             : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, pages[j], local));
                    const std::size_t at = static_cast<std::size_t>(kv_head + kv_heads * local) * kPagedKVPageSize + page_row;
                    cp_async<kBf16pSideBytes>(k_s + L::Sides + (role * L::Rows + r) * kBf16pSideBytes,
                                              plane + at * kBf16pSideBytes);
                }
            } else {
                for (int i = tid; i < rows * KChunks; i += kThreads) {
                    const int r = i / KChunks, c = i % KChunks;
                    int page_row;
                    const int j = source(r, page_row);
                    int local;
                    const auto* plane = static_cast<const unsigned char*>(
                        qsa_space_plane(spaces, k_pages, spaces.host_k, spaces.lent_k, pages[j], local));
                    const std::size_t at = static_cast<std::size_t>(kv_head + kv_heads * local) * kPagedKVPageSize + page_row;
                    cp_async<16, Cache::cg>(k_s + swizzled(r, Shape::KeyBytes, c), plane + at * Shape::KeyBytes + 16 * c);
                }
                for (int i = tid; i < rows * VChunks; i += kThreads) {
                    const int r = i / VChunks, c = i % VChunks;
                    int page_row;
                    const int j = source(r, page_row);
                    int local;
                    const auto* plane = static_cast<const unsigned char*>(
                        qsa_space_plane(spaces, v_pages, spaces.host_v, spaces.lent_v, pages[j], local));
                    const std::size_t at = static_cast<std::size_t>(kv_head + kv_heads * local) * kPagedKVPageSize + page_row;
                    cp_async<16, Cache::cg>(k_s + L::Values + swizzled(r, Shape::ValueBytes, c),
                                            plane + at * Shape::ValueBytes + 16 * c);
                }
                if constexpr (Shape::ScaleBytes > 0) {
                    for (int i = tid; i < 2 * rows; i += kThreads) {
                        const int r = i % rows, role = i / rows;
                        int page_row;
                        const int j = source(r, page_row);
                        int local;
                        const auto* plane = static_cast<const unsigned char*>(
                            role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, pages[j], local)
                                 : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, pages[j], local));
                        const std::size_t at = static_cast<std::size_t>(kv_head + kv_heads * local) * kPagedKVPageSize + page_row;
                        cp_async<Shape::ScaleBytes>(k_s + (role ? L::ValueScales : L::KeyScales) + r * Shape::ScaleBytes,
                                                    plane + at * Shape::ScaleBytes);
                    }
                }
            }
            cp_commit();
        };

        // One tile of the column: up to four of its blocks of span j (from its `ordinal`-th own block there) in
        // buffer b, whose first row of span j is `base`.
        const auto tile = [&](int b, int j, unsigned own, int ordinal, int base) {
            const unsigned char* k_s = smem + b * L::StageBytes;
            const unsigned u         = uni[j];
            const int span_token     = (s0 + j) * SpanTokens;
            // The stage row of key slot k (-1: the zero row).
            int my_row;
            {
                const int k = lane & 15;
                const int i = ordinal + (k >> 2);
                my_row      = -1;
                if (i < __popc(own)) {
                    const int bit   = static_cast<int>(__fns(own, 0, i + 1));
                    const int token = span_token + bit * kRatio + (k & 3);
                    if (token <= p) { my_row = base + kRatio * __popc(u & ((1u << bit) - 1u)) + (k & 3); }
                }
            }
            const int row_g  = __shfl_sync(kFull, my_row, gid);
            const int row_g8 = __shfl_sync(kFull, my_row, gid + 8);
            const int row_pv = __shfl_sync(kFull, my_row, (lane & 7) + 8 * (lane >> 4));
            const unsigned char* zk = zero;
            const unsigned char* zv = zero + Shape::KeyBytes;
            const unsigned char* zs = zero + Shape::KeyBytes + Shape::ValueBytes;
            const auto key_at = [&](int r, int chunk) {
                return r >= 0 ? k_s + swizzled(r, Shape::KeyBytes, chunk) : zk + 16 * chunk;
            };
            const auto value_at = [&](int r, int chunk) {
                return r >= 0 ? k_s + L::Values + swizzled(r, Shape::ValueBytes, chunk) : zv + 16 * chunk;
            };

            // Scores S^T [key][head]: c0/c1 key gid, heads 2 lid / 2 lid + 1; c2/c3 key gid + 8.
            float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (Shape::Int8) {
                const __half* ks_g  = reinterpret_cast<const __half*>(row_g >= 0 ? k_s + L::KeyScales + row_g * 8 : zs);
                const __half* ks_g8 = reinterpret_cast<const __half*>(row_g8 >= 0 ? k_s + L::KeyScales + row_g8 * 8 : zs);
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int c = 4 * grp + 2 * cc; // k steps c and c + 1 (chunks c, c + 1)
                        unsigned r0, r1, r2, r3;
                        ldmatrix_x4(r0, r1, r2, r3, smem_addr(key_at(my_row, c + (lane >> 4))));
                        unsigned lo0, hi0, lo1, hi1;
                        widen_codes(r0, lo0, hi0);
                        widen_codes(r1, lo1, hi1);
                        mma_f16(part[0], part[1], part[2], part[3], lo0, lo1, hi0, hi1, qf[c][0], qf[c][1]);
                        widen_codes(r2, lo0, hi0);
                        widen_codes(r3, lo1, hi1);
                        mma_f16(part[0], part[1], part[2], part[3], lo0, lo1, hi0, hi1, qf[c + 1][0], qf[c + 1][1]);
                    }
                    const float s0k = __half2float(ks_g[grp]), s8k = __half2float(ks_g8[grp]);
                    score[0] = __fmaf_rn(s0k, part[0], score[0]);
                    score[1] = __fmaf_rn(s0k, part[1], score[1]);
                    score[2] = __fmaf_rn(s8k, part[2], score[2]);
                    score[3] = __fmaf_rn(s8k, part[3], score[3]);
                }
            } else {
#pragma unroll
                for (int kb = 0; kb < 16; ++kb) {
                    unsigned r0, r1, r2, r3;
                    ldmatrix_x4(r0, r1, r2, r3, smem_addr(key_at(my_row, 2 * kb + (lane >> 4))));
                    mma_bf16(score[0], score[1], score[2], score[3], r0, r1, r2, r3, qf[kb][0], qf[kb][1]);
                }
            }

            // Online softmax over the tile's 16 keys (slots that are not the column's are masked).
            if (row_g < 0) { score[0] = score[1] = -CUDART_INF_F; }
            if (row_g8 < 0) { score[2] = score[3] = -CUDART_INF_F; }
            float bm_a = fmaxf(score[0], score[2]), bm_b = fmaxf(score[1], score[3]);
#pragma unroll
            for (int off = 4; off < 32; off <<= 1) {
                bm_a = fmaxf(bm_a, __shfl_xor_sync(kFull, bm_a, off));
                bm_b = fmaxf(bm_b, __shfl_xor_sync(kFull, bm_b, off));
            }
            const float nm_a = fmaxf(m_a, bm_a), nm_b = fmaxf(m_b, bm_b);
            const float alpha_a = m_a == -CUDART_INF_F ? 0.0f : exp2_approx((m_a - nm_a) * scale_l2);
            const float alpha_b = m_b == -CUDART_INF_F ? 0.0f : exp2_approx((m_b - nm_b) * scale_l2);
            m_a = nm_a;
            m_b = nm_b;
            const float base_a = nm_a * scale_l2, base_b = nm_b * scale_l2;
            const float p0 = exp2_approx(__fmaf_rn(score[0], scale_l2, -base_a));
            const float p1 = exp2_approx(__fmaf_rn(score[1], scale_l2, -base_b));
            const float p2 = exp2_approx(__fmaf_rn(score[2], scale_l2, -base_a));
            const float p3 = exp2_approx(__fmaf_rn(score[3], scale_l2, -base_b));
            l_a = __fmaf_rn(l_a, alpha_a, p0 + p2);
            l_b = __fmaf_rn(l_b, alpha_b, p1 + p3);
#pragma unroll
            for (int a = 0; a < 8; ++a) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    acc[a][h][0] *= alpha_a;
                    acc[a][h][1] *= alpha_b;
                    acc[a][h][2] *= alpha_a;
                    acc[a][h][3] *= alpha_b;
                }
            }

            if constexpr (Shape::Int8) {
                // Decoded values stay finite in FP16: a tile whose largest scale exceeds 256 decodes with its scales
                // divided by 2^shift and multiplies the probabilities by 2^shift (both exact).
                float own_scale = 0.0f;
                if (lane < 16) {
                    const __half* vs = reinterpret_cast<const __half*>(my_row >= 0 ? k_s + L::ValueScales + my_row * 8 : zs);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { own_scale = fmaxf(own_scale, fabsf(__half2float(vs[i]))); }
                }
                const float vmax = warp_max(own_scale, kFull);
                int shift        = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) { ++shift; }
                const float up      = ldexpf(1.0f, shift);
                const unsigned b0   = transpose_8x8(pack_f16x2(p0 * up, p1 * up));
                const unsigned b1   = transpose_8x8(pack_f16x2(p2 * up, p3 * up));
                const __half2 down  = __float2half2_rn(ldexpf(1.0f, -shift));
                // Value scales of keys 2 lid, 2 lid + 1, 2 lid + 8, 2 lid + 9.
                const int r0 = __shfl_sync(kFull, my_row, 2 * lid), r1 = __shfl_sync(kFull, my_row, 2 * lid + 1);
                const int r8 = __shfl_sync(kFull, my_row, 2 * lid + 8), r9 = __shfl_sync(kFull, my_row, 2 * lid + 9);
                const auto vscale = [&](int r) {
                    return reinterpret_cast<const __half*>(r >= 0 ? k_s + L::ValueScales + r * 8 : zs);
                };
                const __half* v0 = vscale(r0);
                const __half* v1 = vscale(r1);
                const __half* v8 = vscale(r8);
                const __half* v9 = vscale(r9);
#pragma unroll
                for (int cp = 0; cp < 8; ++cp) {
                    const int c   = 2 * cp;
                    const int grp = c / 4;
                    unsigned m0, m1, m2, m3;
                    ldmatrix_x4_t(m0, m1, m2, m3, smem_addr(value_at(row_pv, c + ((lane >> 3) & 1))));
                    const __half2 s01 = __hmul2(__halves2half2(v0[grp], v1[grp]), down);
                    const __half2 s89 = __hmul2(__halves2half2(v8[grp], v9[grp]), down);
                    unsigned e0, o0, e1, o1, e2, o2, e3, o3;
                    decode_values(m0, s01, e0, o0);
                    decode_values(m1, s01, e1, o1);
                    decode_values(m2, s89, e2, o2);
                    decode_values(m3, s89, e3, o3);
                    mma_f16(acc[cp][0][0], acc[cp][0][1], acc[cp][0][2], acc[cp][0][3], e0, e1, e2, e3, b0, b1);
                    mma_f16(acc[cp][1][0], acc[cp][1][1], acc[cp][1][2], acc[cp][1][3], o0, o1, o2, o3, b0, b1);
                }
            } else {
                const unsigned b0 = transpose_8x8(pack_f16x2(p0, p1));
                const unsigned b1 = transpose_8x8(pack_f16x2(p2, p3));
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    unsigned m0, m1, m2, m3;
                    ldmatrix_x4_t(m0, m1, m2, m3, smem_addr(value_at(row_pv, 2 * nt + ((lane >> 3) & 1))));
                    float* a = acc[nt >> 1][nt & 1];
                    mma_f16(a[0], a[1], a[2], a[3], m0, m1, m2, m3, b0, b1);
                }
            }
        };

        // The column's tiles of stage st.
        const auto compute = [&](int st, int b) {
            if (!live) { return; }
            const int e0 = stage_entry[st];
            for (int j = stage_span[st]; j < stage_span[st + 1]; ++j) {
                const unsigned own = masks[warp * kWindowSpans + j];
                if (own == 0u) { continue; }
                const int base = kRatio * (prefix[j] - e0);
                const int nb   = __popc(own);
                for (int ordinal = 0; ordinal < nb; ordinal += 4) { tile(b, j, own, ordinal, base); }
            }
        };

        // Packed BF16: stage st's rows rewritten in place as the bf16 storage's (every lane reads its row's code
        // bytes, nibbles and side record before any lane writes), a row a warp at a time.
        const auto expand = [&](int st, int b) {
            if constexpr (Shape::Packed) {
                unsigned char* k_s = smem + b * L::StageBytes;
                const int rows     = kRatio * (stage_entry[st + 1] - stage_entry[st]);
                for (int item = warp; item < 2 * rows; item += kColumns) {
                    const int role = item & 1, r = item >> 1;
                    unsigned char* at  = k_s + (role ? L::Values : 0) + r * Shape::KeyBytes;
                    const uint2 side   = *reinterpret_cast<const uint2*>(k_s + L::Sides + (role * L::Rows + r) * kBf16pSideBytes);
                    const uint2 code   = *reinterpret_cast<const uint2*>(at + 8 * lane);
                    const unsigned nib = *reinterpret_cast<const unsigned*>(at + kBf16pNibbles + 4 * lane);
                    const uint4 value  = role ? bf16p_decode_regs_f16(code, nib, side, lane) : bf16p_decode_regs(code, nib, side, lane);
                    __syncwarp();
                    *reinterpret_cast<uint4*>(k_s + (role ? L::Values : 0) + swizzled(r, Shape::KeyBytes, lane)) = value;
                    __syncwarp();
                }
                __syncthreads();
            }
        };

        if (stages > 0) { issue(0, 0); }
        for (int st = 0; st < stages; ++st) {
            if constexpr (Shape::Stages == 2) {
                if (st + 1 < stages) {
                    issue(st + 1, (st + 1) & 1);
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();
                expand(st, st & 1);
                compute(st, st & 1);
                __syncthreads();
            } else {
                cp_wait<0>();
                __syncthreads();
                expand(st, 0);
                compute(st, 0);
                __syncthreads();
                if (st + 1 < stages) { issue(st + 1, 0); }
            }
        }
    }

    if (!live) { return; }
    l_a += __shfl_xor_sync(kFull, l_a, 4);
    l_a += __shfl_xor_sync(kFull, l_a, 8);
    l_a += __shfl_xor_sync(kFull, l_a, 16);
    l_b += __shfl_xor_sync(kFull, l_b, 4);
    l_b += __shfl_xor_sync(kFull, l_b, 8);
    l_b += __shfl_xor_sync(kFull, l_b, 16);
    bf16* out_a = out + (static_cast<std::size_t>(t) * heads + kv_head * kGroup + 2 * lid) * kD;
    bf16* out_b = out_a + kD;
    const auto normalized = [](float x, float l) { return l > 0.0f ? x / l : 0.0f; };
    if constexpr (Shape::Int8) {
#pragma unroll
        for (int cp = 0; cp < 8; ++cp) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int d = 32 * cp + 16 * half + 2 * gid;
                *reinterpret_cast<__nv_bfloat162*>(out_a + d) = __floats2bfloat162_rn(
                    normalized(acc[cp][0][2 * half], l_a), normalized(acc[cp][1][2 * half], l_a));
                *reinterpret_cast<__nv_bfloat162*>(out_b + d) = __floats2bfloat162_rn(
                    normalized(acc[cp][0][2 * half + 1], l_b), normalized(acc[cp][1][2 * half + 1], l_b));
            }
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const float* a = acc[nt >> 1][nt & 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = normalized(a[j], (j & 1) ? l_b : l_a);
                const float y = __shfl_xor_sync(kFull, x, 4);
                if ((gid & 1) == 0) {
                    const int d = 16 * nt + gid + 8 * (j >> 1);
                    *reinterpret_cast<__nv_bfloat162*>(((j & 1) ? out_b : out_a) + d) = __floats2bfloat162_rn(x, y);
                }
            }
        }
    }
}

template <KvCacheStorage Storage>
void launch_shared(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch, const QsaGeometry& g, float scale,
                   const std::int32_t* selected, const std::int32_t* counts, Tensor& out, cudaStream_t stream) {
    constexpr int bytes = SharedLayout<Storage>::Bytes;
    static const cudaError_t configured =
        cudaFuncSetAttribute(qsa_prompt_shared_kernel<Storage>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (configured != cudaSuccess) { throw std::runtime_error("qsa prompt (shared): cannot reserve shared memory"); }
    const int groups_per_row = (batch.width + kColumns - 1) / kColumns;
    const int total_groups   = groups_per_row * batch.batch;
    const dim3 grid(static_cast<unsigned>(total_groups), static_cast<unsigned>(g.kv_heads));
    qsa_prompt_shared_kernel<Storage><<<grid, kThreads, bytes, stream>>>(
        static_cast<const bf16*>(q.data), g.heads, g.kv_heads, layer.kv.k_pages.data, layer.kv.v_pages.data,
        layer.kv.k_scale_pages.data, layer.kv.v_scale_pages.data, static_cast<const std::int32_t*>(batch.block_tables.data),
        batch.block_tables.ne[0], static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.positions.data), batch.width, groups_per_row, total_groups, selected,
        counts, g.budget / g.ratio, scale, static_cast<bf16*>(out.data), layer.spaces, kSharedBelow);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa prompt attention (shared): ") + cudaGetErrorString(error));
    }
}

std::atomic<int>& shared_forced() {
    static std::atomic<int> state{-1};
    return state;
}

} // namespace

bool qsa_prompt_shared_supported(const QsaKVLayer& layer, const QsaGeometry& geometry) {
    if (shared_forced().load(std::memory_order_relaxed) == 0) { return false; }
    const bool storage = layer.kv.storage == KvCacheStorage::Int8Group64 ||
                         layer.kv.storage == KvCacheStorage::BFloat16 || layer.kv.storage == KvCacheStorage::Bf16Packed;
    return storage && geometry.head_dim == kD && geometry.kv_heads > 0 &&
           geometry.heads == kGroup * geometry.kv_heads && geometry.ratio == kRatio;
}

void qsa_prompt_shared_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                                 const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                                 const std::int32_t* counts, Tensor& out, cudaStream_t stream) {
    // The columns before kSharedBelow here, the others on column8 (each kernel skips the other's columns).
    if (layer.kv.storage == KvCacheStorage::Int8Group64) {
        launch_shared<KvCacheStorage::Int8Group64>(q, layer, batch, geometry, scale, selected, counts, out, stream);
    } else if (layer.kv.storage == KvCacheStorage::Bf16Packed) {
        launch_shared<KvCacheStorage::Bf16Packed>(q, layer, batch, geometry, scale, selected, counts, out, stream);
    } else {
        launch_shared<KvCacheStorage::BFloat16>(q, layer, batch, geometry, scale, selected, counts, out, stream);
    }
    qsa_prompt_column8_attention(q, layer, batch, geometry, scale, selected, counts, out, stream, kSharedBelow);
}

void qsa_prompt_shared_force(int variant) {
    if (variant < -1 || variant > 0) { throw std::invalid_argument("qsa_prompt_shared_force: -1 or 0"); }
    shared_forced().store(variant, std::memory_order_relaxed);
}

int qsa_prompt_shared_forced() { return shared_forced().load(std::memory_order_relaxed); }

} // namespace infernix::ops::detail
