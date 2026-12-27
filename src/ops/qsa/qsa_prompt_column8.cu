// QSA prompt attention for 8 query heads a KV head, one CTA per (column, KV head) (see qsa_prompt.h).
//
// The per-column kernel's structure (qsa_prompt.cu): each warp sweeps its own 16-token tiles of the column's
// attended list (tile i: attended tokens 16 i .. 16 i + 15, the decode kernel's order), gathered by cp.async into
// its own stage, with its own online softmax, and the CTA merges its warps' (max, sum, output) in warp order. The
// MMA mapping is NInfer's for 8 heads a KV head (qsa_shared_kv, src/ops/softmax_attention/qsa/sparse_gqa/, Apache
// License 2.0): keys on the 16 rows of m16n8k16 and the 8 heads on n = 8, P x V over the transposed values, so no
// MMA row is padding (the per-column kernel pads the 8 heads to 16 rows). A column's bits depend on its own list
// only, so the prompt route stays width-invariant.
// The arithmetic is the per-column kernel's: Q in FP16 (rotated into the keys' Hadamard domain for INT8 KV; BF16 for
// BF16 keys), INT8 codes widened exactly with their group scales applied to the FP32 partial of each group, FP32
// online-softmax statistics, P x V of FP16 probabilities by FP16 values (INT8 codes times their scale) into FP32
// accumulators, the warps merged in FP32.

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

#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kD         = 256;
constexpr int kGroup     = 8;  // query heads a KV head
constexpr int kTile      = 16; // keys a tile
constexpr unsigned kFull = 0xffffffffu;

template <KvCacheStorage Storage>
struct ColumnShape;
template <>
struct ColumnShape<KvCacheStorage::Int8Group64> {
    static constexpr bool Int8      = true;
    static constexpr bool Packed    = false;
    static constexpr int RowBytes   = kD;
    static constexpr int ScaleBytes = 8;
    static constexpr int Warps      = 4;
    // Two CTAs an SM; the query rows keep their own region, so the first tile's gather overlaps them.
    static constexpr bool QueryInStage = false;
    static constexpr int MinBlocks     = 2;
};
template <>
struct ColumnShape<KvCacheStorage::BFloat16> {
    static constexpr bool Int8      = false;
    static constexpr bool Packed    = false;
    static constexpr int RowBytes   = 2 * kD;
    static constexpr int ScaleBytes = 0;
    static constexpr int Warps      = 2;
    // The query rows pass through the stage area, so three CTAs (six warps) fit an SM.
    static constexpr bool QueryInStage = true;
    static constexpr int MinBlocks     = 3;
};
// Packed BF16: each row's 384 bytes gather into the front of its bf16 row slot with its side record, then the warp
// rewrites its stage in place as the bf16 storage holds it, so from there on the bits are the bf16 storage's.
template <>
struct ColumnShape<KvCacheStorage::Bf16Packed> : ColumnShape<KvCacheStorage::BFloat16> {
    static constexpr bool Packed    = true;
    static constexpr int MinBlocks  = 2; // the side records outgrow a third CTA
};

// One warp stage: [K rows | V rows | K scales | V scales | K sides | V sides], 16 tokens each.
template <KvCacheStorage Storage>
struct ColumnStage {
    using Shape                      = ColumnShape<Storage>;
    static constexpr int Values      = kTile * Shape::RowBytes;
    static constexpr int KeyScales   = 2 * kTile * Shape::RowBytes;
    static constexpr int ValueScales = KeyScales + kTile * Shape::ScaleBytes;
    static constexpr int Sides       = ValueScales + kTile * Shape::ScaleBytes;
    static constexpr int Bytes       = Sides + (Shape::Packed ? 2 * kTile * kBf16pSideBytes : 0);
    static_assert(Bytes % 16 == 0);
};

// Shared memory: the query rows, then the warps' stages; after the sweep, the merge rows ([8][256] FP32) and every
// warp's (max, sum) per head over the stages.
template <KvCacheStorage Storage, int Stages>
__host__ __device__ constexpr int column_smem_bytes() {
    constexpr int warps  = ColumnShape<Storage>::Warps;
    constexpr int stages = warps * Stages * ColumnStage<Storage>::Bytes;
    constexpr int merge  = (kGroup * kD + warps * kGroup * 2) * 4;
    constexpr int query  = kGroup * 2 * kD;
    constexpr int area   = stages > merge ? stages : merge;
    if constexpr (ColumnShape<Storage>::QueryInStage) {
        return area > query ? area : query;
    } else {
        return query + area;
    }
}

__device__ __forceinline__ unsigned transpose_8x8(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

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

__device__ __forceinline__ int int8_query_position(int d) {
    const int local = d & 15;
    const int p     = ((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1);
    return (d & ~15) + p;
}

__device__ __forceinline__ int swizzled(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

// The attended token at index i of a column's list (selected blocks ascending, then the incomplete block's
// positions; every token 0..p while dense).
__device__ __forceinline__ int attended_token(int i, int count, const std::int32_t* list, int ratio, int p) {
    if (count < 0) { return i; }
    const int block_tokens = count * ratio;
    if (i < block_tokens) { return list[i / ratio] * ratio + i % ratio; }
    return (p + 1) / ratio * ratio + (i - block_tokens);
}

template <KvCacheStorage Storage, int Stages>
__global__ void __launch_bounds__(ColumnShape<Storage>::Warps * 32, Stages == 1 ? ColumnShape<Storage>::MinBlocks : 1)
    qsa_prompt_column8_kernel(const bf16* __restrict__ q, int heads, int kv_heads, const void* __restrict__ k_pages,
                              const void* __restrict__ v_pages, const void* __restrict__ k_scales,
                              const void* __restrict__ v_scales, const std::int32_t* __restrict__ tables,
                              int table_stride, const std::int32_t* __restrict__ table_rows,
                              const std::int32_t* __restrict__ positions, int width, int ratio,
                              const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
                              int top_blocks, float scale, bf16* __restrict__ out, QsaPageSpaces spaces, int below) {
    using Shape           = ColumnShape<Storage>;
    using S               = ColumnStage<Storage>;
    constexpr int Warps   = Shape::Warps;
    constexpr int Threads = Warps * 32;
    constexpr float Log2E = 1.4426950408889634074f;
    extern __shared__ __align__(16) unsigned char smem[];

    // Later columns attend more keys: they run first.
    const int t       = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int p     = positions[t];
    const int count = counts != nullptr ? counts[t] : -1;
    if (p < below) { return; } // the shared-stage kernel's column (qsa_prompt_shared.cu)
    const int total = count < 0 ? p + 1 : count * ratio + (p + 1) % ratio;
    const int tiles = (total + kTile - 1) / kTile;
    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[t / width]) * table_stride;
    const std::int32_t* list  = selected + static_cast<std::size_t>(t) * top_blocks;
    unsigned char* q_s    = smem;
    constexpr int Area    = Shape::QueryInStage ? 0 : kGroup * 2 * kD; // the stages' and merge rows' offset
    unsigned char* stages = smem + Area + warp * Stages * S::Bytes;

    struct Located {
        bool valid;
        int token, id;
    };
    // Lane l's row l % 16 of tile i.
    const auto locate = [&](int i) {
        const int index  = i * kTile + (lane & 15);
        const bool valid = index < total;
        const int token  = valid ? attended_token(index, count, list, ratio, p) : 0;
        return Located{valid, token, table[token >> kPagedKVPageShift]};
    };
    // Gathers the located tile into stage s as one cp.async group; rows past the list are zero-filled.
    const auto issue = [&](const Located& at, int s) {
        unsigned char* k_s = stages + s * S::Bytes;
        const int row      = lane & 15;
        int page;
        const auto* k_plane =
            static_cast<const unsigned char*>(qsa_space_plane(spaces, k_pages, spaces.host_k, spaces.lent_k, at.id, page));
        const auto* v_plane =
            static_cast<const unsigned char*>(qsa_space_plane(spaces, v_pages, spaces.host_v, spaces.lent_v, at.id, page));
        const std::size_t row_at =
            static_cast<std::size_t>(kv_head + kv_heads * page) * kPagedKVPageSize + (at.token & kPagedKVPageMask);
        constexpr int Chunks = Shape::Packed ? kBf16pRowUnits : Shape::RowBytes / 16;
        constexpr int Stored = Shape::Packed ? kBf16pRowBytes : Shape::RowBytes;
        const auto own_k     = reinterpret_cast<unsigned long long>(k_plane + row_at * Stored);
        const auto own_v     = reinterpret_cast<unsigned long long>(v_plane + row_at * Stored);
#pragma unroll
        for (int j = 0; j < kTile * Chunks / 32; ++j) {
            const int chunk = lane + 32 * j;
            const int r = chunk / Chunks, c = chunk % Chunks;
            const bool ok  = __shfl_sync(kFull, static_cast<int>(at.valid), r) != 0;
            const auto* ks = reinterpret_cast<const unsigned char*>(__shfl_sync(kFull, own_k, r));
            const auto* vs = reinterpret_cast<const unsigned char*>(__shfl_sync(kFull, own_v, r));
            const int dst  = Shape::Packed ? r * Shape::RowBytes + 16 * c : swizzled(r, Shape::RowBytes, c);
            cp_async_zfill<16, Cache::cg>(k_s + dst, ks + 16 * c, ok ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(k_s + S::Values + dst, vs + 16 * c, ok ? 16 : 0);
        }
        // Lanes 0-15 gather their row's key scales (side record), lanes 16-31 its value scales.
        const int role = lane >> 4;
        if constexpr (Shape::ScaleBytes > 0 || Shape::Packed) {
            int scale_page;
            const auto* base = static_cast<const unsigned char*>(
                role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, at.id, scale_page)
                     : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, at.id, scale_page));
            if constexpr (Shape::Packed) {
                cp_async_zfill<kBf16pSideBytes>(k_s + S::Sides + (role * kTile + row) * kBf16pSideBytes,
                                                base + row_at * kBf16pSideBytes, at.valid ? kBf16pSideBytes : 0);
            } else {
                cp_async_zfill<Shape::ScaleBytes>(k_s + (role ? S::ValueScales : S::KeyScales) + row * Shape::ScaleBytes,
                                                  base + row_at * Shape::ScaleBytes, at.valid ? Shape::ScaleBytes : 0);
            }
        }
        cp_commit();
    };
    // Packed BF16: stage s's rows rewritten in place as the bf16 storage's, a token's key and value rows a step.
    const auto expand = [&](int s) {
        if constexpr (Shape::Packed) {
            unsigned char* k_s = stages + s * S::Bytes;
            unsigned char* v_s = k_s + S::Values;
#pragma unroll 1
            for (int r = 0; r < kTile; ++r) {
                const unsigned char* k_at = k_s + r * Shape::RowBytes;
                const unsigned char* v_at = v_s + r * Shape::RowBytes;
                const uint2 k_side   = *reinterpret_cast<const uint2*>(k_s + S::Sides + r * kBf16pSideBytes);
                const uint2 v_side   = *reinterpret_cast<const uint2*>(k_s + S::Sides + (kTile + r) * kBf16pSideBytes);
                const uint2 k_code   = *reinterpret_cast<const uint2*>(k_at + 8 * lane);
                const uint2 v_code   = *reinterpret_cast<const uint2*>(v_at + 8 * lane);
                const unsigned k_nib = *reinterpret_cast<const unsigned*>(k_at + kBf16pNibbles + 4 * lane);
                const unsigned v_nib = *reinterpret_cast<const unsigned*>(v_at + kBf16pNibbles + 4 * lane);
                const uint4 k_out    = bf16p_decode_regs(k_code, k_nib, k_side, lane);
                const uint4 v_out    = bf16p_decode_regs_f16(v_code, v_nib, v_side, lane);
                __syncwarp();
                *reinterpret_cast<uint4*>(k_s + swizzled(r, Shape::RowBytes, lane)) = k_out;
                *reinterpret_cast<uint4*>(v_s + swizzled(r, Shape::RowBytes, lane)) = v_out;
            }
            __syncwarp();
        }
    };

    // Query rows (rotated into the keys' Hadamard domain for INT8 KV), FP16 in the key code's k-step order (BF16 for
    // BF16 keys), into registers as the B fragments of the 16 k steps.
    for (int h = warp; h < kGroup; h += Warps) {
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
    // The first tile's gather overlaps the query rows' barrier (after it, when the rows pass through the stages).
    unsigned qf[16][2];
    const auto load_query = [&] {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            ldmatrix_x4(qf[2 * s][0], qf[2 * s][1], qf[2 * s + 1][0], qf[2 * s + 1][1],
                        smem_addr(q_s + swizzled(lane & 7, 2 * kD, 4 * s + (lane >> 3))));
        }
    };
    if constexpr (Shape::QueryInStage) {
        __syncthreads();
        load_query();
        __syncthreads();
    }
    if (warp < tiles) {
        issue(locate(warp), 0);
    }
    if constexpr (!Shape::QueryInStage) {
        __syncthreads();
        load_query();
    }

    // O^T accumulators: INT8, [chunk pair][even, odd dims][4] (rows: dimensions 32 cp + 2 gid (+ 16), + 1 for the odd
    // tile; columns: heads 2 lid, 2 lid + 1); BF16, [16-dimension tile][4] in the same 64 registers.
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
    const int k_row = lane & 15, pv_row = (lane & 7) + 8 * (lane >> 4);

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f; // the current tile's probabilities
    // Tile i's scores and online-softmax update from stage s.
    const auto compute_scores = [&](int i, int s = 0) {
        const unsigned char* k_s = stages + s * S::Bytes;
        // Scores S^T [key][head]: c0/c1 key gid, heads 2 lid / 2 lid + 1; c2/c3 key gid + 8.
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Shape::Int8) {
            const __half* ks = reinterpret_cast<const __half*>(k_s + S::KeyScales);
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int c = 4 * grp + 2 * cc;
                    unsigned r0, r1, r2, r3;
                    ldmatrix_x4(r0, r1, r2, r3, smem_addr(k_s + swizzled(k_row, kD, c + (lane >> 4))));
                    unsigned lo0, hi0, lo1, hi1;
                    widen_codes(r0, lo0, hi0);
                    widen_codes(r1, lo1, hi1);
                    mma_f16(part[0], part[1], part[2], part[3], lo0, lo1, hi0, hi1, qf[c][0], qf[c][1]);
                    widen_codes(r2, lo0, hi0);
                    widen_codes(r3, lo1, hi1);
                    mma_f16(part[0], part[1], part[2], part[3], lo0, lo1, hi0, hi1, qf[c + 1][0], qf[c + 1][1]);
                }
                const float s0k = __half2float(ks[gid * 4 + grp]), s8k = __half2float(ks[(gid + 8) * 4 + grp]);
                score[0] = __fmaf_rn(s0k, part[0], score[0]);
                score[1] = __fmaf_rn(s0k, part[1], score[1]);
                score[2] = __fmaf_rn(s8k, part[2], score[2]);
                score[3] = __fmaf_rn(s8k, part[3], score[3]);
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 16; ++kb) {
                unsigned r0, r1, r2, r3;
                ldmatrix_x4(r0, r1, r2, r3, smem_addr(k_s + swizzled(k_row, Shape::RowBytes, 2 * kb + (lane >> 4))));
                mma_bf16(score[0], score[1], score[2], score[3], r0, r1, r2, r3, qf[kb][0], qf[kb][1]);
            }
        }

        // Online softmax over the tile's 16 keys (keys past the list are masked).
        if (i * kTile + gid >= total) { score[0] = score[1] = -CUDART_INF_F; }
        if (i * kTile + gid + 8 >= total) { score[2] = score[3] = -CUDART_INF_F; }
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
        p0 = exp2_approx(__fmaf_rn(score[0], scale_l2, -base_a));
        p1 = exp2_approx(__fmaf_rn(score[1], scale_l2, -base_b));
        p2 = exp2_approx(__fmaf_rn(score[2], scale_l2, -base_a));
        p3 = exp2_approx(__fmaf_rn(score[3], scale_l2, -base_b));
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
    };
    // P x V of the current tile over stage s's values.
    const auto compute_values = [&](int s = 0) {
        const unsigned char* k_s = stages + s * S::Bytes;
        const unsigned char* v_s = k_s + S::Values;
        if constexpr (Shape::Int8) {
            // Decoded values stay finite in FP16: a tile whose largest scale exceeds 256 decodes with its scales
            // divided by 2^shift and multiplies the probabilities by 2^shift (both exact).
            const __half* vs = reinterpret_cast<const __half*>(k_s + S::ValueScales);
            const __half2 pair = load_vec<__half2>(&vs[2 * lane]);
            const float vmax   = warp_max(fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair))), kFull);
            int shift          = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) { ++shift; }
            const float up     = ldexpf(1.0f, shift);
            const unsigned b0  = transpose_8x8(pack_f16x2(p0 * up, p1 * up));
            const unsigned b1  = transpose_8x8(pack_f16x2(p2 * up, p3 * up));
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));
#pragma unroll
            for (int cp = 0; cp < 8; ++cp) {
                const int c   = 2 * cp;
                const int grp = c / 4;
                unsigned m0, m1, m2, m3;
                ldmatrix_x4_t(m0, m1, m2, m3, smem_addr(v_s + swizzled(pv_row, kD, c + ((lane >> 3) & 1))));
                const __half2 s01 = __hmul2(__halves2half2(vs[(2 * lid) * 4 + grp], vs[(2 * lid + 1) * 4 + grp]), down);
                const __half2 s89 = __hmul2(__halves2half2(vs[(2 * lid + 8) * 4 + grp], vs[(2 * lid + 9) * 4 + grp]), down);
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
                ldmatrix_x4_t(m0, m1, m2, m3, smem_addr(v_s + swizzled(pv_row, Shape::RowBytes, 2 * nt + ((lane >> 3) & 1))));
                float* a = acc[nt >> 1][nt & 1];
                mma_f16(a[0], a[1], a[2], a[3], m0, m1, m2, m3, b0, b1);
            }
        }
    };
    const auto compute = [&](int i, int s) {
        compute_scores(i, s);
        compute_values(s);
    };

    if constexpr (Stages == 1) {
        // Two CTAs an SM: the other CTA's warps hide each tile's gather.
        for (int i = warp; i < tiles; i += Warps) {
            if (i != warp) { issue(locate(i), 0); }
            cp_wait<0>();
            __syncwarp();
            expand(0);
            compute(i, 0);
            __syncwarp();
        }
    } else {
        int s = 0;
        for (int i = warp; i < tiles; i += Warps) {
            if (i + Warps < tiles) {
                issue(locate(i + Warps), s ^ 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            expand(s);
            compute(i, s);
            __syncwarp();
            s ^= 1;
        }
    }
    cp_wait<0>();

    // Merge the warps in warp order: every warp publishes its (max, sum) per head, then the warps add their scaled
    // unnormalized rows into one FP32 buffer in turn (fma per element in warp order, skipping a warp without keys).
    l_a += __shfl_xor_sync(kFull, l_a, 4);
    l_a += __shfl_xor_sync(kFull, l_a, 8);
    l_a += __shfl_xor_sync(kFull, l_a, 16);
    l_b += __shfl_xor_sync(kFull, l_b, 4);
    l_b += __shfl_xor_sync(kFull, l_b, 8);
    l_b += __shfl_xor_sync(kFull, l_b, 16);
    __syncthreads();
    float* rows  = reinterpret_cast<float*>(smem + Area); // [kGroup][kD]
    float* stats = rows + kGroup * kD;                              // [Warps][kGroup][2]
    if (gid == 0) {
        stats[(warp * kGroup + 2 * lid) * 2]         = m_a;
        stats[(warp * kGroup + 2 * lid) * 2 + 1]     = l_a;
        stats[(warp * kGroup + 2 * lid + 1) * 2]     = m_b;
        stats[(warp * kGroup + 2 * lid + 1) * 2 + 1] = l_b;
    }
    __syncthreads();
    const auto head_max = [&](int h) {
        float m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { m = fmaxf(m, stats[(w * kGroup + h) * 2]); }
        return m;
    };
    const float f_a = m_a == -CUDART_INF_F ? 0.0f : exp2_approx((m_a - head_max(2 * lid)) * scale_l2);
    const float f_b = m_b == -CUDART_INF_F ? 0.0f : exp2_approx((m_b - head_max(2 * lid + 1)) * scale_l2);
    for (int w = 0; w < Warps; ++w) {
        if (warp == w) {
#pragma unroll
            for (int a = 0; a < 8; ++a) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int h = 2 * lid + (j & 1);
                        const int d = Shape::Int8 ? 32 * a + 16 * (j >> 1) + 2 * gid + b : 16 * (2 * a + b) + gid + 8 * (j >> 1);
                        const bool live = ((j & 1) ? m_b : m_a) != -CUDART_INF_F;
                        float& r        = rows[h * kD + d];
                        if (w == 0) {
                            r = live ? __fmaf_rn((j & 1) ? f_b : f_a, acc[a][b][j], 0.0f) : 0.0f;
                        } else if (live) {
                            r = __fmaf_rn((j & 1) ? f_b : f_a, acc[a][b][j], r);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int e = tid; e < kGroup * kD / 2; e += Threads) {
        const int h = (2 * e) / kD, d = (2 * e) % kD;
        const float m = head_max(h);
        float l       = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const float mw = stats[(w * kGroup + h) * 2];
            if (mw == -CUDART_INF_F) { continue; }
            l = __fmaf_rn(exp2_approx((mw - m) * scale_l2), stats[(w * kGroup + h) * 2 + 1], l);
        }
        const float x = l > 0.0f ? rows[h * kD + d] / l : 0.0f;
        const float y = l > 0.0f ? rows[h * kD + d + 1] / l : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<std::size_t>(t) * heads + kv_head * kGroup + h) * kD + d) =
            __floats2bfloat162_rn(x, y);
    }
}

template <KvCacheStorage Storage>
void launch_column8(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch, const QsaGeometry& g, float scale,
                    const std::int32_t* selected, const std::int32_t* counts, Tensor& out, cudaStream_t stream, int below) {
    const auto run = [&]<int Stages>() {
        constexpr int bytes = column_smem_bytes<Storage, Stages>();
        static_assert(bytes <= 99 * 1024, "one CTA's shared memory on sm_120");
        static const cudaError_t configured = cudaFuncSetAttribute(
            qsa_prompt_column8_kernel<Storage, Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (configured != cudaSuccess) { throw std::runtime_error("qsa prompt (column8): cannot reserve shared memory"); }
        const dim3 grid(static_cast<unsigned>(q.ne[2]), static_cast<unsigned>(g.kv_heads));
        qsa_prompt_column8_kernel<Storage, Stages><<<grid, ColumnShape<Storage>::Warps * 32, bytes, stream>>>(
            static_cast<const bf16*>(q.data), g.heads, g.kv_heads, layer.kv.k_pages.data, layer.kv.v_pages.data,
            layer.kv.k_scale_pages.data, layer.kv.v_scale_pages.data,
            static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0],
            static_cast<const std::int32_t*>(batch.table_rows.data), static_cast<const std::int32_t*>(batch.positions.data),
            batch.width, g.ratio, selected, counts, g.budget / g.ratio, scale, static_cast<bf16*>(out.data), layer.spaces, below);
    };
    static const int sms = [] {
        int device = 0, count = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || count <= 0) {
            throw std::runtime_error("qsa prompt (column8): cannot query the multiprocessor count");
        }
        return count;
    }();
    // One stage where two CTAs fit an SM and the call fills a wave of them; two stages otherwise.
    constexpr bool two_ctas = ColumnShape<Storage>::MinBlocks * (column_smem_bytes<Storage, 1>() + 1024) <= 100 * 1024;
    if (two_ctas && q.ne[2] * g.kv_heads >= sms) {
        run.template operator()<1>();
    } else {
        run.template operator()<2>();
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa prompt attention (column8): ") + cudaGetErrorString(error));
    }
}

} // namespace

void qsa_prompt_column8_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                                  const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                                  const std::int32_t* counts, Tensor& out, cudaStream_t stream, int below) {
    if (layer.kv.storage == KvCacheStorage::Int8Group64) {
        launch_column8<KvCacheStorage::Int8Group64>(q, layer, batch, geometry, scale, selected, counts, out, stream, below);
    } else if (layer.kv.storage == KvCacheStorage::Bf16Packed) {
        launch_column8<KvCacheStorage::Bf16Packed>(q, layer, batch, geometry, scale, selected, counts, out, stream, below);
    } else {
        launch_column8<KvCacheStorage::BFloat16>(q, layer, batch, geometry, scale, selected, counts, out, stream, below);
    }
}

} // namespace infernix::ops::detail
