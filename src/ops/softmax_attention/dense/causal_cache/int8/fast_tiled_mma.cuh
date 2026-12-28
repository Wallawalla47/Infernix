#pragma once

// Fast INT8-cache causal prompt kernel for the registered head geometries, selected per launch by
// CausalAttentionExecutionEnvelope::fast_prompt_kernel in place of the tiled kernel in
// tiled_mma.cuh. The model selects it for INT8 KV unless --use-original-int8-prefill-kernel asks
// for the tiled kernel.
//
//   * Each warp owns 16 query rows of one head for the whole key sweep (eight warps per CTA, or
//     four for launches too narrow to occupy every SM with 128-row CTAs), so
//     scores, probabilities and the D256 output accumulator never leave registers and no warp
//     waits for another between QK and PV. The only CTA barrier is the one that publishes a key
//     tile.
//   * Q and cached K use the same fixed register-only D256 rotation before their private G64
//     encoders; QK stays INT8 through m16n8k32.s8 Tensor Cores with the per-group scales applied
//     in FP32.
//   * K and V codes are double-buffered as raw INT8 pages (one 64-key page per tile). V is decoded
//     in registers: ldmatrix.trans on byte pairs yields, per lane, two adjacent keys for two
//     adjacent dimensions, which is exactly one FP16 B fragment for an even-dimension and an
//     odd-dimension n8 tile. Codes widen exactly to FP16 and receive their represented FP16 group
//     scale once.
//   * PV runs FP16 Tensor Cores with FP16 accumulation over the 64 keys of a tile, promoted into
//     the FP32 output accumulator once per tile. Every probability is at most one, so a partial is
//     bounded by 64 * 127 * max_scale; a tile whose largest V scale could exceed the FP16 range
//     decodes V with its scales divided by an exact power of two and multiplies the partial back.
//   * The 8-bit PV form (Pv8, CausalAttentionExecutionEnvelope::fast_prompt_pv8) instead runs PV
//     on u8 x s8 Tensor Cores with exact INT32 accumulation over the stored V codes, which are
//     never decoded. Per 64-dimension V group it scales each FP16 probability by its key's group
//     scale and rounds the products to u8 codes against their row maximum over the tile
//     (255 = that maximum); the INT32 partial times that row's step joins the FP32 accumulator.
//     The k32 MMA consumes each lane's own QK keys in a fixed permuted key order, matched by the
//     V fragments, so no probability crosses lanes.
//   * The 16-bit query form (Q16, CausalAttentionExecutionEnvelope::query16) keeps each query group as 16-bit integers against its largest value, split into
//     two INT8 limbs (256 hi + lo) that run on the same Tensor Cores: hi products, a shift by 8, lo products, one exact INT32. The second limb's 32 KiB come
//     from the stages: K and V have one buffer each and take turns, V loading while the CTA works on QK and the next K while it works on PV, with a
//     barrier after each.
//   * CTAs are issued longest-first so a causal prompt's heaviest row blocks do not form the tail.
//   * With CausalWindowStageKeys as Metadata the kernel sweeps only the pairs a windowed call of another format reads
//     exactly (kv_window_exact_key), from the call's stage rows (kv_window.h) in place of cache pages, and publishes
//     unnormalized partials for that format's merge (CausalPartialView).
//   * A split launch (gridDim.z > 1, Split; eight-warp CTAs only) gives each CTA a contiguous run
//   of
//     key pages for launches whose row blocks alone would leave SMs idle; each CTA publishes its
//     normalized FP32 rows and their (max, sum) statistics, and
//     causal_attention_prompt_fast_merge_kernel combines the splits (int8/fast_tiled_plan.h
//     chooses the CTA shape and split count).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>


#include "ops/common/math.cuh"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kv_cache/kv_window.cuh"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/softmax_attention/dense/causal_cache/fast_prompt_common.cuh"

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kCausalPromptI8FastBc     = 64;
inline constexpr int kCausalPromptI8FastGroups = kCausalPromptHeadDim / kKVCacheInt8Group;

inline constexpr int kCausalPromptI8FastTileBytes = kCausalPromptI8FastBc * kCausalPromptHeadDim;
inline constexpr int kCausalPromptI8FastScaleBytes =
    kCausalPromptI8FastBc * kCausalPromptI8FastGroups * static_cast<int>(sizeof(__half));
inline constexpr int kCausalPromptI8FastStageBytes =
    2 * kCausalPromptI8FastTileBytes + 2 * kCausalPromptI8FastScaleBytes;

// Each warp owns 16 query rows. Eight warps fill an SM's register file; four warps serve
// launches too narrow to occupy every SM with 128-row CTAs.
template <int Warps, bool Q16 = false>
struct CausalPromptI8FastShape {
    static_assert(Warps == 4 || Warps == 8);
    static constexpr int Threads   = Warps * 32;
    static constexpr int Br        = Warps * 16;
    static constexpr int LimbBytes = Br * kCausalPromptHeadDim;
    static constexpr int QBytes    = (Q16 ? 2 : 1) * LimbBytes;
    static constexpr int SmemBytes = QBytes + (Q16 ? 1 : 2) * kCausalPromptI8FastStageBytes;
};

// A 64-key FP16 partial is bounded by 64 * 127 * max_scale (every probability is at most one).
// Keeping max_scale at or below 8 leaves that bound, with FP16 rounding slack, under 65504.
inline constexpr float kCausalPromptI8FastF16PartialScaleLimit = 8.0f;

static_assert(kCausalPromptI8FastBc == kPagedKVPageSize);
static_assert(kCausalPromptI8FastGroups == 4);
static_assert(CausalPromptI8FastShape<8>::SmemBytes == 100352);
static_assert(CausalPromptI8FastShape<8, true>::SmemBytes == 99328);

__device__ __forceinline__ void causal_prompt_i8_fast_mma_f16_acc(unsigned& c0, unsigned& c1,
                                                                  unsigned a0, unsigned a1,
                                                                  unsigned a2, unsigned a3,
                                                                  unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void causal_prompt_i8_fast_mma_u8s8(int& c0, int& c1, int& c2, int& c3,
                                                               unsigned a0, unsigned a1,
                                                               unsigned a2, unsigned a3,
                                                               unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact for |value| < 2^22: the integer lands in the mantissa of 1.5 * 2^23.
__device__ __forceinline__ float causal_prompt_i8_fast_small_int_to_float(int value) {
    return __int_as_float(value + 0x4B400000) - 12582912.0f;
}

// One ldmatrix.trans b16 lane of an INT8 [key][d] tile holds the codes
// {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}. Returns the FP16 B-fragment halves
// {V[k][d], V[k+1][d]} and {V[k][d+1], V[k+1][d+1]}, each code widened exactly and multiplied
// once by its key's represented group scale.
__device__ __forceinline__ void causal_prompt_i8_fast_decode_v_pair(unsigned codes, unsigned scales,
                                                                    unsigned& even, unsigned& odd) {
    // code ^ 0x80 is code + 128; 0x6400 | byte is the FP16 value 1024 + byte.
    const unsigned biased = codes ^ 0x80808080u;
    unsigned e            = __byte_perm(biased, 0x64646464u, 0x4240);
    unsigned o            = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 s2      = load_vec<__half2>(&scales);
    const __half2 ve      = __hmul2(__hsub2(load_vec<__half2>(&e), offset), s2);
    const __half2 vo      = __hmul2(__hsub2(load_vec<__half2>(&o), offset), s2);
    even                  = load_vec<unsigned>(&ve);
    odd                   = load_vec<unsigned>(&vo);
}

struct CausalWindowStageKeys {
    const std::int32_t* valid_columns; // null: every column
    int stride;                        // KVWindowStage::stride
    // Partials beside partial_rows: each row's maximum in natural scaled-score units and its sum. `gain` multiplies
    // the sums and the rows, to match the splits they merge with.
    float* maximum;
    float* sum;
    float gain;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        return valid_columns == nullptr ? width : max(0, min(width, valid_columns[0]));
    }
    __device__ __forceinline__ const std::int32_t* block_table() const { return nullptr; }
};

template <class Metadata>
inline constexpr bool kCausalStageKeys = false;
template <>
inline constexpr bool kCausalStageKeys<CausalWindowStageKeys> = true;

template <typename Geometry, typename Metadata, int Warps, bool Pv8, bool Split, bool Q16 = false>
__global__ __launch_bounds__(
    CausalPromptI8FastShape<Warps, Q16>::Threads,
    1) void causal_attention_prompt_i8_fast_kernel(const __nv_bfloat16* __restrict__ q,
                                                   const std::int8_t* __restrict__ cache_k,
                                                   const std::int8_t* __restrict__ cache_v,
                                                   const __half* __restrict__ cache_k_scale,
                                                   const __half* __restrict__ cache_v_scale,
                                                   Metadata metadata,
                                                   const std::int32_t* __restrict__ positions,
                                                   float scale, __nv_bfloat16* __restrict__ out,
                                                   std::int32_t width,
                                                   float* __restrict__ partial_rows,
                                                   float2* __restrict__ partial_stats) {
    constexpr int D             = kCausalPromptHeadDim;
    constexpr int DB16          = D / 2;
    using Shape                 = CausalPromptI8FastShape<Warps, Q16>;
    constexpr int Threads       = Shape::Threads;
    constexpr int Br            = Shape::Br;
    constexpr int Bc            = kCausalPromptI8FastBc;
    constexpr int Groups        = kCausalPromptI8FastGroups;
    constexpr int GroupKc       = kKVCacheInt8Group / 32;
    constexpr int QKNt          = Bc / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr int DBlocks       = D / 16;
    constexpr int GroupDBlocks  = kKVCacheInt8Group / 16;
    constexpr int PassDBlocks   = 2;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(GroupKc == 2);
    static_assert(GroupDBlocks == 4);
    static_assert(!Split || Warps == 8, "only eight-warp CTAs split");
    static_assert(!Q16 || !Pv8, "the 16-bit query goes with FP16 PV");
    constexpr bool Staged = kCausalStageKeys<Metadata>;
    static_assert(!Staged || (Split && kKVWindowSinkTokens == Bc), "staged rows publish partials; the sinks are a tile");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8    = reinterpret_cast<std::int8_t*>(smem_raw);
    __nv_bfloat16* q_b16 = reinterpret_cast<__nv_bfloat16*>(q_i8);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    // Longest-first issue order: the first QHeads CTAs take the last row block of every head.
    const int row_blocks = static_cast<int>(gridDim.x);
    const int linear     = static_cast<int>(blockIdx.x + blockIdx.y * gridDim.x);
    const int q_head     = linear % Geometry::QHeads;
    const int q0         = (row_blocks - 1 - linear / Geometry::QHeads) * Br;
    const int kv_head    = q_head / Geometry::GroupSize;
    const int tokens     = metadata.valid_tokens(width);

    // Rows past the valid token count are inactive columns and publish zeros.
    const auto store_row = [&](int row, int d0, float v0, float v1, float v2, float v3) {
        const int token = q0 + row;
        if (token >= width) { return; }
        const bool valid   = token < tokens;
        const uint2 packed = make_uint2(pack_bf16x2(valid ? v0 : 0.0f, valid ? v1 : 0.0f),
                                        pack_bf16x2(valid ? v2 : 0.0f, valid ? v3 : 0.0f));
        store_vec(&out[causal_prompt_q_index<Geometry>(q_head, d0, token)], packed);
    };

    if (q0 >= tokens) {
        // The merge publishes a split launch's inactive columns.
        if constexpr (!Split) {
            for (int element = tid; element < Br * (D / 4); element += Threads) {
                const int row = element / (D / 4);
                store_row(row, (element - row * (D / 4)) * 4, 0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();
    const int rows                  = min(Br, tokens - q0);
    const int max_query_abs         = base_pos + q0 + rows - 1;
    // Staged: the sinks' tile, then the tiles from the first key the CTA's first row reads exactly.
    const int recent_tile = Staged ? max(1, (base_pos + q0 - kKVWindowRecentTokens) / Bc) : 0;
    const int key_blocks =
        Staged ? 1 + max(0, max_query_abs / Bc + 1 - recent_tile) : max_query_abs / Bc + 1;
    // First key of the sweep's tile kb.
    const auto tile_key = [&](int kb) { return Staged && kb > 0 ? (recent_tile + kb - 1) * Bc : kb * Bc; };
    // Key pages [kb_begin, kb_end) of this split; an empty run publishes neutral statistics.
    const int split           = Split ? static_cast<int>(blockIdx.z) : 0;
    const int pages_per_split = Split ? div_up(key_blocks, static_cast<int>(gridDim.z)) : 0;
    const int kb_begin        = Split ? min(key_blocks, split * pages_per_split) : 0;
    const int kb_end          = Split ? min(key_blocks, kb_begin + pages_per_split) : key_blocks;

    // Each warp rotates and encodes its own 16 rows, keeping the two rows each lane owns in the
    // MMA C layout as register scales.
    float q_scale_r[2][Groups];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row    = warp * 16 + r;
        const int token  = q0 + row;
        const bool valid = row < rows;
        float q_values[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_values[k] =
                valid ? __bfloat162float(
                            q[causal_prompt_q_index<Geometry>(q_head, lane + 32 * k, token)])
                      : 0.0f;
        }
        normalized_hadamard_d256_inplace(q_values, lane);
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const int d0    = grp * kKVCacheInt8Group + lane;
            const float x0  = q_values[2 * grp];
            const float x1  = q_values[2 * grp + 1];
            const float mx  = warp_max(fmaxf(fabsf(x0), fabsf(x1)), FullMask);
            const float qs  = mx > 0.0f ? mx / (Q16 ? kInt8QueryLimbLargest : 127.0f) : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            if constexpr (Q16) {
                std::int8_t* q_lo      = q_i8 + Shape::LimbBytes;
                const Int8QueryLimbs a = int8_query_limbs(x0, inv), b = int8_query_limbs(x1, inv);
                causal_prompt_store_byte_swizzled(q_i8, row, d0, a.hi);
                causal_prompt_store_byte_swizzled(q_i8, row, d0 + 32, b.hi);
                causal_prompt_store_byte_swizzled(q_lo, row, d0, a.lo);
                causal_prompt_store_byte_swizzled(q_lo, row, d0 + 32, b.lo);
            } else {
                causal_prompt_store_byte_swizzled(q_i8, row, d0, kv_cache_int8_quant_code(x0, inv));
                causal_prompt_store_byte_swizzled(q_i8, row, d0 + 32,
                                                  kv_cache_int8_quant_code(x1, inv));
            }
            if (gid == (r & 7)) { q_scale_r[r >> 3][grp] = qs; }
        }
    }

    int metadata_stride = 0;
    if constexpr (Staged) metadata_stride = metadata.stride;
    const auto stage_base = [&](int stage) {
        return smem_raw + Shape::QBytes + (Q16 ? 0 : stage * kCausalPromptI8FastStageBytes);
    };

    // One tile is one physical page of this KV head: 16 KiB of K codes, 16 KiB of V codes and
    // their G64 scales, all contiguous in the cache. Keys past the CTA's last visible key are
    // zero-filled so masked columns stay finite.
    // The 16-bit query form issues a page's K and V apart.
    const auto issue_tile = [&](int kb, bool keys = true, bool values = true) {
        unsigned char* base = stage_base(kb & 1);
        std::int8_t* k_s    = reinterpret_cast<std::int8_t*>(base);
        std::int8_t* v_s    = k_s + kCausalPromptI8FastTileBytes;
        __half* ks_s        = reinterpret_cast<__half*>(v_s + kCausalPromptI8FastTileBytes);
        __half* vs_s        = ks_s + Bc * Groups;
        const int k0        = tile_key(kb);
        const int page      = Staged ? 0 : block_table[kb];
        const int valid     = min(Bc, max_query_abs + 1 - k0);
        // Staged: the tile's rows are consecutive too; those before the stage's first key are not there.
        const int skip = Staged && k0 > 0 ? max(0, base_pos - kKVWindowRecentTokens - k0) : 0;
        const std::int64_t row_base =
            Staged ? static_cast<std::int64_t>(kv_head) * metadata_stride + kv_window_stage_row(k0, base_pos) : 0;
        const std::int64_t code_base =
            Staged ? row_base * D : kv_cache_int8_quant_code_index<Geometry>(page, kv_head, 0, 0);
#pragma unroll
        for (int i = 0; i < kCausalPromptI8FastTileBytes / 16 / Threads; ++i) {
            const int chunk        = tid + i * Threads;
            const int key          = chunk >> 4;
            const int c            = chunk & 15;
            const int dst          = key * D + ((c ^ (key & 7)) << 4);
            const int bytes        = key < valid && (!Staged || key >= skip) ? 16 : 0;
            const std::int64_t src = code_base + key * D + c * 16;
            if (keys) { cp_async_zfill<16, Cache::cg>(k_s + dst, cache_k + src, bytes); }
            if (values) { cp_async_zfill<16, Cache::cg>(v_s + dst, cache_v + src, bytes); }
        }
        if (tid < 2 * Bc && (tid < Bc ? keys : values)) {
            const int key = tid & (Bc - 1);
            const std::int64_t src =
                Staged ? (row_base + key) * Groups
                       : kv_cache_int8_quant_scale_index<Geometry>(page, kv_head, 0, key);
            const __half* scales = tid < Bc ? cache_k_scale : cache_v_scale;
            __half* dst          = (tid < Bc ? ks_s : vs_s) + key * Groups;
            cp_async_zfill<8>(dst, scales + src, key < valid && (!Staged || key >= skip) ? 8 : 0);
        }
        cp_commit();
    };

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int row_base = warp * 16;

    // Rows this warp owns, for warp-uniform tile skipping and mask elision.
    const bool warp_active  = row_base < rows;
    const int warp_min_qabs = base_pos + q0 + row_base;
    const int warp_max_qabs = base_pos + q0 + min(row_base + 15, rows - 1);
    const int row0          = row_base + gid;
    const int row1          = row0 + 8;
    const int qabs0         = row0 < rows ? base_pos + q0 + row0 : -1;
    const int qabs1         = row1 < rows ? base_pos + q0 + row1 : -1;

    float acc[DBlocks][2][4];
#pragma unroll
    for (int b = 0; b < DBlocks; ++b) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[b][p][i] = 0.0f; }
        }
    }
    float running_m0     = -CUDART_INF_F;
    float running_m1     = -CUDART_INF_F;
    float running_l0     = 0.0f;
    float running_l1     = 0.0f;
    const float scale_l2 = scale * Log2E;

    // What QK hands to PV for one tile: the probability A fragments, the row rescale factors, and
    // the exact power of two that keeps the tile's FP16 partials representable.
    unsigned pa[PVKs][4];
    float tile_alpha0 = 0.0f;
    float tile_alpha1 = 0.0f;
    int tile_shift    = 0;
    bool tile_live    = false;

    // Every probability is at most one, so a 64-key FP16 partial is bounded by 64 * 127 * max_scale. A tile whose largest V scale exceeds the limit decodes V
    // with its scales divided by an exact power of two and multiplies the partial back at promotion. The 8-bit form accumulates exact INT32 partials and needs
    // no rescale.
    [[maybe_unused]] const auto value_shift = [&](int kb) {
        static_assert(Bc * Groups == 32 * 8);
        const __half* vs_s = reinterpret_cast<const __half*>(stage_base(kb & 1) + 2 * kCausalPromptI8FastTileBytes) + Bc * Groups;
        const uint4 v8     = load_vec<uint4>(&vs_s[8 * lane]);
        const __half2 vmax2 = __hmax2(
            __hmax2(__habs2(load_vec<__half2>(&v8.x)), __habs2(load_vec<__half2>(&v8.y))),
            __hmax2(__habs2(load_vec<__half2>(&v8.z)), __habs2(load_vec<__half2>(&v8.w))));
        const float vmax = warp_max(fmaxf(__low2float(vmax2), __high2float(vmax2)), FullMask);
        tile_shift       = 0;
        if (vmax > kCausalPromptI8FastF16PartialScaleLimit) {
            // An infinite scale would never halve below the limit; the largest finite FP16
            // value takes 13 halvings.
            const float bounded = fminf(vmax, 65504.0f);
            while (ldexpf(bounded, -tile_shift) > kCausalPromptI8FastF16PartialScaleLimit) {
                ++tile_shift;
            }
        }
    };

    const auto qk_softmax = [&](int kb) {
        tile_live    = false;
        const int k0 = tile_key(kb);
        if (!warp_active || k0 > warp_max_qabs) { return; }
        // No row of the warp reads a key of this tile exactly.
        if (Staged && k0 > 0 && k0 + Bc <= warp_min_qabs - kKVWindowRecentTokens) { return; }
        const unsigned char* base  = stage_base(kb & 1);
        const __nv_bfloat16* k_b16 = reinterpret_cast<const __nv_bfloat16*>(base);
        const __half* ks_s =
            reinterpret_cast<const __half*>(base + 2 * kCausalPromptI8FastTileBytes);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            unsigned af[GroupKc][4];
            [[maybe_unused]] unsigned al[GroupKc][4];
#pragma unroll
            for (int kk = 0; kk < GroupKc; ++kk) {
                const int acol = (grp * GroupKc + kk) * 16 + a_coloff;
                if constexpr (Q16) {
                    ldmatrix_x4(al[kk][0], al[kk][1], al[kk][2], al[kk][3],
                                smem_addr(&q_b16[(Br + row_base + a_rowoff) * DB16 + causal_prompt_swz(row_base + a_rowoff, acol)]));
                }
                ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                            smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                             causal_prompt_swz(row_base + a_rowoff, acol)]));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                [[maybe_unused]] unsigned kept[GroupKc][2];
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int brow = nt * 8 + a_rin;
                    const int bcol = (grp * GroupKc + kk) * 16 + b_koff;
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_b16[brow * DB16 + causal_prompt_swz(brow, bcol)]));
                    mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3], bf[0],
                           bf[1]);
                    if constexpr (Q16) { kept[kk][0] = bf[0], kept[kk][1] = bf[1]; }
                }
                if constexpr (Q16) { // |hi products| < 2^20 and |lo products| <= 2^20: the sum stays below 2^29
                    c0 <<= 8, c1 <<= 8, c2 <<= 8, c3 <<= 8;
#pragma unroll
                    for (int kk = 0; kk < GroupKc; ++kk) {
                        mma_s8(c0, c1, c2, c3, al[kk][0], al[kk][1], al[kk][2], al[kk][3], kept[kk][0], kept[kk][1]);
                    }
                }
                const int keya  = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ks_s[keya * Groups + grp]);
                const float ks1 = __half2float(ks_s[(keya + 1) * Groups + grp]);
                const float qs0 = q_scale_r[0][grp];
                const float qs1 = q_scale_r[1][grp];
                score[nt][0]    = __fmaf_rn(qs0 * ks0, static_cast<float>(c0), score[nt][0]);
                score[nt][1]    = __fmaf_rn(qs0 * ks1, static_cast<float>(c1), score[nt][1]);
                score[nt][2]    = __fmaf_rn(qs1 * ks0, static_cast<float>(c2), score[nt][2]);
                score[nt][3]    = __fmaf_rn(qs1 * ks1, static_cast<float>(c3), score[nt][3]);
            }
        }

        const bool full_tile = k0 + Bc - 1 <= warp_min_qabs &&
                               (!Staged || k0 == 0 || k0 >= warp_max_qabs - kKVWindowRecentTokens);
        const auto reads     = [&](int key, int query) {
            return key <= query && (!Staged || kv_window_exact_key(key, query));
        };
        float bm0            = -CUDART_INF_F;
        float bm1            = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            if (!full_tile) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = reads(key0, qabs0) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = reads(key1, qabs0) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = reads(key0, qabs1) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = reads(key1, qabs1) ? score[nt][3] : -CUDART_INF_F;
            }
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0        = fmaxf(running_m0, bm0);
        const float nm1        = fmaxf(running_m1, bm1);
        const float nm0_scaled = nm0 == -CUDART_INF_F ? 0.0f : nm0 * scale_l2;
        const float nm1_scaled = nm1 == -CUDART_INF_F ? 0.0f : nm1 * scale_l2;
        tile_alpha0            = running_m0 == -CUDART_INF_F
                                     ? 0.0f
                                     : causal_rescale(running_m0, nm0_scaled, scale_l2);
        tile_alpha1            = running_m1 == -CUDART_INF_F
                                     ? 0.0f
                                     : causal_rescale(running_m1, nm1_scaled, scale_l2);
        running_m0             = nm0;
        running_m1             = nm1;

        // Probabilities become the PV A fragments directly: k-step j covers keys 16j..16j+15,
        // which are score tiles 2j (keys 2t, 2t+1) and 2j+1 (keys 8+2t, 9+2t).
        float bl0 = 0.0f;
        float bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
            const float p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
            const float p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
            const float p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            pa[nt >> 1][(nt & 1) * 2 + 0] = pack_f16x2(p00, p01);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_f16x2(p10, p11);
        }
        // Row sums stay lane-partial; the quad is reduced once after the sweep.
        running_l0 = __fmaf_rn(running_l0, tile_alpha0, bl0);
        running_l1 = __fmaf_rn(running_l1, tile_alpha1, bl1);

        if constexpr (!Pv8 && !Q16) { value_shift(kb); }
        tile_live = true;
    };

    // 8-bit PV. The lane's probabilities pa[j] cover keys 16j + {2t, 2t+1} (registers 0/1: rows
    // g and g+8) and 16j + {8+2t, 9+2t} (registers 2/3). A k32 step s takes the keys of steps
    // j = 2s and 2s+1 in the order {2t, 2t+1, 8+2t, 9+2t} (+16 for the second half), which is
    // exactly what this lane owns, so A packs with byte permutes; B gathers the same keys of V.
    const auto pv8 = [&](int kb) {
        const std::int8_t* v_s =
            reinterpret_cast<const std::int8_t*>(stage_base(kb & 1)) + kCausalPromptI8FastTileBytes;
        const __half* vs_s =
            reinterpret_cast<const __half*>(v_s + kCausalPromptI8FastTileBytes) + Bc * Groups;
        const __half2 code_origin = __float2half2_rn(1024.0f);
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            __half2 product[PVKs][4];
            __half2 max0 = __float2half2_rn(0.0f);
            __half2 max1 = max0;
#pragma unroll
            for (int j = 0; j < PVKs; ++j) {
                const int key = j * 16 + 2 * lid;
                const __half2 lo =
                    __halves2half2(vs_s[key * Groups + grp], vs_s[(key + 1) * Groups + grp]);
                const __half2 hi =
                    __halves2half2(vs_s[(key + 8) * Groups + grp], vs_s[(key + 9) * Groups + grp]);
                product[j][0] = __hmul2(load_vec<__half2>(&pa[j][0]), lo);
                product[j][1] = __hmul2(load_vec<__half2>(&pa[j][1]), lo);
                product[j][2] = __hmul2(load_vec<__half2>(&pa[j][2]), hi);
                product[j][3] = __hmul2(load_vec<__half2>(&pa[j][3]), hi);
                max0          = __hmax2(max0, __hmax2(product[j][0], product[j][2]));
                max1          = __hmax2(max1, __hmax2(product[j][1], product[j][3]));
            }
            const float row_max0 =
                warp_max<4>(fmaxf(__low2float(max0), __high2float(max0)), FullMask);
            const float row_max1 =
                warp_max<4>(fmaxf(__low2float(max1), __high2float(max1)), FullMask);
            // Codes are rint(product * inverse) with the represented FP16 inverse rounded down, so
            // none exceeds 255; the step that reconstructs them is its exact reciprocal.
            const __half inverse0 = __float2half_rd(row_max0 > 0.0f ? 255.0f / row_max0 : 0.0f);
            const __half inverse1 = __float2half_rd(row_max1 > 0.0f ? 255.0f / row_max1 : 0.0f);
            const float step0 =
                __hgt(inverse0, __float2half(0.0f)) ? 1.0f / __half2float(inverse0) : 0.0f;
            const float step1 =
                __hgt(inverse1, __float2half(0.0f)) ? 1.0f / __half2float(inverse1) : 0.0f;
            const __half2 inv0 = __half2half2(inverse0);
            const __half2 inv1 = __half2half2(inverse1);
            // FP16 1024 + n has the integer n in its low byte for n in [0, 1023].
            unsigned a[2][4];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned q[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * s + h;
                    const __half2 c0 = __hfma2(product[j][0], inv0, code_origin);
                    const __half2 c1 = __hfma2(product[j][1], inv1, code_origin);
                    const __half2 c2 = __hfma2(product[j][2], inv0, code_origin);
                    const __half2 c3 = __hfma2(product[j][3], inv1, code_origin);
                    q[h][0]          = load_vec<unsigned>(&c0);
                    q[h][1]          = load_vec<unsigned>(&c1);
                    q[h][2]          = load_vec<unsigned>(&c2);
                    q[h][3]          = load_vec<unsigned>(&c3);
                }
                a[s][0] = __byte_perm(q[0][0], q[0][2], 0x6420);
                a[s][1] = __byte_perm(q[0][1], q[0][3], 0x6420);
                a[s][2] = __byte_perm(q[1][0], q[1][2], 0x6420);
                a[s][3] = __byte_perm(q[1][1], q[1][3], 0x6420);
            }
#pragma unroll
            for (int b = 0; b < GroupDBlocks; ++b) {
                const int db = grp * GroupDBlocks + b;
                int even[4]  = {0, 0, 0, 0};
                int odd[4]   = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    // Matrices: keys 32s + 0..7, 8..15, 16..23 and 24..31 of this 16-dimension
                    // block. Lane (g, t) receives keys {2t, 2t+1} at dimensions {2g, 2g+1}.
                    const int key = s * 32 + (a_mat << 3) + a_rin;
                    unsigned r[4];
                    ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                                  smem_addr(&v_s[key * D + ((db ^ (key & 7)) << 4)]));
                    causal_prompt_i8_fast_mma_u8s8(
                        even[0], even[1], even[2], even[3], a[s][0], a[s][1], a[s][2], a[s][3],
                        __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[2], r[3], 0x6420));
                    causal_prompt_i8_fast_mma_u8s8(
                        odd[0], odd[1], odd[2], odd[3], a[s][0], a[s][1], a[s][2], a[s][3],
                        __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x7531));
                }
                float (&e)[4] = acc[db][0];
                float (&o)[4] = acc[db][1];
                e[0] = __fmaf_rn(e[0], tile_alpha0,
                                 step0 * causal_prompt_i8_fast_small_int_to_float(even[0]));
                e[1] = __fmaf_rn(e[1], tile_alpha0,
                                 step0 * causal_prompt_i8_fast_small_int_to_float(even[1]));
                e[2] = __fmaf_rn(e[2], tile_alpha1,
                                 step1 * causal_prompt_i8_fast_small_int_to_float(even[2]));
                e[3] = __fmaf_rn(e[3], tile_alpha1,
                                 step1 * causal_prompt_i8_fast_small_int_to_float(even[3]));
                o[0] = __fmaf_rn(o[0], tile_alpha0,
                                 step0 * causal_prompt_i8_fast_small_int_to_float(odd[0]));
                o[1] = __fmaf_rn(o[1], tile_alpha0,
                                 step0 * causal_prompt_i8_fast_small_int_to_float(odd[1]));
                o[2] = __fmaf_rn(o[2], tile_alpha1,
                                 step1 * causal_prompt_i8_fast_small_int_to_float(odd[2]));
                o[3] = __fmaf_rn(o[3], tile_alpha1,
                                 step1 * causal_prompt_i8_fast_small_int_to_float(odd[3]));
            }
        }
    };

    const auto pv = [&](int kb) {
        if (!tile_live) { return; }
        if constexpr (Pv8) {
            pv8(kb);
        } else {
            if constexpr (Q16) { value_shift(kb); }
            const std::int8_t* v_s =
                reinterpret_cast<const std::int8_t*>(stage_base(kb & 1)) + kCausalPromptI8FastTileBytes;
            const __half* vs_s =
                reinterpret_cast<const __half*>(v_s + kCausalPromptI8FastTileBytes) + Bc * Groups;
            const __half2 mul   = __float2half2_rn(ldexpf(1.0f, -tile_shift));
            const float unscale = ldexpf(1.0f, tile_shift);
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                // Group scales of the keys each lane supplies: (2t, 2t+1) and (8+2t, 9+2t) per k-step.
                unsigned vsc[PVKs][2];
#pragma unroll
                for (int j = 0; j < PVKs; ++j) {
                    const int key = j * 16 + 2 * lid;
                    __half2 lo =
                        __halves2half2(vs_s[key * Groups + grp], vs_s[(key + 1) * Groups + grp]);
                    __half2 hi =
                        __halves2half2(vs_s[(key + 8) * Groups + grp], vs_s[(key + 9) * Groups + grp]);
                    if (tile_shift != 0) {
                        lo = __hmul2(lo, mul);
                        hi = __hmul2(hi, mul);
                    }
                    vsc[j][0] = load_vec<unsigned>(&lo);
                    vsc[j][1] = load_vec<unsigned>(&hi);
                }
#pragma unroll
                for (int pass = 0; pass < GroupDBlocks / PassDBlocks; ++pass) {
                    const int db0 = grp * GroupDBlocks + pass * PassDBlocks;
                    unsigned h[PassDBlocks][2][2];
#pragma unroll
                    for (int b = 0; b < PassDBlocks; ++b) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) { h[b][p][0] = h[b][p][1] = 0u; }
                    }
#pragma unroll
                    for (int j = 0; j < PVKs; ++j) {
#pragma unroll
                        for (int q2 = 0; q2 < PassDBlocks / 2; ++q2) {
                            // Matrices: keys 16j+0..7 and 16j+8..15 of d-block db, then of db + 1.
                            const int db    = db0 + 2 * q2;
                            const int key   = j * 16 + ((a_mat & 1) << 3) + a_rin;
                            const int chunk = db + (a_mat >> 1);
                            unsigned r[4];
                            ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                                          smem_addr(&v_s[key * D + ((chunk ^ (key & 7)) << 4)]));
#pragma unroll
                            for (int b = 0; b < 2; ++b) {
                                unsigned even_lo, odd_lo, even_hi, odd_hi;
                                causal_prompt_i8_fast_decode_v_pair(r[2 * b], vsc[j][0], even_lo,
                                                                    odd_lo);
                                causal_prompt_i8_fast_decode_v_pair(r[2 * b + 1], vsc[j][1], even_hi,
                                                                    odd_hi);
                                unsigned (&he)[2] = h[2 * q2 + b][0];
                                unsigned (&ho)[2] = h[2 * q2 + b][1];
                                causal_prompt_i8_fast_mma_f16_acc(he[0], he[1], pa[j][0], pa[j][1],
                                                                  pa[j][2], pa[j][3], even_lo, even_hi);
                                causal_prompt_i8_fast_mma_f16_acc(ho[0], ho[1], pa[j][0], pa[j][1],
                                                                  pa[j][2], pa[j][3], odd_lo, odd_hi);
                            }
                        }
                    }
#pragma unroll
                    for (int b = 0; b < PassDBlocks; ++b) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            float (&a)[4] = acc[db0 + b][p];
                            float2 r0     = __half22float2(load_vec<__half2>(&h[b][p][0]));
                            float2 r1     = __half22float2(load_vec<__half2>(&h[b][p][1]));
                            if (tile_shift != 0) {
                                r0.x *= unscale;
                                r0.y *= unscale;
                                r1.x *= unscale;
                                r1.y *= unscale;
                            }
                            a[0] = __fmaf_rn(a[0], tile_alpha0, r0.x);
                            a[1] = __fmaf_rn(a[1], tile_alpha0, r0.y);
                            a[2] = __fmaf_rn(a[2], tile_alpha1, r1.x);
                            a[3] = __fmaf_rn(a[3], tile_alpha1, r1.y);
                        }
                    }
                }
            }
        }
    };

    // Every warp publishes one tile per barrier; the next tile's copy overlaps this tile's math.
    // The unsplit launch keeps its own loop, so it compiles to the same code as before splits.
    if constexpr (Q16) { // K and V in turns: each one's load runs beside the other's work
        if (kb_begin < kb_end) { issue_tile(kb_begin, true, false); }
#pragma unroll 1
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            cp_wait<0>();
            __syncthreads();
            issue_tile(kb, false, true);
            qk_softmax(kb);
            cp_wait<0>();
            __syncthreads();
            if (kb + 1 < kb_end) { issue_tile(kb + 1, true, false); }
            pv(kb);
        }
    } else if constexpr (Split) {
        if (kb_begin < kb_end) { issue_tile(kb_begin); }
#pragma unroll 1
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            cp_wait<0>();
            __syncthreads();
            if (kb + 1 < kb_end) { issue_tile(kb + 1); }
            qk_softmax(kb);
            pv(kb);
        }
    } else {
        issue_tile(0);
#pragma unroll 1
        for (int kb = 0; kb < key_blocks; ++kb) {
            cp_wait<0>();
            __syncthreads();
            if (kb + 1 < key_blocks) { issue_tile(kb + 1); }
            qk_softmax(kb);
            pv(kb);
        }
    }

    running_l0         = warp_sum<4>(running_l0, FullMask);
    running_l1         = warp_sum<4>(running_l1, FullMask);
    const float inv_l0 = running_l0 > 0.0f ? __frcp_rn(running_l0) : 0.0f;
    const float inv_l1 = running_l1 > 0.0f ? __frcp_rn(running_l1) : 0.0f;
    // Even n8 tiles hold dimensions 16b + 2n and odd tiles 16b + 2n + 1, so lane (g, t) owns the
    // four contiguous dimensions 16b + 4t .. 16b + 4t + 3 of its two rows.
    if constexpr (Staged) {
        const auto publish = [&](int row, int e, float maximum, float sum) {
            if (row >= rows) { return; }
            if (lid == 0) {
                const auto index        = causal_stat_index<Geometry>(q_head, q0 + row, split, width);
                metadata.maximum[index] = maximum * scale;
                metadata.sum[index]     = sum * metadata.gain;
            }
            float* target =
                partial_rows + causal_partial_index<Geometry>(q_head, 4 * lid, q0 + row, split, width);
#pragma unroll
            for (int b = 0; b < DBlocks; ++b) {
                store_vec(target + b * 16,
                          make_float4(acc[b][0][e] * metadata.gain, acc[b][1][e] * metadata.gain,
                                      acc[b][0][e + 1] * metadata.gain, acc[b][1][e + 1] * metadata.gain));
            }
        };
        publish(row0, 0, running_m0, running_l0);
        publish(row1, 2, running_m1, running_l1);
    } else if constexpr (Split) {
        // Each split row is normalized by its own sum; the merge weights the splits.
        const auto publish = [&](int row, int e, float maximum, float sum, float inv) {
            if (row >= rows) { return; }
            const std::int64_t index =
                causal_prompt_fast_partial_row<Geometry>(split, q0 + row, q_head, width);
            if (lid == 0) { partial_stats[index] = make_float2(maximum, sum); }
            float* target = partial_rows + index * D;
#pragma unroll
            for (int b = 0; b < DBlocks; ++b) {
                store_vec(target + b * 16 + 4 * lid,
                          make_float4(acc[b][0][e] * inv, acc[b][1][e] * inv,
                                      acc[b][0][e + 1] * inv, acc[b][1][e + 1] * inv));
            }
        };
        publish(row0, 0, running_m0, running_l0, inv_l0);
        publish(row1, 2, running_m1, running_l1, inv_l1);
    } else {
#pragma unroll
        for (int b = 0; b < DBlocks; ++b) {
            const int d0 = b * 16 + 4 * lid;
            store_row(row0, d0, acc[b][0][0] * inv_l0, acc[b][1][0] * inv_l0, acc[b][0][1] * inv_l0,
                      acc[b][1][1] * inv_l0);
            store_row(row1, d0, acc[b][0][2] * inv_l1, acc[b][1][2] * inv_l1, acc[b][0][3] * inv_l1,
                      acc[b][1][3] * inv_l1);
        }
    }
}

} // namespace infernix::ops::detail
