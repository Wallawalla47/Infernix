// Inkling 2's attention on the prompt route (include/infernix/ops/inkling2_attention.h attention_prompt): the decode
// route's prologue (the K/V convs, clips, norms and appends; the final q and r), then a tensor-core kernel per (64 of
// the call's columns, KV head) over the rows' fixed absolute 64-key units.
//
// A CTA's 12 warps take 16 rows each (16 consecutive columns of one of the group's 3 query heads). Per unit (K and V
// pages in a double-buffered cp.async ring, 16-byte chunks XOR-swizzled by row; a quantized pool's codes in a cp.async
// code stage while the unit before computes, decoded into one tile stage, an int8 G64 pool's by kv_decode8_int8):
//   bias    the warp's rows' relative bias for the unit's 79 distances, bf16(r . P[:, d]) by m16n8k16 (A the rows' r,
//           B the table's columns; 0 past distance 1023), staged as BF16 [16][80]
//   scores  S = q k^T by m16n8k16 in BF16 from zero over the head dimension, s = S * fl32(1/sqrt 128) + bias,
//           t = s * fl32(log2 e), masked keys -inf (past the row, before the lane's first position, or out of a
//           sliding row's window)
//   softmax per row the unit's m_u; a row with no visible key in the unit is left exactly as it was; else
//           m = max(m, m_u), c = ex2(m_old - m), p = ex2(t - m), l = l c + the row sum of p (four lanes' sums in xor
//           order), acc = acc c + p v by m16n8k16 in FP16 (p and the cached FP16 v), FP32 accumulation over the unit's
//           keys in order
// then l += ex2(sink log2 e - m), a = bf16(bf16(acc / l) * sigmoid(gate)).
// A row folds its units in ascending order from the lane's first unit it can see; the units a CTA adds for its other
// rows change nothing in it, and every value it reads is its own (an MMA's output element reads only its row and
// column), so a column's bits depend only on its position and lane, never on the call's width or its other columns.
// A full row's units fold in fixed absolute segments of kPromptSegmentUnits units (keys [8192 s, 8192 s + 8192)): each
// segment from (m, l, acc) = (-inf, 0, 0), then the segments merged in ascending order, merge(T, P) = T for an empty P
// (m = -inf), P for an empty T, else m = max(m_T, m_P), c_T = ex2(m_T - m), c_P = ex2(m_P - m), l = fma(l_T, c_T, l_P c_P)
// and acc = fma(acc_T, c_T, acc_P c_P) (2026-12-14, KK-02). A CTA of a wide call walks its units, each warp merging a
// finished segment into the CTA's running total (a slot of the workspace's statistics); a narrow call (a grid short of
// the SMs) runs each segment of a tile as a CTA of its own, which stores its rows' partial, and the tile's last segment
// CTA merges them in the same order: the same operations on the same values, so the same bits either way. A sliding
// row (its window, at most 17 units) folds in one run.
// They are the prompt route's own, not the decode route's: decode (attention.cu) folds the bias as a sequential fma
// chain, so a position's prompt and decode rows differ in general.

#include "infernix/ops/inkling2_attention.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"
#include "ops/common/mma.cuh"
#include "ops/ggml/ggml_a8.h"
#include "ops/ggml/ggml_a8_mma.cuh"
#include "ops/inkling2/attention_common.cuh"
#include "ops/inkling2/column.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::inkling2 {
namespace {

using detail::ex2;
using detail::kD;
using detail::kInvSqrtD;
using detail::kLog2e;
using detail::kQWidth;
using detail::kv_row;
using detail::neg_inf;

constexpr unsigned kAll      = 0xFFFFFFFFU;
constexpr int kTileColumns   = 64;                         // a CTA's columns
constexpr int kWarps         = kGroupHeads * kTileColumns / 16; // 12: 16 rows a warp
constexpr int kThreads       = kWarps * 32;
constexpr int kPageElements  = kKeyUnit * kD;              // a K or V page: 64 x 128
constexpr int kBiasColumns   = 80;                         // 79 distances a unit, a whole n8 tile more
constexpr int kStages        = 2;

constexpr int kTableColumns  = 128; // the distances a CTA's rows meet in one unit: 64 rows + 64 keys - 1, whole
constexpr int kSegmentUnits  = kPromptSegmentUnits;

// A wide CTA's running totals (each warp's rows' m, l and acc as its lanes hold them: 17 float4 a lane, chunk c of lane
// ln of warp w at float4 (c * kWarps + w) * 32 + ln) in a slot of AttentionWorkspace::stats, taken from a bitmask in
// AttentionWorkspace::counters for the CTA's lifetime (a narrow call's CTAs store their partials in stats' own records
// instead: never both in one call). The slots outnumber the CTAs a GPU holds at once (checked at the first launch).
constexpr int kSlotChunks         = 17;
constexpr std::size_t kSlotFloats = std::size_t{kSlotChunks} * kWarps * 32 * 4;
constexpr std::size_t kStatsFloats =
    std::size_t{kMaxAttentionColumns} * kHeads * kFullSplits * detail::kStatWords;
constexpr int kSlots     = static_cast<int>(kStatsFloats / kSlotFloats) / 32 * 32;
constexpr int kSlotWords = kSlots / 32;
static_assert(kSlotWords >= 1 && kSlotWords <= kMaxAttentionGroups * kKvHeads, "the slot bitmask fits the counters");
// A narrow call's tiles: a counter each (tile, KV head) in AttentionWorkspace::counters; its partials in stats' records
// [column][head][segment] (the decode route's layout).
constexpr int kMaxSplitTiles = kMaxAttentionGroups;

// A call of several lanes' columns (prefill groups): each CTA's columns [begin, end), at most kTileColumns of one lane
// (each lane's columns from its first in tiles of 64). count 0: one lane's call, CTA t its columns 64 t .. 64 t + 63.
constexpr int kMaxPromptTiles = 160; // 8 lanes, a call of at most 9,728 columns
struct PromptTiles {
    std::int32_t count = 0;
    std::int32_t begin[kMaxPromptTiles] = {}, end[kMaxPromptTiles] = {};
};

// The quantized instance's code stage: a unit's codes and side records, a plane each (codes, then side records at a
// fixed offset), sized for the largest form's rows (bf16p: 192 code bytes and 16 side bytes).
constexpr int kCodeRowBytes = 192, kSideRowBytes = 16;
constexpr int kCodePlane    = kKeyUnit * (kCodeRowBytes + kSideRowBytes);

// BF16 pools: two tile stages (a unit's pages copied by cp.async while the unit before it computes). Quantized pools:
// one tile stage and the code stage (a unit's codes copied by cp.async while the unit before it computes, then decoded
// from the stage into the tile).
template <bool Quantized, bool Q8 = false>
struct SharedT {
    static constexpr int kTiles = Quantized ? 1 : kStages;
    std::uint16_t k[kTiles][kPageElements];
    std::uint16_t v[kTiles][kPageElements];
    std::uint16_t bias[kWarps][16][kBiasColumns];
    // The relative table's slice of the unit's distances [dim][distance], 16-byte chunks XOR-swizzled by the row (an ldmatrix.trans reads 8 of 16 dims
    // of 8 distances).
    alignas(16) std::uint16_t table[kRelDim][kTableColumns];
    alignas(16) std::uint8_t code[Quantized ? 2 * kCodePlane : 16];
    alignas(16) float key_scale[Q8 ? kKeyUnit : 1][2]; // Q8: the unit's keys' group scales
    int slot;                                          // a wide CTA's slot (merge workspace)
    int last;                                          // a narrow call's segment CTA: whether it merges its tile
};
static_assert(sizeof(SharedT<false>) <= 99 * 1024 && sizeof(SharedT<true>) <= 99 * 1024 && sizeof(SharedT<true, true>) <= 99 * 1024);

// Element (row, column) of a swizzled page: 16-byte chunk (column / 8) XOR (row & 7).
__device__ __forceinline__ int swz(int row, int col) { return row * kD + (((col >> 3) ^ (row & 7)) << 3) + (col & 7); }
// Element (dim, distance) of the relative table's slice (SharedT::table).
__device__ __forceinline__ int table_swz(int dim, int distance) {
    return dim * kTableColumns + (((distance >> 3) ^ (dim & 7)) << 3) + (distance & 7);
}

__device__ __forceinline__ unsigned pack_bf16(std::uint16_t lo, std::uint16_t hi) {
    return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
}
__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A rotated pool's output (attention_common.cuh rotated_pool): the accumulators' two rows (g: elements 0, 1; g + 8: 2,
// 3; dim 8 n + 2 t4 + (e & 1)) through 2^-4 H128 in FP32, the dims' bit 0 (e), bits 1-2 (the quad's lanes t4), then
// bits 3-6 (n).
__device__ __forceinline__ void unrotate_rows(float (&acc)[16][4], int t4) {
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const float x = acc[n][2 * hr], y = acc[n][2 * hr + 1];
            acc[n][2 * hr]     = canon::add_rn(x, y);
            acc[n][2 * hr + 1] = canon::add_rn(x, -y);
        }
    }
#pragma unroll
    for (int s = 1; s <= 2; s <<= 1) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v    = acc[n][e];
                const float peer = __shfl_xor_sync(kAll, v, s);
                acc[n][e]        = (t4 & s) == 0 ? canon::add_rn(v, peer) : canon::add_rn(peer, -v);
            }
        }
    }
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            if ((n & s) != 0) { continue; }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float x = acc[n][e], y = acc[n + s][e];
                acc[n][e]     = canon::add_rn(x, y);
                acc[n + s][e] = canon::add_rn(x, -y);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { acc[n][e] = canon::mul_rn(acc[n][e], 0x1p-4F); }
    }
}

// P x V of a warp's unit: 4 k16 steps (keys) x 16 dim tiles, V by ldmatrix.trans. Pv16 (AttentionArgs::pv16): each dim tile's unit partial accumulates in
// FP16 over the 4 steps (the tensor cores' full rate, twice the FP32 accumulation's), then joins the FP32 accumulator by one
// addition; else each accumulator's FP32 chain over the steps in order.
template <bool Pv16>
__device__ __forceinline__ void pv_unit(float (&acc)[16][4], const unsigned (&pa)[4][4], const std::uint16_t* vs, int ln) {
    if constexpr (Pv16) {
#pragma unroll
        for (int n = 0; n < 16; n += 2) {
            unsigned u[2][2];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int key = 16 * s + (ln & 15), col = 8 * n + 8 * (ln >> 4);
                unsigned b[4];
                ldmatrix_x4_t(b[0], b[1], b[2], b[3], smem_addr(vs + swz(key, col)));
                if (s == 0) {
                    mma_f16_f16acc_zero(u[0][0], u[0][1], pa[s][0], pa[s][1], pa[s][2], pa[s][3], b[0], b[1]);
                    mma_f16_f16acc_zero(u[1][0], u[1][1], pa[s][0], pa[s][1], pa[s][2], pa[s][3], b[2], b[3]);
                } else {
                    mma_f16_f16acc(u[0][0], u[0][1], pa[s][0], pa[s][1], pa[s][2], pa[s][3], b[0], b[1]);
                    mma_f16_f16acc(u[1][0], u[1][1], pa[s][0], pa[s][1], pa[s][2], pa[s][3], b[2], b[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u[j][1]));
                acc[n + j][0] = canon::add_rn(acc[n + j][0], lo.x);
                acc[n + j][1] = canon::add_rn(acc[n + j][1], lo.y);
                acc[n + j][2] = canon::add_rn(acc[n + j][2], hi.x);
                acc[n + j][3] = canon::add_rn(acc[n + j][3], hi.y);
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            // a's register order: (row g, keys 2t..) (row g+8, keys 2t..) (row g, keys 8+2t..) (row g+8, ...).
            const unsigned a0 = pa[s][0], a1 = pa[s][1], a2 = pa[s][2], a3 = pa[s][3];
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                // ldmatrix x4 trans: keys 16s .. 16s + 15, dims 8n .. 8n + 15.
                const int key = 16 * s + (ln & 15), col = 8 * n + 8 * (ln >> 4);
                unsigned b[4];
                ldmatrix_x4_t(b[0], b[1], b[2], b[3], smem_addr(vs + swz(key, col)));
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b[0], b[1]);
                mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], a0, a1, a2, a3, b[2], b[3]);
            }
        }
    }
}

// merge(T, P) of a row's running total T and the segment after it P (the file's description), as both modes compute it:
// `take` 1 keeps T (P empty), 2 takes P (T empty), 0 the formula with c_T, c_P.
struct MergeRow {
    float m, l, ct, cp;
    int take;
};
__device__ __forceinline__ MergeRow merge_row(float mt, float lt, float mp, float lp) {
    if (mp == neg_inf()) { return {mt, lt, 1.0F, 0.0F, 1}; }
    if (mt == neg_inf()) { return {mp, lp, 0.0F, 1.0F, 2}; }
    const float m  = mt > mp ? mt : mp;
    const float ct = ex2(canon::add_rn(mt, -m)), cp = ex2(canon::add_rn(mp, -m));
    return {m, canon::fma_rn(lt, ct, canon::mul_rn(lp, cp)), ct, cp, 0};
}
__device__ __forceinline__ float merge_value(const MergeRow& r, float t, float p) {
    return r.take == 1 ? t : r.take == 2 ? p : canon::fma_rn(t, r.ct, canon::mul_rn(p, r.cp));
}

// Quantized: the instance for a quantized pool or window ring (attention.cu's split): the BF16 instance has no decoders.
// Int8: an int8 G64 pool or ring's instance, its unit decoded by kv_decode8_int8 (the decode route's int8 instance's
// decoder: the generic decoder's words, without its per-value integer conversions).
// Q8 (AttentionArgs::int8_scores on a full visit's int8 G64 pool; not the default route's arithmetic): the scores on int8 tensor cores over the pool's own key codes. A row's q
// is quantized once per 64-dim group (ggml_a8.h's codec over 64 values: code = rne(q * fl32(127 / m)), d = fl32(m / 127)), the
// group's integer sums I_0, I_1 = sum of q8 * k8 are exact, and the score is
//   t = fma(u_1, w_1, fl32(u_0 w_0)), u_g = fl32(I_g * sk_g), w_g = fl32(fl32(d_g * kInvSqrtD) * kLog2e), sk_g the key's FP16 scale,
//   then t = fma(bias, kLog2e, t) where the key has one
// so no key is decoded and no product rounded before the groups' sum. A row's bits depend on its own q and the keys alone.
// Segments: the instance that folds a full visit in segments (wide: merged into a slot; `split`: a CTA a segment); the
// others fold continuously, which is the same bits wherever a CTA's units lie in one segment (sliding visits, and full
// visits before kSegmentUnits units).
template <bool Quantized, bool Int8 = false, bool Q8 = false, bool Pv16 = false, bool Segments = false>
__global__ void __launch_bounds__(kThreads, 1) attention_prompt_kernel(const AttentionArgs a, const PromptTiles tiles,
                                                                       const int split) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<SharedT<Quantized, Q8>*>(smem_raw);
    // Longest first: a later tile sees more keys (a lane's tiles ascend in position), so the CTAs, in launch order,
    // take the tiles from the last down, each tile's KV heads together, and the waves end on short work. Which CTA
    // computes a (tile, KV head) changes no bit.
    const unsigned launch = blockIdx.y * gridDim.x + blockIdx.x;
    const int tile = static_cast<int>(gridDim.x - 1U - launch / gridDim.y), kv = static_cast<int>(launch % gridDim.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    const int g = ln >> 2, t4 = ln & 3;
    const bool full = a.layer.full;
    const int c0    = tiles.count == 0 ? tile * kTileColumns : tiles.begin[tile];
    const int c_end = tiles.count == 0 ? min(a.columns, c0 + kTileColumns) : tiles.end[tile];
    pdl::enter();
    const int lane  = a.map.lane[c0];
    const int first = a.map.first[lane];
    // The warp's rows: columns wc0 .. wc0 + 15 (clamped to the call for reads; past it nothing is stored), head hh.
    const int hh = warp / 4, wc0 = c0 + 16 * (warp % 4);
    const int head = kv * kGroupHeads + hh;
    const int p_first = a.map.position[c0];
    const int wpos0   = p_first + (wc0 - c0); // a prompt call's lane: consecutive positions
    const int last_col = c_end - 1;
    const int p_last   = a.map.position[last_col];
    const bool warp_live = wc0 < c_end;
    const int w_last = min(wc0 + 15, last_col);
    const int wpos_last = p_first + (w_last - c0);

    // The CTA's units: from the first row's lowest visible unit to the last row's own.
    const int lo = (full ? first : max(first, max(p_first - (kWindow - 1), 0))) / kKeyUnit;
    const int hi = p_last / kKeyUnit;
    // The warp's units (outside them every row of the warp sees nothing: skipped, a no-op).
    const int w_lo = (full ? first : max(first, max(wpos0 - (kWindow - 1), 0))) / kKeyUnit;
    const int w_hi = wpos_last / kKeyUnit;
    // A full CTA's segments lo / S .. hi / S. Split (a narrow call; full visits only): this CTA folds segment z of its
    // rows, units u0 .. u1; else it walks lo .. hi, merging each finished segment into its slot (`segmented`).
    const bool split_cta = Segments && split != 0;
    const int segment    = split_cta ? static_cast<int>(blockIdx.z) : 0;
    if (split_cta && (segment < lo / kSegmentUnits || segment > hi / kSegmentUnits)) { return; }
    const int u0 = split_cta ? max(lo, segment * kSegmentUnits) : lo;
    const int u1 = split_cta ? min(hi, segment * kSegmentUnits + kSegmentUnits - 1) : hi;
    // A unit's stage: the plain instances' from lo (their code before segments), the Segments instances' absolute.
    const auto stage_of = [&](int unit) { return Segments ? unit & 1 : (unit - lo) & 1; };
    const bool segmented = Segments && full && split == 0 && hi / kSegmentUnits > lo / kSegmentUnits;
    // The warp's float4s of the CTA's slot (`segmented`).
    const auto slot = [&] {
        return reinterpret_cast<float4*>(a.ws.stats + static_cast<std::size_t>(sm.slot) * kSlotFloats) + warp * 32 + ln;
    };
    if (segmented) {
        if (tid == 0) {
            // There are more slots than blocks that run at once, so one is free, unless the call that clears the counters was lost
            // for want of memory (core/device.h, reported at the next wait): then any slot will do, since nobody reads the result.
            int got = -1;
            for (int tries = 0; got < 0; ++tries) {
                if (tries == (1 << 20)) { got = 0; }
                for (int w = 0; w < kSlotWords && got < 0; ++w) {
                    unsigned free = ~atomicOr(&a.ws.counters[w], 0U);
                    while (free != 0U) {
                        const unsigned bit = free & (0U - free);
                        if ((atomicOr(&a.ws.counters[w], bit) & bit) == 0U) {
                            got = 32 * w + (__ffs(static_cast<int>(bit)) - 1);
                            break;
                        }
                        free &= ~bit;
                    }
                }
            }
            sm.slot = got;
        }
        __syncthreads();
    }

    // q of the warp's rows as A fragments (8 k16 steps of the head dimension; Q8: 4 k32 steps of its codes, with the rows' group
    // factors w_g).
    unsigned qa[Q8 ? 4 : 8][4];
    float qw[2][2] = {};
    if constexpr (Q8) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const std::uint16_t* q0 = a.ws.q + (static_cast<std::size_t>(min(wc0 + g + 8 * hr, last_col)) * kHeads + head) * kD;
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                // The lane's 16 of the group's 64 values: k32 step (64 grp + 32 j), A registers 4 t4 and 16 + 4 t4 of it.
                uint2 w[2][2];
                unsigned key = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        w[j][part] = *reinterpret_cast<const uint2*>(q0 + 64 * grp + 32 * j + 16 * part + 4 * t4);
                        key = max(key, max(w[j][part].x & 0x7FFFU, (w[j][part].x >> 16) & 0x7FFFU));
                        key = max(key, max(w[j][part].y & 0x7FFFU, (w[j][part].y >> 16) & 0x7FFFU));
                    }
                }
                key = max(key, __shfl_xor_sync(kAll, key, 1));
                key = max(key, __shfl_xor_sync(kAll, key, 2));
                const ::infernix::ggml::a8::SliceScale sc = ::infernix::ggml::a8::slice_scale(key);
                qw[hr][grp] = canon::mul_rn(canon::mul_rn(sc.d, kInvSqrtD), kLog2e);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        const std::uint16_t v[4] = {static_cast<std::uint16_t>(w[j][part].x & 0xFFFFU), static_cast<std::uint16_t>(w[j][part].x >> 16),
                                                    static_cast<std::uint16_t>(w[j][part].y & 0xFFFFU), static_cast<std::uint16_t>(w[j][part].y >> 16)};
                        unsigned word = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            word |= (static_cast<unsigned>(::infernix::ggml::a8::code(v[i], sc.inv)) & 0xFFU) << (8 * i);
                        }
                        qa[2 * grp + j][hr + 2 * part] = word;
                    }
                }
            }
        }
    } else {
        const int r0 = min(wc0 + g, last_col), r1 = min(wc0 + g + 8, last_col);
        const std::uint16_t* q0 = a.ws.q + (static_cast<std::size_t>(r0) * kHeads + head) * kD;
        const std::uint16_t* q1 = a.ws.q + (static_cast<std::size_t>(r1) * kHeads + head) * kD;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            qa[s][0] = *reinterpret_cast<const unsigned*>(q0 + 16 * s + 2 * t4);
            qa[s][1] = *reinterpret_cast<const unsigned*>(q1 + 16 * s + 2 * t4);
            qa[s][2] = *reinterpret_cast<const unsigned*>(q0 + 16 * s + 8 + 2 * t4);
            qa[s][3] = *reinterpret_cast<const unsigned*>(q1 + 16 * s + 8 + 2 * t4);
        }
    }
    const int pos_g[2] = {wpos0 + g, wpos0 + g + 8};

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F; }
    float m_row[2] = {neg_inf(), neg_inf()}, l_row[2] = {0.0F, 0.0F};

    // BF16: a unit's K and V pages into a tile stage.
    const auto load_unit = [&](int stage, int unit) {
        const std::size_t page = kv_row(a.kv, lane, kv, unit * kKeyUnit);
        for (int i = tid; i < 2 * kKeyUnit * (kD / 8); i += kThreads) {
            const int plane = i / (kKeyUnit * (kD / 8)), rest = i % (kKeyUnit * (kD / 8));
            const int row = rest / (kD / 8), chunk = rest % (kD / 8);
            const std::uint16_t* src = (plane == 0 ? a.kv.k : a.kv.v) + page + row * kD + 8 * chunk;
            std::uint16_t* dst = (plane == 0 ? sm.k[stage] : sm.v[stage]) + swz(row, 8 * chunk);
            ops::cp_async<16, Cache::cg>(dst, src);
        }
        ops::cp_commit();
    };
    // Quantized: a unit's codes and side records into the code stage (its rows are consecutive, so each plane's codes
    // and side records are contiguous, whole 16-byte copies), then, from the stage, into the tile's represented words
    // by decode_unit over a view of the stage: the words a decode from global memory gives.
    // Q8: the two stages of key codes (the k tile's bytes: 64 rows x 128 codes each).
    const auto key_codes  = [&](int i) { return reinterpret_cast<std::uint8_t*>(sm.k[0]) + i * (kKeyUnit * kD); };
    const auto stage_codes = [&](int unit) {
        if constexpr (Quantized) {
            const std::size_t page = kv_row(a.kv, lane, kv, unit * kKeyUnit);
            for (int plane = 0; plane < 2; ++plane) {
                const detail::KvForm form = detail::plane_form(a.kv, plane);
                const int code_copies = kKeyUnit * detail::code_bytes(form) / 16;
                const int side_copies = kKeyUnit * detail::side_bytes(form) / 16;
                const std::uint8_t* codes = detail::row_codes(a.kv, plane, form, page);
                const std::uint8_t* side  = detail::row_side(a.kv, plane, form, page);
                std::uint8_t* dst         = sm.code + plane * kCodePlane;
                for (int i = tid; i < code_copies + side_copies; i += kThreads) {
                    if (i < code_copies) {
                        if constexpr (Q8) { // a key row's 16-byte chunks XOR-swizzled (conflict-free ldmatrix)
                            if (plane == 0) {
                                const int row = i >> 3, chunk = i & 7;
                                ops::cp_async<16, Cache::cg>(key_codes(stage_of(unit)) + row * kD + ((chunk ^ (row & 7)) << 4), codes + 16 * i);
                                continue;
                            }
                        }
                        ops::cp_async<16, Cache::cg>(dst + 16 * i, codes + 16 * i);
                    } else {
                        ops::cp_async<16, Cache::cg>(dst + kKeyUnit * kCodeRowBytes + 16 * (i - code_copies),
                                                     side + 16 * (i - code_copies));
                    }
                }
            }
            ops::cp_commit();
        }
    };
    const auto decode_staged = [&] {
        if constexpr (Quantized && Int8) {
            // A thread decodes 8-value pieces, consecutive threads consecutive pieces of a row (a 16-byte chunk each of
            // the swizzled tile), each plane in its own loop: a row's 128 codes, then its two FP16 group scales.
            static_assert(kCodeRowBytes >= kD, "an int8 row's codes fit the stage's code rows");
            if constexpr (Q8) {
                const auto* side = reinterpret_cast<const std::uint16_t*>(sm.code + kKeyUnit * kCodeRowBytes);
                for (int i = tid; i < 2 * kKeyUnit; i += kThreads) { sm.key_scale[i >> 1][i & 1] = __half2float(__ushort_as_half(side[i])); }
            }
#pragma unroll 1
            for (int plane = Q8 ? 1 : 0; plane < 2; ++plane) {
                const std::uint8_t* codes = sm.code + plane * kCodePlane;
                const std::uint8_t* side  = codes + kKeyUnit * kCodeRowBytes;
                std::uint16_t* tile       = plane == 0 ? sm.k[0] : sm.v[0];
                for (int i = tid; i < kKeyUnit * (kD / 8); i += kThreads) {
                    const int row = i / (kD / 8), piece = i % (kD / 8);
                    const uint2 c = *reinterpret_cast<const uint2*>(codes + row * kD + 8 * piece);
                    const std::uint16_t scale = reinterpret_cast<const std::uint16_t*>(side + row * 4)[piece / 8];
                    *reinterpret_cast<uint4*>(tile + swz(row, 8 * piece)) =
                        plane == 0 ? detail::kv_decode8_int8<false>(c, scale) : detail::kv_decode8_int8<true>(c, scale);
                }
            }
        } else if constexpr (Quantized) {
            KvView staged = a.kv;
            staged.k      = reinterpret_cast<std::uint16_t*>(sm.code);
            staged.v      = reinterpret_cast<std::uint16_t*>(sm.code + kCodePlane);
            staged.k_side = sm.code + kKeyUnit * kCodeRowBytes;
            staged.v_side = sm.code + kCodePlane + kKeyUnit * kCodeRowBytes;
            detail::decode_unit(staged, 0, sm.k[0], sm.v[0], [](int row, int d) { return swz(row, d); }, tid, kThreads);
        }
    };

    if (u0 <= u1) {
        if constexpr (Quantized) {
            stage_codes(u0);
            ops::cp_wait<0>();
            __syncthreads();
            decode_staged();
        } else {
            load_unit(Segments ? u0 & 1 : 0, u0);
        }
    }
    // A unit's work, `Far` for a unit whose nearest distance is past the relative table (no table, no bias): the units ascend, so a CTA's far
    // units come first.
    const auto run_unit = [&]<bool Far>(const int unit) {
        int stage = 0;
        if constexpr (Quantized) {
            __syncthreads(); // the tile holds this unit; every reader of the code stage is done
            if (unit + 1 <= u1) { stage_codes(unit + 1); }
        } else {
            stage = stage_of(unit);
            if (unit + 1 <= u1) {
                load_unit(stage ^ 1, unit + 1);
                ops::cp_wait<1>();
            } else {
                ops::cp_wait<0>();
            }
            __syncthreads();
        }
        // The relative table's columns for this unit's distances cdmin .. cdmin + 127 (cdmin = p_first - j0 - 63),
        // transposed; zero past the table. A unit whose nearest distance is past the table (far: every key of it at
        // least kRelativeExtent before the CTA's first row) has each bias the zero product's +0: it builds no table
        // and no bias, the same bits (CTA-uniform; units ascend, so the far ones come first and no later unit
        // reads a table a far one skipped).
        const int j0 = unit * kKeyUnit, cdmin = p_first - j0 - 63;
        constexpr bool far = Far; // cdmin >= kRelativeExtent (far_unit)
        if (!far) {
            // The slice in 16-byte chunks of 8 distances, each two aligned chunks of the table (0 past it) shifted by the slice's first
            // distance's offset in its chunk of 8 (cdmin, anywhere, not a multiple of 8; a uniform shift over the CTA).
            const int shift = cdmin & 7, base = (cdmin - shift) / 8;
            const auto chunk_of = [&](int dim, int q) {
                return q >= 0 && q < kRelativeExtent / 8
                           ? __ldg(reinterpret_cast<const uint4*>(a.layer.relative_table + dim * kRelativeExtent + 8 * q))
                           : make_uint4(0U, 0U, 0U, 0U);
            };
            for (int i = tid; i < kRelDim * (kTableColumns / 8); i += kThreads) {
                const int dim = i / (kTableColumns / 8), chunk = i % (kTableColumns / 8);
                const uint4 lo = chunk_of(dim, base + chunk), hi = shift != 0 ? chunk_of(dim, base + chunk + 1) : lo;
                // Words `shift` BF16 lanes on: by 2 words (shift & 4), 1 word (shift & 2), half a word (shift & 1), selects of a uniform
                // value (not an indexed array: that goes to local memory).
                const std::uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                std::uint32_t y[5];
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const std::uint32_t a = (shift & 4) != 0 ? w[j + 2] : w[j];
                    const std::uint32_t b = (shift & 4) != 0 ? w[j + 3 < 8 ? j + 3 : 7] : w[j + 1 < 8 ? j + 1 : 7];
                    y[j] = (shift & 2) != 0 ? b : a;
                }
                std::uint32_t out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { out[j] = (shift & 1) != 0 ? (y[j] >> 16) | (y[j + 1] << 16) : y[j]; }
                *reinterpret_cast<uint4*>(sm.table[dim] + 8 * (chunk ^ (dim & 7))) = make_uint4(out[0], out[1], out[2], out[3]);
            }
            __syncthreads();
        }
        if (warp_live && unit >= w_lo && unit <= w_hi) {
            // The warp's bias for distances wdmin .. wdmin + 79 (wdmin = wpos0 - j0 - 63; row r, key c: index r - c + 63): bf16
            // of r P[:, d], one m16n8k16 step (A the 16 rows' r, B 8 distances of the table's columns; FP32 accumulation from
            // zero). An element reads only its own row and distance, so its bits do not depend on the call's width.
            const int off = wc0 - c0;
            if (!far) {
                // r of the rows as the A fragment (a row's BF16 pair at dims 2 t4 and 8 + 2 t4), read at each near unit so no
                // register holds it across the far ones.
                const std::uint16_t* p0 = a.ws.r + (static_cast<std::size_t>(min(wc0 + g, last_col)) * kHeads + head) * kRelDim;
                const std::uint16_t* p1 = a.ws.r + (static_cast<std::size_t>(min(wc0 + g + 8, last_col)) * kHeads + head) * kRelDim;
                const unsigned ra0 = *reinterpret_cast<const unsigned*>(p0 + 2 * t4), ra1 = *reinterpret_cast<const unsigned*>(p1 + 2 * t4);
                const unsigned ra2 = *reinterpret_cast<const unsigned*>(p0 + 8 + 2 * t4), ra3 = *reinterpret_cast<const unsigned*>(p1 + 8 + 2 * t4);
#pragma unroll
                for (int pair = 0; pair < kBiasColumns / 16; ++pair) {
                    // ldmatrix x4 trans: dims 0 .. 15 (lane & 15) of distances off + 16 pair + 8 (lane >> 4) .. + 7 (b[0], b[1] the first n8 tile's,
                    // b[2], b[3] the second's).
                    unsigned b[4];
                    ldmatrix_x4_t(b[0], b[1], b[2], b[3], smem_addr(sm.table[0] + table_swz(ln & 15, off + 16 * pair + 8 * (ln >> 4))));
                    float c[2][4] = {};
                    mma_bf16(c[0][0], c[0][1], c[0][2], c[0][3], ra0, ra1, ra2, ra3, b[0], b[1]);
                    mma_bf16(c[1][0], c[1][1], c[1][2], c[1][3], ra0, ra1, ra2, ra3, b[2], b[3]);
#pragma unroll
                    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
                        for (int hr = 0; hr < 2; ++hr) {
                            *reinterpret_cast<unsigned*>(&sm.bias[warp][g + 8 * hr][8 * (2 * pair + tile) + 2 * t4]) =
                                pack_bf16(canon::f32_to_bf16_rn(c[tile][2 * hr]), canon::f32_to_bf16_rn(c[tile][2 * hr + 1]));
                        }
                    }
                }
            }
            __syncwarp();
            // Scores: 8 key tiles of 8.
            [[maybe_unused]] const std::uint16_t* ks = sm.k[stage];
            float sc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0F;
                const int krow = 8 * nt + (ln & 7);
                if constexpr (Q8) {
                    const std::uint8_t* codes = key_codes(stage_of(unit)) + krow * kD;
                    const float4 sk = *reinterpret_cast<const float4*>(sm.key_scale[8 * nt + 2 * t4]);
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        // ldmatrix x4: the group's two k32 steps (codes 64 grp + 16 m, m the matrix) of keys 8nt .. 8nt + 7.
                        unsigned b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], smem_addr(codes + (((4 * grp + (ln >> 3)) ^ (krow & 7)) << 4)));
                        int isum[4];
                        ::infernix::ggml::a8::mma_k32_magic(isum, qa[2 * grp][0], qa[2 * grp][1], qa[2 * grp][2], qa[2 * grp][3], b[0], b[1]);
                        mma_s8(isum[0], isum[1], isum[2], isum[3], qa[2 * grp + 1][0], qa[2 * grp + 1][1], qa[2 * grp + 1][2],
                               qa[2 * grp + 1][3], b[2], b[3]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float sum = canon::add_rn(canon::f32_from_bits(static_cast<std::uint32_t>(isum[e])), ::infernix::ggml::a8::kMinusMagic);
                            const float u   = canon::mul_rn(sum, (e & 1) == 0 ? (grp == 0 ? sk.x : sk.y) : (grp == 0 ? sk.z : sk.w));
                            sc[nt][e] = grp == 0 ? canon::mul_rn(u, qw[e >> 1][0]) : canon::fma_rn(u, qw[e >> 1][1], sc[nt][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int s = 0; s < 8; s += 2) {
                        // ldmatrix x4: k16 steps s and s + 1 of keys 8nt .. 8nt + 7.
                        const int col = 16 * s + 8 * (ln >> 3);
                        unsigned b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], smem_addr(ks + swz(krow, col)));
                        mma_bf16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], qa[s][0], qa[s][1], qa[s][2], qa[s][3], b[0], b[1]);
                        mma_bf16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], qa[s + 1][0], qa[s + 1][1], qa[s + 1][2],
                                 qa[s + 1][3], b[2], b[3]);
                    }
                }
            }
            // t = (S / sqrt 128 + bias) log2 e, masked -inf; the unit's row maxima. An open unit (every key of it
            // visible to every row of the warp: at or after the lane's first position, at or before the warp's first
            // row, inside the window of its last row) needs no mask: the same values without the per-key test.
            const bool open = j0 >= first && wpos0 >= j0 + (kKeyUnit - 1) && (full || wpos0 + 15 - j0 < kWindow);
            float mu[2] = {neg_inf(), neg_inf()};
            if (open) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int hr = e >> 1, key = 8 * nt + 2 * t4 + (e & 1);
                        const int r  = g + 8 * hr;
                        const float bias = far ? 0.0F : canon::bf16_to_f32(sm.bias[warp][r][r - key + 63]);
                        if constexpr (Q8) {
                            if (!far) { sc[nt][e] = canon::fma_rn(bias, kLog2e, sc[nt][e]); }
                        } else {
                            const float s = canon::add_rn(canon::mul_rn(sc[nt][e], kInvSqrtD), bias);
                            sc[nt][e]     = canon::mul_rn(s, kLog2e);
                        }
                        mu[hr]           = sc[nt][e] > mu[hr] ? sc[nt][e] : mu[hr];
                    }
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int hr = e >> 1, key = 8 * nt + 2 * t4 + (e & 1);
                        const int r  = g + 8 * hr;
                        const int kpos = j0 + key, dist = pos_g[hr] - kpos;
                        const bool visible = dist >= 0 && (full || dist < kWindow) && kpos >= first;
                        const float bias = far ? 0.0F : canon::bf16_to_f32(sm.bias[warp][r][r - key + 63]);
                        if constexpr (Q8) {
                            const float t = far ? sc[nt][e] : canon::fma_rn(bias, kLog2e, sc[nt][e]);
                            sc[nt][e]     = visible ? t : neg_inf();
                        } else {
                            const float s = canon::add_rn(canon::mul_rn(sc[nt][e], kInvSqrtD), bias);
                            sc[nt][e]     = visible ? canon::mul_rn(s, kLog2e) : neg_inf();
                        }
                        mu[hr]           = sc[nt][e] > mu[hr] ? sc[nt][e] : mu[hr];
                    }
                }
            }
            float scale[2];
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    const float other = __shfl_xor_sync(kAll, mu[hr], o);
                    mu[hr]            = other > mu[hr] ? other : mu[hr];
                }
                // A row with no visible key here: c = 1, p = 0 (its state unchanged).
                const bool live = mu[hr] != neg_inf();
                const float m   = live ? (mu[hr] > m_row[hr] ? mu[hr] : m_row[hr]) : m_row[hr];
                scale[hr]       = live ? (m_row[hr] == neg_inf() ? 0.0F : ex2(canon::add_rn(m_row[hr], -m))) : 1.0F;
                mu[hr]          = live ? m : neg_inf(); // the exponent base of this unit's p
                m_row[hr]       = m;
            }
            float lsum[2] = {0.0F, 0.0F};
            unsigned pa[4][4]; // P as FP16 A fragments of the 4 k16 steps over the unit's keys
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int hr = e >> 1;
                    // An open unit's rows each see a finite key, so no p is a masked key's or a dead row's zero.
                    p[e] = open || (mu[hr] != neg_inf() && sc[nt][e] != neg_inf()) ? ex2(canon::add_rn(sc[nt][e], -mu[hr]))
                                                                                  : 0.0F;
                    lsum[hr] = canon::add_rn(lsum[hr], p[e]);
                }
                pa[nt >> 1][(nt & 1) * 2]     = pack_half2(p[0], p[1]);
                pa[nt >> 1][(nt & 1) * 2 + 1] = pack_half2(p[2], p[3]);
            }
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) { lsum[hr] = canon::add_rn(lsum[hr], __shfl_xor_sync(kAll, lsum[hr], o)); }
                l_row[hr] = canon::fma_rn(l_row[hr], scale[hr], lsum[hr]);
            }
            // The rescale, skipped when every row of the warp keeps its maximum (c = 1: x * 1 is x, the same bits); at
            // depth the running maxima rarely move.
            if (__any_sync(kAll, scale[0] != 1.0F || scale[1] != 1.0F)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] = canon::mul_rn(acc[n][0], scale[0]);
                    acc[n][1] = canon::mul_rn(acc[n][1], scale[0]);
                    acc[n][2] = canon::mul_rn(acc[n][2], scale[1]);
                    acc[n][3] = canon::mul_rn(acc[n][3], scale[1]);
                }
            }
            pv_unit<Pv16>(acc, pa, sm.v[stage], ln);
        }
        __syncthreads(); // the stage is refilled next
        if constexpr (Quantized) {
            if (unit + 1 <= u1) {
                ops::cp_wait<0>();
                __syncthreads(); // every thread's copies into the code stage have landed
                decode_staged();
            }
        }
    };
    // A wide CTA's segment boundary before `unit`: each live warp merges its finished segment into the slot's total (the
    // CTA's first segment, the lane's first unit's, is stored as it is) and starts the next from (-inf, 0, 0).
    const auto boundary = [&](int unit) {
        if (warp_live) {
            float4* const at = slot();
            if (unit / kSegmentUnits - 1 > first / (kKeyUnit * kSegmentUnits)) {
                const float4 ml = __ldcg(at + 16 * kWarps * 32);
                const MergeRow row[2] = {merge_row(ml.x, ml.z, m_row[0], l_row[0]), merge_row(ml.y, ml.w, m_row[1], l_row[1])};
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const float4 t = __ldcg(at + n * kWarps * 32);
                    acc[n][0] = merge_value(row[0], t.x, acc[n][0]);
                    acc[n][1] = merge_value(row[0], t.y, acc[n][1]);
                    acc[n][2] = merge_value(row[1], t.z, acc[n][2]);
                    acc[n][3] = merge_value(row[1], t.w, acc[n][3]);
                }
                m_row[0] = row[0].m, m_row[1] = row[1].m, l_row[0] = row[0].l, l_row[1] = row[1].l;
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                __stcg(at + n * kWarps * 32, make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]));
                acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
            }
            __stcg(at + 16 * kWarps * 32, make_float4(m_row[0], m_row[1], l_row[0], l_row[1]));
            m_row[0] = m_row[1] = neg_inf();
            l_row[0] = l_row[1] = 0.0F;
        }
    };
    const auto far_unit = [&](int unit) { return p_first - unit * kKeyUnit - 63 >= kRelativeExtent; };
    // The units in runs (a wide segmented CTA's segments, else one run): far units first (they ascend), then near.
    int unit = u0;
    if constexpr (Segments) {
        for (;;) {
            const int run_end = segmented ? min(u1, unit / kSegmentUnits * kSegmentUnits + kSegmentUnits - 1) : u1;
            for (; unit <= run_end && far_unit(unit); ++unit) { run_unit.template operator()<true>(unit); }
            for (; unit <= run_end; ++unit) { run_unit.template operator()<false>(unit); }
            if (unit > u1) { break; }
            boundary(unit);
        }
    } else {
        for (; unit <= u1 && far_unit(unit); ++unit) { run_unit.template operator()<true>(unit); }
        for (; unit <= u1; ++unit) { run_unit.template operator()<false>(unit); }
    }
    pdl::trigger_dependents();
    if (segmented) {
        // The last segment: merged with the slot's total in registers; then the slot goes back.
        if (warp_live) {
            float4* const at = slot();
            const float4 ml  = __ldcg(at + 16 * kWarps * 32);
            const MergeRow row[2] = {merge_row(ml.x, ml.z, m_row[0], l_row[0]), merge_row(ml.y, ml.w, m_row[1], l_row[1])};
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float4 t = __ldcg(at + n * kWarps * 32);
                acc[n][0] = merge_value(row[0], t.x, acc[n][0]);
                acc[n][1] = merge_value(row[0], t.y, acc[n][1]);
                acc[n][2] = merge_value(row[1], t.z, acc[n][2]);
                acc[n][3] = merge_value(row[1], t.w, acc[n][3]);
            }
            m_row[0] = row[0].m, m_row[1] = row[1].m, l_row[0] = row[0].l, l_row[1] = row[1].l;
        }
        __syncthreads();
        if (tid == 0) { atomicAnd(&a.ws.counters[sm.slot / 32], ~(1U << (sm.slot % 32))); }
    }
    if (Segments && split != 0) {
        // This segment's partial for the warp's rows: record [column][head][segment] (m, l, -, -, acc; `split` records a
        // column's head, the call's segments), then the tile's last segment CTA merges every segment's in order (a full
        // visit: the tile's units from the lane's first).
        const int segment = static_cast<int>(blockIdx.z);
        const int s_first = a.map.first[lane] / kKeyUnit / kSegmentUnits;
        const int s_last  = a.map.position[last_col] / kKeyUnit / kSegmentUnits;
        if (warp_live) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int col = wc0 + g + 8 * hr;
                if (col > last_col) { continue; }
                float* rec = a.ws.stats + ((static_cast<std::size_t>(col) * kHeads + head) * split + segment) * detail::kStatWords;
                if (t4 == 0) { __stcg(reinterpret_cast<float2*>(rec), make_float2(m_row[hr], l_row[hr])); }
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    __stcg(reinterpret_cast<float2*>(rec + 4 + 8 * n + 2 * t4), make_float2(acc[n][2 * hr], acc[n][2 * hr + 1]));
                }
            }
        }
        __threadfence();
        __syncthreads();
        std::uint32_t* const counter = a.ws.counters + tile * kKvHeads + kv;
        if (tid == 0) { sm.last = atomicAdd(counter, 1U) == static_cast<unsigned>(s_last - s_first) ? 1 : 0; }
        __syncthreads();
        if (sm.last == 0) { return; }
        __threadfence();
        if (tid == 0) { *counter = 0U; } // every segment CTA of the tile has counted: ready for the next call
        if (!warp_live) { return; }
        // T: segment s_first's partial; then merge(T, P) for each later segment in order.
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int col = min(wc0 + g + 8 * hr, last_col); // a row past the call repeats the last's (never stored)
            const float* base = a.ws.stats + (static_cast<std::size_t>(col) * kHeads + head) * split * detail::kStatWords;
            const float2 ml   = __ldcg(reinterpret_cast<const float2*>(base + s_first * detail::kStatWords));
            m_row[hr] = ml.x, l_row[hr] = ml.y;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float2 t = __ldcg(reinterpret_cast<const float2*>(base + s_first * detail::kStatWords + 4 + 8 * n + 2 * t4));
                acc[n][2 * hr] = t.x, acc[n][2 * hr + 1] = t.y;
            }
            for (int s = s_first + 1; s <= s_last; ++s) {
                const float* rec    = base + s * detail::kStatWords;
                const float2 p      = __ldcg(reinterpret_cast<const float2*>(rec));
                const MergeRow merge = merge_row(m_row[hr], l_row[hr], p.x, p.y);
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const float2 v = __ldcg(reinterpret_cast<const float2*>(rec + 4 + 8 * n + 2 * t4));
                    acc[n][2 * hr]     = merge_value(merge, acc[n][2 * hr], v.x);
                    acc[n][2 * hr + 1] = merge_value(merge, acc[n][2 * hr + 1], v.y);
                }
                m_row[hr] = merge.m, l_row[hr] = merge.l;
            }
        }
    }
    if (!warp_live) { return; }
    if constexpr (Quantized) {
        if (detail::rotated_pool(a)) { unrotate_rows(acc, t4); }
    }
    // The sink, the division, the gate.
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int col = wc0 + g + 8 * hr;
        if (col > last_col) { continue; }
        const float sink = canon::bf16_to_f32(a.in.sink[static_cast<std::size_t>(col) * kHeads + head]);
        const float l    = canon::add_rn(l_row[hr], ex2(canon::add_rn(canon::mul_rn(sink, kLog2e), -m_row[hr])));
        const std::uint16_t* gate = a.in.gate + static_cast<std::size_t>(col) * kQWidth + head * kD;
        std::uint16_t* out        = a.out + static_cast<std::size_t>(col) * kQWidth + head * kD;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int d = 8 * n + 2 * t4;
            std::uint16_t y[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float v = canon::add_rn(acc[n][2 * hr + e], 0.0F); // -0 as +0
                const float q = canon::bf16_to_f32(canon::f32_to_bf16_rn(canon::div_rn(v, l)));
                y[e] = canon::f32_to_bf16_rn(canon::mul_rn(q, canon::sigmoid_c(canon::bf16_to_f32(gate[d + e]))));
            }
            *reinterpret_cast<unsigned*>(out + d) = pack_bf16(y[0], y[1]);
        }
    }
}

} // namespace

void attention_prompt(const AttentionArgs& a, cudaStream_t stream, std::int32_t last_position) {
    if (a.columns <= 0 || a.columns > a.ws.capacity || a.host_groups == nullptr || a.groups <= 0) {
        throw std::invalid_argument("inkling2 attention_prompt: 1..capacity columns, its groups on the host");
    }
    // Several lanes: each lane's consecutive columns (no padding) in tiles of its own from its first column.
    PromptTiles tiles;
    bool one_lane = true;
    for (int g = 1; g < a.groups; ++g) { one_lane = one_lane && a.host_groups[3 * g + 2] == a.host_groups[2]; }
    if (!one_lane) {
        std::int32_t covered = 0, tile_lane = -1;
        for (int g = 0; g < a.groups; ++g) {
            const std::int32_t col = a.host_groups[3 * g], count = a.host_groups[3 * g + 1], lane = a.host_groups[3 * g + 2];
            covered += count;
            for (std::int32_t c = col; c < col + count; ++c) {
                // The column extends the open tile if it is the same lane's next column and the tile has room.
                const bool extend = tiles.count > 0 && lane == tile_lane && tiles.end[tiles.count - 1] == c &&
                                    tiles.end[tiles.count - 1] - tiles.begin[tiles.count - 1] < kTileColumns;
                if (extend) {
                    ++tiles.end[tiles.count - 1];
                    continue;
                }
                if (tiles.count == kMaxPromptTiles) {
                    throw std::invalid_argument("inkling2 attention_prompt: a call of several lanes takes at most 160 tiles");
                }
                tiles.begin[tiles.count] = c;
                tiles.end[tiles.count]   = c + 1;
                ++tiles.count;
                tile_lane = lane;
            }
        }
        if (covered != a.columns) {
            throw std::invalid_argument("inkling2 attention_prompt: a call of several lanes has no padding columns");
        }
    }
    detail::check_attention_args(a);
    detail::launch_attention_prologue(a, stream);
    constexpr int plain_bytes = static_cast<int>(sizeof(SharedT<false>));
    constexpr int coded_bytes = static_cast<int>(sizeof(SharedT<true>));
    constexpr int q8_bytes    = static_cast<int>(sizeof(SharedT<true, true>));
    static const bool attribute = [] {
        const auto allow = [](auto kernel, int bytes) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        };
        allow(attention_prompt_kernel<false>, plain_bytes);
        allow(attention_prompt_kernel<true>, coded_bytes);
        allow(attention_prompt_kernel<true, true>, coded_bytes);
        allow(attention_prompt_kernel<false, false, false, true>, plain_bytes);
        allow(attention_prompt_kernel<true, false, false, true>, coded_bytes);
        allow(attention_prompt_kernel<true, true, false, true>, coded_bytes);
        allow(attention_prompt_kernel<true, true, true, false>, q8_bytes);
        allow(attention_prompt_kernel<true, true, true, true>, q8_bytes);
        allow(attention_prompt_kernel<false, false, false, false, true>, plain_bytes);
        allow(attention_prompt_kernel<true, false, false, false, true>, coded_bytes);
        allow(attention_prompt_kernel<true, true, false, false, true>, coded_bytes);
        allow(attention_prompt_kernel<false, false, false, true, true>, plain_bytes);
        allow(attention_prompt_kernel<true, false, false, true, true>, coded_bytes);
        allow(attention_prompt_kernel<true, true, false, true, true>, coded_bytes);
        allow(attention_prompt_kernel<true, true, true, false, true>, q8_bytes);
        allow(attention_prompt_kernel<true, true, true, true, true>, q8_bytes);
        return true;
    }();
    (void)attribute;
    // The SMs, and the CTAs they hold at once, which a wide call's slots must cover (every instance runs one CTA an SM).
    static const int sms = [] {
        int device = 0, count = 0, most = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        const auto occupancy = [&](auto kernel, int bytes) {
            int blocks = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, static_cast<std::size_t>(bytes)));
            most = std::max(most, blocks);
        };
        occupancy(attention_prompt_kernel<false>, plain_bytes);
        occupancy(attention_prompt_kernel<true>, coded_bytes);
        occupancy(attention_prompt_kernel<true, true>, coded_bytes);
        occupancy(attention_prompt_kernel<true, true, true, false>, q8_bytes);
        occupancy(attention_prompt_kernel<false, false, false, false, true>, plain_bytes);
        occupancy(attention_prompt_kernel<true, false, false, false, true>, coded_bytes);
        occupancy(attention_prompt_kernel<true, true, false, false, true>, coded_bytes);
        occupancy(attention_prompt_kernel<true, true, true, false, true>, q8_bytes);
        if (count * most > kSlots) {
            throw std::runtime_error("inkling2 attention_prompt: the GPU holds more CTAs than the merge workspace's slots");
        }
        return count;
    }();
    const bool quantized = detail::quantized_pool(a);
    const bool int8      = a.kv.codec == KvCodec::Int8G64;
    if (reinterpret_cast<std::uintptr_t>(a.layer.relative_table) % 16 != 0) {
        throw std::invalid_argument("inkling2 attention_prompt: the relative table needs 16-byte alignment");
    }
    // The int8 scores read a full visit's pool. A sliding visit is staged as BF16 in a wide call and reads its own ring in a narrow one, so
    // a window's rows keep the BF16 scores at every width. PV16 runs in every instance.
    const bool q8 = int8 && a.layer.full && a.int8_scores;
    dim3 grid(static_cast<unsigned>(tiles.count != 0 ? tiles.count : (a.columns + kTileColumns - 1) / kTileColumns),
              kKvHeads);
    // A full visit runs the Segments instance where a CTA may span segments: positions past the first segment, an unknown
    // last position, or under capture (a graph replays at other positions). A narrow call (its grid short of the SMs)
    // of a full visit past one segment runs each segment as CTAs of its own, the same bits; not under capture (a graph
    // would bake the segment count of this call's positions).
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    const bool segmented = a.layer.full &&
                           (capturing || last_position < 0 || last_position >= kKeyUnit * kSegmentUnits);
    const int segments = segmented && last_position >= 0 ? last_position / (kKeyUnit * kSegmentUnits) + 1 : 1;
    // Its records [column][head][segment] fit the workspace's kMaxAttentionColumns x kHeads x kFullSplits.
    const bool split   = segmented && !capturing && segments >= 2 && a.columns * segments <= kMaxAttentionColumns * kFullSplits &&
                       static_cast<int>(grid.x) <= kMaxSplitTiles && static_cast<int>(grid.x) * kKvHeads < sms;
    if (split) { grid.z = static_cast<unsigned>(segments); }
    const pdl::LaunchConfig config{grid, dim3(kThreads),
                                   static_cast<std::size_t>(q8 ? q8_bytes : quantized ? coded_bytes : plain_bytes), stream};
    const auto pick = [&]<bool S>() {
        return q8           ? (a.pv16 ? attention_prompt_kernel<true, true, true, true, S> : attention_prompt_kernel<true, true, true, false, S>)
               : !quantized ? (a.pv16 ? attention_prompt_kernel<false, false, false, true, S> : attention_prompt_kernel<false, false, false, false, S>)
               : int8       ? (a.pv16 ? attention_prompt_kernel<true, true, false, true, S> : attention_prompt_kernel<true, true, false, false, S>)
                            : (a.pv16 ? attention_prompt_kernel<true, false, false, true, S> : attention_prompt_kernel<true, false, false, false, S>);
    };
    const auto kernel = segmented ? pick.template operator()<true>() : pick.template operator()<false>();
    CUDA_CHECK(pdl::launch_consumer(config, kernel, a, tiles, split ? segments : 0));
}

} // namespace infernix::ops::inkling2
