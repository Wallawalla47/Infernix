// The certified head (include/infernix/ops/certified_head.h, where the bound is proved). Kernels of a call, in launch order:
//
//   prepare  one CTA a column: the int8 copy of x by groups of 64 in the order the fragments read, and what the bound takes of the column: Y, 15.5 times
//            the group's sum, X_g, and the tail D + 2^-9 X that each row's norm multiplies. Every norm is rounded up.
//   bound    u[r, t] for every row, streamed through registers like the packed head's own kernel (bf16_p12_direct.cuh: no barrier paces it), four warps
//            splitting K; written into the logits' own storage.
//   first    kShares CTAs a tile of eight columns, each its share of the rows (four at a time, so that neighbours, the digits say, lie in several shares): the
//            best bound of a column in the share, computed with the head itself. Any rows would do: they only place the bar, and good ones place it high.
//   bar      one CTA a column: the k-th largest of those exact values, less the BF16 step and the caller's slack.
//   sift     the same shares again: a row whose bound does not reach the bar becomes -infinity; every other one is computed with the head itself. A share
//            takes as many as there are, all of them if need be: no list, no capacity, no fallback. A row is read once for the tile's eight columns, so
//            columns whose best rows lie close together (the ones behind a wrong draft) cost one more read of the head at the most, not one each.
//
// The exact values come from a scorer that repeats the whole head's arithmetic for sixteen rows and eight columns. test_certified_head.cpp holds it to the whole
// head's bits.

#include "infernix/ops/certified_head.h"

#include "infernix/ops/embedding.h"
#include "ops/certified_head/certified_head_testing.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/pdl.cuh"
#include "ops/common/bytes.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/bf16_p12/bf16_p12_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kGroup      = 64;
constexpr int kTileRows   = 16;
constexpr int kShares     = 512; // CTAs of `first` and `sift` a tile of eight columns: 262,144 rows are one load a lane and column
constexpr int kUnit       = 4;   // rows a lane reads at once; a share takes every kShares-th unit
constexpr int kTeam       = 4;   // warps of a share, and of a bound tile's K
constexpr int kTeamThreads = kTeam * 32;
constexpr float kCentre   = 15.5F;
constexpr float kRounding = 0x1p-9F; // of N X: every FP32 rounding of the bound and of the head (the header's proof needs 2^-12)

__device__ __forceinline__ float none() { return __int_as_float(0xff800000); }

// What the bound takes of a column's group.
struct ColumnGroup {
    float unit;    // Y
    float centre;  // 15.5 sum q
    float norm;    // X_g, rounded up
    float unused;
};

struct Columns {
    const std::int8_t* codes;   // [T rounded up to 8][K], fragment order
    const ColumnGroup* groups;  // [T rounded up to 8][K / 64]
    const float* tails;         // [T]
};

// ---- prepare

constexpr int kPrepareThreads = 256;

// Eight lanes a group, eight values each. Fragment order inside a group: value 16 h + 4 t + b lies at 16 t + 4 h + b, so lane t of a quad reads its four words
// (h = 0..3) with one load.
__global__ void __launch_bounds__(kPrepareThreads)
    prepare_kernel(const bf16* __restrict__ x, int K, int columns, float shrink, std::int8_t* __restrict__ codes, ColumnGroup* __restrict__ groups,
                   float* __restrict__ tails) {
    pdl::enter();
    __shared__ float partial[2][kPrepareThreads / 32];
    const int column = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const bool real  = column < columns;
    float square = 0.0F, miss = 0.0F; // of x, and of x less its copy
    for (int item = tid; item < K / 8; item += kPrepareThreads) {
        const int group = item / 8, octet = item % 8;
        float v[8] = {};
        if (real) {
            const uint4 raw    = __ldcg(reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(column) * K) + item);
            const bf16* values = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = __bfloat162float(values[j]); }
        }
        float peak = 0.0F, own = 0.0F;
        bool finite = true;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            peak   = fmaxf(peak, fabsf(v[j]));
            own    = fmaf(v[j], v[j], own);
            finite = finite && isfinite(v[j]);
        }
        if (!finite) { own = __int_as_float(0x7fc00000); } // a column with a NaN or an infinity bounds nothing: every row is computed
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, offset));
        }
        const float unit = peak / 127.0F, inverse = unit > 0.0F ? 1.0F / unit : 0.0F;
        int sum = 0;
        std::int8_t* const into = codes + static_cast<std::size_t>(column) * K + group * kGroup;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = max(-127, min(127, __float2int_rn(v[j] * inverse)));
            sum += q;
            const float rest = fmaf(-unit, static_cast<float>(q), v[j]);
            miss             = fmaf(rest, rest, miss);
            const int k      = octet * 8 + j;
            into[16 * ((k % 16) / 4) + 4 * (k / 16) + k % 4] = static_cast<std::int8_t>(q);
        }
        square += own;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffU, sum, offset);
            own += __shfl_xor_sync(0xffffffffU, own, offset);
        }
        if (octet == 0) {
            groups[static_cast<std::size_t>(column) * (K / kGroup) + group] = {unit, kCentre * static_cast<float>(sum), sqrtf(own) * (1.0F + 0x1p-15F) * shrink, 0.0F};
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        square += __shfl_xor_sync(0xffffffffU, square, offset);
        miss += __shfl_xor_sync(0xffffffffU, miss, offset);
    }
    if (lane == 0) { partial[0][warp] = square, partial[1][warp] = miss; }
    __syncthreads();
    if (tid == 0 && real) {
        for (int w = 1; w < kPrepareThreads / 32; ++w) { square += partial[0][w], miss += partial[1][w]; }
        // Sums of at most 3,072 non-negative terms: relative error under 2^-12. The last term covers groups below 2^-40, whose squares may underflow:
        // all that they can add to a row's bound or to its logit is under 48 * 8 * 2^-40 N.
        tails[column] = ((sqrtf(miss) + kRounding * sqrtf(square)) * (1.0F + 0x1p-10F) + 0x1p-30F) * shrink;
    }
}

// ---- bound

struct BoundParams {
    const std::uint8_t* blocks;
    const float* norms;
    Columns columns;
    int rows;       // the screen's
    int valid_rows;
    int out_rows;   // the logits' column length
    int K;
    int count;      // T
    const std::uint32_t* masks;
    const std::int32_t* slots;
    int mask_words;
    float* out;
};

struct HeldBlock {
    uint4 low;  // the low four bits of the lane's 32 codes: words of rows g, g + 8 (K 0-31), g, g + 8 (K 32-63); a byte's low nibble is of the first half
    unsigned high; // their fifth bits: bit 8 b + q is byte b of fragment register q
    uint2 scales;  // binary16 S, R of row g, then of row g + 8
};

__device__ __forceinline__ float half_of(unsigned word, int h) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h == 0 ? word & 0xFFFFU : word >> 16)));
}

constexpr int kBoundRowWarps = 2, kBoundAhead = 6;
constexpr int kBoundThreads  = kBoundRowWarps * kTeamThreads;
constexpr int kBoundRows     = kBoundRowWarps * kTileRows;

template <int NT>
__global__ void __launch_bounds__(kBoundThreads) bound_kernel(BoundParams p) {
    __shared__ float partial[(kTeam - 1) * kBoundRowWarps * NT * 128];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int slice = warp / kBoundRowWarps, row_warp = warp % kBoundRowWarps;
    const int tile  = static_cast<int>(blockIdx.x) * kBoundRowWarps + row_warp;
    const int groups = p.K / kGroup, first = slice * groups / kTeam, last = (slice + 1) * groups / kTeam;
    const bool active = tile * kTileRows < p.rows;
    const std::uint8_t* const own = p.blocks + static_cast<std::size_t>(tile) * groups * kCertifiedBlockBytes;
    const auto load = [&](HeldBlock& into, int group) {
        const std::uint8_t* block = own + group * kCertifiedBlockBytes;
        into.low    = ld_nc_na<uint4>(block + 16 * lane);
        into.high   = ld_nc_na<unsigned>(block + 512 + 4 * lane);
        into.scales = ld_nc_na<uint2>(block + 640 + 8 * g);
    };
    HeldBlock held[kBoundAhead];
    if (active) {
#pragma unroll
        for (int a = 0; a < kBoundAhead; ++a) {
            if (first + a < last) { load(held[a], first + a); }
        }
    }
    pdl::enter(); // the copy is immutable: its first blocks are on their way before the column's are ready
    float acc[NT][4] = {};
    const auto compute = [&](const HeldBlock& block, int group) {
        constexpr unsigned kLow = 0x0F0F0F0FU, kTop = 0x10101010U;
        unsigned a[8];
        const unsigned words[4] = {block.low.x, block.low.y, block.low.z, block.low.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const unsigned low = q % 2 == 0 ? words[q / 2] : words[q / 2] >> 4;
            const unsigned top = q <= 4 ? block.high << (4 - q) : block.high >> (q - 4);
            a[q]               = (low & kLow) | (top & kTop);
        }
        const float s0 = half_of(block.scales.x, 0), r0 = half_of(block.scales.x, 1), s1 = half_of(block.scales.y, 0), r1 = half_of(block.scales.y, 1);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint4 b = *reinterpret_cast<const uint4*>(p.columns.codes + static_cast<std::size_t>(nt * 8 + g) * p.K + group * kGroup + 16 * t);
            int c0, c1, c2, c3;
            mma_s8s8_k32_zero(c0, c1, c2, c3, a[0], a[2], a[1], a[3], b.x, b.y);
            mma_s8(c0, c1, c2, c3, a[4], a[6], a[5], a[7], b.z, b.w);
            const float4 x0 = *reinterpret_cast<const float4*>(p.columns.groups + static_cast<std::size_t>(nt * 8 + 2 * t) * groups + group);
            const float4 x1 = *reinterpret_cast<const float4*>(p.columns.groups + static_cast<std::size_t>(nt * 8 + 2 * t + 1) * groups + group);
            acc[nt][0] = fmaf(r0, x0.z, fmaf(s0 * x0.x, static_cast<float>(c0) - x0.y, acc[nt][0]));
            acc[nt][1] = fmaf(r0, x1.z, fmaf(s0 * x1.x, static_cast<float>(c1) - x1.y, acc[nt][1]));
            acc[nt][2] = fmaf(r1, x0.z, fmaf(s1 * x0.x, static_cast<float>(c2) - x0.y, acc[nt][2]));
            acc[nt][3] = fmaf(r1, x1.z, fmaf(s1 * x1.x, static_cast<float>(c3) - x1.y, acc[nt][3]));
        }
    };
    if (active) {
#pragma unroll 1
        for (int group0 = first; group0 < last; group0 += kBoundAhead) {
#pragma unroll
            for (int a = 0; a < kBoundAhead; ++a) {
                const int group = group0 + a;
                if (group < last) {
                    const HeldBlock block = held[a];
                    if (group + kBoundAhead < last) { load(held[a], group + kBoundAhead); }
                    compute(block, group);
                }
            }
        }
    }
    const auto at = [&](int s, int nt, int q) { return (((s - 1) * kBoundRowWarps + row_warp) * NT + nt) * 128 + q * 32 + lane; };
    if (slice > 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { partial[at(slice, nt, q)] = acc[nt][q]; }
        }
    }
    __syncthreads();
    if (slice != 0 || !active) { return; }
#pragma unroll
    for (int s = 1; s < kTeam; ++s) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { acc[nt][q] += partial[at(s, nt, q)]; }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = tile * kTileRows + g + 8 * h;
        if (row >= p.out_rows) { continue; }
        const float norm = __ldg(p.norms + row);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int column = nt * 8 + 2 * t + c;
                if (column >= p.count) { continue; }
                bool exists = row < p.valid_rows;
                if (p.masks != nullptr && exists) {
                    const int slot = __ldcg(p.slots + column);
                    exists         = slot < 0 || (__ldcg(p.masks + static_cast<std::size_t>(slot) * p.mask_words + row / 32) >> (row % 32) & 1U) != 0;
                }
                p.out[static_cast<std::size_t>(column) * p.out_rows + row] = exists ? fmaf(norm, p.columns.tails[column], acc[nt][2 * h + c]) : none();
            }
        }
    }
}

// ---- The whole head's arithmetic for sixteen rows

// Sixteen rows in shared memory and their logits in the tile's eight columns (first .. first + 7): every thread of the team calls score() between two barriers of
// its own. `wanted` names the columns each row is computed for; a scorer may give the others too.
struct Tile {
    int row[kTileRows];
    unsigned wanted[kTileRows]; // bit c: column first + c
    float value[kTileRows][8];
    float partial[kTeam][128]; // the K slices' sums
};

// A bf16_p12 head as bf16_p12_direct.cuh sums it with four K slices.
struct PackedScorer {
    const std::uint8_t* codes;
    const std::uint8_t* nibbles;
    const unsigned* words;
    const unsigned* escapes;

    __device__ __forceinline__ void score(Tile& s, const bf16* x, int K, int first, int columns) const {
        constexpr int AH = 2;
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, slice = tid >> 5, g = lane >> 2, t = lane & 3;
        const int steps = K / 128, from = slice * steps / kTeam, to = (slice + 1) * steps / kTeam;
        detail::P12Row rows[2];
        const std::uint8_t* code_rows[2];
        const std::uint8_t* nibble_rows[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::int64_t row = s.row[g + 8 * h];
            rows[h]                = detail::p12_row(words, row);
            code_rows[h]           = codes + row * K + 16 * t;
            nibble_rows[h]         = nibbles + row * (K / 2) + 8 * t;
        }
        struct Chunks {
            uint4 lo, hi;
            uint2 nlo, nhi;
        } held[AH][2];
        const auto load = [&](Chunks(&into)[2], int step) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const std::uint8_t* c = code_rows[h] + step * 128;
                const std::uint8_t* n = nibble_rows[h] + step * 64;
                into[h].lo            = __ldg(reinterpret_cast<const uint4*>(c));
                into[h].hi            = __ldg(reinterpret_cast<const uint4*>(c + 64));
                into[h].nlo           = __ldg(reinterpret_cast<const uint2*>(n));
                into[h].nhi           = __ldg(reinterpret_cast<const uint2*>(n + 32));
            }
        };
        const int token          = first + g;
        const bool there         = token < columns;
        const bf16* const own    = x + static_cast<std::size_t>(there ? token : 0) * K;
        float acc[4]             = {};
#pragma unroll
        for (int a = 0; a < AH; ++a) {
            if (from + a < to) { load(held[a], from + a); }
        }
#pragma unroll 1
        for (int step0 = from; step0 < to; step0 += AH) {
#pragma unroll
            for (int a = 0; a < AH; ++a) {
                const int step = step0 + a;
                if (step >= to) { continue; }
                Chunks now[2] = {held[a][0], held[a][1]};
                if (step + AH < to) { load(held[a], step + AH); }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int chunk = step * 16 + (j < 2 ? 2 * t + j : 6 + 2 * t + j); // {2t, 2t + 1, 8 + 2t, 9 + 2t}
                    uint4 w[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const Chunks& c    = now[h];
                        const uint2 code   = j == 0 ? make_uint2(c.lo.x, c.lo.y) : j == 1 ? make_uint2(c.lo.z, c.lo.w) : j == 2 ? make_uint2(c.hi.x, c.hi.y) : make_uint2(c.hi.z, c.hi.w);
                        const unsigned nib = j == 0 ? c.nlo.x : j == 1 ? c.nlo.y : j == 2 ? c.nhi.x : c.nhi.y;
                        w[h]               = detail::p12_decode_chunk(code, nib, rows[h], chunk, escapes);
                    }
                    uint4 xv = make_uint4(0, 0, 0, 0);
                    if (there) { xv = __ldcg(reinterpret_cast<const uint4*>(own + chunk * 8)); }
                    mma_bf16(acc[0], acc[1], acc[2], acc[3], w[0].x, w[1].x, w[0].y, w[1].y, xv.x, xv.y);
                    mma_bf16(acc[0], acc[1], acc[2], acc[3], w[0].z, w[1].z, w[0].w, w[1].w, xv.z, xv.w);
                }
            }
        }
        if (slice > 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { s.partial[slice][q * 32 + lane] = acc[q]; }
        }
        __syncthreads();
        if (slice != 0) { return; }
#pragma unroll
        for (int other = 1; other < kTeam; ++other) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { acc[q] += s.partial[other][q * 32 + lane]; }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) { s.value[g + 8 * (q >> 1)][2 * t + (q & 1)] = acc[q]; }
    }
};

// ---- first and sift

struct ShareParams {
    const bf16* x;
    int K;
    int columns;
    int rows;       // the logits' column length
    float* logits;  // bounds going in
    float* firsts;  // [T][kShares]
    const float* bars; // [T]
};

// The lane's rows of a share: unit `share + kShares * (tid + kTeamThreads * pass)`.
__device__ __forceinline__ int unit_row(int share, int tid, int pass) { return (share + kShares * (tid + kTeamThreads * pass)) * kUnit; }

// The logits' column length need not be a multiple of four: a unit past the end reads -infinity.
__device__ __forceinline__ void load_unit(float (&v)[kUnit], const float* column, int row, int rows) {
    if (row + kUnit <= rows && (reinterpret_cast<std::uintptr_t>(column) & 15U) == 0) {
        const float4 all = __ldcg(reinterpret_cast<const float4*>(column + row));
        v[0] = all.x, v[1] = all.y, v[2] = all.z, v[3] = all.w;
        return;
    }
#pragma unroll
    for (int i = 0; i < kUnit; ++i) { v[i] = row + i < rows ? __ldcg(column + row + i) : none(); }
}

__global__ void __launch_bounds__(kTeamThreads) first_kernel(ShareParams p, PackedScorer scorer) {
    __shared__ Tile s;
    __shared__ float2 best[kTeam][8];
    pdl::enter();
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5, share = static_cast<int>(blockIdx.x);
    const int first = static_cast<int>(blockIdx.y) * 8, here = min(8, p.columns - first);
    float top[8];
    int at[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { top[c] = none(), at[c] = -1; }
#pragma unroll 1
    for (int pass = 0; unit_row(share, 0, pass) < p.rows; ++pass) {
        const int row = unit_row(share, tid, pass);
        float v[8][kUnit];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < here) { load_unit(v[c], p.logits + static_cast<std::size_t>(first + c) * p.rows, row, p.rows); }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= here) { continue; }
#pragma unroll
            for (int i = 0; i < kUnit; ++i) {
                if (v[c][i] > top[c]) { top[c] = v[c][i], at[c] = row + i; }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= here) { continue; }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, top[c], offset);
            const int oat  = __shfl_xor_sync(0xffffffffU, at[c], offset);
            if (ov > top[c] || (ov == top[c] && oat < at[c])) { top[c] = ov, at[c] = oat; }
        }
        if (lane == 0) { best[warp][c] = make_float2(top[c], __int_as_float(at[c])); }
    }
    __syncthreads();
    // Row i is column i's; the unused ones repeat the first. A column without a row computes row 0 and discards it.
    int own = -1;
    if (tid < kTileRows) {
        const int c = tid < here ? tid : 0;
        float v     = none();
#pragma unroll
        for (int w = 0; w < kTeam; ++w) {
            if (best[w][c].x > v) { v = best[w][c].x, own = __float_as_int(best[w][c].y); }
        }
        s.row[tid] = max(own, 0), s.wanted[tid] = tid < here ? 1U << tid : 0U;
    }
    __syncthreads();
    scorer.score(s, p.x, p.K, first, p.columns);
    __syncthreads();
    if (tid < here) {
        const float v = own < 0 ? none() : s.value[tid][tid];
        if (own >= 0) { p.logits[static_cast<std::size_t>(first + tid) * p.rows + own] = v; }
        p.firsts[static_cast<std::size_t>(first + tid) * kShares + share] = v;
    }
}

constexpr int kBarThreads = 256;

__global__ void __launch_bounds__(kBarThreads) bar_kernel(const float* firsts, const std::int32_t* ranks, const float* slack, float* bars) {
    __shared__ float v[kShares];
    pdl::enter();
    const int tid = static_cast<int>(threadIdx.x), column = static_cast<int>(blockIdx.x);
    for (int i = tid; i < kShares; i += kBarThreads) { v[i] = __ldcg(firsts + static_cast<std::size_t>(column) * kShares + i); }
    __syncthreads();
    const int k = __ldcg(ranks + column);
    if (tid == 0) { bars[column] = none(); } // fewer than k rows: every one that exists is computed
    __syncthreads();
    for (int i = tid; i < kShares; i += kBarThreads) {
        const float own = v[i];
        int above       = 0;
        for (int j = 0; j < kShares; ++j) { above += v[j] > own || (v[j] == own && j < i) ? 1 : 0; }
        if (above == k - 1 && own != none()) {
            // Less one BF16 step (|b| / 127 covers it across a binade), the caller's slack, and the smallest normal number for a bar at zero.
            bars[column] = own - (fabsf(own) * (1.0F / 126.0F) + fabsf(__ldcg(slack + column)) + 0x1p-126F);
        }
    }
}

__global__ void __launch_bounds__(kTeamThreads) sift_kernel(ShareParams p, PackedScorer scorer) {
    __shared__ Tile s;
    __shared__ unsigned queue[kTeamThreads * kUnit]; // the columns a row is computed for << 24 | row: every row of a pass, if need be
    __shared__ int found[kTeam];
    pdl::enter();
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5, share = static_cast<int>(blockIdx.x);
    const int first = static_cast<int>(blockIdx.y) * 8, here = min(8, p.columns - first);
#pragma unroll 1
    for (int pass = 0; unit_row(share, 0, pass) < p.rows; ++pass) {
        const int row = unit_row(share, tid, pass);
        float v[8][kUnit];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < here) { load_unit(v[c], p.logits + static_cast<std::size_t>(first + c) * p.rows, row, p.rows); }
        }
        unsigned stays[kUnit] = {};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= here) { continue; }
            float* const column = p.logits + static_cast<std::size_t>(first + c) * p.rows;
            const float bar     = p.bars[first + c];
#pragma unroll
            for (int i = 0; i < kUnit; ++i) {
                if (v[c][i] == none()) { continue; }
                // Unordered stays: only a bound that is proved to lie below the bar leaves.
                if (v[c][i] < bar) {
                    column[row + i] = none();
                } else {
                    stays[i] |= 1U << c;
                }
            }
        }
        // The lane's place in the queue: a warp's prefix, then the warps before it.
        int before = 0;
#pragma unroll
        for (int i = 0; i < kUnit; ++i) { before += stays[i] != 0U ? 1 : 0; }
        int sum = before;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xffffffffU, sum, offset);
            if (lane >= offset) { sum += other; }
        }
        before = sum - before;
        if (lane == 31) { found[warp] = sum; }
        __syncthreads();
        int total = 0;
#pragma unroll
        for (int w = 0; w < kTeam; ++w) {
            if (w == warp) { before += total; }
            total += found[w];
        }
#pragma unroll
        for (int i = 0; i < kUnit; ++i) {
            if (stays[i] != 0U) { queue[before++] = stays[i] << 24 | static_cast<unsigned>(row + i); }
        }
        __syncthreads();
#pragma unroll 1
        for (int from = 0; from < total; from += kTileRows) {
            if (tid < kTileRows) { // past the queue's end the first row again, for no column
                const unsigned entry = queue[from + tid < total ? from + tid : from];
                s.row[tid] = static_cast<int>(entry & 0x00FFFFFFU), s.wanted[tid] = from + tid < total ? entry >> 24 : 0U;
            }
            __syncthreads();
            scorer.score(s, p.x, p.K, first, p.columns);
            __syncthreads();
            static_assert(kTeamThreads == kTileRows * 8);
            const int i = tid / 8, c = tid % 8;
            if ((s.wanted[i] >> c & 1U) != 0U) { p.logits[static_cast<std::size_t>(first + c) * p.rows + s.row[i]] = s.value[i][c]; }
            __syncthreads();
        }
    }
}

// ---- fit

constexpr int kFitThreads = kTileRows * 32;

struct FitRows {
    const bf16* rows; // [n][K]

    __device__ __forceinline__ float at(std::int64_t row, int k, int K) const { return __bfloat162float(rows[row * K + k]); }
};

__device__ __forceinline__ float butterfly(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, offset); }
    return v;
}

// The smallest binary16 that is not below `v` (infinity past its range).
__device__ __forceinline__ __half half_up(double v) {
    __half h = __float2half_rn(static_cast<float>(v));
    if (static_cast<double>(__half2float(h)) < v) { h = __ushort_as_half(static_cast<unsigned short>(__half_as_ushort(h) + 1)); }
    return h;
}

// The smallest FP32 step that is safely above `v` >= 0.
__device__ __forceinline__ float float_up(double v) { return static_cast<float>(v * (1.0 + 0x1p-20)); }

// One CTA a block: a warp a row, two weights a lane. `row0`: the head's row the first of `rows` is; a row at or past `head_rows` is zero.
__global__ void __launch_bounds__(kFitThreads) fit_kernel(FitRows in, int row0, int head_rows, int K, std::uint8_t* blocks) {
    __shared__ unsigned char code[kTileRows][kGroup];
    __shared__ __half scale[kTileRows][2];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, i = tid >> 5;
    const int tile = static_cast<int>(blockIdx.y), group = static_cast<int>(blockIdx.x), row = tile * kTileRows + i;
    float w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { w[j] = row0 + row < head_rows ? in.at(row, group * kGroup + 2 * lane + j, K) : 0.0F; }
    float peak = fmaxf(fabsf(w[0]), fabsf(w[1]));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, offset)); }
    const auto level = [](float v, float s) { return s > 0.0F ? max(0, min(31, __float2int_rn(v / s + kCentre))) : 0; };
    __half chosen = __float2half_rn(0.0F);
    float least   = -1.0F;
#pragma unroll 1
    for (int step = 0; step < 16; ++step) {
        const __half h = __float2half_rn(peak * (0.45F + static_cast<float>(step) * (0.6F / 15.0F)) / 16.0F);
        const float s  = __half2float(h);
        float miss     = 0.0F;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float rest = w[j] - (static_cast<float>(level(w[j], s)) - kCentre) * s;
            miss             = fmaf(rest, rest, miss);
        }
        miss = butterfly(miss);
        if (least < 0.0F || miss < least) { least = miss, chosen = h; }
    }
    // What is stored is measured, in FP64: the weights, the stored scale times a multiple of one half, and their differences are exact there.
    const double s = static_cast<double>(__half2float(chosen));
    double miss    = 0.0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int l       = level(w[j], __half2float(chosen));
        const double rest = static_cast<double>(w[j]) - (static_cast<double>(l) - 15.5) * s;
        miss += rest * rest;
        code[i][2 * lane + j] = static_cast<unsigned char>(l);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { miss += __shfl_xor_sync(0xffffffffU, miss, offset); }
    if (lane == 0) {
        scale[i][0] = chosen;
        scale[i][1] = half_up(sqrt(miss) * (1.0 + 0x1p-40));
    }
    __syncthreads();
    std::uint8_t* const block = blocks + (static_cast<std::size_t>(row0 / kTileRows + tile) * (K / kGroup) + group) * kCertifiedBlockBytes;
    if (tid < 32) {
        const int g = lane >> 2, t = lane & 3;
        unsigned low[4] = {}, high = 0;
#pragma unroll 1
        for (int q = 0; q < 8; ++q) { // register q: row g or g + 8 (bit 1), K half (bit 0) of the 32 weights bit 2 names
            const int r = g + (q & 2 ? 8 : 0), k0 = (q & 4 ? 32 : 0) + (q & 1 ? 16 : 0) + 4 * t;
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const unsigned l = code[r][k0 + b];
                low[q / 2] |= (l & 15U) << (8 * b + (q & 1 ? 4 : 0));
                high |= (l >> 4) << (8 * b + q);
            }
        }
        *reinterpret_cast<uint4*>(block + 16 * lane)          = make_uint4(low[0], low[1], low[2], low[3]);
        *reinterpret_cast<unsigned*>(block + 512 + 4 * lane) = high;
    } else if (tid < 40) {
        const int g = tid - 32;
        __half* const to = reinterpret_cast<__half*>(block + 640 + 8 * g);
        to[0] = scale[g][0], to[1] = scale[g][1], to[2] = scale[g + 8][0], to[3] = scale[g + 8][1];
    }
}

// N of a row: |w| + |w - w^|, the second from the stored R.
__global__ void norm_kernel(FitRows in, int row0, int count, int head_rows, int K, const std::uint8_t* blocks, float* norms) {
    const int lane = static_cast<int>(threadIdx.x), row = static_cast<int>(blockIdx.x);
    if (row >= count) { return; }
    double square = 0.0, miss = 0.0;
    if (row0 + row < head_rows) {
        for (int k = lane; k < K; k += static_cast<int>(blockDim.x)) {
            const double w = static_cast<double>(in.at(row, k, K));
            square += w * w;
        }
    }
    const int at = row0 + row, g = at % 8, h = (at % 16) / 8;
    for (int group = lane; group < K / kGroup; group += static_cast<int>(blockDim.x)) {
        const std::uint8_t* const block = blocks + (static_cast<std::size_t>(at / kTileRows) * (K / kGroup) + group) * kCertifiedBlockBytes;
        const double r                  = static_cast<double>(__half2float(reinterpret_cast<const __half*>(block + 640 + 8 * g)[2 * h + 1]));
        miss += r * r;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        square += __shfl_xor_sync(0xffffffffU, square, offset);
        miss += __shfl_xor_sync(0xffffffffU, miss, offset);
    }
    if (lane == 0) { norms[at] = float_up(sqrt(square) + sqrt(miss)); }
}

// ---- Host side

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("certified_head: " + message); }
}

bool aligned(const void* p, std::size_t n) { return reinterpret_cast<std::uintptr_t>(p) % n == 0; }

std::int32_t screen_rows(std::int32_t head_rows) { return (head_rows + kTileRows - 1) / kTileRows * kTileRows; }

struct Scratch {
    Tensor codes, groups, tails, firsts, bars;
};

template <class Allocator>
Scratch allocate(Allocator& a, std::int32_t hidden, std::int32_t columns) {
    const std::int32_t padded = (columns + 7) / 8 * 8;
    Scratch s;
    s.codes  = a.alloc(DType::I8, {hidden, padded}, 256);
    s.groups = a.alloc(DType::FP32, {4, hidden / kGroup, padded}, 256);
    s.tails  = a.alloc(DType::FP32, {columns}, 256);
    s.firsts = a.alloc(DType::FP32, {kShares, columns}, 256);
    s.bars   = a.alloc(DType::FP32, {columns}, 256);
    return s;
}

PackedScorer scorer_of(const Weight& head) {
    return {static_cast<const std::uint8_t*>(head.qdata), static_cast<const std::uint8_t*>(head.qhigh), static_cast<const unsigned*>(head.scales),
            static_cast<const unsigned*>(head.escapes)};
}

// The bounds of every row, in the logits' storage.
void launch_bounds(const Tensor& x, const CertifiedHeadScreen& screen, std::int32_t valid_rows, std::int32_t out_rows, const Scratch& s, float* out, float shrink,
                   const CertifiedHeadRows* rows, cudaStream_t stream) {
    const std::int32_t K = x.ne[0], T = x.ne[1], padded = (T + 7) / 8 * 8;
    CUDA_CHECK(pdl::launch_consumer({dim3(padded), dim3(kPrepareThreads), 0, stream}, prepare_kernel, static_cast<const bf16*>(x.data), K, T, shrink,
                                    static_cast<std::int8_t*>(s.codes.data), static_cast<ColumnGroup*>(s.groups.data), static_cast<float*>(s.tails.data)));
    const BoundParams bound{.blocks     = static_cast<const std::uint8_t*>(screen.blocks),
                            .norms      = screen.norms,
                            .columns    = {static_cast<const std::int8_t*>(s.codes.data), static_cast<const ColumnGroup*>(s.groups.data), static_cast<const float*>(s.tails.data)},
                            .rows       = screen.rows,
                            .valid_rows = valid_rows,
                            .out_rows   = out_rows,
                            .K          = K,
                            .count      = T,
                            .masks      = rows != nullptr ? static_cast<const std::uint32_t*>(rows->masks.data) : nullptr,
                            .slots      = rows != nullptr ? static_cast<const std::int32_t*>(rows->slots.data) : nullptr,
                            .mask_words = rows != nullptr ? rows->masks.ne[0] : 0,
                            .out        = out};
    const pdl::LaunchConfig all{dim3((screen.rows + kBoundRows - 1) / kBoundRows), dim3(kBoundThreads), 0, stream};
    CUDA_CHECK(T <= 8 ? pdl::launch_consumer(all, bound_kernel<1>, bound) : pdl::launch_consumer(all, bound_kernel<2>, bound));
}

std::atomic<float> test_shrink{1.0F};

} // namespace

void testing::certified_head_bounds(const Tensor& x, const CertifiedHeadScreen& screen, std::int32_t rows, Tensor& bounds, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope = workspace.scope();
    launch_bounds(x, screen, rows, rows, allocate(workspace, x.ne[0], x.ne[1]), static_cast<float*>(bounds.data), 1.0F, nullptr, stream);
}

void testing::shrink_certified_bound(float factor) noexcept { test_shrink.store(factor); }

bool certified_head_supported(const Weight& head) noexcept {
    if (head.qdata == nullptr || head.scales == nullptr || head.n < 1 || head.qtype != QType::BF16_P12 || head.layout != QuantLayout::P12Rows) { return false; }
    return certified_head_width(head.k) && head.n % kTileRows == 0;
}

std::size_t certified_head_screen_bytes(std::int32_t head_rows, std::int32_t hidden) {
    require(head_rows > 0 && hidden > 0 && hidden % 128 == 0, "a screen needs rows and a K of whole pairs of groups");
    const auto rows = static_cast<std::size_t>(screen_rows(head_rows));
    return (rows / kTileRows * static_cast<std::size_t>(hidden / kGroup) * kCertifiedBlockBytes + 255) / 256 * 256 + rows * sizeof(float);
}

CertifiedHeadScreen certified_head_screen(const void* storage, std::int32_t head_rows, std::int32_t hidden) {
    const std::int32_t rows = screen_rows(head_rows);
    const auto* bytes       = static_cast<const std::byte*>(storage);
    return {.rows = rows, .hidden = hidden, .blocks = bytes,
            .norms = reinterpret_cast<const float*>(bytes + certified_head_screen_bytes(head_rows, hidden) - static_cast<std::size_t>(rows) * sizeof(float))};
}

void certified_head_fit(const Weight& head, void* storage, cudaStream_t stream) {
    require(certified_head_supported(head) && storage != nullptr && aligned(storage, 256), "the head's format or width has no certified form");
    const CertifiedHeadScreen screen = certified_head_screen(storage, head.n, head.k);
    auto* const blocks = static_cast<std::uint8_t*>(storage);
    auto* const norms  = const_cast<float*>(screen.norms);
    const auto fit = [&](const FitRows& in, std::int32_t row0, std::int32_t count) {
        fit_kernel<<<dim3(static_cast<unsigned>(head.k / kGroup), static_cast<unsigned>(count / kTileRows)), kFitThreads, 0, stream>>>(in, row0, head.n, head.k, blocks);
        CUDA_CHECK(cudaGetLastError());
        norm_kernel<<<count, 32, 0, stream>>>(in, row0, count, head.n, head.k, blocks, norms);
        CUDA_CHECK(cudaGetLastError());
    };
    constexpr std::int32_t kChunk = 8192;
    void *ids = nullptr, *rows = nullptr;
    CUDA_CHECK(cudaMalloc(&ids, sizeof(std::int32_t) * kChunk));
    CUDA_CHECK(cudaMalloc(&rows, sizeof(bf16) * static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(head.k)));
    try {
        std::vector<std::int32_t> host(kChunk);
        for (std::int32_t row0 = 0; row0 < screen.rows; row0 += kChunk) {
            const std::int32_t count = std::min(kChunk, screen.rows - row0);
            for (std::int32_t i = 0; i < count; ++i) { host[static_cast<std::size_t>(i)] = std::min(row0 + i, head.n - 1); }
            CUDA_CHECK(cudaMemcpyAsync(ids, host.data(), sizeof(std::int32_t) * static_cast<std::size_t>(count), cudaMemcpyHostToDevice, stream));
            Tensor out(rows, DType::BF16, {head.k, count});
            embedding(Tensor(ids, DType::I32, {count}), head, out, stream);
            fit({.rows = static_cast<const bf16*>(rows)}, row0, count);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    } catch (...) {
        (void)cudaFree(ids), (void)cudaFree(rows);
        throw;
    }
    CUDA_CHECK(cudaFree(ids));
    CUDA_CHECK(cudaFree(rows));
}

std::size_t certified_head_workspace_bytes(std::int32_t hidden, std::int32_t max_columns) {
    require(max_columns >= 1 && max_columns <= kCertifiedHeadMaxColumns && hidden > 0 && hidden % 128 == 0, "workspace: K or the columns");
    WorkspaceLayoutBuilder layout;
    (void)allocate(layout, hidden, max_columns);
    return layout.peak_bytes();
}

void certified_head_logits(const Tensor& x, const Weight& head, const CertifiedHeadScreen& screen, std::int32_t valid_rows, const Tensor& ranks,
                           const Tensor& slack, Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream, const CertifiedHeadRows* rows) {
    require(certified_head_supported(head), "the head's format or width has no certified form");
    const std::int32_t K = head.k, T = x.ne[1];
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] == K && T >= 1 && T <= kCertifiedHeadMaxColumns &&
                x.numel() == static_cast<std::int64_t>(K) * T && aligned(x.data, 16),
            "x must be contiguous BF16 [K, T] with T in [1, 16]");
    require(screen && screen.hidden == K && screen.rows == screen_rows(head.n) && screen.norms != nullptr, "the screen must be the head's");
    require(valid_rows >= 1 && valid_rows <= head.n && head.n < (1 << 24), "valid_rows must be in [1, V]");
    require(logits.data != nullptr && logits.dtype == DType::FP32 && logits.is_contiguous() && logits.ne[0] == head.n && logits.ne[1] == T &&
                logits.numel() == static_cast<std::int64_t>(head.n) * T,
            "logits must be contiguous FP32 [V, T]");
    require(ranks.data != nullptr && ranks.dtype == DType::I32 && ranks.numel() == T && slack.data != nullptr && slack.dtype == DType::FP32 && slack.numel() == T,
            "ranks I32 [T] and slack FP32 [T]");
    require(rows == nullptr || (rows->masks.data != nullptr && rows->masks.dtype == DType::I32 && rows->masks.is_contiguous() &&
                                std::int64_t{32} * rows->masks.ne[0] >= valid_rows && rows->slots.data != nullptr && rows->slots.dtype == DType::I32 && rows->slots.numel() == T),
            "the rows that exist must be I32 masks [at least valid_rows / 32, n] and slots [T]");
    auto scope      = workspace.scope();
    const Scratch s = allocate(workspace, K, T);
    launch_bounds(x, screen, valid_rows, head.n, s, static_cast<float*>(logits.data), test_shrink.load(), rows, stream);
    const ShareParams share{.x       = static_cast<const bf16*>(x.data),
                            .K       = K,
                            .columns = T,
                            .rows    = head.n,
                            .logits  = static_cast<float*>(logits.data),
                            .firsts  = static_cast<float*>(s.firsts.data),
                            .bars    = static_cast<const float*>(s.bars.data)};
    const PackedScorer scorer = scorer_of(head);
    const dim3 shares(kShares, static_cast<unsigned>((T + 7) / 8));
    CUDA_CHECK(pdl::launch_consumer({shares, dim3(kTeamThreads), 0, stream}, first_kernel, share, scorer));
    CUDA_CHECK(pdl::launch_consumer({dim3(T), dim3(kBarThreads), 0, stream}, bar_kernel, share.firsts, static_cast<const std::int32_t*>(ranks.data),
                                    static_cast<const float*>(slack.data), static_cast<float*>(s.bars.data)));
    CUDA_CHECK(pdl::launch_consumer({shares, dim3(kTeamThreads), 0, stream}, sift_kernel, share, scorer));
}

} // namespace infernix::ops
