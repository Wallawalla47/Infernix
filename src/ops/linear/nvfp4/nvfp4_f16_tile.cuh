#pragma once

// The tile of nvfp4_f16.h: y = W x over 4-bit weights for the few columns of a round, on FP16 tensor cores with FP16 accumulation (nvfp4_reply_tile.cuh has what
// it shares with the one of two 4-bit terms).
//
// A warp loads its rows' codes from global memory straight into registers, a pair of 128-value chunks (whole 128-byte lines: half lines at two times cost a third
// more, RTX 5090, 26 December 2026) at a time, and widens each once, whatever the columns. Lane (g, j) holds codes 32j .. 32j + 31 of row g of a chunk: 16 bytes,
// one load, eight k16 steps.
//
// From 32 columns on the board's power is the limit: at 575 W the SMs' clock falls until the products take the time (2.26 GHz of 2.9 at 48 columns with the
// first form of this tile, 27 December 2026). So what counts is the work beside the products. A pair of chunks is one FP16 sum, which stays in registers
// (64 products a sum took four times the conversions and additions), and a warp takes as many rows as its registers hold, so that a load of activations serves
// more products: together 5 % of a layer at 32 to 64 columns' time, on the same tensor core instructions.
//
// A block has about 32 KiB of codes on their way at a time (a pair of chunks of 256 rows). With 48 to 96 KiB a layer of one column takes 4 to 6 % longer:
// the first loads of 160 blocks then stand in the queue before what the kernel ahead of them still reads. Fetching further ahead into L2 cost 6 to 23 %.

#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_f16.cuh"
#include "ops/linear/nvfp4/nvfp4_reply_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops::detail {

static_assert(kNvfp4F16Chunk == kNvfp4TileChunk);
inline constexpr int kNvfp4F16ChunkBytes = 2 * kNvfp4F16Chunk; // of a column

__device__ __forceinline__ unsigned nvfp4_f16_mul(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// Bytes 2 Half and 2 Half + 1 of a code word, each a pair of E2M1 values.
template <int Half>
__device__ __forceinline__ void nvfp4_f16_widen(unsigned word, unsigned& low, unsigned& high) {
    if constexpr (Half == 0) {
        asm("{\n.reg .b8 p, q;\nmov.b32 {p, q, _, _}, %2;\ncvt.rn.f16x2.e2m1x2 %0, p;\ncvt.rn.f16x2.e2m1x2 %1, q;\n}" : "=r"(low), "=r"(high) : "r"(word));
    } else {
        asm("{\n.reg .b8 p, q;\nmov.b32 {_, _, p, q}, %2;\ncvt.rn.f16x2.e2m1x2 %0, p;\ncvt.rn.f16x2.e2m1x2 %1, q;\n}" : "=r"(low), "=r"(high) : "r"(word));
    }
}
__device__ __forceinline__ uint4 nvfp4_f16_load_codes(const std::uint8_t* p, std::uint64_t policy) { // read once: past L1
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
}

// silu(gate) up, written as the down projection's columns.
struct Nvfp4F16GateUp {
    static constexpr bool kPaired = true;
    Nvfp4F16Columns out;
};
struct Nvfp4F16Linear {
    static constexpr bool kPaired = false;
    __nv_bfloat16* out;
};

// Wider than 48 columns the products take the time, and an early start gains nothing.
template <int TB, int R, int Slices, Nvfp4TileSlices Join, int Units, int Stages>
using Nvfp4F16Shape = Nvfp4TileShape<TB, R, Slices, Join, Units, Stages, kNvfp4F16ChunkBytes, (16 * TB <= 48)>;

// Operands: x the columns in nvfp4_f16_place, alpha the weights' multiplier times 2^8 over the columns' unit.
template <class S, class Finish>
__global__ void __launch_bounds__(S::kBlockThreads, 1) nvfp4_f16_tile_kernel(Nvfp4TileOperands p, Finish finish) {
    constexpr int TB = S::TB, R = S::R;
    constexpr bool kPaired = Finish::kPaired;
    extern __shared__ __align__(128) unsigned char shared[];
    const Nvfp4TilePlace<S, kPaired> at(p);
    constexpr int kRowBlocks = Nvfp4TilePlace<S, kPaired>::kRowBlocks;
    const int lane = at.lane, j = at.j;
    nvfp4_tile_clear_ready(p, at);
    // The weights, which no kernel writes, are on their way before the wait for the activations. The row blocks lie at constant distances: a warp's rows are in the
    // same 32 of a scale tile, the `up` half whole scale tiles on. A chunk is two of the scales' tiles of 512 bytes.
    const std::uint64_t policy    = l2_weight_policy(p.streamed);
    const std::uint8_t* codes_at  = p.codes + static_cast<std::int64_t>(at.first) * (p.k / 2) + at.chunk0 * (kNvfp4F16Chunk / 2) + j * 16;
    const std::uint8_t* scales_at = p.scales + nvfp4_scale_byte_offset(at.first, at.chunk0 * 8 + 2 * j, p.k);
    const std::int64_t up = static_cast<std::int64_t>(p.rows) * (p.k / 2), scale_up = static_cast<std::int64_t>(p.rows / 128) * (p.k / 64) * 512;
    static_assert(kRowBlocks <= 4);
    uint4 codes[2][R];
    unsigned scales[2][R];
    const auto fetch = [&] {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* const from = codes_at + r % kRowBlocks * static_cast<std::int64_t>(8 * (p.k / 2)) + (r / kRowBlocks != 0 ? up : 0);
#pragma unroll
            for (int f = 0; f < 2; ++f) codes[f][r] = nvfp4_f16_load_codes(from + f * (kNvfp4F16Chunk / 2), policy);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* const from = scales_at + r % kRowBlocks * 128 + (r / kRowBlocks != 0 ? scale_up : 0);
#pragma unroll
            for (int f = 0; f < 2; ++f) scales[f][r] = *reinterpret_cast<const unsigned short*>(from + f * 1024);
        }
        codes_at += kNvfp4F16Chunk, scales_at += 2048;
    };
    fetch();
    Nvfp4TileRing<S, kPaired> ring(p, at, shared);
    ring.begin();

    float sum[TB][R][4] = {};
    const unsigned columns = smem_addr(shared) + at.inner * S::kSliceBytes + ((lane & 7) + ((lane >> 3) & 1) * 8) * kNvfp4F16ChunkBytes, swizzle = (lane & 7) << 4, half = (lane >> 4) << 4;
    unsigned kept[TB][R][2]; // the FP16 sums of a pair of chunks
    // Chunk c, the first or the second of its pair.
    const auto multiply = [&](auto second_, int c, const uint4 (&word4)[R], const unsigned (&raw)[R]) {
        constexpr bool kSecond = decltype(second_)::value;
        ring.refill(c);
        ring.enter(c);
        const unsigned base = columns + c % S::Stages * S::kStageBytes;
        unsigned factor[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            unsigned both;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(static_cast<unsigned short>(raw[r])));
            both         = nvfp4_f16_mul(both, 0x1C001C00U); // 2^-8
            factor[r][0] = __byte_perm(both, 0U, 0x1010U), factor[r][1] = __byte_perm(both, 0U, 0x3232U);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned b[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4& w      = word4[r];
                const unsigned word = q / 2 == 0 ? w.x : q / 2 == 1 ? w.y : q / 2 == 2 ? w.z : w.w;
                unsigned low, high;
                if (q % 2 == 0) { nvfp4_f16_widen<0>(word, low, high); } else { nvfp4_f16_widen<1>(word, low, high); }
                b[r][0] = nvfp4_f16_mul(low, factor[r][q / 4]), b[r][1] = nvfp4_f16_mul(high, factor[r][q / 4]);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                unsigned a0, a1, a2, a3;
                // half and q * 32 name the 16-byte part 2q + h of 16; its low three bits are swizzled by the column.
                ldmatrix_x4(a0, a1, a2, a3, base + t * 16 * kNvfp4F16ChunkBytes + (((q & 3) * 32 + half) ^ swizzle) + (q >> 2) * 128);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (q == 0 && !kSecond) {
                        mma_f16_f16acc_zero(kept[t][r][0], kept[t][r][1], a0, a1, a2, a3, b[r][0], b[r][1]);
                    } else {
                        mma_f16_f16acc(kept[t][r][0], kept[t][r][1], a0, a1, a2, a3, b[r][0], b[r][1]);
                    }
                }
            }
        }
        if constexpr (kSecond) {
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const __half2 v = *reinterpret_cast<const __half2*>(&kept[t][r][e]);
                        sum[t][r][2 * e] += __low2float(v), sum[t][r][2 * e + 1] += __high2float(v);
                    }
        }
        ring.leave(c);
    };
#pragma unroll 1
    for (int c = 0; c < at.chunks; c += 2) { // an even number of chunks a slice (nvfp4_f16.cu)
        uint4 word4[2][R];
        unsigned raw[2][R];
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int r = 0; r < R; ++r) word4[f][r] = codes[f][r], raw[f][r] = scales[f][r];
        if (c + 2 < at.chunks) { fetch(); } // the next pair leaves
        multiply(std::false_type{}, c, word4[0], raw[0]);
        multiply(std::true_type{}, c + 1, word4[1], raw[1]);
    }
    ring.end();

    if (!nvfp4_tile_join(p, at, shared, sum)) { return; }
    const auto value = [&](int i, int r, int e) { return sum[i / 2][r][i % 2 * 2 + e] * p.alpha; };
    if constexpr (kPaired) {
#pragma unroll
        for (int v = 0; v < kRowBlocks; ++v) {
            float gates[TB * 4], ups[TB * 4];
#pragma unroll
            for (int i = 0; i < TB * 4; ++i) gates[i] = value(i / 2, v, i % 2), ups[i] = value(i / 2, kRowBlocks + v, i % 2);
            nvfp4_tile_products(gates, ups);
#pragma unroll
            for (int i = 0; i < TB * 2; ++i) {
                const int token = nvfp4_tile_token(at, i);
                if (token < p.tokens) { store_nvfp4_f16_pair(finish.out, at.row0 + 8 * v + 2 * j, token, ups[2 * i], ups[2 * i + 1]); }
            }
        }
        nvfp4_tile_set_ready(p, at);
    } else {
        nvfp4_tile_store<S>(p, at, finish.out, value);
    }
}

} // namespace infernix::ops::detail
