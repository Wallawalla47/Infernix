#pragma once

// Where nvfp4_terms_tile.h's records keep their codes and scales, for the kernels that write them, and the tile: y = W x over 4-bit weights and two 4-bit terms
// a value on FP4 tensor cores (nvfp4_reply_tile.cuh has what it shares with the one of BF16 values).
//
// A chunk of 128 values has two k64 steps. A product of the tensor cores takes 64 values as four groups of 16, each under one scale, and lane (g, j) gives it
// half j % 2 of the groups j / 2 and j / 2 + 2. A record is eight parts of 16 bytes, one a step, term and half h of the 64 values, then the scales, four bytes a
// step and term in the product's order of the groups. Records are 144 bytes apart, so the eight columns of an ldmatrix read eight different bank groups.
//
// A warp loads its rows' codes from global memory straight into registers, a pair of chunks at a time, 16 bytes a lane: whole groups, of which the lanes of a
// pair then exchange halves. That takes ten instructions a chunk and 8 rows, whatever the columns. Through shared memory (the tiles of nvfp4_column_terms.h) each
// product took more than one beside it, and every stage waited for the block's slowest warp: 143 us for both projections at 32 columns, 161 at 48 and 167 at 64,
// where these take 139, 144 and 148 and reading the weights 134 (RTX 5090, 27 December 2026). A tensor map's boxes into shared memory, without any instruction for
// the weights, took 1 to 2 us more up to 32 columns and as long at 64.

#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_column_encode.cuh"
#include "ops/linear/nvfp4/nvfp4_reply_tile.cuh"
#include "ops/linear/nvfp4/nvfp4_terms_tile.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops::detail {

// Group `group` (0 .. 7) of a chunk: half `group % 2` and place `group / 2 % 2` in it, of step `group / 4`.
__host__ __device__ constexpr int nvfp4_term_code_at(int group, int term) { return ((group >> 2) * 4 + term * 2 + (group & 1)) * 16 + (group >> 1 & 1) * 8; }
__host__ __device__ constexpr int nvfp4_term_scale_at(int group, int term) { return 128 + (group >> 2) * 8 + term * 4 + 2 * (group & 1) + (group >> 1 & 1); }

// A group of column `token` of K values: eight bytes of codes and a scale.
__device__ __forceinline__ void store_nvfp4_term_group(const Nvfp4TermRecords& to, int term, int token, int group, uint2 code, std::uint8_t scale) {
    std::uint8_t* const record = to.x + (static_cast<std::int64_t>(group / 8) * to.stride + token) * kNvfp4TermRecordBytes;
    store_vec(record + nvfp4_term_code_at(group % 8, term), code);
    record[nvfp4_term_scale_at(group % 8, term)] = scale;
}

// Column `token` from the values at `row`, by a block of 256 threads (encode_nvfp4_column_with).
template <int K, bool Reciprocal = false>
__device__ __forceinline__ void encode_nvfp4_term_record(const Nvfp4TermRecords& to, int token, float fixed, const __nv_bfloat16* row) {
    std::uint32_t top;
    const float inverse = encode_nvfp4_column_with<K, kNvfp4ColumnTerms, Reciprocal>(
        fixed,
        [&](int group, std::uint32_t(&words)[8]) {
            const uint4 low = load_vec<uint4>(row + group * 16), high = load_vec<uint4>(row + group * 16 + 8);
            words[0] = low.x, words[1] = low.y, words[2] = low.z, words[3] = low.w;
            words[4] = high.x, words[5] = high.y, words[6] = high.z, words[7] = high.w;
        },
        [&](int term, int group, uint2 code, std::uint8_t scale) { store_nvfp4_term_group(to, term, token, group, code, scale); }, top);
    if (threadIdx.x == 0) { to.inverse[token] = inverse; }
}

// silu(gate) up as two terms under one scale, written as the down projection's records.
struct Nvfp4TermsGateUp {
    static constexpr bool kPaired = true;
    const float* inverse; // of the input's columns
    Nvfp4TermRecords out; // its columns' inverses are not written: the down projection's launch has the scale in its multiplier
    float scale;
};
struct Nvfp4TermsLinear {
    static constexpr bool kPaired = false;
    const float* inverse; // null: the columns' one scale is in the operands' alpha
    __nv_bfloat16* out;
};

template <int TB, int R, int Slices, Nvfp4TileSlices Join, int Units, int Stages, int Idle = 0>
using Nvfp4TermsShape = Nvfp4TileShape<TB, R, Slices, Join, Units, Stages, kNvfp4TermRecordBytes, true, Idle>;

// mma_nvfp4_e4m3 with the groups' scales of the lanes that name themselves: of the activations lanes with j / 2 = AThread, of the weights those with j = BThread.
template <int AThread, int BThread>
__device__ __forceinline__ void mma_nvfp4_e4m3_of(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned a_scales, unsigned b_scales) {
    constexpr unsigned short kBlock = 0, kA = AThread, kB = BThread;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(a_scales), "h"(kBlock), "h"(kA), "r"(b_scales), "h"(kBlock), "h"(kB));
}

// Operands: x the columns' records, alpha the weights' multiplier.
template <class S, class Finish>
__global__ void __launch_bounds__(S::kBlockThreads, 1) nvfp4_terms_tile_kernel(Nvfp4TileOperands p, Finish finish) {
    constexpr int TB = S::TB, R = S::R, kRecord = kNvfp4TermRecordBytes;
    constexpr bool kPaired = Finish::kPaired;
    extern __shared__ __align__(128) unsigned char shared[];
    if constexpr (S::kBlockThreads != S::kThreads) {
        if (threadIdx.x >= S::kThreads) { return; }
    }
    const Nvfp4TilePlace<S, kPaired> at(p);
    constexpr int kRowBlocks = Nvfp4TilePlace<S, kPaired>::kRowBlocks;
    const int lane = at.lane, j = at.j;
    nvfp4_tile_clear_ready(p, at);
    // The weights, which no kernel writes, are on their way before the wait for the activations; whole 128-byte lines of codes at a time. Lane (g, j) loads groups
    // 2 (j / 2) and the next of k64 step j % 2 of each chunk, and the scales of step j of the pair of chunks.
    const std::uint64_t policy    = l2_weight_policy(p.streamed);
    const std::uint8_t* codes_at  = p.codes + static_cast<std::int64_t>(at.first) * (p.k / 2) + at.chunk0 * (kNvfp4TileChunk / 2) + (j & 1) * 32 + (j >> 1) * 16;
    const std::uint8_t* scales_at = p.scales + nvfp4_scale_byte_offset(at.first, at.chunk0 * 8 + 4 * j, p.k);
    const std::int64_t up = static_cast<std::int64_t>(p.rows) * (p.k / 2), scale_up = static_cast<std::int64_t>(p.rows / 128) * (p.k / 64) * 512;
    static_assert(kRowBlocks <= 4);
    uint4 codes[2][R];
    unsigned scales[R];
    const auto fetch = [&] {
#pragma unroll
        for (int r = 0; r < R; ++r) scales[r] = *reinterpret_cast<const unsigned*>(scales_at + r % kRowBlocks * 128 + (r / kRowBlocks != 0 ? scale_up : 0));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* const from = codes_at + r % kRowBlocks * static_cast<std::int64_t>(8 * (p.k / 2)) + (r / kRowBlocks != 0 ? up : 0);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint4& v = codes[f][r]; // read once: past L1
                asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from + f * (kNvfp4TileChunk / 2)), "l"(policy));
            }
        }
        codes_at += kNvfp4TileChunk, scales_at += 2048;
    };
    fetch();
    Nvfp4TileRing<S, kPaired> ring(p, at, shared);
    ring.begin();

    float sum[TB][R][4] = {};
    const unsigned slice   = smem_addr(shared) + at.inner * S::kSliceBytes;
    const unsigned columns = slice + ((lane & 7) + ((lane >> 3) & 1) * 8) * kRecord + (lane >> 4) * 16, column_scales = slice + ((lane & 1) * 8 + (lane >> 2)) * kRecord + 128 + (lane >> 1 & 1) * 8;
    // Chunk c, the first or the second of its pair.
    const auto multiply = [&](auto second_, int c, const uint4 (&word4)[R], const unsigned (&b_scales)[R]) {
        constexpr int f = decltype(second_)::value ? 1 : 0;
        ring.refill(c);
        // A lane has whole groups of one step and gives halves of the groups of both: the even lane of a pair keeps the first halves, the odd one the second.
        unsigned b[2][R][2];
        const bool odd = (lane & 1) != 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4& w   = word4[r];
            const unsigned x = __shfl_xor_sync(0xffffffffU, odd ? w.x : w.y, 1), y = __shfl_xor_sync(0xffffffffU, odd ? w.z : w.w, 1);
            b[0][r][0] = odd ? x : w.x, b[0][r][1] = odd ? y : w.z;
            b[1][r][0] = odd ? w.y : x, b[1][r][1] = odd ? w.w : y;
        }
        ring.enter(c);
        const unsigned stage = c % S::Stages * S::kStageBytes;
        unsigned a_scales[TB][2]; // of the lane's step
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(a_scales[t][0]), "=r"(a_scales[t][1]) : "r"(column_scales + stage + t * 16 * kRecord));
        }
        const auto step = [&](auto step_) {
            constexpr int q = decltype(step_)::value;
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int term = 0; term < 2; ++term) {
                    unsigned a[4];
                    ldmatrix_x4(a[0], a[1], a[2], a[3], columns + stage + t * 16 * kRecord + (q * 4 + term * 2) * 16);
#pragma unroll
                    for (int r = 0; r < R; ++r) mma_nvfp4_e4m3_of<q, 2 * f + q>(sum[t][r], a, b[q][r][0], b[q][r][1], a_scales[t][term], b_scales[r]);
                }
        };
        step(std::integral_constant<int, 0>{});
        step(std::integral_constant<int, 1>{});
        ring.leave(c);
    };
#pragma unroll 1
    for (int c = 0; c < at.chunks; c += 2) { // an even number of chunks a slice (nvfp4_terms_tile.cu)
        uint4 word4[2][R];
        unsigned b_scales[R];
#pragma unroll
        for (int r = 0; r < R; ++r) word4[0][r] = codes[0][r], word4[1][r] = codes[1][r], b_scales[r] = scales[r];
        if (c + 2 < at.chunks) { fetch(); } // the next pair leaves
#pragma unroll
        for (int r = 0; r < R; ++r) b_scales[r] = __byte_perm(b_scales[r], 0U, 0x3120U); // group 2 p + h of a step is the product's group 2 h + p
        multiply(std::false_type{}, c, word4[0], b_scales);
        multiply(std::true_type{}, c + 1, word4[1], b_scales);
    }
    ring.end();

    if (!nvfp4_tile_join(p, at, shared, sum)) { return; }
    float inverse[TB * 2]; // exact: powers of two
#pragma unroll
    for (int i = 0; i < TB * 2; ++i) {
        const int token = nvfp4_tile_token(at, i);
        inverse[i]      = finish.inverse != nullptr && token < p.tokens ? finish.inverse[token] : 1.F;
    }
    // Rounded after alpha as nvfp4_column_terms.h's tiles do.
    const auto value = [&](int i, int r, int e) { return __fmul_rn(__fmul_rn(sum[i / 2][r][i % 2 * 2 + e], p.alpha), inverse[i]); };
    if constexpr (kPaired) {
        // A warp has 16 rows of the product, a group of the down projection's input: lane (g, j) values 2j, 2j + 1, 8 + 2j and 9 + 2j of it.
        static_assert(kRowBlocks == 2 && S::Units == 8);
        float gates[TB * 8], ups[TB * 8];
#pragma unroll
        for (int i = 0; i < TB * 8; ++i) gates[i] = value(i / 4, i / 2 % 2, i % 2), ups[i] = value(i / 4, 2 + i / 2 % 2, i % 2);
        nvfp4_tile_products(gates, ups);
        uint2 product[TB * 2];
#pragma unroll
        for (int i = 0; i < TB * 2; ++i) {
            const auto pair = [&](int v) {
                const __nv_bfloat162 both = __floats2bfloat162_rn(ups[i * 4 + v * 2], ups[i * 4 + v * 2 + 1]);
                return *reinterpret_cast<const unsigned*>(&both);
            };
            product[i] = make_uint2(pair(0), pair(1));
        }
        std::uint16_t codes_of[TB * 2][2];
        std::uint8_t scales_of[TB * 2][2];
        quantize_nvfp4_terms_quads<2>(product, finish.scale, 0xFU << (lane & 28), codes_of, scales_of);
        // Byte b of lane j's four is byte j of the group's word b, two words a term: transposed, a lane has a word to store.
        const int word = nvfp4_term_code_at(at.unit, j >> 1) + (j & 1) * 4, scale_at = nvfp4_term_scale_at(at.unit, j & 1);
#pragma unroll
        for (int i = 0; i < TB * 2; ++i) {
            const int token = nvfp4_tile_token(at, i);
            unsigned own    = codes_of[i][0] | static_cast<unsigned>(codes_of[i][1]) << 16;
            own             = __byte_perm(own, __shfl_xor_sync(0xffffffffU, own, 1), j & 1 ? 0x3715U : 0x6240U);
            own             = __byte_perm(own, __shfl_xor_sync(0xffffffffU, own, 2), j & 2 ? 0x3276U : 0x5410U);
            if (token >= p.tokens) { continue; }
            std::uint8_t* const record = finish.out.x + (static_cast<std::int64_t>(at.block) * finish.out.stride + token) * kRecord;
            *reinterpret_cast<unsigned*>(record + word) = own;
            if (j < 2) { record[scale_at] = scales_of[i][j & 1]; }
        }
        nvfp4_tile_set_ready(p, at);
    } else {
        nvfp4_tile_store<S>(p, at, finish.out, value);
    }
}

} // namespace infernix::ops::detail
