#pragma once

// The B operand of the block-scaled FP4 tensor cores (mma.kind::mxf4nvf4.block_scale m16n8k64) from staged
// `nvfp4_expert_rg16_v1` record units: one definition for the wide grouped GEMM (wide_expert.cuh) and Qwen4-35B-A3B's
// FP4 narrow kernels (narrow_a4_fp4.cuh), whose outputs are the wide route's to the bit.

#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe::wide {

__device__ __forceinline__ std::uint32_t lds32(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

// The B fragments of one row group for one 64-wide K step from its four staged record units
// (unit u at units + 144 u covers K block u of the step). MMA K slots 0-15, 16-31, 32-47, 48-63
// take blocks 0, 2, 1, 3 (the plane_block order of the activations), so the four lanes of a
// group read four distinct 16-byte bank ranges. Within a block, a thread's eight slots pair
// record nibbles k and k + 4 of one half block, which is exactly a masked OR of two code words:
// rows 0-7 of the group are the low nibbles, rows 8-15 the high ones.
__device__ __forceinline__ void rg16_fragments(const std::uint8_t* units, int group, int tig, unsigned (&lo)[2],
                                               unsigned (&hi)[2], unsigned& scale_lo, unsigned& scale_hi) {
    const int quad          = 64 * (tig & 1) + 4 * group;
    const std::uint8_t* b0  = units + 2 * (tig >> 1) * kUnitBytes + quad;
    const std::uint8_t* b1  = units + (1 + 2 * (tig >> 1)) * kUnitBytes + quad;
    const std::uint32_t w0 = lds32(b0), w1 = lds32(b0 + 32), v0 = lds32(b1), v1 = lds32(b1 + 32);
    lo[0] = (w0 & 0x0F0F0F0FU) | ((w1 & 0x0F0F0F0FU) << 4);
    hi[0] = ((w0 >> 4) & 0x0F0F0F0FU) | (w1 & 0xF0F0F0F0U);
    lo[1] = (v0 & 0x0F0F0F0FU) | ((v1 & 0x0F0F0F0FU) << 4);
    hi[1] = ((v0 >> 4) & 0x0F0F0F0FU) | (v1 & 0xF0F0F0F0U);
    // Row r's scale of unit u is byte 128 + r; this lane supplies column (row) `group` and
    // `group` + 8, in slot-block order 0, 2, 1, 3.
    const int word          = 128 + 4 * (group >> 2);
    const unsigned select   = static_cast<unsigned>(group & 3) | (static_cast<unsigned>(4 + (group & 3)) << 4);
    const std::uint32_t s0 = lds32(units + word), s1 = lds32(units + kUnitBytes + word);
    const std::uint32_t s2 = lds32(units + 2 * kUnitBytes + word), s3 = lds32(units + 3 * kUnitBytes + word);
    const std::uint32_t t0 = lds32(units + word + 8), t1 = lds32(units + kUnitBytes + word + 8);
    const std::uint32_t t2 = lds32(units + 2 * kUnitBytes + word + 8), t3 = lds32(units + 3 * kUnitBytes + word + 8);
    scale_lo = __byte_perm(__byte_perm(s0, s2, select), __byte_perm(s1, s3, select), 0x5410);
    scale_hi = __byte_perm(__byte_perm(t0, t2, select), __byte_perm(t1, t3, select), 0x5410);
}

// rg16_fragments' code words alone (the scale table's consumers).
__device__ __forceinline__ void rg16_codes(const std::uint8_t* units, int group, int tig, unsigned (&lo)[2],
                                           unsigned (&hi)[2]) {
    const int quad          = 64 * (tig & 1) + 4 * group;
    const std::uint8_t* b0  = units + 2 * (tig >> 1) * kUnitBytes + quad;
    const std::uint8_t* b1  = units + (1 + 2 * (tig >> 1)) * kUnitBytes + quad;
    const std::uint32_t w0 = lds32(b0), w1 = lds32(b0 + 32), v0 = lds32(b1), v1 = lds32(b1 + 32);
    lo[0] = (w0 & 0x0F0F0F0FU) | ((w1 & 0x0F0F0F0FU) << 4);
    hi[0] = ((w0 >> 4) & 0x0F0F0F0FU) | (w1 & 0xF0F0F0F0U);
    lo[1] = (v0 & 0x0F0F0F0FU) | ((v1 & 0x0F0F0F0FU) << 4);
    hi[1] = ((v0 >> 4) & 0x0F0F0F0FU) | (v1 & 0xF0F0F0F0U);
}

// The scale table's word of one row (0-15) of a row group for one 64-wide K step: its scale bytes (byte 128 + row of a
// unit) of the step's units 0, 2, 1, 3 as bytes 0-3, the word rg16_fragments' byte_perms form for that row.
__device__ __forceinline__ std::uint32_t rg16_scale_word(const std::uint8_t* units, int row) {
    const std::uint32_t u0 = units[128 + row], u1 = units[kUnitBytes + 128 + row];
    const std::uint32_t u2 = units[2 * kUnitBytes + 128 + row], u3 = units[3 * kUnitBytes + 128 + row];
    return u0 | (u2 << 8) | (u1 << 16) | (u3 << 24);
}

} // namespace infernix::ops::offloaded_moe::wide
