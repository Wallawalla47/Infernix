#pragma once

// Exact W4A16 arithmetic over MXFP4 (mxfp4_e2m1_g32_e8m0: Mistral 5's routed experts; docs/maintainer/
// mistral5_nano-design.md §9.8) and the routed experts' clamped ReLU². Shared by the GPU kernels and the CPU engine:
// every function returns identical bits on both.
//
// A weight is e2m1(c) * 2^(e - 127): an E2M1 code c (two a byte, the even element in the low nibble) and one UE8M0
// scale word e per 32 elements of a row (e in [3, 246]; the converter refuses other words). Its doubled code
// c2 = canon::e2m1_x2(c) is an integer, |c2| <= 12, so the weight is c2 * 2^(e - 128). An activation column is the A16
// encoding (canon::a16_value; docs/maintainer/qwen3_8-flash-next-design.md §16.2.1): integers X, |X| <= 255 * 2^13,
// with v = X * 2^(emax - 147). A block is live when one of its codes has a nonzero magnitude. For one row, with e_ref
// the smallest scale word of its live blocks:
//
//   P_b = sum over block b's 32 elements of c2 * X              exact int32 (|P_b| <= 32 * 12 * 255 * 2^13 < 2^30)
//   R   = sum over live blocks of P_b * 2^(e_b - e_ref)         exact int128
//   y   = bf16_rn( fl32_rn( R * 2^(e_ref + emax - 275) ) )      one rounding to binary32
//
// The converter refuses a row whose live scale words span more than kMaxRowSpread binades
// (tools/artifact/codecs/mxfp4_expert.py MXFP4_MAX_ROW_SPREAD), so with at most kMaxBlocks blocks a row
// |R| < kMaxBlocks * 2^30 * 2^kMaxRowSpread = 2^127. The sums are exact in any order: one output's bits depend only on
// its row and column. A kernel may therefore sum relative to any exponent at or below e_ref, in int64 where the row's
// spread allows it (the WS3 bench decides), and skip a dead block, which adds nothing whatever its scale word.

#include "ops/common/canonical_math.h"
#include "ops/common/exact_combine.h"

#include <cstdint>

namespace infernix::mxfp4 {

using exact::I128;

constexpr int kBlock        = 32;   // elements a scale word
constexpr int kBlockBytes   = 16;   // code bytes a block
constexpr int kMaxRowSpread = 90;   // MXFP4_MAX_ROW_SPREAD
constexpr int kMaxBlocks    = 128;  // K <= 4,096 (Mistral 5's down rows)
constexpr int kNoLiveBlock  = 255;  // ref_exponent of a row whose blocks are all dead (no scale word is 255)

// Whether one block (its 16 code bytes) has a code of nonzero magnitude (E2M1 0x8 is -0).
INFERNIX_EXACT_HD bool live_block(const std::uint8_t* codes) {
    std::uint32_t any = 0;
    for (int i = 0; i < kBlockBytes; ++i) { any |= codes[i] & 0x77U; }
    return any != 0;
}

// e_ref of a row of `blocks` blocks: the smallest scale word of its live blocks, or kNoLiveBlock.
INFERNIX_EXACT_HD int ref_exponent(const std::uint8_t* codes, const std::uint8_t* scales, int blocks) {
    int e = kNoLiveBlock;
    for (int b = 0; b < blocks; ++b) {
        if (live_block(codes + b * kBlockBytes) && scales[b] < e) { e = scales[b]; }
    }
    return e;
}

// P_b of one block (its 16 code bytes) against its 32 encoded column values.
INFERNIX_EXACT_HD std::int32_t block_product(const std::uint8_t* codes, const std::int32_t* x) {
    std::int32_t p = 0;
    for (int i = 0; i < kBlockBytes; ++i) {
        p += ops::canon::e2m1_x2(codes[i] & 0x0FU) * x[2 * i] + ops::canon::e2m1_x2(codes[i] >> 4) * x[2 * i + 1];
    }
    return p;
}

// r += p * 2^shift for a block product (|p| < 2^30) and 0 <= shift <= kMaxRowSpread: beyond add_shifted's 62 the
// excess shift goes into p first (|p * 2^28| < 2^58).
INFERNIX_EXACT_HD void add_block(I128& r, std::int32_t p, int shift) {
    if (shift <= 62) {
        exact::add_shifted(r, p, shift);
    } else {
        exact::add_shifted(r, static_cast<std::int64_t>(p) * (std::int64_t{1} << (shift - 62)), 62);
    }
}

// The binary32 and BF16 outputs of R for a row with reference exponent e_ref and a column with A16 exponent emax
// (the canonical NaN for a non-finite column; +0 for a row with no live block).
INFERNIX_EXACT_HD float output_f32(const I128& r, int e_ref, int emax) {
    if (emax == ops::canon::kA16NonFinite) { return ops::canon::f32_from_bits(ops::canon::kCanonicalNan); }
    if (e_ref == kNoLiveBlock) { return 0.0F; }
    return exact::to_f32_scaled_rn(r, e_ref + emax - 275);
}

INFERNIX_EXACT_HD std::uint16_t output_bf16(const I128& r, int e_ref, int emax) {
    if (emax == ops::canon::kA16NonFinite) { return 0x7FC0U; }
    return ops::canon::f32_to_bf16_rn(output_f32(r, e_ref, emax));
}

// The exact R of one row (k / 2 code bytes, k / 32 scale words, k <= 32 kMaxBlocks) against one encoded column, with
// e_ref = ref_exponent of the row (the reference form; kernels split the blocks across threads and add their partial
// R).
INFERNIX_EXACT_HD I128 row_dot(const std::uint8_t* codes, const std::uint8_t* scales, const std::int32_t* x, int k,
                               int e_ref) {
    I128 r;
    for (int b = 0; b < k / kBlock; ++b) {
        const std::uint8_t* block = codes + b * kBlockBytes;
        if (!live_block(block)) { continue; }
        add_block(r, block_product(block, x + b * kBlock), scales[b] - e_ref);
    }
    return r;
}

// The routed experts' clamped ReLU² as the reference defines it (vLLM fork, mistral_large5/nvidia/moe.py
// clamped_relu2, "with its BF16 rounding point"): c = bf16(cap * tanh(u / cap)) in binary32 (canon::softcap_c), then
// h = bf16(relu(c)^2). The square of a BF16 value is exact in binary32, so h is rounded once from it. A NaN gives the
// canonical NaN; -inf, negatives and zeros give +0; +inf gives cap^2. (The shared experts and the dense FFNs square in
// binary32 before their one BF16 rounding, mlp.py, a different function.)
INFERNIX_EXACT_HD std::uint16_t expert_relu2_bf16(std::uint16_t u, float cap) {
    const std::uint16_t c = ops::canon::f32_to_bf16_rn(ops::canon::softcap_c(ops::canon::bf16_to_f32(u), cap));
    if ((c & 0x7FFFU) > 0x7F80U) { return 0x7FC0U; }
    if ((c & 0x8000U) != 0 || c == 0) { return 0; }
    const float v = ops::canon::bf16_to_f32(c);
    return ops::canon::f32_to_bf16_rn(ops::canon::mul_rn(v, v));
}

} // namespace infernix::mxfp4
