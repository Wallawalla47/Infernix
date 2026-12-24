#pragma once

// The arithmetic of a routed expert's low-rank terms (infernix/ops/expert_lora.h), one definition for the CUDA kernels, the CPU expert engine and their
// tests: every step is an IEEE FP32 operation in a fixed order, so a term's bits depend on its expert's factors and its token's input alone, not on
// where it is computed, how many tokens share the expert or how wide the call is.

#include "ops/common/canonical_math.h"

#include <cstdint>

#if defined(__CUDACC__)
#    define INFERNIX_EXPERT_LORA_HD __host__ __device__ __forceinline__
#else
#    define INFERNIX_EXPERT_LORA_HD inline
#endif

namespace infernix::ops::expert_lora {

namespace canon = infernix::ops::canon;

// A row product over K values is kBlocks chains of eight partial sums: value k belongs to partial k % 8 of block (k / 8) % kBlocks, each partial an ascending
// chain of fused multiply-adds from +0. A lane of a warp holds one block (a 16-byte load of each operand a step), a pair of AVX2 registers two.
inline constexpr int kBlocks = 32;
inline constexpr int kBlock  = 8;
inline constexpr int kStride = kBlocks * kBlock; // values a step of every block covers

// A block's eight partials to one value, then the blocks pairwise: q[b] += q[b + step], step = 16, 8, 4, 2, 1.
INFERNIX_EXPERT_LORA_HD float fold_block(const float (&s)[kBlock]) {
    return canon::add_rn(canon::add_rn(canon::add_rn(s[0], s[4]), canon::add_rn(s[2], s[6])), canon::add_rn(canon::add_rn(s[1], s[5]), canon::add_rn(s[3], s[7])));
}

// The product of a factor row and an input, both BF16 with `k` values. The reference form; the kernels and the AVX2 engine compute the same operations.
INFERNIX_EXPERT_LORA_HD float row_product(const std::uint16_t* a, const std::uint16_t* x, int k) {
    float q[kBlocks];
    for (int b = 0; b < kBlocks; ++b) {
        float s[kBlock] = {};
        for (int at = b * kBlock; at < k; at += kStride) {
            for (int i = 0; i < kBlock && at + i < k; ++i) { s[i] = canon::fma_rn(canon::bf16_to_f32(a[at + i]), canon::bf16_to_f32(x[at + i]), s[i]); }
        }
        q[b] = fold_block(s);
    }
    for (int step = kBlocks / 2; step > 0; step /= 2) {
        for (int b = 0; b < step; ++b) { q[b] = canon::add_rn(q[b], q[b + step]); }
    }
    return q[0];
}

// One output row's term: the chain over the ranks in ascending order of B[j] * u[j], from +0. `b` steps by `stride` values from rank to rank.
INFERNIX_EXPERT_LORA_HD float expand(const std::uint16_t* b, std::int64_t stride, const float* u, int rank) {
    float c = 0.0F;
    for (int j = 0; j < rank; ++j) { c = canon::fma_rn(canon::bf16_to_f32(b[j * stride]), u[j], c); }
    return c;
}

// A gate or up output with its term, both BF16: the base output's own bits where the term is zero (a token the adapter leaves alone keeps the base model's bits).
INFERNIX_EXPERT_LORA_HD std::uint16_t adapted(std::uint16_t value, std::uint16_t term) {
    return (term & 0x7FFFU) == 0 ? value : canon::f32_to_bf16_rn(canon::add_rn(canon::bf16_to_f32(value), canon::bf16_to_f32(term)));
}

} // namespace infernix::ops::expert_lora

#undef INFERNIX_EXPERT_LORA_HD
