#pragma once

// A LoRA term added after its projection's own rounding (`--lora` of Inkling 2 and Qwen4-35B-A3B, docs/lora.md):
// y = W x + s B (A x), the adapter's part added AFTER the projection rounded y, as PEFT adds it to the base layer's output
// (result = base(x); result = result + B(A(x)) * s; cast back). The base projection kernels are not touched: the Forward
// runs them, then U = A x (lora_shrink, or Inkling 2's fused projections), then this Op once for a group of adapted
// outputs.
//
// Arithmetic (one fixed sequence, so a column's bits depend only on its row, its U and its y):
//   c = a chain of BF16 m16n8k16 MMA k-steps over j in ascending order (rank / 16 steps, from +0) of B[n, j] U[j, t]
//       (the canonical addend of include/infernix/ops/lora.h),
//   y[t * y_stride + n] = bf16(fl32(fl32(y) + fl32(c * scale)))   (FP32 outputs: fl32(y + fl32(c * scale)) unrounded).
// The call's width, its other columns, the launch's tile shape and the target's position in the launch change no bit.
// With B = 0 the output is y's bits (but for a negative zero, which the FP32 add makes +0).

#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

inline constexpr std::int32_t kMaxLoraTermTargets = 8;

struct LoraTermTarget {
    const std::uint16_t* b = nullptr; // BF16 [rows rounded up to 16][rank], 16-byte aligned, immutable (padded rows zero)
    const std::uint16_t* u = nullptr; // BF16, a column's `rank` values, columns u_stride apart, 4-byte aligned: the shrink's
    void* y                = nullptr; // [T][y_stride] BF16, or FP32 with fp32_out: updated in place, rows [0, rows)
    std::int32_t rows      = 0;
    std::int32_t y_stride  = 0;       // y's elements a column (outputs that share a column: rows of a wider plane)
    float scale            = 0.0F;
    std::int32_t u_stride  = 0;       // U's elements a column (a stack of a site's modules); 0: the rank
    std::int32_t always    = 0;       // with LoraTermArgs::enabled: the first ranks, which a disabled column's output takes too (an always-on adapter's beside a gated one)
};

struct LoraTermArgs {
    std::int32_t columns = 0;
    std::int32_t rank    = 0; // padded: a multiple of 16, at most kLoraMaxRank (every target's)
    bool fp32_out        = false;
    LoraTermTarget targets[kMaxLoraTermTargets];
    std::int32_t count = 0;
    // Optional device lane selection. One slot for every `width` columns, negative for padding. Disabled outputs stay untouched, or take a target's always-on ranks alone.
    const std::uint8_t* enabled = nullptr;
    const std::int32_t* slots = nullptr;
    std::int32_t width = 1;
    // The terms by themselves, fl32(c * scale) as the outputs would take them: y is written, not read.
    bool alone = false;
};

// Adds every target's term to its output in one launch. Reads y, U and B; writes y; no workspace. A consumer of the
// kernel before it (PDL). Throws std::invalid_argument on a malformed target.
void lora_term_add(const LoraTermArgs& args, cudaStream_t stream);

} // namespace infernix::ops
