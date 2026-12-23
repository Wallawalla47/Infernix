#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/rg16_linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Products with a `q8_g128_fp16` matrix W (one signed 8-bit code q a value, one FP16 scale s for every 128 values of a row)
 * over inputs in fixed point, on the INT8 tensor cores: Muse Glimmer 1.5's 8-bit text.
 *
 * A column's values of a group g of 128 inputs share a scale. With E_g the smallest exponent of at least -94 with max |x| < 2^E_g
 * (0 for a group of zeros) and p_g = max(2^-94, max |x|),
 *
 *   Bits16:  v = rint(x 2^(15 - E_g)),               t_g = 2^(E_g - 15)
 *   Bits8:   v = rint(fl32(x fl32(127 / p_g))),      t_g = fl32(p_g / 127)
 *
 * (ties to even). 16 bits hold every BF16 value within a factor of 2^8 of its group's largest exactly. The product is
 *
 *   y[n, t] = the chain over g ascending of  y <- fma(fl32(sum over the group of q v), s[n, g] t_g, y),  from zero,
 *
 * the group's sum exact in int32. So a column's bits are the same at every width T, on every kernel and beside any other columns. A
 * column with an Inf or NaN gives NaN outputs.
 */
enum class Q8G128Input : std::uint8_t { Bits16, Bits8 };

// The encoded columns of a call, which q8_g128_encode or the kernel that computes the values writes. A group with an Inf or NaN has
// zero codes and a NaN scale.
struct Q8G128Planes {
    std::int8_t* high   = nullptr; // [T][K]: v >> 8, or v itself with Bits8
    std::uint8_t* low   = nullptr; // [T][K]: v & 255; null with Bits8
    float* scales       = nullptr; // [K / 128][stride]: t_g
    std::int32_t stride = 0;       // T rounded up to 16
};

// K a multiple of 256.
[[nodiscard]] std::size_t q8_g128_planes_bytes(std::int32_t input_rows, std::int32_t columns, Q8G128Input input);
[[nodiscard]] Q8G128Planes q8_g128_planes(WorkspaceArena& workspace, std::int32_t input_rows, std::int32_t columns, Q8G128Input input);

// x: contiguous BF16 [K, T], 8-byte aligned.
void q8_g128_encode(const Tensor& x, const Q8G128Planes& planes, Q8G128Input input, cudaStream_t stream);

/**
 * out = W x. W: Q8_G128_FP16, RowSplit, [N, K], N a multiple of 64, K of 256; out: contiguous [N, T], BF16 (y rounded once) or, with
 * Bits16, FP32; 16-byte aligned.
 */
void q8_g128_linear(const Q8G128Planes& x, Q8G128Input input, const Weight& weight, Tensor& out, cudaStream_t stream);

/**
 * The gated MLP's first projection, its product encoded as the next one's input. W holds the gate's N / 2 rows, then the up's, N / 2 a
 * multiple of 128. With b() the rounding to BF16, which each step of the separate Ops makes,
 *
 *   product[n, t] = b(b(silu(b(gate))) b(up)),   encoded as q8_g128_encode would.
 */
void q8_g128_swiglu(const Q8G128Planes& x, std::int32_t columns, Q8G128Input input, const Weight& gate_up, const Q8G128Planes& product,
                    cudaStream_t stream);

/**
 * rg16_head's logits and winners (rg16_linear.h) from this matrix's sums:
 *
 *   logits[n, t] = cap tanh(multiplier y / cap) in FP32, y rounded to BF16 first with cap.bf16.
 *
 * x: Bits16, any T. columns and winners as rg16_head's, or both null: every logit is stored.
 */
[[nodiscard]] std::size_t q8_g128_head_workspace_bytes(std::int32_t columns);
void q8_g128_head(const Q8G128Planes& x, const Weight& weight, const HeadCap& cap, const HeadColumn* columns, Tensor& logits, HeadWinner* winners,
                  WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops
