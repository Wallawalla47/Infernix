#pragma once

// 16-bit activations for the few columns of a reply on matrices whose release quantizes the weights only, or whose calibrated 4-bit activations a caller
// declines (Muse Glimmer 1.5's MLP under --a16-activations): BF16 columns, exact, on FP16 tensor cores with FP16 accumulation, which run at twice the rate of FP32
// accumulation (ops/linear/f16acc has the same arithmetic for E4M3 weights in prompts).
//
// A column x enters as x16 = x 2^s. A BF16 value has 8 significant bits and FP16 11, so x16 is exact down to 2^-17; smaller values are off by at most 2^-25.
// The caller knows a bound of its columns and gives 2^s so that |x16| stays below kNvfp4F16Bound; what passes it is cut there. A weight is c S (E2M1 times
// E4M3, 6 significant bits) and enters as c S 2^-8, exact. The 256 products of sixteen k16 steps are summed in FP16: at most 256 * 10.5 * 24 < 65504. Those
// partial sums join one FP32 sum a K slice in K order, the slices join in theirs, and the total is scaled and rounded to BF16. Rounding the partial sums costs
// a little over a third of what rounding the output to BF16 does (sums of 64: a fifth, for four times the conversions). A column's bits depend on nothing but the column: not on the call's width, nor on its place in it.
//
// The columns lie chunk by chunk of 128 values, each chunk's columns beside each other in the order the tile's fragments want (nvfp4_f16.cuh): the kernels
// that compute a projection's input write it so.

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr float kNvfp4F16Bound = 24.0F;
// The columns of one launch; a wider call takes several.
inline constexpr std::int32_t kNvfp4F16Tokens = 128;

struct Nvfp4F16Columns {
    __half* x           = nullptr; // [K / 128][stride][128]
    std::int32_t stride = 0;       // columns, a multiple of 16
    float unit          = 0.F;     // 2^s
};

[[nodiscard]] constexpr std::int32_t nvfp4_f16_stride(std::int32_t tokens) noexcept { return (tokens + 15) / 16 * 16; }

template <class Arena>
Nvfp4F16Columns allocate_nvfp4_f16_columns(Arena& arena, std::int32_t tokens, std::int32_t k, float unit) {
    const std::int32_t stride = nvfp4_f16_stride(tokens);
    return {static_cast<__half*>(arena.alloc_bytes(static_cast<std::size_t>(stride) * static_cast<std::size_t>(k) * sizeof(__half), 256).data), stride, unit};
}
[[nodiscard]] inline std::size_t nvfp4_f16_columns_bytes(std::int32_t tokens, std::int32_t k) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_f16_columns(layout, tokens, k, 1.F);
    return layout.peak_bytes(1);
}

// What blocks on different SMs tell each other, of these tiles and of nvfp4_terms_tile.h's: `parts`, scratch of nvfp4_f16_parts_bytes(), the sums of the wide tiles' slices, and `arrivals`,
// kNvfp4F16Arrivals words that are zero before the first launch and that nothing else writes: the slices that have left theirs by row block, then the chunks of
// the gated product that are written.
struct Nvfp4F16Join {
    float* parts            = nullptr;
    std::uint32_t* arrivals = nullptr;
};
inline constexpr std::size_t kNvfp4F16Arrivals = 512;
[[nodiscard]] std::size_t nvfp4_f16_parts_bytes(std::int32_t tokens) noexcept;

// The columns of x [K, T] BF16, K a multiple of 128, times `to.unit`, a launch of its own.
void encode_nvfp4_f16_columns(const Tensor& x, const Nvfp4F16Columns& to, cudaStream_t stream);

// y [N, T] BF16 = W x for the NVFP4 matrices of Muse Glimmer 1.5's MLP: [39936, 6656] and [6656, 19968].
void linear_nvfp4_f16(const Nvfp4F16Columns& x, const Weight& w, Tensor& y, const Nvfp4F16Join& join, cudaStream_t stream);

// The whole of it: gate and up, the model's SwiGLU with its BF16 roundings, down. `product`: room for the [19968, T] product, whose unit the caller takes from
// nvfp4_f16_calibrated_unit(down). The bits of linear_nvfp4_f16(gate_up), the SwiGLU, encode_nvfp4_f16_columns and linear_nvfp4_f16(down).
void rounded_mlp_nvfp4_f16(const Nvfp4F16Columns& x, const Weight& gate_up, const Weight& down, const Nvfp4F16Columns& product, Tensor& out, const Nvfp4F16Join& join,
                           cudaStream_t stream);

// The unit of a calibrated matrix's input: the largest value the calibration saw lands in [1/4, 1), so 24 times it or more is still exact.
[[nodiscard]] float nvfp4_f16_calibrated_unit(const Weight& w);
// Of values that never pass `bound` in magnitude: they fill (kNvfp4F16Bound / 4, kNvfp4F16Bound / 2] at most.
[[nodiscard]] float nvfp4_f16_bounded_unit(float bound);

} // namespace infernix::ops::detail
