// Register-streamed Q8 LinearSwiGLU for small T (the shared experts of Qwen4 Dense8 artifacts: Qwen3.8-Flash-Next's
// gate/up [1280, 2560] -> [640], design §19.3.3 Phase 1b, and Qwen4-35B-A3B's [1024, 2048] -> [512]). A warp owns output row i: it loads every code and
// scale of gate row i and up row M + i into registers before reading x, then computes both dot
// products with the K1 lane-chunk order (lane l owns codes k = 8l + 256m, fmaf in k order, a warp
// butterfly) and writes bf16(SiLU(gate) * up) with gate and up in FP32. A column's result does not
// depend on how many columns share the call (the problem's column-invariant route at every width).
// The adapter instance (--lora) adds each gate and up value's canonical term (lora_device.cuh) before the SwiGLU: the
// warp stages B's gate and up rows beside the weight loads and each pass's U columns beside its dot products; it is a
// programmatic dependent of its lora_shrink, whose run its weight and B loads overlap.

#include "core/device.h"
#include "core/pdl.cuh"
#include "core/weight.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_kernels.h"
#include "ops/lora/lora_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kWarps      = 4; // output rows per CTA
constexpr int kPassCols   = 8;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    return value;
}

__device__ __forceinline__ void decode8(uint2 code, float scale, float (&w)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>(static_cast<std::int8_t>((i < 4 ? code.x : code.y) >> ((i & 3) * 8))) * scale;
    }
}

// `lora`: LoraNone, or the term over the gate/up parent's rows.
template <int kK, class Lora>
__global__ __launch_bounds__(kWarps * 32) void q8_linear_swiglu_stream_pair_kernel(
    const bf16* __restrict__ x, const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    int m_rows, int padded_k, int columns, bf16* __restrict__ out, Lora lora) {
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    constexpr int kChunks = kK / 256;
    static_assert(kK % 256 == 0);
    const int i    = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (i >= m_rows) {
        // A programmatic dependent's every path waits (pdl.cuh): this grid's completion implies the shrink's.
        if constexpr (kLoraTerm<Lora>) { pdl::wait_for_dependencies(); }
        return;
    }
    [[maybe_unused]] const int term_rows[2] = {i, m_rows + i};
    [[maybe_unused]] LoraWarpStage<2, kPassCols, kLoraStageRank<Lora>>* lora_stage = nullptr;
    if constexpr (kLoraTerm<Lora>) {
        __shared__ LoraWarpStage<2, kPassCols, kLoraStageRank<Lora>> lora_stages[kWarps];
        lora_stage = &lora_stages[warp];
        lora_stage_warp_b(lora, term_rows, *lora_stage);
    }

    // Weights first: gate row i and up row M + i.
    uint2 code[2][kChunks];
    float scale[2][kChunks];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const std::int64_t row        = static_cast<std::int64_t>(h) * m_rows + i;
        const std::uint8_t* code_row  = codes + row * padded_k;
        const std::uint8_t* scale_row = scales + row * (padded_k / 32) * 2;
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int kk = m * 256 + lane * 8;
            code[h][m]   = ld_nc_na<uint2>(code_row + kk);
            scale[h][m]  = __half2float(__ushort_as_half(ld_nc_na<std::uint16_t>(scale_row + (kk / 32) * 2)));
        }
    }
    // The adapter instance is a programmatic dependent of its lora_shrink: the weights and B above load while the
    // shrink runs; x and U wait for it.
    if constexpr (kLoraTerm<Lora>) { pdl::wait_for_dependencies(); }

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kPassCols) {
        const int pass = min(kPassCols, columns - c0);
        if constexpr (kLoraTerm<Lora>) {
            __syncwarp(); // the previous pass's reads of the stage
            lora_stage_warp_u(lora, term_rows, c0, columns, *lora_stage);
        }
        float gate[kPassCols], up[kPassCols];
#pragma unroll
        for (int c = 0; c < kPassCols; ++c) {
            gate[c] = 0.0F;
            up[c]   = 0.0F;
        }
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int kk = m * 256 + lane * 8;
            float wg[8], wu[8];
            decode8(code[0][m], scale[0][m], wg);
            decode8(code[1][m], scale[1][m], wu);
#pragma unroll
            for (int c = 0; c < kPassCols; ++c) {
                if (c < pass) {
                    const uint4 values = load_ldg<uint4>(x + static_cast<std::int64_t>(c0 + c) * kK + kk);
                    const float2 x0 = bf16x2_bits_to_float2(values.x), x1 = bf16x2_bits_to_float2(values.y);
                    const float2 x2 = bf16x2_bits_to_float2(values.z), x3 = bf16x2_bits_to_float2(values.w);
                    const float xv[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        gate[c] = fmaf(wg[j], xv[j], gate[c]);
                        up[c]   = fmaf(wu[j], xv[j], up[c]);
                    }
                }
            }
        }
        [[maybe_unused]] float add[2][kPassCols];
        [[maybe_unused]] bool has[2];
        if constexpr (kLoraTerm<Lora>) { lora_warp_rows_staged<2, kPassCols>(lora, term_rows, c0, columns, add, has, *lora_stage); }
#pragma unroll
        for (int c = 0; c < kPassCols; ++c) {
            if (c < pass) {
                float g = warp_sum(gate[c]);
                float u = warp_sum(up[c]);
                if constexpr (kLoraTerm<Lora>) {
                    g = lora_add(g, add[0][c], has[0]);
                    u = lora_add(u, add[1][c], has[1]);
                }
                if (lane == 0) {
                    out[static_cast<std::int64_t>(c0 + c) * m_rows + i] = __float2bfloat16_rn(g / (1.0F + expf(-g)) * u);
                }
            }
        }
    }
}

} // namespace

void q8_linear_swiglu_stream_pair_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                         const LoraAddend* lora) {
    const int m_rows = out.ne[0], columns = x.ne[1];
    if ((w.k != 2560 && w.k != 2048) || x.ne[0] != w.k || w.n != 2 * m_rows || columns <= 0) {
        throw std::invalid_argument("Q8 LinearSwiGLU stream pair: unsupported problem");
    }
    with_lora_term(lora, 0, [&](auto term) {
        using Lora        = decltype(term);
        const auto kernel = w.k == 2560 ? q8_linear_swiglu_stream_pair_kernel<2560, Lora>
                                        : q8_linear_swiglu_stream_pair_kernel<2048, Lora>;
        const dim3 grid((m_rows + kWarps - 1) / kWarps), block(kWarps * 32);
        if constexpr (kLoraTerm<Lora>) {
            CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, kernel, static_cast<const bf16*>(x.data),
                                            static_cast<const std::uint8_t*>(w.qdata),
                                            static_cast<const std::uint8_t*>(w.scales), m_rows, w.padded_shape[1],
                                            columns, static_cast<bf16*>(out.data), term));
        } else {
            kernel<<<grid, block, 0, stream>>>(static_cast<const bf16*>(x.data),
                                               static_cast<const std::uint8_t*>(w.qdata),
                                               static_cast<const std::uint8_t*>(w.scales), m_rows, w.padded_shape[1],
                                               columns, static_cast<bf16*>(out.data), term);
        }
    });
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("Q8 LinearSwiGLU stream pair: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops::detail
