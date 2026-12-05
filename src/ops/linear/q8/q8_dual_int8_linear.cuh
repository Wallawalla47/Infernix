#pragma once

// The q8-dual-int8 GEMM (q8_dual_int8.cuh) into any linear output through any linear epilogue, as the row-split ring
// linear takes them (ops/linear/common/rowsplit_ring_linear.cuh): a tile epilogue (finish_tile<Schedule, Full>) or a
// pointwise one (apply(row, token, value)). A token marked non-finite by the encode takes NaN in every accumulator
// before the epilogue, so every epilogue surfaces it.

#include "ops/common/math.h"
#include "ops/linear/q8/q8_dual_int8.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

// The tile: 128 weight rows x 128 tokens a CTA, sixteen consumer warps of 64 rows x 16 tokens (as the ring's), three
// stages, two producer warps (copies only).
using Q8DualInt8Tile128 = GemmCfg<128, 128, 64, 64, 16, 2, 1, false, true, false>;
// Candidate tiles under measurement: sixteen warps of 32 x 32, eight of 64 x 32, eight of 32 x 64.
using Q8DualInt8Tile32x32 = GemmCfg<128, 128, 64, 32, 32, 2, 1, false, true, false>;
using Q8DualInt8Tile64x32 = GemmCfg<128, 128, 64, 64, 32, 2, 1, false, true, false>;
using Q8DualInt8Tile32x64 = GemmCfg<128, 128, 64, 32, 64, 2, 1, false, true, false>;
inline constexpr int kQ8DualInt8Stages        = 3;
inline constexpr int kQ8DualInt8ProducerWarps = 2;

template <class Tile, int Stages, int ProducerWarps, int Limbs, bool Full, class Output, class Epilogue>
__global__ __launch_bounds__(Q8DualInt8Ring<Tile, Stages, ProducerWarps, Limbs>::kThreads, Tile::MIN_BLOCKS)
void q8_dual_int8_linear_kernel(Q8LinearOperands weights, Q8DualInt8X x, Output output, Epilogue epilogue,
                                std::int32_t cols, std::int32_t token_begin) {
    using Ring = Q8DualInt8Ring<Tile, Stages, ProducerWarps, Limbs>;
    constexpr int BM = Tile::BM, BN = Tile::BN, MT = Tile::MT, NT = Tile::NT;
    Ring::init();
    const int rows    = weights.rows;
    const int k_tiles = weights.padded_k / Tile::BK;
    const int row0    = static_cast<int>(blockIdx.x) * BM;
    const int col0    = static_cast<int>(blockIdx.y) * BN;
    if (Ring::producer()) {
        Ring::produce(weights, x, row0, token_begin + col0, Full ? BN : min(BN, cols - col0), k_tiles);
        return;
    }
    float acc[MT][NT][4] = {};
    Ring::consume(acc, k_tiles);
    {
        // Non-finite tokens: NaN in every accumulator of their columns.
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wn = warp % Tile::WARPS_N;
        const float nan = __int_as_float(0x7FC00000);
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int t = col0 + wn * Tile::WN + ni * 8 + 2 * (lane & 3);
            const bool bad0 = (Full || t < cols) && x.bad[token_begin + t] != 0;
            const bool bad1 = (Full || t + 1 < cols) && x.bad[token_begin + t + 1] != 0;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if (bad0) { acc[mi][ni][0] = nan, acc[mi][ni][2] = nan; }
                if (bad1) { acc[mi][ni][1] = nan, acc[mi][ni][3] = nan; }
            }
        }
    }
    using Schedule = Q8DualInt8Schedule<Ring, Tile>;
    if constexpr (requires {
                      epilogue.template finish_tile<Schedule, Full>(output, static_cast<__nv_bfloat16*>(nullptr), acc,
                                                                    row0, token_begin + col0, rows, token_begin + cols);
                  }) {
        // Every consumer is done with the stages before one of them becomes the epilogue's scratch.
        __syncthreads();
        epilogue.template finish_tile<Schedule, Full>(output, reinterpret_cast<__nv_bfloat16*>(Ring::storage()), acc,
                                                      row0, token_begin + col0, rows, token_begin + cols);
    } else if constexpr (requires {
                             epilogue.template finish_tile<Schedule, Full>(output, static_cast<unsigned char*>(nullptr),
                                                                           acc, row0, token_begin + col0, rows,
                                                                           token_begin + cols);
                         }) {
        static_assert(Ring::kBarrierOffset >= BM * BN * static_cast<int>(sizeof(float)));
        __syncthreads();
        epilogue.template finish_tile<Schedule, Full>(output, Ring::storage(), acc, row0, token_begin + col0, rows,
                                                      token_begin + cols);
    } else {
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row = row0 + wm * Tile::WM + mi * 16 + (lane >> 2);
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token  = col0 + wn * Tile::WN + ni * 8 + 2 * (lane & 3);
                const auto store = [&](int r, int t, float value) {
                    if (Full || (r < rows && t < cols)) {
                        output.store(r, token_begin + t, epilogue.apply(r, token_begin + t, value));
                    }
                };
                store(row, token, acc[mi][ni][0]);
                store(row, token + 1, acc[mi][ni][1]);
                store(row + 8, token, acc[mi][ni][2]);
                store(row + 8, token + 1, acc[mi][ni][3]);
            }
        }
    }
}

// weights: the Q8 operands (their x is not read); x: the call's encoded activations (q8_dual_int8_encode over all
// `weights.tokens` tokens).
template <int Limbs, class Tile = Q8DualInt8Tile128, int ProducerWarps = kQ8DualInt8ProducerWarps, class Output,
          class Epilogue>
void launch_q8_dual_int8_linear(const Q8LinearOperands& weights, const Q8DualInt8X& x, Output output, Epilogue epilogue,
                                cudaStream_t stream) {
    using Ring = Q8DualInt8Ring<Tile, kQ8DualInt8Stages, ProducerWarps, Limbs>;
    if (weights.padded_k % 64 != 0) { throw std::invalid_argument("q8-dual-int8 needs whole 64-value K tiles"); }
    for_each_token_slice(weights.tokens, Tile::BN, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(div_up(weights.rows, Tile::BM)), static_cast<unsigned>(div_up(count, Tile::BN)));
        const bool full   = weights.rows % Tile::BM == 0 && count % Tile::BN == 0;
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = q8_dual_int8_linear_kernel<Tile, kQ8DualInt8Stages, ProducerWarps, Limbs, Full, Output,
                                                               Epilogue>;
            kernel<<<grid, Ring::kThreads, reserve_dynamic_shared<kernel, Ring::kSharedBytes>(), stream>>>(
                weights, x, output, epilogue, count, offset);
            CUDA_CHECK(cudaGetLastError());
        };
        if (full) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    });
}

} // namespace infernix::ops::detail
