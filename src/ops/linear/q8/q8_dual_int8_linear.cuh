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

// The tile: 128 weight rows x 128 tokens a CTA, eight consumer warps of 64 rows x 32 tokens (measured fastest against
// sixteen of 64 x 16, 32 x 32 and 32 x 64), three stages, one producer warpgroup.
using Q8DualInt8Tile = GemmCfg<128, 128, 64, 64, 32, 2, 1, false, true, false>;
inline constexpr int kQ8DualInt8Stages        = 3;
inline constexpr int kQ8DualInt8ProducerWarps = 4;
// setmaxnreg: the producers keep 24 registers and the consumers take 240 (the separate limbs' two integer tiles, the
// accumulators and a group's fragments without spills). The consumers' growth must fit what the producers release
// inside the CTA, which starts at the launch bound's share, or setmaxnreg.inc waits forever (a 640-thread CTA at
// 120 / 24 hung, 2026-12-05).
inline constexpr int kQ8DualInt8ConsumerRegs = 240;
inline constexpr int kQ8DualInt8ProducerRegs = 24;

// A consumer's finish: NaN in every accumulator of a non-finite token's columns, then the epilogue (a tile epilogue
// over the ring's storage as scratch, or a pointwise one) into the output.
template <class Ring, class Tile, bool Full, class Output, class Epilogue>
__device__ __forceinline__ void q8_dual_int8_finish(float (&acc)[Tile::MT][Tile::NT][4], const Q8DualInt8X& x,
                                                    Output& output, Epilogue& epilogue, int row0, int col0, int rows,
                                                    int cols, int token_begin) {
    constexpr int BM = Tile::BM, BN = Tile::BN, MT = Tile::MT, NT = Tile::NT;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
    {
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

template <int Limbs>
using Q8DualInt8LinearRing = Q8DualInt8Ring<Q8DualInt8Tile, kQ8DualInt8Stages, kQ8DualInt8ProducerWarps, Limbs>;

template <int Limbs, bool Full, class Output, class Epilogue>
__global__ __launch_bounds__(Q8DualInt8LinearRing<Limbs>::kThreads, 1)
void q8_dual_int8_linear_kernel(Q8LinearOperands weights, Q8DualInt8X x, Output output, Epilogue epilogue,
                                std::int32_t cols, std::int32_t token_begin) {
    using Ring = Q8DualInt8LinearRing<Limbs>;
    using Tile = Q8DualInt8Tile;
    constexpr int kLaunchRegs = (65536 / Ring::kThreads) / 8 * 8;
    static_assert((kQ8DualInt8ConsumerRegs - kLaunchRegs) * Ring::kConsumerThreads <=
                      (kLaunchRegs - kQ8DualInt8ProducerRegs) * Ring::kProducerThreads &&
                  Ring::kProducerThreads == 128,
                  "the consumers' setmaxnreg.inc would wait for registers the producer warpgroup does not release");
    Ring::init();
    const int rows    = weights.rows;
    const int k_tiles = weights.padded_k / Tile::BK;
    const int row0    = static_cast<int>(blockIdx.x) * Tile::BM;
    const int col0    = static_cast<int>(blockIdx.y) * Tile::BN;
    if (Ring::producer()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ProducerRegs) : "memory");
        Ring::produce(weights, x, row0, token_begin + col0, Full ? Tile::BN : min(Tile::BN, cols - col0), k_tiles);
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ConsumerRegs) : "memory");
    float acc[Tile::MT][Tile::NT][4] = {};
    Ring::consume(acc, k_tiles);
    q8_dual_int8_finish<Ring, Tile, Full>(acc, x, output, epilogue, row0, col0, rows, cols, token_begin);
}

// weights: the Q8 operands (their x is not read); x: the call's encoded activations (q8_dual_int8_encode over all
// `weights.tokens` tokens).
template <int Limbs, class Output, class Epilogue>
void launch_q8_dual_int8_linear(const Q8LinearOperands& weights, const Q8DualInt8X& x, Output output, Epilogue epilogue,
                                cudaStream_t stream) {
    using Ring = Q8DualInt8LinearRing<Limbs>;
    using Tile = Q8DualInt8Tile;
    if (weights.padded_k % 64 != 0) { throw std::invalid_argument("q8-dual-int8 needs whole 64-value K tiles"); }
    for_each_token_slice(weights.tokens, Tile::BN, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(div_up(weights.rows, Tile::BM)), static_cast<unsigned>(div_up(count, Tile::BN)));
        const bool full   = weights.rows % Tile::BM == 0 && count % Tile::BN == 0;
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = q8_dual_int8_linear_kernel<Limbs, Full, Output, Epilogue>;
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
