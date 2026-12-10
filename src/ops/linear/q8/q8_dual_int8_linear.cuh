#pragma once

// The q8-dual-int8 GEMM (q8_dual_int8.cuh) into any linear output through any linear epilogue, as the row-split ring
// linear takes them (ops/linear/common/rowsplit_ring_linear.cuh): a tile epilogue (finish_tile<Schedule, Full>) or a
// pointwise one (apply(row, token, value)). A token marked non-finite by the encode takes NaN in every accumulator
// before the epilogue, so every epilogue surfaces it.
//
// The linear route (launch_q8_dual_int8_linear): the 8-bit form on the tokens-as-A TMA kernel (q8_int8_tma.cuh) where
// its tiles divide the problem, else the ring with its stages filled by TMA (q8_dual_int8_tma_kernel); both take every
// output's sums in the same order, so the route's bits are those of either kernel. The ring's cp.async feed
// (launch_q8_dual_int8_tiles) serves the hyper-connection's fused down projection, whose tile epilogue it was measured
// with.

#include "ops/common/math.h"
#include "ops/linear/q8/q8_dual_int8.cuh"
#include "ops/linear/q8/q8_int8_tma.cuh"
#include "ops/lora/lora_device.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

// The tile: 128 weight rows x 128 tokens a CTA, eight consumer warps of 64 rows x 32 tokens (measured fastest against
// sixteen of 64 x 16, 32 x 32 and 32 x 64), three stages, one producer warpgroup.
using Q8DualInt8Tile = GemmCfg<128, 128, 64, 64, 32, 2, 1, false, true, false>;
// The tail tile: 128 rows x 32 tokens, eight consumer warps of 16 x 32. A call's last tokens run on it where a launch of
// the large tile alone would end in a short wave (q8_dual_int8_tail_tokens): a token's column never mixes with another's
// and both tiles take the same K order, so a token's bits do not depend on the tile it lands in.
using Q8DualInt8TailTile = GemmCfg<128, 32, 64, 16, 32, 2, 1, false, true, false>;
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
    if constexpr (kLoraRoundedEpilogue<Epilogue>) {
        // A prompt call's LoRA term after the rounding (the inner epilogue's first step rounds again: an exact BF16
        // sum's rounding is lora_term_add's output). The tile's rows are whole (the launcher checks rows % BM).
        lora_add_rows_tile_rounded<MT, NT>(
            epilogue.lora_rounded, acc, [&](int mi, int i) { return row0 + wm * Tile::WM + mi * 16 + i; },
            [&](int ni, int j) {
                const int t = col0 + wn * Tile::WN + ni * 8 + j;
                return Full || t < cols ? token_begin + t : -1;
            });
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

template <class Tile, int Limbs, bool TmaFeed = false>
using Q8DualInt8LinearRing = Q8DualInt8Ring<Tile, kQ8DualInt8Stages, kQ8DualInt8ProducerWarps, Limbs, TmaFeed>;

// The consumers' setmaxnreg.inc waits for registers the producer warpgroup releases inside the CTA.
template <class Ring>
inline constexpr bool kQ8DualInt8RegistersFit = [] {
    constexpr int launch = (65536 / Ring::kThreads) / 8 * 8;
    return (kQ8DualInt8ConsumerRegs - launch) * Ring::kConsumerThreads <= (launch - kQ8DualInt8ProducerRegs) * Ring::kProducerThreads &&
           Ring::kProducerThreads == 128;
}();

// A consumer thread's part of a linear tile after the producers' register release: the K loop, the 8-bit form's
// unshift and the finish.
template <class Ring, class Tile, int Limbs, bool Full, class Output, class Epilogue>
__device__ __forceinline__ void q8_dual_int8_linear_consume(const Q8DualInt8X& x, Output& output, Epilogue& epilogue,
                                                            int rows, int k_tiles, int row0, int col0, int cols,
                                                            int token_begin) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ConsumerRegs) : "memory");
    float acc[Tile::MT][Tile::NT][4] = {};
    Ring::consume(acc, k_tiles);
    if constexpr (Limbs == 1) {
        // The 8-bit chain ran 2^-kQ8DualInt8Shift below the sums (q8_dual_int8.cuh): scale it back (exact).
        constexpr float kUnshift = static_cast<float>(1 << kQ8DualInt8Shift);
#pragma unroll
        for (int mi = 0; mi < Tile::MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < Tile::NT; ++ni) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { acc[mi][ni][e] *= kUnshift; }
            }
        }
    }
    q8_dual_int8_finish<Ring, Tile, Full>(acc, x, output, epilogue, row0, col0, rows, cols, token_begin);
}

// The ring with its cp.async feed.
template <class Tile, int Limbs, bool Full, class Output, class Epilogue>
__global__ __launch_bounds__(Q8DualInt8LinearRing<Tile, Limbs>::kThreads, 1)
void q8_dual_int8_linear_kernel(Q8LinearOperands weights, Q8DualInt8X x, Output output, Epilogue epilogue,
                                std::int32_t cols, std::int32_t token_begin) {
    using Ring = Q8DualInt8LinearRing<Tile, Limbs>;
    static_assert(kQ8DualInt8RegistersFit<Ring>);
    Ring::init();
    const int k_tiles = weights.padded_k / Tile::BK;
    const int row0    = static_cast<int>(blockIdx.x) * Tile::BM;
    const int col0    = static_cast<int>(blockIdx.y) * Tile::BN;
    if (Ring::producer()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ProducerRegs) : "memory");
        Ring::produce(weights, x, row0, token_begin + col0, Full ? Tile::BN : min(Tile::BN, cols - col0), k_tiles);
        return;
    }
    q8_dual_int8_linear_consume<Ring, Tile, Limbs, Full>(x, output, epilogue, weights.rows, k_tiles, row0, col0, cols,
                                                         token_begin);
}

// The ring with its TMA feed: the producer warpgroup's first warp fills the stages, the other three only release their
// registers.
template <class Tile, int Limbs, bool Full, bool InPlace, class Output, class Epilogue>
__global__ __launch_bounds__(Q8DualInt8LinearRing<Tile, Limbs, true>::kThreads, 1)
void q8_dual_int8_tma_kernel(
#ifdef _WIN32
    const __grid_constant__ TmaDescriptorParameter<Q8DualInt8TmaDescriptors, InPlace> descriptors_pointer,
#else
    const __grid_constant__ Q8DualInt8TmaDescriptors descriptors,
#endif
    Q8LinearOperands weights, Q8DualInt8X x, Output output, Epilogue epilogue, std::int32_t cols, std::int32_t token_begin) {
#ifdef _WIN32
    const Q8DualInt8TmaDescriptors& descriptors = *descriptors_pointer;
#endif
    using Ring = Q8DualInt8LinearRing<Tile, Limbs, true>;
    static_assert(kQ8DualInt8RegistersFit<Ring>);
    Ring::init();
    const int k_tiles = weights.padded_k / Tile::BK;
    const int row0    = static_cast<int>(blockIdx.x) * Tile::BM;
    const int col0    = static_cast<int>(blockIdx.y) * Tile::BN;
    if (Ring::producer()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ProducerRegs) : "memory");
        if (static_cast<int>(threadIdx.x) < Ring::kConsumerThreads + 32) {
            Ring::template produce_tma<InPlace>(descriptors, weights, x, row0, token_begin + col0,
                                                Full ? Tile::BN : min(Tile::BN, cols - col0), k_tiles);
        }
        return;
    }
    q8_dual_int8_linear_consume<Ring, Tile, Limbs, Full>(x, output, epilogue, weights.rows, k_tiles, row0, col0, cols,
                                                         token_begin);
}

// The device's SM count: one CTA an SM, so a launch runs in waves of this many CTAs.
inline int q8_dual_int8_sms() {
    static const int sms = [] {
        int device = 0, count = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }();
    return sms;
}

// The tokens of a `count`-token call (one token slice) that run on the tail tile: a multiple of 128 tokens off the
// call's end (all of a partial last 128) chosen to minimize the waves of the large tile plus the tail tile's waves at
// kTailCost of a large one's time, 0 where the large tile alone is no slower. A tail CTA does a quarter of the MMAs but
// copies the same weights and runs the same K loop: at 0.3 the plan took 352 tail CTAs for [1024, 2048] x 4,096 and
// the GEMM slowed 79 -> 98.5 us (RTX 5090, 2026-12-05), so the cost is taken at 0.6, which keeps the tail where a
// launch's last wave is nearly empty ([2048, 4096] x 4,096: 512 tiles on 170 SMs).
inline int q8_dual_int8_tail_tokens(int rows, int count) {
    constexpr double kTailCost = 0.60;
    const std::int64_t sms = q8_dual_int8_sms(), row_tiles = div_up(rows, Q8DualInt8Tile::BM);
    const int large = div_up(count, Q8DualInt8Tile::BN);
    const auto waves = [&](std::int64_t ctas) { return static_cast<double>((ctas + sms - 1) / sms); };
    int best = 0;
    double best_cost = waves(row_tiles * large);
    for (int moved = 1; moved <= large; ++moved) {
        const int tail = count - (large - moved) * Q8DualInt8Tile::BN;
        const double cost = waves(row_tiles * (large - moved)) +
                            kTailCost * waves(row_tiles * div_up(tail, Q8DualInt8TailTile::BN));
        if (cost < best_cost) { best_cost = cost, best = tail; }
    }
    return best;
}

// Tokens [offset, offset + count) of the call on the cp.async-fed ring (one launch of `Tile`).
template <class Tile, int Limbs, class Output, class Epilogue>
void launch_q8_dual_int8_tiles(const Q8LinearOperands& weights, const Q8DualInt8X& x, Output output, Epilogue epilogue,
                               int offset, int count, cudaStream_t stream) {
    using Ring = Q8DualInt8LinearRing<Tile, Limbs>;
    const dim3 grid(static_cast<unsigned>(div_up(weights.rows, Tile::BM)), static_cast<unsigned>(div_up(count, Tile::BN)));
    const auto launch = [&]<bool Full>() {
        constexpr auto kernel = q8_dual_int8_linear_kernel<Tile, Limbs, Full, Output, Epilogue>;
        kernel<<<grid, Ring::kThreads, reserve_dynamic_shared<kernel, Ring::kSharedBytes>(), stream>>>(
            weights, x, output, epilogue, count, offset);
        CUDA_CHECK(cudaGetLastError());
    };
    if (weights.rows % Tile::BM == 0 && count % Tile::BN == 0) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

// Tokens [offset, offset + count) of the call on the TMA-fed ring (one launch of `Tile`).
template <class Tile, int Limbs, class Output, class Epilogue>
void launch_q8_dual_int8_tma_tiles(const Q8LinearOperands& weights, const Q8DualInt8X& x, Output output,
                                   Epilogue epilogue, int offset, int count, cudaStream_t stream) {
    using Ring = Q8DualInt8LinearRing<Tile, Limbs, true>;
    Q8DualInt8TmaDescriptors descriptors{};
    descriptors.weight = fp8_tma_map(weights.codes, weights.rows, weights.padded_k, Tile::BM, Tile::BK);
    descriptors.hi = fp8_tma_map(reinterpret_cast<const std::uint8_t*>(x.hi), weights.tokens, weights.padded_k, Tile::BN, Tile::BK);
    if constexpr (Limbs == 2) { descriptors.lo = fp8_tma_map(x.lo, weights.tokens, weights.padded_k, Tile::BN, Tile::BK); }
    const dim3 grid(static_cast<unsigned>(div_up(weights.rows, Tile::BM)), static_cast<unsigned>(div_up(count, Tile::BN)));
    const auto launch_slices = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = q8_dual_int8_tma_kernel<Tile, Limbs, Full, InPlace, Output, Epilogue>;
            kernel<<<grid, Ring::kThreads, reserve_dynamic_shared<kernel, Ring::kSharedBytes>(), stream>>>(
                parameter, weights, x, output, epilogue, count, offset);
            CUDA_CHECK(cudaGetLastError());
        };
        if (weights.rows % Tile::BM == 0 && count % Tile::BN == 0) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    };
#ifdef _WIN32
    with_tma_descriptor_parameter(q8_dual_int8_tma_descriptor_staging(), descriptors, stream, launch_slices);
#else
    launch_slices(std::false_type{}, descriptors);
#endif
}

// The linear route. weights: the Q8 operands (their x is not read); x: the call's encoded activations
// (q8_dual_int8_encode over all `weights.tokens` tokens). A token slice's last tokens run on the tail tile where
// q8_dual_int8_tail_tokens moves them (the tokens-as-A kernel's tiles have the ring's shapes). `forced_tail` >= 0
// replaces the planner's tail (that many of a slice's last tokens run on the tail tile; a test's lever).
template <int Limbs, class Output, class Epilogue>
void launch_q8_dual_int8_linear(const Q8LinearOperands& weights, const Q8DualInt8X& x, Output output, Epilogue epilogue,
                                cudaStream_t stream, int forced_tail = -1) {
    static_assert(Q8Int8TmaTile::BR == Q8DualInt8Tile::BM && Q8Int8TmaTile::BT == Q8DualInt8Tile::BN &&
                  Q8Int8TmaTailTile::BR == Q8DualInt8TailTile::BM && Q8Int8TmaTailTile::BT == Q8DualInt8TailTile::BN);
    if (weights.padded_k % 64 != 0) { throw std::invalid_argument("q8-dual-int8 needs whole 64-value K tiles"); }
    const bool token_tiles = Limbs == 1 && q8_int8_tma_admits(weights.rows, weights.padded_k);
    if constexpr (kLoraRoundedEpilogue<Epilogue>) {
        // The term's chains run on the ring's row-orientation tiles over whole tiles of rows.
        if (token_tiles || weights.rows % Q8DualInt8Tile::BM != 0) {
            throw std::invalid_argument("q8-dual-int8: a LoRA term after the rounding takes the ring's whole row tiles");
        }
    }
    for_each_token_slice(weights.tokens, Q8DualInt8Tile::BN, [&](int offset, int count) {
        const int tail  = forced_tail >= 0 ? (forced_tail < count ? forced_tail : count)
                                           : q8_dual_int8_tail_tokens(weights.rows, count);
        const int large = count - tail;
        if constexpr (Limbs == 1 && !kLoraRoundedEpilogue<Epilogue>) {
            if (token_tiles) {
                if (large > 0) { launch_q8_int8_tma<Q8Int8TmaTile>(weights, x, output, epilogue, offset, large, stream); }
                if (tail > 0) { launch_q8_int8_tma<Q8Int8TmaTailTile>(weights, x, output, epilogue, offset + large, tail, stream); }
                return;
            }
        }
        if (large > 0) { launch_q8_dual_int8_tma_tiles<Q8DualInt8Tile, Limbs>(weights, x, output, epilogue, offset, large, stream); }
        if (tail > 0) {
            launch_q8_dual_int8_tma_tiles<Q8DualInt8TailTile, Limbs>(weights, x, output, epilogue, offset + large, tail, stream);
        }
    });
}

} // namespace infernix::ops::detail
