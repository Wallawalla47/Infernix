#pragma once

// The 8-bit (one-limb) q8-dual-int8 GEMM with the tokens as the MMA's A operand, on the structure of the FP8 TMA kernels
// (fp8_a8_tma_mma.cuh): the linear route's one-limb kernel where its tiles divide the problem (q8_int8_tma_admits;
// q8_dual_int8_linear.cuh). One producer warp: lane 0 loads a stage's activation codes hi [BT][128] and weight codes
// [BR][128] through 128-byte-swizzled 2D tensor maps (K steps of 128, two stages), and the warp's lanes copy the rows'
// FP16 group scales [BR][4] and the tokens' accumulator-bias words [4][BT / 2][4] by cp.async. Eight consumer warps:
// for each of a stage's four K groups a warp loads all its B fragments (weight rows, two row octets an ldmatrix.x4)
// before its MMAs, and its A fragments (tokens) alternate between two buffers across the groups.
//
// The arithmetic of every output is q8_dual_int8.cuh's 8-bit form, group by group in ascending K:
//     D = mma.s8.s8(A, B, C = the token's bias bits B_g),  acc = fmaf(float(D) - float(B_g), s_g, acc),
// then acc * 2^kQ8DualInt8Shift, NaN for a non-finite token, the epilogue. An accumulator holds one token and two
// adjacent rows; its integer sums, and so every output's bits, are those of the ring's tokens-as-B form
// (q8_dual_int8_linear.cuh) at every call width, and a token's column never mixes with another's.
//
// Tiles: 128 rows x 128 tokens (four warps over rows x two over tokens, 32 x 64 each), and 128 x 32 (eight warps of
// 16 x 32) for the tokens q8_dual_int8_tail_tokens moves off a call's end. Measured against the ring with its cp.async
// feed (RTX 5090, 4,096 tokens, paired medians of 25 rounds, the same bits, 2026-12-06): [12288, 2048] 0.861x the time,
// [9856, 2048] 0.873x, [2048, 4096] 0.852x, [1024, 2048] 0.854x, [12288, 2048] x 2,000 0.835x (the TMA-fed ring:
// 0.940-0.965x). Its epilogue is about a quarter of its time (an int32 chain over all of K without the per-group
// epilogue: 401 against 531 us at [12288, 2048]).

#include "ops/linear/q8/q8_dual_int8.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {

template <int WarpsRows, int WarpsTokens, int WarpRows, int WarpTokens>
struct Q8Int8TmaTileT {
    static constexpr int kWarpsRows = WarpsRows, kWarpsTokens = WarpsTokens, kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int BR = kWarpsRows * kWarpRows, BT = kWarpsTokens * kWarpTokens, BK = 128, kStages = 2;
    static_assert(kWarpsRows * kWarpsTokens == 8 && kWarpRows % 16 == 0 && kWarpTokens % 16 == 0);
    static constexpr int kMmaRows = kWarpRows / 8, kMmaTokens = kWarpTokens / 16, kGroups = BK / 32;
    static constexpr int kConsumerThreads = 256, kProducerThreads = 128, kThreads = 384;
    static constexpr int kActBytes = BT * BK, kWeightBytes = BR * BK, kStageBytes = kActBytes + kWeightBytes;
    static constexpr int kScaleOffset   = kStages * kStageBytes;
    static constexpr int kScaleBytes    = BR * kGroups * 2;           // [row][the stage's groups] FP16
    static constexpr int kBiasOffset    = kScaleOffset + kStages * kScaleBytes;
    static constexpr int kBiasBytes     = kGroups * (BT / 2) * 16;    // [group][token pair][4 words]
    static constexpr int kBarrierOffset = kBiasOffset + kStages * kBiasBytes;
    static constexpr int kSharedBytes   = kBarrierOffset + kStages * 2 * 8;
    static constexpr int kConsumerRegs  = 240, kProducerRegs = 24;
    static_assert(kActBytes % 1024 == 0 && kWeightBytes % 1024 == 0 && kSharedBytes <= 99 * 1024);
};
using Q8Int8TmaTile     = Q8Int8TmaTileT<4, 2, 32, 64>;
using Q8Int8TmaTailTile = Q8Int8TmaTileT<8, 1, 16, 32>;

[[nodiscard]] constexpr bool q8_int8_tma_admits(std::int32_t rows, std::int32_t padded_k) noexcept {
    return rows % Q8Int8TmaTile::BR == 0 && padded_k % Q8Int8TmaTile::BK == 0;
}

// Byte `logical_byte` of row `row`'s 128-byte segment under the TMA's 128-byte swizzle (a 1024-aligned tile).
__device__ __forceinline__ int q8_int8_tma_swizzled(int row, int logical_byte) {
    return row * 128 + (logical_byte ^ ((row & 7) << 4));
}

template <class T, bool Full, bool InPlace, class Output, class Epilogue>
__global__ __launch_bounds__(T::kThreads, 1) void q8_int8_tma_kernel(
#ifdef _WIN32
    const __grid_constant__ TmaDescriptorParameter<Q8DualInt8TmaDescriptors, InPlace> descriptors_pointer,
#else
    const __grid_constant__ Q8DualInt8TmaDescriptors descriptors,
#endif
    Q8LinearOperands w, Q8DualInt8X x, Output output, Epilogue epilogue, std::int32_t token_offset, std::int32_t count) {
#ifdef _WIN32
    const Q8DualInt8TmaDescriptors& descriptors = *descriptors_pointer;
#endif
    const int row_tiles = w.rows / T::BR;
    const int linear = static_cast<int>(blockIdx.x), token_tile = linear / row_tiles, row_tile = linear - token_tile * row_tiles;
    const int row_begin = row_tile * T::BR, token_begin = token_offset + token_tile * T::BT;
    const int k_tiles = w.padded_k / T::BK, groups = w.padded_k / 32;

    extern __shared__ __align__(1024) unsigned char q8_int8_tma_shared[];
    auto* full  = reinterpret_cast<std::uint64_t*>(q8_int8_tma_shared + T::kBarrierOffset);
    auto* empty = full + T::kStages;
    if (threadIdx.x == 0) {
        if ((smem_addr(q8_int8_tma_shared) & 1023U) != 0) { __trap(); } // the swizzled reads assume it
#pragma unroll
        for (int s = 0; s < T::kStages; ++s) {
            cta_mbarrier_init(full + s, 33); // lane 0's expect_tx arrival and the 32 lanes' cp.async arrivals
            cta_mbarrier_init(empty + s, T::kConsumerThreads / 32);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < T::kProducerThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(T::kProducerRegs) : "memory");
        if (threadIdx.x < 32) {
            const int lane = static_cast<int>(threadIdx.x);
#ifdef _WIN32
            if (lane == 0) {
                acquire_staged_tensor_map<InPlace>(&descriptors.hi);
                acquire_staged_tensor_map<InPlace>(&descriptors.weight);
            }
#endif
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int stage = kt % T::kStages;
                cta_mbarrier_wait(empty + stage, 1U ^ ((kt / T::kStages) & 1U));
                unsigned char* act = q8_int8_tma_shared + stage * T::kStageBytes;
                if (lane == 0) {
                    // Tokens past the call's planes are zero-filled; their columns are never stored.
                    cta_mbarrier_arrive_expect_tx(full + stage, T::kStageBytes);
                    fp8_tma_load(act, &descriptors.hi, kt * T::BK, token_begin, full + stage);
                    fp8_tma_load(act + T::kActBytes, &descriptors.weight, kt * T::BK, row_begin, full + stage);
                }
                unsigned char* sc = q8_int8_tma_shared + T::kScaleOffset + stage * T::kScaleBytes;
                for (int r = lane; r < T::BR; r += 32) {
                    cp_async<T::kGroups * 2>(sc + r * (T::kGroups * 2),
                                             w.scales + (static_cast<std::int64_t>(row_begin + r) * groups + kt * T::kGroups) * 2);
                }
                // A token pair's four bias words a copy; pairs past the bias rows' stride are zero (never stored).
                unsigned char* bs = q8_int8_tma_shared + T::kBiasOffset + stage * T::kBiasBytes;
                for (int c = lane; c < T::kGroups * (T::BT / 2); c += 32) {
                    const int g = c / (T::BT / 2), q = c % (T::BT / 2);
                    const bool valid = token_begin + 2 * q < x.exp_stride;
                    const std::int32_t* src =
                        x.hi_bias + (static_cast<std::int64_t>(kt * T::kGroups + g) * x.exp_stride + token_begin) * 2 + q * 4;
                    cp_async_zfill<16, Cache::cg>(bs + c * 16, valid ? src : x.hi_bias, valid ? 16 : 0);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(full + stage)) : "memory");
            }
            asm volatile("cp.async.wait_all;\n" ::: "memory");
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(T::kConsumerRegs) : "memory");

    const int tid = static_cast<int>(threadIdx.x) - T::kProducerThreads, warp = tid >> 5, lane = tid & 31;
    const int warp_token = warp / T::kWarpsRows, warp_row = warp % T::kWarpsRows;
    const int gid = lane >> 2, lid = lane & 3;
    // ldmatrix addressing: A (16 tokens x 32 bytes) as x4, B (8 rows x 32 bytes) as the halves of an x4.
    const int a_row_offset = (lane & 7) + (((lane >> 3) & 1) << 3), a_column_byte = (lane >> 4) * 16;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int token_end = token_offset + count;

    float acc[T::kMmaTokens][T::kMmaRows][4] = {};
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt % T::kStages;
        cta_mbarrier_wait(full + stage, (kt / T::kStages) & 1U);
        const unsigned char* act = q8_int8_tma_shared + stage * T::kStageBytes;
        const unsigned char* wgt = act + T::kActBytes;
        const __half* scl        = reinterpret_cast<const __half*>(q8_int8_tma_shared + T::kScaleOffset + stage * T::kScaleBytes);
        const unsigned char* bs  = q8_int8_tma_shared + T::kBiasOffset + stage * T::kBiasBytes;

        unsigned a[2][T::kMmaTokens][4];
        const auto load_a = [&](int group, unsigned (&f)[T::kMmaTokens][4]) {
#pragma unroll
            for (int mt = 0; mt < T::kMmaTokens; ++mt) {
                const int row = warp_token * T::kWarpTokens + mt * 16 + a_row_offset;
                ldmatrix_x4(f[mt][0], f[mt][1], f[mt][2], f[mt][3],
                            smem_addr(act + q8_int8_tma_swizzled(row, group * 32 + a_column_byte)));
            }
        };
        load_a(0, a[0]);
#pragma unroll
        for (int group = 0; group < T::kGroups; ++group) {
            // This lane's tokens' bias words of the group: token warp_token * kWarpTokens + mt * 16 + 8 h + gid.
            std::uint32_t bias[T::kMmaTokens][2];
#pragma unroll
            for (int mt = 0; mt < T::kMmaTokens; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int pair = warp_token * (T::kWarpTokens / 2) + mt * 8 + h * 4 + (gid >> 1);
                    bias[mt][h]    = *reinterpret_cast<const std::uint32_t*>(bs + (group * (T::BT / 2) + pair) * 16 + (gid & 1) * 4);
                }
            }
            if (group + 1 < T::kGroups) { load_a(group + 1, a[(group + 1) & 1]); }
            const unsigned(&af)[T::kMmaTokens][4] = a[group & 1];

            unsigned b[T::kMmaRows][2];
#pragma unroll
            for (int mr = 0; mr < T::kMmaRows; mr += 2) {
                const int row = warp_row * T::kWarpRows + (mr + (lane >> 4)) * 8 + (lane & 7);
                ldmatrix_x4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1],
                            smem_addr(wgt + q8_int8_tma_swizzled(row, group * 32 + b_column_byte)));
            }
            const auto load_rs = [&](int mr, float (&rs)[2]) {
                const int r0 = warp_row * T::kWarpRows + mr * 8 + 2 * lid;
                rs[0] = __half2float(scl[r0 * T::kGroups + group]);
                rs[1] = __half2float(scl[(r0 + 1) * T::kGroups + group]);
            };
            const auto mma_rows = [&](int mr, int (&p)[T::kMmaTokens][4]) {
#pragma unroll
                for (int mt = 0; mt < T::kMmaTokens; ++mt) {
                    q8_dual_mma_s8s8(p[mt][0], p[mt][1], p[mt][2], p[mt][3], af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                     b[mr][0], b[mr][1], make_uint4(bias[mt][0], bias[mt][0], bias[mt][1], bias[mt][1]));
                }
            };
            // (B + P u) - B (exact) times s_g into the chain; element e is token 8 (e >> 1) + gid, row 2 lid + (e & 1).
            const auto chain = [&](int mr, const int (&p)[T::kMmaTokens][4], const float (&rs)[2]) {
#pragma unroll
                for (int mt = 0; mt < T::kMmaTokens; ++mt) {
                    const float b0 = __int_as_float(static_cast<int>(bias[mt][0]));
                    const float b1 = __int_as_float(static_cast<int>(bias[mt][1]));
                    acc[mt][mr][0] = fmaf(__int_as_float(p[mt][0]) - b0, rs[0], acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf(__int_as_float(p[mt][1]) - b0, rs[1], acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf(__int_as_float(p[mt][2]) - b1, rs[0], acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf(__int_as_float(p[mt][3]) - b1, rs[1], acc[mt][mr][3]);
                }
            };
            // Row octet mr's MMAs, then octet mr - 1's chain (two sums buffers).
            int p[2][T::kMmaTokens][4];
            float rs[2][2];
            load_rs(0, rs[0]);
            mma_rows(0, p[0]);
#pragma unroll
            for (int mr = 1; mr < T::kMmaRows; ++mr) {
                load_rs(mr, rs[mr & 1]);
                mma_rows(mr, p[mr & 1]);
                chain(mr - 1, p[(mr - 1) & 1], rs[(mr - 1) & 1]);
            }
            if (group == T::kGroups - 1) {
                // Every shared read of the stage has fed an MMA: release it before the last chain.
                fence_reads_before_async_refill();
                __syncwarp();
                if (lane == 0) { cta_mbarrier_arrive(empty + stage); }
            }
            chain(T::kMmaRows - 1, p[(T::kMmaRows - 1) & 1], rs[(T::kMmaRows - 1) & 1]);
        }
    }

    constexpr float kUnshift = static_cast<float>(1 << kQ8DualInt8Shift);
    constexpr bool kTileEpilogue = requires {
        epilogue.template finish_tma_tile<T, Full>(output, acc, static_cast<unsigned char*>(nullptr), 0, 0, 0, 0, 0, 0, 0, 0);
    };
    if constexpr (kTileEpilogue || requires { epilogue.template finish_tma<T, Full>(output, acc, 0, 0, 0, 0, 0); }) {
        // A warp-tile or CTA-tile epilogue: every output unshifted (NaN for a non-finite token), then the epilogue over
        // the warp's kWarpTokens x kWarpRows tile, element e of acc[mt][mr] being token mt * 16 + 8 (e >> 1) + gid and
        // row mr * 8 + 2 lid + (e & 1) of it (a CTA-tile epilogue: with the stages as its scratch once every consumer
        // is done with them; the producer warp's loads all landed on the full barriers the consumers waited on).
#pragma unroll
        for (int mt = 0; mt < T::kMmaTokens; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t   = token_begin + warp_token * T::kWarpTokens + mt * 16 + gid + 8 * h;
                const bool bad = (Full || t < token_end) && x.bad[t] != 0;
#pragma unroll
                for (int mr = 0; mr < T::kMmaRows; ++mr) {
                    acc[mt][mr][2 * h]     = bad ? __int_as_float(0x7FC00000) : acc[mt][mr][2 * h] * kUnshift;
                    acc[mt][mr][2 * h + 1] = bad ? __int_as_float(0x7FC00000) : acc[mt][mr][2 * h + 1] * kUnshift;
                }
            }
        }
        if constexpr (kTileEpilogue) {
            asm volatile("bar.sync 1, %0;\n" : : "n"(T::kConsumerThreads) : "memory");
            epilogue.template finish_tma_tile<T, Full>(output, acc, q8_int8_tma_shared, row_begin, token_begin, token_end,
                                                       warp_row, warp_token, gid, lid, tid);
        } else {
            epilogue.template finish_tma<T, Full>(output, acc, row_begin + warp_row * T::kWarpRows,
                                                  token_begin + warp_token * T::kWarpTokens, token_end, gid, lid);
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < T::kMmaTokens; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = token_begin + warp_token * T::kWarpTokens + mt * 16 + gid + 8 * h;
                if (Full || t < token_end) {
                    const bool bad = x.bad[t] != 0;
#pragma unroll
                    for (int mr = 0; mr < T::kMmaRows; ++mr) {
                        // Rows row and row + 1 of token t, in q8_dual_int8_finish's order (the unshift, NaN for a
                        // non-finite token, the epilogue); one paired store where the output offers it.
                        const int row  = row_begin + warp_row * T::kWarpRows + mr * 8 + 2 * lid;
                        const float v0 = epilogue.apply(row, t, bad ? __int_as_float(0x7FC00000) : acc[mt][mr][2 * h] * kUnshift);
                        const float v1 = epilogue.apply(row + 1, t, bad ? __int_as_float(0x7FC00000) : acc[mt][mr][2 * h + 1] * kUnshift);
                        if constexpr (requires { output.store_row_pair(row, t, v0, v1); }) {
                            output.store_row_pair(row, t, v0, v1);
                        } else {
                            output.store(row, t, v0);
                            output.store(row + 1, t, v1);
                        }
                    }
                }
            }
        }
    }
}

// Tokens [offset, offset + count) of the call on tile T: x is the call's encoded one-limb activations (all w.tokens
// tokens); a pointwise epilogue into any linear output.
template <class T, class Output, class Epilogue>
void launch_q8_int8_tma(const Q8LinearOperands& w, const Q8DualInt8X& x, Output output, Epilogue epilogue, int offset,
                        int count, cudaStream_t stream) {
    if (!q8_int8_tma_admits(w.rows, w.padded_k)) {
        throw std::invalid_argument("q8 int8 TMA: rows and K must be multiples of 128");
    }
    Q8DualInt8TmaDescriptors descriptors{};
    descriptors.weight = fp8_tma_map(w.codes, w.rows, w.padded_k, T::BR, T::BK);
    descriptors.hi     = fp8_tma_map(reinterpret_cast<const std::uint8_t*>(x.hi), w.tokens, w.padded_k, T::BT, T::BK);
    const int blocks   = w.rows / T::BR * div_up(count, T::BT);
    const auto launch_slices = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = q8_int8_tma_kernel<T, Full, InPlace, Output, Epilogue>;
            kernel<<<blocks, T::kThreads, reserve_dynamic_shared<kernel, T::kSharedBytes>(), stream>>>(
                parameter, w, x, output, epilogue, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % T::BT == 0) {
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

} // namespace infernix::ops::detail
