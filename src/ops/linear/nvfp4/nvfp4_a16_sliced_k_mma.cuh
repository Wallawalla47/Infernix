#pragma once

// NVFP4 codes multiplied by their raw E4M3 G16 scales are exactly representable
// in BF16. The global weight divisor is applied to the complete FP32 reduction.
// Activations remain the represented public BF16 inputs.

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_shared.cuh"
#include "ops/lora/lora_device.cuh"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_a16_sliced_k_mma_kernel(
    Nvfp4A16Operands operands, Output output, Epilogue epilogue, RowPolicy row_policy,
    int token_offset) {
    const auto* __restrict__ x             = operands.x;
    const auto* __restrict__ weight_codes  = operands.codes;
    const auto* __restrict__ weight_scales = operands.scales;
    int block_x = static_cast<int>(blockIdx.x);
    if constexpr (kNvfp4Banked<RowPolicy>) {
        const int blocks = operands.rows / Schedule::kBlockRows, bank = block_x / blocks;
        block_x -= bank * blocks;
        weight_codes   = row_policy.codes[bank];
        weight_scales  = row_policy.scales[bank];
        operands.alpha = row_policy.alpha[bank];
        output.data += static_cast<std::int64_t>(bank) * operands.tokens * output.rows;
    }
    const int kHidden                      = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    constexpr int ActiveTokens =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    constexpr bool MaskedColumns = !Schedule::kExactTokens;
    constexpr int kTileK         = Schedule::kTileKPerWarp;
    constexpr int kWarps         = Schedule::kKWarps;
    constexpr int kBlockRows     = Schedule::kBlockRows;
    constexpr int kBlockK        = Schedule::kBlockK;
    const int kGroups            = kHidden / kBlockK;
    constexpr int kBlockTokens   = Schedule::kBlockTokens;
    constexpr int kTokenMmas     = kBlockTokens / 8;
    constexpr int kRowTiles      = Schedule::kRowTiles;
    constexpr int kWeightStages  = Schedule::kWeightStages;
    constexpr bool kSplitCopies  = kWeightStages > Schedule::kStages; // half of the warps copies the weights, half the activations
    // launch_nvfp4_a16_sliced_k_mma takes the one-row tile for an adapter.
    static_assert(kRowTiles == 1 || (!RowPolicy::kPaired && !kLoraEpilogue<Epilogue>));
    static_assert(ActiveTokens >= 1 && ActiveTokens <= kBlockTokens);
    static_assert((kWarps & 1) == 0);

    union SharedStorage {
        struct {
            std::uint8_t codes[kWeightStages][kBlockRows][kBlockK / 2];
            std::uint8_t scales[kWeightStages][kBlockRows][kBlockK / 16];
            __nv_bfloat16 activations[Schedule::kStages][kWarps][kBlockTokens * kTileK];
        } staging;

        float partial[kWarps * kRowTiles * kTokenMmas * 32 * 4];
    };

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    auto& shared =
        *reinterpret_cast<SharedStorage*>(nvfp4_shared_storage<Schedule::kSharedBytes>());
    auto& code_shared  = shared.staging.codes;
    auto& scale_shared = shared.staging.scales;
    auto& x_shared     = shared.staging.activations;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = block_x * (kBlockRows / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * ActiveTokens;
    const int live_columns =
        MaskedColumns ? min(ActiveTokens, operands.tokens - token_begin) : ActiveTokens;

    constexpr int kWeightThreads = kSplitCopies ? Schedule::kThreads / 2 : Schedule::kThreads;
    const bool copies_weights    = !kSplitCopies || tid < kWeightThreads;
    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr auto kActivationCache = Schedule::kActivationCache;
        constexpr bool kPadded     = Schedule::kActivationStage == Nvfp4ActivationStage::PaddedZero;
        constexpr int kStageTokens = kPadded ? kBlockTokens : ActiveTokens;
        constexpr int kItems       = kStageTokens * (kTileK / 8);
        const auto copy            = [&](int slice, int token, int k8) {
            auto* destination =
                &x_shared[stage][slice][token * kTileK + nvfp4_a16_shared_col_64(token, k8 * 8)];
            if constexpr (!MaskedColumns && (!kPadded || ActiveTokens == kBlockTokens)) {
                cp_async<16, kActivationCache>(
                    destination, x + static_cast<std::int64_t>(token_begin + token) * kHidden +
                                     group_k0 + slice * kTileK + k8 * 8);
            } else {
                const int source_token = token < live_columns ? token : 0;
                cp_async_zfill<16, kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(token_begin + source_token) * kHidden + group_k0 +
                        slice * kTileK + k8 * 8,
                    token < live_columns ? 16 : 0);
            }
        };
        if constexpr (kSplitCopies) { // every K slice, a warp's lanes on four tokens' 128 bytes
            for (int item = tid - kWeightThreads; item < kWarps * kItems; item += Schedule::kThreads - kWeightThreads) {
                const int slice = item / kItems, rest = item - slice * kItems, token = rest / (kTileK / 8);
                copy(slice, token, rest - token * (kTileK / 8));
            }
        } else {
            for (int item = lane; item < kItems; item += 32) {
                const int token = item / (kTileK / 8);
                copy(warp, token, item - token * (kTileK / 8));
            }
        }
    };

    constexpr int kCodeChunks  = kBlockK / 32;
    constexpr int kCodeSwizzle = kCodeChunks < 8 ? kCodeChunks - 1 : 7;
    const std::uint64_t policy = l2_weight_policy(operands.streamed);
    const auto stage_codes     = [&](int stage, int group_k0) {
        if constexpr (kRowTiles > 1 || kSplitCopies) { // rows and their chunks over all of a warp's lanes
            constexpr int kRows    = kSplitCopies ? kBlockRows : Schedule::kRowsPerLoaderWarp;
            constexpr int kThreads = kSplitCopies ? kWeightThreads : 32;
            const int thread       = kSplitCopies ? tid : lane;
            const auto row_at      = [&](int ri) { return kSplitCopies ? ri : warp * Schedule::kRowsPerLoaderWarp + ri; };
            for (int item = thread; item < kRows * kCodeChunks; item += kThreads) {
                const int row = row_at(item / kCodeChunks), chunk = item % kCodeChunks;
                cp_async_hint<16, Schedule::kWeightCache>(
                    &code_shared[stage][row][(chunk ^ (row & kCodeSwizzle)) * 16],
                    weight_codes + static_cast<std::int64_t>(row_policy.weight_row(row0, row, operands.rows)) * (kHidden / 2) +
                        group_k0 / 2 + chunk * 16, policy);
            }
            for (int item = thread; item < kRows * (kBlockK / 64); item += kThreads) {
                const int row = row_at(item / (kBlockK / 64)), tile = item % (kBlockK / 64);
                cp_async_hint<4>(&scale_shared[stage][row][tile * 4],
                                 weight_scales + nvfp4_scale_byte_offset(row_policy.weight_row(row0, row, operands.rows),
                                                                         group_k0 / 16 + tile * 4, kHidden), policy);
            }
        } else {
#pragma unroll
            for (int ri = 0; ri < Schedule::kRowsPerLoaderWarp; ++ri) {
                const int row    = warp * Schedule::kRowsPerLoaderWarp + ri;
                const int parent = row_policy.weight_row(row0, row, operands.rows);
                for (int chunk = lane; chunk < kCodeChunks; chunk += 32) {
                    cp_async_hint<16, Schedule::kWeightCache>(
                        &code_shared[stage][row][(chunk ^ (row & kCodeSwizzle)) * 16],
                        weight_codes + static_cast<std::int64_t>(parent) * (kHidden / 2) +
                            group_k0 / 2 + chunk * 16, policy);
                }
                for (int tile = lane; tile < kBlockK / 64; tile += 32) {
                    cp_async_hint<4>(&scale_shared[stage][row][tile * 4],
                                weight_scales +
                                    nvfp4_scale_byte_offset(parent, group_k0 / 16 + tile * 4, kHidden), policy);
                }
            }
        }
    };

    const int b_row                   = lane & 7;
    const int b_k_offset              = ((lane >> 3) & 1) << 3;
    const int warp_k0                 = warp * kTileK;
    float tiles[kRowTiles][kTokenMmas][4] = {};
    auto& accumulators                    = tiles[0];
    // The first stages' weights, which no kernel writes, are on their way before the wait for the activations.
    if (copies_weights) {
#pragma unroll
        for (int stage = 0; stage < kWeightStages; ++stage) {
            if (stage < kGroups) {
                stage_codes(stage, stage * kBlockK);
                cp_commit();
            }
        }
    }
    pdl::enter_streaming();
    if constexpr (kLoraEpilogue<Epilogue>) {
        if (warp == 0) {
            int rows16[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) { rows16[i] = row_policy.weight_row(row0, i, operands.rows); }
            lora_prefetch_warp(epilogue.lora, rows16, token_begin, live_columns);
        }
    }

    // A thread's copies complete in the order of their groups: with kStages - 1 of them open, the first stage's activations
    // are there, and so is what was copied before them; with split copies, each half waits for its own.
    if (!kSplitCopies || !copies_weights) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            if (stage < kGroups) {
                stage_activation(stage, stage * kBlockK);
                cp_commit();
            }
        }
    }
    const auto await_copies = [&]<int Stages>(int group_index) {
        if (group_index + Stages - 1 < kGroups)
            cp_wait<Stages - 1>();
        else
            cp_wait<0>();
    };
#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage        = group_index % Schedule::kStages;
        const int weight_stage = group_index % kWeightStages;
        if (kSplitCopies && copies_weights)
            await_copies.template operator()<kWeightStages>(group_index);
        else
            await_copies.template operator()<Schedule::kStages>(group_index);
        __syncthreads();
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            const int code_col   = k_step * 16 + lid * 2;
            const auto load_pair = [&](int row, int col) {
                const int byte   = (warp_k0 + col) / 2;
                const int offset = ((byte / 16) ^ (row & kCodeSwizzle)) * 16 + (byte & 15);
                return nvfp4_scaled_pair_bf16(code_shared[weight_stage][row][offset],
                                              scale_shared[weight_stage][row][(warp_k0 + col) / 16]);
            };
            unsigned b[kTokenMmas][2];
            if constexpr (kRowTiles > 1) { // the activations' fragments once for every row tile
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int row = token_mma * 8 + b_row;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&x_shared[stage][warp][row * kTileK + nvfp4_a16_shared_col_64(row, k_step * 16 + b_k_offset)]));
                }
#pragma unroll
                for (int tile = 0; tile < kRowTiles; ++tile) {
                    const int at      = tile * 16 + gid;
                    const unsigned a0 = load_pair(at, code_col), a1 = load_pair(at + 8, code_col);
                    const unsigned a2 = load_pair(at, code_col + 8), a3 = load_pair(at + 8, code_col + 8);
#pragma unroll
                    for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                        float* sum = tiles[tile][token_mma];
                        mma_bf16(sum[0], sum[1], sum[2], sum[3], a0, a1, a2, a3, b[token_mma][0], b[token_mma][1]);
                    }
                }
                continue;
            }
            const unsigned a0 = load_pair(gid, code_col);
            const unsigned a1 = load_pair(gid + 8, code_col);
            const unsigned a2 = load_pair(gid, code_col + 8);
            const unsigned a3 = load_pair(gid + 8, code_col + 8);
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                unsigned& b0 = b[token_mma][0];
                unsigned& b1 = b[token_mma][1];
                const int row = token_mma * 8 + b_row;
                ldmatrix_x2(
                    b0, b1,
                    smem_addr(
                        &x_shared[stage][warp][row * kTileK + nvfp4_a16_shared_col_64(
                                                                  row, k_step * 16 + b_k_offset)]));
                mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                         accumulators[token_mma][2], accumulators[token_mma][3], a0, a1, a2, a3, b0,
                         b1);
            }
        }

        __syncthreads();
        if constexpr (kSplitCopies) {
            if (copies_weights) {
                if (group_index + kWeightStages < kGroups) {
                    stage_codes(weight_stage, (group_index + kWeightStages) * kBlockK);
                    cp_commit();
                }
            } else if (group_index + Schedule::kStages < kGroups) {
                stage_activation(stage, (group_index + Schedule::kStages) * kBlockK);
                cp_commit();
            }
        } else {
            const int next = group_index + Schedule::kStages;
            if (next < kGroups) {
                stage_codes(stage, next * kBlockK);
                stage_activation(stage, next * kBlockK);
                cp_commit();
            }
        }
    }
    pdl::trigger_dependents(); // the weights are read: what is left takes no memory's rate

    __syncthreads();
    auto* partial = shared.partial;
    if constexpr (kRowTiles > 1) {
        // The one-tile reduction below, for each row tile.
        const auto slot = [&](int w, int tile, int token_mma) {
            return partial + (((w * kRowTiles + tile) * kTokenMmas + token_mma) * 32 + lane) * 4;
        };
        const auto each = [&](auto&& body) {
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) { body(tile, token_mma, tiles[tile][token_mma]); }
            }
        };
        const auto keep = [&](int tile, int token_mma, const float* sum) {
            store_vec(slot(warp, tile, token_mma), make_float4(sum[0], sum[1], sum[2], sum[3]));
        };
        const auto take = [&](int w, int tile, int token_mma, float* sum) {
            const float4 other = load_vec<float4>(slot(w, tile, token_mma));
            sum[0] += other.x;
            sum[1] += other.y;
            sum[2] += other.z;
            sum[3] += other.w;
        };
        if ((warp & 1) != 0) { each(keep); }
        __syncthreads();
        if ((warp & 1) == 0) {
            each([&](int tile, int token_mma, float* sum) {
                take(warp + 1, tile, token_mma, sum);
                if (warp != 0) { keep(tile, token_mma, sum); }
            });
        }
        __syncthreads();
        if (warp != 0) { return; }
        const auto destination = linear_output_tile<kBlockRows>(output, row0);
        each([&](int tile, int token_mma, float* sum) {
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) { take(split, tile, token_mma, sum); }
            const int column = token_mma * 8 + 2 * lid;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (column + (e & 1) >= live_columns) { continue; }
                const int row   = row_policy.weight_row(row0, tile * 16 + gid + (e >> 1) * 8, operands.rows);
                const int token = token_begin + column + (e & 1);
                destination.store(row, token, epilogue.apply(row, token, sum[e] * operands.alpha));
            }
        });
        return;
    }
    if ((warp & 1) != 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                      make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                  accumulators[token_mma][2], accumulators[token_mma][3]));
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const float4 partner =
                load_vec<float4>(partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
            accumulators[token_mma][0] += partner.x;
            accumulators[token_mma][1] += partner.y;
            accumulators[token_mma][2] += partner.z;
            accumulators[token_mma][3] += partner.w;
            if (warp != 0) {
                store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                          make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                      accumulators[token_mma][2], accumulators[token_mma][3]));
            }
        }
    }
    __syncthreads();

    if constexpr (kLoraEpilogue<Epilogue>) {
        if (warp == 0) {
            // The reduced sums; gate and up are scaled (one rounded multiply, the SwiGLU's own product) and take the
            // term before the SwiGLU, a single value takes it on the epilogue's result of the kernel's own
            // sum * alpha (the residual's add may fuse the product).
            const auto destination = linear_output_tile<kBlockRows / (RowPolicy::kPaired ? 2 : 1)>(output, row0);
            const float alpha      = operands.alpha;
            float values[1][kTokenMmas][4];
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                         accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value =
                        load_vec<float4>(partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                values[0][token_mma][0] = sum.x;
                values[0][token_mma][1] = sum.y;
                values[0][token_mma][2] = sum.z;
                values[0][token_mma][3] = sum.w;
            }
            const auto row_of   = [&](int, int i) { return row_policy.weight_row(row0, i, operands.rows); };
            const auto token_of = [&](int mn, int j) {
                return mn * 8 + j < live_columns ? token_begin + mn * 8 + j : -1;
            };
            if constexpr (RowPolicy::kPaired) {
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
#pragma unroll
                    for (int e = 0; e < 4; ++e) values[0][token_mma][e] = __fmul_rn(values[0][token_mma][e], alpha);
                lora_add_rows_tile<1, kTokenMmas>(epilogue.lora, values, row_of, token_of);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const float* v        = values[0][token_mma];
                    const int local_token = token_mma * 8 + 2 * lid;
                    const int token0      = token_begin + local_token;
                    const int row_a       = row_policy.weight_row(row0, gid, operands.rows);
                    if (local_token < live_columns) epilogue.apply_pair(destination, row_a, token0, v[0], v[2]);
                    if (local_token + 1 < live_columns)
                        epilogue.apply_pair(destination, row_a, token0 + 1, v[1], v[3]);
                }
            } else {
                lora_finish_rows_tile<1, kTokenMmas>(epilogue, values, row_of, token_of,
                                                     [&](int, int, float v) { return v * alpha; });
                lora_store_rows_tile<1, kTokenMmas>(destination, values, row_of, token_of);
            }
        }
        return;
    }
    if (warp == 0) {
        const auto destination =
            linear_output_tile<kBlockRows / (RowPolicy::kPaired ? 2 : 1)>(output, row0);
        const float top_scale = operands.alpha, bottom_scale = operands.alpha;

#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value =
                    load_vec<float4>(partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int local_token = token_mma * 8 + 2 * lid;
            const int token0      = token_begin + local_token;
            const int row_a       = row_policy.weight_row(row0, gid, operands.rows);
            const int row_b       = row_policy.weight_row(row0, gid + 8, operands.rows);
            if constexpr (RowPolicy::kPaired) {
                if (local_token < live_columns)
                    epilogue.apply_pair(destination, row_a, token0, sum.x * top_scale,
                                        sum.z * bottom_scale);
                if (local_token + 1 < live_columns)
                    epilogue.apply_pair(destination, row_a, token0 + 1, sum.y * top_scale,
                                        sum.w * bottom_scale);
            } else {
                if (local_token < live_columns) {
                    destination.store(row_a, token0,
                                      epilogue.apply(row_a, token0, sum.x * top_scale));
                    destination.store(row_b, token0,
                                      epilogue.apply(row_b, token0, sum.z * bottom_scale));
                }
                if (local_token + 1 < live_columns) {
                    destination.store(row_a, token0 + 1,
                                      epilogue.apply(row_a, token0 + 1, sum.y * top_scale));
                    destination.store(row_b, token0 + 1,
                                      epilogue.apply(row_b, token0 + 1, sum.w * bottom_scale));
                }
            }
        }
    }
}

} // namespace infernix::ops::detail
