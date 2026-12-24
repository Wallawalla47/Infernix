#pragma once

// Q8G32 RowSplit K-split MMA contraction.
//
// Geometry and scheduling are compile-time values; columns may be exact or capacity-bounded.
// K-split warps
// cooperatively own one or two 16-row output tiles; each warp evaluates a disjoint 64-wide K slice,
// then the CTA reduces FP32 partials in shared memory. Output owns physical row/token addressing;
// an optional caller epilogue may instead consume the FP32 tile. Two row tiles share the staged
// activation and its B fragments and serve identity rows with the plain tile store only.

#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q8/q8_schedule.cuh"
#include "ops/linear/q8/q8_operands.h"
#include "ops/linear/q8/q8_shared.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/lora/lora_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace infernix::ops::detail {

// Whether Epilogue consumes fully reduced FP32 rows. A decltype partial specialization rather
// than a requires expression: cicc crashes on a requires expression naming a dependent array
// reference (Linux CUDA 13.2 and 13.3 on std::declval, 13.4 on a requires parameter list).
template <class Epilogue, class Output, int Columns, class = void>
struct Q8SlicedKRowEpilogue : std::false_type {};

template <class Epilogue, class Output, int Columns>
struct Q8SlicedKRowEpilogue<
    Epilogue, Output, Columns,
    std::void_t<decltype(std::declval<Epilogue&>().apply_row(
        std::declval<Output&>(), 0, 0, std::declval<const float (&)[Columns]>(), 0))>>
    : std::true_type {};

// A fragment epilogue that reads operands of its own (a fused finish): its Prefetched values for the reducing warp's
// fragment load right after the producer wait (prefetch(row, column, rows, columns), the fragment's top row and first
// column), so their latency hides behind the K loop; store_fragment receives them. One fragment a CTA only.
template <class Epilogue, class = void>
struct Q8SlicedKPrefetch : std::false_type {
    using type = char;
};

template <class Epilogue>
struct Q8SlicedKPrefetch<Epilogue, std::void_t<typename Epilogue::Prefetched>> : std::true_type {
    using type = typename Epilogue::Prefetched;
};

// An epilogue whose dependents may start as soon as the grid is resident (a TriggersEarly type): for a successor that fetches weights of its own
// into the SMs this grid leaves free, where the grid's are in L2 or on their way.
template <class Epilogue, class = void>
struct Q8SlicedKEarlyTrigger : std::false_type {};

template <class Epilogue>
struct Q8SlicedKEarlyTrigger<Epilogue, std::void_t<typename Epilogue::TriggersEarly>> : std::true_type {};

struct Q8SlicedKIdentityRows {
    static constexpr int kOutputRowsPerCta = 16;

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + local_row;
    }
};

__device__ __forceinline__ int q8_sliced_k_swizzle_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

union Q8Bf16PairBits {
    __nv_bfloat162 pair;
    unsigned bits;
};

__device__ __forceinline__ unsigned q8_bf16_pair_from_s8(unsigned values) {
    Q8Bf16PairBits biased;
    biased.bits          = __byte_perm(values, 0x43004300u, 0x7150) & 0xff7fff7fu;
    const unsigned signs = (values & 0x80u) | ((values & 0x8000u) << 8);
    Q8Bf16PairBits bias;
    bias.bits = 0x43004300u | signs;
    Q8Bf16PairBits result;
    result.pair = __hsub2_rn(biased.pair, bias.pair);
    return result.bits;
}

// The contraction owns the shared layout; tiled launchers use the same type for opt-in capacity.
template <class Schedule>
union alignas(16) Q8SlicedKSharedStorage {
    struct {
        std::uint8_t codes[Schedule::kBlockRows][Schedule::kBlockK];
        __nv_bfloat16 activations[Schedule::kKWarps][Schedule::kBlockTokens * Schedule::kWarpK];
        std::uint8_t scales[Schedule::kBlockRows][Schedule::kScaleAccess == Q8ScaleAccess::Shared
                                                      ? Schedule::kScaleBytesPerRow
                                                      : 1];
    } staging[Schedule::kStages];

    float partial[Schedule::kKWarps * Schedule::kChains * Schedule::kRowTiles * (Schedule::kBlockTokens / 8) * 32 * 4];
};

struct Q8IdentityColumns {
    __device__ __forceinline__ int operator()(int column) const { return column; }
};

template <class Schedule, bool FullWeights, class Output, class Epilogue,
          class RowPolicy = Q8SlicedKIdentityRows, class ColumnPolicy = Q8IdentityColumns>
__device__ __forceinline__ void q8_a16_sliced_k_mma(Q8LinearOperands operands, Output output,
                                                    Epilogue epilogue, RowPolicy row_policy = {},
                                                    int token_begin            = 0,
                                                    ColumnPolicy column_policy = {}) {
    // Every kernel built on this streams its weights through the K loop. It issues its first blocks' weight copies
    // (codes and scales, immutable; row policies are arithmetic) before it waits for the producer (a no-op unless
    // the launch is a programmatic dependent), so their DRAM latency overlaps the producer's tail, then reads x and
    // anything else after the wait; dependents may launch once the loop is done. Waiting first cost Qwen4-35B Dense8
    // C=1 decode 3 % (2026-12-10).
    constexpr int ActiveCols        = Schedule::kTokenCapacity;
    const auto* __restrict__ x      = operands.x;
    const auto* __restrict__ codes  = operands.codes;
    const auto* __restrict__ scales = operands.scales;
    const int columns               = Schedule::kExactTokens ? ActiveCols : operands.tokens;
    const int column_offset =
        Schedule::kExactTokens ? 0 : token_begin + static_cast<int>(blockIdx.y) * ActiveCols;
    const int live_columns =
        Schedule::kExactTokens ? ActiveCols : min(ActiveCols, columns - column_offset);
    const int kHidden             = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.k;
    const int padded_k            = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.padded_k;
    constexpr int kTileK          = Schedule::kWarpK;
    constexpr int kWarps          = Schedule::kKWarps;
    constexpr int kMmaRows        = Schedule::kBlockRows;
    constexpr int kRowsPerCta     = Schedule::kBlockRows;
    constexpr int kGroupK         = Schedule::kBlockK;
    const int kGroups             = (kHidden + kGroupK - 1) / kGroupK;
    constexpr int kTileCols       = Schedule::kBlockTokens;
    constexpr bool kRuntimeActive = Schedule::kActivationStage == Q8ActivationStage::RuntimeActive;
    static_assert(ActiveCols >= 1 && ActiveCols <= kTileCols);
    static_assert(RowPolicy::kOutputRowsPerCta <= kRowsPerCta);
    constexpr int kNt        = kTileCols / 8;
    constexpr unsigned kMask = 0xffffffffu;
    constexpr int kRowTiles  = Schedule::kRowTiles;
    constexpr bool kFragmentEpilogue = requires {
        epilogue.store_fragment(output, 0, 0, float4{}, operands.rows, 0);
    };
    constexpr bool kRowEpilogue = Q8SlicedKRowEpilogue<Epilogue, Output, ActiveCols>::value;
    static_assert(kRowTiles == 1 || (std::is_same_v<RowPolicy, Q8SlicedKIdentityRows> &&
                                     !kFragmentEpilogue && !kRowEpilogue),
                  "two row tiles serve identity rows with the plain tile store only");
    constexpr int kCtaRows = kRowTiles == 1 ? RowPolicy::kOutputRowsPerCta : kRowsPerCta;

    using SharedStorage = Q8SlicedKSharedStorage<Schedule>;

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    auto& shared   = *reinterpret_cast<SharedStorage*>(q8_shared_storage<sizeof(SharedStorage)>());
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int k_split = warp;

    const int cta_row0 = static_cast<int>(blockIdx.x) * kCtaRows;
    // --lora: warp 0 computes its tile's terms (lora_rows_tile_terms) once the first blocks' copies are in flight, its
    // reads of B (prefetched into L2 before the wait) and U beside theirs, and adds them in the epilogue; U is complete
    // (after the wait). Rows past the parent (a partial last tile) read the last row's operands and are not stored.
    [[maybe_unused]] const int last_row = operands.rows - 1;
    [[maybe_unused]] const auto row_of  = [&](int mm, int i) { return min(cta_row0 + mm * 16 + i, last_row); };
    [[maybe_unused]] const auto token_of = [&](int mn, int j) {
        const int col = mn * 8 + j;
        return col < live_columns ? column_offset + col : -1;
    };
    [[maybe_unused]] std::conditional_t<kLoraEpilogue<Epilogue>, LoraRowsTileTerms<kRowTiles, kNt>, char> lora_terms;
    constexpr bool kPrefetchEpilogue = Q8SlicedKPrefetch<Epilogue>::value;
    static_assert(!kPrefetchEpilogue || (kNt == 1 && kRowTiles == 1), "a prefetching epilogue serves one fragment a CTA");
    [[maybe_unused]] typename Q8SlicedKPrefetch<Epilogue>::type prefetched{};
    const auto prefetch_epilogue = [&] {
        if constexpr (kPrefetchEpilogue) {
            if (k_split == 0) {
                prefetched = epilogue.prefetch(cta_row0 + gid, column_offset + 2 * lid, operands.rows,
                                               column_offset + live_columns);
            }
        }
    };
    const auto compute_lora_terms = [&] {
        if constexpr (kLoraEpilogue<Epilogue>) {
            static_assert(!kFragmentEpilogue && !kRowEpilogue && std::is_same_v<RowPolicy, Q8SlicedKIdentityRows>,
                          "the adapter instance serves identity rows with the plain tile store");
            if (k_split == 0) { lora_rows_tile_terms<kRowTiles, kNt>(epilogue.lora, lora_terms, row_of, token_of); }
        }
    };
    // The wait, after the first blocks' weight copies are issued: the adapter instance first prefetches B's rows into
    // L2 (the adapted segments' rows; immutable), its producer being its lora_shrink (and so x's producer before it).
    const auto wait_producer = [&] {
        if constexpr (kLoraEpilogue<Epilogue>) {
            lora_prefetch_b_rows(epilogue.lora, kRowTiles * 16, [&](int i) { return min(cta_row0 + i, last_row); },
                                 tid, kWarps * 32);
        }
        if constexpr (Q8SlicedKEarlyTrigger<Epilogue>::value) { pdl::trigger_dependents(); }
        pdl::enter_streaming();
    };

    const auto stage_x = [&](int slot, int group_k0) {
        auto& b_shared              = shared.staging[slot].activations;
        constexpr bool kPaddedStage = Schedule::kActivationStage == Q8ActivationStage::PaddedZero;
        constexpr int kStageCols    = kPaddedStage ? kTileCols : ActiveCols;
        const int stage_columns     = kRuntimeActive ? live_columns : kStageCols;
        const int items_per_split   = stage_columns * (kTileK / 8);
        for (int item = lane; item < items_per_split; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8  = item - col * (kTileK / 8);
            auto* dst     = &b_shared[warp][col * kTileK + q8_sliced_k_swizzle_64(col, k8 * 8)];
            const int kk  = group_k0 + warp * kTileK + k8 * 8;
            if constexpr (FullWeights) {
                if constexpr (!Schedule::kExactTokens && !kRuntimeActive) {
                    const int source_col = col < live_columns ? col : 0;
                    cp_async_zfill<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                               kHidden +
                           kk],
                        col < live_columns ? 16 : 0);
                } else if constexpr (kRuntimeActive || !kPaddedStage || ActiveCols == kTileCols) {
                    cp_async<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + col)) * kHidden +
                           kk]);
                } else {
                    const int source_col = col < ActiveCols ? col : 0;
                    cp_async_zfill<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                               kHidden +
                           kk],
                        col < ActiveCols ? 16 : 0);
                }
            } else {
                const bool valid     = col < live_columns && kk < kHidden;
                const int source_col = valid ? col : 0;
                cp_async_zfill<16, Schedule::kActivationCache>(
                    dst,
                    &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                           kHidden +
                       (valid ? kk : 0)],
                    valid ? 16 : 0);
            }
        }
    };

    const auto stage_codes = [&](int slot, int group_k0) {
        auto& code_shared  = shared.staging[slot].codes;
        auto& scale_shared = shared.staging[slot].scales;
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row        = warp * Schedule::kRowsPerLoaderWarp + row_item;
            const int weight_row = row_policy.weight_row(cta_row0, row);
            for (int chunk = lane; chunk < kGroupK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                auto* dst                = &code_shared[row][swizzled_chunk * 16];
                if (FullWeights ||
                    (weight_row < operands.rows && group_k0 + chunk * 16 < padded_k)) {
                    cp_async<16, Schedule::kWeightCache>(
                        dst, codes + static_cast<std::int64_t>(weight_row) * padded_k + group_k0 +
                                 chunk * 16);
                } else
                    store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
        if constexpr (Schedule::kScaleAccess == Q8ScaleAccess::Shared) {
            constexpr int chunk_bytes = Schedule::kScaleBytesPerRow >= 16 ? 16 : 8;
            constexpr int chunks      = Schedule::kScaleBytesPerRow / chunk_bytes;
            for (int item = tid; item < kMmaRows * chunks; item += kWarps * 32) {
                const int row = item / chunks, chunk = item % chunks;
                const int weight_row = row_policy.weight_row(cta_row0, row);
                auto* dst            = &scale_shared[row][chunk * chunk_bytes];
                const int group      = group_k0 / 32 + chunk * (chunk_bytes / 2);
                if (FullWeights ||
                    (weight_row < operands.rows && group + chunk_bytes / 2 <= padded_k / 32 &&
                     (chunk_bytes == 8 || padded_k % 256 == 0))) {
                    const auto* src = scales +
                                      static_cast<std::int64_t>(weight_row) * (padded_k / 16) +
                                      group * 2;
                    if constexpr (chunk_bytes == 16)
                        cp_async<16, Schedule::kWeightCache>(dst, src);
                    else
                        cp_async<8, Cache::ca>(dst, src);
                } else {
#pragma unroll
                    for (int pair = 0; pair < chunk_bytes / 4; ++pair) {
                        unsigned value = 0;
                        if (weight_row < operands.rows && group + pair * 2 < padded_k / 32)
                            value = load_ldg<unsigned>(
                                scales + static_cast<std::int64_t>(weight_row) * (padded_k / 16) +
                                group * 2 + pair * 4);
                        *reinterpret_cast<unsigned*>(dst + pair * 4) = value;
                    }
                }
            }
        }
    };

    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_koff = k_split * kTileK;
    // DirectEarly: lanes 0-1 of each quad hold every K block's scale pair of their row (the Direct address), loaded before
    // the producer wait (the scales are immutable weights), so no block's scale load waits behind its barrier (the same
    // words, so the same bits).
    constexpr bool kEarlyScales = Schedule::kScaleAccess == Q8ScaleAccess::DirectEarly;
    constexpr int kEarlyBlocks  = kEarlyScales ? Schedule::kStaticK / kGroupK : 1;
    static_assert(!kEarlyScales || (Schedule::kStaticK > 0 && Schedule::kStages > 2 && kRowTiles == 1 &&
                                    Schedule::kStaticK % kGroupK == 0),
                  "early scales need a static K, the multi-block pipeline and one row tile");
    [[maybe_unused]] unsigned early_scale[kRowTiles][kEarlyBlocks];
    const auto load_early_scales = [&] {
        if constexpr (kEarlyScales) {
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int block = 0; block < kEarlyBlocks; ++block) {
                    unsigned word = 0;
                    if (lid < 2) {
                        const int group_k0 = block * kGroupK;
                        const int scale_row = row_policy.weight_row(cta_row0, tile * 16 + gid + lid * 8);
                        if (FullWeights || (scale_row < operands.rows && group_k0 + warp_koff < padded_k))
                            word = load_ldg<unsigned>(scales + static_cast<std::int64_t>(scale_row) * (padded_k / 16) +
                                                      (group_k0 + warp_koff) / 16);
                    }
                    early_scale[tile][block] = word;
                }
            }
        }
    };
    // Block b adds to sum b % kChains: warp w's sums are those of the slices w and w + kWarps of kSlices.
    constexpr int kChains = Schedule::kChains, kSlices = kWarps * kChains;
    static_assert(kChains == 1 || (Schedule::kStaticK > 0 && Schedule::kStaticK <= 6144 && Schedule::kStaticK % (kChains * kGroupK) == 0),
                  "several sums need every K block unrolled");
    float sums[kChains][kRowTiles][kNt][4];
#pragma unroll
    for (int chain = 0; chain < kChains; ++chain) {
#pragma unroll
        for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                sums[chain][tile][ni][0] = 0.0f;
                sums[chain][tile][ni][1] = 0.0f;
                sums[chain][tile][ni][2] = 0.0f;
                sums[chain][tile][ni][3] = 0.0f;
            }
        }
    }

    // One K block's MMAs and scale FMAs: block group_index, staged in `slot`. Every schedule's pipeline below runs the
    // blocks in K order through it, so the staging depth changes no output bit.
    const auto compute_block = [&](int group_index, int slot) {
        auto& acc          = sums[group_index % kChains];
        const int group_k0 = group_index * kGroupK;
        auto& code_shared  = shared.staging[slot].codes;
        auto& b_shared     = shared.staging[slot].activations;
        auto& scale_shared = shared.staging[slot].scales;

        unsigned top_scale_pair[kRowTiles];
        unsigned bot_scale_pair[kRowTiles];
#pragma unroll
        for (int tile = 0; tile < kRowTiles; ++tile) {
            unsigned lane_scale_pair = 0;
            if (lid < 2) {
                if constexpr (kEarlyScales) {
                    lane_scale_pair = early_scale[tile][group_index];
                } else if constexpr (Schedule::kScaleAccess == Q8ScaleAccess::Shared) {
                    const int scale_row = tile * 16 + gid + lid * 8;
                    lane_scale_pair     = *reinterpret_cast<const unsigned*>(
                        &scale_shared[scale_row][warp_koff / 16]);
                } else {
                    const int scale_row =
                        row_policy.weight_row(cta_row0, tile * 16 + gid + lid * 8);
                    if (FullWeights ||
                        (scale_row < operands.rows && group_k0 + warp_koff < padded_k))
                        lane_scale_pair = load_ldg<unsigned>(
                            scales + static_cast<std::int64_t>(scale_row) * (padded_k / 16) +
                            (group_k0 + warp_koff) / 16);
                }
            }
            top_scale_pair[tile] = __shfl_sync(kMask, lane_scale_pair, lane & ~3);
            bot_scale_pair[tile] = __shfl_sync(kMask, lane_scale_pair, (lane & ~3) + 1);
        }

#pragma unroll
        for (int group = 0; group < 2; ++group) {
            float group_acc[kRowTiles][kNt][4];
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    group_acc[tile][ni][0] = 0.0f;
                    group_acc[tile][ni][1] = 0.0f;
                    group_acc[tile][ni][2] = 0.0f;
                    group_acc[tile][ni][3] = 0.0f;
                }
            }
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks              = group * 2 + ki;
                const int code_col        = ks * 16 + lid * 2;
                const auto load_code_pair = [&](int code_row, int col) {
                    const int chunk  = (warp_koff + col) >> 4;
                    const int offset = (chunk ^ (code_row & 7)) * 16 + (col & 15);
                    return static_cast<unsigned>(
                        *reinterpret_cast<const unsigned short*>(&code_shared[code_row][offset]));
                };
                unsigned af[kRowTiles][4];
#pragma unroll
                for (int tile = 0; tile < kRowTiles; ++tile) {
                    const int top = tile * 16 + gid;
                    af[tile][0]   = q8_bf16_pair_from_s8(load_code_pair(top, code_col));
                    af[tile][1]   = q8_bf16_pair_from_s8(load_code_pair(top + 8, code_col));
                    af[tile][2]   = q8_bf16_pair_from_s8(load_code_pair(top, code_col + 8));
                    af[tile][3]   = q8_bf16_pair_from_s8(load_code_pair(top + 8, code_col + 8));
                }
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    unsigned bf0, bf1;
                    const int br = ni * 8 + b_rin;
                    ldmatrix_x2(
                        bf0, bf1,
                        smem_addr(&b_shared[k_split][br * kTileK + q8_sliced_k_swizzle_64(
                                                                       br, ks * 16 + b_koff)]));
#pragma unroll
                    for (int tile = 0; tile < kRowTiles; ++tile) {
                        mma_bf16(group_acc[tile][ni][0], group_acc[tile][ni][1],
                                 group_acc[tile][ni][2], group_acc[tile][ni][3], af[tile][0],
                                 af[tile][1], af[tile][2], af[tile][3], bf0, bf1);
                    }
                }
            }
            const bool live_group = FullWeights || group_k0 + warp_koff + group * 32 < kHidden;
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
                const unsigned top_bits =
                    group == 0 ? top_scale_pair[tile] & 0xffffu : top_scale_pair[tile] >> 16;
                const unsigned bot_bits =
                    group == 0 ? bot_scale_pair[tile] & 0xffffu : bot_scale_pair[tile] >> 16;
                const float top_scale = live_group ? __half2float(__ushort_as_half(top_bits)) : 0.0f;
                const float bot_scale = live_group ? __half2float(__ushort_as_half(bot_bits)) : 0.0f;
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    acc[tile][ni][0] = fmaf(group_acc[tile][ni][0], top_scale, acc[tile][ni][0]);
                    acc[tile][ni][1] = fmaf(group_acc[tile][ni][1], top_scale, acc[tile][ni][1]);
                    acc[tile][ni][2] = fmaf(group_acc[tile][ni][2], bot_scale, acc[tile][ni][2]);
                    acc[tile][ni][3] = fmaf(group_acc[tile][ni][3], bot_scale, acc[tile][ni][3]);
                }
            }
        }
    };

    constexpr int kGroupUnroll =
        Schedule::kStaticK > 0 && Schedule::kStaticK <= 6144 ? Schedule::kStaticK / kGroupK : 12;
    if constexpr (Schedule::kStages <= 2) {
        // Both slots' weights are issued before the wait (block 1's x follows in the loop).
        constexpr bool kEarlySecond = Schedule::kStages == 2;
        stage_codes(0, 0);
        if constexpr (kEarlySecond) {
            if (kGroups > 1) { stage_codes(1, kGroupK); }
        }
        wait_producer();
        stage_x(0, 0);
        cp_commit();
        compute_lora_terms();
        prefetch_epilogue();
        cp_wait<0>();
        __syncthreads();
#pragma unroll kGroupUnroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
            const int group_k0 = group_index * kGroupK;
            const int slot     = group_index % Schedule::kStages;
            if constexpr (Schedule::kStages == 2) {
                if (group_index + 1 < kGroups) {
                    if (!kEarlySecond || group_index > 0) { stage_codes(slot ^ 1, group_k0 + kGroupK); }
                    stage_x(slot ^ 1, group_k0 + kGroupK);
                    cp_commit();
                }
            }
            compute_block(group_index, slot);
            if (group_index + 1 < kGroups) {
                __syncthreads();
                if constexpr (Schedule::kStages == 1) {
                    stage_codes(0, group_k0 + kGroupK);
                    stage_x(0, group_k0 + kGroupK);
                    cp_commit();
                }
                cp_wait<0>();
                __syncthreads();
            }
        }
    } else {
        // Stages - 1 blocks in flight ahead of the one computed (the one- and two-stage pipelines above wait a whole
        // DRAM trip a block whenever a block's MMAs are shorter than its fetch, as at decode widths): a commit group
        // per block, empty past the last, so block i is complete once at most Stages - 1 groups are pending.
        // Every prologue block's weights are issued before the wait, then their x (block 0's commit group holds every
        // prologue weight copy: complete with it).
        load_early_scales();
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            if (stage < kGroups) { stage_codes(stage, stage * kGroupK); }
        }
        wait_producer();
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            if (stage < kGroups) { stage_x(stage, stage * kGroupK); }
            cp_commit();
        }
        compute_lora_terms();
        prefetch_epilogue();
#pragma unroll kGroupUnroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
            const int slot = group_index % Schedule::kStages;
            cp_wait<Schedule::kStages - 1>();
            __syncthreads();
            compute_block(group_index, slot);
            __syncthreads(); // every warp has read the slot before its refill
            if (group_index + Schedule::kStages < kGroups) {
                stage_codes(slot, (group_index + Schedule::kStages) * kGroupK);
                stage_x(slot, (group_index + Schedule::kStages) * kGroupK);
            }
            cp_commit();
        }
    }
    // The weights have streamed; a dependent launched as a programmatic consumer may start.
    if constexpr (!Q8SlicedKEarlyTrigger<Epilogue>::value) { pdl::trigger_dependents(); }

    __syncthreads();
    auto* partial            = shared.partial;
    const auto partial_index = [&](int split, int tile, int ni) {
        return (((split * kRowTiles + tile) * kNt + ni) * 32 + lane) * 4;
    };
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int chain = 0; chain < kChains; ++chain) {
            const auto& acc = sums[chain];
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    store_vec(partial + partial_index(warp + chain * kWarps, tile, ni),
                              make_float4(acc[tile][ni][0], acc[tile][ni][1], acc[tile][ni][2],
                                          acc[tile][ni][3]));
                }
            }
        }
    }
    __syncthreads();

    if ((k_split & 1) == 0) {
#pragma unroll
        for (int chain = 0; chain < kChains; ++chain) {
            auto& acc = sums[chain];
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    const float4 partner =
                        load_vec<float4>(partial + partial_index(warp + chain * kWarps + 1, tile, ni));
                    acc[tile][ni][0] += partner.x;
                    acc[tile][ni][1] += partner.y;
                    acc[tile][ni][2] += partner.z;
                    acc[tile][ni][3] += partner.w;
                    if (k_split != 0 || chain != 0) {
                        store_vec(partial + partial_index(warp + chain * kWarps, tile, ni),
                                  make_float4(acc[tile][ni][0], acc[tile][ni][1], acc[tile][ni][2],
                                              acc[tile][ni][3]));
                    }
                }
            }
        }
    }
    __syncthreads();
    const auto& acc = sums[0];

    if constexpr (kLoraEpilogue<Epilogue>) {
        // --lora (include/infernix/ops/lora.h): the reduced FP32 sums take the epilogue, then the canonical term
        // before the BF16 rounding, then the plain tile store. B = 0 stores the no-adapter instance's bits.
        if (k_split == 0) {
            float values[kRowTiles][kNt][4];
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    float4 sum = make_float4(acc[tile][ni][0], acc[tile][ni][1], acc[tile][ni][2],
                                             acc[tile][ni][3]);
#pragma unroll
                    for (int split = 2; split < kSlices; split += 2) {
                        const float4 value = load_vec<float4>(partial + partial_index(split, tile, ni));
                        sum.x += value.x;
                        sum.y += value.y;
                        sum.z += value.z;
                        sum.w += value.w;
                    }
                    values[tile][ni][0] = sum.x;
                    values[tile][ni][1] = sum.y;
                    values[tile][ni][2] = sum.z;
                    values[tile][ni][3] = sum.w;
                }
            }
            lora_finish_rows_tile<kRowTiles, kNt>(epilogue, values, row_of, token_of,
                                                  [](int, int, float v) { return v; }, &lora_terms);
            const auto output_tile = linear_output_tile<kCtaRows>(output, cta_row0);
#pragma unroll
            for (int tile = 0; tile < kRowTiles; ++tile) {
                const int tile_row0 = cta_row0 + tile * 16;
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    const int col0   = ni * 8 + 2 * lid;
                    const auto store = [&](int row, int col, float value) {
                        if ((FullWeights || row < operands.rows) && col < live_columns)
                            output_tile.store(row, column_offset + col, value);
                    };
                    store(tile_row0 + gid, col0, values[tile][ni][0]);
                    store(tile_row0 + gid, col0 + 1, values[tile][ni][1]);
                    store(tile_row0 + gid + 8, col0, values[tile][ni][2]);
                    store(tile_row0 + gid + 8, col0 + 1, values[tile][ni][3]);
                }
            }
        }
        return;
    }

    if (k_split == 0) {
        float* projected = partial;
#pragma unroll
        for (int tile = 0; tile < kRowTiles; ++tile) {
            const int tile_row0 = cta_row0 + tile * 16;
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                float4 sum = make_float4(acc[tile][ni][0], acc[tile][ni][1], acc[tile][ni][2],
                                         acc[tile][ni][3]);
#pragma unroll
                for (int split = 2; split < kSlices; split += 2) {
                    const float4 value = load_vec<float4>(partial + partial_index(split, tile, ni));
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int col0 = ni * 8 + 2 * lid;
                if constexpr (kPrefetchEpilogue) {
                    epilogue.store_fragment(output, cta_row0 + gid, column_offset + col0, sum,
                                            operands.rows, column_offset + live_columns, prefetched);
                } else if constexpr (kFragmentEpilogue) {
                    epilogue.store_fragment(output, cta_row0 + gid, column_offset + col0, sum,
                                            operands.rows, column_offset + live_columns);
                } else if constexpr (kRowEpilogue) {
                    if (col0 < ActiveCols) {
                        projected[gid * kTileCols + col0]       = sum.x;
                        projected[(gid + 8) * kTileCols + col0] = sum.z;
                    }
                    if (col0 + 1 < ActiveCols) {
                        projected[gid * kTileCols + col0 + 1]       = sum.y;
                        projected[(gid + 8) * kTileCols + col0 + 1] = sum.w;
                    }
                } else {
                    const auto output_tile = linear_output_tile<kCtaRows>(output, cta_row0);
                    const auto store       = [&](int row, int col, float value) {
                        if ((FullWeights || row < operands.rows) && col < live_columns)
                            output_tile.store(row, column_offset + col,
                                              epilogue.apply(row, column_offset + col, value));
                    };
                    store(tile_row0 + gid, col0, sum.x);
                    store(tile_row0 + gid + 8, col0, sum.z);
                    store(tile_row0 + gid, col0 + 1, sum.y);
                    store(tile_row0 + gid + 8, col0 + 1, sum.w);
                }
            }
        }
        if constexpr (kRowEpilogue) {
            __syncwarp();
            if (lane < kRowsPerCta && (FullWeights || cta_row0 + lane < operands.rows)) {
                float row_values[ActiveCols];
#pragma unroll
                for (int token = 0; token < ActiveCols; ++token) {
                    row_values[token] = projected[lane * kTileCols + token];
                }
                linear_finish_row(output, epilogue, cta_row0 + lane, column_offset, row_values,
                                  live_columns);
            }
        }
    }
}

// Multi-layer fused Ops call the device contraction after selecting their weight view.
template <class Schedule, bool FullWeights, class Output, class Epilogue, class RowPolicy>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_sliced_k_mma_kernel(
    Q8LinearOperands operands, Output output, Epilogue epilogue, RowPolicy row_policy,
    int token_begin) {
    q8_a16_sliced_k_mma<Schedule, FullWeights>(operands, output, epilogue, row_policy, token_begin);
}
} // namespace infernix::ops::detail
