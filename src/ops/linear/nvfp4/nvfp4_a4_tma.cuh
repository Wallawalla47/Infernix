#pragma once

#include "core/tma_descriptor_staging.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_shared.cuh"
#include "ops/common/token_slices.h"
#include "ops/common/math.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/vector_output.cuh"
#include "ops/lora/lora_device.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {

struct alignas(128) Nvfp4A4TmaDescriptors {
    CUtensorMap a_codes;
    CUtensorMap b_codes;
    CUtensorMap a_scales;
    CUtensorMap b_scales;
};

#ifdef _WIN32
// The single Windows descriptor staging for Nvfp4A4TmaDescriptors, shared by every A4 TMA launch
// route (linear, attention and GDN input projections, linear-add, LinearSwiGLU). See
// core/tma_descriptor_staging.cuh for the invariants its device buffer relies on.
inline TmaDescriptorStaging<Nvfp4A4TmaDescriptors>& nvfp4_a4_tma_descriptor_staging() {
    static TmaDescriptorStaging<Nvfp4A4TmaDescriptors> staging;
    return staging;
}
#endif

inline void nvfp4_check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA error"));
}

inline CUtensorMap
nvfp4_make_tma_2d(void* address, CUtensorMapDataType data_type, std::uint64_t columns,
                  std::uint64_t rows, std::uint64_t row_stride_bytes, std::uint32_t box_columns,
                  std::uint32_t box_rows, CUtensorMapSwizzle swizzle, const char* operation,
                  CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    CUtensorMap map{};
    const std::uint64_t global_dim[]     = {columns, rows};
    const std::uint64_t global_stride[]  = {row_stride_bytes};
    const std::uint32_t box_dim[]        = {box_columns, box_rows};
    const std::uint32_t element_stride[] = {1, 1};
    nvfp4_check_driver(cuTensorMapEncodeTiled(&map, data_type, 2, address, global_dim,
                                              global_stride, box_dim, element_stride,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promotion,
                                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                       operation);
    return map;
}

// A stack of 2D planes [planes][rows][columns] at a byte stride between planes, one plane per box.
inline CUtensorMap nvfp4_make_tma_planes(void* address, std::uint64_t columns, std::uint64_t rows,
                                         std::uint64_t row_stride_bytes, std::uint64_t planes,
                                         std::uint64_t plane_stride_bytes,
                                         std::uint32_t box_columns, std::uint32_t box_rows,
                                         CUtensorMapSwizzle swizzle, const char* operation) {
    CUtensorMap map{};
    const std::uint64_t global_dim[]     = {columns, rows, planes};
    const std::uint64_t global_stride[]  = {row_stride_bytes, plane_stride_bytes};
    const std::uint32_t box_dim[]        = {box_columns, box_rows, 1};
    const std::uint32_t element_stride[] = {1, 1, 1};
    nvfp4_check_driver(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, address,
                                              global_dim, global_stride, box_dim, element_stride,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                              CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                       operation);
    return map;
}

template <class Schedule, class Rows>
Nvfp4A4TmaDescriptors make_nvfp4_a4_tma_descriptors(const Nvfp4A4Operands& p) {
    constexpr int tile      = Schedule::kBlockTokens;
    constexpr int code_rows = Rows::kPaired ? Schedule::kBlockRows / 2 : Schedule::kBlockRows;
    const std::uint64_t scale_rows =
        static_cast<std::uint64_t>(nvfp4_a4_padded_tokens(p.tokens, Schedule::kScaleLayout) /
                                   tile) *
        (p.k / 256) * 16;
    // The tiled layouts store codes K-tile-major (nvfp4_tiled_code_offset): the map's rows are the 64-byte K-column
    // pieces of whole token tiles, [token tile][K column][token], one contiguous box a stage. The padded tokens' codes
    // are zeroes the quantizer wrote, as their scales.
    const std::uint64_t code_rows_total =
        static_cast<std::uint64_t>(nvfp4_a4_padded_tokens(p.tokens, Schedule::kScaleLayout)) * (p.k / 128);
    Nvfp4A4TmaDescriptors d{};
    if constexpr (Schedule::kTerms > 1) {
        if (p.terms != Schedule::kTerms ||
            p.code_plane < static_cast<std::int64_t>(code_rows_total) * 64 ||
            p.scale_plane < static_cast<std::int64_t>(scale_rows) * tile) {
            throw std::invalid_argument("NVFP4 TMA residual planes do not match the call");
        }
        d.a_codes  = nvfp4_make_tma_planes(const_cast<std::uint8_t*>(p.x), 64, code_rows_total, 64,
                                           Schedule::kTerms, p.code_plane, 64, tile,
                                           CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode residual activation codes TMA");
        d.a_scales = nvfp4_make_tma_planes(const_cast<std::uint8_t*>(p.x_scales), tile, scale_rows,
                                           tile, Schedule::kTerms, p.scale_plane, tile, 16,
                                           CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode residual activation scales TMA");
    } else {
        d.a_codes = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.x), CU_TENSOR_MAP_DATA_TYPE_UINT8, 64,
                                      code_rows_total, 64, 64, tile, CU_TENSOR_MAP_SWIZZLE_64B,
                                      "encode activation codes TMA");
        // The quantizer and descriptor agree on both token and group tile dimensions.
        d.a_scales = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.x_scales),
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8, tile, scale_rows, tile, tile,
                                       16, CU_TENSOR_MAP_SWIZZLE_NONE,
                                       "encode activation scales TMA");
    }
    d.b_codes =
        nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                          p.k / 2, p.rows, p.k / 2, 64, code_rows, CU_TENSOR_MAP_SWIZZLE_64B,
                          "encode weight codes TMA", Schedule::kWeightCodePromotion);
    d.b_scales =
        nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.scales), CU_TENSOR_MAP_DATA_TYPE_UINT8, 16,
                          static_cast<std::uint64_t>(p.rows) * p.k / 256, 16, 16, 64,
                          CU_TENSOR_MAP_SWIZZLE_NONE, "encode weight scales TMA");
    return d;
}

// The activation buffers hold kTerms planes of kBlockTokens rows each, plane after plane.
template <class Schedule, class Rows>
struct Nvfp4A4TmaTensorStorage {
    static constexpr int kActivationRows = Schedule::kTerms * Schedule::kBlockTokens;
    alignas(128)
        std::uint8_t a_codes[Schedule::kStages][kActivationRows * Schedule::kCodeRowBytes];
    alignas(128)
        std::uint8_t b_codes[Schedule::kStages][Schedule::kBlockRows * Schedule::kCodeRowBytes];
    alignas(16) std::uint32_t
        a_scale4[Schedule::kScaleSlots][kActivationRows * Schedule::kScaleWordsPerRow];
    alignas(16) std::uint8_t b_scales[Schedule::kStages][Rows::kPaired ? 2 : 1]
                                     [Schedule::kBlockRows * Schedule::kK64PerStage * 4];
};

template <class Schedule, class Rows, class Epilogue>
union alignas(128) Nvfp4A4TmaScratch {
    Nvfp4A4TmaTensorStorage<Schedule, Rows> tensors;
    static constexpr int kEpilogueBytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 1;
    }();
    unsigned char epilogue_scratch[kEpilogueBytes];
    __nv_bfloat16 output[Schedule::kBlockTokens * (Schedule::kBlockRows + 8)];
    // A wide adapter instance's term operands: B's rows and one segment's U columns over the whole tile in unpadded
    // rows (lora_add_tokens_tile_staged_swizzled); one byte for every other instance, whose size is unchanged.
    static constexpr int kLoraBytes = [] {
        if constexpr (kLoraEpilogue<Epilogue>) {
            if constexpr (kLoraStageRank<Epilogue> > kLoraNarrowRank)
                return (Schedule::kBlockRows + Schedule::kBlockTokens) * 2 * kLoraStageRank<Epilogue>;
        }
        return 1;
    }();
    unsigned char lora_scratch[kLoraBytes];
};

template <class Schedule, class Rows, class Epilogue>
struct Nvfp4A4TmaSharedStorage {
    Nvfp4A4TmaScratch<Schedule, Rows, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
};

// The work distributor hands CTAs to SMs in linear order with blockIdx.x fastest, so the
// stock grid -- x over weight-row tiles, y over token tiles -- puts a different weight tile
// in every CTA that runs at the same time, and the whole weight matrix is re-read from
// memory once per token tile. Walking the token index fastest instead makes the CTAs that
// share a weight tile run together, and the matrix is read once. bf16_a16_mma_kernel
// already makes this choice; Bf16MmaRaster::TokenFast is the default for every bf16
// schedule in the tree.
__device__ __forceinline__ void nvfp4_tma_raster_blocks(int& block_x, int& block_y) {
    const int rows = static_cast<int>(gridDim.y);
    const int linear =
        static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    block_y = linear % rows;
    block_x = linear / rows;
}

__device__ __forceinline__ void nvfp4_tma_load_2d(void* destination, const CUtensorMap* descriptor,
                                                  std::int32_t coordinate0,
                                                  std::int32_t coordinate1,
                                                  std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(destination)), "l"(descriptor), "r"(coordinate0), "r"(coordinate1),
                   "r"(smem_addr(barrier))
                 : "memory");
}

__device__ __forceinline__ void nvfp4_tma_load_3d(void* destination, const CUtensorMap* descriptor,
                                                  std::int32_t coordinate0,
                                                  std::int32_t coordinate1,
                                                  std::int32_t coordinate2,
                                                  std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :
                 : "r"(smem_addr(destination)), "l"(descriptor), "r"(coordinate0), "r"(coordinate1),
                   "r"(coordinate2), "r"(smem_addr(barrier))
                 : "memory");
}

// One activation box of plane `term` (a 2D map when the schedule has one plane).
template <class Schedule>
__device__ __forceinline__ void nvfp4_tma_load_activation(void* destination,
                                                          const CUtensorMap* descriptor,
                                                          std::int32_t column, std::int32_t row,
                                                          int term, std::uint64_t* barrier) {
    if constexpr (Schedule::kTerms > 1) {
        nvfp4_tma_load_3d(destination, descriptor, column, row, term, barrier);
    } else {
        nvfp4_tma_load_2d(destination, descriptor, column, row, barrier);
    }
}

template <class Schedule, class Epilogue, class OutputPolicy, class Rows, bool InPlace = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_a4_tma_kernel(
#ifdef _WIN32
    // MSVC cannot pass the over-aligned (alignas(128)) CUtensorMap struct by value as a
    // __grid_constant__ parameter (C2719), so on Windows the descriptors are pointer-passed from
    // the staging buffer (or, InPlace, read from the parameter words). The epilogue and output stay
    // ordinary by-value parameters: a grid-constant struct holding a sub-8-byte member mis-packs
    // under MSVC.
    const __grid_constant__ TmaDescriptorParameter<Nvfp4A4TmaDescriptors, InPlace> descriptors_pointer, float alpha,
    const Epilogue epilogue,
    const OutputPolicy output,
#else
    const __grid_constant__ Nvfp4A4TmaDescriptors descriptors, float alpha,
    const __grid_constant__ Epilogue epilogue, const __grid_constant__ OutputPolicy output,
#endif
    int token_count, int output_rows, int input_rows, int token_offset) {
#ifdef _WIN32
    const Nvfp4A4TmaDescriptors& descriptors = *descriptors_pointer;
#endif
    const int K               = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    constexpr int branches    = Rows::kPaired ? 2 : 1;
    constexpr int loaded_rows = Schedule::kBlockRows / branches;
    static_assert(Schedule::kStages >= 2, "the activation-scale buffer needs two slots");

    extern __shared__ __align__(1024) unsigned char shared_bytes[];
    auto& shared =
        *reinterpret_cast<Nvfp4A4TmaSharedStorage<Schedule, Rows, Epilogue>*>(shared_bytes);
    int block_x = 0;
    int block_y = 0;
    nvfp4_tma_raster_blocks(block_x, block_y);
    const int token_begin = token_offset + block_y * Schedule::kBlockTokens;
    const int row_begin   = block_x * loaded_rows;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            cta_mbarrier_init(&shared.full[stage], 1);
            cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int kKTiles = K / Schedule::kBlockK;

    if (threadIdx.x < Schedule::kProducerThreads) {
        if constexpr (Schedule::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        if (threadIdx.x == 0) {
#ifdef _WIN32
            // A staged tensor map was written through the generic proxy; each 128-byte map needs
            // its own acquire for the TMA (tensormap) proxy before its first use.
            acquire_staged_tensor_map<InPlace>(&descriptors.a_codes);
            acquire_staged_tensor_map<InPlace>(&descriptors.b_codes);
            acquire_staged_tensor_map<InPlace>(&descriptors.a_scales);
            acquire_staged_tensor_map<InPlace>(&descriptors.b_scales);
#endif
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                const int stage                 = k_tile % Schedule::kStages;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / Schedule::kStages) & 1U);
                cta_mbarrier_wait(&shared.empty[stage], empty_phase);
                constexpr std::uint32_t kScaleBytes =
                    Schedule::kTerms * Schedule::kBlockTokens * Schedule::kScaleWordsPerRow * 4;
                constexpr std::uint32_t kTransactionBytes =
                    Schedule::kTerms * Schedule::kBlockTokens * Schedule::kCodeRowBytes +
                    Schedule::kBlockRows * Schedule::kCodeRowBytes + kScaleBytes +
                    branches * Schedule::kBlockRows * Schedule::kK64PerStage * 4;
                // A scale tile covers kNvfp4ScaleTileGroups groups, which is two K tiles, so the
                // box is fetched on the even tile only and the odd tile expects that many bytes
                // fewer.
                const bool load_scales = (k_tile & 1) == 0;
                cta_mbarrier_arrive_expect_tx(&shared.full[stage],
                                              load_scales ? kTransactionBytes
                                                          : kTransactionBytes - kScaleBytes);

                auto& tensors = shared.scratch.tensors;
                // The K-tile-major map's row of this token tile's K column (make_nvfp4_a4_tma_descriptors).
                const int code_row = (token_begin / Schedule::kBlockTokens * kKTiles + k_tile) * Schedule::kBlockTokens;
#pragma unroll
                for (int term = 0; term < Schedule::kTerms; ++term)
                    nvfp4_tma_load_activation<Schedule>(
                        tensors.a_codes[stage] +
                            term * Schedule::kBlockTokens * Schedule::kCodeRowBytes,
                        &descriptors.a_codes, 0, code_row, term, &shared.full[stage]);
#pragma unroll
                for (int branch = 0; branch < branches; ++branch)
                    nvfp4_tma_load_2d(tensors.b_codes[stage] +
                                          branch * loaded_rows * Schedule::kCodeRowBytes,
                                      &descriptors.b_codes, k_tile * Schedule::kCodeRowBytes,
                                      row_begin + branch * (output_rows / 2), &shared.full[stage]);
                if (load_scales) {
                    // The box is tile-contiguous, so its address is a tile index rather than a
                    // (byte column, token row) pair. Scale slots cover both consumers of each pair.
                    const int kScaleTilesPerPlane = K / 256;
                    const int scale_tile =
                        (token_begin / Schedule::kBlockTokens) * kScaleTilesPerPlane + k_tile / 2;
#pragma unroll
                    for (int term = 0; term < Schedule::kTerms; ++term)
                        nvfp4_tma_load_activation<Schedule>(
                            tensors.a_scale4[(k_tile / 2) % Schedule::kScaleSlots] +
                                term * Schedule::kBlockTokens * Schedule::kScaleWordsPerRow,
                            &descriptors.a_scales, 0, scale_tile * 16, term, &shared.full[stage]);
                }
#pragma unroll
                for (int branch = 0; branch < branches; ++branch) {
                    const int scale_row =
                        (((row_begin + branch * (output_rows / 2)) / 128) * (K / 64) +
                         k_tile * Schedule::kK64PerStage) *
                        32;
                    nvfp4_tma_load_2d(tensors.b_scales[stage][branch], &descriptors.b_scales, 0,
                                      scale_row, &shared.full[stage]);
                }
            }
        }
        return;
    }

    if constexpr (Schedule::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    auto& tensors             = shared.scratch.tensors;
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row       = lane >> 2;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    // `live` of this warp's 16-token fragments hold tokens of the call. A partly filled last token
    // tile runs no tensor-core step for the others: their sums are never stored, and every stored
    // output keeps its own K order, so no bit changes. Each count is its own instance of the loop
    // (27B prefill -2 .. -9 % at widths that are not tile multiples, RTX 5090, 2026-11-10).
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            const int stage                = k_tile % Schedule::kStages;
            const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
            cta_mbarrier_wait(&shared.full[stage], full_phase);

#pragma unroll
            for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
                unsigned a_fragments[Schedule::kTerms][Schedule::kMmaTokens][4];
                unsigned b_fragments[Schedule::kMmaRows][2];
                unsigned a_scales[Schedule::kTerms][Schedule::kMmaTokens];
                unsigned b_scales[Schedule::kMmaRows];

#pragma unroll
                for (int term = 0; term < Schedule::kTerms; ++term) {
#pragma unroll
                    for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                        if (mma_m >= live) { continue; }
                        // Each plane is its own box at a multiple of the swizzle period, so the row
                        // across planes keeps the box's swizzle phase.
                        const int plane_row = term * Schedule::kBlockTokens +
                                              warp_m * Schedule::kWarpTokens + mma_m * 16;
                        const int row          = plane_row + a_row_offset;
                        const int logical_byte = local_k64 * 32 + a_column_byte;
                        const int physical_byte =
                            ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                        const auto* address =
                            tensors.a_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                        ldmatrix_x4(a_fragments[term][mma_m][0], a_fragments[term][mma_m][1],
                                    a_fragments[term][mma_m][2], a_fragments[term][mma_m][3],
                                    smem_addr(address));
                        const int scale_row = plane_row + sfa_row;
                        a_scales[term][mma_m] =
                            tensors.a_scale4[(k_tile / 2) % Schedule::kScaleSlots]
                                            [scale_row * Schedule::kScaleWordsPerRow +
                                             (k_tile & 1) * Schedule::kK64PerStage + local_k64];
                    }
                }

#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                    constexpr int per_branch = Schedule::kMmaRows / branches;
                    const int branch = mma_n / per_branch, fragment = mma_n % per_branch;
                    const int pair_row =
                        warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
                    const int row          = branch * loaded_rows + pair_row + b_row_offset;
                    const int logical_byte = local_k64 * 32 + b_column_byte;
                    const int physical_byte =
                        ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                    const auto* address =
                        tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                    ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1], smem_addr(address));
                    const int scale_row = (row_begin & 127) + pair_row + sfb_row;
                    b_scales[mma_n] =
                        load_vec<unsigned>(tensors.b_scales[stage][branch] +
                                           (local_k64 * 32 + (scale_row & 31)) * 16 +
                                           (scale_row >> 5) * 4);
                }

#pragma unroll
                for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                    if (mma_m >= live) { continue; }
#pragma unroll
                    for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
#pragma unroll
                        for (int term = 0; term < Schedule::kTerms; ++term) {
                            const unsigned(&a)[4] = a_fragments[term][mma_m];
                            mma_nvfp4_e4m3(accumulators[mma_m][mma_n][0],
                                           accumulators[mma_m][mma_n][1],
                                           accumulators[mma_m][mma_n][2],
                                           accumulators[mma_m][mma_n][3], a[0], a[1], a[2], a[3],
                                           b_fragments[mma_n][0], b_fragments[mma_n][1],
                                           a_scales[term][mma_m], b_scales[mma_n]);
                        }
                    }
                }
            }
            // Every lane's shared reads finished and ordered before the TMA refill, then the
            // release.
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
        }
    };
    const int live_fragments =
        (token_count - token_begin - warp_m * Schedule::kWarpTokens + 15) / 16;
    if (live_fragments > 0) {
        with_static_count<Schedule::kMmaTokens>(live_fragments, consume);
    } else {
        // No live column: the barrier protocol alone, so the producer's refills keep their pace.
#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            const int stage = k_tile % Schedule::kStages;
            cta_mbarrier_wait(&shared.full[stage], (k_tile / Schedule::kStages) & 1U);
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
        }
    }

    // The epilogue reuses the tensor pipeline's shared-memory storage. All consumer
    // warps must finish their final tensor reads before any warp starts overwriting it.
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    };
    static_assert(!Rows::kPaired || collective, "paired TMA rows require a collective epilogue");
    if constexpr (kLoraEpilogue<Epilogue>) {
        // The scaled values (the rounded multiply below), the term, then the epilogue scaling by 1 (exact).
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt)
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr)
#pragma unroll
                for (int v = 0; v < 4; ++v) accumulators[mt][mr][v] = __fmul_rn(accumulators[mt][mr][v], alpha);
        // The tensor storage is free (every consumer passed the barrier above): the term's operands stage there.
        constexpr int per_branch = Schedule::kMmaRows / branches;
        lora_add_tokens_tile_staged<Schedule::kBlockTokens, Schedule::kBlockRows,
                                    static_cast<int>(sizeof(shared.scratch))>(
            epilogue.lora, accumulators,
            [&](int mt, int i) { return warp_m * Schedule::kWarpTokens + mt * 16 + i; },
            [&](int mr, int j) {
                return (mr / per_branch) * loaded_rows + warp_n * (Schedule::kWarpRows / branches) +
                       (mr % per_branch) * 8 + j;
            },
            [&](int i) { return row_begin + (i / loaded_rows) * (output_rows / 2) * (branches - 1) + i % loaded_rows; },
            token_begin, token_count, reinterpret_cast<unsigned char*>(&shared.scratch), consumer_thread,
            Schedule::kConsumerThreads,
            [] { asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory"); });
        alpha = 1.0F;
    }
    // Scale with an explicit rounded multiply: the residual add after it must not contract into one
    // FMA in the FullTokens instance only, or a column's bits would depend on whether its tile is
    // full (NInfer Neroued/ninfer#374). Every A4 route rounds the product, then the sum.
    if constexpr (collective) {
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt)
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr)
#pragma unroll
                for (int v = 0; v < 4; ++v) accumulators[mt][mr][v] = __fmul_rn(accumulators[mt][mr][v], alpha);
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    } else {
        constexpr int stride = Schedule::kBlockRows + 8;
        auto* tile           = shared.scratch.output;
        const int ar = lane >> 2, ac = 2 * (lane & 3);
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int t0 = warp_m * Schedule::kWarpTokens + mt * 16 + ar, t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int row = warp_n * Schedule::kWarpRows + mr * 8 + ac;
                float a = __fmul_rn(accumulators[mt][mr][0], alpha), b = __fmul_rn(accumulators[mt][mr][1], alpha);
                float c = __fmul_rn(accumulators[mt][mr][2], alpha), d = __fmul_rn(accumulators[mt][mr][3], alpha);
                if (token_begin + t0 < token_count) {
                    a = epilogue.apply(row_begin + row, token_begin + t0, a);
                    b = epilogue.apply(row_begin + row + 1, token_begin + t0, b);
                }
                if (token_begin + t1 < token_count) {
                    c = epilogue.apply(row_begin + row, token_begin + t1, c);
                    d = epilogue.apply(row_begin + row + 1, token_begin + t1, d);
                }
                *reinterpret_cast<__nv_bfloat162*>(tile + t0 * stride + row) =
                    __floats2bfloat162_rn(a, b);
                *reinterpret_cast<__nv_bfloat162*>(tile + t1 * stride + row) =
                    __floats2bfloat162_rn(c, d);
            }
        }
        asm volatile("bar.sync 1, %0;" ::"r"(Schedule::kConsumerThreads) : "memory");
        for (int item = consumer_thread; item < Schedule::kBlockTokens * (Schedule::kBlockRows / 8);
             item += Schedule::kConsumerThreads) {
            const int t = item / (Schedule::kBlockRows / 8),
                      r = (item % (Schedule::kBlockRows / 8)) * 8;
            if (token_begin + t < token_count)
                linear_store_bf16_vector(output, row_begin + r, token_begin + t,
                                         load_vec<uint4>(tile + t * stride + r));
        }
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a4_tma_mma(const Nvfp4A4Operands& p, Output output, Epilogue epilogue,
                             cudaStream_t stream, Rows = {}) {
    validate_nvfp4_operands<Schedule>(p);
    static_assert(
        Rows::kContiguous ||
            [] {
                if constexpr (requires { Rows::kWarpPaired; })
                    return Rows::kWarpPaired;
                else
                    return false;
            }(),
        "TMA supports contiguous rows or warp-paired branches");
    if (p.rows % Schedule::kBlockRows || p.k % 256 || (Rows::kPaired && p.rows % 256) ||
        p.scale_layout != Schedule::kScaleLayout)
        throw std::invalid_argument(
            "NVFP4 TMA operands do not match row/K tiles or activation-scale layout");
    const auto aligned = [](const void* v) {
        return reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
    };
    if (!aligned(p.x) || !aligned(p.codes) || !aligned(p.scales) || !aligned(p.x_scales))
        throw std::invalid_argument("NVFP4 TMA operands require 16-byte alignment");
    const auto descriptors = make_nvfp4_a4_tma_descriptors<Schedule, Rows>(p);
    const auto launch_slices = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        // Static: MSVC 2022 rejects the lambda's use of an automatic constexpr local (C2326).
        static constexpr int bytes   = sizeof(Nvfp4A4TmaSharedStorage<Schedule, Rows, Epilogue>);
        static constexpr auto kernel = nvfp4_a4_tma_kernel<Schedule, Epilogue, Output, Rows, InPlace>;
        (void)prepare_dynamic_shared<bytes, kernel, true>();
        for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(p.rows / Schedule::kBlockRows, div_up(count, Schedule::kBlockTokens));
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(parameter, p.alpha, epilogue, output,
                                                                offset + count, p.rows, p.k, offset);
            CUDA_CHECK(cudaGetLastError());
        });
    };
#ifdef _WIN32
    // Staged once: every token-slice launch reads the same copy, in stream order.
    with_tma_descriptor_parameter(nvfp4_a4_tma_descriptor_staging(), descriptors, stream, launch_slices);
#else
    launch_slices(std::false_type{}, descriptors);
#endif
}
} // namespace infernix::ops::detail
