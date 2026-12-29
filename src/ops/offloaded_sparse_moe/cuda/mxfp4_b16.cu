// Nano's BF16 prompt experts (WideA16::kBf16 on an MXFP4 bank): every job of a prompt call, whatever its column count,
// on BF16 tensor cores. The pipeline of wide_expert_b16.cu at the ungated RG16 MXFP4 record:
//
//   A operand, activations: the column's BF16 x (up, by token) or the entry's BF16 h (down, by dispatch position),
//     64 elements of each row a stage (cp.async.bulk) in padded shared rows.
//   B operand, weights: the record's 272-byte units (16 rows x 32 E2M1 codes, a UE8M0 byte a row) as stored, or eight row
//     groups' as one unit of the load's tall form (Tall down matrices, mxfp4_tall.h). A consumer forms
//     c * 2^(s - 127) * 2^-40 in BF16, exact up to scale byte kMaxScale. A block of zero codes is zero under any scale.
//   Per output one FP32 chain over the 16-element blocks in ascending K from +0, then one BF16 rounding of 2^40 times
//     the sum. Up outputs take the bank's clamped ReLU squared table.
//
// x and h stay BF16, the arithmetic of the checkpoint's BF16-input expert path: only the FP32 accumulation differs from
// the exact A16 route's sums. The chain is the same in both tile shapes, so a column's bits depend on neither the
// call's width nor its other columns.

#include "ops/offloaded_sparse_moe/cuda/nvfp4_bf16_weights.cuh"
#include "ops/offloaded_sparse_moe/cuda/passes.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"
#include "ops/offloaded_sparse_moe/mxfp4_tall.h"

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace infernix::ops::moe_nvfp4 {
namespace {

namespace wide = offloaded_moe::wide;
namespace tall = offloaded_moe::tall;
using wide::bulk_load;
using bf16 = __nv_bfloat16;

constexpr int kX = offloaded_moe::kMistral5Shape.hidden, kH = offloaded_moe::kMistral5Shape.intermediate;
constexpr int kStageK    = 64;
constexpr int kUnit      = static_cast<int>(offloaded_moe::kMxfp4UnitBytes); // 16 rows x 32 elements
constexpr int kRun       = kStageK / 32 * kUnit;                             // a row group's units of one stage
constexpr int kRowBytes  = kStageK * 2;
constexpr int kRowStride = kRowBytes + 16; // conflict-free ldmatrix
// Weights are staged 2^-40 smaller, exact in BF16 for live scale bytes 41 (2^-86) to 168 (2^41).
constexpr int kMaxScale = 168;
constexpr std::size_t kUpBytes = offloaded_moe::mxfp4_up_bytes(offloaded_moe::kMistral5Shape);
static_assert(kUnit == 272 && kRun % 16 == 0 && kRowStride % 16 == 0);

// Cols columns x RowGroups x 16 rows, a consumer warp a row group, PerSm CTAs an SM.
template <int Cols, int RowGroups, int Stages, int PerSm>
struct Tile {
    static constexpr int kColumns     = Cols;
    static constexpr int kRowGroups   = RowGroups;
    static constexpr int kStages      = Stages;
    static constexpr int kPerSm       = PerSm;
    static constexpr int kMmaTiles    = Cols / 16;
    static constexpr int kThreads     = (RowGroups + 1) * 32;
    static constexpr int kRowsPerLane = (Cols + 31) / 32;
    struct Storage {
        alignas(128) std::uint8_t a[Stages][Cols * kRowStride];
        alignas(128) std::uint8_t b[Stages][RowGroups * kRun];
        alignas(8) std::uint64_t full[Stages];
        alignas(8) std::uint64_t empty[Stages];
    };
    static_assert(Cols % 16 == 0 && RowGroups <= 32 && PerSm * (sizeof(Storage) + 1024) <= 102400);
};
using WideTile   = Tile<wide::kTileColumns, 16, 4, 1>;
using NarrowTile = Tile<wide::kB16NarrowTileColumns, 8, 6, 2>;

struct Args {
    MoeDispatch dispatch;
    const std::uint8_t* const* job_records;
    const bf16* x;
    std::uint16_t* h;
    std::uint16_t* outputs;
    const std::uint16_t* relu2;
    const std::int32_t* tiles; // [count][2]: job, first column
    const std::int32_t* count;
    int top_k;
    ExpertLoraHook lora; // MoeExpertSource::lora
};

// The pass's work tiles in job order, of the jobs of more than `least` columns. At most kMaxPassJobs jobs a pass, so two rounds of 256.
constexpr int kPlanThreads = 256;
__global__ void __launch_bounds__(kPlanThreads)
    plan_kernel(MoeDispatch d, int base, int jobs, int columns, int least, std::int32_t* tiles, std::int32_t* count) {
    __shared__ int counts[kPlanThreads];
    const int id = static_cast<int>(threadIdx.x);
    const int live = min(base + jobs, *d.job_count);
    int total = 0;
    for (int first = base; first < live; first += kPlanThreads) {
        const int job = first + id;
        int n = 0;
        if (job < live) {
            const int expert = d.jobs[job];
            n = d.offsets[expert + 1] - d.offsets[expert];
            n = n > least ? (n + columns - 1) / columns : 0;
        }
        counts[id] = n;
        __syncthreads();
        int before = 0, all = 0;
        for (int i = 0; i < kPlanThreads; ++i) {
            if (i == id) { before = all; }
            all += counts[i];
        }
        for (int i = 0; i < n; ++i) {
            tiles[2 * (total + before + i)]     = job;
            tiles[2 * (total + before + i) + 1] = i * columns;
        }
        total += all;
        __syncthreads();
    }
    if (id == 0) { *count = total; }
}

__device__ __forceinline__ std::uint16_t output(float acc) {
    return isfinite(acc) ? canon::f32_to_bf16_rn(acc * 0x1p40F) : std::uint16_t{0x7FC0U};
}

// S * 2^-40 of scale byte s times the 2^126 pair_weights' codes lack, as a BF16 splat.
__device__ __forceinline__ unsigned scale_splat(unsigned s) {
    return ((min(s, static_cast<unsigned>(kMaxScale)) + 86U) << 7) * 0x00010001U;
}

template <bool Up, bool Tall, class S, bool kLora>
__global__ void __launch_bounds__(S::kThreads, S::kPerSm) mxfp4_b16_kernel(const Args p) {
    static_assert(!Tall || (!Up && S::kRowGroups % tall::kGroups == 0));
    // A stage's weights arrive a row group at a time, or a band of eight.
    constexpr int kLoads     = S::kRowGroups / (Tall ? tall::kGroups : 1);
    constexpr int kLoadRows  = S::kRowGroups / kLoads; // its row groups
    constexpr int kK         = Up ? kX : kH;
    constexpr int kRows      = Up ? kH : kX;
    constexpr int kKTiles    = kK / kStageK;
    constexpr int kRowBlocks = kRows / (16 * S::kRowGroups);
    constexpr int kMt        = S::kMmaTiles;
    constexpr std::size_t kOffset       = Up ? 0 : kUpBytes;
    constexpr std::size_t kRowGroupSize = static_cast<std::size_t>(kK / 32) * kUnit;
    static_assert(kK % kStageK == 0 && kRows % (16 * S::kRowGroups) == 0);
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<typename S::Storage*>(shared_bytes);
    // Written by the plan before this launch.
    const int work = *p.count * kRowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }
    const MoeDispatch& d = p.dispatch;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::kStages; ++s) {
            cta_mbarrier_init(&shared.full[s], 1);
            cta_mbarrier_init(&shared.empty[s], S::kRowGroups);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < 32) { // the producer warp
        const int lane = static_cast<int>(threadIdx.x);
        int it         = 0;
#pragma unroll 1
        for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
            const int tile = w / kRowBlocks, block = w % kRowBlocks;
            const int job = p.tiles[2 * tile], column = p.tiles[2 * tile + 1];
            const auto* record = p.job_records[job];
            if (record == nullptr) { continue; }
            const int expert  = d.jobs[job];
            const int first   = d.offsets[expert] + column;
            const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
            const auto* matrix = record + kOffset + static_cast<std::size_t>(block) * S::kRowGroups * kRowGroupSize;
            const std::uint8_t* rows[S::kRowsPerLane];
#pragma unroll
            for (int i = 0; i < S::kRowsPerLane; ++i) {
                const int col = lane + 32 * i;
                rows[i]       = nullptr;
                if (col < columns) {
                    const int entry = first + col;
                    rows[i] = Up ? reinterpret_cast<const std::uint8_t*>(
                                       p.x + static_cast<std::size_t>(d.entries[entry] / p.top_k) * kX)
                                 : reinterpret_cast<const std::uint8_t*>(p.h + static_cast<std::size_t>(entry) * kH);
                }
            }
#pragma unroll 1
            for (int k = 0; k < kKTiles; ++k, ++it) {
                const int stage = it % S::kStages;
                if (lane == 0) {
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage], static_cast<std::uint32_t>(
                                                                           columns * kRowBytes + S::kRowGroups * kRun));
                }
                __syncwarp();
#pragma unroll
                for (int i = 0; i < S::kRowsPerLane; ++i) {
                    if (rows[i] != nullptr) {
                        bulk_load(shared.a[stage] + (lane + 32 * i) * kRowStride,
                                  rows[i] + static_cast<std::size_t>(k) * kRowBytes, kRowBytes, &shared.full[stage]);
                    }
                }
                if (lane < kLoads) {
                    bulk_load(shared.b[stage] + lane * kLoadRows * kRun,
                              matrix + static_cast<std::size_t>(lane * kLoadRows) * kRowGroupSize +
                                  static_cast<std::size_t>(k * kLoadRows) * kRun,
                              kLoadRows * kRun, &shared.full[stage]);
                }
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - 32;
    const int lane = consumer & 31, warp = consumer >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int a_row = lane & 15, a_piece = 16 * (lane >> 4);
    // Elements 2t, 2t + 1 of rows g (low nibbles) and g + 8 in a stored unit; the warp's row group of a band.
    [[maybe_unused]] const int code    = 32 * (t >> 1) + 4 * g + 2 * (t & 1);
    [[maybe_unused]] const int a_group = warp % kLoadRows;
    int it = 0;
#pragma unroll 1
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = w / kRowBlocks, block = w % kRowBlocks;
        const int job = p.tiles[2 * tile], column = p.tiles[2 * tile + 1];
        if (p.job_records[job] == nullptr) { continue; } // in step with the producer
        const int expert  = d.jobs[job];
        const int first   = d.offsets[expert] + column;
        const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
        const int live    = (columns + 15) / 16;
        float acc[kMt][2][4] = {};
        // L live 16-column MMA tiles, a compile-time count: no guard inside the hot loop.
        const auto k_loop = [&](auto tiles) {
            constexpr int L = decltype(tiles)::value;
#pragma unroll 1
            for (int k = 0; k < kKTiles; ++k, ++it) {
                const int stage = it % S::kStages;
                cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
                const auto* rows  = shared.a[stage];
                const auto* units = shared.b[stage] + (Tall ? warp / kLoadRows * kLoadRows : warp) * kRun;
#pragma unroll
                for (int u = 0; u < kStageK / 16; ++u) {
                    unsigned a[L][4];
#pragma unroll
                    for (int m = 0; m < L; ++m) {
                        ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                    smem_addr(rows + (m * 16 + a_row) * kRowStride + a_piece + 32 * u));
                    }
                    unsigned w0, w1, s0, s1;
                    if constexpr (Tall) {
                        const auto* unit = units + (u >> 1) * tall::kUnitBytes;
                        const auto* line = unit + tall::kLineBytes * (16 * (u & 1) + 2 * t) + tall::line_byte(a_group, g);
                        w0 = line[0] | static_cast<unsigned>(line[tall::kLineBytes]) << 8;
                        w1 = line[8 * tall::kLineBytes] | static_cast<unsigned>(line[9 * tall::kLineBytes]) << 8;
                        s0 = scale_splat(unit[tall::kScales + 16 * a_group + g]);
                        s1 = scale_splat(unit[tall::kScales + 16 * a_group + g + 8]);
                    } else {
                        const auto* unit = units + (u >> 1) * kUnit;
                        const auto* half = unit + 128 * (u & 1) + code;
                        w0 = *reinterpret_cast<const std::uint16_t*>(half);
                        w1 = *reinterpret_cast<const std::uint16_t*>(half + 64);
                        s0 = scale_splat(unit[256 + g]);
                        s1 = scale_splat(unit[264 + g]);
                    }
                    namespace bf16w = offloaded_moe::bf16w;
                    const unsigned b[2][2] = {
                        {bf16w::pair_weights((w0 | (w0 << 8)) & 0x000F000FU, s0),
                         bf16w::pair_weights((w1 | (w1 << 8)) & 0x000F000FU, s0)},
                        {bf16w::pair_weights(((w0 >> 4) | (w0 << 4)) & 0x000F000FU, s1),
                         bf16w::pair_weights(((w1 >> 4) | (w1 << 4)) & 0x000F000FU, s1)}};
#pragma unroll
                    for (int m = 0; m < L; ++m) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            mma_bf16(acc[m][r][0], acc[m][r][1], acc[m][r][2], acc[m][r][3], a[m][0], a[m][1], a[m][2],
                                     a[m][3], b[r][0], b[r][1]);
                        }
                    }
                }
                fence_reads_before_async_refill();
                __syncwarp();
                if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
            }
        };
        static_assert(kMt == 1 || kMt == 4);
        if (live == kMt) {
            k_loop(std::integral_constant<int, kMt>{});
        } else if constexpr (kMt == 4) {
            if (live == 1) { k_loop(std::integral_constant<int, 1>{}); }
            else if (live == 2) { k_loop(std::integral_constant<int, 2>{}); }
            else { k_loop(std::integral_constant<int, 3>{}); }
        }
        // Registers and global memory only: the producer already fills the next tile's stages.
        const int row = (block * S::kRowGroups + warp) * 16 + 2 * t;
#pragma unroll
        for (int m = 0; m < kMt; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int col = m * 16 + g + 8 * half;
                if (col >= columns) { continue; }
                const int entry = first + col;
                auto* out = Up ? p.h + static_cast<std::size_t>(entry) * kH
                               : p.outputs + static_cast<std::size_t>(d.entries[entry]) * kX;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    std::uint32_t y0 = output(acc[m][r][2 * half]), y1 = output(acc[m][r][2 * half + 1]);
                    if constexpr (Up) {
                        const int slot = kLora ? d.entries[entry] : 0;
                        y0 = expert_lora::table_activation<kLora>(p.lora, slot, row + 8 * r, static_cast<std::uint16_t>(y0), p.relu2);
                        y1 = expert_lora::table_activation<kLora>(p.lora, slot, row + 8 * r + 1, static_cast<std::uint16_t>(y1), p.relu2);
                    }
                    *reinterpret_cast<std::uint32_t*>(out + row + 8 * r) = y0 | (y1 << 16);
                }
            }
        }
    }
}

template <bool Up, bool Tall, class S, bool kLora = false>
void launch(const Args& args, cudaStream_t stream) {
    constexpr int bytes = static_cast<int>(sizeof(typename S::Storage));
    static constexpr auto kernel = mxfp4_b16_kernel<Up, Tall, S, kLora>;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    const int ctas = wide::persistent_ctas() / wide::Schedule::kMinBlocksPerSm * S::kPerSm;
    kernel<<<ctas, S::kThreads, bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class S>
void run(const Args& args, bool raised, cudaStream_t stream) {
    args.lora.present() ? launch<true, false, S, true>(args, stream) : launch<true, false, S>(args, stream);
    if (raised) { launch<false, true, S>(args, stream); }
    else { launch<false, false, S>(args, stream); }
}

} // namespace

// One serial pass over staged or resident records. Passes of a call share the tile list, in stream order.
void launch_pass_mxfp4_b16(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                           const std::uint8_t* const* job_records, int base, int jobs,
                           const offloaded_moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream,
                           int columns) {
    const int tile = wide::b16_tile_columns(columns);
    const int least = source.wide_a16 == offloaded_moe::WideA16::kBf16Wide ? offloaded_moe::kMixedExactColumns : 0; // the exact pass has those
    plan_kernel<<<1, kPlanThreads, 0, stream>>>(dispatch, base, jobs, tile, least, layout.tiles, layout.pass_tiles);
    CUDA_CHECK(cudaGetLastError());
    const Args args{dispatch, job_records, x, reinterpret_cast<std::uint16_t*>(layout.h_rows),
                    reinterpret_cast<std::uint16_t*>(outputs), source.ggml.relu2, layout.tiles, layout.pass_tiles, top_k, source.lora};
    if (tile == NarrowTile::kColumns) { run<NarrowTile>(args, source.ggml.tall_down, stream); }
    else { run<WideTile>(args, source.ggml.tall_down, stream); }
}

} // namespace infernix::ops::moe_nvfp4
