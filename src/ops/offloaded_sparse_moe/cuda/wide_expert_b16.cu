// The BF16 prompt route of offloaded_sparse_moe's 16-bit experts (WideA16::kBf16, wide_expert.h): a prompt call's
// every job, whatever its column count, on BF16 tensor cores. Inkling 2's A16 prompt experts (w4a4_sparse_moe/b16.cu)
// at the bank's expert geometry G (wide::b16_shape: Qwen4-35B-A3B's 2048 / 512), over the call's dispatch:
//
//   A operand, activations: a tile column's row (gate/up: the column's BF16 x, by token, entry_column with a shared job;
//     down: the entry's BF16 h, by dispatch position). The producer warp stages 64 elements of each column's row a stage
//     (cp.async.bulk of 128 bytes) into 144-byte shared rows (conflict-free ldmatrix).
//   B operand, weights: the record's 144-byte units (16 rows x 16 elements of E2M1 codes, a scale byte a row) bulk-copied
//     as they are stored; a consumer forms the exact weights c * S * 2^-10 in BF16 (nvfp4_bf16_weights.cuh).
//   Per output (row r, column t) one K chain over the 16-element blocks in order from +0: acc = mma_bf16(acc, x, w), the
//     hardware's FP32 accumulate.
//   y = bf16(acc * rs), rs = fl32(2^10 * alpha) (exact): gate and up with the expert's alpha_gate and alpha_up, then
//     h = canon::swiglu_bf16(gate, up) (Flash-Next's exact route's SwiGLU), and the down output with alpha_down.
//   An accumulator that is not finite (a non-finite element of the column's x or h makes every one of its accumulators
//   so; an FP32 overflow of finite inputs too) gives the canonical NaN, as the exact route's non-finite columns do.
//
// x and h are the route's own BF16 rows: no activation is quantized, so only the FP32 accumulation and the BF16 output
// roundings differ from the exact sums. An output's chain is the same under every shape (a tile's columns, rows and
// stages), so a call may take either; a warp skips the 16-column MMA tiles past the tile's valid columns (their outputs
// are never written). A column's bits therefore depend on neither the call's width nor its other columns.

#include "ops/offloaded_sparse_moe/cuda/nvfp4_bf16_weights.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops::offloaded_moe::wide {
namespace {

constexpr int kB16BlockK      = 64;
constexpr int kB16UnitsStage  = kB16BlockK / 16;                                // 4 units a row group and stage
constexpr int kB16UnitRun     = kB16UnitsStage * static_cast<int>(kUnitBytes); // 576
constexpr int kB16ARowBytes   = kB16BlockK * 2;                                 // 128
constexpr int kB16ARowStride  = kB16ARowBytes + 16;                             // padded
static_assert(kB16UnitRun % 16 == 0 && kB16ARowStride % 16 == 0);

// A tile: Cols columns x RowGroups x 16 rows (a consumer warp a row group), Stages stages of 64 K elements, PerSm CTAs an
// SM.
template <int Cols, int RowGroups, int Stages, int PerSm>
struct B16Shape {
    static constexpr int kColumns     = Cols;
    static constexpr int kRowGroups   = RowGroups;
    static constexpr int kStages      = Stages;
    static constexpr int kPerSm       = PerSm;
    static constexpr int kMmaTokens   = Cols / 16;
    static constexpr int kThreads     = (RowGroups + 1) * 32;
    static constexpr int kRowsPerLane = (Cols + 31) / 32;
    struct Storage {
        alignas(128) std::uint8_t a_rows[Stages][Cols * kB16ARowStride];
        alignas(128) std::uint8_t b_units[Stages][RowGroups * kB16UnitRun];
        std::uint32_t scaled[256]; // S * 2^116 as a BF16 splat, by E4M3 byte
        alignas(8) std::uint64_t full[Stages];
        alignas(8) std::uint64_t empty[Stages];
    };
    static_assert(Cols % 16 == 0 && RowGroups <= 32 && PerSm * (sizeof(Storage) + 1024) <= 102400);
};
// Calls of many columns: one CTA an SM, 64 columns x 256 rows (Inkling 2's wide shape).
using B16WideShape = B16Shape<kTileColumns, 16, 4, 1>;
// Few columns: 16 columns x 128 rows, two CTAs an SM, 6 stages in flight a CTA.
using B16NarrowShape = B16Shape<kB16NarrowTileColumns, 8, 6, 2>;

__device__ __forceinline__ std::uint16_t b16_output(float acc, float rs) {
    return isfinite(acc) ? canon::f32_to_bf16_rn(canon::mul_rn(acc, rs)) : std::uint16_t{0x7FC0U};
}

// The consumers' sums: accumulator acc[m][r][v] of a consumer thread holds column 16 m + group + 8 (v >> 1) of the tile
// and weight row 16 RowGroups row_block + 16 warp + 8 r + 2 tig + (v & 1) (rows 2i, 2i + 1: gate_i and up_i of the
// gate/up matrix).
template <class G, Matrix M, class S, bool SharedJobs, bool kLora>
__global__ void __launch_bounds__(S::kThreads, S::kPerSm) b16_grouped_kernel(const Call call, const int pass) {
    constexpr bool kGateUp   = M == Matrix::GateUp;
    constexpr int kH         = G::kHidden;
    constexpr int kI         = G::kIntermediate;
    constexpr int kK         = kGateUp ? kH : kI;
    constexpr int kKTiles    = kK / kB16BlockK;
    constexpr int kBlocksK   = kK / 16;
    constexpr int kMatrixRg  = kGateUp ? G::kGateUpRowGroups : G::kDownRowGroups;
    constexpr int kRowBlocks = kMatrixRg / S::kRowGroups;
    constexpr int kMt        = S::kMmaTokens;
    constexpr std::size_t kOffset = kGateUp ? 0 : G::kGateUpBytes;
    static_assert(kK % kB16BlockK == 0 && kMatrixRg % S::kRowGroups == 0, "whole K stages and row blocks");
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared         = *reinterpret_cast<typename S::Storage*>(shared_bytes);
    const int tile_begin = call.pass_tiles[pass];
    const int work       = (call.pass_tiles[pass + 1] - tile_begin) * kRowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }
    const MoeDispatch& d  = call.dispatch;
    const auto* h_rows    = reinterpret_cast<const std::uint16_t*>(call.h_rows);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::kStages; ++s) {
            cta_mbarrier_init(&shared.full[s], 1);
            cta_mbarrier_init(&shared.empty[s], S::kRowGroups);
        }
        cta_mbarrier_fence_init();
    }
    for (int w = static_cast<int>(threadIdx.x); w < 256; w += S::kThreads) {
        shared.scaled[w] = bf16w::scale_splat(static_cast<unsigned>(w));
    }
    __syncthreads();

    if (threadIdx.x < 32) { // the producer warp
        const int lane = static_cast<int>(threadIdx.x);
        int it         = 0;
#pragma unroll 1
        for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
            const int tile = tile_begin + w / kRowBlocks, row_block = w % kRowBlocks;
            const int job = call.tiles[2 * tile], column = call.tiles[2 * tile + 1];
            // The stage's unserved record (kErrorUnservedRecord): the passes skip it, so does this one.
            if (call.job_records[job] == nullptr) { continue; }
            const int expert  = d.jobs[job];
            const int first   = d.offsets[expert] + column;
            const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
            const std::uint8_t* matrix = call.job_records[job] + kOffset +
                                         static_cast<std::size_t>(row_block) * S::kRowGroups * kBlocksK * kUnitBytes;
            const std::uint8_t* rows[S::kRowsPerLane];
#pragma unroll
            for (int i = 0; i < S::kRowsPerLane; ++i) {
                const int col = lane + 32 * i;
                rows[i]       = nullptr;
                if (col < columns) {
                    const int p = first + col;
                    if constexpr (kGateUp) {
                        const int t = SharedJobs ? entry_column(d.entries[p], call.top_k, d.shared_first)
                                                 : d.entries[p] / call.top_k;
                        rows[i] = reinterpret_cast<const std::uint8_t*>(call.x_bf16 + static_cast<std::size_t>(t) * kH);
                    } else {
                        rows[i] = reinterpret_cast<const std::uint8_t*>(h_rows + static_cast<std::size_t>(p) * kI);
                    }
                }
            }
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
                const int stage = it % S::kStages;
                if (lane == 0) {
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage],
                                                  static_cast<std::uint32_t>(columns * kB16ARowBytes +
                                                                             S::kRowGroups * kB16UnitRun));
                }
                __syncwarp();
#pragma unroll
                for (int i = 0; i < S::kRowsPerLane; ++i) {
                    if (rows[i] != nullptr) {
                        bulk_load(shared.a_rows[stage] + (lane + 32 * i) * kB16ARowStride,
                                  rows[i] + static_cast<std::size_t>(k_tile) * kB16ARowBytes, kB16ARowBytes,
                                  &shared.full[stage]);
                    }
                }
                if (lane < S::kRowGroups) {
                    bulk_load(shared.b_units[stage] + lane * kB16UnitRun,
                              matrix + (static_cast<std::size_t>(lane) * kBlocksK +
                                        static_cast<std::size_t>(k_tile) * kB16UnitsStage) * kUnitBytes,
                              kB16UnitRun, &shared.full[stage]);
                }
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - 32;
    const int lane = consumer & 31, warp = consumer >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int a_row = lane & 15, a_piece = 16 * (lane >> 4); // ldmatrix.x4 of a 16 x 32-byte A tile
    const int pair_q = t >> 1, pair_byte = 2 * (t & 1);       // the element pair's word (4 elements) and byte
    int it = 0;
#pragma unroll 1
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = tile_begin + w / kRowBlocks, row_block = w % kRowBlocks;
        const int job = call.tiles[2 * tile], column = call.tiles[2 * tile + 1];
        if (call.job_records[job] == nullptr) { continue; } // skipped in step with the producer
        const int expert  = d.jobs[job];
        const int first   = d.offsets[expert] + column;
        const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
        const int live    = min((columns + 15) / 16, kMt); // the 16-column MMA tiles holding a valid column (warp-uniform)
        float acc[kMt][2][4] = {};
        // The K loop over the tile's L live MMA tiles, L a compile-time count (a switch below): no per-MMA guard, so the
        // hot loop holds no predicate, branch or reconvergence before each mma.sync (the same MMAs as a runtime guard).
        const auto k_loop = [&](auto live_tiles) {
            constexpr int L = decltype(live_tiles)::value;
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
                const int stage = it % S::kStages;
                cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
                const std::uint8_t* rows  = shared.a_rows[stage];
                const std::uint8_t* units = shared.b_units[stage] + warp * kB16UnitRun;
#pragma unroll
                for (int u = 0; u < kB16UnitsStage; ++u) {
                    unsigned a[L][4];
#pragma unroll
                    for (int m = 0; m < L; ++m) {
                        ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                    smem_addr(rows + (m * 16 + a_row) * kB16ARowStride + a_piece + 32 * u));
                    }
                    const std::uint8_t* unit = units + u * static_cast<int>(kUnitBytes);
                    // The codes of rows g (low nibbles) and g + 8 (high nibbles), elements 2t, 2t + 1 and 2t + 8, 2t + 9.
                    const unsigned w0 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * pair_q + 4 * g + pair_byte);
                    const unsigned w1 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * (2 + pair_q) + 4 * g + pair_byte);
                    const unsigned s0 = shared.scaled[unit[128 + g]], s1 = shared.scaled[unit[136 + g]];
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
        static_assert(kMt >= 1 && kMt <= 4, "live counts 1..4");
        if (live == kMt) {
            k_loop(std::integral_constant<int, kMt>{});
        } else if constexpr (kMt > 1) {
            if (live == 1) {
                k_loop(std::integral_constant<int, 1>{});
            } else if constexpr (kMt > 2) {
                if (live == 2) {
                    k_loop(std::integral_constant<int, 2>{});
                } else if constexpr (kMt > 3) {
                    k_loop(std::integral_constant<int, 3>{});
                }
            }
        }
        // Registers and global memory only, so the producer already fills the next tile's stages.
        const ExpertScales sc = call.scales[expert];
        const int row0        = row_block * S::kRowGroups * 16 + 16 * warp; // the warp's first weight row
        if constexpr (kGateUp) {
            const float rs_gate = canon::mul_rn(1024.0F, sc.alpha_gate), rs_up = canon::mul_rn(1024.0F, sc.alpha_up);
            auto* h = reinterpret_cast<std::uint16_t*>(call.h_rows);
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int col = m * 16 + g + 8 * half;
                    if (col >= columns) { continue; }
                    std::uint16_t* hp = h + static_cast<std::size_t>(first + col) * kI;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const std::uint16_t gate = b16_output(acc[m][r][2 * half], rs_gate);
                        const std::uint16_t up   = b16_output(acc[m][r][2 * half + 1], rs_up);
                        const int k = (row0 + 8 * r + 2 * t) / 2;
                        hp[k]       = expert_lora::swiglu<kLora>(call.lora, kLora ? d.entries[first + col] : 0, k, gate, up);
                    }
                }
            }
        } else {
            const float rs = canon::mul_rn(1024.0F, sc.alpha_down);
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int col = m * 16 + g + 8 * half;
                    if (col >= columns) { continue; }
                    std::uint16_t* out = call.outputs + static_cast<std::size_t>(d.entries[first + col]) * kH + row0;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const std::uint32_t y0 = b16_output(acc[m][r][2 * half], rs);
                        const std::uint32_t y1 = b16_output(acc[m][r][2 * half + 1], rs);
                        *reinterpret_cast<std::uint32_t*>(out + 8 * r + 2 * t) = y0 | (y1 << 16);
                    }
                }
            }
        }
    }
}

template <class G, Matrix M, class S, bool SharedJobs, bool kLora = false>
void launch_b16(const Call& call, std::int32_t pass, cudaStream_t stream) {
    constexpr int bytes = static_cast<int>(sizeof(typename S::Storage));
    // Static: MSVC 2022 rejects the lambda's use of an automatic constexpr local (C2326).
    static constexpr auto kernel = b16_grouped_kernel<G, M, S, SharedJobs, kLora>;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    // One resident wave of this shape's CTAs (persistent_ctas() counts the A4 schedule's).
    const int ctas = persistent_ctas() / Schedule::kMinBlocksPerSm * S::kPerSm;
    kernel<<<ctas, S::kThreads, bytes, stream>>>(call, pass);
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class S>
void run_shape(const Call& call, std::int32_t pass, cudaStream_t stream) {
    // A call with shared-expert jobs maps entries through entry_column; a routed-only call keeps the token row.
    const auto gate_up = [&]<bool kLora>() {
        if (call.dispatch.shared_first != 0x7FFFFFFF) {
            launch_b16<G, Matrix::GateUp, S, true, kLora>(call, pass, stream);
        } else {
            launch_b16<G, Matrix::GateUp, S, false, kLora>(call, pass, stream);
        }
    };
    call.lora.present() ? gate_up.template operator()<true>() : gate_up.template operator()<false>();
    launch_b16<G, Matrix::Down, S, false>(call, pass, stream);
}

} // namespace

void run_pass_b16(const Call& call, std::int32_t pass, cudaStream_t stream) {
    if (!call.b16 || !b16_shape(call.shape) || call.x_bf16 == nullptr || call.h_rows == nullptr) {
        throw std::invalid_argument("offloaded_sparse_moe wide: the BF16 prompt route takes a prepared call at its "
                                    "geometries");
    }
    // b16_shape's geometries (Qwen4-35B-A3B's only).
    using G = Qwen4_35BExperts;
    if (call.tile_columns == B16NarrowShape::kColumns) {
        run_shape<G, B16NarrowShape>(call, pass, stream);
    } else if (call.tile_columns == B16WideShape::kColumns) {
        // Rejected (same bits): 64 x 128 tiles, 3 stages, two CTAs an SM measured 1,904 against 1,594 us at 4,096
        // columns (+19 %; offloaded_moe_wide_bench --geometry 35b --activation a16b, 2026-12-06).
        run_shape<G, B16WideShape>(call, pass, stream);

    } else {
        throw std::invalid_argument("offloaded_sparse_moe wide: no BF16 tile shape of " +
                                    std::to_string(call.tile_columns) + " columns");
    }
}

} // namespace infernix::ops::offloaded_moe::wide
