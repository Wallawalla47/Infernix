// Inkling 2's NVFP4 experts on BF16 activations, the prompt route's under --a16-activations (moe_experts_prompt, wide.cu;
// include/infernix/ops/w4a4_sparse_moe.h): a grouped GEMM on BF16 tensor cores over moe_experts_prompt's plan (tiles of the
// dispatched entries):
//
//   A operand, activations: a tile column's row (gate/up: the column's BF16 x, by token; down: the entry's BF16 h, by
//     dispatch position). The producer warp stages 64 elements of each column's row a stage (cp.async.bulk of 128 bytes)
//     into 144-byte shared rows (conflict-free ldmatrix).
//   B operand, weights: the records' 144-byte units (16 rows x 16 elements of E2M1 codes, a scale byte a row) bulk-copied
//     as they are stored; a consumer reads a 16-element block's codes and scale bytes and forms the exact weights c * S
//     (c the code's value, S the E4M3 scale: 2 and 4 significant bits) in BF16 by one packed multiply of the code's bits
//     (E2M1 code bits << 6 are the BF16 bits of c * 2^-126, the subnormal 0.5 included) and S * 2^116.
//   Per output (row r, column t) one K chain over the 16-element blocks in order from +0: acc = mma_bf16(acc, x, w), the
//     hardware's FP32 accumulate, the route's other BF16 GEMMs (projections, the MXFP8 A16 experts).
//   y = bf16(acc * rs), rs = 1024 * fl32(amax_w / denominator) (the weights staged carry S x c x 2^-10).
//
// x and h are the route's own BF16 rows: no activation is quantized, so nothing but FP32 accumulation and the BF16 output
// rounding differ from the exact sum. An output's chain is the same under every Shape (a tile's columns, rows and stages),
// so a call may take any; a warp skips the 16-column MMA tiles past the tile's valid columns (their outputs are never
// written).

#include "infernix/ops/w4a4_sparse_moe.h"

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_bf16_weights.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"
#include "ops/w4a4_sparse_moe/expert_math.cuh"
#include "ops/w4a4_sparse_moe/prompt_route.h"
#include "ops/w4a4_sparse_moe/swiglu_batch.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::w4a4_moe {
namespace {

namespace wide = ::infernix::ops::offloaded_moe::wide;
using G        = ::infernix::ops::offloaded_moe::ExpertGeometry<2304, 1152>;

constexpr int kHidden      = 2304;
constexpr int kInter       = 1152;
constexpr int kUnitBytes   = static_cast<int>(::infernix::ops::offloaded_moe::kUnitBytes); // 144

constexpr int kBlockK        = 64;
constexpr int kUnitsPerStage = kBlockK / 16;                // 4 a row group
constexpr int kUnitRunBytes  = kUnitsPerStage * kUnitBytes; // 576
constexpr int kARowBytes     = kBlockK * 2;                 // 128
constexpr int kARowStride    = kARowBytes + 16;             // padded
static_assert(kUnitRunBytes % 16 == 0 && kARowStride % 16 == 0);

// A tile: Cols columns x RowGroups x 16 rows (a consumer warp a row group), Stages stages of 64 K elements, PerSm CTAs an SM.
template <int Cols, int RowGroups, int Stages, int PerSm>
struct Shape {
    static constexpr int kColumns     = Cols;
    static constexpr int kRowGroups   = RowGroups;
    static constexpr int kStages      = Stages;
    static constexpr int kPerSm       = PerSm;
    static constexpr int kMmaTokens   = Cols / 16;
    static constexpr int kThreads     = (RowGroups + 1) * 32;
    static constexpr int kRowsPerLane = (Cols + 31) / 32;
    struct Storage {
        alignas(128) std::uint8_t a_rows[Stages][Cols * kARowStride];
        alignas(128) std::uint8_t b_units[Stages][RowGroups * kUnitRunBytes];
        std::uint32_t scaled[256]; // S * 2^116 as a BF16 splat, by E4M3 byte (S = e4m3_scaled / 512, exact in BF16)
        alignas(8) std::uint64_t full[Stages];
        alignas(8) std::uint64_t empty[Stages];
    };
    static_assert(Cols % 16 == 0 && 144 % RowGroups == 0 && PerSm * (sizeof(Storage) + 1024) <= 102400);
};
// Prompt calls of many columns: one CTA an SM, 64 columns x 256 rows.
using WideShape = Shape<64, 16, 4, 1>;
// Few columns: 16 columns x 128 rows, two CTAs an SM, 6 stages in flight a CTA (a narrow call waits on fills, not MMAs).
using NarrowShape = Shape<16, 8, 6, 2>;

// The exact BF16 weights c * S * 2^-10 of a pair of codes (nvfp4_bf16_weights.cuh, shared with offloaded_sparse_moe's
// 16-bit prompt experts).
using ::infernix::ops::offloaded_moe::bf16w::pair_weights;

struct B16Call {
    const std::int32_t* entries;
    const std::int32_t* offsets;
    const std::int32_t* jobs;
    const std::int32_t* tiles;
    const std::int32_t* pass_tiles;
    const std::uint8_t* const* job_records;
    const std::uint16_t* rows; // gate/up: x [T][H] by token; down: h [positions][I]
    const float* gamma;
    const float* amax;
    const float* denominators;
    float gate_cap, up_cap;
    std::uint16_t* h;       // gate/up: h by position
    std::uint16_t* outputs; // down: [entries][H]
    ExpertLoraHook lora;    // Workspace::lora
};

// The epilogues' sums: accumulator acc[m][r][v] of a consumer thread holds column 16 m + group + 8 (v >> 1) of the tile and
// weight row 16 RowGroups row_block + 16 warp + 8 r + 2 tig + (v & 1) (rows 2i, 2i + 1: gate_i and up_i of the gate/up
// matrix).

template <wide::Matrix M, class S, bool Exact, bool kLora>
__global__ void __launch_bounds__(S::kThreads, S::kPerSm) b16_grouped_kernel(const B16Call c) {
    constexpr bool kGateUp   = M == wide::Matrix::GateUp;
    constexpr int kK         = kGateUp ? kHidden : kInter;
    constexpr int kKTiles    = kK / kBlockK;                 // 36 or 18 stages
    constexpr int kBlocksK   = kK / 16;                      // record units a row group
    constexpr int kMatrixRg  = 2304 / 16;                    // 144 row groups: gate/up 2 I rows, down H rows
    constexpr int kRowBlocks = kMatrixRg / S::kRowGroups;
    constexpr int kMt        = S::kMmaTokens;
    constexpr std::size_t kOffset = kGateUp ? 0 : G::kGateUpBytes;
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared         = *reinterpret_cast<typename S::Storage*>(shared_bytes);
    const int tile_begin = c.pass_tiles[0];
    const int work       = (c.pass_tiles[1] - tile_begin) * kRowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::kStages; ++s) {
            cta_mbarrier_init(&shared.full[s], 1);
            cta_mbarrier_init(&shared.empty[s], S::kRowGroups);
        }
        cta_mbarrier_fence_init();
    }
    for (int w = static_cast<int>(threadIdx.x); w < 256; w += S::kThreads) {
        shared.scaled[w] = ::infernix::ops::offloaded_moe::bf16w::scale_splat(static_cast<unsigned>(w));
    }
    __syncthreads();

    if (threadIdx.x < 32) { // the producer warp
        const int lane = static_cast<int>(threadIdx.x);
        int it         = 0;
        for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
            const int tile = tile_begin + w / kRowBlocks, row_block = w % kRowBlocks;
            const int job = c.tiles[2 * tile], column = c.tiles[2 * tile + 1];
            if (c.job_records[job] == nullptr) { continue; }
            const int expert  = c.jobs[job];
            const int first   = c.offsets[expert] + column;
            const int columns = min(S::kColumns, c.offsets[expert + 1] - first);
            const std::uint8_t* matrix = c.job_records[job] + kOffset +
                                         static_cast<std::size_t>(row_block) * S::kRowGroups * kBlocksK * kUnitBytes;
            const std::uint8_t* rows[S::kRowsPerLane];
#pragma unroll
            for (int i = 0; i < S::kRowsPerLane; ++i) {
                const int col = lane + 32 * i;
                rows[i]       = nullptr;
                if (col < columns) {
                    const int p  = first + col;
                    const int at = kGateUp ? c.entries[p] / kTopK : p;
                    rows[i]      = reinterpret_cast<const std::uint8_t*>(c.rows + static_cast<std::size_t>(at) * kK);
                }
            }
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
                const int stage = it % S::kStages;
                if (lane == 0) {
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage], static_cast<std::uint32_t>(columns * kARowBytes + S::kRowGroups * kUnitRunBytes));
                }
                __syncwarp();
#pragma unroll
                for (int i = 0; i < S::kRowsPerLane; ++i) {
                    if (rows[i] != nullptr) {
                        wide::bulk_load(shared.a_rows[stage] + (lane + 32 * i) * kARowStride,
                                        rows[i] + static_cast<std::size_t>(k_tile) * kARowBytes, kARowBytes, &shared.full[stage]);
                    }
                }
                if (lane < S::kRowGroups) {
                    wide::bulk_load(shared.b_units[stage] + lane * kUnitRunBytes,
                                    matrix + (static_cast<std::size_t>(lane) * kBlocksK + static_cast<std::size_t>(k_tile) * kUnitsPerStage) * kUnitBytes,
                                    kUnitRunBytes, &shared.full[stage]);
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
        const int job = c.tiles[2 * tile], column = c.tiles[2 * tile + 1];
        if (c.job_records[job] == nullptr) { continue; }
        const int expert  = c.jobs[job];
        const int first   = c.offsets[expert] + column;
        const int columns = min(S::kColumns, c.offsets[expert + 1] - first);
        const int live    = min((columns + 15) / 16, kMt); // the 16-column MMA tiles holding a valid column (warp-uniform)
        float acc[kMt][2][4] = {};
#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
            const int stage = it % S::kStages;
            cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
            const std::uint8_t* rows  = shared.a_rows[stage];
            const std::uint8_t* units = shared.b_units[stage] + warp * kUnitRunBytes;
#pragma unroll
            for (int u = 0; u < kUnitsPerStage; ++u) {
                unsigned a[kMt][4];
#pragma unroll
                for (int m = 0; m < kMt; ++m) {
                    if (m >= live) { continue; }
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], smem_addr(rows + (m * 16 + a_row) * kARowStride + a_piece + 32 * u));
                }
                const std::uint8_t* unit = units + u * kUnitBytes;
                // The codes of rows g (low nibbles) and g + 8 (high nibbles), elements 2t, 2t + 1 and 2t + 8, 2t + 9.
                const unsigned w0 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * pair_q + 4 * g + pair_byte);
                const unsigned w1 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * (2 + pair_q) + 4 * g + pair_byte);
                const unsigned s0 = shared.scaled[unit[128 + g]], s1 = shared.scaled[unit[136 + g]];
                const unsigned b[2][2] = {
                    {pair_weights((w0 | (w0 << 8)) & 0x000F000FU, s0), pair_weights((w1 | (w1 << 8)) & 0x000F000FU, s0)},
                    {pair_weights(((w0 >> 4) | (w0 << 4)) & 0x000F000FU, s1), pair_weights(((w1 >> 4) | (w1 << 4)) & 0x000F000FU, s1)}};
#pragma unroll
                for (int m = 0; m < kMt; ++m) {
                    if (m >= live) { continue; }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        mma_bf16(acc[m][r][0], acc[m][r][1], acc[m][r][2], acc[m][r][3], a[m][0], a[m][1], a[m][2], a[m][3], b[r][0], b[r][1]);
                    }
                }
            }
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
        }
        // Registers and global memory only, so the producer already fills the next tile's stages.
        const float rs = canon::mul_rn(1024.0F, canon::div_rn(c.amax[2 * expert + (kGateUp ? 0 : 1)], c.denominators[kGateUp ? 0 : 1]));
        const detail::SwigluCaps caps = detail::swiglu_caps(c.gate_cap, c.up_cap);
        int entry[kMt][2];
        float gm[kMt][2];
#pragma unroll
        for (int m = 0; m < kMt; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) { entry[m][half] = c.entries[first + min(m * 16 + g + 8 * half, columns - 1)]; }
        }
        if constexpr (kGateUp) {
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) { gm[m][half] = c.gamma[entry[m][half]]; }
            }
            std::uint16_t hv[kMt][2][2];
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        std::uint16_t gate = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half], rs));
                        std::uint16_t up   = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half + 1], rs));
                        detail::add_terms<kLora>(c.lora, entry[m][half], (row_block * S::kRowGroups * 16 + 16 * warp + 8 * r + 2 * t) / 2, gate, up);
                        hv[m][half][r]     = detail::swiglu_pick<Exact>(gate, up, gm[m][half], caps);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (m * 16 + g + 8 * half >= columns) { continue; }
                    std::uint16_t* hp = c.h + static_cast<std::size_t>(first + m * 16 + g + 8 * half) * kInter;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int i = (row_block * S::kRowGroups * 16 + 16 * warp + 8 * r + 2 * t) / 2;
                        hp[i]       = hv[m][half][r];
                        detail::keep_h<kLora>(c.lora, entry[m][half], i, hv[m][half][r]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < kMt; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (m * 16 + g + 8 * half >= columns) { continue; }
                    std::uint16_t* out = c.outputs + static_cast<std::size_t>(entry[m][half]) * kHidden + row_block * S::kRowGroups * 16 + 16 * warp;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const std::uint32_t y0 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half], rs));
                        const std::uint32_t y1 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half + 1], rs));
                        *reinterpret_cast<std::uint32_t*>(out + 8 * r + 2 * t) = y0 | (y1 << 16);
                    }
                }
            }
        }
    }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("w4a4_sparse_moe b16 ") + what + ": " + cudaGetErrorString(error));
    }
}

template <wide::Matrix M, class S, bool Exact, bool kLora = false>
void launch(const B16Call& call, cudaStream_t stream) {
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(b16_grouped_kernel<M, S, Exact, kLora>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(typename S::Storage)));
        CUDA_CHECK(cudaFuncSetAttribute(b16_grouped_kernel<M, S, Exact, kLora>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    const int ctas = wide::persistent_ctas() / wide::Schedule::kMinBlocksPerSm * S::kPerSm;
    b16_grouped_kernel<M, S, Exact, kLora><<<ctas, S::kThreads, sizeof(typename S::Storage), stream>>>(call);
}

template <class S>
void run(const B16Call& call, const Workspace& ws, const Bank& bank, std::uint16_t* outputs, cudaStream_t stream) {
    detail::plan_prompt_tiles(S::kColumns, ws, bank, stream);
    if (call.lora.present()) {
        detail::swiglu_caps_exact(call.gate_cap, call.up_cap) ? launch<wide::Matrix::GateUp, S, true, true>(call, stream)
                                                              : launch<wide::Matrix::GateUp, S, false, true>(call, stream);
    } else if (detail::swiglu_caps_exact(call.gate_cap, call.up_cap)) {
        launch<wide::Matrix::GateUp, S, true>(call, stream);
    } else {
        launch<wide::Matrix::GateUp, S, false>(call, stream);
    }
    check_launch("gate/up");
    B16Call down = call;
    down.rows    = ws.h;
    down.outputs = outputs;
    launch<wide::Matrix::Down, S, true>(down, stream);
    check_launch("down");
}

} // namespace

void detail::experts_prompt_b16(const std::uint16_t* x, std::int32_t columns, const Routing& routing, const Bank& bank,
                                const Workspace& ws, std::uint16_t* outputs, cudaStream_t stream) {
    B16Call call{};
    call.entries      = ws.entries;
    call.offsets      = ws.offsets;
    call.jobs         = ws.jobs;
    call.tiles        = ws.tiles;
    call.pass_tiles   = ws.pass_tiles;
    call.job_records  = ws.job_records;
    call.rows         = x;
    call.gamma        = routing.gamma;
    call.amax         = bank.amax;
    call.denominators = bank.denominators;
    call.gate_cap     = bank.gate_softcap;
    call.up_cap       = bank.up_softcap;
    call.h            = ws.h;
    call.lora         = ws.lora;
    // Narrow tiles up to 256 columns (2026-11-30, A16 prompt calls: 1 column 10.35 ms against the wide shape's 12.9, 32
    // 24.6 / 28.7, 128 32.4 / 35.6, 256 42.2 / 43.0, 512 63.4 / 59.1): the same bits either way.
    if (columns <= 256) {
        run<NarrowShape>(call, ws, bank, outputs, stream);
    } else {
        run<WideShape>(call, ws, bank, outputs, stream);
    }
}

} // namespace infernix::ops::w4a4_moe
