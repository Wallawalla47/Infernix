#pragma once

// The wide-route grouped GEMM of offloaded_sparse_moe (wide_expert.h). It is the warp-specialized
// TMA pipeline of the dense NVFP4 W4A4 route (ops/linear/nvfp4/nvfp4_a4_tma.cuh) made grouped and
// persistent:
//   - A operand, activations: the same TMA path. A token tile's A4 codes arrive through a
//     64-byte-swizzled tensor map and are read with the same ldmatrix fragments, its scales through
//     a second map; both planes hold one row per routed entry, grouped by expert.
//   - B operand, weights: each record's `nvfp4_expert_rg16_v1` units are bulk-copied unchanged
//     (one cp.async.bulk per row group and K tile, from wherever the job's record lives) and turned
//     into mxf4nvf4 fragments in registers. No tensor-core layout leaks into the record, and no
//     weight is repacked in memory.
//   - Work: a device-built list of (job, 64-column tile) pairs times the matrix's 128-row blocks,
//     walked by a persistent grid, so the pipeline runs on across tiles and experts.
//   - Epilogues receive FP32 accumulators and apply the canonical boundaries of §16.2.

#include "ops/offloaded_sparse_moe/cuda/rg16_fragments.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include "core/device.h"
#include "core/tma_descriptor_staging.cuh"
#include "ops/common/four_over_six.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/expert_lora/expert_lora.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_shared.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::offloaded_moe::wide {

// The activation planes of one call: A4(x) for the gate/up GEMM and A4(h) for the down GEMM, and with
// two-term A4 (W4A16 fast path) the later terms' planes.
struct alignas(128) Descriptors {
    CUtensorMap x_codes;
    CUtensorMap x_scales;
    CUtensorMap h_codes;
    CUtensorMap h_scales;
    CUtensorMap x2_codes;
    CUtensorMap x2_scales;
    CUtensorMap h2_codes;
    CUtensorMap h2_scales;
    CUtensorMap x3_codes;
    CUtensorMap x3_scales;
    CUtensorMap h3_codes;
    CUtensorMap h3_scales;
};

enum class Matrix { GateUp, Down };

// A matrix of an expert record of geometry G (w4a4_expert.h): its 16-row groups, its K blocks and its
// offset in the record. Flash-Next: gate/up 80 x 160, down 160 x 40; Qwen3.5-122B-A10B (the A4 residual
// routes only): gate/up 128 x 192, down 192 x 64.
template <Matrix M, class G = FlashNextExperts>
struct MatrixShape {
    static constexpr int kRowGroups      = M == Matrix::GateUp ? G::kGateUpRowGroups : G::kDownRowGroups;
    static constexpr int kBlocks         = M == Matrix::GateUp ? G::kGateUpBlocks : G::kDownBlocks;
    static constexpr std::size_t kOffset = M == Matrix::GateUp ? 0 : G::kGateUpBytes;
};

// The tile shape follows Nvfp4A4TmaMmaSchedule (128 rows, 128-wide K tiles of two 64-wide MMA
// steps, one producer warp beside the consumers) with a 64-column token tile: an expert sees
// about 20 columns per 1K-token chunk and 80 per 4K chunk, where the dense schedule's 128- or
// 256-token tiles (fixed by its tiled scale layout) would mostly compute padding. Eight consumer
// warps tile it 2 (columns) x 4 (rows); a warp's 32 rows are one 16-intermediate block of h.
struct Schedule {
    static constexpr int kTerms            = 1;            // A4 activation terms per element
    static constexpr int kBlockTokens      = kTileColumns; // 64
    static constexpr int kBlockRows        = 128;
    static constexpr int kRowGroups        = kBlockRows / 16; // 8
    static constexpr int kBlockK           = 128;
    static constexpr int kUnitsPerKTile    = kBlockK / 16; // 8 record units per row group
    static constexpr int kStages           = 3;
    static constexpr int kMinBlocksPerSm   = 2;
    static constexpr int kWarpsTokens      = 2;
    static constexpr int kWarpsRows        = 4;
    static constexpr int kConsumerWarps    = kWarpsTokens * kWarpsRows;
    static constexpr int kConsumerThreads  = kConsumerWarps * 32;
    static constexpr int kProducerThreads  = 32;
    static constexpr int kThreads          = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpTokens       = kBlockTokens / kWarpsTokens; // 32
    static constexpr int kWarpRows         = kBlockRows / kWarpsRows;     // 32
    static constexpr int kMmaTokens        = kWarpTokens / 16;            // 2
    static constexpr int kMmaRows          = kWarpRows / 8;               // 4: lo/hi halves of 2 row groups
    static constexpr int kK64PerStage      = kBlockK / 64;                // 2
    static constexpr int kCodeRowBytes     = kBlockK / 2;                 // 64
    static constexpr int kScaleWordsPerRow = 4;                           // a 16-byte scale box: 2 K tiles
    static constexpr int kUnitRunBytes     = kUnitsPerKTile * static_cast<int>(kUnitBytes); // 1,152
    static constexpr std::uint32_t kStageBytes =
        kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4 + kRowGroups * kUnitRunBytes;
    // Consumer warps compute every 16-column MMA tile of the 64-column token tile, valid or not.
    static constexpr bool kSkipIdleColumns = false;
    // The B scales read from the staged units by each consumer (rg16_fragments), not from a scale table.
    static constexpr bool kScaleTable = false;
    // The persistent CTAs take their work tiles from a shared counter (after Call::pass_tiles) as they get to them, instead of every gridDim.x-th
    // one: they end together, where the tiles' costs differ (a scale-table schedule only). Every output is its own tile's, so its bits
    // do not depend on which CTA computes it.
    static constexpr bool kDynamicTiles = false;

    static_assert(kUnitRunBytes % 16 == 0, "bulk copies move multiples of 16 bytes");
};

// A4 residual (W4A16 fast paths) at expert geometry G: each stage holds every term's activation tile
// beside one weight tile, and two stages (39 KB at two terms, 48 KB at three) keep two CTAs per SM.
// The tile is Flash-Next's measured one (recipe C and FP4-Local: +33-35 % at 32K-64K prefill). At
// Qwen3.5-122B-A10B's geometry it is also the right one:
//   - its K loops are longer (gate/up 24 K tiles, down 8, against 20 and 5), so each work tile's
//     pipeline fill and epilogue are a smaller share; its 16 and 24 row blocks of 128 keep a call's
//     work items in several persistent waves even at 1K-token chunks;
//   - its experts see about 32 columns per 1K chunk and 128 per 4K (256 experts, top 8), so wider
//     token tiles would compute mostly padding, and a 64-column warp tile (twice the weight fragment
//     reuse) needs about 140 registers a thread, past the 112 that two CTAs of 288 threads allow;
//   - a third stage would cost the second CTA (58 KB a CTA at two terms).
// Its consumer warps skip the 16-column MMA tiles past the tile's valid columns (kSkipIdleColumns): at
// 1K-token chunks about half of the tiles' columns are padding, which the outputs never read, so the
// skip removes that tensor work and its fragment loads without changing any output bit. Flash-Next's
// instances keep their qualified and timed code.
template <int Terms, class G = FlashNextExperts>
struct ScheduleResidual : Schedule {
    static_assert(Terms >= 2 && Terms <= kMaxResidualTerms);
    static constexpr int kTerms  = Terms;
    static constexpr int kStages = 2;
    static constexpr std::uint32_t kStageBytes =
        kTerms * (kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4) + kRowGroups * kUnitRunBytes;
    static constexpr bool kSkipIdleColumns = !(G::kHidden == kHidden && G::kIntermediate == kIntermediate);
};

// Schedule Base with a 64-token warp tile (Basalt ebf6928), for calls of kWarpTile64MinColumns columns per
// expert or more on average (wide_expert.h). Four consumer warps each take every column of the 64-column token tile against
// their 32 rows, so each B fragment (rg16_fragments' decode of a row group's staged units) feeds four
// 16-column MMA tiles instead of two: half the B decodes and shared loads per MMA. The stages, the K
// order of every output's MMA chain and so every output bit are Base's; the 160-thread CTA keeps two
// per SM within its shared memory, with registers to spare for the doubled accumulators.
template <class Base>
struct WarpTile64 : Base {
    static constexpr int kWarpsTokens     = 1;
    static constexpr int kWarpsRows       = 4;
    static constexpr int kConsumerWarps   = kWarpsTokens * kWarpsRows;
    static constexpr int kConsumerThreads = kConsumerWarps * 32;
    static constexpr int kThreads         = kConsumerThreads + Base::kProducerThreads;
    static constexpr int kWarpTokens      = Base::kBlockTokens / kWarpsTokens; // 64
    static constexpr int kMmaTokens       = kWarpTokens / 16;                  // 4
    static_assert(Base::kBlockRows / kWarpsRows == Base::kWarpRows, "the warp's rows stay one A4 block of h");
};

// Schedule with the producer warp's scale table (Inkling 2's prompt experts, 2026-11-30). rg16_fragments
// builds a row's four K16 scales of a 64-wide K step from four record units: per row group and step, eight
// broadcast LDS.32 (64 useful bytes in eight shared wavefronts) and six byte_perms in every consumer that reads
// the group (the gate/up kernel ran its LSU pipe at 65 % and its tensor pipe at ~32 %, ncu 2026-11-28). Here the
// producer warp, idle once its copies are issued, waits for each stage, builds those words once into the stage's
// table (1 KB: row group x K64 half x 16 rows) and releases the stage to the consumers on a third barrier; a
// consumer takes its two words with two LDS.32. The words are rg16_fragments' to the bit, so every MMA and every
// output bit is Schedule's. The consumers also skip the 16-column tiles past the tile's valid columns (bit-neutral:
// their accumulators stay zero and are never written). Flash-Next's instances keep Schedule.
struct ScheduleScaleTable : Schedule {
    static constexpr bool kSkipIdleColumns = true;
    static constexpr bool kScaleTable      = true;
};
// ScheduleScaleTable over 128-column token tiles and 192-row weight blocks (Inkling 2's prompt calls of 1,024 columns or more, 2026-12-01):
// half the work tiles of an expert's columns, so half the passes over its weights, and each activation row read once for 192 weight rows
// instead of 128 (12 times over gate/up's 2,304 rows; 256-row tiles read it 9 times but leave 96 registers a thread, 17 warps, and spilled
// in their K loop: the 192-row tiles were 1-2 % faster a call everywhere). Twelve consumer warps of 32 columns x 64 rows (three row warps of 64
// rows, four column warps), one CTA an SM: 13 warps leave 128 registers, and no instance spills. It needs 128-column work tiles and tensor
// maps of 128-row boxes. Every output's MMA sequence is Schedule's, so its bits are.
struct ScheduleWideTall : ScheduleScaleTable {
    // (Below these calls' 1,024 columns the tiles of a call are too few for the counter to pay: 8 columns +2 % with it, 512 -0.2 %.)
    static constexpr bool kDynamicTiles   = true;
    static constexpr int kBlockTokens     = 128;
    static constexpr int kBlockRows       = 192;
    static constexpr int kRowGroups       = kBlockRows / 16; // 12
    static constexpr int kMinBlocksPerSm  = 1;
    static constexpr int kWarpsTokens     = 4;
    static constexpr int kWarpsRows       = 3;
    static constexpr int kConsumerWarps   = kWarpsTokens * kWarpsRows; // 12
    static constexpr int kConsumerThreads = kConsumerWarps * 32;
    static constexpr int kThreads         = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpTokens      = kBlockTokens / kWarpsTokens; // 32
    static constexpr int kMmaTokens       = kWarpTokens / 16;            // 2
    static constexpr int kWarpRows        = kBlockRows / kWarpsRows;     // 64
    static constexpr int kMmaRows         = kWarpRows / 8;               // 8: four row groups
    static constexpr std::uint32_t kStageBytes =
        kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4 + kRowGroups * kUnitRunBytes;
};

// Schedule with the 16-column MMA tiles past a tile's valid columns skipped (bit-neutral: their accumulators stay zero and are
// never stored): Qwen4-35B-A3B's W4A4 calls below kWarpTile64MinColumns columns an expert (2026-12-05, op bench 4,096
// columns -1 %, narrower calls level; at 16,384 the WarpTile64 Schedule stays, 1 % faster than this one's WarpTile64).
// Rejected there against Schedule, each at the same bits (op bench, 4,096 / 16,384 columns): the producer's scale table on
// 64-column tiles (-2 to +2 %), 128-column tiles over 128 rows with the table (8 warps of 64 x 32, one CTA an SM: +17-18 % at
// 4,096; two CTAs spilled: +45 %; 16 warps of 32 x 32: +0.5-2 % at 4,096, -2 to +1 % at 16,384), the same without the table
// (8 warps +4 % / -1 %, 16 warps +0.5 % / +1 %), 128 x 32 warp tiles (two CTAs an SM spilled; one: +40 % / +48 %), and the B
// scales by one 16-byte broadcast load a unit (level with this one).
struct ScheduleA4Skip : Schedule {
    static constexpr bool kSkipIdleColumns = true;
};

// ScheduleScaleTable with Terms A4 terms an element (ScheduleResidual's stages: every term's activation tile beside one weight tile;
// Inkling 2's 8-bit route): 64-column tiles, two stages, two CTAs an SM. An output's MMA sequence (K64 step by step, the terms in order
// within a step) is ScheduleResidual's, so its bits are.
template <int Terms>
struct ScheduleTerms : ScheduleScaleTable {
    static_assert(Terms >= 2 && Terms <= kMaxResidualTerms);
    static constexpr int kTerms  = Terms;
    static constexpr int kStages = 2;
    // Its calls have more than 128 columns (ScheduleTermsNarrow below them), and twice the MMAs a tile: work tiles from the counter.
    static constexpr bool kDynamicTiles = true;
    static constexpr std::uint32_t kStageBytes =
        kTerms * (kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4) + kRowGroups * kUnitRunBytes;
};
// The same arithmetic on 16-column token tiles, for calls of few columns (an expert's job holds one or two columns): a stage's
// activation tiles are a quarter of ScheduleTerms', four stages in flight a CTA, two CTAs an SM (an SM fetches more weight bytes
// ahead), no scale table (a consumer builds its scales from the stage at once). A call of few columns waits on its fetches. Needs
// 16-column work tiles and tensor maps of 16-row boxes.
template <int Terms>
struct ScheduleTermsNarrow : Schedule {
    static_assert(Terms >= 2 && Terms <= kMaxResidualTerms);
    static constexpr int kTerms            = Terms;
    static constexpr int kBlockTokens      = 16;
    static constexpr int kStages           = 4;
    static constexpr int kMinBlocksPerSm   = 2;
    static constexpr int kWarpsTokens      = 1;
    static constexpr int kConsumerWarps    = kWarpsTokens * kWarpsRows; // 4
    static constexpr int kConsumerThreads  = kConsumerWarps * 32;
    static constexpr int kThreads          = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpTokens       = kBlockTokens / kWarpsTokens; // 16
    static constexpr int kMmaTokens        = kWarpTokens / 16;            // 1
    static constexpr bool kSkipIdleColumns = true;
    static constexpr std::uint32_t kStageBytes =
        kTerms * (kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4) + kRowGroups * kUnitRunBytes;
};

// The scale table of a ScheduleScaleTable CTA, after its Storage in dynamic shared memory: words[stage][row group]
// [K64 half][row] is row `row`'s scale bytes of the half's units 0, 2, 1, 3 (rg16_fragments' slot-block order) as
// bytes 0-3; ready[stage] completes when the producer has written the stage's words (one arrival).
template <class S>
struct alignas(128) ScaleTable {
    std::uint32_t words[S::kStages][S::kRowGroups][S::kK64PerStage][16];
    alignas(8) std::uint64_t ready[S::kStages];
};

// A kDynamicTiles CTA's tiles in flight, after its scale table: the producer's lane 0 writes tile n's work index into slot n % 4 before it
// issues the tile's first copies, and the consumers read it once the tile's first stage is full (the mbarrier's release and acquire order
// the two). At most two tiles are in flight (a stage each past the one the consumers read), a fourth slot is never rewritten while it is read. Index -1 ends the
// CTA's tiles.
struct alignas(16) WorkQueue {
    std::int32_t slots[4];
};
template <class S>
inline constexpr bool kDynamicTilesFit = !S::kDynamicTiles || S::kStages <= 3; // slot n + 4 is free once tile n's last stage is consumed

template <class S>
using AccumulatorsOf = float[S::kMmaTokens][S::kMmaRows][4];

template <class S>
struct Storage;

// A schedule's dynamic shared memory: its Storage, then (kScaleTable) the scale table at the next 128-byte boundary.
template <class S>
__host__ __device__ constexpr std::size_t scale_table_offset() {
    return (sizeof(Storage<S>) + 127) / 128 * 128;
}
template <class S>
__host__ __device__ constexpr std::size_t shared_bytes_of() {
    if constexpr (S::kScaleTable) {
        return scale_table_offset<S>() + sizeof(ScaleTable<S>) + (S::kDynamicTiles ? sizeof(WorkQueue) : 0);
    } else {
        return sizeof(Storage<S>);
    }
}

template <class S>
struct Storage {
    alignas(1024) std::uint8_t a_codes[S::kStages][S::kTerms][S::kBlockTokens * S::kCodeRowBytes];
    alignas(128) std::uint32_t a_scales[S::kStages][S::kTerms][S::kBlockTokens * S::kScaleWordsPerRow];
    alignas(128) std::uint8_t b_units[S::kStages][S::kRowGroups * S::kUnitRunBytes];
    alignas(8) std::uint64_t full[S::kStages];
    alignas(8) std::uint64_t empty[S::kStages];
};

// One work tile as the consumer threads see it.
struct TileContext {
    int expert;    // the job's expert
    int first;     // packed row (plane row, dispatch.entries index) of the tile's first column
    int columns;   // valid columns in the tile, 1..64
    int row_block; // 128-row block of the matrix
    int warp_m;    // column half of the tile (32 columns)
    int warp_n;    // a warp's row range of the block (32 rows; 64 in a tall schedule)
    int group;     // lane / 4
    int tig;       // lane % 4
};

// Accumulator acc[m][r][v] of a consumer thread holds column
//   warp_m * 32 + m * 16 + group + (v >= 2 ? 8 : 0)
// of the tile and matrix row
//   row_block * 128 + tile_row(warp_n, r, tig) + (v & 1).
// Rows 2i and 2i + 1 are therefore gate_i and up_i of the gate/up matrix in the same thread.
template <int R = 4>
__device__ __forceinline__ int tile_row(int warp_n, int r, int tig) {
    return (R / 2 * warp_n + (r >> 1)) * 16 + 8 * (r & 1) + 2 * tig;
}

using Accumulators = float[Schedule::kMmaTokens][Schedule::kMmaRows][4];

__device__ __forceinline__ void bulk_load(void* destination, const void* source, std::uint32_t bytes,
                                          std::uint64_t* barrier) {
    // The CTA-local destination form: with a shared::cluster destination ptxas guards every copy with
    // a call to a driver routine for remote CTAs, and the driver then reserves ~14 KB of stack per
    // resident thread (3.3 GiB on 170 SMs) at the kernel's first launch.
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(smem_addr(destination)), "l"(source), "r"(bytes), "r"(smem_addr(barrier))
                 : "memory");
}

template <Matrix M, class Epilogue, class S = Schedule, class G = FlashNextExperts>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void grouped_kernel(
#ifdef _WIN32
    // As in nvfp4_a4_tma_kernel: MSVC cannot pass the over-aligned descriptors by value.
    const Descriptors* descriptors_pointer,
#else
    const __grid_constant__ Descriptors descriptors,
#endif
    const Call call, const std::int32_t pass, const Epilogue epilogue) {
#ifdef _WIN32
    const Descriptors& descriptors = *descriptors_pointer;
#endif
    using Shape                = MatrixShape<M, G>;
    constexpr int kRowBlocks   = Shape::kRowGroups / S::kRowGroups;
    constexpr int kKTiles      = Shape::kBlocks / S::kUnitsPerKTile;
    static_assert(Shape::kRowGroups % S::kRowGroups == 0 && Shape::kBlocks % S::kUnitsPerKTile == 0);
    const CUtensorMap* codes_map[3]  = {M == Matrix::GateUp ? &descriptors.x_codes : &descriptors.h_codes,
                                        M == Matrix::GateUp ? &descriptors.x2_codes : &descriptors.h2_codes,
                                        M == Matrix::GateUp ? &descriptors.x3_codes : &descriptors.h3_codes};
    const CUtensorMap* scales_map[3] = {M == Matrix::GateUp ? &descriptors.x_scales : &descriptors.h_scales,
                                        M == Matrix::GateUp ? &descriptors.x2_scales : &descriptors.h2_scales,
                                        M == Matrix::GateUp ? &descriptors.x3_scales : &descriptors.h3_scales};

    extern __shared__ __align__(1024) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<Storage<S>*>(shared_bytes);
    [[maybe_unused]] auto* table = reinterpret_cast<ScaleTable<S>*>(shared_bytes + scale_table_offset<S>());
    [[maybe_unused]] auto* queue =
        reinterpret_cast<WorkQueue*>(shared_bytes + scale_table_offset<S>() + sizeof(ScaleTable<S>));
    static_assert(kDynamicTilesFit<S>, "the tile queue's four slots serve schedules of at most three stages");
    const int tile_begin = call.pass_tiles[pass];
    const int work       = (call.pass_tiles[pass + 1] - tile_begin) * kRowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S::kStages; ++stage) {
            cta_mbarrier_init(&shared.full[stage], 1);
            cta_mbarrier_init(&shared.empty[stage], S::kConsumerWarps);
            if constexpr (S::kScaleTable) { cta_mbarrier_init(&table->ready[stage], 1); }
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if constexpr (S::kScaleTable) {
        static_assert(S::kStages >= 2, "a stage fills and its table builds while the consumers read another");
        // The producer warp: lane 0 issues each stage's copies as Schedule's producer does; then the whole warp waits
        // for the previous stage's copies, writes its scale words and releases it on `ready` (one stage behind, so
        // the copies of the next stages are always in flight). With two stages it waits for the stage it has just issued:
        // the next one cannot be issued before the consumers release this one's predecessor, so a table one stage behind
        // would leave them waiting for that release and for the table after it.
        constexpr int kBehind = S::kStages > 2 ? 1 : 0;
        if (threadIdx.x < S::kProducerThreads) {
            const int lane = static_cast<int>(threadIdx.x);
#ifdef _WIN32
            if (lane == 0) {
#pragma unroll
                for (int term = 0; term < S::kTerms; ++term) {
                    acquire_staged_tensor_map(codes_map[term]);
                    acquire_staged_tensor_map(scales_map[term]);
                }
            }
#endif
            const auto build = [&](int done) {
                const int stage = done % S::kStages;
                cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(done) / S::kStages) & 1U);
                constexpr int kWords = S::kRowGroups * S::kK64PerStage * 16;
#pragma unroll
                for (int i = lane; i < kWords; i += 32) {
                    const int g = i / (S::kK64PerStage * 16), half = (i / 16) % S::kK64PerStage, row = i % 16;
                    table->words[stage][g][half][row] = rg16_scale_word(
                        shared.b_units[stage] + g * S::kUnitRunBytes + half * 4 * static_cast<int>(kUnitBytes), row);
                }
                // Its reads of the staged units before lane 0's later bulk refill of the stage (as the consumers'
                // before their empty arrival).
                fence_reads_before_async_refill();
                __syncwarp();
                if (lane == 0) { cta_mbarrier_arrive(&table->ready[stage]); }
            };
            int it = 0;
            // The tile after tile `w` (or the first, w < 0) this warp works on: the next of the counter's, or every gridDim.x-th one.
            const auto next_work = [&](int w) {
                if constexpr (S::kDynamicTiles) {
                    std::int32_t* const handed_out = const_cast<std::int32_t*>(call.pass_tiles) + call.passes + 1 + (M == Matrix::GateUp ? 0 : 1);
                    const int next = lane == 0 ? atomicAdd(handed_out, 1) : 0;
                    return static_cast<int>(__shfl_sync(0xFFFFFFFFU, next, 0));
                } else {
                    return w < 0 ? static_cast<int>(blockIdx.x) : w + static_cast<int>(gridDim.x);
                }
            };
            [[maybe_unused]] int slot = 0;
#pragma unroll 1
            for (int w = next_work(-1); w < work; w = next_work(w)) {
                const int tile = tile_begin + w / kRowBlocks, row_block = w % kRowBlocks;
                const int job = call.tiles[2 * tile], column = call.tiles[2 * tile + 1];
                if (call.job_records[job] == nullptr) { continue; } // skipped in step with the consumers
                if constexpr (S::kDynamicTiles) {
                    if (lane == 0) { queue->slots[slot & 3] = w; }
                    ++slot;
                }
                const int row = call.dispatch.offsets[call.dispatch.jobs[job]] + column;
                const std::uint8_t* matrix = call.job_records[job] + Shape::kOffset +
                                             static_cast<std::size_t>(row_block) * S::kRowGroups * Shape::kBlocks *
                                                 kUnitBytes;
#pragma unroll 1
                for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                    const int stage = it % S::kStages;
                    if (lane == 0) {
                        cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                        cta_mbarrier_arrive_expect_tx(&shared.full[stage], S::kStageBytes);
#pragma unroll
                        for (int term = 0; term < S::kTerms; ++term) {
                            detail::nvfp4_tma_load_2d(shared.a_codes[stage][term], codes_map[term],
                                                      k_tile * S::kCodeRowBytes, row, &shared.full[stage]);
                            detail::nvfp4_tma_load_2d(shared.a_scales[stage][term], scales_map[term],
                                                      (k_tile / 2) * 16, row, &shared.full[stage]);
                        }
#pragma unroll
                        for (int g = 0; g < S::kRowGroups; ++g) {
                            bulk_load(shared.b_units[stage] + g * S::kUnitRunBytes,
                                      matrix + (static_cast<std::size_t>(g) * Shape::kBlocks +
                                                static_cast<std::size_t>(k_tile) * S::kUnitsPerKTile) *
                                                   kUnitBytes,
                                      S::kUnitRunBytes, &shared.full[stage]);
                        }
                    }
                    __syncwarp();
                    if (it >= kBehind) { build(it - kBehind); }
                    ++it;
                }
            }
            if (kBehind > 0 && it > 0) { build(it - 1); }
            if constexpr (S::kDynamicTiles) { // the consumers' end: an empty first stage of a tile that is not there
                if (lane == 0) {
                    const int stage = it % S::kStages;
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                    queue->slots[slot & 3] = -1;
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage], 0U);
                }
            }
            return;
        }
    } else if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#ifdef _WIN32
#pragma unroll
            for (int term = 0; term < S::kTerms; ++term) {
                acquire_staged_tensor_map(codes_map[term]);
                acquire_staged_tensor_map(scales_map[term]);
            }
#endif
            int it = 0;
#pragma unroll 1
            for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
                const int tile = tile_begin + w / kRowBlocks, row_block = w % kRowBlocks;
                const int job = call.tiles[2 * tile], column = call.tiles[2 * tile + 1];
                // The stage's unserved record (kErrorUnservedRecord): the narrow passes skip it, so does this one.
                if (call.job_records[job] == nullptr) { continue; }
                const int row = call.dispatch.offsets[call.dispatch.jobs[job]] + column;
                const std::uint8_t* matrix = call.job_records[job] + Shape::kOffset +
                                             static_cast<std::size_t>(row_block) * S::kRowGroups * Shape::kBlocks *
                                                 kUnitBytes;
#pragma unroll 1
                for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
                    const int stage = it % S::kStages;
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage], S::kStageBytes);
#pragma unroll
                    for (int term = 0; term < S::kTerms; ++term) {
                        detail::nvfp4_tma_load_2d(shared.a_codes[stage][term], codes_map[term],
                                                  k_tile * S::kCodeRowBytes, row, &shared.full[stage]);
                        // A 16-byte scale box covers two K tiles; each tile loads its own copy.
                        detail::nvfp4_tma_load_2d(shared.a_scales[stage][term], scales_map[term], (k_tile / 2) * 16,
                                                  row, &shared.full[stage]);
                    }
#pragma unroll
                    for (int g = 0; g < S::kRowGroups; ++g) {
                        bulk_load(shared.b_units[stage] + g * S::kUnitRunBytes,
                                  matrix + (static_cast<std::size_t>(g) * Shape::kBlocks +
                                            static_cast<std::size_t>(k_tile) * S::kUnitsPerKTile) *
                                               kUnitBytes,
                                  S::kUnitRunBytes, &shared.full[stage]);
                    }
                }
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - S::kProducerThreads;
    const int lane = consumer & 31, warp = consumer >> 5;
    TileContext ctx{};
    ctx.warp_m = warp / S::kWarpsRows;
    ctx.warp_n = warp % S::kWarpsRows;
    ctx.group  = lane >> 2;
    ctx.tig    = lane & 3;
    // The A fragment and scale lanes of nvfp4_a4_tma_kernel.
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);

    int it = 0;
    [[maybe_unused]] int slot = 0;
#pragma unroll 1
    for (int w = static_cast<int>(blockIdx.x); S::kDynamicTiles || w < work; w += static_cast<int>(gridDim.x)) {
        if constexpr (S::kDynamicTiles) { // the producer's tile n is in flight once its first stage is full
            cta_mbarrier_wait(&shared.full[it % S::kStages], (static_cast<unsigned>(it) / S::kStages) & 1U);
            w = queue->slots[slot++ & 3];
            if (w < 0) { break; }
        }
        const int tile = tile_begin + w / kRowBlocks;
        ctx.row_block  = w % kRowBlocks;
        const int job = call.tiles[2 * tile], column = call.tiles[2 * tile + 1];
        // The stage's unserved record (kErrorUnservedRecord): skipped in step with the producer above.
        if constexpr (!S::kDynamicTiles) {
            if (call.job_records[job] == nullptr) { continue; }
        }
        ctx.expert    = call.dispatch.jobs[job];
        const int begin = call.dispatch.offsets[ctx.expert];
        ctx.first       = begin + column;
        ctx.columns     = min(S::kBlockTokens, call.dispatch.offsets[ctx.expert + 1] - ctx.first);
        // The warp's 16-column MMA tiles that hold a valid column (warp-uniform): all of them, or with
        // kSkipIdleColumns those before the tile's last valid column. A skipped tile's accumulators stay
        // zero and its columns are never written (the epilogues stop at ctx.columns).
        const int live_mma = S::kSkipIdleColumns
                                 ? min(max(ctx.columns - ctx.warp_m * S::kWarpTokens + 15, 0) / 16, S::kMmaTokens)
                                 : S::kMmaTokens;

        AccumulatorsOf<S> acc = {};
#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile, ++it) {
            const int stage = it % S::kStages;
            cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
            if constexpr (S::kScaleTable) {
                cta_mbarrier_wait(&table->ready[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
            }
#pragma unroll
            for (int local_k64 = 0; local_k64 < S::kK64PerStage; ++local_k64) {
                if (live_mma == 0) { break; } // an idle warp only releases the stage
                unsigned a_fragments[S::kTerms][S::kMmaTokens][4];
                unsigned a_scales[S::kTerms][S::kMmaTokens];
#pragma unroll
                for (int term = 0; term < S::kTerms; ++term) {
#pragma unroll
                    for (int mma_m = 0; mma_m < S::kMmaTokens; ++mma_m) {
                        if (mma_m >= live_mma) { continue; }
                        const int row          = ctx.warp_m * S::kWarpTokens + mma_m * 16 + a_row_offset;
                        const int logical_byte = local_k64 * 32 + a_column_byte;
                        const int physical_byte = ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                        ldmatrix_x4(a_fragments[term][mma_m][0], a_fragments[term][mma_m][1], a_fragments[term][mma_m][2],
                                    a_fragments[term][mma_m][3],
                                    smem_addr(shared.a_codes[stage][term] + row * S::kCodeRowBytes + physical_byte));
                        const int scale_row = ctx.warp_m * S::kWarpTokens + mma_m * 16 + sfa_row;
                        a_scales[term][mma_m] = shared.a_scales[stage][term][scale_row * S::kScaleWordsPerRow +
                                                                             (k_tile & 1) * 2 + local_k64];
                    }
                }
                // A tall tile (kMmaRows 8): a row group's B fragments and MMAs together, so one group's are live, not four's.
                // Each accumulator still takes the step's terms in order (the K order of Schedule's MMA chain).
                if constexpr (S::kMmaRows > 4) {
#pragma unroll
                    for (int g = 0; g < S::kMmaRows / 2; ++g) {
                        unsigned b_fragments[2][2], b_scales[2];
                        const std::uint8_t* units = shared.b_units[stage] + ((S::kMmaRows / 2) * ctx.warp_n + g) * S::kUnitRunBytes +
                                                    local_k64 * 4 * static_cast<int>(kUnitBytes);
                        static_assert(S::kScaleTable, "the tall tiles take the scale table");
                        rg16_codes(units, ctx.group, ctx.tig, b_fragments[0], b_fragments[1]);
                        const std::uint32_t* words = table->words[stage][(S::kMmaRows / 2) * ctx.warp_n + g][local_k64];
                        b_scales[0] = words[ctx.group];
                        b_scales[1] = words[ctx.group + 8];
#pragma unroll
                        for (int term = 0; term < S::kTerms; ++term) {
#pragma unroll
                            for (int mma_m = 0; mma_m < S::kMmaTokens; ++mma_m) {
                                if (mma_m >= live_mma) { continue; }
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    mma_nvfp4_e4m3(acc[mma_m][2 * g + r][0], acc[mma_m][2 * g + r][1], acc[mma_m][2 * g + r][2],
                                                   acc[mma_m][2 * g + r][3], a_fragments[term][mma_m][0],
                                                   a_fragments[term][mma_m][1], a_fragments[term][mma_m][2],
                                                   a_fragments[term][mma_m][3], b_fragments[r][0], b_fragments[r][1],
                                                   a_scales[term][mma_m], b_scales[r]);
                                }
                            }
                        }
                    }
                } else {
                unsigned b_fragments[S::kMmaRows][2];
                unsigned b_scales[S::kMmaRows];
#pragma unroll
                for (int g = 0; g < S::kMmaRows / 2; ++g) {
                    const std::uint8_t* units = shared.b_units[stage] + ((S::kMmaRows / 2) * ctx.warp_n + g) * S::kUnitRunBytes +
                                                local_k64 * 4 * static_cast<int>(kUnitBytes);
                    if constexpr (S::kScaleTable) {
                        rg16_codes(units, ctx.group, ctx.tig, b_fragments[2 * g], b_fragments[2 * g + 1]);
                        const std::uint32_t* words = table->words[stage][(S::kMmaRows / 2) * ctx.warp_n + g][local_k64];
                        b_scales[2 * g]     = words[ctx.group];
                        b_scales[2 * g + 1] = words[ctx.group + 8];
                    } else {
                        rg16_fragments(units, ctx.group, ctx.tig, b_fragments[2 * g], b_fragments[2 * g + 1],
                                       b_scales[2 * g], b_scales[2 * g + 1]);
                    }
                }
#pragma unroll
                for (int term = 0; term < S::kTerms; ++term) {
#pragma unroll
                    for (int mma_m = 0; mma_m < S::kMmaTokens; ++mma_m) {
                        if (mma_m >= live_mma) { continue; }
#pragma unroll
                        for (int r = 0; r < S::kMmaRows; ++r) {
                            mma_nvfp4_e4m3(acc[mma_m][r][0], acc[mma_m][r][1], acc[mma_m][r][2], acc[mma_m][r][3],
                                           a_fragments[term][mma_m][0], a_fragments[term][mma_m][1],
                                           a_fragments[term][mma_m][2], a_fragments[term][mma_m][3], b_fragments[r][0],
                                           b_fragments[r][1], a_scales[term][mma_m], b_scales[r]);
                        }
                    }
                }
                }
            }
            fence_reads_before_async_refill(); // the shared reads before the TMA and bulk refills
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
        }
        // Registers and global memory only, so the producer already fills the next tile's stages.
        epilogue(acc, ctx);
    }
}

// ------------------------------------------------------------------------------------- epilogues

// SwiGLU of the gate/up tile and A4 of h with the down input scale, into the entry's h row. The
// four lanes of a group hold the 16 intermediates of one h block for a column (lane tig: block
// elements tig, 4 + tig, 8 + tig, 12 + tig), so the block maximum and the code bytes are formed
// with two shuffles each, and lane tig owns code bytes tig and 4 + tig of the plane layout.
// Every epilogue takes a warp's T 16-column MMA tiles (T = 2: Schedule's; 4: WarpTile64's). G is the bank's
// geometry (a4_shape): the h row stride and code bytes of W4A4Planes<G>.
template <class G = FlashNextExperts, bool kLora = false>
struct GateUpEpilogue {
    const ExpertScales* scales;
    std::uint8_t* h_plane;
    ExpertLoraHook lora{}; // with kLora
    const std::int32_t* entries = nullptr;
    // Qwen4-35B-A3B's instances: the A4(h) encoders on the conversion instructions, and no epilogue for a 16-column MMA tile
    // past the tile's valid columns (its outputs are never stored). The same bytes; Flash-Next's instances keep their
    // qualified and timed code.
    static constexpr bool kConversionEncoders =
        G::kHidden == Qwen4_35BExperts::kHidden && G::kIntermediate == Qwen4_35BExperts::kIntermediate;

    template <int T>
    __device__ __forceinline__ void operator()(float (&acc)[T][Schedule::kMmaRows][4], const TileContext& ctx) const {
        using S               = Schedule;
        const ExpertScales sc = scales[ctx.expert];
        const int block       = ctx.row_block * 4 + ctx.warp_n;
        const int position    = plane_block(block);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            if (kConversionEncoders && ctx.warp_m * 16 * T + m * 16 >= ctx.columns) { continue; } // warp-uniform
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                std::uint16_t h[S::kMmaRows];
                float amax = 0.0F;
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const std::uint16_t gate = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half], sc.alpha_gate));
                    const std::uint16_t up = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half + 1], sc.alpha_up));
                    if constexpr (kLora) {
                        h[r] = column < ctx.columns ? expert_lora::swiglu<true>(lora, entries[ctx.first + column],
                                                                                (ctx.row_block * S::kBlockRows + tile_row(ctx.warp_n, r, ctx.tig)) / 2, gate, up)
                                                    : std::uint16_t{0};
                    } else {
                        h[r] = canon::swiglu_bf16(gate, up);
                    }
                    const float a  = canon::f32_from_bits(canon::f32_bits(canon::bf16_to_f32(h[r])) & 0x7FFFFFFFU);
                    amax           = a > amax ? a : amax;
                }
#pragma unroll
                for (int offset = 1; offset <= 2; offset <<= 1) {
                    const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
                    amax              = other > amax ? other : amax;
                }
                std::uint8_t scale;
                unsigned low, high;
                if constexpr (kConversionEncoders) {
                    // canon::a4_scale_word and a4_code with their E4M3 and E2M1 encoders on the conversion instructions
                    // (canon::e4m3_hw, e2m1_pair: the same codes for every non-NaN binary32, tests/ops/test_w4a4_sparse_moe.cu),
                    // a NaN taking the canonical encoders' codes (E4M3 0x7F; E2M1 7 with its sign).
                    const float q = canon::div_rn(amax, canon::mul_rn(6.0F, sc.input_down));
                    scale         = q != q ? std::uint8_t{0x7F} : canon::e4m3_hw(q < 448.0F ? q : 448.0F);
                    low = high = 0;
                    if (canon::e4m3_scaled(scale) != 0) {
                        const float d = canon::mul_rn(canon::e4m3_value(scale), sc.input_down);
                        unsigned c[S::kMmaRows];
#pragma unroll
                        for (int r = 0; r < S::kMmaRows; ++r) { c[r] = 0; }
#pragma unroll
                        for (int r = 0; r < S::kMmaRows; r += 2) {
                            const float v0 = canon::div_rn(canon::bf16_to_f32(h[r]), d);
                            const float v1 = canon::div_rn(canon::bf16_to_f32(h[r + 1]), d);
                            unsigned pair  = canon::e2m1_pair(v0, v1);
                            if (v0 != v0) { pair = (pair & 0xF0U) | 7U | ((canon::f32_bits(v0) >> 28) & 8U); }
                            if (v1 != v1) { pair = (pair & 0x0FU) | ((7U | ((canon::f32_bits(v1) >> 28) & 8U)) << 4); }
                            c[r] = pair;
                        }
                        low  = c[0] << (8 * ctx.tig);
                        high = c[2] << (8 * ctx.tig);
                    }
                } else {
                    scale = canon::a4_scale_word(amax, sc.input_down);
                    unsigned code[S::kMmaRows] = {};
                    if (canon::e4m3_scaled(scale) != 0) {
#pragma unroll
                        for (int r = 0; r < S::kMmaRows; ++r) {
                            code[r] = canon::a4_code(canon::bf16_to_f32(h[r]), scale, sc.input_down);
                        }
                    }
                    low  = (code[0] | (code[1] << 4)) << (8 * ctx.tig);
                    high = (code[2] | (code[3] << 4)) << (8 * ctx.tig);
                }
#pragma unroll
                for (int offset = 1; offset <= 2; offset <<= 1) {
                    low |= __shfl_xor_sync(0xFFFFFFFFU, low, offset);
                    high |= __shfl_xor_sync(0xFFFFFFFFU, high, offset);
                }
                if (ctx.tig == 0 && column < ctx.columns) {
                    std::uint8_t* row = h_plane + static_cast<std::size_t>(ctx.first + column) * W4A4Planes<G>::kHRowStride;
                    *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(low, high);
                    row[A4Planes<G>::kHCodeBytes + position] = scale;
                }
            }
        }
    }
};

// y = bf16_rn(acc * alpha_down) into the entry's output column (G::kHidden rows).
template <class G = FlashNextExperts>
struct DownEpilogue {
    const ExpertScales* scales;
    const std::int32_t* entries;
    std::uint16_t* outputs;

    template <int T>
    __device__ __forceinline__ void operator()(float (&acc)[T][Schedule::kMmaRows][4], const TileContext& ctx) const {
        using S           = Schedule;
        const float alpha = scales[ctx.expert].alpha_down;
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                if (column >= ctx.columns) { continue; }
                std::uint16_t* out = outputs + static_cast<std::size_t>(entries[ctx.first + column]) * G::kHidden +
                                     ctx.row_block * S::kBlockRows;
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const std::uint32_t y0 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half], alpha));
                    const std::uint32_t y1 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half + 1], alpha));
                    *reinterpret_cast<std::uint32_t*>(out + tile_row(ctx.warp_n, r, ctx.tig)) = y0 | (y1 << 16);
                }
            }
        }
    }
};

// In the place of the hook in an epilogue without an adapter.
struct NoExpertLora {
    NoExpertLora() = default;
    __host__ __device__ explicit(false) NoExpertLora(const ExpertLoraHook&) {}
};

// Two-term A4 (W4A16 fast path) at expert geometry G: the accumulators are in units of the row scale,
// so the gate/up outputs are bf16_rn(acc * row_scale(token) * alpha), h = swiglu_bf16(gate, up) is
// written as the entry's BF16 h row (the A16 h_rows layout), and its terms are formed by a separate
// pass. An entry's token is entry_column (a shared-expert job's entries follow the routed ones).
template <class G = FlashNextExperts, bool kLora = false>
struct GateUpEpilogueResidual {
    const ExpertScales* scales;
    const std::int32_t* entries;
    const float* x_row_scale; // per token
    std::uint8_t* h_rows;
    int top_k;
    int shared_first; // MoeDispatch::shared_first (0x7FFFFFFF: routed entries only)
    // The hook only where it is used: carried along, it cost the instances without an adapter registers.
    std::conditional_t<kLora, ExpertLoraHook, NoExpertLora> lora{};

    template <int T>
    __device__ __forceinline__ void operator()(float (&acc)[T][Schedule::kMmaRows][4], const TileContext& ctx) const {
        using S               = Schedule;
        const ExpertScales sc = scales[ctx.expert];
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                if (column >= ctx.columns) { continue; }
                const int entry = ctx.first + column;
                const float rs  = x_row_scale[entry_column(entries[entry], top_k, shared_first)];
                auto* h = reinterpret_cast<std::uint16_t*>(h_rows + static_cast<std::size_t>(entry) *
                                                                        A16Planes<G>::kHRowBytes);
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const std::uint16_t gate =
                        canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(acc[m][r][2 * half], rs), sc.alpha_gate));
                    const std::uint16_t up =
                        canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(acc[m][r][2 * half + 1], rs), sc.alpha_up));
                    if constexpr (kLora) {
                        const int k = (ctx.row_block * S::kBlockRows + tile_row(ctx.warp_n, r, ctx.tig)) / 2;
                        h[k]        = expert_lora::swiglu<true>(lora, entries[entry], k, gate, up);
                    } else {
                        h[(ctx.row_block * S::kBlockRows + tile_row(ctx.warp_n, r, ctx.tig)) / 2] = canon::swiglu_bf16(gate, up);
                    }
                }
            }
        }
    }
};

// y = bf16_rn(acc * row_scale(entry's h) * alpha_down) into the entry's output column (G::kHidden rows).
template <class G = FlashNextExperts>
struct DownEpilogueResidual {
    const ExpertScales* scales;
    const std::int32_t* entries;
    const float* h_row_scale; // per entry
    std::uint16_t* outputs;

    template <int T>
    __device__ __forceinline__ void operator()(float (&acc)[T][Schedule::kMmaRows][4], const TileContext& ctx) const {
        using S           = Schedule;
        const float alpha = scales[ctx.expert].alpha_down;
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                if (column >= ctx.columns) { continue; }
                const float rs     = h_row_scale[ctx.first + column];
                std::uint16_t* out = outputs + static_cast<std::size_t>(entries[ctx.first + column]) * G::kHidden +
                                     ctx.row_block * S::kBlockRows;
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const std::uint32_t y0 = canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(acc[m][r][2 * half], rs), alpha));
                    const std::uint32_t y1 =
                        canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(acc[m][r][2 * half + 1], rs), alpha));
                    *reinterpret_cast<std::uint32_t*>(out + tile_row(ctx.warp_n, r, ctx.tig)) = y0 | (y1 << 16);
                }
            }
        }
    }
};

// ------------------------------------------------------------------------------------ launching

[[nodiscard]] int persistent_ctas();

template <Matrix M, class S = Schedule, class G = FlashNextExperts, class Epilogue>
void launch(const Call& call, std::int32_t pass, const Epilogue& epilogue, cudaStream_t stream) {
    constexpr int bytes = static_cast<int>(shared_bytes_of<S>());
    // Static: MSVC 2022 rejects the lambda's use of an automatic constexpr local (C2326).
    static constexpr auto kernel = grouped_kernel<M, Epilogue, S, G>;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    const int dynamic = detail::prepare_dynamic_shared<bytes, kernel, true>();
    // The dispatch zeroes the tile counters of one pass (the words after its tile range).
    if (S::kDynamicTiles && call.passes != 1) { throw std::logic_error("wide experts: the tile counters serve calls of one pass"); }
    // One resident wave of this schedule's CTAs (persistent_ctas() counts Schedule's).
    const int ctas = persistent_ctas() / Schedule::kMinBlocksPerSm * S::kMinBlocksPerSm;
#ifdef _WIN32
    kernel<<<ctas, S::kThreads, dynamic, stream>>>(static_cast<const Descriptors*>(call.descriptors), call, pass, epilogue);
#else
    kernel<<<ctas, S::kThreads, dynamic, stream>>>(*static_cast<const Descriptors*>(call.descriptors), call, pass, epilogue);
#endif
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::offloaded_moe::wide
