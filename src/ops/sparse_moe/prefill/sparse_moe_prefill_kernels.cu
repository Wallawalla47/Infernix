#include "core/weight.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/common/rowsplit_ring.cuh"
#include "ops/linear/common/rowsplit_ring_linear.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q5/q5_ring_codec.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "ops/linear/q6/q6_ring_codec.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"
#include "infernix/ops/expert_lora.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/sparse_moe_route.cuh"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr int kHidden       = 2048;
constexpr int kExperts      = 256;
constexpr int kRouterRows   = 257;
constexpr int kTopK         = 8;
constexpr int kIntermediate = 512;

constexpr int kRouterBM      = 16;
constexpr int kRouterBN      = 64;
constexpr int kRouterBK      = 64;
constexpr int kRouterStages  = 2;
constexpr int kRouterWarps   = 8;
constexpr int kRouterThreads = 32 * kRouterWarps;

__global__ __launch_bounds__(kRouterThreads, 2) void sparse_moe_prefill_router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ scores, int tokens) {
    __shared__ __align__(16) __nv_bfloat16 Ws[kRouterStages][kRouterBM * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 Xs[kRouterStages][kRouterBN * kRouterBK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row0   = static_cast<int>(blockIdx.x) * kRouterBM;
    const int token0 = static_cast<int>(blockIdx.y) * kRouterBN;

    float acc[4] = {};

    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * kRouterBK;
        for (int item = tid; item < kRouterBM * (kRouterBK / 8); item += kRouterThreads) {
            const int row   = item / (kRouterBK / 8);
            const int k8    = item - row * (kRouterBK / 8);
            const int rr    = row0 + row;
            auto* dst       = &Ws[stage][row * kRouterBK + gemm_swz64(row, k8 * 8)];
            const auto* src = weight +
                              static_cast<std::int64_t>(rr < kRouterRows ? rr : 0) * kHidden + k0 +
                              k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, rr < kRouterRows ? 16 : 0);
        }
        for (int item = tid; item < kRouterBN * (kRouterBK / 8); item += kRouterThreads) {
            const int col = item / (kRouterBK / 8);
            const int k8  = item - col * (kRouterBK / 8);
            const int tt  = token0 + col;
            auto* dst     = &Xs[stage][col * kRouterBK + gemm_swz64(col, k8 * 8)];
            const auto* src =
                x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * kHidden + k0 + k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, tt < tokens ? 16 : 0);
        }
    };

#pragma unroll
    for (int stage = 0; stage < kRouterStages; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int kt = 0; kt < kHidden / kRouterBK; ++kt) {
        const int stage = kt & 1;
        cp_wait<kRouterStages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < kRouterBK / 16; ++ki) {
            unsigned af[4];
            unsigned bf[2];
            const int arow = a_rowoff;
            const int acol = ki * 16 + a_coloff;
            const int brow = warp * 8 + b_rin;
            const int bcol = ki * 16 + b_koff;
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(&Ws[stage][arow * kRouterBK + gemm_swz64(arow, acol)]));
            ldmatrix_x2(bf[0], bf[1],
                        smem_addr(&Xs[stage][brow * kRouterBK + gemm_swz64(brow, bcol)]));
            mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
        }

        __syncthreads();
        const int next = kt + kRouterStages;
        if (next < kHidden / kRouterBK) { stage_inputs(stage, next); }
        cp_commit();
    }
    cp_wait<0>();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int r0  = row0 + gid;
    const int r1  = r0 + 8;
    const int c0  = token0 + warp * 8 + 2 * lid;
    const int c1  = c0 + 1;
    if (r0 < kRouterRows && c0 < tokens) {
        scores[static_cast<std::int64_t>(c0) * kSparseMoeRouterScoreRows + r0] = acc[0];
    }
    if (r0 < kRouterRows && c1 < tokens) {
        scores[static_cast<std::int64_t>(c1) * kSparseMoeRouterScoreRows + r0] = acc[1];
    }
    if (r1 < kRouterRows && c0 < tokens) {
        scores[static_cast<std::int64_t>(c0) * kSparseMoeRouterScoreRows + r1] = acc[2];
    }
    if (r1 < kRouterRows && c1 < tokens) {
        scores[static_cast<std::int64_t>(c1) * kSparseMoeRouterScoreRows + r1] = acc[3];
    }
}

__global__ void sparse_moe_prefill_select_count_kernel(const float* __restrict__ scores,
                                                       int* __restrict__ ids,
                                                       float* __restrict__ alpha,
                                                       float* __restrict__ shared_scale,
                                                       int* __restrict__ local_rank,
                                                       int* __restrict__ tile_counts, int tokens) {
    __shared__ int counts[kExperts];
    __shared__ float selected_logits[kSparseMoeRouteTileTokens][kTopK];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < kExperts) { counts[tid] = 0; }
    __syncthreads();

    const int token = static_cast<int>(blockIdx.x) * kSparseMoeRouteTileTokens + warp;
    if (token < tokens) {
        sparse_moe_select_top8_warp(scores + static_cast<std::int64_t>(token) *
                                                 kSparseMoeRouterScoreRows,
                                    ids + token * kTopK, alpha + token * kTopK,
                                    shared_scale + token, selected_logits[warp]);
        __syncwarp();
        if (lane == 0) {
#pragma unroll
            for (int rank = 0; rank < kTopK; ++rank) {
                const int assignment   = token * kTopK + rank;
                local_rank[assignment] = atomicAdd(&counts[ids[assignment]], 1);
            }
        }
    }
    __syncthreads();
    if (tid < kExperts) {
        tile_counts[static_cast<std::int64_t>(blockIdx.x) * kExperts + tid] = counts[tid];
    }
}

__global__ void sparse_moe_prefill_scan_kernel(const int* __restrict__ tile_counts,
                                               int* __restrict__ tile_bases,
                                               int* __restrict__ expert_offsets,
                                               int* __restrict__ route_job_experts,
                                               int* __restrict__ route_job_columns,
                                               int* __restrict__ route_job_count, int route_tiles,
                                               int job_bn, int tokens, bool adaptive) {
    __shared__ int scan[kExperts];
    const int expert = static_cast<int>(threadIdx.x);
    int count        = 0;
    for (int tile = 0; tile < route_tiles; ++tile) {
        count += tile_counts[static_cast<std::int64_t>(tile) * kExperts + expert];
    }
    scan[expert] = count;
    __syncthreads();

#pragma unroll
    for (int offset = 1; offset < kExperts; offset <<= 1) {
        const int add = expert >= offset ? scan[expert - offset] : 0;
        __syncthreads();
        scan[expert] += add;
        __syncthreads();
    }

    const int base         = expert == 0 ? 0 : scan[expert - 1];
    expert_offsets[expert] = base;
    if (expert == kExperts - 1) { expert_offsets[kExperts] = scan[expert]; }

    int cursor = base;
    for (int tile = 0; tile < route_tiles; ++tile) {
        const std::int64_t index = static_cast<std::int64_t>(tile) * kExperts + expert;
        tile_bases[index]        = cursor;
        cursor += tile_counts[index];
    }

    // Reuse scan only after every expert has consumed the assignment prefix.
    __syncthreads();
    scan[expert] = (count + job_bn - 1) / job_bn;
    __syncthreads();
#pragma unroll
    for (int offset = 1; offset < kExperts; offset <<= 1) {
        const int add = expert >= offset ? scan[expert - offset] : 0;
        __syncthreads();
        scan[expert] += add;
        __syncthreads();
    }
    const int touched   = __syncthreads_count(count > 0);
    const int job_begin = expert == 0 ? 0 : scan[expert - 1];
    const int jobs      = (count + job_bn - 1) / job_bn;
    for (int job = 0; job < jobs; ++job) {
        route_job_experts[job_begin + job] = expert;
        route_job_columns[job_begin + job] = job * job_bn;
    }
    if (expert == kExperts - 1) {
        const int jobs = scan[expert];
        // Above 3.5 grouped jobs per token, fixed token work wins by avoiding sparse expert tiles.
        route_job_count[0] = adaptive && jobs * 2 > 7 * tokens ? -jobs : jobs;
        route_job_count[1] = touched;
    }
}

template <bool Adaptive>
__global__ void
sparse_moe_prefill_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                 const int* __restrict__ local_rank, int* __restrict__ packed_index,
                                 const int* __restrict__ tile_bases,
                                 __nv_bfloat16* __restrict__ gathered,
                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment = static_cast<int>(blockIdx.x);
    const int token      = assignment / kTopK;
    const int expert     = ids[assignment];
    const int tile       = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    const int k       = static_cast<int>(threadIdx.x) * 8;
    const uint4 value = load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
    store_vec(gathered + static_cast<std::int64_t>(packed) * kHidden + k, value);
    if (threadIdx.x == 0) { packed_index[assignment] = packed; }
}

// Publishes the packed-column map without moving activations. One thread per assignment, so
// unlike the gather it reads the tile-local rank and writes the inverse map from the same
// thread and never has the two live in one buffer.
template <bool Adaptive>
__global__ void
sparse_moe_prefill_index_kernel(const int* __restrict__ ids, const int* __restrict__ local_rank,
                                int* __restrict__ packed_index, const int* __restrict__ tile_bases,
                                int* __restrict__ packed_token, int assignments,
                                const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (assignment >= assignments) { return; }
    const int token  = assignment / kTopK;
    const int expert = ids[assignment];
    const int tile   = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    packed_index[assignment] = packed;
    packed_token[packed]     = token;
}

// Each packed column's expert and token, for an adapter's terms.
__global__ void sparse_moe_prefill_packed_entries_kernel(const int* __restrict__ ids, const int* __restrict__ packed_index, int* __restrict__ packed_ids,
                                                         int* __restrict__ packed_token, int assignments) {
    const int assignment = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (assignment >= assignments) { return; }
    const int packed     = packed_index[assignment];
    packed_ids[packed]   = ids[assignment];
    packed_token[packed] = assignment / kTopK;
}

// SiLU(gate) up of row `row` in activation column `column`, with an adapter's terms (BF16 [columns][2 I], null: none) on both sums first.
template <bool Lora>
__device__ __forceinline__ float activate(const std::uint16_t* terms, std::int64_t column, int row, float gate, float up) {
    if constexpr (Lora) {
        if (terms != nullptr) {
            const std::uint16_t* own = terms + column * (2 * kIntermediate) + row;
            gate += __uint_as_float(static_cast<std::uint32_t>(own[0]) << 16);
            up += __uint_as_float(static_cast<std::uint32_t>(own[kIntermediate]) << 16);
        }
    }
    return silu(gate) * up;
}

constexpr int kExpertBM     = 64;
constexpr int kExpertBN     = 64;
constexpr int kExpertBK     = 64;
constexpr int kExpertStages = 2;
// The narrow routed gate/up walks 32 k-tiles per job and stages a 32-column B tile, so six
// stages still fit the 48 KiB static shared limit (49 152 B exactly). The routed down walks
// 8 tiles and the wide plan stages 64 columns; neither has room or reason for more, so both
// keep the two-stage default.
constexpr int kGateUpNarrowStages = 6;
constexpr int kExpertWarps        = 8;
constexpr int kExpertThreads      = 32 * kExpertWarps;
// Upper bound on the persistent grid. The routed GEMMs stride their work list by gridDim.x,
// so any positive grid is correct. This is a queued CTA budget, not simultaneous residency.
constexpr int kPrefillQueuedCtasPerSm = 32;

// The narrow routed gate/up ships in both depths and the route picks one. A job is one nonempty
// column tile of one expert, so more than one job per touched expert means an expert's rows
// outgrow a tile and its neighbouring jobs re-read the weights it already pulled in. Those reads
// hit L2, there is no latency left to hide, and the deep pipeline is left paying its 24 KiB of
// extra shared memory, which cuts the blocks resident on an SM from three to two. Both counts
// are built on the device by the scan, so the choice is made there: both shapes are launched
// over the same work list and each leaves at once unless the route picked it. The adaptive path
// below already dispatches off this same counter.
enum class GateUpRoute { Any, Spread, Packed };
// Where the two depths swap is measured, and it is measured on the server rather than on the
// operator fixture, because the two disagree by about six times. A round-robin fixture that
// walks the ratio continuously from 1.0 to 2.0 puts the crossing at 1.56 to 1.58 with a warm
// L2 and at 1.68 to 1.95 with a cold one, over expert counts 64, 96, 128 and 176. The server
// sits on the cold side: sweeping the threshold through the product at 1.5, 1.5625, 1.625,
// 1.75 and 2.0, prefill is fastest at 7/4, and the two warm-cache candidates are the worst of
// the five. Against 2/1 the move is worth 0.10 to 0.17 points of server prefill on prompts below
// the wide-plan bound, over two four-pass runs, against +0.01 to +0.02 above it, which is the
// null control the same runs carry.
constexpr int kGateUpDeepJobsNum = 7;
constexpr int kGateUpDeepJobsDen = 4;

// RingTails: the job list holds 128-column jobs (the staging-ring plan below) and this kernel takes only those of at
// most ExpertBN columns; the ring kernel takes the rest.
template <int ExpertWarps, int ExpertBN, int Stages = kExpertStages,
          GateUpRoute Route = GateUpRoute::Any, bool RingTails = false, bool Lora = false>
__global__ __launch_bounds__(ExpertWarps * 32, 3) void sparse_moe_prefill_q4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ expert_offsets, const int* __restrict__ route_job_experts,
    const int* __restrict__ route_job_columns, const int* __restrict__ route_job_count,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation, const std::uint16_t* __restrict__ terms) {
    if constexpr (Route != GateUpRoute::Any) {
        const bool spread =
            route_job_count[0] * kGateUpDeepJobsDen < kGateUpDeepJobsNum * route_job_count[1];
        if (spread != (Route == GateUpRoute::Spread)) { return; }
    }
    constexpr int ExpertThreads = ExpertWarps * 32;
    constexpr int GroupsPerRow  = kHidden / 64;
    constexpr int WarpCols      = ExpertBN / ExpertWarps;
    constexpr int WarpNT        = WarpCols / 8;
    constexpr int StageChunks   = kExpertBK / 8;
    constexpr int StageIters    = ExpertBN * StageChunks / ExpertThreads;
    static_assert(ExpertBN % ExpertWarps == 0 && WarpCols % 8 == 0);
    static_assert(StageIters * ExpertThreads == ExpertBN * StageChunks,
                  "the staging loop is unrolled, so every thread must take the same column count");
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[Stages][ExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[Stages][kExpertBM * 32];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * GroupsPerRow * 2];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int a_mat          = lane >> 3;
    const int a_rin          = lane & 7;
    const int a_rowoff       = a_rin + ((a_mat & 1) << 3);
    const int a_coloff       = (a_mat >> 1) << 3;
    const int b_rin          = lane & 7;
    const int b_koff         = ((lane >> 3) & 1) << 3;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
    constexpr int row_blocks = kIntermediate / (kExpertBM / 2);
    const int total_work     = *route_job_count * row_blocks;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / row_blocks;
        const int row_block   = work - route_job * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int logical0    = row_block * (kExpertBM / 2);
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < ExpertBN ? count - column_base : ExpertBN;
        if constexpr (RingTails) {
            if (count - column_base > ExpertBN) { continue; }
        }
        // A thread stages the same columns of all kHidden / kExpertBK tiles, so it resolves their
        // rows once for the whole job instead of reading the map and redoing the row multiply per
        // tile. A column past the tile is clamped onto a live one and then zero-filled.
        // ptxas allots exactly 80 registers per thread at __launch_bounds__(256, 3) on
        // sm_120a and this kernel now uses all of them, so widening this array spills.
        const __nv_bfloat16* src_row[StageIters];
#pragma unroll
        for (int i = 0; i < StageIters; ++i) {
            const int col = (tid + i * ExpertThreads) / StageChunks;
            const int row = packed_token[col < cols ? begin + column_base + col : begin];
            src_row[i]    = x + static_cast<std::int64_t>(row) * kHidden;
        }
        float acc[4][WarpNT][4] = {};

        auto global_row = [&](int local_row) {
            const int logical = logical0 + (local_row & (kExpertBM / 2 - 1));
            return expert * 1024 + logical + (local_row >= kExpertBM / 2 ? kIntermediate : 0);
        };

        auto stage_scales = [&] {
            constexpr int ScaleBytesPerRow = GroupsPerRow * 2;
            constexpr int ChunksPerRow     = ScaleBytesPerRow / 16;
            for (int item = tid; item < kExpertBM * ChunksPerRow; item += ExpertThreads) {
                const int row   = item / ChunksPerRow;
                const int chunk = item - row * ChunksPerRow;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * GroupsPerRow + chunk * 8;
                cp_async<16, Cache::cg>(&Sr[row * ScaleBytesPerRow + chunk * 16], &scales[gi * 2]);
            }
        };

        auto stage_inputs = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
#pragma unroll
            for (int i = 0; i < StageIters; ++i) {
                const int item = tid + i * ExpertThreads;
                const int col  = item / StageChunks;
                const int k8   = item - col * StageChunks;
                auto* dst      = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                cp_async_zfill<16, Cache::cg>(dst, src_row[i] + k0 + k8 * 8, col < cols ? 16 : 0);
            }

            const int group = kt;
            for (int item = tid; item < kExpertBM * 2; item += ExpertThreads) {
                const int row  = item >> 1;
                const int half = item & 1;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * GroupsPerRow + group;
                cp_async<16, Cache::cg>(&Cr[stage][row * 32 + half * 16],
                                        &codes[gi * 32 + half * 16]);
            }
        };

        auto decode_weight = [&](int stage) {
            constexpr int CodeChunksPerRow = Q4RowSplitStorage::kCodeBytesPerGroup / 4;
            static_assert(CodeChunksPerRow * 8 == kExpertBK,
                          "a row of codes must decode to exactly the tile's k width");
            for (int item = tid; item < kExpertBM * CodeChunksPerRow; item += ExpertThreads) {
                const int row   = item / CodeChunksPerRow;
                const int chunk = item - row * CodeChunksPerRow;
                unsigned decoded[4];
                Q4MmaDecodeAtom::decode_eight(
                    *reinterpret_cast<const unsigned*>(&Cr[stage][row * 32 + chunk * 4]), decoded);
                store_vec(&As[row * kExpertBK + gemm_swz64(row, chunk * 8)],
                          make_int4(static_cast<int>(decoded[0]), static_cast<int>(decoded[1]),
                                    static_cast<int>(decoded[2]), static_cast<int>(decoded[3])));
            }
        };

        stage_scales();
        cp_commit();
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            stage_inputs(stage, stage);
            cp_commit();
        }

#pragma unroll 1
        for (int kt = 0; kt < kHidden / kExpertBK; ++kt) {
            const int stage = kt % Stages;
            cp_wait<Stages - 1>();
            __syncthreads();
            decode_weight(stage);
            __syncthreads();

            if (warp * WarpCols < cols) {
                float partial[4][WarpNT][4] = {};
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    unsigned af[4][4];
                    unsigned bf[WarpNT][2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
#pragma unroll
                    for (int ni = 0; ni < WarpNT; ++ni) {
                        const int brow = warp * WarpCols + ni * 8 + b_rin;
                        const int bcol = ki * 16 + b_koff;
                        ldmatrix_x2(
                            bf[ni][0], bf[ni][1],
                            smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            mma_bf16(partial[mi][ni][0], partial[mi][ni][1], partial[mi][ni][2],
                                     partial[mi][ni][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                     bf[ni][0], bf[ni][1]);
                        }
                    }
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row0 = mi * 16 + gid;
                    const int row1 = row0 + 8;
                    float scale0 =
                        lid == 0
                            ? __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                                  &Sr[(row0 * GroupsPerRow + kt) * 2])))
                            : 0.0f;
                    float scale1 =
                        lid == 0
                            ? __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                                  &Sr[(row1 * GroupsPerRow + kt) * 2])))
                            : 0.0f;
                    scale0 = __shfl_sync(0xffffffffu, scale0, gid * 4);
                    scale1 = __shfl_sync(0xffffffffu, scale1, gid * 4);
#pragma unroll
                    for (int ni = 0; ni < WarpNT; ++ni) {
                        acc[mi][ni][0] = fmaf(partial[mi][ni][0], scale0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(partial[mi][ni][1], scale0, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(partial[mi][ni][2], scale1, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(partial[mi][ni][3], scale1, acc[mi][ni][3]);
                    }
                }
            }

            __syncthreads();
            const int next = kt + Stages;
            if (next < kHidden / kExpertBK) { stage_inputs(stage, next); }
            cp_commit();
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * WarpCols < cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0 = logical0 + mi * 16 + gid;
                const int row1 = row0 + 8;
#pragma unroll
                for (int ni = 0; ni < WarpNT; ++ni) {
                    const int col0       = begin + column_base + warp * WarpCols + ni * 8 + 2 * lid;
                    const int col1       = col0 + 1;
                    const int local_col0 = warp * WarpCols + ni * 8 + 2 * lid;
                    const int local_col1 = local_col0 + 1;
                    if (local_col0 < cols) {
                        activation[static_cast<std::int64_t>(col0) * kIntermediate + row0] =
                            __float2bfloat16_rn(activate<Lora>(terms, col0, row0, acc[mi][ni][0], acc[mi + 2][ni][0]));
                        activation[static_cast<std::int64_t>(col0) * kIntermediate + row1] =
                            __float2bfloat16_rn(activate<Lora>(terms, col0, row1, acc[mi][ni][2], acc[mi + 2][ni][2]));
                    }
                    if (local_col1 < cols) {
                        activation[static_cast<std::int64_t>(col1) * kIntermediate + row0] =
                            __float2bfloat16_rn(activate<Lora>(terms, col1, row0, acc[mi][ni][1], acc[mi + 2][ni][1]));
                        activation[static_cast<std::int64_t>(col1) * kIntermediate + row1] =
                            __float2bfloat16_rn(activate<Lora>(terms, col1, row1, acc[mi][ni][3], acc[mi + 2][ni][3]));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// The exact Q8 arithmetic of both Q8 expert kernels. A tile's codes enter the MMA as BF16 integers
// (every int8 is exact in BF16); the scale of each 32-wide K group multiplies that group's FP32
// partial sum. Sr caches 8 scales per row, so it holds the scales of four 64-wide K tiles.
__device__ __forceinline__ void q8_expert_decode_codes(const std::uint8_t* Cr, __nv_bfloat16* As,
                                                       int tid) {
    for (int item = tid; item < kExpertBM * kExpertBK / 2; item += kExpertThreads) {
        const int row = item / (kExpertBK / 2);
        const int col = (item % (kExpertBK / 2)) * 2;
        const auto packed = *reinterpret_cast<const std::uint16_t*>(&Cr[row * kExpertBK + col]);
        store_vec(&As[row * kExpertBK + gemm_swz64(row, col)],
                  __floats2bfloat162_rn(static_cast<float>(static_cast<std::int8_t>(packed & 0xffu)),
                                        static_cast<float>(static_cast<std::int8_t>(packed >> 8))));
    }
}

// Tile kt's two group scales (one 32-bit word) for the fragment rows mi * 16 + gid and + 8.
__device__ __forceinline__ void q8_expert_tile_scales(const std::uint8_t* Sr, int kt, int gid,
                                                      unsigned (&scales)[4][2]) {
    static_assert(kExpertBK == 64, "two 32-wide scale groups per K tile");
    const int offset = (kt % 4) * 4;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row  = mi * 16 + gid;
        scales[mi][0]  = *reinterpret_cast<const unsigned*>(&Sr[row * 16 + offset]);
        scales[mi][1]  = *reinterpret_cast<const unsigned*>(&Sr[(row + 8) * 16 + offset]);
    }
}

// One warp's eight columns of a K tile: per group, sum the MMAs over each activation plane (the
// high and, for the down kernel, low BF16 parts), then add the partial times the group scale.
template <int Planes>
__device__ __forceinline__ void q8_expert_tile_mma(const __nv_bfloat16* As,
                                                   const __nv_bfloat16* const (&planes)[Planes],
                                                   int warp, int lane, const unsigned (&scales)[4][2],
                                                   float (&acc)[4][4]) {
    const int a_mat    = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        float partial[4][4] = {};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int ki   = group * 2 + k;
            const int brow = warp * 8 + b_rin;
            const int bcol = ki * 16 + b_koff;
            unsigned bf[Planes][2];
#pragma unroll
            for (int plane = 0; plane < Planes; ++plane) {
                ldmatrix_x2(bf[plane][0], bf[plane][1],
                            smem_addr(&planes[plane][brow * kExpertBK + gemm_swz64(brow, bcol)]));
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = mi * 16 + a_rowoff;
                const int col = ki * 16 + a_coloff;
                unsigned af0, af1, af2, af3;
                ldmatrix_x4(af0, af1, af2, af3,
                            smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
#pragma unroll
                for (int plane = 0; plane < Planes; ++plane) {
                    mma_bf16(partial[mi][0], partial[mi][1], partial[mi][2], partial[mi][3], af0, af1,
                             af2, af3, bf[plane][0], bf[plane][1]);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const float s0 = __half2float(
                __ushort_as_half(static_cast<unsigned short>(scales[mi][0] >> (group * 16))));
            const float s1 = __half2float(
                __ushort_as_half(static_cast<unsigned short>(scales[mi][1] >> (group * 16))));
            acc[mi][0] = fmaf(partial[mi][0], s0, acc[mi][0]);
            acc[mi][1] = fmaf(partial[mi][1], s0, acc[mi][1]);
            acc[mi][2] = fmaf(partial[mi][2], s1, acc[mi][2]);
            acc[mi][3] = fmaf(partial[mi][3], s1, acc[mi][3]);
        }
    }
}

// SiLU(gate) * up as its BF16 high part and the BF16 rounding of the remainder.
__device__ __forceinline__ void store_split_activation(__nv_bfloat16* high, __nv_bfloat16* low,
                                                       std::int64_t index, float value) {
    const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
    high[index]                 = rounded;
    low[index]                  = __float2bfloat16_rn(value - __bfloat162float(rounded));
}

// Q8 gate/up: the codes enter the MMA exactly as BF16 integers, each 32-wide group's partial sum is
// scaled by its FP16 scale in FP32, and SiLU(gate) * up leaves as a BF16 high/low pair (value =
// high + low to about 16 significant bits) that the Q8 down kernel consumes with two MMAs. Rounding
// code * scale to BF16 before the MMA, or the activation to one BF16, cost about 2^-9 relative per
// element; the decode route computes both in FP32 (NInfer 610f79e9d).
// Three CTAs an SM (29.7 KB of shared memory each) and two for the down kernel (46.1 KB): at one CTA an SM, as
// both were declared before, eight warps had an SM to themselves. RTX 5090, sparse_moe_bench (q4-q5, the whole MoE
// call, CUDA graph, cold L2, A B B A, same output hash, 2026-11-10): -2.7 .. -4.6 % at 1,024-4,096 tokens, level
// at 512; the 35B's prefill -1.6 % at 1,024 tokens, -1.7 % at 4,096.
template <bool Routed, bool Adaptive = false, bool Lora = false>
__global__ __launch_bounds__(kExpertThreads, 3) void sparse_moe_prefill_q8_gate_up_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation, __nv_bfloat16* __restrict__ activation_low, int tokens,
    const int* __restrict__ route_job_count, const std::uint16_t* __restrict__ terms) {
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertBM * kExpertBK];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * 16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int expert   = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int logical0 = static_cast<int>(blockIdx.x) * (kExpertBM / 2);
    const int begin    = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count    = Routed ? expert_offsets[expert + 1] - begin
                                : (tokens - begin < kExpertBN ? tokens - begin : kExpertBN);
    if (count <= 0) { return; }

    const int gid                = lane >> 2;
    const int lid                = lane & 3;
    constexpr int groups_per_row = kHidden / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto global_row = [&](int local_row) {
            const int logical = logical0 + (local_row & (kExpertBM / 2 - 1));
            const int row     = logical + (local_row >= kExpertBM / 2 ? kIntermediate : 0);
            return (Routed ? expert * 1024 : 0) + row;
        };

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    input + static_cast<std::int64_t>(col < cols ? source_col : begin) * kHidden +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row   = item / (kExpertBK / 16);
                const int chunk = item - row * (kExpertBK / 16);
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };

        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll 4
        for (int kt = 0; kt < kHidden / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            q8_expert_decode_codes(Cr, As, tid);
            // The next stage may refill Sr, so this tile's scales are read first.
            unsigned row_scales[4][2];
            q8_expert_tile_scales(Sr, kt, gid, row_scales);
            __syncthreads();

            const int next = kt + 1;
            if (next < kHidden / kExpertBK) {
                stage_x(next & 1, next);
                stage_weight(next);
                cp_commit();
            }

            if (warp * 8 < cols) {
                const __nv_bfloat16* const planes[1] = {Bs[stage]};
                q8_expert_tile_mma<1>(As, planes, warp, lane, row_scales, acc);
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0       = logical0 + mi * 16 + gid;
                const int row1       = row0 + 8;
                const int col0       = begin + column_base + warp * 8 + 2 * lid;
                const int col1       = col0 + 1;
                const int local_col0 = warp * 8 + 2 * lid;
                const int local_col1 = local_col0 + 1;
                if (local_col0 < cols) {
                    store_split_activation(activation, activation_low,
                                           static_cast<std::int64_t>(col0) * kIntermediate + row0,
                                           activate<Lora>(terms, col0, row0, acc[mi][0], acc[mi + 2][0]));
                    store_split_activation(activation, activation_low,
                                           static_cast<std::int64_t>(col0) * kIntermediate + row1,
                                           activate<Lora>(terms, col0, row1, acc[mi][2], acc[mi + 2][2]));
                }
                if (local_col1 < cols) {
                    store_split_activation(activation, activation_low,
                                           static_cast<std::int64_t>(col1) * kIntermediate + row0,
                                           activate<Lora>(terms, col1, row0, acc[mi][1], acc[mi + 2][1]));
                    store_split_activation(activation, activation_low,
                                           static_cast<std::int64_t>(col1) * kIntermediate + row1,
                                           activate<Lora>(terms, col1, row1, acc[mi][3], acc[mi + 2][3]));
                }
            }
        }
        __syncthreads();
    }
}

struct Q5DownMma {
    static constexpr int kCodeBytes    = Q5RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kHighBytes    = Q5RowSplitStorage::kHighBytesPerGroup;
    static constexpr int kHighPerChunk = Q5RowSplitStorage::kHighBytesPerChunk;

    __device__ static __forceinline__ void
    decode_eight(unsigned word, const std::uint8_t* high_chunk, float scale, unsigned (&out)[4]) {
        Q5MmaDecodeAtom::decode_eight(word, high_chunk, scale, out);
    }
};

struct Q6DownMma {
    static constexpr int kCodeBytes    = Q6RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kHighBytes    = Q6RowSplitStorage::kHighBytesPerGroup;
    static constexpr int kHighPerChunk = Q6RowSplitStorage::kHighBytesPerChunk;

    __device__ static __forceinline__ void
    decode_eight(unsigned word, const std::uint8_t* high_chunk, float scale, unsigned (&out)[4]) {
        Q6MmaDecodeAtom::decode_eight(word, high_chunk, scale, out);
    }
};

template <class Codec, int ExpertWarps, int ExpertBN, bool RingTails = false>
__global__ __launch_bounds__(ExpertWarps * 32, 3) void sparse_moe_prefill_qx_down_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ expert_offsets,
    const int* __restrict__ route_job_experts, const int* __restrict__ route_job_columns,
    const int* __restrict__ route_job_count, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output) {
    constexpr int ExpertThreads = ExpertWarps * 32;
    constexpr int GroupsPerRow  = kIntermediate / 64;
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][ExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertStages][kExpertBM * 32];
    __shared__ __align__(16) std::uint8_t Hr[kExpertStages][kExpertBM * Codec::kHighBytes];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * GroupsPerRow * 2];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int a_mat          = lane >> 3;
    const int a_rin          = lane & 7;
    const int a_rowoff       = a_rin + ((a_mat & 1) << 3);
    const int a_coloff       = (a_mat >> 1) << 3;
    const int b_rin          = lane & 7;
    const int b_koff         = ((lane >> 3) & 1) << 3;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
    constexpr int row_blocks = kHidden / kExpertBM;
    const int total_work     = *route_job_count * row_blocks;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / row_blocks;
        const int row_block   = work - route_job * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int row0        = row_block * kExpertBM;
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < ExpertBN ? count - column_base : ExpertBN;
        if constexpr (RingTails) {
            if (count - column_base > ExpertBN) { continue; }
        }
        float acc[4][4]       = {};

        auto stage_scales = [&] {
            for (int row = tid; row < kExpertBM; row += ExpertThreads) {
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow;
                cp_async<16, Cache::cg>(&Sr[row * GroupsPerRow * 2], &scales[gi * 2]);
            }
        };

        auto stage_inputs = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < ExpertBN * (kExpertBK / 8); item += ExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int packed_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    activation +
                    static_cast<std::int64_t>(col < cols ? packed_col : begin) * kIntermediate +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }

            for (int item = tid; item < kExpertBM * 2; item += ExpertThreads) {
                const int row         = item >> 1;
                const int half        = item & 1;
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow + kt;
                cp_async<16, Cache::cg>(&Cr[stage][row * 32 + half * 16],
                                        &codes[gi * 32 + half * 16]);
            }
            for (int row = tid; row < kExpertBM; row += ExpertThreads) {
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow + kt;
                if constexpr (Codec::kHighBytes == 8) {
                    cp_async<8>(&Hr[stage][row * Codec::kHighBytes], &high[gi * Codec::kHighBytes]);
                } else {
                    cp_async<16, Cache::cg>(&Hr[stage][row * Codec::kHighBytes],
                                            &high[gi * Codec::kHighBytes]);
                }
            }
        };

        auto decode_weight = [&](int stage, int kt) {
            constexpr int CodeChunksPerRow = Codec::kCodeBytes / 4;
            constexpr int HighPerChunk     = Codec::kHighPerChunk;
            static_assert(CodeChunksPerRow * 8 == kExpertBK,
                          "a row of codes must decode to exactly the tile's k width");
            for (int item = tid; item < kExpertBM * CodeChunksPerRow; item += ExpertThreads) {
                const int row     = item / CodeChunksPerRow;
                const int chunk   = item - row * CodeChunksPerRow;
                const float scale = __half2float(__ushort_as_half(
                    *reinterpret_cast<const std::uint16_t*>(&Sr[(row * GroupsPerRow + kt) * 2])));
                unsigned decoded[4];
                Codec::decode_eight(
                    *reinterpret_cast<const unsigned*>(&Cr[stage][row * 32 + chunk * 4]),
                    &Hr[stage][row * Codec::kHighBytes + chunk * HighPerChunk], scale, decoded);
                store_vec(&As[row * kExpertBK + gemm_swz64(row, chunk * 8)],
                          make_int4(static_cast<int>(decoded[0]), static_cast<int>(decoded[1]),
                                    static_cast<int>(decoded[2]), static_cast<int>(decoded[3])));
            }
        };

        stage_scales();
        cp_commit();
#pragma unroll
        for (int stage = 0; stage < kExpertStages; ++stage) {
            stage_inputs(stage, stage);
            cp_commit();
        }

#pragma unroll
        for (int kt = 0; kt < kIntermediate / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<kExpertStages - 1>();
            __syncthreads();
            decode_weight(stage, kt);
            __syncthreads();

            if (warp * 8 < cols) {
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    unsigned af[4][4];
                    unsigned bf[2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
                    const int brow = warp * 8 + b_rin;
                    const int bcol = ki * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], af[mi][0],
                                 af[mi][1], af[mi][2], af[mi][3], bf[0], bf[1]);
                    }
                }
            }

            __syncthreads();
            const int next = kt + kExpertStages;
            if (next < kIntermediate / kExpertBK) { stage_inputs(stage, next); }
            cp_commit();
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int output_row0 = row0 + mi * 16 + gid;
                const int output_row1 = output_row0 + 8;
                const int col0        = begin + column_base + warp * 8 + 2 * lid;
                const int col1        = col0 + 1;
                const int local_col0  = warp * 8 + 2 * lid;
                const int local_col1  = local_col0 + 1;
                if (local_col0 < cols) {
                    output[static_cast<std::int64_t>(col0) * kHidden + output_row0] =
                        __float2bfloat16_rn(acc[mi][0]);
                    output[static_cast<std::int64_t>(col0) * kHidden + output_row1] =
                        __float2bfloat16_rn(acc[mi][2]);
                }
                if (local_col1 < cols) {
                    output[static_cast<std::int64_t>(col1) * kHidden + output_row0] =
                        __float2bfloat16_rn(acc[mi][1]);
                    output[static_cast<std::int64_t>(col1) * kHidden + output_row1] =
                        __float2bfloat16_rn(acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------- staging-ring routed experts
//
// The wide plan's routed GEMMs on the staging ring (ops/common/rowsplit_ring.cuh): four producer warps copy a
// job's activation columns and decode its weight codes while sixteen tensor-core warps multiply, instead of every
// warp stopping for a decode pass and three barriers per K tile. A route job is one expert's column tile of 128
// (the scan's job width); a work item is a job's 128-row block; a persistent CTA runs its work items in turn on
// one ring, counting the K tiles it has carried. A ring CTA owns its SM (98 KB of shared memory), so a job of at
// most 64 columns (an expert's tail, or an expert the prompt rarely routes to) would leave most of the SM's warps
// idle: the 64-column kernels above run those from the same job list (RingTails), three CTAs an SM. The arithmetic
// is the barrier-synchronised kernels': the gate/up keeps its codes unscaled and adds each K tile's partial times
// the group's scale; the down folds the scale into the decoded BF16 weights. Same FP32 chains, so the same bits.
//
// Measured 2026-11-10 (RTX 5090, whole Op, graph replay, cold L2; kSparseMoePrefillRingMin comes from these):
// against the 64-column plan, slices of 3,264 / 3,680 / 4,096 tokens take -4.8 / -3.8 / -5.6 % on trace-like
// routing, -5.6 / -6.4 / -3.9 % on uniform routing and -7.3 / -12.1 / -9.5 % when eight experts take every token;
// below about 2,400 tokens the two kernels in sequence each under-fill the GPU (+17 % at 768 on trace-like routing).
// Rejected forms: the ring for every job (+26 % at 1,024 tokens), small jobs of 32 or 48 columns (+1..+8 % on
// trace-like routing against 64), and a 128 x 64 ring tile at two CTAs an SM (-2 % at best, +12 % at 768).
// End to end on the 35B: prefill -3.0 % at 16,384 tokens, -0.75 % at 4,096.

using ExpertRingTile                       = RowSplitRingTile128;
inline constexpr int kExpertRingScaleBytes = ExpertRingTile::BM * static_cast<int>(sizeof(std::uint16_t));
using ExpertGateUpRing =
    RowSplitRing<ExpertRingTile, kRowSplitRingStages, kRowSplitRingProducerWarps, kExpertRingScaleBytes>;
using ExpertDownRing = RowSplitRing<ExpertRingTile, kRowSplitRingStages, kRowSplitRingProducerWarps>;
static_assert(ExpertRingTile::BM == 2 * kExpertBM && ExpertRingTile::BN == 2 * kExpertBN,
              "a ring job is two of the 64-column plan's tiles each way");

// A gate/up tile's 128 rows are two warp tiles of 32 gate rows then their 32 up rows, so a thread holds both
// halves of its SiLU(gate) * up products. Codes stay unscaled (Q4MmaDecodeAtom::decode_eight); the group's scale
// goes to the stage's extra bytes.
struct ExpertGateUpRingCodec {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    int expert;
    int logical0;

    struct Raw {
        uint4 codes;
        std::uint16_t scale; // FP16 bits
    };

    __device__ __forceinline__ Raw load(int row, int k_tile, int half) const {
        constexpr int kWarpRows = ExpertRingTile::WM;
        const int within        = row % kWarpRows;
        const int logical       = logical0 + (row / kWarpRows) * (kWarpRows / 2) + (within % (kWarpRows / 2));
        const std::int64_t global =
            static_cast<std::int64_t>(expert) * (2 * kIntermediate) + logical +
            (within >= kWarpRows / 2 ? kIntermediate : 0);
        const std::int64_t group = global * (kHidden / 64) + k_tile;
        Raw raw;
        raw.codes = load_vec<uint4>(codes + group * Q4RowSplitStorage::kCodeBytesPerGroup + half * 16);
        raw.scale = half == 0 ? *reinterpret_cast<const std::uint16_t*>(
                                    scales + group * Q4RowSplitStorage::kScaleBytesPerGroup)
                              : std::uint16_t{0};
        return raw;
    }

    __device__ __forceinline__ void decode(const Raw& raw, unsigned (&pairs)[16]) const {
        const unsigned words[4] = {raw.codes.x, raw.codes.y, raw.codes.z, raw.codes.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned out[4];
            Q4MmaDecodeAtom::decode_eight(words[w], out);
#pragma unroll
            for (int i = 0; i < 4; ++i) { pairs[4 * w + i] = out[i]; }
        }
    }

    __device__ __forceinline__ void publish(const Raw& raw, int row, int half, unsigned char* extra) const {
        if (half == 0) { reinterpret_cast<std::uint16_t*>(extra)[row] = raw.scale; }
    }
};

template <bool Lora>
__global__ __launch_bounds__(ExpertGateUpRing::kThreads, 1) void sparse_moe_prefill_q4_gate_up_ring_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ expert_offsets, const int* __restrict__ route_job_experts,
    const int* __restrict__ route_job_columns, const int* __restrict__ route_job_count,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation, const std::uint16_t* __restrict__ terms) {
    using Ring = ExpertGateUpRing;
    using Tile = ExpertRingTile;
    constexpr int kTileLogicalRows = Tile::BM / 2; // gate rows (and up rows) of a tile
    constexpr int kRowBlocks       = kIntermediate / kTileLogicalRows;
    constexpr int kKTiles          = kHidden / Tile::BK;
    constexpr int kCopies          = Tile::BN * (Tile::BK / 8) / Ring::kProducerThreads;
    static_assert(kCopies * Ring::kProducerThreads == Tile::BN * (Tile::BK / 8) && Ring::kProducerThreads % 8 == 0,
                  "a producer thread's copies of a K tile are the same tokens every K tile");
    Ring::init();

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int total_work = *route_job_count * kRowBlocks;
    int tile0            = 0;
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / kRowBlocks;
        const int row_block   = work - route_job * kRowBlocks;
        const int expert      = route_job_experts[route_job];
        const int logical0    = row_block * kTileLogicalRows;
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < Tile::BN ? count - column_base : Tile::BN;
        if (cols <= kExpertBN) { continue; } // the 64-column kernel's job
        const int first = tile0;
        tile0 += kKTiles;

        if (Ring::producer()) {
            // Copy `ordinal` of this thread is token p / 8 + 16 * ordinal of the tile at every K tile: its row
            // of x is resolved once per job.
            const int p = tid - Ring::kConsumerThreads;
            const __nv_bfloat16* row[kCopies];
#pragma unroll
            for (int i = 0; i < kCopies; ++i) {
                const int token = (p + i * Ring::kProducerThreads) / (Tile::BK / 8);
                row[i] = x + static_cast<std::int64_t>(packed_token[begin + column_base + (token < cols ? token : 0)]) *
                                 kHidden;
            }
            Ring::produce_from(
                ExpertGateUpRingCodec{codes, scales, expert, logical0},
                [&](int ordinal, int, int k_offset) -> const __nv_bfloat16* { return row[ordinal] + k_offset; }, cols,
                kKTiles, first);
            continue;
        }

        const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
        const bool active = wn * Tile::WN < cols;
        float acc[Tile::MT][Tile::NT][4] = {};
        Ring::consume_scaled(acc, kKTiles, first, active);
        if (!active) { continue; }
        const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
        for (int mi = 0; mi < Tile::MT / 2; ++mi) {
            const int row0 = logical0 + wm * (Tile::WM / 2) + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < Tile::NT; ++ni) {
                const int local = wn * Tile::WN + ni * 8 + 2 * lid;
                const std::int64_t column = begin + column_base + local;
                auto* out = activation + column * kIntermediate + row0;
                if (local < cols) {
                    out[0] = __float2bfloat16_rn(activate<Lora>(terms, column, row0, acc[mi][ni][0], acc[mi + Tile::MT / 2][ni][0]));
                    out[8] = __float2bfloat16_rn(activate<Lora>(terms, column, row0 + 8, acc[mi][ni][2], acc[mi + Tile::MT / 2][ni][2]));
                }
                if (local + 1 < cols) {
                    out[kIntermediate]     = __float2bfloat16_rn(activate<Lora>(terms, column + 1, row0, acc[mi][ni][1], acc[mi + Tile::MT / 2][ni][1]));
                    out[kIntermediate + 8] = __float2bfloat16_rn(activate<Lora>(terms, column + 1, row0 + 8, acc[mi][ni][3], acc[mi + Tile::MT / 2][ni][3]));
                }
            }
        }
    }
}

// The routed down on the ring: 128 output rows by a job's 128 columns over K = 512, weights through the Q5 / Q6
// ring codec (the scale folded into the BF16 weights, as Q5MmaDecodeAtom / Q6MmaDecodeAtom::decode_eight).
template <template <class> class Codec>
__global__ __launch_bounds__(ExpertDownRing::kThreads, 1) void sparse_moe_prefill_qx_down_ring_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ expert_offsets,
    const int* __restrict__ route_job_experts, const int* __restrict__ route_job_columns,
    const int* __restrict__ route_job_count, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output) {
    using Ring = ExpertDownRing;
    using Tile = ExpertRingTile;
    constexpr int kRowBlocks = kHidden / Tile::BM;
    constexpr int kKTiles    = kIntermediate / Tile::BK;
    Ring::init();

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int total_work = *route_job_count * kRowBlocks;
    int tile0            = 0;
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / kRowBlocks;
        const int row_block   = work - route_job * kRowBlocks;
        const int expert      = route_job_experts[route_job];
        const int row0        = row_block * Tile::BM;
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < Tile::BN ? count - column_base : Tile::BN;
        if (cols <= kExpertBN) { continue; } // the 64-column kernel's job
        const int first = tile0;
        tile0 += kKTiles;

        if (Ring::producer()) {
            const auto row_of = [&](int row) -> std::int64_t {
                return static_cast<std::int64_t>(expert) * kHidden + row0 + row;
            };
            const __nv_bfloat16* columns = activation + static_cast<std::int64_t>(begin + column_base) * kIntermediate;
            Ring::produce_from(
                Codec<decltype(row_of)>{codes, high, scales, kKTiles, kKTiles, row_of},
                [&](int, int token, int k_offset) -> const __nv_bfloat16* {
                    return columns + static_cast<std::int64_t>(token) * kIntermediate + k_offset;
                },
                cols, kKTiles, first);
            continue;
        }

        const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
        const bool active = wn * Tile::WN < cols;
        float acc[Tile::MT][Tile::NT][4] = {};
        Ring::consume_run(acc, kKTiles, first, active);
        if (!active) { continue; }
        const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
        for (int mi = 0; mi < Tile::MT; ++mi) {
            const int row = row0 + wm * Tile::WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < Tile::NT; ++ni) {
                const int local = wn * Tile::WN + ni * 8 + 2 * lid;
                auto* out       = output + static_cast<std::int64_t>(begin + column_base + local) * kHidden + row;
                if (local < cols) {
                    out[0] = __float2bfloat16_rn(acc[mi][ni][0]);
                    out[8] = __float2bfloat16_rn(acc[mi][ni][2]);
                }
                if (local + 1 < cols) {
                    out[kHidden]     = __float2bfloat16_rn(acc[mi][ni][1]);
                    out[kHidden + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
                }
            }
        }
    }
}

// Q8 down: the gate/up kernel's activation high and low planes, each through the exact Q8
// arithmetic (q8_expert_tile_mma).
template <bool Routed, bool Adaptive = false, bool Lora = false>
__global__ __launch_bounds__(kExpertThreads, 2) void sparse_moe_prefill_q8_down_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ input_low,
    const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ grouped_output, const float* __restrict__ routed_sum,
    const float* __restrict__ shared_scale, __nv_bfloat16* __restrict__ destination, int tokens,
    const int* __restrict__ route_job_count, const std::uint16_t* __restrict__ terms) {
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bl[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertBM * kExpertBK];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * 16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int expert = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int row0   = static_cast<int>(blockIdx.x) * kExpertBM;
    const int begin  = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count  = Routed ? expert_offsets[expert + 1] - begin
                              : (tokens - begin < kExpertBN ? tokens - begin : kExpertBN);
    if (count <= 0) { return; }

    const int gid                = lane >> 2;
    const int lid                = lane & 3;
    constexpr int groups_per_row = kIntermediate / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                const int swizzled   = col * kExpertBK + gemm_swz64(col, k8 * 8);
                const std::int64_t offset =
                    static_cast<std::int64_t>(col < cols ? source_col : begin) * kIntermediate +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(&Bs[stage][swizzled], input + offset,
                                              col < cols ? 16 : 0);
                cp_async_zfill<16, Cache::cg>(&Bl[stage][swizzled], input_low + offset,
                                              col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row        = item / (kExpertBK / 16);
                const int chunk      = item - row * (kExpertBK / 16);
                const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };

        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll
        for (int kt = 0; kt < kIntermediate / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            q8_expert_decode_codes(Cr, As, tid);
            unsigned row_scales[4][2];
            q8_expert_tile_scales(Sr, kt, gid, row_scales);
            __syncthreads();

            const int next = kt + 1;
            if (next < kIntermediate / kExpertBK) {
                stage_x(next & 1, next);
                stage_weight(next);
                cp_commit();
            }

            if (warp * 8 < cols) {
                const __nv_bfloat16* const planes[2] = {Bs[stage], Bl[stage]};
                q8_expert_tile_mma<2>(As, planes, warp, lane, row_scales, acc);
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int output_row0 = row0 + mi * 16 + gid;
                const int output_row1 = output_row0 + 8;
                const int col0        = begin + column_base + warp * 8 + 2 * lid;
                const int col1        = col0 + 1;
                const int local_col0  = warp * 8 + 2 * lid;
                const int local_col1  = local_col0 + 1;
                auto store            = [&](int col, int row, float value) {
                    if constexpr (Routed) {
                        grouped_output[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(value);
                    } else {
                        if constexpr (Lora) { value += __uint_as_float(static_cast<std::uint32_t>(terms[static_cast<std::int64_t>(col) * kHidden + row]) << 16); }
                        const float merged =
                            __bfloat162float(
                                destination[static_cast<std::int64_t>(col) * kHidden + row]) +
                            routed_sum[static_cast<std::int64_t>(col) * kHidden + row] +
                            shared_scale[col] * value;
                        destination[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(merged);
                    }
                };
                if (local_col0 < cols) {
                    store(col0, output_row0, acc[mi][0]);
                    store(col0, output_row1, acc[mi][2]);
                }
                if (local_col1 < cols) {
                    store(col1, output_row0, acc[mi][1]);
                    store(col1, output_row1, acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }
}

union alignas(16) SparseMoeBf16x8 {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

template <bool Adaptive>
__global__ void sparse_moe_prefill_reduce_kernel(const __nv_bfloat16* __restrict__ grouped_output,
                                                 const int* __restrict__ packed_index,
                                                 const float* __restrict__ alpha,
                                                 float* __restrict__ routed_sum,
                                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    __shared__ int columns[kTopK];
    __shared__ float weights[kTopK];
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    if (tid < kTopK) {
        columns[tid] = packed_index[token * kTopK + tid];
        weights[tid] = alpha[token * kTopK + tid];
    }
    __syncthreads();

    float values[8] = {};
#pragma unroll
    for (int route = 0; route < kTopK; ++route) {
        SparseMoeBf16x8 packed;
        packed.raw = load_vec<uint4>(grouped_output +
                                     static_cast<std::int64_t>(columns[route]) * kHidden + tid * 8);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 decoded = __bfloat1622float2(packed.pair[pair]);
            values[2 * pair] += weights[route] * decoded.x;
            values[2 * pair + 1] += weights[route] * decoded.y;
        }
    }
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        routed_sum[static_cast<std::int64_t>(token) * kHidden + tid * 8 + item] = values[item];
    }
}

} // namespace

void sparse_moe_prefill_launch(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoePrefillPlan& plan,
                               const SparseMoePrefillWorkspace& workspace,
                               DeviceExecutionView execution, const SparseMoeLoraWorkspace* lora_workspace) {
    if (x.ne[1] != plan.tokens || destination.ne[1] != plan.tokens || plan.slice_tokens < 1) {
        throw std::invalid_argument("sparse_moe prefill: launch plan does not match tensors");
    }
    const cudaStream_t stream = execution.stream;
    const std::int64_t max_prefill_blocks =
        static_cast<std::int64_t>(execution.multiprocessor_count) * kPrefillQueuedCtasPerSm;

    const auto* router = static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata);
    const auto* routed_gate_codes = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_gate_scales =
        static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* routed_down_codes  = static_cast<const std::uint8_t*>(weights.routed_down.qdata);
    const auto* routed_down_high   = static_cast<const std::uint8_t*>(weights.routed_down.qhigh);
    const auto* routed_down_scales = static_cast<const std::uint8_t*>(weights.routed_down.scales);
    const auto* shared_gate_codes  = static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_gate_scales =
        static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
    const auto* shared_down_codes  = static_cast<const std::uint8_t*>(weights.shared_down.qdata);
    const auto* shared_down_scales = static_cast<const std::uint8_t*>(weights.shared_down.scales);

    auto* ids               = static_cast<int*>(workspace.token_ids.data);
    auto* alpha             = static_cast<float*>(workspace.token_alpha.data);
    auto* local_rank        = static_cast<int*>(workspace.local_rank.data);
    auto* packed_index      = static_cast<int*>(workspace.packed_index.data);
    auto* shared_scale      = static_cast<float*>(workspace.shared_scale.data);
    auto* tile_counts       = static_cast<int*>(workspace.tile_counts.data);
    auto* tile_bases        = static_cast<int*>(workspace.tile_bases.data);
    auto* offsets           = static_cast<int*>(workspace.expert_offsets.data);
    auto* route_job_experts = static_cast<int*>(workspace.route_job_experts.data);
    auto* route_job_columns = static_cast<int*>(workspace.route_job_columns.data);
    auto* route_job_count   = static_cast<int*>(workspace.route_job_count.data);
    auto* scores            = static_cast<float*>(workspace.score_storage.data);
    auto* shared_activation = static_cast<__nv_bfloat16*>(workspace.shared_activation.data);
    auto* grouped_io        = static_cast<__nv_bfloat16*>(workspace.grouped_io.data);
    auto* packed_token      = static_cast<int*>(workspace.packed_token.data);
    auto* routed_activation = static_cast<__nv_bfloat16*>(workspace.routed_storage.data);
    auto* routed_sum        = static_cast<float*>(workspace.routed_sum.data);
    auto* shared_activation_low = static_cast<__nv_bfloat16*>(workspace.shared_activation_low.data);
    auto* routed_activation_low = static_cast<__nv_bfloat16*>(workspace.routed_activation_low.data);

    for (std::int32_t token0 = 0; token0 < plan.tokens; token0 += plan.slice_tokens) {
        const std::int32_t tokens =
            std::min(plan.slice_tokens, static_cast<std::int32_t>(plan.tokens - token0));
        const Tensor input_slice = x.slice(1, token0, tokens);
        Tensor output_slice      = destination.slice(1, token0, tokens);
        const auto* input        = static_cast<const __nv_bfloat16*>(input_slice.data);
        auto* output             = static_cast<__nv_bfloat16*>(output_slice.data);
        const int route_tiles =
            (tokens + kSparseMoeRouteTileTokens - 1) / kSparseMoeRouteTileTokens;
        const int assignments   = tokens * kTopK;
        const int adaptive_last = weights.routed_down.qtype == QType::Q5_G64_FP16   ? 51
                                  : weights.routed_down.qtype == QType::Q6_G64_FP16 ? 52
                                                                                    : 0;
        // An adapter's terms are the grouped route's packed columns: its calls leave the token route aside.
        const bool adaptive     = tokens >= 47 && tokens <= adaptive_last && lora_workspace == nullptr;
        std::optional<SparseMoeLoraCall> lora;
        if (lora_workspace != nullptr) {
            SparseMoeLoraWorkspace own = *lora_workspace;
            const auto narrow          = [&](Tensor& t, int columns) { if (t.data != nullptr) { t = t.slice(1, 0, columns); } };
            narrow(own.input_u, tokens), narrow(own.product_u, tokens), narrow(own.shared_terms, tokens), narrow(own.shared_down_terms, tokens), narrow(own.packed_ids, tokens);
            // A Q4 routed gate/up gathers nothing: its terms stand where the down rows write afterwards.
            if (own.terms.data == nullptr) { own.terms = Tensor(grouped_io, DType::BF16, {2 * kIntermediate, assignments}); } else { narrow(own.terms, assignments); }
            lora.emplace(sparse_moe_lora_slice(weights.lora, token0, tokens), own, tokens, stream);
            lora->input(input_slice);
        }

        sparse_moe_prefill_router_mma_kernel<<<dim3((kRouterRows + kRouterBM - 1) / kRouterBM,
                                                    (tokens + kRouterBN - 1) / kRouterBN),
                                               kRouterThreads, 0, stream>>>(input, router, scores,
                                                                            tokens);
        CUDA_CHECK(cudaGetLastError());
        if (lora) { lora->routing(scores, kSparseMoeRouterScoreRows); }

        sparse_moe_prefill_select_count_kernel<<<route_tiles, kRouterThreads, 0, stream>>>(
            scores, ids, alpha, shared_scale, local_rank, tile_counts, tokens);
        CUDA_CHECK(cudaGetLastError());

        const bool wide_plan   = tokens >= kSparseMoePrefillWideMin;
        const bool routed_q4_qx =
            weights.routed_gate_up.qtype == QType::Q4_G64_FP16 &&
            (weights.routed_down.qtype == QType::Q5_G64_FP16 || weights.routed_down.qtype == QType::Q6_G64_FP16);
        // The staging-ring plan: 128-column jobs, the ring kernels for those above 64 columns.
        const bool ring        = routed_q4_qx && tokens >= kSparseMoePrefillRingMin;
        const int route_job_bn = ring ? ExpertRingTile::BN : wide_plan ? 64 : 32;
        // The scan emits one route job per nonempty column tile of an expert, so it cannot
        // emit more than one job per full tile of assignments plus one tail per expert --
        // the same bound the workspace is sized by. Each job expands into row blocks, and
        // sizing the grid from that product keeps a persistent block on one work item while
        // there are fewer work items than the cap, instead of a fixed count that has to
        // iterate. The exact job count only exists on the device.
        const int max_route_jobs   = assignments / route_job_bn + kExperts;
        const int routed_gate_work = max_route_jobs * (kIntermediate / (kExpertBM / 2));
        const int routed_down_work = max_route_jobs * (kHidden / kExpertBM);
        // The ring's work items are 128-row blocks of the same jobs.
        const int ring_gate_blocks =
            static_cast<int>(std::min<std::int64_t>(routed_gate_work / 2, max_prefill_blocks));
        const int ring_down_blocks =
            static_cast<int>(std::min<std::int64_t>(routed_down_work / 2, max_prefill_blocks));
        const int routed_gate_blocks =
            static_cast<int>(std::min<std::int64_t>(routed_gate_work, max_prefill_blocks));
        const int routed_down_blocks =
            static_cast<int>(std::min<std::int64_t>(routed_down_work, max_prefill_blocks));
        sparse_moe_prefill_scan_kernel<<<1, kExpertThreads, 0, stream>>>(
            tile_counts, tile_bases, offsets, route_job_experts, route_job_columns, route_job_count,
            route_tiles, route_job_bn, tokens, adaptive);
        CUDA_CHECK(cudaGetLastError());

        const bool routed_gate_up_q4 = weights.routed_gate_up.qtype == QType::Q4_G64_FP16;
        const int index_blocks       = (assignments + kExpertThreads - 1) / kExpertThreads;
        if (adaptive) {
            auto* adaptive_activations = reinterpret_cast<float*>(grouped_io);
            sparse_moe_decode_launch_d3_small_t(input_slice, weights, ids, adaptive_activations,
                                                tokens, SparseMoeSmallTD3Schedule::Paths3, stream,
                                                route_job_count);
            sparse_moe_decode_launch_d4_small_t(
                weights, output_slice, ids, alpha, shared_scale, adaptive_activations, tokens,
                SparseMoeSmallTD4Schedule::Rows4, stream, route_job_count);
            // adaptive implies a Q5/Q6 routed down, and prefill_min_tokens admits those only
            // with a Q4 routed gate/up, so this path is always the indexed one.
            sparse_moe_prefill_index_kernel<true><<<index_blocks, kExpertThreads, 0, stream>>>(
                ids, local_rank, packed_index, tile_bases, packed_token, assignments,
                route_job_count);
        } else if (routed_gate_up_q4) {
            sparse_moe_prefill_index_kernel<false><<<index_blocks, kExpertThreads, 0, stream>>>(
                ids, local_rank, packed_index, tile_bases, packed_token, assignments, nullptr);
        } else {
            sparse_moe_prefill_gather_kernel<false><<<assignments, kExpertThreads, 0, stream>>>(
                input, ids, local_rank, packed_index, tile_bases, grouped_io, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const bool expert_terms = lora && lora->terms().experts.gate_up();
        const auto* terms       = expert_terms ? static_cast<const std::uint16_t*>(lora->workspace().terms.data) : nullptr;
        auto* packed_ids        = lora ? static_cast<int*>(lora->workspace().packed_ids.data) : nullptr;
        if (lora && lora->terms().experts.present()) {
            sparse_moe_prefill_packed_entries_kernel<<<index_blocks, kExpertThreads, 0, stream>>>(ids, packed_index, packed_ids, packed_token, assignments);
            CUDA_CHECK(cudaGetLastError());
            lora->experts(input_slice, packed_ids, packed_token);
        }

        const dim3 routed_gate_grid(kIntermediate / (kExpertBM / 2), kExperts);
        const auto launch_gate_up = [&]<bool Lora>() {
        // Same predicate that decided whether packed_token was written above.
        if (ring) {
            sparse_moe_prefill_q4_gate_up_ring_kernel<Lora>
                <<<ring_gate_blocks, ExpertGateUpRing::kThreads,
                   reserve_dynamic_shared<sparse_moe_prefill_q4_gate_up_ring_kernel<Lora>, ExpertGateUpRing::kSharedBytes>(),
                   stream>>>(input, packed_token, offsets, route_job_experts, route_job_columns, route_job_count,
                             routed_gate_codes, routed_gate_scales, routed_activation, terms);
            CUDA_CHECK(cudaGetLastError());
            sparse_moe_prefill_q4_gate_up_kernel<8, 64, kExpertStages, GateUpRoute::Any, true, Lora>
                <<<routed_gate_blocks, 8 * 32, 0, stream>>>(
                    input, packed_token, offsets, route_job_experts, route_job_columns, route_job_count,
                    routed_gate_codes, routed_gate_scales, routed_activation, terms);
        } else if (routed_gate_up_q4) {
            if (wide_plan) {
                sparse_moe_prefill_q4_gate_up_kernel<8, 64, kExpertStages, GateUpRoute::Any, false, Lora>
                    <<<routed_gate_blocks, 8 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation, terms);
            } else {
                sparse_moe_prefill_q4_gate_up_kernel<4, 32, kExpertStages, GateUpRoute::Packed, false, Lora>
                    <<<routed_gate_blocks, 4 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation, terms);
                sparse_moe_prefill_q4_gate_up_kernel<4, 32, kGateUpNarrowStages,
                                                     GateUpRoute::Spread, false, Lora>
                    <<<routed_gate_blocks, 4 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation, terms);
            }
        } else if (weights.routed_gate_up.qtype == QType::Q8_G32_FP16) {
            sparse_moe_prefill_q8_gate_up_kernel<true, false, Lora>
                <<<routed_gate_grid, kExpertThreads, 0, stream>>>(
                    grouped_io, offsets, routed_gate_codes, routed_gate_scales, routed_activation,
                    routed_activation_low, tokens, nullptr, terms);
        } else {
            throw std::invalid_argument("sparse_moe prefill: unsupported gate/up codec");
        }
        CUDA_CHECK(cudaGetLastError());

        };
        if (expert_terms) { launch_gate_up.template operator()<true>(); } else { launch_gate_up.template operator()<false>(); }

        const dim3 shared_gate_grid(kIntermediate / (kExpertBM / 2),
                                    (tokens + kExpertBN - 1) / kExpertBN);
        if (adaptive) {
            sparse_moe_prefill_q8_gate_up_kernel<false, true>
                <<<shared_gate_grid, kExpertThreads, 0, stream>>>(
                    input, nullptr, shared_gate_codes, shared_gate_scales, shared_activation,
                    shared_activation_low, tokens, route_job_count, nullptr);
        } else if (lora && lora->terms().gate_up.present()) {
            sparse_moe_prefill_q8_gate_up_kernel<false, false, true>
                <<<shared_gate_grid, kExpertThreads, 0, stream>>>(
                    input, nullptr, shared_gate_codes, shared_gate_scales, shared_activation,
                    shared_activation_low, tokens, nullptr, lora->planes().shared_terms);
        } else {
            sparse_moe_prefill_q8_gate_up_kernel<false, false>
                <<<shared_gate_grid, kExpertThreads, 0, stream>>>(
                    input, nullptr, shared_gate_codes, shared_gate_scales, shared_activation,
                    shared_activation_low, tokens, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 routed_down_grid(kHidden / kExpertBM, kExperts);
        switch (weights.routed_down.qtype) {
        case QType::Q5_G64_FP16:
            if (ring) {
                sparse_moe_prefill_qx_down_ring_kernel<Q5RingCodec>
                    <<<ring_down_blocks, ExpertDownRing::kThreads,
                       reserve_dynamic_shared<sparse_moe_prefill_qx_down_ring_kernel<Q5RingCodec>,
                                             ExpertDownRing::kSharedBytes>(),
                       stream>>>(routed_activation, offsets, route_job_experts, route_job_columns, route_job_count,
                                 routed_down_codes, routed_down_high, routed_down_scales, grouped_io);
                CUDA_CHECK(cudaGetLastError());
                sparse_moe_prefill_qx_down_kernel<Q5DownMma, 8, 64, true>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns, route_job_count,
                        routed_down_codes, routed_down_high, routed_down_scales, grouped_io);
            } else if (wide_plan) {
                sparse_moe_prefill_qx_down_kernel<Q5DownMma, 8, 64>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            } else {
                sparse_moe_prefill_qx_down_kernel<Q5DownMma, 4, 32>
                    <<<routed_down_blocks, 4 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            }
            break;
        case QType::Q6_G64_FP16:
            if (ring) {
                sparse_moe_prefill_qx_down_ring_kernel<Q6RingCodec>
                    <<<ring_down_blocks, ExpertDownRing::kThreads,
                       reserve_dynamic_shared<sparse_moe_prefill_qx_down_ring_kernel<Q6RingCodec>,
                                             ExpertDownRing::kSharedBytes>(),
                       stream>>>(routed_activation, offsets, route_job_experts, route_job_columns, route_job_count,
                                 routed_down_codes, routed_down_high, routed_down_scales, grouped_io);
                CUDA_CHECK(cudaGetLastError());
                sparse_moe_prefill_qx_down_kernel<Q6DownMma, 8, 64, true>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns, route_job_count,
                        routed_down_codes, routed_down_high, routed_down_scales, grouped_io);
            } else if (wide_plan) {
                sparse_moe_prefill_qx_down_kernel<Q6DownMma, 8, 64>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            } else {
                sparse_moe_prefill_qx_down_kernel<Q6DownMma, 4, 32>
                    <<<routed_down_blocks, 4 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            }
            break;
        case QType::Q8_G32_FP16:
            sparse_moe_prefill_q8_down_kernel<true>
                <<<routed_down_grid, kExpertThreads, 0, stream>>>(
                    routed_activation, routed_activation_low, offsets, routed_down_codes,
                    routed_down_scales, grouped_io, nullptr, nullptr, nullptr, tokens, nullptr, nullptr);
            break;
        default:
            throw std::invalid_argument("sparse_moe prefill: unsupported down codec");
        }
        CUDA_CHECK(cudaGetLastError());
        if (lora && lora->terms().experts.down()) {
            Tensor outputs(grouped_io, DType::BF16, {kHidden, assignments});
            expert_lora_down(Tensor(routed_activation, DType::BF16, {kIntermediate, assignments}), lora->workspace().packed_ids, lora->terms().experts,
                             lora->terms().lanes, outputs, stream, {.columns = packed_token});
        }
        if (lora) { lora->shared_down(Tensor(shared_activation, DType::BF16, {kIntermediate, tokens})); }

        if (adaptive) {
            sparse_moe_prefill_reduce_kernel<true><<<tokens, kExpertThreads, 0, stream>>>(
                grouped_io, packed_index, alpha, routed_sum, route_job_count);
        } else {
            sparse_moe_prefill_reduce_kernel<false><<<tokens, kExpertThreads, 0, stream>>>(
                grouped_io, packed_index, alpha, routed_sum, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 shared_down_grid(kHidden / kExpertBM, (tokens + kExpertBN - 1) / kExpertBN);
        if (adaptive) {
            sparse_moe_prefill_q8_down_kernel<false, true>
                <<<shared_down_grid, kExpertThreads, 0, stream>>>(
                    shared_activation, shared_activation_low, nullptr, shared_down_codes,
                    shared_down_scales, nullptr, routed_sum, shared_scale, output, tokens,
                    route_job_count, nullptr);
        } else if (lora && lora->terms().product.a != nullptr) {
            sparse_moe_prefill_q8_down_kernel<false, false, true>
                <<<shared_down_grid, kExpertThreads, 0, stream>>>(
                    shared_activation, shared_activation_low, nullptr, shared_down_codes,
                    shared_down_scales, nullptr, routed_sum, shared_scale, output, tokens, nullptr, lora->planes().shared_down_terms);
        } else {
            sparse_moe_prefill_q8_down_kernel<false, false>
                <<<shared_down_grid, kExpertThreads, 0, stream>>>(
                    shared_activation, shared_activation_low, nullptr, shared_down_codes,
                    shared_down_scales, nullptr, routed_sum, shared_scale, output, tokens, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace infernix::ops::detail
