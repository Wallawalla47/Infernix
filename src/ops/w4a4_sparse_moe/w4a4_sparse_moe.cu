// Inkling 2's routed experts, the narrow route of decode and verification (include/infernix/ops/w4a4_sparse_moe.h,
// design docs/maintainer/inkling2_mini-design.md §10.3).
//
// Every decode and verify call runs A16 (the header's contract): the columns' BF16 x and h.
// - Router (route_kernel) and dispatch (one CTA): the call's entries grouped by expert (ascending entry within an
//   expert), jobs in ascending expert id, and each job's completion count cleared.
// - Gate/up: NVFP4 gate_up_b16_kernel (the exact weights in BF16 on BF16 tensor cores, four FP32 chains, the row
//   scale fl32(1024 * fl32(amax_w / den))); MXFP8 gate_up_mx_a16_kernel (W8A16, mx_a16_math.cuh: two K halves' FP32
//   chains added half 0 + half 1). Interleaved rows put gate_i and up_i on lanes 4 apart; h = the softcapped SwiGLU
//   times gamma, BF16, to the entry's h row.
// - Down (down_b16_kernel, down_mx_a16_kernel): its weight units copied before it waits for its job's h (the job's
//   count, a release from each gate/up CTA), then the same arithmetic over K = I (MXFP8 one chain in block order).
// - One column: single_kernel, the router and both passes in one persistent launch, the same bits.
// Each entry's arithmetic depends only on its own column, in a fixed order, so a column's outputs never depend on the
// call's other columns.

#include "infernix/ops/w4a4_sparse_moe.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/ggml/ggml_tile.cuh"
#include "ops/offloaded_sparse_moe/cuda/a16_limbs.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_bf16_weights.cuh"
#include "ops/w4a4_sparse_moe/expert_math.cuh"
#include "ops/w4a4_sparse_moe/swiglu_batch.cuh"
#include "ops/w4a4_sparse_moe/mx_a16_math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops::w4a4_moe {
namespace {

namespace tile = infernix::ggml::tile;

// The geometry the kernels are compiled for (Inkling 2 Mini); a bank of another shape is refused.
struct Inkling {
    static constexpr int kHidden = 2304;
    static constexpr int kInter  = 1152;
};

constexpr int kWarps      = 4; // gate/up row groups a CTA
constexpr int kSplit      = 2; // K halves of a gate/up row group
constexpr int kGuThreads  = 32 * kWarps * kSplit;
constexpr int kDepth      = 3; // stages of a warp's ring
constexpr int kPass       = 8; // columns of one MMA (n = 8)
constexpr int kCtaInter   = 8 * kWarps; // intermediates of a gate/up CTA (its 64 interleaved rows)

// A bank's record geometry: Mx an MXFP8 bank (528-byte units of 32-blocks), else NVFP4 (144-byte units of 16-blocks).
template <class G, bool Mx>
struct Shape {
    static constexpr int kUnit             = Mx ? 528 : 144;
    static constexpr int kBlockK           = Mx ? 32 : 16;
    static constexpr int kGateUpRowGroups  = 2 * G::kInter / 16;
    static constexpr int kGateUpBlocks     = G::kHidden / kBlockK;
    static constexpr int kDownRowGroups    = G::kHidden / 16;
    static constexpr int kDownBlocks       = G::kInter / kBlockK;
    static constexpr std::size_t kGateUpBytes = std::size_t{kGateUpRowGroups} * kGateUpBlocks * kUnit;
    static constexpr int kHalfBlocks       = kGateUpBlocks / kSplit;
    static constexpr int kStageUnits       = Mx ? 2 : 8;
    static constexpr int kStages           = kHalfBlocks / kStageUnits;
    static constexpr int kStageBytes       = kStageUnits * kUnit;
    static constexpr int kDownWarps        = Mx ? 2 : 4; // a row group's units are 19 KB (MXFP8) or 10 KB (NVFP4)
    static constexpr int kDownBytes        = kDownBlocks * kUnit;
    static_assert(kHalfBlocks % kStageUnits == 0 && kStages >= kDepth, "whole stages in each half, a full ring");
    static_assert(kGateUpRowGroups % kWarps == 0 && kDownRowGroups % kDownWarps == 0, "whole row groups a CTA");
    static_assert(kStageBytes % 16 == 0 && kDownBytes % 16 == 0, "16-byte weight copies");
    static_assert(G::kInter % kCtaInter == 0 && kCtaInter == 32, "a gate/up CTA's intermediates are one MXFP8 group");
};

// The MXFP8 A16 kernels' launch geometry (the NVFP4 kernels launch their own).
template <class G>
struct MxLaunch {
    using S = Shape<G, true>;
    static constexpr int kGateUpCtas  = S::kGateUpRowGroups / kWarps;
    static constexpr int kDownThreads = 32 * S::kDownWarps;
    static constexpr int kDownCtas    = S::kDownRowGroups / S::kDownWarps;
};

// ---------------------------------------------------------------------------- shared helpers

// detail::swiglu's bits (swiglu_batch.cuh), straight-line at the model's softcaps.
__device__ __forceinline__ std::uint16_t swiglu(std::uint16_t g, std::uint16_t u, float gamma, float gate_cap, float up_cap) {
    return detail::swiglu_any(g, u, gamma, gate_cap, up_cap);
}

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// Spins until *word reaches `target` (thread 0 of a CTA; an acquire for the CTA after the following barrier). A count
// that makes no progress for kWaitTimeoutNs of the thread's own running time (a gap between two polls counts for a tenth of a
// millisecond at most: a grid can lose the GPU to another program) sets kErrorDownStalled in *error and gives up (the CTA then writes nothing):
// a lost count fails the call through its error word, never hangs the GPU. A wait that has lasted kErrorPollNs reads
// *error once every kErrorPollNs (the word is mapped host memory: one PCIe read a millisecond, never on the fast path)
// and gives up at once when it is set: the round has already failed, so every later wait of it (other CTAs, later
// visits of the same graph) costs a millisecond, not its own bound (candidates JM-02; the 11-22 skeleton arm spun ~12 h,
// one 2 s bound a CTA wave a launch).
constexpr std::uint64_t kWaitTimeoutNs = 2'000'000'000ULL;
constexpr std::uint64_t kErrorPollNs   = 1'000'000ULL;

__device__ __forceinline__ bool wait_count(const std::uint32_t* word, std::uint32_t target, std::uint32_t* error) {
    std::uint32_t seen   = 0;
    std::uint64_t last   = 0;
    std::uint64_t waited = 0;
    std::uint64_t poll   = 0;
    for (bool first = true;; first = false) {
        std::uint32_t v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(word) : "memory");
        if (v >= target) { return true; }
        const std::uint64_t now = global_ns();
        if (first) { poll = now + kErrorPollNs; }
        waited = first || v != seen ? 0 : waited + min(now - last, std::uint64_t{100'000});
        seen   = v;
        last   = now;
        if (waited > kWaitTimeoutNs) {
            atomicOr(error, kErrorDownStalled);
            return false;
        }
        if (now >= poll) {
            poll = now + kErrorPollNs;
            if (*static_cast<volatile std::uint32_t*>(error) != 0U) { return false; }
        }
        __nanosleep(64);
    }
}

__device__ __forceinline__ void release_add(std::uint32_t* word) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(word) : "memory");
}

__device__ __forceinline__ std::uint32_t acq_rel_add(std::uint32_t* word) {
    std::uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(word) : "memory");
    return old;
}

struct Args {
    Activations x;
    Routing routing;
    Bank bank;
    Workspace ws;
    std::uint16_t* outputs;
};

// The experts' weights leave L2 before anything else (l2_weight_policy): no other call of a round reads them, and what the next visit's
// projections had brought ahead (ops::l2_prefetch) stays.
constexpr bool kExpertsLeaveL2 = true;

struct JobView {
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
};

__device__ __forceinline__ bool job_view(const Args& a, int job, JobView& out) {
    if (job >= *a.ws.job_count) { return false; }
    out.expert = a.ws.jobs[job];
    out.first  = a.ws.offsets[out.expert];
    out.count  = a.ws.offsets[out.expert + 1] - out.first;
    out.record = a.bank.records + static_cast<std::size_t>(out.expert) * a.bank.record_stride;
    return true;
}

// ---------------------------------------------------------------------------- dispatch

constexpr int kDispatchThreads = 256;

// The dispatch of n = columns * kTopK entries by one CTA of kDispatchThreads threads: counts, offsets, jobs in
// ascending expert id, entries in ascending order within each expert, and each job's completion count cleared. Counts live
// in shared memory and one block scan gives each expert its offset and its job index together (count in the low
// 16 bits, has-entries in the high ones), so no thread walks the experts.
__device__ void dispatch_block(const std::int32_t* routed, int columns, int experts, const Workspace& ws,
                               std::int32_t* cursor) {
    __shared__ std::int32_t counts[kDispatchThreads];
    __shared__ std::int32_t warp_sums[kDispatchThreads / 32];
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, n = columns * kTopK;
    counts[tid] = 0;
    if (tid < experts) { ws.job_done[tid] = 0U; }
    __syncthreads();
    for (int i = tid; i < n; i += kDispatchThreads) { atomicAdd(&counts[routed[i]], 1); }
    __syncthreads();
    const int count = counts[tid];
    const int packed = count | ((count != 0 ? 1 : 0) << 16);
    int inclusive    = packed;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int v = __shfl_up_sync(0xFFFFFFFFU, inclusive, o);
        if (lane >= o) { inclusive += v; }
    }
    if (lane == 31) { warp_sums[warp] = inclusive; }
    __syncthreads();
    int before = 0;
    for (int w = 0; w < warp; ++w) { before += warp_sums[w]; }
    const int exclusive = before + inclusive - packed;
    const int offset = exclusive & 0xFFFF, job = exclusive >> 16;
    if (tid < experts) {
        ws.counts[tid]  = count;
        ws.offsets[tid] = offset;
        cursor[tid]     = offset;
        if (count != 0) { ws.jobs[job] = tid; }
    }
    if (tid == kDispatchThreads - 1) {
        const int total = before + inclusive; // every expert slot past `experts` has count 0
        ws.offsets[experts] = total & 0xFFFF;
        *ws.job_count       = total >> 16;
    }
    __syncthreads();
    // Entries in ascending order within each expert: one warp, 32 entries a step, ranks by matching lanes.
    if (tid < 32) {
        const unsigned lane_mask_lt = (1U << tid) - 1U;
        for (int base = 0; base < n; base += 32) {
            const int i      = base + tid;
            const int e      = i < n ? routed[i] : -1 - tid; // distinct sentinels past the end
            const unsigned m = __match_any_sync(0xFFFFFFFFU, e);
            if (i < n) { ws.entries[cursor[e] + __popc(m & lane_mask_lt)] = i; }
            __syncwarp();
            if (i < n && (m & lane_mask_lt) == 0U) { cursor[e] += __popc(m); }
            __syncwarp();
        }
    }
    __syncthreads();
}

// Calls dispatching at least this many entries take the segmented form; narrower ones (decode, verification, short
// prompts) keep the one-warp form, whose fixed cost is smaller there. From kWideSegmentedEntries the segmented form has a
// warp a segment of 32 (1,024 threads), else of 8 (256 threads).
constexpr int kSegmentedEntries     = 1024;
constexpr int kWideSegmentedEntries = 8192;
constexpr int kExpertSlots          = 256; // experts an CTA's threads own

// dispatch_block's result for a wide call (n >= kSegmentedEntries; 2026-11-29: the router stage of a 4,096-column
// prompt call 13.9 -> 4.3 ms over its 48 visits): counts, offsets, jobs and entries as dispatch_block writes them. Each warp owns
// one contiguous segment of the entries (warp w the w-th, a multiple of 32 entries): it counts its segment's entries
// per expert, a thread per expert turns the warps' counts into each warp's starting cursor (the expert's offset plus
// the earlier segments' counts), and every warp ranks its own segment from its cursors. The segments are ascending
// and in warp order, so each expert's entries come out in ascending order, as one warp walking all n would write
// them. One block scan gives each expert its offset and its job index together (count in the low 16 bits,
// has-entries in the high ones), so no thread walks the experts.
template <int Warps>
__device__ void dispatch_block_segmented(const std::int32_t* routed, int columns, int experts, const Workspace& ws) {
    constexpr int kSlotWarps = kExpertSlots / 32; // the warps that own experts (the first; a smaller CTA has no others)
    static_assert(Warps >= kSlotWarps, "a thread an expert");
    __shared__ std::int32_t segment_cursor[Warps][kExpertSlots]; // per (warp, expert): its count, then its cursor
    __shared__ std::int32_t warp_sums[kSlotWarps];
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, n = columns * kTopK;
    const int segment = (n + 32 * Warps - 1) / (32 * Warps) * 32;
    const int seg0 = min(n, warp * segment), seg1 = min(n, seg0 + segment);
    const bool slot = tid < kExpertSlots;
    if (slot) {
#pragma unroll
        for (int w = 0; w < Warps; ++w) { segment_cursor[w][tid] = 0; }
    }
    if (tid < experts) { ws.job_done[tid] = 0U; }
    __syncthreads();
    for (int i = seg0 + lane; i < seg1; i += 32) { atomicAdd(&segment_cursor[warp][routed[i]], 1); }
    __syncthreads();
    int count = 0;
    if (slot) {
#pragma unroll
        for (int w = 0; w < Warps; ++w) { count += segment_cursor[w][tid]; }
    }
    const int packed = count | ((count != 0 ? 1 : 0) << 16);
    int inclusive    = packed;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int v = __shfl_up_sync(0xFFFFFFFFU, inclusive, o);
        if (lane >= o) { inclusive += v; }
    }
    if (slot && lane == 31) { warp_sums[warp] = inclusive; }
    __syncthreads();
    int before = 0;
    if (slot) {
        for (int w = 0; w < warp; ++w) { before += warp_sums[w]; }
    }
    const int exclusive = before + inclusive - packed;
    const int offset = exclusive & 0xFFFF, job = exclusive >> 16;
    if (slot) {
        if (tid < experts) {
            ws.counts[tid]  = count;
            ws.offsets[tid] = offset;
            if (count != 0) { ws.jobs[job] = tid; }
        }
        if (tid == kExpertSlots - 1) {
            const int total = before + inclusive; // every expert slot past `experts` has count 0
            ws.offsets[experts] = total & 0xFFFF;
            *ws.job_count       = total >> 16;
        }
        // Each warp's starting cursor for this thread's expert: the offset, then the earlier segments' counts.
        int running = offset;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const int c            = segment_cursor[w][tid];
            segment_cursor[w][tid] = running;
            running += c;
        }
    }
    __syncthreads();
    // Each segment's entries in ascending order within each expert: 32 entries a step, ranks by matching lanes.
    {
        std::int32_t* cursor        = segment_cursor[warp];
        const unsigned lane_mask_lt = (1U << lane) - 1U;
        for (int base = seg0; base < seg1; base += 32) {
            const int i      = base + lane;
            const int e      = i < seg1 ? routed[i] : -1 - lane; // distinct sentinels past the end
            const unsigned m = __match_any_sync(0xFFFFFFFFU, e);
            if (i < seg1) { ws.entries[cursor[e] + __popc(m & lane_mask_lt)] = i; }
            __syncwarp();
            if (i < seg1 && (m & lane_mask_lt) == 0U) { cursor[e] += __popc(m); }
            __syncwarp();
        }
    }
    __syncthreads();
}

template <int Warps> // 0: the one-warp form; 8 or 32: the segmented one
__global__ void __launch_bounds__(Warps == 0 ? kDispatchThreads : 32 * Warps) dispatch_kernel(Routing routing, int columns, int experts,
                                                                                              Workspace ws) {
    if constexpr (Warps != 0) {
        dispatch_block_segmented<Warps>(routing.experts, columns, experts, ws);
    } else {
        __shared__ std::int32_t cursor[256];
        dispatch_block(routing.experts, columns, experts, ws, cursor);
    }
}

// ---------------------------------------------------------------------------- router

constexpr int kRouteWarps   = 8;  // expert rows a router CTA (one a warp)
constexpr int kRouteThreads = 32 * kRouteWarps;
constexpr int kRouteColumns = 16; // columns a router CTA in wider calls
// Calls of at most this many columns take one column a CTA (more CTAs over the same weight rows; served decode 2026-12-08,
// RTX 5090: faster up to 32 columns, slower from 40, against kRouteColumns a CTA).
constexpr int kRouteNarrowCalls = 32;
constexpr int kRouteChunks      = Inkling::kHidden / 256; // 16-byte chunks of a row a lane holds

// per_cta: the columns a CTA's warps take (route_columns: 1 or kRouteColumns by the call's width; the same logit chains
// whatever the count, so the same bits).
// 1 block an SM: see offloaded_sparse_moe/cuda/ggml_expert.cuh (96 against 120 registers, 4 % slower).
__global__ void __launch_bounds__(kRouteThreads, 1) route_kernel(const std::uint16_t* __restrict__ x, int columns,
                                                              const std::uint16_t* __restrict__ router,
                                                              const float* __restrict__ bias, int experts,
                                                              float route_scale, Workspace ws, std::int32_t* record,
                                                              int per_cta) {
    __shared__ std::int32_t cursor[256];
    __shared__ std::int32_t routed[kRouteNarrowCalls * kTopK]; // the last CTA's slots for its dispatch (narrow calls)
    __shared__ int last;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int row = static_cast<int>(blockIdx.x) * kRouteWarps + warp;
    // The row's weights before the dependency wait (immutable): lane l holds elements 8 (l + 32 j) .. + 7.
    uint4 w[kRouteChunks];
    if (row < experts) {
#pragma unroll
        for (int j = 0; j < kRouteChunks; ++j) {
            w[j] = *reinterpret_cast<const uint4*>(router + static_cast<std::size_t>(row) * Inkling::kHidden + 8 * (lane + 32 * j));
        }
    }
    float lane_bias[detail::kSelectPerLane]; // for the CTA that selects, any of them
    detail::load_lane_bias(bias, experts, lane, lane_bias);
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const int t0 = static_cast<int>(blockIdx.y) * per_cta, t1 = min(columns, t0 + per_cta);
    if (row < experts) {
        for (int t = t0; t < t1; ++t) {
            const std::uint16_t* xt = x + static_cast<std::size_t>(t) * Inkling::kHidden;
            float acc = 0.0F;
#pragma unroll
            for (int j = 0; j < kRouteChunks; ++j) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xt + 8 * (lane + 32 * j));
                const std::uint32_t wa[4] = {w[j].x, w[j].y, w[j].z, w[j].w}, xa[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc = __fmaf_rn(canon::f32_from_bits(wa[q] << 16), canon::f32_from_bits(xa[q] << 16), acc);
                    acc = __fmaf_rn(canon::f32_from_bits(wa[q] & 0xFFFF0000U), canon::f32_from_bits(xa[q] & 0xFFFF0000U), acc);
                }
            }
#pragma unroll
            for (int o = 16; o >= 1; o /= 2) { acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFU, acc, o)); }
            if (lane == 0) { ws.logits[static_cast<std::size_t>(t) * experts + row] = acc; }
        }
    }
    // The last CTA selects every column and dispatches the call. One thread's release, behind a barrier, stands for all its CTA's logits,
    // and its acquire, before one, for all their reads.
    __syncthreads();
    if (tid == 0) { last = acq_rel_add(ws.route_done) == gridDim.x * gridDim.y - 1U ? 1 : 0; }
    __syncthreads();
    if (last == 0) { return; }
    // A narrow call's slots also kept in shared memory: its dispatch reads them there, not back through L2.
    const bool kept = columns <= kRouteNarrowCalls;
    for (int t = warp; t < columns; t += kRouteWarps) {
        detail::select_column(ws.logits + static_cast<std::size_t>(t) * experts, lane_bias, experts, route_scale, lane,
                              ws.routed + t * kTopK, ws.gamma + t * kTopK, kept ? routed + t * kTopK : nullptr);
    }
    __syncthreads();
    dispatch_block(kept ? routed : ws.routed, columns, experts, ws, cursor);
    if (tid == 0) { *ws.route_done = 0U; }
    if (record != nullptr && tid < kTopK) { // the last column's experts: a later call's prefetch hint (relaxed)
        asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(record + tid), "r"(ws.routed[(columns - 1) * kTopK + tid])
                     : "memory");
    }
}

// ---------------------------------------------------------------------------- MXFP8 A16 (W8A16)

namespace a16 = infernix::ops::offloaded_moe::wide; // a16::LimbLoad: how a column's row is read

// W8A16: one mxfp8_expert_rg16_v1 unit times column g's BF16 values at the unit's 32-block (`col`: the block's first
// element), mx_a16_math.cuh's block arithmetic (the prompt route's grouped GEMM shares it). L: the column's load
// (non-coherent for x, L2 for the h another grid writes).
template <a16::LimbLoad L>
__device__ __forceinline__ void mx_a16_unit(const std::uint8_t* unit, const std::uint16_t* col, int lane, int g, int t,
                                            float (&c)[4]) {
    const uint4 w = *reinterpret_cast<const uint4*>(unit + 16 * lane);
    uint2 x0, x1;
    if constexpr (L == a16::LimbLoad::Cg) {
        x0 = __ldcg(reinterpret_cast<const uint2*>(col + 4 * t));
        x1 = __ldcg(reinterpret_cast<const uint2*>(col + 16 + 4 * t));
    } else {
        x0 = __ldg(reinterpret_cast<const uint2*>(col + 4 * t));
        x1 = __ldg(reinterpret_cast<const uint2*>(col + 16 + 4 * t));
    }
    detail::mx_a16_block(detail::mx_a16_fragment(w), x0, x1, detail::ue8m0_value(unit[512 + g]),
                         detail::ue8m0_value(unit[520 + g]), c);
}

template <class G>
struct GateUpMxA16Smem {
    using S = Shape<G, true>;
    alignas(16) std::uint8_t ring[kSplit * kWarps][kDepth][S::kStageBytes];
    std::uint16_t h[kPass][kCtaInter];
};

// gate_up_a8_kernel's shape over BF16 x (two K-half chains, half 0 + half 1); h stays BF16 in the workspace.
template <class G, bool kLora>
__global__ void __launch_bounds__(kGuThreads) gate_up_mx_a16_kernel(Args a) {
    using S = Shape<G, true>;
    static_assert(kSplit == detail::kMxA16GateUpChains, "the prompt route's grouped W8A16 GEMM keeps these chains");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<GateUpMxA16Smem<G>*>(smem_raw);
    pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    JobView v;
    if (!job_view(a, job, v)) { return; }
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int g = lane / 4, t = lane % 4;
    const int rg = warp % kWarps, k_half = warp / kWarps;
    const int group = static_cast<int>(blockIdx.x) * kWarps + rg;
    const std::uint8_t* units =
        v.record + (static_cast<std::size_t>(group) * S::kGateUpBlocks + static_cast<std::size_t>(k_half) * S::kHalfBlocks) *
                       S::kUnit;
    auto& ring       = sm.ring[warp];
    const auto issue = [&](int stage) {
        const std::uint8_t* src = units + static_cast<std::size_t>(stage) * S::kStageBytes;
        for (int i = lane; i < S::kStageBytes / 16; i += 32) { tile::cp_async16(ring[stage % kDepth] + 16 * i, src + 16 * i, 16); }
    };
    const int h_first = static_cast<int>(blockIdx.x) * kCtaInter;
    for (int base = 0; base < v.count; base += kPass) {
        const int n = min(kPass, v.count - base);
#pragma unroll
        for (int k = 0; k < kDepth - 1; ++k) {
            issue(k);
            tile::cp_async_commit();
        }
        const int b0 = k_half * S::kHalfBlocks;
        const std::uint16_t* xg =
            a.x.x16 + static_cast<std::size_t>(a.ws.entries[v.first + base + min(g, n - 1)] / kTopK) * G::kHidden;
        float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (int st = 0; st < S::kStages; ++st) {
            tile::cp_async_wait<kDepth - 2>();
            __syncwarp();
            if (st + kDepth - 1 < S::kStages) { issue(st + kDepth - 1); }
            tile::cp_async_commit();
            const std::uint8_t* stage = ring[st % kDepth];
#pragma unroll
            for (int u = 0; u < S::kStageUnits; ++u) {
                const int b = b0 + st * S::kStageUnits + u;
                mx_a16_unit<a16::LimbLoad::Nc>(stage + u * S::kUnit, xg + 32 * b, lane, g, t, c);
            }
            __syncwarp();
        }
        tile::cp_async_wait<0>();
        __syncthreads();
        auto* half = reinterpret_cast<float (*)[32][4]>(&sm.ring[0][0][0]);
        if (k_half == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { half[rg][lane][i] = c[i]; }
        }
        __syncthreads();
        if (k_half == 0) {
            std::uint16_t y[4], up[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { y[i] = canon::f32_to_bf16_rn(canon::add_rn(c[i], half[rg][lane][i])); }
#pragma unroll
            for (int i = 0; i < 4; ++i) { up[i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[i], 4)); }
            if ((g & 1) == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col = 2 * t + (i & 1);
                    if (col < n) {
                        const int entry = a.ws.entries[v.first + base + col];
                        const int k     = rg * 8 + g / 2 + (i < 2 ? 0 : 4);
                        detail::add_terms<kLora>(a.ws.lora, entry, h_first + k, y[i], up[i]);
                        sm.h[col][k] = swiglu(y[i], up[i], a.routing.gamma[entry], a.bank.gate_softcap, a.bank.up_softcap);
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < n * kCtaInter; i += kGuThreads) {
            const int col = i / kCtaInter, k = i % kCtaInter;
            const int entry = a.ws.entries[v.first + base + col];
            a.ws.h[static_cast<std::size_t>(entry) * G::kInter + h_first + k] = sm.h[col][k];
        }
        __syncthreads(); // the next pass reuses the rings and h
    }
    if (tid == 0) {
        __threadfence();
        release_add(&a.ws.job_done[job]);
    }
}

template <class G>
struct DownMxA16Smem {
    using S = Shape<G, true>;
    alignas(16) std::uint8_t units[S::kDownWarps][S::kDownBytes];
};

// down_a8_kernel's shape over the job's BF16 h rows (one FP32 chain in block order), h read from L2 inside the chains.
// (Rejected 2026-12-08, RTX 5090, the same bits: each pass's h rows staged once in shared memory, passes of 4, never ran
// faster in served decode: +0.0 to +0.5 % a cell.)
template <class G>
__global__ void __launch_bounds__(MxLaunch<G>::kDownThreads) down_mx_a16_kernel(Args a) {
    using S = Shape<G, true>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<DownMxA16Smem<G>*>(smem_raw);
    pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    JobView v;
    if (!job_view(a, job, v)) { return; }
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int g = lane / 4, t = lane % 4;
    const int group = static_cast<int>(blockIdx.x) * S::kDownWarps + warp;
    const std::uint8_t* src = v.record + S::kGateUpBytes + static_cast<std::size_t>(group) * S::kDownBytes;
    for (int i = lane; i < S::kDownBytes / 16; i += 32) { tile::cp_async16(sm.units[warp] + 16 * i, src + 16 * i, 16); }
    tile::cp_async_commit();
    __shared__ int stalled;
    if (tid == 0) { stalled = wait_count(a.ws.job_done + job, static_cast<std::uint32_t>(MxLaunch<G>::kGateUpCtas), a.ws.error) ? 0 : 1; }
    tile::cp_async_wait<0>();
    __syncthreads();
    if (stalled != 0) { return; }
    for (int base = 0; base < v.count; base += kPass) {
        const int n = min(kPass, v.count - base);
        const std::uint16_t* hg =
            a.ws.h + static_cast<std::size_t>(a.ws.entries[v.first + base + min(g, n - 1)]) * G::kInter;
        float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 4
        for (int b = 0; b < S::kDownBlocks; ++b) {
            mx_a16_unit<a16::LimbLoad::Cg>(sm.units[warp] + b * S::kUnit, hg + 32 * b, lane, g, t, c);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 2 * t + (i & 1);
            if (col < n) {
                const int entry = a.ws.entries[v.first + base + col];
                const int row   = group * 16 + g + (i < 2 ? 0 : 8);
                a.outputs[static_cast<std::size_t>(entry) * G::kHidden + row] = canon::f32_to_bf16_rn(c[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------- the BF16 kernels' core

namespace bf16w = ::infernix::ops::offloaded_moe::bf16w;

// A unit's A fragment (rows g, g + 8; elements 2t, 2t + 1 and 2t + 8, 2t + 9): the exact weights from its codes and
// scale bytes.
struct B16A {
    unsigned a0, a1, a2, a3;
};
__device__ __forceinline__ B16A b16_weights(const std::uint8_t* unit, const std::uint32_t* splat, int g, int t) {
    const int pair_q = t >> 1, pair_byte = 2 * (t & 1);
    const unsigned w0 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * pair_q + 4 * g + pair_byte);
    const unsigned w1 = *reinterpret_cast<const std::uint16_t*>(unit + 32 * (2 + pair_q) + 4 * g + pair_byte);
    const unsigned s0 = splat[unit[128 + g]], s1 = splat[unit[136 + g]];
    return {bf16w::pair_weights((w0 | (w0 << 8)) & 0x000F000FU, s0),        // row g, 2t
            bf16w::pair_weights(((w0 >> 4) | (w0 << 4)) & 0x000F000FU, s1), // row g + 8, 2t
            bf16w::pair_weights((w1 | (w1 << 8)) & 0x000F000FU, s0),        // row g, 2t + 8
            bf16w::pair_weights(((w1 >> 4) | (w1 << 4)) & 0x000F000FU, s1)}; // row g + 8, 2t + 8
}
// c[i]: row g + 8 (i >> 1), column 2t + (i & 1) of the tile; b0, b1: column g's BF16 pairs at elements 2t and 2t + 8.
__device__ __forceinline__ void b16_mma(const B16A& a, unsigned b0, unsigned b1, float (&c)[4]) {
    mma_bf16(c[0], c[1], c[2], c[3], a.a0, a.a1, a.a2, a.a3, b0, b1);
}

__device__ __forceinline__ float b16_rs(float amax_w, float denominator) {
    return canon::mul_rn(1024.0F, canon::div_rn(amax_w, denominator));
}

// ---------------------------------------------------------------------------- one column in one launch

// moe_single: a single column's router and experts as one persistent grid of kSingleCtas CTAs, one an SM, so every CTA
// is resident and the grid's waits complete. CTAs 0-15 compute the router's logits (route_kernel's rows: a warp a row,
// its order); every CTA waits for them and selects the column's experts itself (select_column's rule, a thread an
// expert); CTA c then takes job
// c / 18 (jobs in ascending expert id) and its warps the row groups (c % 18) * 8 + warp, each streaming its gate/up row
// group over all of K and then its down row group through one cp.async ring, so the down weights stream while the CTA
// waits for its job's h. The arithmetic is the BF16 kernels' on the column's BF16 x and h (ExpertActivation::A16):
// NVFP4 gate_up_b16_kernel's and down_b16_kernel's four chains (each warp keeps its row group's four chains over all
// of K itself); MXFP8 gate_up_mx_a16_kernel's and down_mx_a16_kernel's (mx_a16_math.cuh's block arithmetic: gate/up the
// two K halves' FP32 chains added half 0 + half 1, down one chain in block order). h goes to the job's BF16 h row; once
// the job's 144 row groups are counted, every down CTA loads it whole. Every value is the separate kernels' bit for
// bit. The last CTA to finish resets the counters.
constexpr int kSingleWarps      = 8;
constexpr int kSingleThreads    = 32 * kSingleWarps;
constexpr int kSingleDepth      = 9;                                // stages of a warp's ring
constexpr int kSingleRowGroups  = 2 * Inkling::kInter / 16;         // a job's gate/up row groups = down's (H / 16)
constexpr int kSingleCtasPerJob = kSingleRowGroups / kSingleWarps;  // 18
constexpr int kSingleCtas       = kTopK * kSingleCtasPerJob;        // 144
constexpr int kSingleExperts    = 128;
constexpr int kRouterCtas       = kSingleExperts / kSingleWarps;    // 16
static_assert(Inkling::kHidden / 16 == kSingleRowGroups && kSingleRowGroups % kSingleWarps == 0, "row groups a CTA");
static_assert(kRouterCtas <= kSingleCtas, "the router's rows on the grid's first CTAs");
// Workspace::single: [0] router CTAs done, [1] CTAs finished, [2 + job] the job's gate/up row groups done.
constexpr int kSingleCounters = 2 + kTopK;

struct SingleArgs {
    Args e;                          // the experts' operands (e.routing unused: the routing is the grid's own)
    const std::uint16_t* x = nullptr; // the router's input row, BF16 [H]
    const std::uint16_t* router = nullptr;
    const float* bias = nullptr;
    float route_scale = 0.0F;
};

// The column's BF16 x and its job's BF16 h; on an NVFP4 bank (not Mx) splat holds the BF16 scale splats.
template <bool Mx>
struct SingleSmem {
    using S = Shape<Inkling, Mx>;
    alignas(16) std::uint8_t ring[kSingleWarps][kSingleDepth][S::kStageBytes];
    alignas(16) std::uint8_t x[2 * Inkling::kHidden];
    alignas(16) std::uint8_t h[2 * Inkling::kInter];
    std::uint32_t splat[Mx ? 1 : 256];
    alignas(16) float keys[kSingleExperts];
    float sel[kTopK];
    std::int32_t routed[kTopK];
    float gamma[kTopK];
    std::int32_t job_slot[kTopK];
    int stalled;
};

// Mx: an MXFP8 bank (W8A16), else NVFP4 (the exact weights in BF16).
template <bool Mx>
__global__ void __launch_bounds__(kSingleThreads, 1) single_kernel(const SingleArgs a) {
    using G = Inkling;
    using S = Shape<G, Mx>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<SingleSmem<Mx>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int g = lane / 4, t = lane % 4;
    const int cta = static_cast<int>(blockIdx.x);
    std::uint32_t* const counters = a.e.ws.single;
    // The router's rows (CTAs 0-15, a warp a row): the weights before the dependency wait, lane l holding elements
    // 8 (l + 32 j) .. + 7, as route_kernel.
    const bool router = cta < kRouterCtas;
    const int row     = cta * kSingleWarps + warp;
    uint4 w[kRouteChunks];
    if (router) {
#pragma unroll
        for (int j = 0; j < kRouteChunks; ++j) {
            w[j] = *reinterpret_cast<const uint4*>(a.router + static_cast<std::size_t>(row) * G::kHidden + 8 * (lane + 32 * j));
        }
    }
    if constexpr (!Mx) {
        for (int i = tid; i < 256; i += kSingleThreads) { sm.splat[i] = bf16w::scale_splat(static_cast<unsigned>(i)); }
    }
    // Dependents launch once the gate/up stream is done (below): launched beside this grid they would pack onto the
    // SMs it leaves free and run there (pdl::enter's note).
    pdl::wait_for_dependencies();
    if (router) {
        float acc = 0.0F;
#pragma unroll
        for (int j = 0; j < kRouteChunks; ++j) {
            const uint4 xv = *reinterpret_cast<const uint4*>(a.x + 8 * (lane + 32 * j));
            const std::uint32_t wa[4] = {w[j].x, w[j].y, w[j].z, w[j].w}, xa[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc = __fmaf_rn(canon::f32_from_bits(wa[q] << 16), canon::f32_from_bits(xa[q] << 16), acc);
                acc = __fmaf_rn(canon::f32_from_bits(wa[q] & 0xFFFF0000U), canon::f32_from_bits(xa[q] & 0xFFFF0000U), acc);
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o /= 2) { acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFU, acc, o)); }
        if (lane == 0) { a.e.ws.logits[row] = acc; }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            release_add(counters + 0);
        }
    }
    // The column's BF16 row (the gate/up's B operand) while the router finishes.
    for (int i = tid; i < 2 * G::kHidden / 8; i += kSingleThreads) {
        reinterpret_cast<uint2*>(sm.x)[i] = reinterpret_cast<const uint2*>(a.e.x.x16)[i];
    }
    if (tid == 0) { sm.stalled = wait_count(counters + 0, kRouterCtas, a.e.ws.error) ? 0 : 1; }
    __syncthreads();
    if (sm.stalled != 0) { return; }
    // The column's selection (select_column's rule, a thread an expert): keys selection_key(sigmoid_c(l_e), bias_e), the top 8 by
    // key (ties to the lower index) in slots of descending key, gamma_j = (s_j / sum8(s)) * route_scale.
    static_assert(kSingleExperts <= kSingleThreads, "a thread an expert");
    float sig = 0.0F;
    if (tid < kSingleExperts) {
        sig          = canon::sigmoid_c(__ldcg(a.e.ws.logits + tid));
        sm.keys[tid] = detail::selection_key(sig, a.bias[tid]);
    }
    __syncthreads();
    if (tid < kSingleExperts) {
        // Four keys a shared load, every load issued before the compares (a loop of dependent loads was ~2 us).
        const float key = sm.keys[tid];
        int rank        = 0;
#pragma unroll
        for (int f = 0; f < kSingleExperts; f += 4) {
            const float4 o = *reinterpret_cast<const float4*>(sm.keys + f);
            rank += (o.x > key || (o.x == key && f < tid)) ? 1 : 0;
            rank += (o.y > key || (o.y == key && f + 1 < tid)) ? 1 : 0;
            rank += (o.z > key || (o.z == key && f + 2 < tid)) ? 1 : 0;
            rank += (o.w > key || (o.w == key && f + 3 < tid)) ? 1 : 0;
        }
        if (rank < kTopK) {
            sm.routed[rank] = tid;
            sm.sel[rank]    = sig;
        }
    }
    __syncthreads();
    if (tid < kTopK) {
        const float sum = canon::add_rn(canon::add_rn(canon::add_rn(sm.sel[0], sm.sel[2]), canon::add_rn(sm.sel[1], sm.sel[3])),
                                        canon::add_rn(canon::add_rn(sm.sel[4], sm.sel[6]), canon::add_rn(sm.sel[5], sm.sel[7])));
        sm.gamma[tid] = canon::mul_rn(canon::div_rn(sm.sel[tid], sum), a.route_scale);
    }
    __syncthreads();
    // Jobs in ascending expert id: job k is the slot whose expert has k smaller ones among the eight.
    if (tid < kTopK) {
        int rank = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) { rank += sm.routed[j] < sm.routed[tid] ? 1 : 0; }
        sm.job_slot[rank] = tid;
        if (cta == 0) { // the call's routing, as moe_route leaves it
            a.e.ws.routed[tid] = sm.routed[tid];
            a.e.ws.gamma[tid]  = sm.gamma[tid];
        }
    }
    __syncthreads();
    const int job    = cta / kSingleCtasPerJob;
    const int slot   = sm.job_slot[job]; // the entry: slot j of column 0
    const int expert = sm.routed[slot];
    const float gamma = sm.gamma[slot];
    const int group  = (cta % kSingleCtasPerJob) * kSingleWarps + warp;
    const std::uint8_t* record = a.e.bank.records + static_cast<std::size_t>(expert) * a.e.bank.record_stride;
    const std::uint8_t* gu     = record + static_cast<std::size_t>(group) * S::kGateUpBlocks * S::kUnit;
    const std::uint8_t* dn     = record + S::kGateUpBytes + static_cast<std::size_t>(group) * S::kDownBytes;
    constexpr int kGu = S::kGateUpBlocks / S::kStageUnits, kDn = S::kDownBlocks / S::kStageUnits, kTotal = kGu + kDn;
    static_assert(kGu % 2 == 0 && (kGu / 2) * S::kStageUnits == S::kHalfBlocks && kTotal >= kSingleDepth,
                  "the K halves are whole stages; a full ring");
    auto& ring       = sm.ring[warp];
    const auto issue = [&](int stage) {
        const std::uint8_t* src = stage < kGu ? gu + static_cast<std::size_t>(stage) * S::kStageBytes
                                              : dn + static_cast<std::size_t>(stage - kGu) * S::kStageBytes;
        for (int i = lane; i < S::kStageBytes / 16; i += 32) {
            tile::cp_async16(ring[stage % kSingleDepth] + 16 * i, src + 16 * i, 16);
        }
    };
#pragma unroll
    for (int k = 0; k < kSingleDepth - 1; ++k) {
        issue(k);
        tile::cp_async_commit();
    }
    // Stage st's units (gate/up blocks st * units .., or down blocks (st - kGu) * units ..) into acc / s.
    // MXFP8: stage st's units into acc (mx_a16_unit's arithmetic, column 0's BF16 values at the unit's 32-block from
    // shared memory).
    const auto step_mx = [&](int st, float (&acc)[4]) {
        tile::cp_async_wait<kSingleDepth - 2>();
        __syncwarp();
        if (st + kSingleDepth - 1 < kTotal) { issue(st + kSingleDepth - 1); }
        tile::cp_async_commit();
        const std::uint8_t* stage = ring[st % kSingleDepth];
        const bool down           = st >= kGu;
        const std::uint8_t* b_row = down ? sm.h : sm.x;
        const int first           = (down ? st - kGu : st) * S::kStageUnits;
#pragma unroll
        for (int u = 0; u < S::kStageUnits; ++u) {
            const int b              = first + u;
            const std::uint8_t* unit = stage + u * S::kUnit;
            const uint2 x0           = *reinterpret_cast<const uint2*>(b_row + 64 * b + 8 * t);
            const uint2 x1           = *reinterpret_cast<const uint2*>(b_row + 64 * b + 32 + 8 * t);
            detail::mx_a16_block(detail::mx_a16_fragment(*reinterpret_cast<const uint4*>(unit + 16 * lane)), x0, x1,
                                 detail::ue8m0_value(unit[512 + g]), detail::ue8m0_value(unit[520 + g]), acc);
        }
        __syncwarp();
    };
    // NVFP4: stage st's units into the four chains c[K half][block parity] of its matrix.
    const auto step16 = [&](int st, float (&c)[2][2][4]) {
        tile::cp_async_wait<kSingleDepth - 2>();
        __syncwarp();
        if (st + kSingleDepth - 1 < kTotal) { issue(st + kSingleDepth - 1); }
        tile::cp_async_commit();
        const std::uint8_t* stage = ring[st % kSingleDepth];
        const bool down           = st >= kGu;
        const std::uint8_t* b_row = down ? sm.h : sm.x;
        const int half_blocks     = down ? S::kDownBlocks / 2 : S::kHalfBlocks;
        const int first           = (down ? st - kGu : st) * S::kStageUnits;
#pragma unroll
        for (int u = 0; u < S::kStageUnits; ++u) {
            const int b       = first + u;
            const B16A w      = b16_weights(stage + u * S::kUnit, sm.splat, g, t);
            const unsigned b0 = *reinterpret_cast<const unsigned*>(b_row + 32 * b + 4 * t);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(b_row + 32 * b + 4 * t + 16);
            b16_mma(w, b0, b1, c[b >= half_blocks ? 1 : 0][b & 1]);
        }
        __syncwarp();
    };
    // Gate/up: MXFP8 c0 over half 0's blocks, c1 over half 1's; NVFP4 the four chains over all of K.
    std::uint16_t y[4], up[4];
    if constexpr (Mx) {
        float c0[4] = {0.0F, 0.0F, 0.0F, 0.0F}, c1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (int st = 0; st < kGu / 2; ++st) { step_mx(st, c0); }
        for (int st = kGu / 2; st < kGu; ++st) { step_mx(st, c1); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { y[i] = canon::f32_to_bf16_rn(canon::add_rn(c0[i], c1[i])); }
    } else {
        float cb[2][2][4] = {};
        for (int st = 0; st < kGu; ++st) { step16(st, cb); }
        const float rs = b16_rs(a.e.bank.amax[2 * expert], a.e.bank.denominators[0]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float acc = canon::add_rn(canon::add_rn(cb[0][0][i], cb[0][1][i]), canon::add_rn(cb[1][0][i], cb[1][1][i]));
            y[i]            = canon::f32_to_bf16_rn(canon::mul_rn(acc, rs));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { up[i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[i], 4)); }
    // Column 0's intermediates (t = 0): gate rows g (even) and g + 8, their up rows from lane + 4, into the job's BF16 h
    // row.
    std::uint16_t* h_row = a.e.ws.h + static_cast<std::size_t>(slot) * G::kInter;
    if (t == 0 && (g & 1) == 0) {
        h_row[group * 8 + g / 2]     = swiglu(y[0], up[0], gamma, a.e.bank.gate_softcap, a.e.bank.up_softcap);
        h_row[group * 8 + g / 2 + 4] = swiglu(y[2], up[2], gamma, a.e.bank.gate_softcap, a.e.bank.up_softcap);
        __threadfence();
    }
    __syncwarp();
    if (lane == 0) { release_add(counters + 2 + job); }
    pdl::trigger_dependents();
    // The job's h, once its 144 row groups are counted (the down weights keep streaming meanwhile): its BF16 row as its
    // 18 CTAs wrote it.
    __syncthreads();
    if (tid == 0) { sm.stalled = wait_count(counters + 2 + job, kSingleRowGroups, a.e.ws.error) ? 0 : 1; }
    __syncthreads();
    if (sm.stalled != 0) {
        tile::cp_async_wait<0>();
        return;
    }
    {
        const auto* src = reinterpret_cast<const uint4*>(h_row);
        for (int i = tid; i < 2 * G::kInter / 16; i += kSingleThreads) { reinterpret_cast<uint4*>(sm.h)[i] = __ldcg(src + i); }
    }
    __syncthreads();
    // Down: MXFP8 one FP32 chain in block order; NVFP4 the four chains.
    float cd[4]        = {0.0F, 0.0F, 0.0F, 0.0F};
    float cbd[2][2][4] = {};
    for (int st = kGu; st < kTotal; ++st) {
        if constexpr (Mx) {
            step_mx(st, cd);
        } else {
            step16(st, cbd);
        }
    }
    tile::cp_async_wait<0>();
    if (t == 0) {
        std::uint16_t lo, hi;
        if constexpr (Mx) {
            lo = canon::f32_to_bf16_rn(cd[0]);
            hi = canon::f32_to_bf16_rn(cd[2]);
        } else {
            const float rs = b16_rs(a.e.bank.amax[2 * expert + 1], a.e.bank.denominators[1]);
            const auto out = [&](int i) {
                return canon::f32_to_bf16_rn(canon::mul_rn(
                    canon::add_rn(canon::add_rn(cbd[0][0][i], cbd[0][1][i]), canon::add_rn(cbd[1][0][i], cbd[1][1][i])), rs));
            };
            lo = out(0);
            hi = out(2);
        }
        std::uint16_t* out = a.e.outputs + static_cast<std::size_t>(slot) * G::kHidden + group * 16 + g;
        out[0] = lo;
        out[8] = hi;
    }
    // The last CTA resets the counters for the next call (every CTA has passed every wait).
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (acq_rel_add(counters + 1) == gridDim.x - 1U) {
#pragma unroll
            for (int i = 0; i < kSingleCounters; ++i) { counters[i] = 0U; }
        }
    }
}

/// ---------------------------------------------------------------------------- NVFP4 BF16 (A16 decode and verification)

// The narrow route's NVFP4 experts on BF16 activations (ExpertActivation::A16: decode and verification calls, any
// width, one column included). Every step is one BF16 tensor-core MMA (m16n8k16: A the 16 rows' exact weights
// c S 2^-10, B a column's BF16 x or h, the hardware's FP32 accumulate). Per output (weight row r, column c) the
// 16-element blocks of K are summed in four FP32 chains from +0, chain (q, p) over the blocks of K half q whose index has
// parity p, in ascending order; acc = ((c00 + c01) + (c10 + c11)), y = bf16(fl32(acc * rs)) with rs = fl32(1024 *
// fl32(amax_w / denominator)); h = the softcapped SwiGLU times gamma (BF16), stored by entry. A D element depends on its
// own row and column alone, so a column's bits do not depend on the call's other columns, its position or the width.
// Gate/up: a CTA of 4 row groups x 2 K halves (a warp each, its half streamed through its own 3-stage cp.async ring, a
// stage's chunks issued unrolled), the job's columns in passes of 8 kB16Tiles columns whose n8 tiles share each unit's
// decoded weights (a pass of one live tile runs a one-tile body), B read from x16 through L1; K half 1's sums handed over
// in the rings' memory, so a CTA takes 29,696 bytes and three fit an SM (24 warps). Down: a CTA of 8 row groups (a warp each
// over all of K through its own ring, the first stages issued before the wait for its job's count), the pass's h rows
// staged once in shared memory for the CTA (passes of kPass).
// (2026-12-06, RTX 5090, one layer, cold L2: 33.8 / 161.4 / 374.6 us at 1 / 8 / 64 columns against the checkpoint
// arithmetic's 32.1 / 159.3 / 373.0; the down pass's h read from L2 inside the chains had cost 108 against 66 us.)
// Rejected forms (2026-12-08, RTX 5090, the same bits): x staged in shared memory (one-tile passes) led the two-tile L1
// form in the op bench from 32 columns (cold L2: 16 columns 239.8 / 238.9 us, 32 323.9 / 327.9, 64 374.6 / 384.0), but
// served decode (1-8 requests x 2-8 verify rows, 2-64 columns) ran faster at every measured width with this form than
// with staging from 32 columns and, below, two-tile passes on a 4-stage ring at two CTAs an SM (the second tile issued
// under a false predicate): -0.7 to -3.0 % a cell.
constexpr int kB16Rgs      = 4;                                  // gate/up row groups a CTA
constexpr int kB16Warps    = 2 * kB16Rgs;                        // x 2 K halves
constexpr int kB16Threads  = 32 * kB16Warps;
constexpr int kB16Depth    = 3;                                  // stages of a gate/up warp's ring
constexpr int kB16GuCtas   = 2 * Inkling::kInter / 16 / kB16Rgs; // 36 a job
constexpr int kB16CtaInter = 8 * kB16Rgs;                        // a gate/up CTA's intermediates (its 64 rows)
constexpr int kB16Tiles    = 2;                                  // n8 tiles a pass

struct GateUpB16Smem {
    using S    = Shape<Inkling, false>;
    using Half = float[kB16Rgs][kB16Tiles][32][4]; // K half 1's sums (c10 + c11), in the rings' memory
    std::uint32_t splat[256];
    alignas(16) std::uint8_t ring[kB16Warps][kB16Depth][S::kStageBytes];
    std::uint16_t h[8 * kB16Tiles][kB16CtaInter];
    static_assert(sizeof(Half) <= sizeof(ring), "the half sums fit the rings");
};

template <bool Exact, bool kLora>
__global__ void __launch_bounds__(kB16Threads, 3) gate_up_b16_kernel(Args a) {
    constexpr int Pass = 8 * kB16Tiles;
    using G = Inkling;
    using S = Shape<G, false>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm   = *reinterpret_cast<GateUpB16Smem*>(smem_raw);
    auto& half = *reinterpret_cast<GateUpB16Smem::Half*>(static_cast<void*>(&sm.ring[0][0][0]));
    pdl::trigger_dependents(); // the down pass may launch and copy its weights; it reads h after its job's count
    const int job = static_cast<int>(blockIdx.y);
    JobView v;
    if (!job_view(a, job, v)) { return; }
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int g = lane / 4, t = lane % 4;
    const int rg = warp % kB16Rgs, k_half = warp / kB16Rgs;
    const int group = static_cast<int>(blockIdx.x) * kB16Rgs + rg;
    const std::uint8_t* units =
        v.record + (static_cast<std::size_t>(group) * S::kGateUpBlocks + static_cast<std::size_t>(k_half) * S::kHalfBlocks) * S::kUnit;
    static_assert(S::kStages >= kB16Depth && S::kStageUnits % 2 == 0, "a full ring; whole block pairs a stage");
    auto& ring       = sm.ring[warp];
    const std::uint64_t policy = ops::l2_weight_policy(kExpertsLeaveL2);
    const auto issue = [&](int stage) {
        const std::uint8_t* src = units + static_cast<std::size_t>(stage) * S::kStageBytes;
        constexpr int kChunks   = S::kStageBytes / 16;
#pragma unroll
        for (int j = 0; j < (kChunks + 31) / 32; ++j) {
            const int i = lane + 32 * j;
            if (kChunks % 32 == 0 || j < kChunks / 32 || i < kChunks) {
                ops::cp_async_hint<16, ops::Cache::cg>(ring[stage % kB16Depth] + 16 * i, src + 16 * i, policy);
            }
        }
    };
    for (int w = tid; w < 256; w += kB16Threads) { sm.splat[w] = bf16w::scale_splat(static_cast<unsigned>(w)); }
    const float rs    = b16_rs(a.bank.amax[2 * v.expert], a.bank.denominators[0]);
    const int h_first = static_cast<int>(blockIdx.x) * kB16CtaInter;
    const detail::SwigluCaps caps = detail::swiglu_caps(a.bank.gate_softcap, a.bank.up_softcap);
    for (int base = 0; base < v.count; base += Pass) {
        const int n    = min(Pass, v.count - base);
        const int live = (n + 7) / 8; // the n8 tiles holding a column (block-uniform)
#pragma unroll
        for (int k = 0; k < kB16Depth - 1; ++k) {
            issue(k);
            tile::cp_async_commit();
        }
        __syncthreads(); // the splat table; the previous pass's h and half sums
        // The pass over T n8 tiles (T = kB16Tiles, or 1 when one tile holds the pass's columns).
        const auto pass = [&](auto tiles) {
            constexpr int T = decltype(tiles)::value;
            // Column g of each tile's x row at this half (padding columns repeat the pass's last).
            const std::uint16_t* xg[T];
#pragma unroll
            for (int m = 0; m < T; ++m) {
                const int col = min(8 * m + g, n - 1);
                xg[m] = a.x.x16 + static_cast<std::size_t>(a.ws.entries[v.first + base + col] / kTopK) * G::kHidden +
                        16 * k_half * S::kHalfBlocks + 2 * t;
            }
            float c0[T][4] = {}, c1[T][4] = {}; // the half's even and odd blocks
            for (int st = 0; st < S::kStages; ++st) {
                tile::cp_async_wait<kB16Depth - 2>();
                __syncwarp();
                if (st + kB16Depth - 1 < S::kStages) { issue(st + kB16Depth - 1); }
                tile::cp_async_commit();
                const std::uint8_t* stage = ring[st % kB16Depth];
#pragma unroll
                for (int u = 0; u < S::kStageUnits; ++u) {
                    const int b    = st * S::kStageUnits + u; // within the half (the halves are whole stages of even size)
                    const B16A w   = b16_weights(stage + u * S::kUnit, sm.splat, g, t);
#pragma unroll
                    for (int m = 0; m < T; ++m) {
                        if (T > 1 && m >= live) { continue; }
                        const unsigned b0 = __ldg(reinterpret_cast<const unsigned*>(xg[m] + 16 * b));
                        const unsigned b1 = __ldg(reinterpret_cast<const unsigned*>(xg[m] + 16 * b + 8));
                        b16_mma(w, b0, b1, (u & 1) == 0 ? c0[m] : c1[m]);
                    }
                }
                __syncwarp();
            }
            tile::cp_async_wait<0>();
            __syncthreads(); // every warp is done with its ring (and its copies landed): the half sums take its memory
            if (k_half == 1) {
#pragma unroll
                for (int m = 0; m < T; ++m) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { half[rg][m][lane][i] = canon::add_rn(c0[m][i], c1[m][i]); }
                }
            }
            __syncthreads();
            if (k_half == 0) {
#pragma unroll
                for (int m = 0; m < T; ++m) {
                    if (T > 1 && m >= live) { continue; }
                    std::uint16_t y[4], up[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float acc = canon::add_rn(canon::add_rn(c0[m][i], c1[m][i]), half[rg][m][lane][i]);
                        y[i]            = canon::f32_to_bf16_rn(canon::mul_rn(acc, rs));
                    }
                    // Rows g and g + 8 are gate rows for even g (row 2i is intermediate i's gate, 2i + 1 its up): the up
                    // row's outputs come from lane + 4.
#pragma unroll
                    for (int i = 0; i < 4; ++i) { up[i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[i], 4)); }
                    if ((g & 1) == 0) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int col = 8 * m + 2 * t + (i & 1);
                            if (col < n) {
                                const int entry = a.ws.entries[v.first + base + col];
                                const int k     = rg * 8 + g / 2 + (i < 2 ? 0 : 4);
                                detail::add_terms<kLora>(a.ws.lora, entry, h_first + k, y[i], up[i]);
                                sm.h[col][k] = detail::swiglu_pick<Exact>(y[i], up[i], a.routing.gamma[entry], caps);
                            }
                        }
                    }
                }
            }
        };
        if (live == 1) {
            pass(std::integral_constant<int, 1>{});
        } else {
            pass(std::integral_constant<int, kB16Tiles>{});
        }
        __syncthreads();
        // h to global (a column's 32 intermediates, coalesced).
        for (int i = tid; i < n * kB16CtaInter; i += kB16Threads) {
            const int col = i / kB16CtaInter, k = i % kB16CtaInter;
            const int entry = a.ws.entries[v.first + base + col];
            a.ws.h[static_cast<std::size_t>(entry) * G::kInter + h_first + k] = sm.h[col][k];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        release_add(&a.ws.job_done[job]);
    }
}

// Down: a CTA of kB16DnWarps row groups (a warp each, over all of K, its units streamed through its own cp.async ring;
// the first stages issued before the wait for its job's count), the pass's h rows (kPass columns) staged once in shared
// memory for the CTA's warps (rows of kB16HStride bytes: conflict-free B fragments).
constexpr int kB16DnWarps   = 8;
constexpr int kB16DnThreads = 32 * kB16DnWarps;
constexpr int kB16DnCtas    = Inkling::kHidden / 16 / kB16DnWarps; // 18 a job
constexpr int kB16DnDepth   = 3;
constexpr int kB16HStride   = Inkling::kInter * 2 + 16;            // 2,320 bytes: row g at bank 4g

struct DownB16Smem {
    using S = Shape<Inkling, false>;
    std::uint32_t splat[256];
    alignas(16) std::uint8_t ring[kB16DnWarps][kB16DnDepth][S::kStageBytes];
    alignas(16) std::uint8_t h[kPass][kB16HStride];
};

__global__ void __launch_bounds__(kB16DnThreads) down_b16_kernel(Args a) {
    using G = Inkling;
    using S = Shape<G, false>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<DownB16Smem*>(smem_raw);
    pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    JobView v;
    if (!job_view(a, job, v)) { return; }
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int g = lane / 4, t = lane % 4;
    const int group = static_cast<int>(blockIdx.x) * kB16DnWarps + warp;
    const std::uint8_t* units = v.record + S::kGateUpBytes + static_cast<std::size_t>(group) * S::kDownBytes;
    constexpr int kStages = S::kDownBlocks / S::kStageUnits; // 9
    constexpr int kHalf   = S::kDownBlocks / 2;              // 36
    static_assert(kStages >= kB16DnDepth && S::kDownBlocks % S::kStageUnits == 0 && kHalf % 2 == 0, "whole stages; a full ring");
    auto& ring       = sm.ring[warp];
    const std::uint64_t policy = ops::l2_weight_policy(kExpertsLeaveL2);
    const auto issue = [&](int stage) {
        const std::uint8_t* src = units + static_cast<std::size_t>(stage) * S::kStageBytes;
        for (int i = lane; i < S::kStageBytes / 16; i += 32) {
            ops::cp_async_hint<16, ops::Cache::cg>(ring[stage % kB16DnDepth] + 16 * i, src + 16 * i, policy);
        }
    };
    // The weights do not depend on h: the first stages start before the wait.
#pragma unroll
    for (int k = 0; k < kB16DnDepth - 1; ++k) {
        issue(k);
        tile::cp_async_commit();
    }
    for (int w = tid; w < 256; w += kB16DnThreads) { sm.splat[w] = bf16w::scale_splat(static_cast<unsigned>(w)); }
    __shared__ int stalled;
    if (tid == 0) { stalled = wait_count(a.ws.job_done + job, static_cast<std::uint32_t>(kB16GuCtas), a.ws.error) ? 0 : 1; }
    __syncthreads();
    if (stalled != 0) {
        tile::cp_async_wait<0>();
        return;
    }
    const float rs = b16_rs(a.bank.amax[2 * v.expert + 1], a.bank.denominators[1]);
    for (int base = 0; base < v.count; base += kPass) {
        const int n = min(kPass, v.count - base);
        if (base != 0) { // the next pass streams the weights again
            __syncthreads(); // every warp is done with the previous pass's h and ring
#pragma unroll
            for (int k = 0; k < kB16DnDepth - 1; ++k) {
                issue(k);
                tile::cp_async_commit();
            }
        }
        // The pass's h rows (BF16 [I] each, L2: another grid wrote them) into shared memory.
        constexpr int kChunks = G::kInter * 2 / 16; // 144 16-byte chunks a row
        for (int i = tid; i < n * kChunks; i += kB16DnThreads) {
            const int col = i / kChunks, ch = i % kChunks;
            const int entry = a.ws.entries[v.first + base + col];
            *reinterpret_cast<uint4*>(sm.h[col] + 16 * ch) =
                __ldcg(reinterpret_cast<const uint4*>(a.ws.h + static_cast<std::size_t>(entry) * G::kInter) + ch);
        }
        __syncthreads();
        const std::uint8_t* hrow = sm.h[min(g, n - 1)] + 4 * t;
        float c[2][2][4] = {}; // [K half][block parity]
        for (int st = 0; st < kStages; ++st) {
            tile::cp_async_wait<kB16DnDepth - 2>();
            __syncwarp();
            if (st + kB16DnDepth - 1 < kStages) { issue(st + kB16DnDepth - 1); }
            tile::cp_async_commit();
            const std::uint8_t* stage = ring[st % kB16DnDepth];
#pragma unroll
            for (int u = 0; u < S::kStageUnits; ++u) {
                const int blk     = st * S::kStageUnits + u;
                const B16A w      = b16_weights(stage + u * S::kUnit, sm.splat, g, t);
                const unsigned b0 = *reinterpret_cast<const unsigned*>(hrow + 32 * blk);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(hrow + 32 * blk + 16);
                b16_mma(w, b0, b1, c[blk >= kHalf ? 1 : 0][blk & 1]);
            }
            __syncwarp();
        }
        tile::cp_async_wait<0>();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 2 * t + (i & 1);
            if (col < n) {
                const int entry = a.ws.entries[v.first + base + col];
                const int row   = group * 16 + g + (i < 2 ? 0 : 8);
                const float acc = canon::add_rn(canon::add_rn(c[0][0][i], c[0][1][i]), canon::add_rn(c[1][0][i], c[1][1][i]));
                a.outputs[static_cast<std::size_t>(entry) * G::kHidden + row] = canon::f32_to_bf16_rn(canon::mul_rn(acc, rs));
            }
        }
    }
}

// ---------------------------------------------------------------------------- launches

std::size_t align256(std::size_t v) { return (v + 255) / 256 * 256; }

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string("w4a4_sparse_moe ") + what + ": " + cudaGetErrorString(error)); }
}

template <class Kernel>
void allow_shared(Kernel kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
}

// route_kernel's columns a CTA in a call of `columns`: one up to kRouteNarrowCalls columns, else kRouteColumns.
int route_columns(int columns) { return columns <= kRouteNarrowCalls ? 1 : kRouteColumns; }

// The workspace's planes in order (workspace_bytes and carve_workspace walk the same list).
template <class Take>
Workspace layout(std::int32_t experts, std::int32_t intermediate, std::int32_t capacity, ExpertActivation activation,
                 Take&& take) {
    if (capacity <= 0 || capacity > kMaxCapacity) {
        throw std::invalid_argument("w4a4_sparse_moe: a workspace holds 1..8191 columns");
    }
    const std::size_t e = static_cast<std::size_t>(experts), c = static_cast<std::size_t>(capacity);
    const std::size_t m = c * kTopK, i = static_cast<std::size_t>(intermediate);
    Workspace w;
    w.capacity   = capacity;
    w.logits     = reinterpret_cast<float*>(take(c * e * 4));
    w.routed     = reinterpret_cast<std::int32_t*>(take(m * 4));
    w.gamma      = reinterpret_cast<float*>(take(m * 4));
    w.route_done = reinterpret_cast<std::uint32_t*>(take(4));
    w.counts     = reinterpret_cast<std::int32_t*>(take(e * 4));
    w.offsets    = reinterpret_cast<std::int32_t*>(take((e + 1) * 4));
    w.entries    = reinterpret_cast<std::int32_t*>(take(m * 4));
    w.jobs       = reinterpret_cast<std::int32_t*>(take(e * 4));
    w.job_count  = reinterpret_cast<std::int32_t*>(take(4));
    w.job_done   = reinterpret_cast<std::uint32_t*>(take(e * 4));
    w.h          = reinterpret_cast<std::uint16_t*>(take(m * i * 2));
    w.h_amax     = reinterpret_cast<std::uint32_t*>(take(m * 4));
    w.error      = reinterpret_cast<std::uint32_t*>(take(4));
    w.single     = reinterpret_cast<std::uint32_t*>(take(kSingleCounters * 4));
    if (activation != ExpertActivation::A16) { // A16 prompt calls quantize no row; A8's (A4R3's) prompt rows hold two (three) terms
        const std::size_t terms = activation == ExpertActivation::A8 ? 2 : activation == ExpertActivation::A4R3 ? 3 : 1;
        w.x_plane = reinterpret_cast<std::uint8_t*>(take(m * terms * kPromptXRowBytes));
        w.h_plane = reinterpret_cast<std::uint8_t*>(take(m * terms * kPromptHRowBytes));
    }
    if (activation == ExpertActivation::A8 || activation == ExpertActivation::A4R3) {
        w.slots  = reinterpret_cast<std::int32_t*>(take(m * 4));
        w.x_amax = reinterpret_cast<float*>(take(c * 4));
    }
    w.tiles      = reinterpret_cast<std::int32_t*>(take(2 * (e + m / 16 + 1) * 4)); // tiles of 16 entries or more
    w.pass_tiles = reinterpret_cast<std::int32_t*>(take(4 * 4));
    w.job_records = reinterpret_cast<const std::uint8_t**>(take(e * sizeof(void*)));
    w.swiglu     = reinterpret_cast<float*>(take(std::size_t{2} * 65536 * 4));
    return w;
}

} // namespace

std::size_t workspace_bytes(std::int32_t experts, std::int32_t intermediate, std::int32_t capacity,
                            ExpertActivation activation) {
    std::size_t total = 0;
    (void)layout(experts, intermediate, capacity, activation, [&](std::size_t bytes) {
        total += align256(bytes);
        return static_cast<std::byte*>(nullptr);
    });
    return total;
}

Workspace carve_workspace(void* base, std::int32_t experts, std::int32_t intermediate, std::int32_t capacity,
                          ExpertActivation activation) {
    auto* p = static_cast<std::byte*>(base);
    return layout(experts, intermediate, capacity, activation, [&](std::size_t bytes) {
        std::byte* out = p;
        p += align256(bytes);
        return out;
    });
}

void moe_route(const std::uint16_t* x, std::int32_t columns, const std::uint16_t* router, const float* bias,
               std::int32_t experts, std::int32_t hidden, float route_scale, const Workspace& workspace,
               cudaStream_t stream, std::int32_t* record) {
    if (hidden != Inkling::kHidden || experts < kTopK || experts > 256 || columns <= 0 || columns > workspace.capacity) {
        throw std::invalid_argument("w4a4_sparse_moe router: H = 2304, kTopK..256 experts, 1..capacity columns");
    }
    const int per_cta = route_columns(columns);
    const dim3 grid((experts + kRouteWarps - 1) / kRouteWarps, (columns + per_cta - 1) / per_cta);
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, {grid, dim3(kRouteThreads), 0, stream}, route_kernel, x,
                                columns, router, bias, experts, route_scale, workspace, record, per_cta));
    check_launch("router");
}

namespace {
// The prompt route's selection: a warp per column, eight a CTA.
__global__ void __launch_bounds__(kRouteThreads) select_kernel(const float* __restrict__ logits, int columns,
                                                               const float* __restrict__ bias, int experts,
                                                               float route_scale, Workspace ws) {
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    float lane_bias[detail::kSelectPerLane];
    detail::load_lane_bias(bias, experts, lane, lane_bias);
    pdl::wait_for_dependencies();
    const int t = static_cast<int>(blockIdx.x) * kRouteWarps + warp;
    if (t >= columns) { return; }
    detail::select_column(logits + static_cast<std::size_t>(t) * experts, lane_bias, experts, route_scale, lane,
                          ws.routed + t * kTopK, ws.gamma + t * kTopK);
}
} // namespace

void moe_select(const float* logits, std::int32_t columns, const float* bias, std::int32_t experts, float route_scale,
                const Workspace& workspace, cudaStream_t stream) {
    if (experts < kTopK || experts > 256 || columns <= 0 || columns > workspace.capacity) {
        throw std::invalid_argument("w4a4_sparse_moe select: kTopK..256 experts, 1..capacity columns");
    }
    const dim3 grid((columns + kRouteWarps - 1) / kRouteWarps);
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, {grid, dim3(kRouteThreads), 0, stream}, select_kernel,
                                logits, columns, bias, experts, route_scale, workspace));
    check_launch("select");
    moe_dispatch(routed_routing(workspace), columns, experts, workspace, stream);
}

void moe_dispatch(const Routing& routing, std::int32_t columns, std::int32_t experts, const Workspace& workspace,
                  cudaStream_t stream) {
    if (columns <= 0 || columns > workspace.capacity || experts <= 0 || experts > 256) {
        throw std::invalid_argument("w4a4_sparse_moe dispatch: 1..capacity columns and at most 256 experts");
    }
    const int n = columns * kTopK;
    const pdl::LaunchConfig narrow{dim3(1), dim3(kDispatchThreads), 0, stream};
    if (n >= kWideSegmentedEntries) {
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, {dim3(1), dim3(1024), 0, stream}, dispatch_kernel<32>, routing,
                                    columns, experts, workspace));
    } else {
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, narrow,
                                    n >= kSegmentedEntries ? dispatch_kernel<8> : dispatch_kernel<0>, routing, columns,
                                    experts, workspace));
    }
    check_launch("dispatch");
}

namespace {
// Sets the instance's shared-memory attributes (every launch of it follows a check here) and whether its grid fits.
template <bool Mx>
bool single_fits() {
    allow_shared(single_kernel<Mx>, sizeof(SingleSmem<Mx>));
    int device = 0, sms = 0, blocks = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, single_kernel<Mx>, kSingleThreads, sizeof(SingleSmem<Mx>)));
    return blocks >= 1 && static_cast<long long>(blocks) * sms >= kSingleCtas;
}
} // namespace

bool moe_single_supported(ExpertFormat format, ExpertActivation activation) {
    static const bool nvfp4 = single_fits<false>();
    static const bool mx    = single_fits<true>();
    if (activation != ExpertActivation::A16) { return false; } // decode and verify calls run A16
    return format == ExpertFormat::Nvfp4FourOverSix ? nvfp4 : mx;
}

void moe_single(const std::uint16_t* x, const Activations& rows, const std::uint16_t* router, const float* bias,
                float route_scale, const Bank& bank, const Workspace& workspace, std::uint16_t* outputs,
                cudaStream_t stream) {
    using G = Inkling;
    if (bank.hidden != G::kHidden || bank.intermediate != G::kInter || bank.experts != kSingleExperts ||
        rows.columns != 1 || workspace.capacity < 1) {
        throw std::invalid_argument("w4a4_sparse_moe single: one column of Inkling 2's [128, 2304, 1152] banks");
    }
    if (rows.activation != ExpertActivation::A16 || rows.x16 == nullptr) {
        throw std::invalid_argument("w4a4_sparse_moe single: A16, the column's BF16 row");
    }
    if (!moe_single_supported(bank.format, rows.activation)) {
        throw std::invalid_argument("w4a4_sparse_moe single: the device cannot hold its grid resident");
    }
    SingleArgs args;
    if (workspace.lora.terms != nullptr) { throw std::invalid_argument("w4a4_sparse_moe single: low-rank gate and up terms need the route first"); }
    args.e           = Args{rows, Routing{workspace.routed, workspace.gamma}, bank, workspace, outputs};
    args.x           = x;
    args.router      = router;
    args.bias        = bias;
    args.route_scale = route_scale;
    const bool mx    = bank.format == ExpertFormat::Mxfp8;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic,
                                {dim3(kSingleCtas), dim3(kSingleThreads), mx ? sizeof(SingleSmem<true>) : sizeof(SingleSmem<false>),
                                 stream},
                                mx ? single_kernel<true> : single_kernel<false>, args));
    check_launch("single");
}

void moe_clear_counters(const Workspace& workspace, cudaStream_t stream) {
    if (workspace.route_done == nullptr || workspace.single == nullptr) {
        throw std::invalid_argument("w4a4_sparse_moe clear: a carved workspace");
    }
    CUDA_CHECK(cudaMemsetAsync(workspace.route_done, 0, sizeof(std::uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(workspace.single, 0, kSingleCounters * sizeof(std::uint32_t), stream));
}

namespace testing {
void leave_stalled_single_counters(const Workspace& workspace, cudaStream_t stream) {
    std::array<std::uint32_t, kSingleCounters> counts{};
    counts[0] = kRouterCtas;
    counts[1] = static_cast<std::uint32_t>(kSingleCtas - kSingleCtasPerJob);
    counts[2] = static_cast<std::uint32_t>(kSingleRowGroups - 1);
    for (int job = 1; job < kTopK; ++job) { counts[2 + job] = static_cast<std::uint32_t>(kSingleRowGroups); }
    CUDA_CHECK(cudaMemcpyAsync(workspace.single, counts.data(), sizeof(counts), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
} // namespace testing

void moe_experts(const Activations& x, const Routing& routing, const Bank& bank, const Workspace& workspace,
                 std::uint16_t* outputs, cudaStream_t stream) {
    using G = Inkling;
    if (bank.hidden != G::kHidden || bank.intermediate != G::kInter || bank.experts <= 0 || bank.experts > 256) {
        throw std::invalid_argument("w4a4_sparse_moe: the kernels are built for Inkling 2's [E, 2304, 1152] banks");
    }
    if (x.columns <= 0 || x.columns > workspace.capacity) {
        throw std::invalid_argument("w4a4_sparse_moe: 1..capacity columns");
    }
    if (x.activation != ExpertActivation::A16 || x.x16 == nullptr) {
        throw std::invalid_argument("w4a4_sparse_moe: the narrow route runs A16 (decode and verify calls, the columns' BF16 "
                                    "rows); prompt calls take moe_experts_prompt");
    }
    if (bank.format == ExpertFormat::Nvfp4FourOverSix && x.columns > kMaxColumns) {
        throw std::invalid_argument("w4a4_sparse_moe: NVFP4 calls take at most 128 columns (a workspace's h rows)");
    }
    const Args args{x, routing, bank, workspace, outputs};
    const bool adapted = workspace.lora.terms != nullptr;
    // A job per expert with entries: at most min(E, columns * top_k) jobs; CTAs past the job count exit.
    const int jobs = std::min(bank.experts, x.columns * kTopK);
    if (bank.format == ExpertFormat::Mxfp8) {
        using S = Shape<G, true>;
        static const bool configured = [] {
            allow_shared(gate_up_mx_a16_kernel<G, false>, sizeof(GateUpMxA16Smem<G>));
            allow_shared(gate_up_mx_a16_kernel<G, true>, sizeof(GateUpMxA16Smem<G>));
            allow_shared(down_mx_a16_kernel<G>, sizeof(DownMxA16Smem<G>));
            return true;
        }();
        (void)configured;
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized,
                                    {dim3(MxLaunch<G>::kGateUpCtas, jobs), dim3(kGuThreads), sizeof(GateUpMxA16Smem<G>), stream},
                                    adapted ? gate_up_mx_a16_kernel<G, true> : gate_up_mx_a16_kernel<G, false>, args));
        check_launch("MXFP8 A16 gate/up");
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic,
                                    {dim3(MxLaunch<G>::kDownCtas, jobs), dim3(MxLaunch<G>::kDownThreads), sizeof(DownMxA16Smem<G>), stream},
                                    down_mx_a16_kernel<G>, args));
        check_launch("MXFP8 A16 down");
        return;
    }
    // NVFP4 on BF16 tensor cores.
    static const bool configured = [] {
        allow_shared(gate_up_b16_kernel<true, false>, sizeof(GateUpB16Smem));
        allow_shared(gate_up_b16_kernel<false, false>, sizeof(GateUpB16Smem));
        allow_shared(gate_up_b16_kernel<true, true>, sizeof(GateUpB16Smem));
        allow_shared(gate_up_b16_kernel<false, true>, sizeof(GateUpB16Smem));
        allow_shared(down_b16_kernel, sizeof(DownB16Smem));
        return true;
    }();
    (void)configured;
    const bool exact = detail::swiglu_caps_exact(bank.gate_softcap, bank.up_softcap);
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized,
                                {dim3(kB16GuCtas, jobs), dim3(kB16Threads), sizeof(GateUpB16Smem), stream},
                                adapted ? (exact ? gate_up_b16_kernel<true, true> : gate_up_b16_kernel<false, true>)
                                        : (exact ? gate_up_b16_kernel<true, false> : gate_up_b16_kernel<false, false>),
                                args));
    check_launch("NVFP4 BF16 gate/up");
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic,
                                {dim3(kB16DnCtas, jobs), dim3(kB16DnThreads), sizeof(DownB16Smem), stream},
                                down_b16_kernel, args));
    check_launch("NVFP4 BF16 down");
}

namespace {
// moe_prefetch_l2's kernel: thread 0 gathers the distinct experts, then every thread issues 16 KB pieces of their
// records' first `bytes` (one piece a thread for 8 NVFP4 experts' gate/up: 8 x 183 pieces).
constexpr int kPrefetchThreads = 128, kPrefetchMax = 16, kPrefetchCtas = 12;
__global__ void __launch_bounds__(kPrefetchThreads) prefetch_l2_kernel(const std::int32_t* experts, int count,
                                                                         const std::uint8_t* records, std::uint64_t stride,
                                                                         std::uint64_t bytes, int bank_experts) {
    __shared__ int ids[kPrefetchMax];
    __shared__ int distinct;
    if (threadIdx.x == 0) {
        int m = 0;
        for (int i = 0; i < count; ++i) {
            int e; // relaxed: a route's record may be rewritten concurrently (a stale hint, never undefined)
            asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(e) : "l"(experts + i) : "memory");
            if (e < 0 || e >= bank_experts) { continue; }
            bool seen = false;
            for (int j = 0; j < m; ++j) { seen = seen || ids[j] == e; }
            if (!seen) { ids[m++] = e; }
        }
        distinct = m;
    }
    __syncthreads();
    constexpr std::uint64_t kPiece = 16384;
    const std::uint64_t pieces     = (bytes + kPiece - 1) / kPiece;
    const std::uint64_t total      = pieces * static_cast<std::uint64_t>(distinct);
    for (std::uint64_t i = blockIdx.x * std::uint64_t{kPrefetchThreads} + threadIdx.x; i < total;
         i += std::uint64_t{gridDim.x} * kPrefetchThreads) {
        const std::uint64_t at = (i % pieces) * kPiece;
        const auto piece       = static_cast<unsigned>(bytes - at < kPiece ? bytes - at : kPiece);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(records + static_cast<std::uint64_t>(ids[i / pieces]) * stride + at),
                     "r"(piece)
                     : "memory");
    }
}
} // namespace

void moe_prefetch_l2(const std::int32_t* experts, std::int32_t count, const Bank& bank, std::uint64_t bytes,
                     cudaStream_t stream) {
    if (experts == nullptr || count <= 0 || count > kPrefetchMax || bytes == 0 || bytes % 16 != 0 ||
        bytes > bank.record_stride || bank.record_stride % 16 != 0) {
        throw std::invalid_argument("w4a4_sparse_moe prefetch: 1-16 experts, a 16-byte multiple of their records");
    }
    prefetch_l2_kernel<<<kPrefetchCtas, kPrefetchThreads, 0, stream>>>(experts, count, bank.records, bank.record_stride,
                                                                        bytes, bank.experts);
    check_launch("expert prefetch");
}

} // namespace infernix::ops::w4a4_moe
