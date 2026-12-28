// The chunked recurrence's warp-local structure (one producer warp with a four-stage mbarrier packet
// ring, each consumer warp owning all 128 keys of eight value columns in registers, the product B
// operands transposed from accumulators with movmatrix, the control matrices in A-fragment order) is
// ported from NInfer (Apache-2.0), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/
// chunk_recurrence.cuh. The arithmetic is Infernix's (launch.h): NInfer's single-BF16 S and Delta
// operands and single-TF32 control products are not used. The power-of-two scaling of the Q/K packet rows
// follows NInfer's chunk_prepare.cuh, here into FP16.
#include "ops/linear_attention/gated_delta_net/chunked/consumer.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/chunked/prepare.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail::gated_delta_net::chunked {
namespace {

template <int DV>
inline constexpr int kConsumers = DV / 8;
template <int DV>
inline constexpr int kThreads = (kConsumers<DV> + 1) * 32;
inline constexpr int kStages = 4;

__device__ __forceinline__ int load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void store_release(int* p, int v) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Waits for a chunk's flag; false after two seconds of its own running time (a gap between two looks at the clock counts for a
// millisecond at most: a grid can lose the GPU to another program). The flags and the work counter are cleared by a call of their own right before the
// kernel, and the driver can lose that call without a word when the memory is short, which only a later wait reports (core/device.h). The
// kernel must then still end, and touch nothing but its own arrays (IC-D384).
__device__ __forceinline__ bool wait_ready(const int* flag) {
    std::uint64_t last = 0, waited = 0;
    for (unsigned polls = 1; load_acquire(flag) == 0; ++polls) {
        __nanosleep(32);
        if (polls % 4096 != 0) { continue; }
        std::uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (last != 0) { waited += min(now - last, std::uint64_t{1'000'000}); }
        last = now;
        if (waited > 2'000'000'000ULL) { return false; }
    }
    return true;
}

// A lane's part of a chunk that never came, as NaN in every format the stage holds: the call's outputs say so.
template <int DV>
__device__ __forceinline__ void poison_stage(typename RecurrenceShared<DV>::Stage& stage, int lane) {
    auto* const words = reinterpret_cast<uint4*>(&stage);
    for (int i = lane; i < static_cast<int>(sizeof(stage) / sizeof(uint4)); i += 32) { words[i] = make_uint4(0x7FFF7FFFU, 0x7FFF7FFFU, 0x7FFF7FFFU, 0x7FFF7FFFU); }
}

// Fp16 selects GdnChunkArithmetic::Fp16Accumulate (launch.h), otherwise Compensated. State is the stored
// state's element type (float, or __half under fp16-gdn-state). Each of the first value_heads * 128/DV CTAs
// serves a DV-column stripe of one value head: DV/8 consumer warps and one producer warp. Fused: the CTAs
// past those run prepare (prepare.cuh) for the work counter's items in chunk-major order and publish each
// item's ready flag, on which the producers wait before they copy a chunk's packets.
template <int DV, bool Fp16, class State, bool Fused, bool Normalize>
__global__ __launch_bounds__(kThreads<DV>, (DV >= 64 ? 1 : 2)) void chunk_recurrence_kernel(
    Arguments args, QkChunk* __restrict__ qk_workspace, ControlChunk* __restrict__ control_workspace,
    int* __restrict__ ready) {
    extern __shared__ __align__(256) unsigned char backing[];
    const int lane   = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int chunks = chunk_count(args.tokens);
    const int stripes = args.value_heads * (kStateDim / DV);
    if constexpr (Fused) {
        if (static_cast<int>(blockIdx.x) >= stripes) {
            __shared__ int item_shared;
            auto& psm       = *reinterpret_cast<PrepareShared*>(backing);
            const int total = chunks * args.qk_heads;
            for (;;) {
                if (threadIdx.x == 0) item_shared = atomicAdd(ready + total, 1);
                __syncthreads();
                const int item = item_shared;
                if (static_cast<unsigned>(item) >= static_cast<unsigned>(total)) return; // unsigned: a counter that was not cleared
                prepare_chunk<Normalize>(args, qk_workspace, control_workspace, psm, item % args.qk_heads,
                                         item / args.qk_heads);
                // prepare_chunk ended with a block barrier after the last control store.
                if (threadIdx.x == 0) {
                    __threadfence();
                    store_release(ready + item, 1);
                }
            }
        }
    }
    auto& sm                    = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int head              = blockIdx.x / (kStateDim / DV);
    const int value_start       = blockIdx.x % (kStateDim / DV) * DV;
    const int qh                = head / (args.value_heads / args.qk_heads);
    const QkChunk* qk           = qk_workspace + static_cast<std::int64_t>(qh) * chunks;
    const ControlChunk* control = control_workspace + static_cast<std::int64_t>(head) * chunks;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kStages; ++i) {
            cta_mbarrier_init(&sm.full[i], 32);
            cta_mbarrier_init(&sm.empty[i], kConsumers<DV>);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp == kConsumers<DV>) {
        [[maybe_unused]] bool lost = false;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages;
            if (chunk >= kStages) cta_mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            if constexpr (Fused) {
                lost = lost || !wait_ready(ready + chunk * args.qk_heads + qh);
                if (lost) {
                    poison_stage<DV>(sm.stage[slot], lane);
                    cta_mbarrier_arrive(&sm.full[slot]);
                    continue;
                }
            }
            load_stage<DV>(sm.stage[slot], args, qk, control, head, value_start, chunk, lane);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(&sm.full[slot]))
                         : "memory");
        }
    } else {
        consume<DeltaRule, DV, Fp16, State>(sm, args, head, value_start + warp * 8, chunks, lane);
    }
}

template <int DV, bool Fp16, class State, bool Fused, bool Normalize>
void launch(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, DeviceExecutionView execution) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>) > sizeof(PrepareShared) ? sizeof(RecurrenceShared<DV>)
                                                                                         : sizeof(PrepareShared);
    const auto kernel = chunk_recurrence_kernel<DV, Fp16, State, Fused, Normalize>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    const int stripes = args.value_heads * (kStateDim / DV);
    int blocks        = stripes;
    if constexpr (Fused) {
        // Only fused when every stripe CTA and at least one prepare CTA can be resident at once (the stripe CTAs
        // wait on prepare, prepare waits on nothing); launch_chunked checked.
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads<DV>, shared_bytes));
        const int items = chunk_count(args.tokens) * args.qk_heads;
        // launch_chunked measured fused_capacity on one form of the kernel; this form must leave the same room, or
        // a stripe CTA would wait on a prepare CTA that cannot become resident (a hang, not a wrong answer).
        const int room = per_sm * execution.multiprocessor_count - stripes;
        if (room < 1) {
            throw std::logic_error("gated delta net: the fused chunked kernel needs every stripe CTA and a prepare CTA "
                                   "resident at once");
        }
        blocks += std::min(room, items);
        CUDA_CHECK(cudaMemsetAsync(ready, 0, (static_cast<std::size_t>(items) + 1) * sizeof(int), execution.stream));
    }
    kernel<<<blocks, kThreads<DV>, shared_bytes, execution.stream>>>(args, qk, control, ready);
    CUDA_CHECK(cudaGetLastError());
}

template <int DV, bool Fused, bool Normalize>
void dispatch(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, DeviceExecutionView execution,
              GdnChunkArithmetic arithmetic) {
    const bool fp16 = arithmetic == GdnChunkArithmetic::Fp16Accumulate;
    if (args.fp16_state) {
        if (fp16) return launch<DV, true, __half, Fused, true>(args, qk, control, ready, execution);
        return launch<DV, false, __half, Fused, Normalize>(args, qk, control, ready, execution);
    }
    if (fp16) return launch<DV, true, float, Fused, true>(args, qk, control, ready, execution);
    return launch<DV, false, float, Fused, Normalize>(args, qk, control, ready, execution);
}

template <bool Fused, bool Normalize>
void dispatch_tile(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready,
                   DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    switch (value_tile(args.value_heads, execution.multiprocessor_count)) {
    case 64:
        return dispatch<64, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    case 32:
        return dispatch<32, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    case 16:
        return dispatch<16, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    default:
        return dispatch<8, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    }
}

// Resident CTAs of the fused kernel for this tile (the largest dynamic shared memory of its forms).
template <int DV>
int fused_capacity(int multiprocessor_count) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>) > sizeof(PrepareShared) ? sizeof(RecurrenceShared<DV>)
                                                                                         : sizeof(PrepareShared);
    const auto kernel = chunk_recurrence_kernel<DV, false, float, true, true>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads<DV>, shared_bytes));
    return per_sm * multiprocessor_count;
}

} // namespace

int value_tile(int value_heads, int multiprocessor_count) {
    // Each consumer warp's chain of tensor products is the critical path, so a warp wants an SM
    // sub-partition of its own: the widest stripe (DV/8 consumers and one producer a CTA, one CTA an SM)
    // whose CTAs still fit one wave, and 64 columns beyond that. RTX 5090, 2026-12-05
    // (gated_delta_net_bench --force-chunked, 4,096 tokens, Compensated): 32 value heads 32 columns
    // 222 us, 16 345, 64 343; 48 value heads 64 columns 349 us, 32 353 (the 22 SMs given a second CTA
    // finish last), 16 522. Two CTAs on one SM put their consumers on the same sub-partitions.
    const auto heads = static_cast<std::int64_t>(value_heads);
    if (heads * 16 <= multiprocessor_count) return 8;
    if (heads * 8 <= multiprocessor_count) return 16;
    if (heads * 4 <= multiprocessor_count) return 32;
    return 64;
}

void launch_recurrence(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                       DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    dispatch_tile<false, true>(args, const_cast<QkChunk*>(qk), const_cast<ControlChunk*>(control), nullptr,
                               execution, arithmetic);
}

void launch_chunked(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, bool normalize_qk,
                    DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    const int tile    = value_tile(args.value_heads, execution.multiprocessor_count);
    const int stripes = args.value_heads * (kStateDim / tile);
    int capacity      = 0;
    switch (tile) {
    case 64: capacity = fused_capacity<64>(execution.multiprocessor_count); break;
    case 32: capacity = fused_capacity<32>(execution.multiprocessor_count); break;
    case 16: capacity = fused_capacity<16>(execution.multiprocessor_count); break;
    default: capacity = fused_capacity<8>(execution.multiprocessor_count); break;
    }
    if (stripes >= capacity) {
        launch_prepare(args, qk, control, normalize_qk, execution.stream, arithmetic);
        launch_recurrence(args, qk, control, execution, arithmetic);
        return;
    }
    if (normalize_qk) return dispatch_tile<true, true>(args, qk, control, ready, execution, arithmetic);
    return dispatch_tile<true, false>(args, qk, control, ready, execution, arithmetic);
}

} // namespace infernix::ops::detail::gated_delta_net::chunked
