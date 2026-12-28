#pragma once

// What the tiles for the few columns of a reply have in common, whatever their arithmetic (nvfp4_f16_tile.cuh: BF16 values on FP16 tensor cores;
// nvfp4_terms_tile.cuh: two 4-bit terms): y = W x over 4-bit weights, one block an SM.
//
// A warp has 8 R whole rows, or a K slice of them, for all of its block's columns.
//
// The activations of a chunk of 128 values are one contiguous run, a record a column, so a stage of shared memory is one bulk copy, which the block's first
// thread issues when every warp has left the stage. No warp waits for another one's arithmetic, and none is spent on copying.
//
// K slices are summed apart and joined in their order, whether warps of a block compute them side by side (Beside) or blocks on different SMs (Apart: each
// leaves its sums in global memory and the last to arrive joins them, so an SM reads a slice of the activations only): the same bits.
//
// A block of the gate and up projection has 128 rows, a whole chunk of the down projection's input. It says when its chunk is written (`ready`), and the down
// projection's blocks, which take the SMs as the first of these blocks leave them, start on the chunks that are there: the first and the last block end up to
// 20 us apart. They launch as programmatic dependents, so only once every block they may wait for is running and has cleared its word; those wait for nothing.
//
// A block needs its SM to itself from its start. One that starts beside another kernel's block is slow to its end: 6.9 us instead of 3.2 for every pair of 26 while the
// others run, and the whole launch waits for it (RTX 5090, 27 December 2026: 20 us a layer of 180). The likely reason: an SM divides its memory between shared memory
// and L1 by the blocks it has and keeps that while one runs, and in the smaller L1 a pair's codes on their way no longer fit at once. Blocks that take more than half
// an SM's registers cannot start beside the kernels of a layer. For those that take less, see Idle, and the residual step's launch (residual_rms_fused.cu).

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/dynamic_shared.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kNvfp4TileChunk = 128; // values

__device__ __forceinline__ void nvfp4_tile_bulk_copy(void* to, const void* from, unsigned bytes, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(to)), "l"(from), "r"(bytes), "r"(smem_addr(barrier)) : "memory");
}

// A word another SM writes. Not __ldcv: the kernel two before this one read the same word, and that may still answer from this SM's L1.
__device__ __forceinline__ unsigned nvfp4_tile_acquire(const unsigned* word) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

struct Nvfp4TileOperands {
    const std::uint8_t* x; // records among `stride` columns, from the launch's first column on
    const std::uint8_t *codes, *scales;
    int rows, k, tokens, stride; // rows: of the output; tokens: this launch's
    float alpha;                 // what the sums are multiplied by
    bool streamed;
    // Slices apart: [slices][tokens][rows] sums, and arrivals by row block, zero before and after every launch.
    float* parts;
    unsigned* arrivals;
    // A word a chunk of the gated product, 1 when it is written: set by the gate and up projection, awaited by the down projection. Null: the input is written
    // by a kernel that ends before this one's dependency wait returns.
    unsigned* ready;
};

// silu(gate) up with the model's BF16 roundings (nvfp4_rounded_mlp_fused.cu's RoundedSwiGluProduct): ups[i] = the product of gates[i] and ups[i], the scaled sums, with
// silu's quotient without its branch where every gate of the lane allows it.
template <int N>
__device__ __forceinline__ void nvfp4_tile_products(float (&gates)[N], float (&ups)[N]) {
    const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
    bool special       = false;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        gates[i] = rounded(gates[i]);
        special  = special || !(gates[i] >= -80.0F && gates[i] <= 3.4028234663852886e38F); // silu_in_range's test
    }
    if (special) {
#pragma unroll 1
        for (int i = 0; i < N; ++i) { ups[i] = rounded(rounded(silu(gates[i])) * rounded(ups[i])); }
        return;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        bool never = false;
        ups[i]     = rounded(rounded(silu_in_range(gates[i], never)) * rounded(ups[i]));
    }
}

enum class Nvfp4TileSlices { Beside, Apart };
// TB: blocks of 16 columns. R: blocks of 8 weight rows a warp; of the paired projection half of them are gate's, half up's. Units: warps a slice. Stages: chunks
// of activations in shared memory. Record: bytes of a column's chunk. Early: whether Nvfp4TileOperands::ready counts. Idle: warps that leave at once and are there
// for the registers they take.
template <int TB_, int R_, int Slices_, Nvfp4TileSlices Join_, int Units_, int Stages_, int Record_, bool Early_, int Idle_ = 0>
struct Nvfp4TileShape {
    static constexpr int TB = TB_, R = R_, Slices = Slices_, Units = Units_, Stages = Stages_, kRecord = Record_;
    static constexpr Nvfp4TileSlices kJoin = Slices == 1 ? Nvfp4TileSlices::Beside : Join_;
    static constexpr int kInner = kJoin == Nvfp4TileSlices::Beside ? Slices : 1; // slices side by side
    static constexpr int kTokens = 16 * TB, kWarps = kInner * Units, kThreads = 32 * kWarps, kBlockThreads = kThreads + 32 * Idle_;
    static constexpr int kSliceBytes = kTokens * kRecord, kStageBytes = kInner * kSliceBytes;
    static constexpr int kPartialBytes = (kInner - 1) * Units * TB * R * 32 * 16;
    static constexpr int kRingBytes = Stages * kStageBytes > kPartialBytes ? Stages * kStageBytes : kPartialBytes, kSharedBytes = kRingBytes + 16 * Stages;
    static constexpr bool kEarly = Early_;
    static_assert(Stages >= 2 && kSharedBytes <= 99 * 1024);
};

// Where a thread is. Paired: the gate and up projection, whose rows are the product's and whose weights have twice as many.
template <class S, bool Paired>
struct Nvfp4TilePlace {
    static constexpr int kRowBlocks = Paired ? S::R / 2 : S::R; // a warp's, of the output
    static_assert(!Paired || S::R % 2 == 0);
    int lane, warp, unit, inner, g, j, slice, block, row0, token0, chunks, chunk0;
    bool real; // a last block of rows may pass the matrix: its warps past the end read the last rows again and store nothing
    int first; // of the rows of lane (g, j)

    __device__ __forceinline__ explicit Nvfp4TilePlace(const Nvfp4TileOperands& p) {
        const int tid = static_cast<int>(threadIdx.x);
        lane = tid & 31, warp = tid >> 5, unit = warp / S::kInner, inner = warp % S::kInner;
        g = lane >> 2, j = lane & 3;
        slice = S::kJoin == Nvfp4TileSlices::Apart ? static_cast<int>(blockIdx.z) : inner;
        // The first blocks to start are the first to end: those of the gate and up projection take the first chunks of the down projection's three slices in turn.
        block  = Paired ? static_cast<int>(blockIdx.x % 3 * (gridDim.x / 3) + blockIdx.x / 3) : static_cast<int>(blockIdx.x);
        row0   = (block * S::Units + unit) * 8 * kRowBlocks;
        token0 = static_cast<int>(blockIdx.y) * S::kTokens;
        chunks = p.k / kNvfp4TileChunk / S::Slices, chunk0 = slice * chunks;
        real  = row0 < p.rows;
        first = real ? row0 + g : p.rows - 8 * kRowBlocks + g;
    }
};

// The product's words are cleared before the weights are loaded, for which the fence would wait. Nothing still reads them: a block of the down projection that did
// lets this kernel start only after its last look.
template <class S, bool Paired>
__device__ __forceinline__ void nvfp4_tile_clear_ready(const Nvfp4TileOperands& p, const Nvfp4TilePlace<S, Paired>& at) {
    if constexpr (Paired && S::kEarly) {
        static_assert(S::Units * 8 * Nvfp4TilePlace<S, Paired>::kRowBlocks == kNvfp4TileChunk);
        if (threadIdx.x == 0) {
            *const_cast<volatile unsigned*>(p.ready + at.block) = 0U;
            __threadfence();
        }
    }
}
template <class S, bool Paired>
__device__ __forceinline__ void nvfp4_tile_set_ready(const Nvfp4TileOperands& p, const Nvfp4TilePlace<S, Paired>& at) {
    if constexpr (Paired && S::kEarly) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) { *const_cast<volatile unsigned*>(p.ready + at.block) = 1U; }
    }
}

// The chunks of the columns on their way through shared memory, S::Stages of them.
template <class S, bool Paired>
struct Nvfp4TileRing {
    static constexpr bool kAwaits = !Paired && S::kEarly && S::Slices > 1; // the down projection
    const Nvfp4TileOperands& p;
    const Nvfp4TilePlace<S, Paired>& at;
    unsigned char* ring;
    std::uint64_t *full, *empty;
    unsigned run;
    bool awaits;
    int known;

    __device__ __forceinline__ Nvfp4TileRing(const Nvfp4TileOperands& operands, const Nvfp4TilePlace<S, Paired>& place, unsigned char* shared) : p(operands), at(place), ring(shared) {
        full   = reinterpret_cast<std::uint64_t*>(shared + S::kRingBytes);
        empty  = full + S::Stages;
        run    = min(S::kTokens, (p.tokens - at.token0 + 15) / 16 * 16) * S::kRecord;
        awaits = kAwaits && p.ready != nullptr;
        known  = awaits ? 0 : at.chunks;
    }

    __device__ __forceinline__ void stage(int c) const { // by one thread
        const int s = c % S::Stages;
        cta_mbarrier_arrive_expect_tx(full + s, S::kInner * run);
#pragma unroll
        for (int i = 0; i < S::kInner; ++i) {
            nvfp4_tile_bulk_copy(ring + s * S::kStageBytes + i * S::kSliceBytes, p.x + (static_cast<std::int64_t>((at.slice + i) * at.chunks + c) * p.stride + at.token0) * S::kRecord, run, full + s);
        }
    }
    // The first warp, before a stage of chunk c: until every slice's chunks to c are written. One round trip looks at the next 32 (10 of each of three slices).
    // After some 2^22 of them (seconds) it goes on without: the driver can lose the launch that writes the chunks when the memory is
    // short, which the host's next wait reports (core/device.h), and nobody reads this tile's result then.
    __device__ __forceinline__ void await(int c) {
        if (!kAwaits || c < known) { return; }
        constexpr int kEach = 32 / S::kInner;
        int looks           = 1 << 22;
        do {
            const int s = at.lane / kEach, look = known + at.lane % kEach;
            const unsigned there = __ballot_sync(0xffffffffU, s >= S::kInner || look >= at.chunks || nvfp4_tile_acquire(p.ready + (at.slice - at.inner + s) * at.chunks + look) != 0U);
            int ahead = kEach;
#pragma unroll
            for (int i = 0; i < S::kInner; ++i) {
                const unsigned missing = ~there >> (i * kEach) & (0xffffffffU >> (32 - kEach));
                if (missing != 0U) { ahead = min(ahead, __ffs(static_cast<int>(missing)) - 1); }
            }
            known += ahead;
        } while (c >= known && --looks != 0);
        if (looks == 0) { known = at.chunks; }
        __syncwarp();
        if (at.lane == 0) { asm volatile("fence.proxy.async;" ::: "memory"); } // the blocks that said so wrote the chunks through the generic proxy
    }
    // The block's first steps: every thread, before anything reads what the kernel before writes.
    __device__ __forceinline__ void begin() {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < S::Stages; ++i) { cta_mbarrier_init(full + i, 1), cta_mbarrier_init(empty + i, S::kWarps); }
            cta_mbarrier_fence_init();
        }
        __syncthreads();
        if (!awaits) { pdl::wait_for_dependencies(); }
        if constexpr (Paired) {
            if (threadIdx.x == 0) { pdl::trigger_dependents(); } // one thread's is the block's, and this one has cleared the block's word
        }
        if (at.warp == 0) {
            if (at.lane == 0) { asm volatile("fence.proxy.async;" ::: "memory"); } // the kernel before wrote x through the generic proxy
            for (int c = 0; c < min(S::Stages, at.chunks); ++c) {
                await(c);
                if (at.lane == 0) { stage(c); }
            }
        }
    }
    // The first warp's part of chunk c, before it computes it: the stage of the chunk before, once every warp has left it.
    __device__ __forceinline__ void refill(int c) {
        if (at.warp != 0 || c == 0 || c + S::Stages - 1 >= at.chunks) { return; }
        await(c + S::Stages - 1);
        if (at.lane == 0) {
            cta_mbarrier_wait(empty + (c - 1) % S::Stages, (c - 1) / S::Stages & 1);
            stage(c + S::Stages - 1);
        }
    }
    __device__ __forceinline__ void enter(int c) const { cta_mbarrier_wait(full + c % S::Stages, c / S::Stages & 1); }
    __device__ __forceinline__ void leave(int c) const {
        fence_reads_before_async_refill();
        __syncwarp(); // every lane's reads of the stage are done
        if (at.lane == 0) { cta_mbarrier_arrive(empty + c % S::Stages); }
    }
    // Once the weights are read.
    __device__ __forceinline__ void end() const {
        if constexpr (!Paired) {
            // After `ready` too: the kernel before has written every chunk by now, and what follows this one may rely on its end. A second wait costs nothing.
            if constexpr (kAwaits) { pdl::wait_for_dependencies(); }
            pdl::trigger_dependents();
        }
    }
};

// The slices' sums joined in their order; false: this warp's outputs are another one's to write.
template <class S, bool Paired>
__device__ __forceinline__ bool nvfp4_tile_join(const Nvfp4TileOperands& p, const Nvfp4TilePlace<S, Paired>& at, unsigned char* shared, float (&sum)[S::TB][S::R][4]) {
    constexpr int TB = S::TB, R = S::R;
    const int tid = static_cast<int>(threadIdx.x), lane = at.lane;
    if constexpr (S::kJoin == Nvfp4TileSlices::Apart) {
        static_assert(!Paired);
        // A lane's pairs of sums where the output has their rows.
        const auto place = [&](int s, int t, int r, int e) {
            return reinterpret_cast<float2*>(p.parts + (static_cast<std::int64_t>(s) * p.tokens + at.token0 + t * 16 + at.g + 8 * e) * p.rows + r * 8 + at.row0 + 2 * at.j);
        };
        const auto each = [&](auto&& body) {
            if (!at.real) { return; }
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (at.token0 + t * 16 + at.g + 8 * e >= p.tokens) { continue; }
#pragma unroll
                    for (int r = 0; r < R; ++r) body(t, r, e);
                }
        };
        const auto store = [&](int t, int r, int e) { *place(at.slice, t, r, e) = make_float2(sum[t][r][2 * e], sum[t][r][2 * e + 1]); };
        auto* const seen        = reinterpret_cast<volatile unsigned*>(shared);
        unsigned* const arrived = p.arrivals + blockIdx.y * gridDim.x + blockIdx.x;
        __syncthreads(); // the ring is read
        if (tid == 0) { *seen = nvfp4_tile_acquire(arrived); }
        __syncthreads();
        if (*seen != S::Slices - 1) { // else the others' sums are there, and this block's need not leave it
            each(store);
            __threadfence();
            __syncthreads();
            if (tid == 0) { *seen = atomicAdd(arrived, 1U); }
            __syncthreads();
            if (*seen != S::Slices - 1) { return false; }
        }
        if (tid == 0) { *arrived = 0; }
        __threadfence();
        each([&](int t, int r, int e) {
            float v[2] = {0.F, 0.F};
#pragma unroll
            for (int s = 0; s < S::Slices; ++s) {
                const float2 part = s == at.slice ? make_float2(sum[t][r][2 * e], sum[t][r][2 * e + 1]) : __ldcv(place(s, t, r, e));
                v[0] = s == 0 ? part.x : v[0] + part.x, v[1] = s == 0 ? part.y : v[1] + part.y;
            }
            sum[t][r][2 * e] = v[0], sum[t][r][2 * e + 1] = v[1];
        });
    } else if constexpr (S::kInner > 1) {
        __syncthreads();
        const auto kept = [&](int s, int t, int r) { return reinterpret_cast<float4*>(shared) + (((s - 1) * S::Units + at.unit) * TB * R + t * R + r) * 32 + lane; };
        if (at.slice != 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r) *kept(at.slice, t, r) = make_float4(sum[t][r][0], sum[t][r][1], sum[t][r][2], sum[t][r][3]);
        }
        __syncthreads();
        if (at.slice != 0) { return false; }
#pragma unroll
        for (int s = 1; s < S::Slices; ++s)
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4 v = *kept(s, t, r);
                    sum[t][r][0] += v.x, sum[t][r][1] += v.y, sum[t][r][2] += v.z, sum[t][r][3] += v.w;
                }
    }
    return at.real;
}

// The columns of a lane's sums: i = 2 t + e has column token0 + 16 t + g + 8 e.
template <class S, bool Paired>
__device__ __forceinline__ int nvfp4_tile_token(const Nvfp4TilePlace<S, Paired>& at, int i) { return at.token0 + i / 2 * 16 + at.g + 8 * (i % 2); }

// y [rows, tokens] BF16 = value(i, r, 0 or 1) of the lane's columns i and row blocks r.
template <class S, class Value>
__device__ __forceinline__ void nvfp4_tile_store(const Nvfp4TileOperands& p, const Nvfp4TilePlace<S, false>& at, __nv_bfloat16* out, const Value& value) {
#pragma unroll
    for (int i = 0; i < S::TB * 2; ++i) {
        const int token = nvfp4_tile_token(at, i);
        if (token >= p.tokens) { continue; }
#pragma unroll
        for (int r = 0; r < S::R; ++r) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(token) * p.rows + at.row0 + 8 * r + 2 * at.j) = __floats2bfloat162_rn(value(i, r, 0), value(i, r, 1));
        }
    }
}

// One launch of a tile's kernel, whose first parameters are `parameters`.
template <class Shape, bool Paired, auto Kernel, class... Parameters>
void launch_nvfp4_tile(const Nvfp4TileOperands& p, cudaStream_t stream, const Parameters&... parameters) {
    // Two blocks on an SM would run at half speed while other SMs idle: more than half its shared memory keeps a second one off.
    constexpr int kAlone = 52 * 1024;
    const int bytes      = prepare_dynamic_shared<(Shape::kSharedBytes > kAlone ? Shape::kSharedBytes : kAlone), Kernel, true>();
    constexpr int rows   = Shape::Units * 8 * (Paired ? Shape::R / 2 : Shape::R);
    const dim3 grid(static_cast<unsigned>((p.rows + rows - 1) / rows), static_cast<unsigned>((p.tokens + Shape::kTokens - 1) / Shape::kTokens),
                    Shape::kJoin == Nvfp4TileSlices::Apart ? Shape::Slices : 1);
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(Shape::kBlockThreads), static_cast<std::size_t>(bytes), stream}, Kernel, parameters...));
}

} // namespace infernix::ops::detail
