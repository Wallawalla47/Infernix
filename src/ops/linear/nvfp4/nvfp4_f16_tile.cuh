#pragma once

// The tile of nvfp4_f16.h: y = W x over 4-bit weights for the few columns of a round, on FP16 tensor cores with FP16 accumulation.
//
// A warp has 8 R whole rows, or a K slice of them, for all of its block's columns. It loads their codes from global memory straight into registers, a pair of
// 128-value chunks (whole 128-byte lines: half lines at two times cost a third more, RTX 5090, 26 December 2026) at a time, and widens each once, whatever
// the columns. Lane (g, j) holds codes 32j .. 32j + 31 of row g of a chunk: 16 bytes, one load, eight k16 steps.
//
// From 32 columns on the board's power is the limit: at 575 W the SMs' clock falls until the products take the time (2.26 GHz of 2.9 at 48 columns with the
// first form of this tile, 27 December 2026). So what counts is the work beside the products. A pair of chunks is one FP16 sum, which stays in registers
// (64 products a sum took four times the conversions and additions), and a warp takes as many rows as its registers hold, so that a load of activations serves
// more products: together 5 % of a layer at 32 to 64 columns' time, on the same tensor core instructions.
//
// The activations of a chunk are one contiguous run (nvfp4_f16_place), so a stage of shared memory is one bulk copy, which the block's first thread issues
// when every warp has left the stage. No warp waits for another one's arithmetic, and none is spent on copying.
//
// K slices are summed apart and joined in their order, whether warps of a block compute them side by side (Beside) or blocks on different SMs (Apart: each
// leaves its sums in global memory and the last to arrive joins them, so an SM reads a slice of the activations only): the same bits.
//
// A block of the gate and up projection has 128 rows, a whole chunk of the down projection's input. It says when its chunk is written (`ready`), and the down
// projection's blocks, which take the SMs as the first of these blocks leave them, start on the chunks that are there: the first and the last block end up to
// 20 us apart. They launch as programmatic dependents, so only once every block they may wait for is running and has cleared its word; those wait for nothing.
//
// A block has about 32 KiB of codes on their way at a time (a pair of chunks of 256 rows). With 48 to 96 KiB a layer of one column takes 4 to 6 % longer:
// the first loads of 160 blocks then stand in the queue before what the kernel ahead of them still reads. Fetching further ahead into L2 cost 6 to 23 %.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_f16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops::detail {

inline constexpr int kNvfp4F16ChunkBytes = 2 * kNvfp4F16Chunk; // of a column

__device__ __forceinline__ unsigned nvfp4_f16_mul(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// Bytes 2 Half and 2 Half + 1 of a code word, each a pair of E2M1 values.
template <int Half>
__device__ __forceinline__ void nvfp4_f16_widen(unsigned word, unsigned& low, unsigned& high) {
    if constexpr (Half == 0) {
        asm("{\n.reg .b8 p, q;\nmov.b32 {p, q, _, _}, %2;\ncvt.rn.f16x2.e2m1x2 %0, p;\ncvt.rn.f16x2.e2m1x2 %1, q;\n}" : "=r"(low), "=r"(high) : "r"(word));
    } else {
        asm("{\n.reg .b8 p, q;\nmov.b32 {_, _, p, q}, %2;\ncvt.rn.f16x2.e2m1x2 %0, p;\ncvt.rn.f16x2.e2m1x2 %1, q;\n}" : "=r"(low), "=r"(high) : "r"(word));
    }
}
__device__ __forceinline__ uint4 nvfp4_f16_load_codes(const std::uint8_t* p, std::uint64_t policy) { // read once: past L1
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
}
__device__ __forceinline__ void nvfp4_f16_bulk_copy(void* to, const void* from, unsigned bytes, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(to)), "l"(from), "r"(bytes), "r"(smem_addr(barrier)) : "memory");
}

// A word another SM writes. Not __ldcv: the kernel two before this one read the same word, and that may still answer from this SM's L1.
__device__ __forceinline__ unsigned nvfp4_f16_acquire(const unsigned* word) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

struct Nvfp4F16Operands {
    const __half* x; // nvfp4_f16_place among `stride` columns, from the launch's first column on
    const std::uint8_t *codes, *scales;
    int rows, k, tokens, stride; // rows: of the output; tokens: this launch's
    float alpha;                 // the weights' multiplier times 2^8 over the columns' unit
    bool streamed;
    // Slices apart: [slices][tokens][rows] sums, and arrivals by row block, zero before and after every launch.
    float* parts;
    unsigned* arrivals;
    // A word a chunk of the gated product, 1 when it is written: set by the gate and up projection, awaited by the down projection. Null: the input is written
    // by a kernel that ends before this one's dependency wait returns.
    unsigned* ready;
};

// silu(gate) up with the model's BF16 roundings (nvfp4_rounded_mlp_fused.cu's RoundedSwiGluProduct), written as the down projection's columns.
struct Nvfp4F16GateUp {
    static constexpr bool kPaired = true;
    Nvfp4F16Columns out;
    __device__ __forceinline__ static float rounded(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
    // ups[i] = the product of gates[i] and ups[i], the scaled sums: silu's quotient without its branch where every gate of the lane allows it.
    template <int N>
    __device__ __forceinline__ static void products(float (&gates)[N], float (&ups)[N]) {
        bool special = false;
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
    __device__ __forceinline__ void store(int row, int token, float low, float high) const { store_nvfp4_f16_pair(out, row, token, low, high); }
};
struct Nvfp4F16Linear {
    static constexpr bool kPaired = false;
    __nv_bfloat16* out;
    __device__ __forceinline__ void store(int row, int token, int rows, const float (&v)[2]) const {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(token) * rows + row) = __floats2bfloat162_rn(v[0], v[1]);
    }
};

enum class Nvfp4F16Slices { Beside, Apart };
// TB: blocks of 16 columns. R: blocks of 8 weight rows a warp; of the paired projection half of them are gate's, half up's. Units: warps a slice. Stages: chunks
// of activations in shared memory.
template <int TB_, int R_, int Slices_, Nvfp4F16Slices Join_, int Units_, int Stages_>
struct Nvfp4F16Shape {
    static constexpr int TB = TB_, R = R_, Slices = Slices_, Units = Units_, Stages = Stages_;
    static constexpr Nvfp4F16Slices kJoin = Slices == 1 ? Nvfp4F16Slices::Beside : Join_;
    static constexpr int kInner = kJoin == Nvfp4F16Slices::Beside ? Slices : 1; // slices side by side
    static constexpr int kTokens = 16 * TB, kWarps = kInner * Units, kThreads = 32 * kWarps;
    static constexpr int kSliceBytes = kTokens * kNvfp4F16ChunkBytes, kStageBytes = kInner * kSliceBytes;
    static constexpr int kPartialBytes = (kInner - 1) * Units * TB * R * 32 * 16;
    static constexpr int kRingBytes = Stages * kStageBytes > kPartialBytes ? Stages * kStageBytes : kPartialBytes, kSharedBytes = kRingBytes + 16 * Stages;
    static constexpr bool kEarly = kTokens <= 48; // Nvfp4F16Operands::ready counts; wider, where the products take the time, it gains nothing
    static_assert(Stages >= 2 && kSharedBytes <= 99 * 1024);
};

template <class S, class Finish>
__global__ void __launch_bounds__(S::kThreads, 1) nvfp4_f16_tile_kernel(Nvfp4F16Operands p, Finish finish) {
    constexpr int TB = S::TB, R = S::R, kStages = S::Stages;
    extern __shared__ __align__(128) unsigned char shared[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, unit = warp / S::kInner, inner = warp % S::kInner;
    const int g = lane >> 2, j = lane & 3;
    const int slice = S::kJoin == Nvfp4F16Slices::Apart ? static_cast<int>(blockIdx.z) : inner;
    constexpr int kRowBlocks = Finish::kPaired ? R / 2 : R; // of the output
    static_assert(!Finish::kPaired || R % 2 == 0);
    // The first blocks to start are the first to end: those of the gate and up projection take the first chunks of the down projection's three slices in turn.
    const int block = Finish::kPaired ? static_cast<int>(blockIdx.x % 3 * (gridDim.x / 3) + blockIdx.x / 3) : static_cast<int>(blockIdx.x);
    const int row0  = (block * S::Units + unit) * 8 * kRowBlocks, token0 = static_cast<int>(blockIdx.y) * S::kTokens;
    const int chunks = p.k / kNvfp4F16Chunk / S::Slices, chunk0 = slice * chunks;
    // A last block of rows may pass the matrix: its warps past the end read the last rows again and store nothing.
    const bool real = row0 < p.rows;
    const int first = real ? row0 + g : p.rows - 8 * kRowBlocks + g;

    // The product's words are cleared before the weights are loaded, for which the fence would wait. Nothing still reads them: a block of the down projection
    // that did lets this kernel start only after its last look.
    if constexpr (Finish::kPaired && S::kEarly) {
        static_assert(S::Units * 8 * kRowBlocks == kNvfp4F16Chunk);
        if (tid == 0) {
            *const_cast<volatile unsigned*>(p.ready + block) = 0U;
            __threadfence();
        }
    }
    // The weights, which no kernel writes, are on their way before the wait for the activations. The row blocks lie at constant distances: a warp's rows are in the
    // same 32 of a scale tile, the `up` half whole scale tiles on. A chunk is two of the scales' tiles of 512 bytes.
    const std::uint64_t policy    = l2_weight_policy(p.streamed);
    const std::uint8_t* codes_at  = p.codes + static_cast<std::int64_t>(first) * (p.k / 2) + chunk0 * (kNvfp4F16Chunk / 2) + j * 16;
    const std::uint8_t* scales_at = p.scales + nvfp4_scale_byte_offset(first, chunk0 * 8 + 2 * j, p.k);
    const std::int64_t up = static_cast<std::int64_t>(p.rows) * (p.k / 2), scale_up = static_cast<std::int64_t>(p.rows / 128) * (p.k / 64) * 512;
    static_assert(kRowBlocks <= 4);
    uint4 codes[2][R];
    unsigned scales[2][R];
    const auto fetch = [&] {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* const from = codes_at + r % kRowBlocks * static_cast<std::int64_t>(8 * (p.k / 2)) + (r / kRowBlocks != 0 ? up : 0);
#pragma unroll
            for (int f = 0; f < 2; ++f) codes[f][r] = nvfp4_f16_load_codes(from + f * (kNvfp4F16Chunk / 2), policy);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* const from = scales_at + r % kRowBlocks * 128 + (r / kRowBlocks != 0 ? scale_up : 0);
#pragma unroll
            for (int f = 0; f < 2; ++f) scales[f][r] = *reinterpret_cast<const unsigned short*>(from + f * 1024);
        }
        codes_at += kNvfp4F16Chunk, scales_at += 2048;
    };
    fetch();
    auto* const full  = reinterpret_cast<std::uint64_t*>(shared + S::kRingBytes);
    auto* const empty = full + kStages;
    const unsigned run = min(S::kTokens, (p.tokens - token0 + 15) / 16 * 16) * kNvfp4F16ChunkBytes;
    const auto stage   = [&](int c) { // by one thread
        const int s = c % kStages;
        cta_mbarrier_arrive_expect_tx(full + s, S::kInner * run);
#pragma unroll
        for (int i = 0; i < S::kInner; ++i) {
            nvfp4_f16_bulk_copy(shared + s * S::kStageBytes + i * S::kSliceBytes, p.x + (static_cast<std::int64_t>((slice + i) * chunks + c) * p.stride + token0) * kNvfp4F16Chunk, run, full + s);
        }
    };
    // The first warp, before a stage of chunk c: until every slice's chunks to c are written. One round trip looks at the next 32 (10 of each of three slices).
    constexpr bool kAwaits = !Finish::kPaired && S::kEarly && S::Slices > 1; // the down projection
    const bool awaits      = kAwaits && p.ready != nullptr;
    int known              = awaits ? 0 : chunks;
    const auto await       = [&](int c) {
        if (!kAwaits || c < known) { return; }
        constexpr int kEach = 32 / S::kInner;
        do {
            const int s = lane / kEach, at = known + lane % kEach;
            const unsigned there = __ballot_sync(0xffffffffU, s >= S::kInner || at >= chunks || nvfp4_f16_acquire(p.ready + (slice - inner + s) * chunks + at) != 0U);
            int run = kEach;
#pragma unroll
            for (int i = 0; i < S::kInner; ++i) {
                const unsigned missing = ~there >> (i * kEach) & (0xffffffffU >> (32 - kEach));
                if (missing != 0U) { run = min(run, __ffs(static_cast<int>(missing)) - 1); }
            }
            known += run;
        } while (c >= known);
        __syncwarp();
        if (lane == 0) { asm volatile("fence.proxy.async;" ::: "memory"); } // the blocks that said so wrote the chunks through the generic proxy
    };
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < kStages; ++i) { cta_mbarrier_init(full + i, 1), cta_mbarrier_init(empty + i, S::kWarps); }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (!awaits) { pdl::wait_for_dependencies(); }
    if constexpr (Finish::kPaired) {
        if (tid == 0) { pdl::trigger_dependents(); } // one thread's is the block's, and this one has cleared the block's word
    }
    if (warp == 0) {
        if (lane == 0) { asm volatile("fence.proxy.async;" ::: "memory"); } // the kernel before wrote x through the generic proxy
        for (int c = 0; c < min(kStages, chunks); ++c) {
            await(c);
            if (lane == 0) { stage(c); }
        }
    }

    float sum[TB][R][4] = {};
    const unsigned at = smem_addr(shared) + inner * S::kSliceBytes + ((lane & 7) + ((lane >> 3) & 1) * 8) * kNvfp4F16ChunkBytes, swizzle = (lane & 7) << 4, half = (lane >> 4) << 4;
    unsigned kept[TB][R][2]; // the FP16 sums of a pair of chunks
    // Chunk c, the first or the second of its pair.
    const auto multiply = [&](auto second_, int c, const uint4 (&word4)[R], const unsigned (&raw)[R]) {
        constexpr bool kSecond = decltype(second_)::value;
        const int s = c % kStages;
        if (warp == 0 && c != 0 && c + kStages - 1 < chunks) { // the stage of the chunk before, once every warp has left it
            await(c + kStages - 1);
            if (lane == 0) {
                cta_mbarrier_wait(empty + (c - 1) % kStages, (c - 1) / kStages & 1);
                stage(c + kStages - 1);
            }
        }
        cta_mbarrier_wait(full + s, c / kStages & 1);
        const unsigned base = at + s * S::kStageBytes;
        unsigned factor[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            unsigned both;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(static_cast<unsigned short>(raw[r])));
            both         = nvfp4_f16_mul(both, 0x1C001C00U); // 2^-8
            factor[r][0] = __byte_perm(both, 0U, 0x1010U), factor[r][1] = __byte_perm(both, 0U, 0x3232U);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned b[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4& w      = word4[r];
                const unsigned word = q / 2 == 0 ? w.x : q / 2 == 1 ? w.y : q / 2 == 2 ? w.z : w.w;
                unsigned low, high;
                if (q % 2 == 0) { nvfp4_f16_widen<0>(word, low, high); } else { nvfp4_f16_widen<1>(word, low, high); }
                b[r][0] = nvfp4_f16_mul(low, factor[r][q / 4]), b[r][1] = nvfp4_f16_mul(high, factor[r][q / 4]);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                unsigned a0, a1, a2, a3;
                // half and q * 32 name the 16-byte part 2q + h of 16; its low three bits are swizzled by the column.
                ldmatrix_x4(a0, a1, a2, a3, base + t * 16 * kNvfp4F16ChunkBytes + (((q & 3) * 32 + half) ^ swizzle) + (q >> 2) * 128);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (q == 0 && !kSecond) {
                        mma_f16_f16acc_zero(kept[t][r][0], kept[t][r][1], a0, a1, a2, a3, b[r][0], b[r][1]);
                    } else {
                        mma_f16_f16acc(kept[t][r][0], kept[t][r][1], a0, a1, a2, a3, b[r][0], b[r][1]);
                    }
                }
            }
        }
        if constexpr (kSecond) {
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const __half2 v = *reinterpret_cast<const __half2*>(&kept[t][r][e]);
                        sum[t][r][2 * e] += __low2float(v), sum[t][r][2 * e + 1] += __high2float(v);
                    }
        }
        fence_reads_before_async_refill();
        __syncwarp(); // every lane's reads of the stage are done
        if (lane == 0) { cta_mbarrier_arrive(empty + s); }
    };
#pragma unroll 1
    for (int c = 0; c < chunks; c += 2) { // an even number of chunks a slice (nvfp4_f16.cu)
        uint4 word4[2][R];
        unsigned raw[2][R];
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int r = 0; r < R; ++r) word4[f][r] = codes[f][r], raw[f][r] = scales[f][r];
        if (c + 2 < chunks) { fetch(); } // the next pair leaves
        multiply(std::false_type{}, c, word4[0], raw[0]);
        multiply(std::true_type{}, c + 1, word4[1], raw[1]);
    }
    if constexpr (!Finish::kPaired) {
        // After `ready` too: the kernel before has written every chunk by now, and what follows this one may rely on its end. A second wait costs nothing.
        if constexpr (kAwaits) { pdl::wait_for_dependencies(); }
        pdl::trigger_dependents(); // the weights are read
    }

    if constexpr (S::kJoin == Nvfp4F16Slices::Apart) {
        // A lane's pairs of sums where the output has their rows.
        const auto place = [&](int s, int t, int r, int e) {
            return reinterpret_cast<float2*>(p.parts + (static_cast<std::int64_t>(s) * p.tokens + token0 + t * 16 + g + 8 * e) * p.rows + r * 8 + row0 + 2 * j);
        };
        static_assert(!Finish::kPaired);
        const auto each = [&](auto&& body) {
            if (!real) { return; }
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (token0 + t * 16 + g + 8 * e >= p.tokens) { continue; }
#pragma unroll
                    for (int r = 0; r < R; ++r) body(t, r, e);
                }
        };
        const auto store = [&](int t, int r, int e) { *place(slice, t, r, e) = make_float2(sum[t][r][2 * e], sum[t][r][2 * e + 1]); };
        auto* const seen        = reinterpret_cast<volatile unsigned*>(shared);
        unsigned* const arrived = p.arrivals + blockIdx.y * gridDim.x + blockIdx.x;
        __syncthreads(); // the ring is read
        if (tid == 0) { *seen = nvfp4_f16_acquire(arrived); }
        __syncthreads();
        if (*seen != S::Slices - 1) { // else the others' sums are there, and this block's need not leave it
            each(store);
            __threadfence();
            __syncthreads();
            if (tid == 0) { *seen = atomicAdd(arrived, 1U); }
            __syncthreads();
            if (*seen != S::Slices - 1) { return; }
        }
        if (tid == 0) { *arrived = 0; }
        __threadfence();
        each([&](int t, int r, int e) {
            float v[2] = {0.F, 0.F};
#pragma unroll
            for (int s = 0; s < S::Slices; ++s) {
                const float2 part = s == slice ? make_float2(sum[t][r][2 * e], sum[t][r][2 * e + 1]) : __ldcv(place(s, t, r, e));
                v[0] = s == 0 ? part.x : v[0] + part.x, v[1] = s == 0 ? part.y : v[1] + part.y;
            }
            sum[t][r][2 * e] = v[0], sum[t][r][2 * e + 1] = v[1];
        });
    } else if constexpr (S::kInner > 1) {
        __syncthreads();
        const auto kept = [&](int s, int t, int r) { return reinterpret_cast<float4*>(shared) + (((s - 1) * S::Units + unit) * TB * R + t * R + r) * 32 + lane; };
        if (slice != 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t)
#pragma unroll
                for (int r = 0; r < R; ++r) *kept(slice, t, r) = make_float4(sum[t][r][0], sum[t][r][1], sum[t][r][2], sum[t][r][3]);
        }
        __syncthreads();
        if (slice != 0) { return; }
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
    if (!real) { return; }
    if constexpr (Finish::kPaired) {
#pragma unroll
        for (int v = 0; v < kRowBlocks; ++v) {
            float gates[TB * 4], ups[TB * 4];
#pragma unroll
            for (int i = 0; i < TB * 4; ++i) gates[i] = sum[i / 4][v][i % 4] * p.alpha, ups[i] = sum[i / 4][kRowBlocks + v][i % 4] * p.alpha;
            Finish::products(gates, ups);
#pragma unroll
            for (int i = 0; i < TB * 2; ++i) {
                const int token = token0 + i / 2 * 16 + g + 8 * (i % 2);
                if (token < p.tokens) { finish.store(row0 + 8 * v + 2 * j, token, ups[2 * i], ups[2 * i + 1]); }
            }
        }
        if constexpr (S::kEarly) {
            __threadfence();
            __syncthreads();
            if (tid == 0) { *const_cast<volatile unsigned*>(p.ready + block) = 1U; }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TB * 2; ++i) {
            const int token = token0 + i / 2 * 16 + g + 8 * (i % 2);
            if (token >= p.tokens) { continue; }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v[2] = {sum[i / 2][r][i % 2 * 2] * p.alpha, sum[i / 2][r][i % 2 * 2 + 1] * p.alpha};
                finish.store(row0 + 8 * r + 2 * j, token, p.rows, v);
            }
        }
    }
}

} // namespace infernix::ops::detail
