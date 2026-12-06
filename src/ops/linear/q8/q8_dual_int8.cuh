#pragma once

// Q8G32 weights x dual-int8 activations on int8 tensor cores (the q8-dual-int8 prefill route; Limbs = 1 is the 8-bit
// form): out[N, T] = W[N, K] * x[K, T] with W one int8 code per element and one FP16 scale per 32 K values.
//
// Activations arrive encoded (q8_dual_int8_encode): per token and 32-value group g, E_g is the smallest exponent with
// max |x| < 2^E_g, and each value is v = rint(x * 2^(15 - E_g)) in [-32768, 32767] held as hi = v >> 8 (s8) and
// lo = v & 255 (u8). A BF16 value within 2^8 of its group's largest is exact on that grid (its 8 significant bits land
// on 2^(E_g - 15)); a smaller one is rounded there (an absolute error of at most 2^(E_g - 16)). Limbs = 1 keeps one
// s8 code, v = rint(x * 2^(7 - E_g)) in [-128, 127]: the 8-bit form.
//
// Per K group and m16n8 output tile a consumer warp forms the group's exact integer sum (Limbs 2: P = 256 H + L with
// H = q . hi and L = q . lo, |P| < 2^28; Limbs 1: P = q . v), rounds it once to FP32, and adds it times s_g 2^(E_g - 15)
// (Limbs 1: 2^(E_g - 7)) to an FP32 chain in ascending K with one FMA. The dual form converts P with I2F and takes the
// scale product s_g 2^(E_g - 15) (exact). The 8-bit form does the rounding and the token scale in the MMA's accumulator
// input: it starts from the bits of B = 1.5 * 2^(23 + E_g - 7 - kQ8DualInt8Shift) (q8_dual_int8_encode.cuh), so its
// int32 result is the float B + P u exactly (u = 2^(E_g - 7 - shift); a float's bits plus an integer within half its
// binade add that many units, and |P| < 2^22), and (B + P u) - B is P u exactly: one FP32 add and the FMA with s_g
// where the dual form spends four instructions an output. On sm_120 the tensor pipe and the other instructions of a
// sub-partition issue almost serially (2026-12-05 probe: an MMA warp beside an FMA warp 745 cycles, alone 590 and 177),
// so those instructions are the kernel's lever; the same accumulator inputs on the dual form's two MMAs (two biased
// limbs, (B_hi + 256 H u) - C + (B_lo + L u), three instructions) measured slower (822-836 against 786 us at
// [12288, 2048] x 4,096, 2026-12-05): an MMA that reads an accumulator costs issue time the saved instruction does not
// repay at two MMAs an output. The 8-bit chain runs 2^-shift below the sums (a power of two commutes with each rounding
// while the values stay normal) and the finish multiplies it back. Every output is therefore the same function of its
// row's weights and its token's values at every call width: tokens are the B operand, so a token's column never mixes
// with another's. A token with a non-finite value takes NaN in every output (the encode marks it; acc is replaced
// before the epilogue), as a non-finite input surfaces on the BF16 route.
//
// The CTA is warp-specialized (q8_dual_int8_linear.cuh): consumer warps over the tile, then one producer warpgroup that
// hands its registers to the consumers (setmaxnreg) and fills the stages (the weights need no decode on integer tensor
// cores), arriving on each stage's full barrier: with TMA from its first warp (TmaFeed, produce_tma: lane 0 loads the
// weight codes and planes as 2D tiles, the warp's lanes copy the scales and token words), or with cp.async copies from
// all four warps (produce). Stage storage: weight codes [BM][64] s8, hi [BN][64] s8, lo [BN][64] u8 (Limbs == 2), each
// row XOR-swizzled in 16-byte chunks; the rows' FP16 scales [BM][2]; the tokens' FP32 scales [2][BN] (Limbs 2) or B
// bits [2][BN / 2][4] (Limbs 1).

#include "core/device.h"
#include "core/tma_descriptor_staging.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/common/token_slices.h"
#include "ops/common/dynamic_shared.cuh"
#include "ops/linear/fp8/fp8_a8_tma_mma.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops::detail {

// The power of two the 8-bit form's accumulator bias carries below each group's grid (q8_dual_int8_encode.cuh): 17 keeps
// B and every nonzero scaled sum normal over the encode's exponents [-94, 128].
inline constexpr int kQ8DualInt8Shift = 17;

// The encoded activations of a call (q8_dual_int8_encode): planes [T][K]; each group's token scale or accumulator
// bias, group-major [K / 32][exp_stride ...] as the GEMM copies them (q8_dual_int8_encode.cuh).
struct Q8DualInt8X {
    const std::int8_t* hi         = nullptr;
    const std::uint8_t* lo        = nullptr; // Limbs == 2
    const float* token_scales     = nullptr; // Limbs == 2: [K / 32][exp_stride], 2^(E - 15)
    const std::int32_t* hi_bias   = nullptr; // Limbs == 1: [K / 32][exp_stride / 2][4], B bits, column order of a pair
    const std::uint8_t* bad       = nullptr; // [T]: 1 where the token holds a non-finite value
    std::int32_t exp_stride       = 0;       // tokens a group's bias row holds (a multiple of 16)
};

// m16n8k32 integer products from a given accumulator input: D = C + A B (int32, wrapping), s8 x s8 and s8 x u8.
__device__ __forceinline__ void q8_dual_mma_s8s8(int& d0, int& d1, int& d2, int& d3, unsigned a0, unsigned a1,
                                                 unsigned a2, unsigned a3, unsigned b0, unsigned b1, uint4 c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c.x), "r"(c.y), "r"(c.z), "r"(c.w));
}
__device__ __forceinline__ void q8_dual_mma_s8u8(int& d0, int& d1, int& d2, int& d3, unsigned a0, unsigned a1,
                                                 unsigned a2, unsigned a3, unsigned b0, unsigned b1, uint4 c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c.x), "r"(c.y), "r"(c.z), "r"(c.w));
}

// One 64-byte row of a stage's int8 tile in four 16-byte chunks, XOR-swizzled by row pair so the eight rows an
// ldmatrix reads at one chunk column fall in distinct banks.
__device__ __forceinline__ int q8_dual_swz(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }

// The tensor maps of the TMA-fed q8 launches (Q8DualInt8Ring::produce_tma, q8_int8_tma.cuh): the weight codes
// [rows][padded_k] and the activation planes [tokens][padded_k], 2D uint8 tensors.
struct alignas(128) Q8DualInt8TmaDescriptors {
    CUtensorMap weight;
    CUtensorMap hi;
    CUtensorMap lo; // Limbs == 2
};

#ifdef _WIN32
inline TmaDescriptorStaging<Q8DualInt8TmaDescriptors>& q8_dual_int8_tma_descriptor_staging() {
    static TmaDescriptorStaging<Q8DualInt8TmaDescriptors> staging;
    return staging;
}
#endif

// TmaFeed: produce_tma fills the stages. They are 1024-aligned (the TMA's 64-byte swizzle follows the shared address
// bits, and on 512-aligned tiles it is q8_dual_swz), the full barrier takes lane 0's expect_tx arrival and the warp's 32
// cp.async arrivals, and each consumer thread orders its reads of a stage before its warp releases it to the async
// proxy (fence_reads_before_async_refill). Measured against the cp.async feed at the linear's tiles (RTX 5090, 4,096
// tokens, paired medians of 25 rounds, 2026-12-06): two limbs 0.939x the time at [12288, 2048] and [9856, 2048], 0.946x
// at [2048, 4096], 0.960x at [1024, 2048] (every round faster); one limb 0.940-0.965x.
template <class Tile, int Stages, int ProducerWarps, int Limbs, bool TmaFeed = false>
struct Q8DualInt8Ring {
    static_assert(Tile::BK == 64 && (Limbs == 1 || Limbs == 2) && Tile::NT % 2 == 0);
    static constexpr int kStages          = Stages;
    static constexpr int kProducerThreads = ProducerWarps * 32;
    static constexpr int kConsumerThreads = Tile::THREADS;
    static constexpr int kThreads         = kConsumerThreads + kProducerThreads;
    static constexpr int kWeightBytes     = Tile::BM * 64;
    static constexpr int kPlaneBytes      = Tile::BN * 64;
    // The rows' two FP16 group scales [BM][2] and the tokens' accumulator biases (B_hi bits [2][BN / 2][4]; Limbs 2:
    // B_lo bits likewise and C [2][BN]), all copied by cp.async (a producer that converted the scales waited on its own
    // loads every stage and starved the consumers: 864 -> 990 us at [12288, 2048], 2026-12-05).
    static constexpr int kScaleBytes      = Tile::BM * 4;
    static constexpr int kTokenBytes      = Limbs == 2 ? 2 * Tile::BN * 4 : 2 * Tile::BN * 8;
    static constexpr int kStageAlign      = TmaFeed ? 1024 : 128;
    static constexpr int kStageBytes      = (kWeightBytes + Limbs * kPlaneBytes + kScaleBytes + kTokenBytes + kStageAlign - 1) /
                                       kStageAlign * kStageAlign;
    static constexpr int kBarrierOffset   = Stages * kStageBytes;
    static constexpr int kSharedBytes     = kBarrierOffset + Stages * 2 * static_cast<int>(sizeof(std::uint64_t));
    static_assert(Stages >= 2 && kThreads <= 1024 && kSharedBytes <= 99 * 1024);
    static_assert(!TmaFeed || (kWeightBytes % 512 == 0 && kPlaneBytes % 512 == 0), "the TMA swizzle needs 512-aligned tiles");

    __device__ static __forceinline__ unsigned char* storage() {
        if constexpr (TmaFeed) {
            extern __shared__ __align__(1024) unsigned char q8_dual_int8_tma_shared[];
            return q8_dual_int8_tma_shared;
        } else {
            extern __shared__ __align__(128) unsigned char q8_dual_int8_shared[];
            return q8_dual_int8_shared;
        }
    }
    __device__ static __forceinline__ unsigned char* weights(int stage) { return storage() + stage * kStageBytes; }
    __device__ static __forceinline__ unsigned char* hi(int stage) { return weights(stage) + kWeightBytes; }
    __device__ static __forceinline__ unsigned char* lo(int stage) { return hi(stage) + kPlaneBytes; }
    __device__ static __forceinline__ unsigned char* scales(int stage) { return hi(stage) + Limbs * kPlaneBytes; }
    // The tokens' FP32 scales [2][BN] (Limbs 2) or B bits [2][BN / 2][4] (Limbs 1).
    __device__ static __forceinline__ unsigned char* token_data(int stage) { return scales(stage) + kScaleBytes; }
    __device__ static __forceinline__ std::uint64_t* full() {
        return reinterpret_cast<std::uint64_t*>(storage() + kBarrierOffset);
    }
    __device__ static __forceinline__ std::uint64_t* empty() { return full() + Stages; }
    __device__ static __forceinline__ bool producer() { return threadIdx.x >= kConsumerThreads; }
    template <int StripeRows>
    __device__ static __forceinline__ int weight_row(int row0, int r) {
        if constexpr (StripeRows == 0) {
            return row0 + r;
        } else {
            constexpr int kFeatures = Tile::BM / 4;
            return (r / kFeatures) * StripeRows + row0 / 4 + r % kFeatures;
        }
    }

    __device__ static __forceinline__ void init() {
        if (threadIdx.x == 0) {
            // The consumers' swizzled reads of TMA-filled stages assume 1024-aligned storage.
            if (TmaFeed && (smem_addr(storage()) & 1023U) != 0) { __trap(); }
#pragma unroll
            for (int stage = 0; stage < Stages; ++stage) {
                cta_mbarrier_init(full() + stage, TmaFeed ? 33 : kProducerThreads);
                cta_mbarrier_init(empty() + stage, Tile::WARPS);
            }
            cta_mbarrier_fence_init();
        }
        __syncthreads();
    }

    // Stage `stage`'s (K tile kt's) rows' two FP16 group scales (zero past `rows`) and its tokens' FP32 scales (Limbs 2)
    // or B bits (Limbs 1), copied by cp.async from producer thread `p` of `threads`.
    template <int StripeRows>
    __device__ static __forceinline__ void copy_stage_words(const Q8LinearOperands& w, const Q8DualInt8X& x, int row0,
                                                            int token_begin, int tokens, int kt, int stage, int p,
                                                            int threads) {
        const int kg      = w.padded_k / 32;
        unsigned char* sc = scales(stage);
#pragma unroll 1
        for (int r = p; r < Tile::BM; r += threads) {
            const int grow   = weight_row<StripeRows>(row0, r);
            const bool valid = grow < w.rows;
            cp_async_zfill<4>(sc + r * 4,
                              reinterpret_cast<const unsigned char*>(w.scales) +
                                  (static_cast<std::int64_t>(valid ? grow : 0) * kg + kt * 2) * 2,
                              valid ? 4 : 0);
        }
        if constexpr (Limbs == 2) {
            // Four tokens' FP32 scales a copy (the tile's tokens rounded up to 4: the scale rows' stride is a multiple
            // of 16, so the copies stay inside them; values past the call's tokens feed columns never stored).
            const int quads = (tokens + 3) / 4;
#pragma unroll 1
            for (int c = p; c < 2 * quads; c += threads) {
                const int g = c / quads, q = c - g * quads;
                cp_async<16, Cache::cg>(token_data(stage) + (g * Tile::BN + q * 4) * 4,
                                        x.token_scales + static_cast<std::int64_t>(kt * 2 + g) * x.exp_stride + token_begin + q * 4);
            }
        } else {
            // A token pair's B bits a copy (16 bytes; the tile's tokens rounded up to 2).
            const int pairs = (tokens + 1) / 2;
#pragma unroll 1
            for (int c = p; c < 2 * pairs; c += threads) {
                const int g = c / pairs, q = c - g * pairs;
                const std::int64_t at = (static_cast<std::int64_t>(kt * 2 + g) * x.exp_stride + token_begin) * 2 + q * 4;
                cp_async<16, Cache::cg>(token_data(stage) + (g * Tile::BN + q * 2) * 8, x.hi_bias + at);
            }
        }
    }

    // A producer thread's copies of `k_tiles` stages: the tile's rows [row0, row0 + BM) (rows past `rows` zero) and
    // tokens [token_begin, token_begin + tokens) (tokens past the call's are not loaded: a token feeds only its own
    // column, which the epilogue does not store). StripeRows > 0: the weight is 4 stripes of StripeRows rows and tile
    // row r is stripe r / (BM / 4)'s row row0 / 4 + r % (BM / 4) (a hyper-connection W_up's 4 streams of BM / 4 features).
    // `step0`: the ring position of the first stage (a persistent CTA's earlier tiles' stages; 0 for one tile).
    template <int StripeRows = 0>
    __device__ static __forceinline__ void produce(const Q8LinearOperands& w, const Q8DualInt8X& x, int row0,
                                                   int token_begin, int tokens, int k_tiles, int step0 = 0) {
        static_assert(!TmaFeed);
        const int p     = static_cast<int>(threadIdx.x) - kConsumerThreads;
        const int rows  = w.rows;
        const int k     = w.padded_k; // the planes' row length: the encode pads K to padded_k with zeros
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int step = step0 + kt, stage = step % Stages;
            cta_mbarrier_wait(empty() + stage, 1U ^ ((step / Stages) & 1U));
            unsigned char* ws = weights(stage);
            const int k0 = kt * 64;
#pragma unroll 1
            for (int c = p; c < Tile::BM * 4; c += kProducerThreads) {
                const int r = c >> 2, chunk = c & 3, grow = weight_row<StripeRows>(row0, r);
                const bool valid = grow < rows;
                cp_async_zfill<16, Cache::cg>(ws + q8_dual_swz(r, chunk),
                                      w.codes + static_cast<std::int64_t>(valid ? grow : 0) * k + k0 + chunk * 16,
                                      valid ? 16 : 0);
            }
#pragma unroll 1
            for (int c = p; c < tokens * 4; c += kProducerThreads) {
                const int t = c >> 2, chunk = c & 3;
                const std::int64_t off = static_cast<std::int64_t>(token_begin + t) * k + k0 + chunk * 16;
                cp_async<16, Cache::cg>(hi(stage) + q8_dual_swz(t, chunk), x.hi + off);
                if constexpr (Limbs == 2) { cp_async<16, Cache::cg>(lo(stage) + q8_dual_swz(t, chunk), x.lo + off); }
            }
            copy_stage_words<StripeRows>(w, x, row0, token_begin, tokens, kt, stage, p, kProducerThreads);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(full() + stage)) : "memory");
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }

    // The TMA feed (TmaFeed), run by the producer warpgroup's first warp alone: lane 0 loads a stage's weight codes
    // [BM][64] and planes [BN][64] as 2D tiles of `d` (the tensors' bounds zero-fill rows past the weight's and tokens
    // past the call's), the warp's lanes copy the stage's words (copy_stage_words), and all of it arrives on the stage's
    // full barrier. A quarter of the cp.async feed's copy instructions shared the consumers' sub-partitions.
    template <bool InPlace>
    __device__ static __forceinline__ void produce_tma(const Q8DualInt8TmaDescriptors& d, const Q8LinearOperands& w,
                                                       const Q8DualInt8X& x, int row0, int token_begin, int tokens,
                                                       int k_tiles) {
        static_assert(TmaFeed);
        const int lane = static_cast<int>(threadIdx.x) & 31;
#ifdef _WIN32
        if (lane == 0) {
            acquire_staged_tensor_map<InPlace>(&d.weight);
            acquire_staged_tensor_map<InPlace>(&d.hi);
            if constexpr (Limbs == 2) { acquire_staged_tensor_map<InPlace>(&d.lo); }
        }
#endif
        constexpr unsigned kTxBytes = kWeightBytes + Limbs * kPlaneBytes;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int stage = kt % Stages;
            cta_mbarrier_wait(empty() + stage, 1U ^ ((kt / Stages) & 1U));
            if (lane == 0) {
                cta_mbarrier_arrive_expect_tx(full() + stage, kTxBytes);
                fp8_tma_load(weights(stage), &d.weight, kt * 64, row0, full() + stage);
                fp8_tma_load(hi(stage), &d.hi, kt * 64, token_begin, full() + stage);
                if constexpr (Limbs == 2) { fp8_tma_load(lo(stage), &d.lo, kt * 64, token_begin, full() + stage); }
            }
            copy_stage_words<0>(w, x, row0, token_begin, tokens, kt, stage, lane, 32);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(full() + stage)) : "memory");
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }

    // A consumer thread's MMAs over `k_tiles` stages into acc[mi][ni] (row tile mi x token tile ni of its warp's tile,
    // the m16n8 accumulator layout of the BF16 kernels), a K group at a time in three phases: the group's fragments,
    // scales (and the 8-bit form's accumulator biases) into registers; the MMAs of every tile (both limbs from zero, or
    // the 8-bit form's from its token pair's bias; independent, so the tensor pipe takes them back to back); the
    // epilogue. A stage is released after its second group's loads, before that group's epilogue. Measured against the
    // same arithmetic issued tile by tile with the release after the epilogue (RTX 5090, 2026-12-05, [12288, 2048] x
    // 4,096: 823-841 -> 786-817 us with the producers' registers handed over); chaining the limbs through the
    // accumulator, prefetching the next group's fragments, turn-taking consumer warpgroups, two CTAs of 64 rows an SM,
    // an I2F replaced by an integer add and FP32 subtraction (839.5 -> 1,040 us; 8-bit 735 -> 782 us) and each octet's
    // epilogue interleaved after the next octet's MMAs were slower.
    // `step0`: the ring position of the first stage (a persistent CTA's earlier tiles' stages; 0 for one tile).
    __device__ static __forceinline__ void consume(float (&acc)[Tile::MT][Tile::NT][4], int k_tiles, int step0 = 0) {
        constexpr int MT = Tile::MT, NT = Tile::NT;
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
        const int gid = lane >> 2, lid = lane & 3;
        const int groups = k_tiles * 2;
        for (int gi = 0; gi < groups; ++gi) {
            const int kt = gi >> 1, g = gi & 1, step = step0 + kt, stage = step % Stages;
            if (g == 0) { cta_mbarrier_wait(full() + stage, (step / Stages) & 1U); }
            const unsigned char* ws = weights(stage);
            const unsigned char* xh = hi(stage);
            const unsigned char* xl = lo(stage);
            const __half* sc        = reinterpret_cast<const __half*>(scales(stage));
            unsigned af[MT][4];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r = wm * Tile::WM + mi * 16 + (lane & 15);
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], smem_addr(ws + q8_dual_swz(r, g * 2 + (lane >> 4))));
            }
            unsigned bh[NT][2], bl[NT][2];
#pragma unroll
            for (int ni = 0; ni < NT; ni += 2) {
                // One x4: token octets ni and ni + 1, the group's two 16-byte K chunks each.
                const int r = wn * Tile::WN + ni * 8 + (lane & 7) + ((lane >> 4) << 3);
                const int c = g * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(bh[ni][0], bh[ni][1], bh[ni + 1][0], bh[ni + 1][1], smem_addr(xh + q8_dual_swz(r, c)));
                if constexpr (Limbs == 2) {
                    ldmatrix_x4(bl[ni][0], bl[ni][1], bl[ni + 1][0], bl[ni + 1][1], smem_addr(xl + q8_dual_swz(r, c)));
                }
            }
            float rs[MT][2];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r = wm * Tile::WM + mi * 16 + gid;
                rs[mi][0] = __half2float(sc[r * 2 + g]);
                rs[mi][1] = __half2float(sc[(r + 8) * 2 + g]);
            }
            if constexpr (Limbs == 2) {
                // Both limbs' MMAs from zero for every tile, the stage released, then P = 256 h + l (exact in int32,
                // |P| < 2^28), rounded once by I2F, times s_g 2^(E_g - 15) into the chain.
                float ts[NT][2];
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const float2 pair = *reinterpret_cast<const float2*>(token_data(stage) + (g * Tile::BN + wn * Tile::WN +
                                                                                              ni * 8 + 2 * lid) * 4);
                    ts[ni][0] = pair.x;
                    ts[ni][1] = pair.y;
                }
                int p[MT][NT][4], q[MT][NT][4];
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        mma_s8s8_k32_zero(p[mi][ni][0], p[mi][ni][1], p[mi][ni][2], p[mi][ni][3], af[mi][0], af[mi][1],
                                          af[mi][2], af[mi][3], bh[ni][0], bh[ni][1]);
                        mma_s8u8_k32_zero(q[mi][ni][0], q[mi][ni][1], q[mi][ni][2], q[mi][ni][3], af[mi][0], af[mi][1],
                                          af[mi][2], af[mi][3], bl[ni][0], bl[ni][1]);
                    }
                }
                if (g == 1) {
                    if constexpr (TmaFeed) { fence_reads_before_async_refill(); }
                    __syncwarp();
                    if (lane == 0) cta_mbarrier_arrive(empty() + stage);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int sum = p[mi][ni][e] * 256 + q[mi][ni][e];
                            acc[mi][ni][e] = fmaf(static_cast<float>(sum), rs[mi][e >> 1] * ts[ni][e & 1], acc[mi][ni][e]);
                        }
                    }
                }
            } else {
                // Each token octet's MMAs from its token pair's B quad (accumulator column order, loaded just before
                // them), the stage released, then (B + P u) - B (exact) times s_g into the chain. (The epilogue of
                // octet ni - 1 interleaved after octet ni's MMAs measured slower: [12288, 2048] x 4,096 552-562 against
                // 514 us, 2026-12-05.)
                uint4 hb[NT];
                int p[MT][NT][4];
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    hb[ni] = *reinterpret_cast<const uint4*>(token_data(stage) + (g * Tile::BN + wn * Tile::WN + ni * 8 + 2 * lid) * 8);
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        q8_dual_mma_s8s8(p[mi][ni][0], p[mi][ni][1], p[mi][ni][2], p[mi][ni][3], af[mi][0], af[mi][1],
                                         af[mi][2], af[mi][3], bh[ni][0], bh[ni][1], hb[ni]);
                    }
                }
                if (g == 1) {
                    if constexpr (TmaFeed) { fence_reads_before_async_refill(); }
                    __syncwarp();
                    if (lane == 0) cta_mbarrier_arrive(empty() + stage);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const float b0 = __int_as_float(static_cast<int>(hb[ni].x)), b1 = __int_as_float(static_cast<int>(hb[ni].y));
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float sum = __int_as_float(p[mi][ni][e]) - ((e & 1) ? b1 : b0);
                            acc[mi][ni][e] = fmaf(sum, rs[mi][e >> 1], acc[mi][ni][e]);
                        }
                    }
                }
            }
        }
    }
};

// The consumer tile under the schedule names the tile epilogues of the row-split linears use.
template <class Ring, class Tile>
struct Q8DualInt8Schedule {
    static constexpr int kBlockRows       = Tile::BM;
    static constexpr int kBlockTokens     = Tile::BN;
    static constexpr int kBlockK          = Tile::BK;
    static constexpr int kWarpRows        = Tile::WM;
    static constexpr int kWarpTokens      = Tile::WN;
    static constexpr int kWarpGridRows    = Tile::WARPS_M;
    static constexpr int kWarpGridTokens  = Tile::WARPS_N;
    static constexpr int kWarps           = Tile::WARPS;
    static constexpr int kThreads         = Tile::THREADS;
    static constexpr int kMmaRows         = Tile::MT;
    static constexpr int kMmaTokens       = Tile::NT;
    static constexpr int kScratchElements = Ring::kStageBytes / 2;
};

} // namespace infernix::ops::detail
