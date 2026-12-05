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
// Per K group and m16n8 output tile a consumer warp takes P = 256 * mma_s8s8(q, hi) + mma_s8u8(q, lo), the exact
// integer group sum (|P| < 2^28) in int32, converts it to FP32 (one rounding) and adds it times s_g * 2^(E_g - 15) to an
// FP32 chain in ascending K. Every output is therefore the same function of its row's weights and its token's values at
// every call width: tokens are the B operand, so a token's column never mixes with another's. A token with a non-finite
// value takes NaN in every output (the encode marks it; acc is replaced before the epilogue), as a non-finite input
// surfaces on the BF16 route.
//
// The CTA is warp-specialized (q8_dual_int8_linear.cuh): consumer warps over the tile, then one producer warpgroup that
// only issues cp.async copies (the weights need no decode on integer tensor cores) and arrives on each stage's full
// barrier; the producers hand registers to the consumers (setmaxnreg). Stage storage: weight codes [BM][64] s8, hi
// [BN][64] s8, lo [BN][64] u8 (Limbs == 2), each row XOR-swizzled in 16-byte chunks; the rows' FP16 scales [BM][2]; the
// tokens' FP32 scales [2][BN].

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/common/token_slices.h"
#include "ops/common/dynamic_shared.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops::detail {

// The encoded activations of a call (q8_dual_int8_encode): planes [T][K]; each group's token scale 2^(E - 15) (Limbs 2)
// or 2^(E - 7) (Limbs 1) as FP32, group-major [K / 32][exp_stride], so the GEMM copies it as it stands.
struct Q8DualInt8X {
    const std::int8_t* hi         = nullptr;
    const std::uint8_t* lo        = nullptr; // Limbs == 2
    const float* token_scales     = nullptr;
    const std::uint8_t* bad       = nullptr; // [T]: 1 where the token holds a non-finite value
    std::int32_t exp_stride       = 0;       // tokens a group's scale row holds (a multiple of 16)
};

// One 64-byte row of a stage's int8 tile in four 16-byte chunks, XOR-swizzled by row pair so the eight rows an
// ldmatrix reads at one chunk column fall in distinct banks.
__device__ __forceinline__ int q8_dual_swz(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }

template <class Tile, int Stages, int ProducerWarps, int Limbs>
struct Q8DualInt8Ring {
    static_assert(Tile::BK == 64 && (Limbs == 1 || Limbs == 2) && Tile::NT % 2 == 0);
    static constexpr int kStages          = Stages;
    static constexpr int kProducerThreads = ProducerWarps * 32;
    static constexpr int kConsumerThreads = Tile::THREADS;
    static constexpr int kThreads         = kConsumerThreads + kProducerThreads;
    static constexpr int kWeightBytes     = Tile::BM * 64;
    static constexpr int kPlaneBytes      = Tile::BN * 64;
    // The rows' two FP16 group scales [BM][2] and the tokens' FP32 scales [2][BN], all copied by cp.async (a producer
    // that converted them waited on its own loads every stage and starved the consumers: 864 -> 990 us at
    // [12288, 2048], 2026-12-05).
    static constexpr int kScaleBytes      = Tile::BM * 4;
    static constexpr int kExpBytes        = 2 * Tile::BN * 4;
    static constexpr int kStageBytes      = (kWeightBytes + Limbs * kPlaneBytes + kScaleBytes + kExpBytes + 127) / 128 * 128;
    static constexpr int kBarrierOffset   = Stages * kStageBytes;
    static constexpr int kSharedBytes     = kBarrierOffset + Stages * 2 * static_cast<int>(sizeof(std::uint64_t));
    static_assert(Stages >= 2 && kThreads <= 1024 && kSharedBytes <= 99 * 1024);

    __device__ static __forceinline__ unsigned char* storage() {
        extern __shared__ __align__(128) unsigned char q8_dual_int8_shared[];
        return q8_dual_int8_shared;
    }
    __device__ static __forceinline__ unsigned char* weights(int stage) { return storage() + stage * kStageBytes; }
    __device__ static __forceinline__ unsigned char* hi(int stage) { return weights(stage) + kWeightBytes; }
    __device__ static __forceinline__ unsigned char* lo(int stage) { return hi(stage) + kPlaneBytes; }
    __device__ static __forceinline__ unsigned char* scales(int stage) { return hi(stage) + Limbs * kPlaneBytes; }
    __device__ static __forceinline__ unsigned char* exponents(int stage) { return scales(stage) + kScaleBytes; }
    __device__ static __forceinline__ std::uint64_t* full() {
        return reinterpret_cast<std::uint64_t*>(storage() + kBarrierOffset);
    }
    __device__ static __forceinline__ std::uint64_t* empty() { return full() + Stages; }
    __device__ static __forceinline__ bool producer() { return threadIdx.x >= kConsumerThreads; }

    __device__ static __forceinline__ void init() {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int stage = 0; stage < Stages; ++stage) {
                cta_mbarrier_init(full() + stage, kProducerThreads);
                cta_mbarrier_init(empty() + stage, Tile::WARPS);
            }
            cta_mbarrier_fence_init();
        }
        __syncthreads();
    }

    // A producer thread's copies of `k_tiles` stages: the tile's rows [row0, row0 + BM) (rows past `rows` zero) and
    // tokens [token_begin, token_begin + tokens) (tokens past the call's are not loaded: a token feeds only its own
    // column, which the epilogue does not store).
    __device__ static __forceinline__ void produce(const Q8LinearOperands& w, const Q8DualInt8X& x, int row0,
                                                   int token_begin, int tokens, int k_tiles) {
        const int p     = static_cast<int>(threadIdx.x) - kConsumerThreads;
        const int kg    = w.padded_k / 32;
        const int rows  = w.rows;
        const int k     = w.padded_k; // the planes' row length: the encode pads K to padded_k with zeros
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int stage = kt % Stages;
            cta_mbarrier_wait(empty() + stage, 1U ^ ((kt / Stages) & 1U));
            unsigned char* ws = weights(stage);
            unsigned char* sc = scales(stage);
            unsigned char* ex = exponents(stage);
            const int k0 = kt * 64;
#pragma unroll 1
            for (int c = p; c < Tile::BM * 4; c += kProducerThreads) {
                const int r = c >> 2, chunk = c & 3, grow = row0 + r;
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
#pragma unroll 1
            for (int r = p; r < Tile::BM; r += kProducerThreads) {
                const int grow = row0 + r;
                const bool valid = grow < rows;
                cp_async_zfill<4>(sc + r * 4,
                                  reinterpret_cast<const unsigned char*>(w.scales) +
                                      (static_cast<std::int64_t>(valid ? grow : 0) * kg + kt * 2) * 2,
                                  valid ? 4 : 0);
            }
            // Four tokens' FP32 scales a copy (the tile's tokens rounded up to 4: the scale rows' stride is a multiple of
            // 16, so the copies stay inside them; values past the call's tokens feed columns the epilogue never stores).
            const int quads = (tokens + 3) / 4;
#pragma unroll 1
            for (int c = p; c < 2 * quads; c += kProducerThreads) {
                const int g = c / quads, q = c - g * quads;
                cp_async<16, Cache::cg>(ex + (g * Tile::BN + q * 4) * 4,
                                        x.token_scales + static_cast<std::int64_t>(kt * 2 + g) * x.exp_stride + token_begin + q * 4);
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(full() + stage)) : "memory");
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }

    // A consumer thread's MMAs over `k_tiles` stages into acc[mi][ni] (row tile mi x token tile ni of its warp's tile,
    // the m16n8 accumulator layout of the BF16 kernels), a K group at a time in three phases: the group's fragments and
    // scales into registers; both limbs' MMAs from zero for every tile (independent of each other, so the tensor pipe
    // takes them back to back); the epilogue (combine, convert, scale, add). A stage is released after its second
    // group's loads, before that group's epilogue. Measured against the same arithmetic issued tile by tile with the
    // release after the epilogue (RTX 5090, 2026-12-05, [12288, 2048] x 4,096: 823-841 -> 786-817 us with the producers'
    // registers handed over); chaining the limbs through the accumulator (P = mma(q, lo, mma(q, hi) << 8)), prefetching
    // the next group's fragments, turn-taking consumer warpgroups and two CTAs of 64 rows an SM were slower.
    __device__ static __forceinline__ void consume(float (&acc)[Tile::MT][Tile::NT][4], int k_tiles) {
        constexpr int MT = Tile::MT, NT = Tile::NT;
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wm = warp / Tile::WARPS_N, wn = warp % Tile::WARPS_N;
        const int gid = lane >> 2, lid = lane & 3;
        const int groups = k_tiles * 2;
        for (int gi = 0; gi < groups; ++gi) {
            const int kt = gi >> 1, g = gi & 1, stage = kt % Stages;
            if (g == 0) { cta_mbarrier_wait(full() + stage, (kt / Stages) & 1U); }
            const unsigned char* ws = weights(stage);
            const unsigned char* xh = hi(stage);
            const unsigned char* xl = lo(stage);
            const __half* sc        = reinterpret_cast<const __half*>(scales(stage));
            const float* ex         = reinterpret_cast<const float*>(exponents(stage));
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
            float rs[MT][2], ts[NT][2];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r = wm * Tile::WM + mi * 16 + gid;
                rs[mi][0] = __half2float(sc[r * 2 + g]);
                rs[mi][1] = __half2float(sc[(r + 8) * 2 + g]);
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                // The token pair's 2^(E - 15) (Limbs 2) or 2^(E - 7) (Limbs 1), as the producers published them.
                const float2 pair = *reinterpret_cast<const float2*>(ex + g * Tile::BN + wn * Tile::WN + ni * 8 + 2 * lid);
                ts[ni][0] = pair.x;
                ts[ni][1] = pair.y;
            }
            int p[MT][NT][4];
            int q[Limbs == 2 ? MT : 1][NT][4];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    mma_s8s8_k32_zero(p[mi][ni][0], p[mi][ni][1], p[mi][ni][2], p[mi][ni][3], af[mi][0], af[mi][1],
                                      af[mi][2], af[mi][3], bh[ni][0], bh[ni][1]);
                    if constexpr (Limbs == 2) {
                        mma_s8u8_k32_zero(q[mi][ni][0], q[mi][ni][1], q[mi][ni][2], q[mi][ni][3], af[mi][0], af[mi][1],
                                          af[mi][2], af[mi][3], bl[ni][0], bl[ni][1]);
                    }
                }
            }
            // Release only after every lane of the warp has finished its reads of the stage.
            if (g == 1) {
                __syncwarp();
                if (lane == 0) cta_mbarrier_arrive(empty() + stage);
            }
            // P = 256 h + l is exact in int32 (|P| < 2^28); I2F rounds it once. Measured against an exact magic-constant
            // conversion on the FMA pipe (RTX 5090, 2026-12-05, [12288, 2048] x 4,096): all I2F 839.5 us, half each
            // 1,040 us; the 8-bit form all I2F 735 us, all magic 782 us.
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    if constexpr (Limbs == 2) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) { p[mi][ni][e] = p[mi][ni][e] * 256 + q[mi][ni][e]; }
                    }
                    acc[mi][ni][0] = fmaf(static_cast<float>(p[mi][ni][0]), rs[mi][0] * ts[ni][0], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(static_cast<float>(p[mi][ni][1]), rs[mi][0] * ts[ni][1], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(static_cast<float>(p[mi][ni][2]), rs[mi][1] * ts[ni][0], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(static_cast<float>(p[mi][ni][3]), rs[mi][1] * ts[ni][1], acc[mi][ni][3]);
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
