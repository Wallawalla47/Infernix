#pragma once

// The tile that both kernels of infernix/ops/q8_g128.h compute (q8_g128.cu: every thread copies, for calls that wait for the matrix;
// q8_g128_ring.cu: tensor maps and a producer warp, for those that wait for the tensor cores): a stage of 128 inputs, one group, in shared memory; a warp's sums of
// it; and what becomes of a finished tile.

#include "infernix/ops/q8_g128.h"

#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/softcap.cuh"
#include "ops/linear/q8_g128/q8_g128_encode.cuh"
#include "ops/offloaded_sparse_moe/cuda/rg16_head.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail::q8_g128 {

inline constexpr int kGroup = kQ8G128Group;
inline constexpr int kSharedLimit = 99 * 1024; // of a CTA
inline constexpr int kHeadBlocks = 512;      // the most of a head launch

// A matrix as the kernels read it: row-major codes, then row-major FP16 scales.
struct Matrix {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
    int rows, k;
    bool streamed;

    // Tiles of 128 rows would leave it on a third of the SMs.
    [[nodiscard]] bool small() const { return rows < 128 * 256; }
};

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int Stages>
struct Tile {
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0 && WarpRows % 16 == 0 && WarpTokens % 8 == 0 && Stages >= 2);
    static constexpr int kRows = Rows, kTokens = Tokens, kWarpRows = WarpRows, kWarpTokens = WarpTokens, kStages = Stages;
    static constexpr int kWarpsRows = Rows / WarpRows, kWarpsTokens = Tokens / WarpTokens, kWarps = kWarpsRows * kWarpsTokens;
    static constexpr int kThreads = 32 * kWarps;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8;
};

template <class T, int Limbs>
struct Storage {
    struct Stage {
        std::uint8_t weights[T::kRows][kGroup];
        std::uint8_t x[Limbs][T::kTokens][kGroup]; // the high bytes, then the low ones
    };
    static_assert(sizeof(Stage) % 1024 == 0); // the swizzle of a tensor map's tiles follows the address
    alignas(1024) Stage stages[T::kStages];
    alignas(16) float token_scales[T::kStages][T::kTokens];
    // A row's scales of two groups come in one copy: group g's in slot g / 2, which outlives the stages that read it.
    static constexpr int kPairs = T::kStages / 2 + 1;
    std::uint16_t weight_scales[kPairs][T::kRows][2];
    // A head's best keys, a column each, or a ring's barriers: both beside the stages would not fit a CTA.
    std::uint64_t words[Limbs == 2 && T::kTokens > 2 * T::kStages ? T::kTokens : 2 * T::kStages];

    [[nodiscard]] __device__ static __forceinline__ int byte(int row, int chunk) { return (chunk ^ (row & 7)) * 16; }
};

// Which rows of the matrix a tile holds: consecutive ones, or a block of the gate's and the same of the up's, a warp taking both of a
// feature.
struct PlainRows {
    static constexpr bool kPaired = false;
    template <class T>
    __device__ static __forceinline__ int shared_row(int warp_row, int mma) { return warp_row * T::kWarpRows + mma * 16; }
    template <class T>
    __device__ static __forceinline__ int first(int block) { return block * T::kRows; }
    template <class T>
    __device__ static __forceinline__ int matrix_row(int first, int row, int) { return first + row; }
};
struct PairedRows {
    static constexpr bool kPaired = true;
    template <class T>
    __device__ static __forceinline__ int shared_row(int warp_row, int mma) {
        constexpr int kHalf = T::kMmaRows / 2;
        static_assert(T::kMmaRows % 2 == 0);
        return (mma / kHalf) * (T::kRows / 2) + warp_row * (T::kWarpRows / 2) + (mma % kHalf) * 16;
    }
    template <class T>
    __device__ static __forceinline__ int first(int block) { return block * (T::kRows / 2); }
    template <class T>
    __device__ static __forceinline__ int matrix_row(int first, int row, int rows) {
        return row < T::kRows / 2 ? first + row : rows / 2 + first + row - T::kRows / 2;
    }
};

// C <- C + A B, exact: signed bytes A by signed or unsigned bytes B.
__device__ __forceinline__ void mma_add(bool signed_b, int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    if (signed_b) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
}

template <class T>
using Sums = float[T::kMmaRows][T::kMmaTokens][4]; // [0], [1]: row r of columns 2 l, 2 l + 1 (r = lane / 4, l = lane % 4); [2], [3]: row r + 8

// Adds group `group`, stage `stage`, to a warp's sums. The bytes of a value go in turn through one accumulator, 256 times the high
// ones' sum first: half the registers of two, for the weights' fragments read twice. `loaded` is called once nothing of the stage is
// to be read again.
template <class T, int Limbs, class Rows, class Loaded>
__device__ __forceinline__ void add_group(Sums<T>& sums, const Storage<T, Limbs>& shared, int stage, int group, Loaded loaded) {
    constexpr int MR = T::kMmaRows, MT = T::kMmaTokens;
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_row = warp / T::kWarpsTokens, warp_token = warp % T::kWarpsTokens;
    const auto& from = shared.stages[stage];
    float row_scale[MR][2], token_scale[MT][2];
    const auto& pair = shared.weight_scales[(group >> 1) % Storage<T, Limbs>::kPairs];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        const int row   = Rows::template shared_row<T>(warp_row, m) + (lane >> 2);
        row_scale[m][0] = __half2float(__ushort_as_half(pair[row][group & 1]));
        row_scale[m][1] = __half2float(__ushort_as_half(pair[row + 8][group & 1]));
    }
#pragma unroll
    for (int n = 0; n < MT; ++n) {
        const float2 two  = load_vec<float2>(&shared.token_scales[stage][warp_token * T::kWarpTokens + n * 8 + 2 * (lane & 3)]);
        token_scale[n][0] = two.x, token_scale[n][1] = two.y;
    }
    int product[MR][MT][4];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { product[m][n][e] = 0; }
        }
    }
#pragma unroll
    for (int limb = 0; limb < Limbs; ++limb) {
        if (limb == 1) {
#pragma unroll
            for (int m = 0; m < MR; ++m) {
#pragma unroll
                for (int n = 0; n < MT; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) { product[m][n][e] *= 256; }
                }
            }
        }
#pragma unroll
        for (int step = 0; step < kGroup / 32; ++step) {
            unsigned a[MR][4], b[MT][2];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int row = Rows::template shared_row<T>(warp_row, m) + (lane & 15);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], smem_addr(&from.weights[row][shared.byte(row, 2 * step + (lane >> 4))]));
            }
            if constexpr (MT == 1) {
                const int token = warp_token * T::kWarpTokens + (lane & 7);
                ldmatrix_x2(b[0][0], b[0][1], smem_addr(&from.x[limb][token][shared.byte(token, 2 * step + ((lane >> 3) & 1))]));
            } else {
                static_assert(MT % 2 == 0);
#pragma unroll
                for (int n = 0; n < MT; n += 2) {
                    const int token = warp_token * T::kWarpTokens + n * 8 + (lane & 7) + ((lane >> 4) << 3);
                    ldmatrix_x4(b[n][0], b[n][1], b[n + 1][0], b[n + 1][1],
                                smem_addr(&from.x[limb][token][shared.byte(token, 2 * step + ((lane >> 3) & 1))]));
                }
            }
            if (limb == Limbs - 1 && step == kGroup / 32 - 1) { loaded(); }
#pragma unroll
            for (int m = 0; m < MR; ++m) {
#pragma unroll
                for (int n = 0; n < MT; ++n) { mma_add(limb == 0, product[m][n], a[m], b[n]); }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MR; ++m) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sums[m][n][e] = __fmaf_rn(static_cast<float>(product[m][n][e]), __fmul_rn(row_scale[m][e >> 1], token_scale[n][e & 1]), sums[m][n][e]);
            }
        }
    }
}

// ---- The finishes. The tile's stages are free by then, and every consumer thread calls them.

// Calls put(row, column, value) for each of a lane's sums: `row` in the warp's rows [0, kWarpRows), `column` in the tile's.
template <class T, class Put>
__device__ __forceinline__ void for_each_sum(const Sums<T>& sums, int rows, Put put) {
    const int warp_token = (static_cast<int>(threadIdx.x) >> 5) % T::kWarpsTokens, lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int m = 0; m < T::kMmaRows; ++m) {
        if (m * 16 >= rows) { continue; }
#pragma unroll
        for (int n = 0; n < T::kMmaTokens; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                put(m, (lane >> 2) + 8 * (e >> 1), warp_token * T::kWarpTokens + n * 8 + 2 * (lane & 3) + (e & 1), n, e, sums[m][n][e]);
            }
        }
    }
}

// The BF16 tile [column][row] that a finish gathers its values in: rows of kRows + 8 values keep a warp's lanes off each other's banks.
template <class T, class Shared>
__device__ __forceinline__ __nv_bfloat16* gathered(Shared& shared) {
    static_assert(sizeof(__nv_bfloat16) * T::kTokens * (T::kRows + 8) <= sizeof(shared.stages));
    return reinterpret_cast<__nv_bfloat16*>(shared.stages);
}

// The sums rounded to BF16, or as they are.
struct StoreFinish {
    void* out;
    int rows;
    bool fp32;

    template <class T, int Limbs>
    __device__ __forceinline__ void operator()(const Sums<T>& sums, Storage<T, Limbs>& shared, int row0, int column0, int live) const {
        const int warp_row = (static_cast<int>(threadIdx.x) >> 5) / T::kWarpsTokens * T::kWarpRows;
        if (fp32) {
            for_each_sum<T>(sums, T::kWarpRows, [&](int m, int r, int column, int, int, float value) {
                const int row = row0 + warp_row + m * 16 + r;
                if (row < rows && column < live) { static_cast<float*>(out)[static_cast<std::size_t>(column0 + column) * rows + row] = value; }
            });
            return;
        }
        constexpr int kStride = T::kRows + 8;
        auto* const tile      = gathered<T>(shared);
        __syncthreads();
        for_each_sum<T>(sums, T::kWarpRows, [&](int m, int r, int column, int, int, float value) {
            tile[column * kStride + warp_row + m * 16 + r] = __float2bfloat16_rn(value);
        });
        __syncthreads();
        for (int item = static_cast<int>(threadIdx.x); item < live * (T::kRows / 8); item += T::kThreads) {
            const int column = item / (T::kRows / 8), row = item % (T::kRows / 8) * 8;
            if (row0 + row < rows) {
                store_vec(static_cast<__nv_bfloat16*>(out) + static_cast<std::size_t>(column0 + column) * rows + row0 + row,
                          load_vec<uint4>(tile + column * kStride + row));
            }
        }
    }
};

// The gated product, encoded: a tile's 128 features are one group of the next projection's input.
struct SwiGluFinish {
    Q8G128Planes product;
    int features; // N / 2

    template <class T, int Limbs>
    __device__ __forceinline__ void operator()(const Sums<T>& sums, Storage<T, Limbs>& shared, int row0, int column0, int live) const {
        static_assert(T::kRows / 2 == kGroup);
        constexpr int kStride = T::kRows + 8, kHalf = T::kMmaRows / 2;
        const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
        const int warp_row = warp / T::kWarpsTokens * (T::kWarpRows / 2);
        auto* const tile   = gathered<T>(shared);
        const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
        __syncthreads();
        for_each_sum<T>(sums, T::kWarpRows / 2, [&](int m, int r, int column, int n, int e, float gate) {
            const float up = sums[m + kHalf][n][e];
            tile[column * kStride + warp_row + m * 16 + r] = __float2bfloat16_rn(rounded(silu(rounded(gate))) * rounded(up));
        });
        __syncthreads();
        for (int column = warp; column < live; column += T::kWarps) {
            q8_g128_encode_group<Limbs>(load_vec<uint2>(tile + column * kStride + lane * 4), column0 + column, row0 / kGroup, features, product);
        }
    }
};

// The head's logits, and with `args.columns` only the ones asked for and each column's best, over the tiles of a CTA
// (Storage::words, cleared by the kernel), as rg16_head's.
struct HeadFinish {
    float* logits;
    int rows;
    Rg16HeadArgs args; // columns and best: of the tile's first column on

    template <class T, int Limbs>
    __device__ __forceinline__ void operator()(const Sums<T>& sums, Storage<T, Limbs>& shared, int row0, int, int live) const {
        const int warp_row = (static_cast<int>(threadIdx.x) >> 5) / T::kWarpsTokens * T::kWarpRows;
        const int warp_token = (static_cast<int>(threadIdx.x) >> 5) % T::kWarpsTokens * T::kWarpTokens, lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
        for (int n = 0; n < T::kMmaTokens; ++n) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int column = warp_token + n * 8 + 2 * (lane & 3) + side;
                if (column >= live) { continue; } // a column's eight lanes together
                const bool asked = args.columns != nullptr;
                HeadColumn request;
                if (asked) { request = args.columns[column]; }
                unsigned long long best = 0ULL;
#pragma unroll
                for (int m = 0; m < T::kMmaRows; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int row = row0 + warp_row + m * 16 + (lane >> 2) + 8 * half;
                        if (row >= rows) { continue; }
                        const float logit = softcapped(sums[m][n][2 * half + side], args.cap.multiplier, args.cap.cap, args.cap.bf16);
                        if (asked) { best = max(best, rg16_head_key(request, logit, row)); }
                        if (!asked || request.stored != 0) { logits[static_cast<std::size_t>(column) * rows + row] = logit; }
                    }
                }
                if (asked) {
                    const unsigned lanes = 0x11111111U << (lane & 3); // of this column
#pragma unroll
                    for (int stride = 4; stride < 32; stride *= 2) { best = max(best, __shfl_xor_sync(lanes, best, stride)); }
                    if (lane < 4) { atomicMax(reinterpret_cast<unsigned long long*>(&shared.words[column]), best); }
                }
            }
        }
    }
};

// q8_g128_ring.cu. The linear product takes rows a multiple of 64 and more than 32 columns of 16-bit inputs or 64 of 8-bit ones.
void launch_ring_linear(const Matrix& w, const Q8G128Planes& x, int limbs, int columns, const StoreFinish& finish, cudaStream_t stream);
void launch_ring_swiglu(const Matrix& w, const Q8G128Planes& x, int limbs, int columns, const SwiGluFinish& finish, cudaStream_t stream);

} // namespace infernix::ops::detail::q8_g128
