#pragma once

#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/qsa/blocked_mqa.cuh"

#include <cuda_fp16.h>

namespace infernix::ops::detail {

// blocked_mqa_kernel's schedule over INT8 group-64 planes: one CTA = 16 heads x 64 positions, 32 fixed splits a
// column at every width, so a column's bits depend neither on its call's width nor on its place in it.
// INT8 codes widen to BF16 exactly. Keys are stored in the normalized Hadamard domain, so each query head is
// rotated the same way and enters as two BF16 terms, the second carrying the first one's rounding residual.
// The 16-byte chunks of a row are permuted by its index (xor), or the eight rows a warp reads at once would
// meet in the same banks.
struct alignas(16) Int8Tile {
    unsigned char key[64][256];
    unsigned char value[64][256];
    __half scales[64][2][4]; // [token][K, V][group]
    union {
        unsigned q[2][16][128]; // [main, residual][head]; dead once every score is in registers
        float p[16][64];
    };
};

static_assert(sizeof(Int8Tile) == 49 * 1024 && 2 * sizeof(Int8Tile) <= 99 * 1024);

__device__ __forceinline__ int int8_byte(int row, int d) { return d ^ ((row & 7) << 4); }
__device__ __forceinline__ int int8_word(int row, int w) { return w ^ ((row & 7) << 2); }

// Every INT8 value is a BF16: its FP32 form has a zero lower half.
__device__ __forceinline__ unsigned int8_pair(unsigned char a, unsigned char b) {
    const unsigned x = __float_as_uint(static_cast<float>(static_cast<signed char>(a)));
    const unsigned y = __float_as_uint(static_cast<float>(static_cast<signed char>(b)));
    return (x >> 16) | (y & 0xffff0000U);
}

struct Int8Planes {
    const unsigned char* key;
    const unsigned char* value;
    const unsigned char* key_scale;
    const unsigned char* value_scale;
};

__global__ void __launch_bounds__(256, 2)
    int8_mqa_kernel(const unsigned* query, Int8Planes cache, const int* tables, int stride, const int* rows,
                    const int* positions, int width, const int* selected, const int* counts, int first,
                    float* partial) {
    __shared__ Int8Tile tile;
    pdl::enter();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = first + blockIdx.y, base = blockIdx.x * 64;
    const int count = counts[col];
    const int n = min(64, (count < 0 ? positions[col] + 1 : count) - base);
    float* dst = partial + (static_cast<std::size_t>(blockIdx.y) * kBlockedSplits + blockIdx.x) * 16 * 258;
    if (n <= 0) {
        // The merge loads every split's record before it looks at the live flags.
        for (int j = threadIdx.x; j < 16 * 258; j += 256) { dst[j] = j % 258 == 256 ? -CUDART_INF_F : 0.0F; }
        return;
    }

    const int* table = tables + static_cast<std::size_t>(rows[col / width]) * stride;
    const auto* list = selected + static_cast<std::size_t>(col) * 2048;
    // Tail rows repeat the last live token. Only live scores enter the softmax and the others' probabilities are 0.
    for (int j = warp; j < 64; j += 8) {
        const int at = base + min(j, n - 1);
        const int pos = count < 0 ? at : list[at];
        const auto slot = static_cast<std::size_t>(table[pos >> 6]) * 64 + (pos & 63);
        const int chunk = 16 * (lane % 16);
        if (lane < 16) { cp_async<16, Cache::cg>(&tile.key[j][int8_byte(j, chunk)], cache.key + slot * 256 + chunk); }
        else { cp_async<16, Cache::cg>(&tile.value[j][int8_byte(j, chunk)], cache.value + slot * 256 + chunk); }
        if (lane == 0) { cp_async<8>(tile.scales[j][0], cache.key_scale + slot * 8); }
        if (lane == 1) { cp_async<8>(tile.scales[j][1], cache.value_scale + slot * 8); }
    }
    for (int h = warp; h < 16; h += 8) {
        cp_async<16, Cache::cg>(&tile.q[0][h][4 * lane],
                                query + (static_cast<std::size_t>(col) * 16 + h) * 128 + 4 * lane);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    // Each warp rotates its own two heads in place.
    for (int h = warp; h < 16; h += 8) {
        const auto* raw = reinterpret_cast<const __nv_bfloat16*>(tile.q[0][h]);
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = __bfloat162float(raw[lane + 32 * i]); }
        normalized_hadamard_d256_inplace(v, lane);
        __syncwarp();
        auto* hi = reinterpret_cast<unsigned short*>(tile.q[0][h]);
        auto* lo = reinterpret_cast<unsigned short*>(tile.q[1][h]);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const unsigned main = blocked_pair(v[i], v[i + 1]);
            const unsigned rest = blocked_pair(v[i] - __uint_as_float(main << 16),
                                               v[i + 1] - __uint_as_float(main & 0xffff0000U));
            const int a = 2 * int8_word(h, (lane + 32 * i) / 2) + lane % 2;
            const int b = 2 * int8_word(h, (lane + 32 * (i + 1)) / 2) + lane % 2;
            hi[a] = static_cast<unsigned short>(main);
            hi[b] = static_cast<unsigned short>(main >> 16);
            lo[a] = static_cast<unsigned short>(rest);
            lo[b] = static_cast<unsigned short>(rest >> 16);
        }
    }
    __syncthreads();

    const int r = lane / 4, c = lane % 4, key_row = 8 * warp + r;
    float score[4] = {};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float a[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = 32 * g + 8 * j + c; // a pair of dimensions; the step's second pair is four words on
            const int at = int8_word(r, w), next = int8_word(r, w + 4);
            const auto* k = &tile.key[key_row][int8_byte(key_row, 2 * w)];
            const unsigned k0 = int8_pair(k[0], k[1]), k1 = int8_pair(k[8], k[9]);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                mma_bf16(a[0], a[1], a[2], a[3], tile.q[t][r][at], tile.q[t][r + 8][at], tile.q[t][r][next],
                         tile.q[t][r + 8][next], k0, k1);
            }
        }
        const float s0 = __half2float(tile.scales[8 * warp + 2 * c][0][g]);
        const float s1 = __half2float(tile.scales[8 * warp + 2 * c + 1][0][g]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { score[i] = fmaf(a[i], i % 2 ? s1 : s0, score[i]); }
    }
    __syncthreads(); // the last read of the query tile
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = r + (i / 2) * 8;
        tile.p[h][int8_word(h, 8 * warp + 2 * c + i % 2)] = score[i] * 0.0625F;
    }
    __syncthreads();
    for (int h = warp; h < 16; h += 8) {
        float& pa = tile.p[h][int8_word(h, lane)];
        float& pb = tile.p[h][int8_word(h, lane + 32)];
        const float a = lane < n ? pa : -CUDART_INF_F, b = lane + 32 < n ? pb : -CUDART_INF_F;
        const float m = warp_max(fmaxf(a, b));
        const float ea = expf(a - m), eb = expf(b - m);
        pa = ea;
        pb = eb;
        const float sum = warp_sum(ea + eb);
        if (lane == 0) {
            dst[258 * h + 256] = m;
            dst[258 * h + 257] = sum;
        }
    }
    __syncthreads();

    // Each warp's 32 dimensions lie in one 64-wide V group: its scale folds into P, whose rounding residual a
    // second product carries.
    float acc[4][4] = {};
#pragma unroll 1
    for (int j = 0; j < 64; j += 16) {
        unsigned hi[4], lo[4], v[4][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int token = j + 8 * u + 2 * c;
            const float s0 = __half2float(tile.scales[token][1][warp / 2]);
            const float s1 = __half2float(tile.scales[token + 1][1][warp / 2]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int h = r + 8 * i;
                const float* p = &tile.p[h][int8_word(h, token)];
                const float p0 = p[0] * s0, p1 = p[1] * s1;
                const unsigned pair = blocked_pair(p0, p1);
                hi[2 * u + i] = pair;
                lo[2 * u + i] = blocked_pair(p0 - __uint_as_float(pair << 16), p1 - __uint_as_float(pair & 0xffff0000U));
            }
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int d = warp * 32 + 8 * a + r;
                v[a][u] = int8_pair(tile.value[token][int8_byte(token, d)], tile.value[token + 1][int8_byte(token + 1, d)]);
            }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            auto& z = acc[a];
            mma_bf16(z[0], z[1], z[2], z[3], hi[0], hi[1], hi[2], hi[3], v[a][0], v[a][1]);
            mma_bf16(z[0], z[1], z[2], z[3], lo[0], lo[1], lo[2], lo[3], v[a][0], v[a][1]);
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[258 * (r + 8 * (i / 2)) + 32 * warp + 8 * a + 2 * c + i % 2] = acc[a][i];
        }
    }
}

} // namespace infernix::ops::detail
