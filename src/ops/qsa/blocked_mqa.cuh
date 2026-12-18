#pragma once

#include "core/pdl.cuh"
#include "ops/common/fp_codec.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

namespace infernix::ops::detail {

constexpr int kBlockedSplits = 32;
constexpr int kBlockedBatch = 16;

// One CTA = 16 heads x 64 positions. Eight warps each score eight keys,
// then each produces 32 dimensions for all heads. Both GEMMs use the
// prompt kernel's m16n8k16 layout. The 16-byte scale record also shifts
// successive rows by four banks. There is no unpacked K or V tile.
struct alignas(16) BlockedTile {
    struct alignas(16) Row {
        unsigned short key[128];
        unsigned char value[256];
        float scales[4];
    };
    static_assert(sizeof(Row) == 528);
    Row rows[64];
    unsigned q[16][132];
    float p[16][64];
};

static_assert(2 * sizeof(BlockedTile) <= 99 * 1024);

__device__ __forceinline__ unsigned blocked_pair(float a, float b) {
    const __nv_bfloat162_raw x = __floats2bfloat162_rn(a, b);
    return x.x | (static_cast<unsigned>(x.y) << 16);
}

__global__ void __launch_bounds__(256, 2)
    blocked_mqa_kernel(const unsigned* query, const BlockedTile::Row* cache, const int* tables,
                       int stride, const int* rows, const int* positions, int width, const int* selected,
                       const int* counts, int first, float* partial) {
    __shared__ BlockedTile tile;
    pdl::enter();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = first + blockIdx.y, base = blockIdx.x * 64;
    const int count = counts[col];
    const int n = min(64, (count < 0 ? positions[col] + 1 : count) - base);
    float* dst = partial + (blockIdx.y * kBlockedSplits + blockIdx.x) * 16 * 258;
    if (n <= 0) {
        // The merge skips an empty split. Initialise the whole record as
        // the merge loads vector batches before examining the live flags.
        for (int j = threadIdx.x; j < 16 * 258; j += 256) {
            dst[j] = j % 258 == 256 ? -CUDART_INF_F : 0.0F;
        }
        return;
    }

    const int* table = tables + static_cast<std::size_t>(rows[col / width]) * stride;
    const auto* list = selected + static_cast<std::size_t>(col) * 2048;
    // Clamp tail loads to the final active token. Only live scores enter
    // softmax, and the other V multipliers are zero.
    for (int j = warp; j < 64; j += 8) {
        const int at = base + min(j, n - 1);
        const int pos = count < 0 ? at : list[at];
        const auto slot = static_cast<std::size_t>(table[pos >> 6]) * 64 + (pos & 63);
        const auto* src = reinterpret_cast<const unsigned char*>(cache + slot);
        auto* target = reinterpret_cast<unsigned char*>(&tile.rows[j]);
        cp_async<16, Cache::cg>(target + 16 * lane, src + 16 * lane);
        if (lane == 0) { cp_async<16, Cache::cg>(target + 512, src + 512); }
    }
    cp_commit();
    for (int h = warp; h < 16; h += 8) {
        cp_async<16, Cache::cg>(&tile.q[h][4 * lane],
                                query + (static_cast<std::size_t>(col) * 16 + h) * 128 + 4 * lane);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int r = lane / 4, c = lane % 4;
    const auto& k = tile.rows[8 * warp + r];
    float score[4] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float a[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = 64 * half + 8 * j + c;
            mma_bf16(a[0], a[1], a[2], a[3], tile.q[r][d], tile.q[r + 8][d],
                     tile.q[r][d + 4], tile.q[r + 8][d + 4],
                     e4m3x2_to_bf16x2_bits(k.key[d]), e4m3x2_to_bf16x2_bits(k.key[d + 4]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            score[i] = fmaf(a[i], tile.rows[8 * warp + 2 * c + i % 2].scales[half], score[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        tile.p[r + (i / 2) * 8][8 * warp + 2 * c + i % 2] = score[i] * 0.0625F;
    }
    __syncthreads();
    for (int h = warp; h < 16; h += 8) {
        const float a = lane < n ? tile.p[h][lane] : -CUDART_INF_F;
        const float b = lane + 32 < n ? tile.p[h][lane + 32] : -CUDART_INF_F;
        const float m = warp_max(fmaxf(a, b));
        const float pa = expf(a - m), pb = expf(b - m);
        tile.p[h][lane] = pa;
        tile.p[h][lane + 32] = pb;
        const float sum = warp_sum(pa + pb);
        if (lane == 0) {
            dst[258 * h + 256] = m;
            dst[258 * h + 257] = sum;
        }
    }
    __syncthreads();

    float acc[4][4] = {};
#pragma unroll 1
    for (int j = 0; j < 64; j += 16) {
        // A warp lies wholly inside one 128-dimension scale group. Fold
        // that V scale into P. A second BF16 product carries the residual
        // of P's rounding, avoiding a second full probability tile.
        unsigned hi[4], lo[4], v[4][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int token = j + 8 * u + 2 * c;
            const auto& x = tile.rows[token];
            const auto& y = tile.rows[token + 1];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int h = r + 8 * i;
                const float p0 = tile.p[h][token] * x.scales[2 + warp / 4];
                const float p1 = tile.p[h][token + 1] * y.scales[2 + warp / 4];
                const unsigned pair = blocked_pair(p0, p1);
                hi[2 * u + i] = pair;
                lo[2 * u + i] = blocked_pair(p0 - __uint_as_float(pair << 16),
                                              p1 - __uint_as_float(pair & 0xffff0000U));
            }
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int d = warp * 32 + 8 * a + r;
                v[a][u] = e4m3x2_to_bf16x2_bits(x.value[d] | (unsigned(y.value[d]) << 8));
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
