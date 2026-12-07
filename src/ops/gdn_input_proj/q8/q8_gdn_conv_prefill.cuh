#pragma once

// The GDN causal convolution of a prompt call fused into the epilogue of the q8-dual-int8 projection
// (ops/linear/q8/q8_dual_int8_linear.cuh) of the Q8 [12288, 2048] parent (Qwen4-35B-A3B), rows [0, 8192) q/k/v channels
// and [8192, 12288) z. The result equals the composed route bit for bit: the projection's BF16 qkv, then
// causal_conv1d_silu_split (ops/kernel/causal_conv1d.cuh) over it into q, k, v and the new conv state, with the same
// FP32 tap order and SiLU after the BF16 rounding of every projected value. qkv is never written.
//
// A CTA owns one 128-row tile of one token tile and holds its projected values (rounded to BF16, as the unfused store
// does) in shared memory. A q/k/v tile convolves every token whose three predecessors lie in the tile and writes q, k
// and v directly (a row pair a thread, tokens in sequence). The first three tokens of a tile need the previous tile's last
// three, which another CTA holds, so the tile instead publishes its raw first and last three tokens to the `rim` (BF16
// [slot][6][8192], slot i = tile i's start: entries 0-2 the three tokens before it, written by tile i - 1, entries 3-5
// its own first three; the slot past the last tile holds the call's last three tokens) and a small seam kernel after the
// GEMM convolves each tile's first three tokens (the call's first three from the incoming state) and writes the new state.
// A z tile only stores. Tiles are the GEMM's: 128-token tiles over [0, large) then 32-token tail tiles (large is a multiple
// of 128 where there is a tail), the partition q8_dual_int8_tail_tokens chose.

#include "ops/common/math.cuh"
#include "ops/kernel/causal_conv1d_common.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kQ8GdnConvChannels   = 8192;
inline constexpr int kQ8GdnConvRows       = 12288;
inline constexpr int kQ8GdnConvLargeTile  = 128;
inline constexpr int kQ8GdnConvTailTile   = 32;
inline constexpr int kQ8GdnConvRimEntries = 6;
// A token's row stride in the epilogue's shared tile (128 rows and a pad: the fragment stores take distinct banks).
inline constexpr int kQ8GdnConvTileStride = 136;

// The tiles of one call: [0, large) in 128-token tiles, then [large, tokens) in 32-token tiles.
struct Q8GdnConvTiles {
    std::int32_t tokens = 0;
    std::int32_t large  = 0;

    [[nodiscard]] __host__ __device__ std::int32_t large_tiles() const { return (large + 127) / 128; }
    [[nodiscard]] __host__ __device__ std::int32_t tail_tiles() const { return (tokens - large + 31) / 32; }
    [[nodiscard]] __host__ __device__ std::int32_t tiles() const { return large_tiles() + tail_tiles(); }
    // Tile `i`'s first token and one past its last.
    [[nodiscard]] __host__ __device__ std::int32_t begin(std::int32_t i) const {
        return i < large_tiles() ? i * 128 : large + (i - large_tiles()) * 32;
    }
    [[nodiscard]] __host__ __device__ std::int32_t end(std::int32_t i) const {
        const std::int32_t b = begin(i);
        return i < large_tiles() ? (b + 128 < large ? b + 128 : large) : (b + 32 < tokens ? b + 32 : tokens);
    }
    // The tile holding token `p` (0 <= p < tokens).
    [[nodiscard]] __host__ __device__ std::int32_t tile_of(std::int32_t p) const {
        return p < large ? p / 128 : large_tiles() + (p - large) / 32;
    }
};

// Bytes of the rim for a call of `tokens`: a slot a tile and one past the last, bounded by the all-tail tiling so the size
// does not depend on the tiling the GEMM planner picks (it is not monotone in the call's width).
[[nodiscard]] inline std::size_t q8_gdn_conv_rim_bytes(std::int32_t tokens) {
    return (static_cast<std::size_t>((tokens + 31) / 32) + 1) * kQ8GdnConvRimEntries * kQ8GdnConvChannels * sizeof(__nv_bfloat16);
}

// The outputs: q, k, v and z as the unfused route's four tensors, [rows, T] BF16 with rows 2048, 2048, 4096, 4096.
struct Q8GdnConvOutput {
    CausalConvSplitOutput3<__nv_bfloat162, 1024, 1024, 2048> qkv; // channel pairs
    __nv_bfloat16* z;
};

struct Q8GdnConvPrefillEpilogue {
    const __nv_bfloat16* conv_weight; // [4][8192]
    __nv_bfloat16* rim;
    Q8GdnConvTiles tiles;

    template <class Schedule, bool Full>
    __device__ __forceinline__ void finish_tile(const Q8GdnConvOutput& output, __nv_bfloat16* scratch,
                                                float (&acc)[Schedule::kMmaRows][Schedule::kMmaTokens][4], int m0,
                                                int n0, int m, int n) const {
        constexpr int BM = Schedule::kBlockRows, BN = Schedule::kBlockTokens;
        constexpr int WM = Schedule::kWarpRows, WN = Schedule::kWarpTokens;
        constexpr int MT = Schedule::kMmaRows, NT = Schedule::kMmaTokens;
        constexpr int kThreads = Schedule::kThreads;
        // The tile in shared memory, token-major: a token's rows contiguous, padded so a fragment store (eight row
        // pairs by four token pairs a warp) takes distinct banks.
        constexpr int kStride = kQ8GdnConvTileStride;
        static_assert(BM == 128 && kThreads == 256 && BN % 32 == 0 && kStride == BM + 8);
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wm = warp / Schedule::kWarpGridTokens, wn = warp % Schedule::kWarpGridTokens;
        const int gid = lane >> 2, lid = lane & 3;
        (void)m;
        // The ring's stages (the finish synchronized the consumers before this) hold the tile: BN tokens of kStride
        // (the launcher checks the stages' size).
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r = wm * WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int t = wn * WN + ni * 8 + 2 * lid;
                scratch[t * kStride + r]           = __float2bfloat16_rn(acc[mi][ni][0]);
                scratch[(t + 1) * kStride + r]     = __float2bfloat16_rn(acc[mi][ni][1]);
                scratch[t * kStride + r + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
                scratch[(t + 1) * kStride + r + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
            }
        }
        __syncthreads();
        finish_scratch<BN>(output, scratch, m0, n0, n, tid);
    }

    // The tokens-as-A kernel's tile (q8_int8_tma.cuh, the 8-bit form where its tiles divide the problem): element e of
    // acc[mt][mr] is token warp_token * kWarpTokens + mt * 16 + 8 (e >> 1) + gid and row warp_row * kWarpRows + mr * 8 +
    // 2 lid + (e & 1); a row pair a store. `smem`: the kernel's stages, free (the kernel synchronized its consumers).
    template <class T, bool Full>
    __device__ __forceinline__ void finish_tma_tile(const Q8GdnConvOutput& output,
                                                    const float (&acc)[T::kMmaTokens][T::kMmaRows][4], unsigned char* smem,
                                                    int row_begin, int token_begin, int token_end, int warp_row,
                                                    int warp_token, int gid, int lid, int tid) const {
        constexpr int kStride = kQ8GdnConvTileStride;
        static_assert(T::BR == 128 && T::kConsumerThreads == 256 && T::BT % 32 == 0 && kStride == T::BR + 8);
        static_assert(kStride * T::BT * static_cast<int>(sizeof(__nv_bfloat16)) <= T::kScaleOffset,
                      "the tile fits the kernel's stages");
        auto* scratch = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
        for (int mt = 0; mt < T::kMmaTokens; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = warp_token * T::kWarpTokens + mt * 16 + 8 * h + gid;
#pragma unroll
                for (int mr = 0; mr < T::kMmaRows; ++mr) {
                    const int r = warp_row * T::kWarpRows + mr * 8 + 2 * lid;
                    *reinterpret_cast<__nv_bfloat162*>(scratch + t * kStride + r) =
                        __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                }
            }
        }
        asm volatile("bar.sync 1, %0;\n" : : "n"(T::kConsumerThreads) : "memory");
        finish_scratch<T::BT>(output, scratch, row_begin, token_begin, token_end, tid);
    }

    // The tile staged in `scratch` (BN tokens of kQ8GdnConvTileStride, rows [m0, m0 + 128) of tokens [n0, n0 + BN) of
    // the call, the launch's tokens ending at n), by the 256 consumer threads (`tid`).
    template <int BN>
    __device__ __forceinline__ void finish_scratch(const Q8GdnConvOutput& output, const __nv_bfloat16* scratch, int m0,
                                                   int n0, int n, int tid) const {
        constexpr int BM = 128, kThreads = 256, kStride = kQ8GdnConvTileStride;
        const int tokens_here = (n - n0 < BN) ? n - n0 : BN; // valid tokens of this tile
        if (m0 >= kQ8GdnConvChannels) {
            // z: rows contiguous per token, 16 bytes a thread.
            for (int c = tid; c < tokens_here * (BM / 8); c += kThreads) {
                const int t = c / (BM / 8), chunk = c % (BM / 8);
                const uint4 v = *reinterpret_cast<const uint4*>(scratch + t * kStride + chunk * 8);
                *reinterpret_cast<uint4*>(output.z + static_cast<std::int64_t>(n0 + t) * 4096 + (m0 - kQ8GdnConvChannels) +
                                          chunk * 8) = v;
            }
            return;
        }
        const std::int32_t tile = n0 < tiles.large ? n0 / 128 : tiles.large_tiles() + (n0 - tiles.large) / 32;
        // The rim: this tile's first three tokens (slot `tile`, entries 3-5) and last three (slot tile + 1, entries 0-2).
        if (tid < 128) {
            const int j = tid >> 6, p = tid & 63; // j: 0 first three, 1 last three
            for (int e = 0; e < 3; ++e) {
                const int token = j == 0 ? e : tokens_here - 3 + e;
                if (token >= 0 && token < tokens_here) {
                    const std::int64_t entry = j == 0 ? static_cast<std::int64_t>(tile) * kQ8GdnConvRimEntries + 3 + e
                                                      : static_cast<std::int64_t>(tile + 1) * kQ8GdnConvRimEntries + e;
                    *reinterpret_cast<__nv_bfloat162*>(rim + entry * kQ8GdnConvChannels + m0 + 2 * p) =
                        *reinterpret_cast<const __nv_bfloat162*>(scratch + token * kStride + 2 * p);
                }
            }
        }
        // The convolution of the tokens from the fourth on: a row pair a thread, BN / 4 consecutive tokens.
        const int pair = tid & 63, segment = tid >> 6;
        const auto* weight2 = reinterpret_cast<const __nv_bfloat162*>(conv_weight);
        const int pair_index = (m0 >> 1) + pair; // channel pair
        const __nv_bfloat162 w0 = weight2[pair_index], w1 = weight2[kQ8GdnConvChannels / 2 + pair_index],
                             w2 = weight2[kQ8GdnConvChannels + pair_index],
                             w3 = weight2[3 * (kQ8GdnConvChannels / 2) + pair_index];
        constexpr int kSegment = BN / 4;
        const int first = segment * kSegment > 3 ? segment * kSegment : 3;
        const int last  = (segment + 1) * kSegment < tokens_here ? (segment + 1) * kSegment : tokens_here;
        if (first >= last) { return; }
        const auto col = output.qkv.column(pair_index);
        __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(scratch + (first - 3) * kStride + 2 * pair);
        __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(scratch + (first - 2) * kStride + 2 * pair);
        __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(scratch + (first - 1) * kStride + 2 * pair);
        for (int u = first; u < last; ++u) {
            const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(scratch + u * kStride + 2 * pair);
            float acc0 = 0.0f, acc1 = 0.0f;
            causal_conv1d_acc_pair(w0, x0, acc0, acc1);
            causal_conv1d_acc_pair(w1, x1, acc0, acc1);
            causal_conv1d_acc_pair(w2, x2, acc0, acc1);
            causal_conv1d_acc_pair(w3, x3, acc0, acc1);
            *col.at(n0 + u) = __floats2bfloat162_rn(silu(acc0), silu(acc1));
            x0 = x1, x1 = x2, x2 = x3;
        }
    }
};

// The seam kernel: grid (channel-pair blocks of 256, tiles). Tile i's first min(3, its tokens) tokens convolve the three
// tokens before them (the incoming state for tile 0, else the rim) and themselves; the tiles' first blocks (i == 0)
// then write the new state (the call's last three tokens, or the incoming state's for a short call). The state is read
// before it is written by the same thread, so the incoming and outgoing states may be the same storage.
__global__ void q8_gdn_conv_seam_kernel(const __nv_bfloat16* __restrict__ conv_weight,
                                        const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out,
                                        const __nv_bfloat16* __restrict__ rim, Q8GdnConvOutput output, Q8GdnConvTiles tiles) {
    constexpr int C2 = kQ8GdnConvChannels / 2;
    const int p = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (p >= C2) { return; }
    const int tile = static_cast<int>(blockIdx.y);
    const auto* weight2 = reinterpret_cast<const __nv_bfloat162*>(conv_weight);
    const auto* state2  = reinterpret_cast<const __nv_bfloat162*>(conv_state_in);
    const auto* rim2    = reinterpret_cast<const __nv_bfloat162*>(rim);
    const auto rim_at   = [&](std::int64_t slot, int entry) {
        return rim2[(slot * kQ8GdnConvRimEntries + entry) * C2 + p];
    };
    __nv_bfloat162 st[3] = {};
    if (tile == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) { st[s] = state2[s * C2 + p]; }
    }
    const int begin = tiles.begin(tile), count = tiles.end(tile) - begin;
    {
        __nv_bfloat162 w[6];
#pragma unroll
        for (int s = 0; s < 3; ++s) { w[s] = tile == 0 ? st[s] : rim_at(tile, s); }
#pragma unroll
        for (int s = 3; s < 6; ++s) { w[s] = rim_at(tile, s); }
        const auto col = output.qkv.column(p);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j < count) {
                float acc0 = 0.0f, acc1 = 0.0f;
                causal_conv1d_acc_pair(weight2[p], w[j], acc0, acc1);
                causal_conv1d_acc_pair(weight2[C2 + p], w[j + 1], acc0, acc1);
                causal_conv1d_acc_pair(weight2[2 * C2 + p], w[j + 2], acc0, acc1);
                causal_conv1d_acc_pair(weight2[3 * C2 + p], w[j + 3], acc0, acc1);
                *col.at(begin + j) = __floats2bfloat162_rn(silu(acc0), silu(acc1));
            }
        }
    }
    if (tile != 0) { return; }
    // The new state: tokens T - 3 .. T - 1, an earlier one of a call shorter than three from the incoming state.
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(conv_state_out);
    __nv_bfloat162 fresh[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int token = tiles.tokens - 3 + s;
        if (token < 0) {
            // The incoming state's entry T + s (T < 3): a constant index per unrolled s and T.
            const int at = tiles.tokens + s;
            fresh[s]     = at == 0 ? st[0] : at == 1 ? st[1] : st[2];
        } else {
            const int ti = tiles.tile_of(token), b = tiles.begin(ti), e = tiles.end(ti);
            fresh[s] = token - b < 3 ? rim_at(ti, 3 + token - b) : rim_at(ti + 1, 3 - (e - token));
        }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) { out2[s * C2 + p] = fresh[s]; }
}

} // namespace infernix::ops::detail
