#pragma once
#include "core/pdl.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_layout.h"

namespace infernix::ops::detail {
// The TMA route reads a whole [128 or 256 tokens, kNvfp4ScaleTileGroups groups] tile of
// activation scales per request. Row-major by token that tile is 16 bytes per row at the plane's
// row stride, so one stage would require a small request for each token. Writing the same bytes
// tile-contiguous makes the request wide. The byte order inside a tile is unchanged, so the shared
// image the MMA reads is identical.
//
// It addresses whole tiles, so a ragged token count is padded up to one and that padding is
// written with zeroes below. launch_nvfp4_a4_quantize checks that the plane was allocated
// for the padded count before this layout is selected.
template <class Geometry, Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_scale_offset(int token, int group) {
    constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
    constexpr int kTilesPerPlane = Geometry::kGroupsPerRow / kGroupsPerTile;
    constexpr int kBlockTokens   = kNvfp4ScaleTileTokens<Layout>;
    const int token_tile         = token / kBlockTokens;
    const int group_tile         = group / kGroupsPerTile;
    const int tile               = token_tile * kTilesPerPlane + group_tile;
    return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * kGroupsPerTile +
           (group - group_tile * kGroupsPerTile);
}

// The TMA route reads activation codes as one [tile][64-byte] box a 128-element K column. Token-major, each of the
// box's rows is a separate 64-byte piece at the row stride, two sectors a request. The tiled layouts store the codes
// K-tile-major instead, [token tile][K column][token][64 bytes], so each box is one contiguous run of whole lines:
// the same sectors in half the L2 requests (VF-01: the 27B gate/up call at 1,024-4,096 tokens 0.4-1.2 % faster in
// two orders, 8,192-16,384 level, equal outputs; RTX 5090, 2026-12-03). A group's eight bytes and the box's shared
// image are unchanged. A ragged count's last tile is padded, its padding's codes written with zeroes as its scales.
// `group` is the 16-element group (eight code bytes) of a row of `code_bytes_per_row` bytes.
template <Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_code_offset(int token, int group, int code_bytes_per_row) {
    constexpr int kBlockTokens = kNvfp4ScaleTileTokens<Layout>;
    const int token_tile       = token / kBlockTokens;
    return (static_cast<std::int64_t>(token_tile) * (code_bytes_per_row / 64) + group / 8) * (kBlockTokens * 64) +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * 64 + (group % 8) * 8;
}

template <class Geometry, int Threads, Nvfp4ScaleLayout Layout, bool Reciprocal = false>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor) {
    // A short kernel: it waits for the activation's producer (under CUDA Graph capture its launch
    // is a programmatic dependent) before reading it.
    pdl::enter();
    static_assert(Threads == 128 || Threads == 256 || Threads == 512);
    static_assert(Layout == Nvfp4ScaleLayout::RowMajor ||
                  (Geometry::kInputRows / 16) % kNvfp4ScaleTileGroups == 0);
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int tasks = tokens * kGroupsPerRow;
    if (task >= tasks) {
        // The tiled plane is addressed in whole tiles, so the launch covers the padding of the last
        // one. A padded token owns no input and no code byte, only the scale the consumer's tile
        // will read; zero it so it is defined rather than whatever the arena last held.
        // written_tokens is the extent the plane was allocated for and bounds this store; it equals
        // tokens for the row-major layout, which stops at the real count.
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens) {
                const int pad_group = task - pad_token * kGroupsPerRow;
                scales[nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group)] = 0;
                store_vec(codes + nvfp4_tiled_code_offset<Layout>(pad_token, pad_group, Geometry::kCodeBytesPerRow),
                          make_uint2(0U, 0U));
            }
        }
        return;
    }

    const int token                   = task / kGroupsPerRow;
    const int group                   = task - token * kGroupsPerRow;
    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16<Reciprocal>(
        input + static_cast<std::int64_t>(token) * Geometry::kInputRows + group * 16,
        input_scale_divisor);
    std::int64_t code_offset = static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        code_offset = nvfp4_tiled_code_offset<Layout>(token, group, Geometry::kCodeBytesPerRow);
    }
    store_vec(codes + code_offset, make_uint2(quantized.codes_lo, quantized.codes_hi));
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scales[nvfp4_tiled_scale_offset<Geometry, Layout>(token, group)] = quantized.scale;
    } else {
        scales[static_cast<std::int64_t>(token) * kGroupsPerRow + group] = quantized.scale;
    }
}

// The A4 residual profile's planes (quantize_nvfp4_terms_k16), each laid out like the A4 plane: codes and scales
// row-major or tiled (the TMA route, padding zeroed as for one plane).
template <class Geometry, int Threads, int Terms,
          Nvfp4ScaleLayout Layout = Nvfp4ScaleLayout::RowMajor>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_residual_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor, std::int64_t code_plane, std::int64_t scale_plane) {
    pdl::enter();
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (task >= tokens * kGroupsPerRow) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens) {
                const int pad_group = task - pad_token * kGroupsPerRow;
#pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    scales[term * scale_plane +
                           nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group)] = 0;
                    store_vec(codes + term * code_plane +
                                  nvfp4_tiled_code_offset<Layout>(pad_token, pad_group, Geometry::kCodeBytesPerRow),
                              make_uint2(0U, 0U));
                }
            }
        }
        return;
    }
    const int token = task / kGroupsPerRow;
    const int group = task - token * kGroupsPerRow;
    Nvfp4QuantizedK16 terms[Terms];
    quantize_nvfp4_terms_k16<Terms>(
        input + static_cast<std::int64_t>(token) * Geometry::kInputRows + group * 16,
        input_scale_divisor, terms);
    std::int64_t code_offset  = static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + group;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        code_offset  = nvfp4_tiled_code_offset<Layout>(token, group, Geometry::kCodeBytesPerRow);
        scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
    }
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        store_vec(codes + term * code_plane + code_offset,
                  make_uint2(terms[term].codes_lo, terms[term].codes_hi));
        scales[term * scale_plane + scale_offset] = terms[term].scale;
    }
}

} // namespace infernix::ops::detail
