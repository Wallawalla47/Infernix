#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/// The 8-bit samples of one still-image Vision patch: 3 channels x 16 rows x 16 columns.
inline constexpr std::int32_t kStillPatchSamples = 3 * 16 * 16;

/**
 * Op: vision_expand_still_patches
 *
 * Expands P still-image patches from their 8-bit samples into the Vision patch projection's BF16 input (candidates
 * RX-87: a still's two temporal planes are one image, so the frontend keeps and uploads one byte per sample instead
 * of two BF16 words). `samples` (device, 4-byte aligned) holds P x kStillPatchSamples bytes, patch-major, each
 * patch's channels in order with their 16 x 16 rows row-major; `out` is contiguous BF16 [1536, P], 8-byte aligned.
 * For patch p, channel c, temporal plane t in {0, 1}, row y and column x,
 *
 *   out[c * 512 + t * 256 + y * 16 + x, p] = bf16_rne(v / 127.5 - 1),  v = samples[p * 768 + c * 256 + y * 16 + x],
 *
 * with the division and the subtraction each a correctly rounded FP32 operation: the frontend's normalization table,
 * so a still expands bit for bit to the words the frontend wrote before. Exact; `samples` does not overlap `out`. No
 * workspace.
 */
void vision_expand_still_patches(const std::uint8_t* samples, Tensor& out, cudaStream_t stream);

// Pixtral. One normalized, finite planar FP32 image [28*C,28*R,3]
// for 1..55 merged rows R and columns C. Store BF16 [640,4*R*C] in
// raw patch raster order. Features are [channel][14][14] rounded
// once, ties to even, then 52 positive zeros. I32 [2,4*R*C] gives
// each raw patch's (row, column) within this image. Contiguous
// disjoint tensors, 8-byte aligned image and positions, 4-byte
// aligned patch rows. No scratch.
void pixtral_patches(const Tensor& image, Tensor& patches, Tensor& positions, cudaStream_t stream);

// BF16 [2048,N], N in [1,12100]. Normalize each patch in FP32,
// round to BF16, then apply the BF16 [2048] gain and round again.
// Contiguous, 4-byte aligned, disjoint output. No scratch.
void pixtral_rmsnorm(const Tensor& x, const Tensor& gain, float eps, Tensor& out, cudaStream_t stream);

// BF16 [2048,2*C,2*R] after the pre-projector norm. Unfold 2x2
// neighborhoods into BF16 [8192,C,R] in raster order, feature
// 4*d + 2*y + x holding channel d at local offset (y,x). Preserve
// every bit. Contiguous disjoint tensors, input aligned to 4 bytes,
// output to 16. Same grid limits as pixtral_patches. No scratch.
void pixtral_merge(const Tensor& features, Tensor& cells, cudaStream_t stream);

} // namespace infernix::ops
