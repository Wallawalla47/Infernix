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

} // namespace infernix::ops
