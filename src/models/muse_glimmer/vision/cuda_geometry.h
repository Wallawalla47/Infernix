#pragma once

#include "models/muse_glimmer/vision/tower_plan.h"

#include <cstdint>
#include <span>
#include <vector>

#include <cuda_runtime_api.h>

namespace infernix::models::muse_glimmer::vision {

inline constexpr std::uint32_t kCudaVisionHidden = 1536;
inline constexpr std::uint32_t kCudaVisionHeads = 16;
inline constexpr std::uint32_t kCudaVisionDim = 96;

struct CudaEmbedRow {
    std::uint32_t raster;
    std::uint32_t index[4];
    float coefficient[4];
};

[[nodiscard]] std::vector<CudaEmbedRow> make_cuda_embed_schedule(const TowerPlan& plan);

// BF16 of each patch byte's normalized value (media_preparation.h patch_value). `patch_bytes` (Layout::patch_bytes): a patch's two
// frames, or the one that stands for both.
void cuda_vision_cast_patches(const std::uint8_t* source, std::uint16_t* patches_bf16, std::uint32_t rows, std::uint32_t patch_bytes,
                              cudaStream_t stream);
void cuda_vision_embed_positions(const std::uint16_t* raster_projection, const std::uint16_t* table,
    const CudaEmbedRow* layout, std::uint16_t* window_projection, std::uint32_t rows, cudaStream_t stream);

struct CudaAttentionSchedule {
    std::vector<std::int32_t> bounds;        // [S + 1]: segment s is the execution-order rows [bounds[s], bounds[s + 1])
    std::vector<std::uint16_t> cos, sin;     // [rows, 48] BF16, shared across heads and Q/K
};

[[nodiscard]] CudaAttentionSchedule make_cuda_attention_schedule(const TowerPlan& plan, bool global);
// Its bounds alone: the rotations of the full and the window blocks are the same rows'.
[[nodiscard]] std::vector<std::int32_t> make_cuda_segments(const TowerPlan& plan, bool global);

struct CudaPoolTaps {
    std::uint32_t row[4];
    std::uint32_t count; // one for image, four for a 2x2 video average
};

struct CudaMergeSchedule {
    std::vector<CudaPoolTaps> taps; // [merged rows, 4] in channel-major subpixel parity order
    std::uint32_t source_rows = 0;
    std::uint32_t projected_rows = 0;
};

[[nodiscard]] CudaMergeSchedule make_cuda_merge_schedule(const TowerPlan& plan,
    std::span<const TowerGrid> media, std::span<const std::uint32_t> pooling);

// Rotates Q and K of the [rows, 3 * 1536] BF16 Q/K/V rows in place; V is untouched.
void cuda_vision_rotate(std::uint16_t* qkv, const std::uint16_t* cosine, const std::uint16_t* sine, std::uint32_t rows,
                        cudaStream_t stream);

// x <- GELU(x + bias), the erf form, over [rows, width] BF16: the sum stays FP32, so a value is rounded once.
void cuda_vision_bias_gelu(std::uint16_t* x, const std::uint16_t* bias, std::uint32_t rows, std::uint32_t width,
                           cudaStream_t stream);

// The input must already carry the row-wise post tower norm. Fold the inverse
// window permutation, optional video pooling, and 2x2 pixel shuffle in one launch.
void cuda_vision_merge(const std::uint16_t* input, const CudaPoolTaps* taps, std::uint16_t* merged,
    std::uint32_t source_rows, std::uint32_t projected_rows, cudaStream_t stream);

void cuda_perception_rms(std::uint16_t* output, std::uint32_t rows, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::vision
