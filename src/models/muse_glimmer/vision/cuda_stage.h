#pragma once

#include "core/arena.h"
#include "models/muse_glimmer/vision/cuda_geometry.h"
#include "models/muse_glimmer/vision/packed_linear.h"
#include "models/muse_glimmer/vision/tower_bindings.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace infernix::models::muse_glimmer::vision {

struct CudaVisionNorm { const std::uint16_t* weight; const std::uint16_t* bias; };
struct CudaVisionAffine { Weight matrix; const std::uint16_t* bias; };

struct CudaTowerLayer {
    CudaVisionAffine qkv, attention_out, fc1, fc2;
    CudaVisionNorm norm1, norm2;
    bool global;
};

struct CudaTowerProjector {
    CudaVisionNorm post_norm;
    Weight fc1, fc2, output;
};

struct CudaTowerEmbedding {
    Weight patch, position;
    CudaVisionNorm pre_norm;
};

struct CudaTowerWeights {
    CudaTowerEmbedding embedding;
    std::array<CudaTowerLayer, kTowerLayers> layers;
    CudaTowerProjector projector;
};

struct CudaVisionGeometry {
    const CudaEmbedRow* embed_schedule;
    Tensor global, window; // I32 [S + 1]: the attention's segments over whole frame groups, and over 32 x 32 windows
    const std::uint16_t* cosine;
    const std::uint16_t* sine;
    const CudaPoolTaps* merge_schedule;
    std::uint32_t rows;
    std::uint32_t patch_bytes = 0; // of the source patches: Layout::patch_bytes
    std::uint32_t projected;
};

[[nodiscard]] CudaTowerWeights bind_cuda_tower(const TowerBindings& tower,
                                              const artifact::MaterializedArtifact& store);

[[nodiscard]] CudaTowerLayer bind_cuda_layer(const TowerBindings& tower, std::size_t i,
                                             const artifact::MaterializedArtifact& store);
[[nodiscard]] CudaTowerProjector bind_cuda_projector(const TowerBindings& tower,
                                                     const artifact::MaterializedArtifact& store);

struct CudaLayerScratchSize { std::size_t bf16_elements; std::size_t codec_bytes; };

[[nodiscard]] CudaLayerScratchSize cuda_layer_scratch_size(const CudaTowerLayer& layer,
    std::uint32_t rows, MxActivation mx);

// One encoder block over window-order rows. `tiles`: the packed attention's workspace (cuda_attention_workspace_bytes).
void cuda_tower_layer(const CudaTowerLayer& layer, std::uint16_t* residual, const CudaVisionGeometry& g, MxActivation mx,
    std::span<std::uint16_t> bf16_scratch, std::span<std::byte> codec_scratch, WorkspaceArena& tiles, cudaStream_t stream);
// For any item of up to `rows` patch rows: a segment holds one 2 x 2 cell or more.
[[nodiscard]] std::size_t cuda_attention_workspace_bytes(std::uint32_t rows);

// What cuda_tower_encode() needs for any item of up to `rows` patch rows.
[[nodiscard]] CudaLayerScratchSize cuda_tower_capacity(std::uint32_t rows, MxActivation mx);

[[nodiscard]] std::size_t cuda_projector_scratch_elements(std::uint32_t rows, std::uint32_t projected);
void cuda_tower_projector(const CudaTowerProjector& projector, const std::uint16_t* residual,
    const CudaPoolTaps* taps, std::uint16_t* output, std::uint32_t rows, std::uint32_t projected,
    std::span<std::uint16_t> scratch, cudaStream_t stream);

// The tower on caller-owned storage, from patch bytes to projected rows, in kTowerStages stages: the embedding, each block, the
// projector. A call enqueues stages [begin, end); between two calls `residual` and the geometry's arrays stay as they are, the
// scratch need not. `before`, if any, is called with a block's index before the block's work is enqueued, in order: a streamed
// tower's uploads.
inline constexpr std::size_t kTowerStages = kTowerLayers + 2;
[[nodiscard]] CudaLayerScratchSize cuda_tower_scratch_size(const CudaTowerWeights& weights,
    const CudaVisionGeometry& g, MxActivation mx);
void cuda_tower_encode(const CudaTowerWeights& weights, const CudaVisionGeometry& g, const std::uint8_t* source_patches,
    std::uint16_t* residual, std::uint16_t* output, MxActivation mx, std::span<std::uint16_t> bf16_scratch,
    std::span<std::byte> codec_scratch, WorkspaceArena& tiles, cudaStream_t stream,
    const std::function<void(std::size_t)>& before = {}, std::size_t begin = 0, std::size_t end = kTowerStages);

} // namespace infernix::models::muse_glimmer::vision
