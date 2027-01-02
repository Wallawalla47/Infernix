#pragma once

#include "models/muse_glimmer/vision/media_tokens.h"

#include <cstdint>
#include <span>
#include <vector>

#include <cuda_runtime_api.h>

namespace infernix::models::muse_glimmer::vision {

struct CudaMediaScatterRow {
    std::uint32_t token_position;
    std::uint32_t flat_projector_row;
};

struct CudaMediaScatter {
    std::vector<CudaMediaScatterRow> rows;
    std::uint32_t prompt_rows = 0;
    std::uint32_t projector_rows = 0;
};

// The tower emits one compact buffer per ordered item, concatenated by the caller
// before upload or launch. This makes a bounded device table, not a new media route.
[[nodiscard]] CudaMediaScatter make_cuda_media_scatter(const AssociatedMediaPrompt& prompt,
    std::span<const std::uint32_t> counts);

// Writes each row of `projection` (BF16 [projected_rows, 6656], disjoint from `embeddings`) to its token's row of the
// chunk's [token_rows, 6656]; other rows are left unchanged. Same stream: absolute destination token positions are
// uploaded after the token gather, and flat source rows are already chunk-sliced.
void cuda_scatter_vision_prefill(const std::uint16_t* projection, const std::uint32_t* absolute_positions,
    std::uint16_t* embeddings, std::uint32_t projected_rows, std::uint32_t first_position,
    std::uint32_t token_rows, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::vision
