// Implements: include/infernix/ops/readout_logits.h
// Match: wrapper-validated contiguous tensors and valid vocabulary rows.
// Algorithm assumptions: tile CTAs (tile, column) then one merge CTA per column; the workspace holds the tile summaries.
#include "ops/launcher/readout_logits.h"

#include "core/device.h"
#include "ops/kernel/readout_logits.cuh"

namespace infernix::ops::detail {

void readout_logits_launch(const Tensor& logits, const Tensor& ids, const Tensor& counts, std::int32_t valid_rows,
                           Tensor& workspace, Tensor& records, cudaStream_t stream) {
    const auto columns = static_cast<unsigned int>(logits.ne[1]);
    const std::int32_t tiles = readout_tiles(valid_rows);
    auto* summaries          = static_cast<ReadoutTile*>(workspace.data);
    const auto* counts_data  = static_cast<const std::int32_t*>(counts.data);
    readout_tile_kernel<kReadoutBlock><<<dim3(static_cast<unsigned int>(tiles), columns), kReadoutBlock, 0, stream>>>(
        static_cast<const float*>(logits.data), counts_data, valid_rows, logits.ne[0], summaries, tiles);
    CUDA_CHECK(cudaGetLastError());
    readout_merge_kernel<kReadoutBlock><<<columns, kReadoutBlock, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<const std::int32_t*>(ids.data), counts_data, valid_rows,
        logits.ne[0], summaries, tiles, static_cast<float*>(records.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
