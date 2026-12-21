#pragma once

#include "core/device.h"

#include "infernix/ops/direction_cut.h"
#include "models/mistral5/execution/ffn.h"
#include "models/mistral5/load/wide.h"

namespace infernix::models::mistral5 {

// A block's destination is either the next mixer's input and optional
// shortcut, or the last readout. All reads use the just-written streams.
struct BlockReads {
    ops::WideResidualRead main;
    std::optional<ops::WideResidualRead> shortcut;
};

[[nodiscard]] BlockReads block_reads(const WideBlock& block, Tensor main, Tensor shortcut = {});

void expand_streams(const Tensor& embeddings, Tensor& streams, const BlockReads& first, cudaStream_t stream,
                    bool lossless = false);

[[nodiscard]] std::size_t finish_block_workspace_bytes(const FfnOperands* ffn, int max_columns);

// Route a completed mixer update through its connection, optional FFN,
// and following read(s). The shared branch depends only on the mixer.
// Wait for the pre-mixer shortcut just before combining both branches.
// The next outputs may reuse earlier read buffers.
void finish_block(const WideBlock& block, const FfnOperands* ffn, Tensor& streams,
                  const Tensor& mixer, const Tensor* routed, const BlockReads& next,
                  WorkspaceArena& work, cudaStream_t stream, const CudaCompletionEvent* ready = nullptr,
                  bool lossless = false, ops::DirectionCut attention_cut = {}, ops::DirectionCut ffn_cut = {});

} // namespace infernix::models::mistral5
