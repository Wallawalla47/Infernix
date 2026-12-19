#include "models/mistral5/execution/block.h"

#include "core/layout.h"

#include <stdexcept>

namespace infernix::models::mistral5 {

BlockReads block_reads(const WideBlock& block, Tensor main, Tensor shortcut) {
    if (block.shortcut.has_value() != (shortcut.data != nullptr)) {
        throw std::invalid_argument("Mistral 5 shortcut read buffer mismatch");
    }
    BlockReads reads{block.attention.read.into(main), std::nullopt};
    if (block.shortcut) { reads.shortcut = block.shortcut->into(shortcut); }
    return reads;
}

void expand_streams(const Tensor& embeddings, Tensor& streams, const BlockReads& first, cudaStream_t stream,
                    bool lossless) {
    const auto expand = lossless ? ops::lossless_wide_residual_expand : ops::wide_residual_expand;
    expand(embeddings, streams, first.main, first.shortcut ? &*first.shortcut : nullptr, stream);
}

std::size_t finish_block_workspace_bytes(const FfnOperands* ffn, int max_columns) {
    if (!ffn) { return 0; }
    WorkspaceLayoutBuilder plan;
    (void)plan.alloc(DType::BF16, {3072, max_columns});
    (void)plan.alloc(DType::BF16, {3072, max_columns});
    (void)plan.alloc_bytes(ffn_workspace_bytes(*ffn, max_columns));
    return plan.peak_bytes();
}

void finish_block(const WideBlock& block, const FfnOperands* branch, Tensor& streams,
                  const Tensor& mixer, const Tensor* routed, const BlockReads& next,
                  WorkspaceArena& work, cudaStream_t stream, const CudaCompletionEvent* ready, bool lossless,
                  ops::DirectionCut attention_cut, ops::DirectionCut ffn_cut) {
    if (block.ffn.has_value() != (branch != nullptr) || block.shortcut.has_value() != (routed != nullptr) ||
        (routed && !branch) || bool(routed) != bool(ready)) {
        throw std::invalid_argument("Mistral 5 residual branch mismatch");
    }
    const auto* second = next.shortcut ? &*next.shortcut : nullptr;
    if (lossless && (attention_cut.active() || ffn_cut.active())) {
        throw std::invalid_argument("Mistral 5 direction cut requires native execution");
    }
    const auto boundary = [&](const WideConnection& connection, const Tensor& update, const Tensor* extra,
                              const ops::WideResidualRead& first, const ops::WideResidualRead* another,
                              const ops::DirectionCut& cut) {
        if (cut.active()) {
            ops::wide_residual_cut_boundary(streams, connection.write, update, extra, first, another, cut, stream);
        } else {
            const auto write = lossless ? ops::lossless_wide_residual_boundary : ops::wide_residual_boundary;
            write(streams, connection.write, update, extra, first, another, stream);
        }
    };
    if (!branch) {
        boundary(block.attention, mixer, nullptr, next.main, second, attention_cut);
        return;
    }
    auto frame = work.scope();
    Tensor x = work.alloc(DType::BF16, {3072, mixer.ne[1]});
    Tensor update = work.alloc(DType::BF16, {3072, mixer.ne[1]});
    boundary(block.attention, mixer, nullptr, block.ffn->read.into(x), nullptr, attention_cut);
    ffn(*branch, x, update, work, stream);
    if (ready) { ready->wait(stream); }
    boundary(*block.ffn, routed ? *routed : update, routed ? &update : nullptr, next.main, second, ffn_cut);
}

} // namespace infernix::models::mistral5
