#pragma once

#include "models/mistral5/execution/sparse_mqa.h"
#include "models/mistral5/execution/latent.h"
#include "models/mistral5/execution/ffn.h"
#include "core/weight_view.h"

#include <optional>
#include <variant>

namespace infernix::models::mistral5 {

struct ExpertStream; // execution/trunk.h

struct MtpOperands {
    Tensor embedding_norm, hidden_norm, attention_norm;
    Weight stem, kv, index_key;
    SparseMqaOperands attention;
};

// One pair per column: the *next* embedding and the preceding trunk
// hidden, already aligned by the caller across any chunk boundary.
// The stem output is also the residual of the full proposal block.
void mtp_stem(const MtpOperands& p, const Tensor& embedding, const Tensor& hidden,
              Tensor& residual, Tensor& normalized, WorkspaceArena& work, cudaStream_t stream);

[[nodiscard]] std::size_t mtp_history_workspace_bytes(const MtpOperands& p, int max_columns);

// Writes only the prospective historical rows. No query, selection,
// attention readout, expert, logits, or frontier publication.
void mtp_history(const MtpOperands& p, const Tensor& embedding, const Tensor& hidden,
                 SparseMqaCache& cache, const SparseMqaCall& call, WorkspaceArena& work, cudaStream_t stream);

struct IndexedHead {
    Weight weight;
    Tensor ids;
    std::optional<Weight> screen;
};

struct DraftRows {
    Weight up, down;
};

struct DraftBlock {
    MtpOperands stem;
    LatentOperands latent;
    FfnOperands shared;
    std::variant<DraftRows, ExpertBankPlanes> experts;
    Tensor shortcut_norm, ffn_norm, final_norm;
    std::optional<IndexedHead> proposal;
};

[[nodiscard]] std::size_t draft_workspace_bytes(const DraftBlock& p, int max_columns, int max_context);

// Complete draft rows, including both MoE branches. The pre-head BF16
// features feed the next step and the caller's selected proposal head.
// With `beside` its routed experts run on that stream, next to the attention and the shared FFN.
void draft_forward(const DraftBlock& p, const Tensor& embedding, const Tensor& hidden,
                   SparseMqaCache& cache, const SparseMqaCall& call, const std::uint16_t* relu2,
                   Tensor& output, WorkspaceArena& work, cudaStream_t stream, const ExpertStream* beside = nullptr);

} // namespace infernix::models::mistral5
