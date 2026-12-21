#pragma once

#include "models/mistral5/execution/mtp.h"
#include "models/mistral5/load/sparse_mqa.h"
#include "models/mistral5/load/ffn.h"
#include "models/mistral5/load/latent.h"

namespace infernix::models::mistral5 {

// Metadata probe for automatic selection. bind_draft validates both complete banks.
[[nodiscard]] bool has_q2_draft(const artifact::Reader& reader);

struct MtpBinding {
    artifact::ParameterReference embedding_norm, hidden_norm, attention_norm;
    artifact::ObjectHandle stem;
    SparseMqaBinding attention;
};

[[nodiscard]] MtpBinding bind_mtp_attention(artifact::Binder& binder, LoadMatrixPlan& plan);

[[nodiscard]] MtpOperands mtp_operands(const MtpBinding& b, const artifact::MaterializedArtifact& backing,
                                        const LoadedMatrices& converted);

struct ProposalBinding {
    artifact::ParameterReference head, ids;
    int rows;
    std::optional<artifact::ParameterReference> screen;
};

// The --lm-head-draft rows for the drafter whose final hidden `input`
// names, with their screen when asked for and stored.
[[nodiscard]] ProposalBinding bind_proposal(artifact::Binder& binder, const TextConfig& cfg, const char* input, bool screen);
[[nodiscard]] IndexedHead indexed_head(const ProposalBinding& b, const artifact::MaterializedArtifact& backing);

struct DraftBinding {
    MtpBinding stem;
    LatentBinding latent;
    FfnBinding shared;
    // The MXFP4 bank stores both matrices in each expert record.
    // Other forms have one parent per direction.
    artifact::ObjectHandle up_or_bank;
    std::optional<artifact::ObjectHandle> down;
    artifact::ParameterReference shortcut_norm, ffn_norm, final_norm;
    std::optional<ProposalBinding> proposal;
};

[[nodiscard]] DraftBinding bind_draft(artifact::Binder& binder, LoadMatrixPlan& plan, const TextConfig& cfg,
                                     bool indexed = false, bool screen = false);
[[nodiscard]] DraftBlock draft_operands(const DraftBinding& b, const artifact::MaterializedArtifact& backing,
                                         const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
