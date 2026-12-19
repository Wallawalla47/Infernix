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
};

struct DraftBinding {
    MtpBinding stem;
    LatentBinding latent;
    FfnBinding shared;
    artifact::ObjectHandle up, down;
    artifact::ParameterReference shortcut_norm, ffn_norm, final_norm;
    std::optional<ProposalBinding> proposal;
};

[[nodiscard]] DraftBinding bind_draft(artifact::Binder& binder, LoadMatrixPlan& plan, const TextConfig& cfg,
                                     bool indexed = false);
[[nodiscard]] DraftBlock draft_operands(const DraftBinding& b, const artifact::MaterializedArtifact& backing,
                                         const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
