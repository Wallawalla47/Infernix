#pragma once

#include "models/dflash2/backbone.h"
#include "models/mistral5/config.h"
#include "models/mistral5/load/mtp.h"
#include "models/mistral5/load/projection.h"

#include <vector>

namespace infernix::models::mistral5 {

// The bundled DFlash2 drafter (component "dflash2", docs/maintainer/
// dflash.md): five layers over the trunk's readouts, drafting a block of
// masks in one pass. The last layer is unrotated and sees its own, wider
// window. tools/convert/mistral5.py dflash2_config writes this config.
struct BlockDraftConfig {
    dflash2::Geometry geometry;
    std::vector<std::uint32_t> windows; // a layer's context ring, in tokens
    std::vector<bool> rotated;
    std::vector<int> taps; // the trunk blocks whose readouts it reads, ascending
    int block = 0;         // the anchor and its masks
    int rank = 0, candidates = 0;

    [[nodiscard]] int features() const noexcept { return static_cast<int>(taps.size()) * geometry.hidden; }
    // The ring a layer needs in a context of this many tokens.
    [[nodiscard]] std::uint32_t ring(std::size_t layer, int context) const;
};

[[nodiscard]] BlockDraftConfig parse_block_draft(const nlohmann::json& component, const TextConfig& text);

struct BlockDraftBinding {
    struct Layer {
        artifact::ParameterReference input_norm, post_attention_norm, query_norm, key_norm, attention_base, mlp_base;
        artifact::ObjectHandle qkv, output, gate_up, down, attention_projection, mlp_projection;
    };
    BlockDraftConfig config;
    artifact::ObjectHandle features, selector;
    artifact::ParameterReference context_norm, final_norm, predecessor, successor;
    std::vector<Layer> layers;
    std::optional<ProposalBinding> proposal;
};

struct BlockDraft {
    BlockDraftConfig config;
    dflash2::Operands operands;
    std::optional<IndexedHead> proposal;
};

[[nodiscard]] BlockDraftBinding bind_block_draft(artifact::Binder& binder, LoadMatrixPlan& plan, const TextConfig& text,
                                                 bool indexed, bool screen);
[[nodiscard]] BlockDraft block_draft_operands(const BlockDraftBinding& b, const artifact::MaterializedArtifact& backing,
                                              const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
