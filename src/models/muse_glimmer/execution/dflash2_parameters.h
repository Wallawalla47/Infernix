#pragma once

#include "artifact/binder.h"
#include "models/muse_glimmer/geometry.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace infernix::models::muse_glimmer {

inline constexpr std::uint32_t kDraftLayers = 5, kDraftKvHeads = 8;
inline constexpr std::uint32_t kDraftBlock = 16; // the anchor and fifteen masks
inline constexpr std::uint32_t kDraftMaskToken = 201818;
inline constexpr std::uint32_t kDraftSelectorTopK = 16, kDraftSelectorRank = 256;
inline constexpr std::uint32_t kDraftConvTaps = 2, kDraftConvGroup = 16;
inline constexpr std::array<std::uint32_t, kDraftLayers> kDraftTargetLayerOutputs{1, 13, 25, 37, 49};
inline constexpr std::uint32_t kDraftFeatureWidth = kDraftTargetLayerOutputs.size() * kTargetHiddenSize;
inline constexpr std::uint64_t kDraftFeatureRowBytes = 2ULL * kDraftFeatureWidth;
inline constexpr std::uint32_t kDraftQWidth = kTargetQueryHeads * kTargetHeadDim;
inline constexpr std::uint32_t kDraftKvWidth = kDraftKvHeads * kTargetHeadDim;
inline constexpr std::uint32_t kDraftQkvWidth = kDraftQWidth + 2 * kDraftKvWidth;

inline constexpr std::string_view kDraftSourceRevision = "29586efd3008f8df8f0c6fd573ec283e3cd85e43";
inline constexpr float kDraftNormEps = 1e-5F, kDraftRopeTheta = 500000.F;

struct DraftLayerParameters {
    artifact::ParameterReference input_norm, post_attention_norm, query_norm, key_norm;
    artifact::ParameterReference query_key_value, context_key, context_value, output, gate_up, down;
    artifact::ParameterReference attention_base, attention_projection, mlp_base, mlp_projection;
};

struct DraftParameters {
    artifact::ParameterReference feature_projection, context_norm, final_norm;
    artifact::ParameterReference selector_hidden, predecessor_codebook, successor_codebook;
    std::array<DraftLayerParameters, kDraftLayers> layers;
    // These object handles belong to target, not the companion. No duplication or residency fallback.
    artifact::ParameterReference target_embedding, target_head;
};

// The drafter's component, from an artifact of its own or from the target's (both directories are then the target's).
// Validates the paired directories and pins. No payload reads or device allocation; target lineage
// is a release assertion from conversion provenance, not a claim to have rehashed runtime payloads.
[[nodiscard]] DraftParameters inspect_dflash2(const artifact::Directory& companion, const artifact::Directory& target);
// `embedding`: where the target's embedding lies (bind_nvfp4_text).
[[nodiscard]] DraftParameters bind_dflash2(artifact::Binder& companion, artifact::Binder& target,
                                           artifact::Residency embedding = artifact::Residency::Device);

} // namespace infernix::models::muse_glimmer
