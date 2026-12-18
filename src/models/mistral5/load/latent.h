#pragma once

#include "models/mistral5/config.h"
#include "models/mistral5/execution/latent.h"
#include "models/mistral5/load/projection.h"

namespace infernix::models::mistral5 {

struct LatentBinding {
    artifact::ParameterReference router, down, norm, bias;
    artifact::ObjectHandle up;
    float scale;
};

[[nodiscard]] LatentBinding bind_latent(artifact::Binder& binder, LoadMatrixPlan& plan,
                                        std::optional<std::uint32_t> block, WeightSet set, const TextConfig& cfg,
                                        std::optional<bool> q8_up = {});

[[nodiscard]] LatentOperands latent_operands(const LatentBinding& binding,
                                             const artifact::MaterializedArtifact& backing,
                                             const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
