#pragma once

#include "models/mistral5/config.h"
#include "models/mistral5/execution/ffn.h"
#include "models/mistral5/load/projection.h"

namespace infernix::models::mistral5 {

struct FfnBinding {
    artifact::ObjectHandle up, down;
};

// A missing block names the drafter's shared expert.
[[nodiscard]] FfnBinding bind_ffn(artifact::Binder& binder, LoadMatrixPlan& plan,
                                  const std::optional<Block>& block, WeightSet set, float clamp,
                                  bool mxfp8_inputs = false);

[[nodiscard]] FfnOperands ffn_operands(const FfnBinding& b, const artifact::MaterializedArtifact& backing,
                                       const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
