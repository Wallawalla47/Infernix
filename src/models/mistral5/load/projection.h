#pragma once

#include "models/q8_weights.h"
#include "infernix/types.h"

#include <initializer_list>
#include <string>

namespace infernix::models::mistral5 {

using WeightSet = Mistral5Weights;
enum class ProjectionForm { Stored, Q8, Mxfp8, Mxfp8Reference, Draft };

struct Member {
    std::string name;
    std::uint64_t rows;
};

[[nodiscard]] artifact::ObjectHandle projection(artifact::Binder& binder, LoadMatrixPlan& plan,
                                                std::initializer_list<Member> group, std::uint64_t k,
                                                const std::string& input, ProjectionForm form);

[[nodiscard]] Weight projection_weight(artifact::ObjectHandle object, const artifact::MaterializedArtifact& backing,
                                       const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
