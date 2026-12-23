#pragma once

#include "models/q8_weights.h"
#include "infernix/types/choices.h"

#include <initializer_list>
#include <string>

namespace infernix::models::mistral5 {

using WeightSet = Mistral5Weights;
enum class ProjectionForm { Stored, Q8, Mxfp8A8, Draft };

struct Member {
    std::string name;
    std::uint64_t rows;
};

// The converted form of a trunk matrix the checkpoint scales. With
// 16-bit inputs Q8 G32 is about five times closer to the stored
// words than the checkpoint's own MXFP8 at nearly the same size.
[[nodiscard]] ProjectionForm scaled_form(bool mxfp8_inputs);

[[nodiscard]] artifact::ObjectHandle projection(artifact::Binder& binder, LoadMatrixPlan& plan,
                                                std::initializer_list<Member> group, std::uint64_t k,
                                                const std::string& input, ProjectionForm form);

[[nodiscard]] Weight projection_weight(artifact::ObjectHandle object, const artifact::MaterializedArtifact& backing,
                                       const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
