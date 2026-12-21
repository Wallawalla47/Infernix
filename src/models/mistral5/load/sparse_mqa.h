#pragma once

#include "models/mistral5/execution/sparse_mqa.h"
#include "models/mistral5/load/projection.h"

#include <optional>

namespace infernix::models::mistral5 {

// Logical declarations can be collected for all blocks before either
// backing allocation. A null block index names the MTP component.
struct SparseMqaBinding {
    artifact::ObjectHandle qkv, output, index_query, key;
    std::optional<artifact::ObjectHandle> weights;
    artifact::ParameterReference query_norm, query_bias, key_norm, key_bias;
};

[[nodiscard]] SparseMqaBinding bind_sparse_mqa(artifact::Binder& binder, LoadMatrixPlan& plan,
                                                std::optional<std::uint32_t> block, WeightSet set,
                                                bool mxfp8_inputs = false);

[[nodiscard]] SparseMqaOperands sparse_mqa_operands(const SparseMqaBinding& binding,
                                                    const artifact::MaterializedArtifact& backing,
                                                    const LoadedMatrices& converted);

} // namespace infernix::models::mistral5
