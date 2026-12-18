#pragma once

#include "models/mistral5/execution/gdp.h"
#include "models/mistral5/load/projection.h"

namespace infernix::models::mistral5 {

// Small derived operands are packed together at binding, then uploaded
// as one contiguous array for the whole trunk. No persistent source copies.
struct alignas(256) GdpConstants {
    std::uint16_t taps[4][16896];
    float a_log[24], dt_bias[24];
    std::uint16_t norm[1536];
};

struct GdpBinding {
    artifact::ObjectHandle input, gates, output;
    float eps;
};

[[nodiscard]] GdpBinding bind_gdp(artifact::Binder& binder, LoadMatrixPlan& plan, std::uint32_t block,
                                  WeightSet set, float eps, GdpConstants& constants);

[[nodiscard]] GdpOperands gdp_operands(const GdpBinding& binding, const artifact::MaterializedArtifact& backing,
                                       const LoadedMatrices& converted, GdpConstants* device_constants);

} // namespace infernix::models::mistral5
