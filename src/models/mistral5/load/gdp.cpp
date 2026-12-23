#include "models/mistral5/load/gdp.h"

#include <bit>
#include <cstring>
#include <utility>

namespace infernix::models::mistral5 {

GdpBinding bind_gdp(artifact::Binder& binder, LoadMatrixPlan& plan, std::uint32_t block,
                     WeightSet set, float eps, GdpConstants& constants) {
    const std::string prefix = "text/blocks/" + std::to_string(block) + "/";
    const auto a = prefix + "gdp/", x = prefix + "mixer_input";
    const auto values = [&](const std::string& name, artifact::Shape shape) {
        const auto ref = binder.parameter(a + name, std::move(shape), artifact::Residency::Values, QType::BF16);
        return binder.values(ref.binding, QType::BF16);
    };
    // The checkpoint's per-channel taps have the tap index innermost.
    // The convolution consumes one row of all three projections per tap.
    const auto taps = [&](const char* name, int start, int rows) {
        const auto src = values(name, {static_cast<std::uint64_t>(rows), 4});
        for (int c = 0; c < rows; ++c) {
            for (int t = 0; t < 4; ++t) {
                std::memcpy(&constants.taps[t][start + c], src.data.data() + (4 * c + t) * 2, 2);
            }
        }
    };
    taps("query_conv", 0, 3072);
    taps("key_conv", 3072, 9216);
    taps("value_conv", 12288, 4608);
    const auto expand = [&](const char* name, float* dst) {
        const auto src = values(name, {24});
        for (int i = 0; i < 24; ++i) {
            std::uint16_t word;
            std::memcpy(&word, src.data.data() + i * 2, 2);
            dst[i] = std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
        }
    };
    expand("a_log", constants.a_log);
    expand("dt_bias", constants.dt_bias);
    std::memcpy(constants.norm, values("output_norm", {1536}).data.data(), sizeof(constants.norm));

    const auto mode = set == WeightSet::Dense8 ? ProjectionForm::Q8 : ProjectionForm::Stored;
    return {.input = projection(binder, plan, {{a + "query", 3072}, {a + "key", 9216},
                        {a + "value", 4608}, {a + "gate", 1536}}, 3072, x, mode),
            .gates = projection(binder, plan, {{a + "decay", 24}, {a + "beta", 72}}, 3072, x,
                                ProjectionForm::Stored),
            .output = projection(binder, plan, {{a + "output", 3072}}, 1536, a + "gated", mode),
            .eps = eps};
}

GdpOperands gdp_operands(const GdpBinding& b, const artifact::MaterializedArtifact& backing,
                         const LoadedMatrices& converted, GdpConstants* c) {
    if (!c) { throw std::invalid_argument("missing GDP constants"); }
    return {.input = projection_weight(b.input, backing, converted),
            .gates = projection_weight(b.gates, backing, converted),
            .output = projection_weight(b.output, backing, converted),
            .taps = Tensor(c->taps, DType::BF16, {16896, 4}),
            .a_log = Tensor(c->a_log, DType::FP32, {24}),
            .dt_bias = Tensor(c->dt_bias, DType::FP32, {24}),
            .norm = Tensor(c->norm, DType::BF16, {64, 24}),
            .eps = b.eps};
}

} // namespace infernix::models::mistral5
