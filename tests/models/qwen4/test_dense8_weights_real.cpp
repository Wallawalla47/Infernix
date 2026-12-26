// --weights dense8 on the real artifacts (LoadOptions::dense8): the bit-exact Qwen4-35B-A3B NVFP4 artifact
// (INFERNIX_QWEN4_BF16_ARTIFACT, BF16 dense layers) loaded with it holds the codes and scales the Dense8 artifact
// (INFERNIX_QWEN4_ARTIFACT) stores, matrix for matrix and word for word; the attention input projections, which Dense8
// stores in BF16, are those BF16 words in the converter's 8-bit rounding, computed here from its definition; the weights
// Dense8 leaves in BF16 stay so; the plan's bytes are the load's; and the Dense8 artifact itself converts nothing. Both artifacts must come
// from one checkpoint (RadixArk's: NVIDIA's bit-exact artifact has a Dense8 one of its own). The experts are bound streamed, so only the dense
// weights are read (12 GiB of device memory for the three loads held at once). With INFERNIX_QWEN4_FP8_ARTIFACT also the FP8 artifact's plan, by
// its headers: the same matrices are converted and it selects the 8-bit dense kernels. Skips (77) without the first two.

#include "real_family.h"
#include "real_test_env.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "models/load_options.h"
#include "models/qwen4/load.h"
#include "models/qwen4/model.h"
#include "models/qwen4/program/fast_paths.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace infernix;
namespace q4 = models::qwen4;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

const char* artifact_path(const char* name) {
    const char* path = test::test_env(name);
    return path != nullptr && *path != '\0' && std::filesystem::exists(path) ? path : nullptr;
}

models::LoadOptions dense_only(bool dense8, bool pack) {
    models::LoadOptions load;
    load.stream_experts = true;
    load.pack_bf16      = pack;
    load.dense8         = dense8;
    return load;
}

struct Named {
    std::string name;
    q4::WeightId id;
};

// Dense8's classes and, apart, the attention input projections.
void classes(const q4::TextWeights& w, std::vector<Named>& stored, std::vector<Named>& inputs, std::vector<Named>& kept) {
    const auto mixer = [&](const std::string& name, const q4::HyperConnectionWeights& hc) {
        stored.push_back({name + "/down", hc.down});
        stored.push_back({name + "/up", hc.up});
        if (hc.inject.valid()) { stored.push_back({name + "/inject", hc.inject}); }
    };
    stored.push_back({"output_head", w.output_head});
    mixer("final_mixer", w.final_mixer);
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& layer   = w.layers[i];
        const std::string p = "layer " + std::to_string(i) + " ";
        mixer(p + "attn_hc", layer.attn_hc);
        mixer(p + "mlp_hc", layer.mlp_hc);
        if (const auto* g = std::get_if<q4::GdnWeights>(&layer.mixer)) {
            for (const auto& [name, id] : {Named{"gdn/query", g->query}, Named{"gdn/key", g->key}, Named{"gdn/value", g->value},
                                           Named{"gdn/z", g->z}, Named{"gdn/output", g->output}}) {
                stored.push_back({p + name, id});
            }
            kept.push_back({p + "gdn/a", g->a_projection});
        } else {
            const auto& a = std::get<q4::AttentionWeights>(layer.mixer);
            stored.push_back({p + "attention/output", a.output});
            for (const auto& [name, id] : {Named{"query", a.query}, Named{"gate", a.gate}, Named{"key", a.key},
                                           Named{"value", a.value}, Named{"index_query", a.index_query},
                                           Named{"index_key", a.index_key}}) {
                inputs.push_back({p + "attention/" + name, id});
            }
        }
        stored.push_back({p + "shared/gate", layer.moe.shared_gate});
        stored.push_back({p + "shared/up", layer.moe.shared_up});
        stored.push_back({p + "shared/down", layer.moe.shared_down});
        kept.push_back({p + "router", layer.moe.router});
        if (layer.ple) {
            stored.push_back({p + "ple/key", layer.ple->key_projection});
            stored.push_back({p + "ple/value", layer.ple->value_projection});
        }
    }
}

QType format_of(const q4::Model& model, q4::WeightId id) { return model.weight(id).view.parts.front().parent->geometry.format; }

struct Words {
    std::vector<std::uint8_t> codes;  // each part's rows, one after another
    std::vector<std::uint8_t> scales;
};

Words words_of(const q4::Model& model, q4::WeightId id) {
    Words out;
    const auto append = [](std::vector<std::uint8_t>& to, const std::byte* from, std::size_t bytes) {
        if (bytes == 0) { return; }
        const std::size_t at = to.size();
        to.resize(at + bytes);
        if (cudaMemcpy(to.data() + at, from, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("a weight's words could not be read from the device");
        }
    };
    for (const auto& part : model.weight(id).view.parts) {
        const WeightRowPlanes rows = weight_row_planes(part);
        append(out.codes, rows.codes, rows.row_count * rows.code_row_bytes);
        append(out.scales, rows.scales, rows.row_count * rows.scale_row_bytes);
    }
    return out;
}

// The converter's rounding (tools/convert/quantization/groupwise.py quantize_matrix at 8 bits, group 32) of BF16 rows.
Words converted(const std::vector<std::uint8_t>& bf16, std::size_t k) {
    const std::size_t n = bf16.size() / (2 * k), padded = (k + 127) / 128 * 128;
    Words out;
    out.codes.assign(n * padded, 0);
    out.scales.assign(n * padded / 16, 0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t g = 0; g < k / 32; ++g) {
            float x[32], largest = 0;
            for (std::size_t i = 0; i < 32; ++i) {
                std::uint16_t word = 0;
                std::memcpy(&word, bf16.data() + 2 * (row * k + 32 * g + i), 2);
                const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
                std::memcpy(&x[i], &bits, 4);
                largest = std::max(largest, std::fabs(x[i]));
            }
            const float raw      = static_cast<float>(static_cast<double>(largest) / 127.0);
            const __half rounded = __float2half_rn(raw);
            std::uint16_t scale  = 0;
            std::memcpy(&scale, &rounded, 2);
            if (scale == 0 && largest > 0) { scale = 1; }
            std::memcpy(out.scales.data() + 2 * (row * (padded / 32) + g), &scale, 2);
            __half s;
            std::memcpy(&s, &scale, 2);
            const float inverse = scale != 0 ? static_cast<float>(1.0 / static_cast<double>(__half2float(s))) : 0.0F;
            for (std::size_t i = 0; i < 32; ++i) {
                const float q = std::nearbyint(x[i] * inverse);
                out.codes[row * padded + 32 * g + i] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F)));
            }
        }
    }
    return out;
}

} // namespace

INFERNIX_REAL_TEST(dense8_weights) {
    const char* const dense8 = artifact_path("INFERNIX_QWEN4_ARTIFACT");
    const char* const bf16   = artifact_path("INFERNIX_QWEN4_BF16_ARTIFACT");
    if (dense8 == nullptr || bf16 == nullptr) {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT (Dense8) and INFERNIX_QWEN4_BF16_ARTIFACT (bit-exact) are needed\n");
        return 77;
    }
    try {
        DeviceContext device;
        const artifact::Reader stored_reader(dense8), source_reader(bf16);
        auto plan             = q4::plan_load(source_reader, dense_only(true, true));
        const auto conversion = plan.dense8_conversion();
        const auto planned    = plan.device_allocations();
        const auto selected   = plan.config().text.dense_format;
        const auto plain      = q4::plan_load(source_reader, dense_only(false, true));
        check(conversion && conversion->matrices > 0 && conversion->q8_head_parameters == 248320ULL * 2048 &&
                  !plain.dense8_conversion() && plan.device_bytes() < plain.device_bytes(),
              "the plan converts the dense layers and the head, and takes less device memory");
        check(!q4::plan_load(stored_reader, dense_only(true, true)).dense8_conversion(), "a Dense8 artifact has nothing to convert");
        check(selected == QType::Q8_G32_FP16 && plain.config().text.dense_format == QType::BF16,
              "the fast paths' configuration is the loaded format");

        const std::unique_ptr<q4::Model> model = q4::materialize_model(std::move(plan), device);
        const std::unique_ptr<q4::Model> dense = q4::materialize_model(q4::plan_load(stored_reader, dense_only(false, false)), device);
        const auto source = q4::materialize_model(q4::plan_load(source_reader, dense_only(false, false)), device);
        check(std::find(planned.begin(), planned.end(), model->dense8().storage.bytes) != planned.end() &&
                  conversion->encoded_bytes == model->dense8().storage.bytes,
              "the plan's converted bytes are the load's");

        std::vector<Named> stored, inputs, kept, their_stored, their_inputs, their_kept, from, from_inputs, from_kept;
        classes(model->weights(), stored, inputs, kept);
        classes(dense->weights(), their_stored, their_inputs, their_kept);
        classes(source->weights(), from, from_inputs, from_kept);
        check(stored.size() == their_stored.size() && inputs.size() == 60, "the same matrices in both artifacts");
        std::size_t equal = 0;
        for (std::size_t i = 0; i < std::min(stored.size(), their_stored.size()); ++i) {
            const bool q8 = format_of(*model, stored[i].id) == QType::Q8_G32_FP16 &&
                            format_of(*dense, their_stored[i].id) == QType::Q8_G32_FP16;
            check(q8, stored[i].name + ": 8 bits in both");
            if (!q8) { continue; }
            const Words ours = words_of(*model, stored[i].id), theirs = words_of(*dense, their_stored[i].id);
            const bool same = ours.codes == theirs.codes && ours.scales == theirs.scales && !ours.codes.empty();
            check(same, stored[i].name + ": the Dense8 artifact's codes and scales");
            equal += same ? 1 : 0;
        }
        std::printf("%zu of %zu matrices equal the Dense8 artifact's\n", equal, stored.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            check(format_of(*model, inputs[i].id) == QType::Q8_G32_FP16 && format_of(*source, from_inputs[i].id) == QType::BF16,
                  inputs[i].name + ": converted from BF16");
            const Words ours = words_of(*model, inputs[i].id);
            const Words want = converted(words_of(*source, from_inputs[i].id).codes, source->weight(from_inputs[i].id).view.shape.at(1));
            check(ours.codes == want.codes && ours.scales == want.scales, inputs[i].name + ": the converter's rounding");
        }
        for (const Named& weight : kept) {
            const QType format = format_of(*model, weight.id);
            check(format == QType::BF16 || format == QType::BF16_P12, weight.name + ": stays 16-bit");
        }

        if (const char* const fp8 = artifact_path("INFERNIX_QWEN4_FP8_ARTIFACT")) {
            const artifact::Reader reader(fp8);
            const auto fp8_plan      = q4::plan_load(reader, dense_only(true, true));
            const auto fp8_converted = fp8_plan.dense8_conversion();
            check(fp8_converted && fp8_converted->q8_projection_parameters == conversion->q8_projection_parameters &&
                      fp8_converted->q8_head_parameters == conversion->q8_head_parameters,
                  "the FP8 artifact converts the same parameters");
            const auto configuration = q4::fast_path_configuration(fp8_plan.config(), EngineOptions{});
            check(configuration.dense == q4::DenseKernels::Q8 && configuration.fp8_experts,
                  "the FP8 artifact runs the 8-bit dense kernels beside its FP8 experts");
        } else {
            std::printf("not checked: INFERNIX_QWEN4_FP8_ARTIFACT is not set\n");
        }
        if (failures == 0) { std::printf("PASS: --weights dense8 loads a Dense8 version of the artifact\n"); }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
