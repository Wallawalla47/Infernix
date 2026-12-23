#pragma once

#include "artifact/binder.h"
#include "models/muse_glimmer/config.h"

#include <array>

namespace infernix::models::muse_glimmer {

struct TextLayerParameters {
    artifact::ParameterReference attention_norm;
    artifact::ParameterReference post_attention_norm;
    artifact::ParameterReference mlp_norm;
    artifact::ParameterReference post_mlp_norm;
    artifact::ParameterReference query;
    artifact::ParameterReference key;
    artifact::ParameterReference value;
    artifact::ParameterReference attention_gate;
    artifact::ParameterReference attention_output;
    artifact::ParameterReference mlp_gate;
    artifact::ParameterReference mlp_up;
    artifact::ParameterReference mlp_down;
};

struct TextResources {
    artifact::ObjectHandle tokenizer;
    artifact::ObjectHandle tokenizer_config;
    artifact::ObjectHandle chat_template;
    artifact::ObjectHandle generation_config;
};

struct TextParameters {
    artifact::ParameterReference token_embedding;
    artifact::ParameterReference final_norm;
    artifact::ParameterReference output_head;
    std::array<TextLayerParameters, kTargetLayers> layers;
    TextResources resources;
};

struct MlpCalibration {
    float gate_up = 0;
    float down = 0;
};

struct TextBindings {
    TextConfig config;
    TextParameters parameters;
    std::array<MlpCalibration, kTargetLayers> mlp_calibration{}; // of an NVFP4 text
};

// Checks the entire v1 parameter directory of a text in `precision` and returns cold logical views.
// File payloads, resource content, and architecture config are not read here.
[[nodiscard]] TextParameters inspect_text_parameters(const artifact::Directory& directory, WeightPrecision precision);

// Validates config and parameters, then collects the weights' demands. Of the payload it reads only an NVFP4 text's
// calibrated FP32 activation scale words; weights stay in their declared packed storage. No recalibration, reciprocal
// substitution, or low-precision route fallback. `embedding`: Device, or HostPinned for an embedding whose rows the device
// reads from RAM.
[[nodiscard]] TextBindings bind_text(artifact::Binder& binder, artifact::Residency embedding = artifact::Residency::Device);

} // namespace infernix::models::muse_glimmer
