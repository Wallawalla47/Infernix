#pragma once

#include "artifact/binder.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/mistral5/config.h"

#include <array>
#include <cstdint>

namespace infernix::models::mistral5 {

// One complete query/key/value and one gate/up parent per block.
// The layer staging code consumes these in this same order.
inline constexpr int kPixtralLayers = 30;
struct VisionLayerBinding {
    artifact::ObjectHandle attention_norm, qkv, output, ffn_norm, gate_up, down;
};

struct VisionBinding {
    VisionConfig config;
    bool offload = false;
    float projector_eps = 0;
    std::uint64_t bytes = 0;
    artifact::ObjectHandle patch, pre_norm;
    std::array<VisionLayerBinding, kPixtralLayers> layers;
    artifact::ObjectHandle merge_norm, merge, adapter_in, adapter_out;
};

struct VisionLayer {
    Tensor attention_norm;
    Weight qkv, output;
    Tensor ffn_norm;
    Weight gate_up, down;
};

// Addresses refer to the backing's host range for a staged tower or
// its device range for a resident one. The patch matrix has K=588.
// Its padded execution view is part of the image call's workspace.
struct VisionTower {
    VisionConfig config;
    bool offload = false;
    float projector_eps = 0;
    std::uint64_t bytes = 0;
    Weight patch;
    Tensor pre_norm;
    std::array<VisionLayer, kPixtralLayers> layers;
    Tensor merge_norm;
    Weight merge, adapter_in, adapter_out;
};

[[nodiscard]] VisionBinding bind_vision(artifact::Binder& binder, const TextConfig& text, bool offload);
[[nodiscard]] VisionTower load_vision(const VisionBinding& binding, const artifact::MaterializedArtifact& backing);

} // namespace infernix::models::mistral5
