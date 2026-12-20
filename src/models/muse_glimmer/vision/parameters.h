#pragma once

#include "artifact/binder.h"

#include <array>
#include <cstddef>

namespace infernix::models::muse_glimmer::vision {

inline constexpr std::size_t kTowerLayers = 50;

struct Affine {
    artifact::ParameterReference weight;
    artifact::ParameterReference bias;
};

struct TowerLayer {
    bool full_attention = false;
    Affine query, key, value, attention_output, fc1, fc2, norm1, norm2;
};

struct Parameters {
    artifact::ParameterReference patch_embedding, position_embedding, adapter_fc1, adapter_fc2, projection;
    Affine pre_norm, post_norm;
    std::array<TowerLayer, kTowerLayers> layers;
    artifact::ObjectHandle processor_config;
};

// Checks the vision component of a text and vision artifact: its packed parents, aliases and Uses. Reads no payload.
[[nodiscard]] Parameters inspect_parameters(const artifact::Directory& directory);

} // namespace infernix::models::muse_glimmer::vision
