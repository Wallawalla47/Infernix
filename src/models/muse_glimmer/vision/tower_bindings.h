#pragma once

#include "models/muse_glimmer/vision/parameters.h"
#include "models/muse_glimmer/vision/tower_forward.h"

#include <array>
#include <functional>

namespace infernix::models::muse_glimmer::vision {

struct FusedVisionQkv {
    artifact::ParameterReference matrix;
    artifact::ParameterReference bias;
};

struct TowerBindings {
    Parameters parameters;
    std::array<FusedVisionQkv, kTowerLayers> qkv;
};

// Owning cold records for the staged forward. Constructs whole QKV parents; existing native
// MXFP8 consumers refuse arbitrary physical row aliases.
[[nodiscard]] TowerBindings prepare_tower_bindings(const artifact::Directory& directory);

// Requirements only. The caller that owns its DeviceContext controls the eventual artifact
// materialization and memory tier; this function never enables or launches a GPU path.
// `residency`: Device, or HostPinned for a tower that streams its blocks (VisionTower).
[[nodiscard]] TowerBindings request_tower_device(artifact::Binder& binder,
                                                 artifact::Residency residency = artifact::Residency::Device);

using HostParent = std::function<const WeightParent&(artifact::ObjectHandle)>;
[[nodiscard]] HostPatchEmbed bind_host_embed(const TowerBindings& tower, const HostParent& parent);
[[nodiscard]] HostVisionLayer bind_host_layer(const TowerBindings& tower, std::size_t layer,
                                             const HostParent& parent);
[[nodiscard]] HostVisionProjector bind_host_projector(const TowerBindings& tower, const HostParent& parent);

} // namespace infernix::models::muse_glimmer::vision
