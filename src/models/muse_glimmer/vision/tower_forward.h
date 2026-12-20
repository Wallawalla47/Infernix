#pragma once

#include "core/weight_view.h"
#include "models/muse_glimmer/vision/tower_plan.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

// A mathematical reference over already-host-resident native packed parents. No device pointer
// may be dereferenced here. The same packed QKV parent can be dispatched as a single GPU GEMM
// when that route is qualified, rather than treating its MXFP8 row aliases as native matrices.
enum class MxActivation { A16Reference, DynamicE4M3 };

struct HostAffine {
    WeightView weight;
    WeightView bias;   // Empty for patch embedder and the two-stage projector.
};

struct HostVisionLayer {
    HostAffine qkv, attention_out, fc1, fc2;
    HostAffine norm1, norm2;
};

struct HostPatchEmbed {
    HostAffine patch;
    WeightView positions;
    HostAffine pre_norm;
};

struct HostVisionProjector {
    HostAffine post_norm, adapter_fc1, adapter_fc2, output;
};

[[nodiscard]] float read_weight_value(const WeightView& view, std::size_t row, std::size_t column = 0);
[[nodiscard]] std::vector<float> project_host(const HostAffine& weights, std::span<const float> input,
                                             MxActivation mx_activation);

// Patches are the decoded/normalized float32 rows. Output is BF16 values represented as
// floats, once in window order. Layers preserve that ordering.
[[nodiscard]] std::vector<float> embed_host(const HostPatchEmbed& params, const TowerPlan& plan,
                                          std::span<const float> patches);
void layer_host(const HostVisionLayer& params, const TowerPlan& plan, std::span<float> hidden,
                std::uint32_t heads, bool global, MxActivation mx_activation, float theta = 10000.0F);

[[nodiscard]] std::vector<float> project_media_host(const HostVisionProjector& params,
    const TowerPlan& plan, std::span<const TowerGrid> grids, std::span<const std::uint32_t> pool_per_media,
    std::span<const float> window_order, float perception_eps = 1e-5F);

} // namespace infernix::models::muse_glimmer::vision
