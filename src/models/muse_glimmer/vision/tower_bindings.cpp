#include "models/muse_glimmer/vision/tower_bindings.h"

#include "artifact/schema.h"

#include <string>
#include <utility>

namespace infernix::models::muse_glimmer::vision {
namespace {

artifact::ParameterReference whole_parent(const artifact::Directory& directory,
    const artifact::ParameterReference& first, const artifact::ParameterReference& middle,
    const artifact::ParameterReference& last, std::string name) {
    const auto parent = first.binding.parts.at(0).object;
    const auto& a = first.binding.parts.at(0);
    const auto& b = middle.binding.parts.at(0);
    const auto& c = last.binding.parts.at(0);
    const auto& tensor = directory.tensor(parent);
    const auto count = weight_element_count(tensor.shape);
    if (a.object != b.object || a.object != c.object || a.begin != 0 || a.end != b.begin ||
            b.end != c.begin || c.end != count) {
        throw artifact::ArtifactError("Muse QKV aliases do not cover one full packed parent");
    }
    return {std::move(name), tensor.shape, {true, {{parent, 0, count}}, count}, artifact::Residency::Device};
}

WeightView host_view(const artifact::ParameterReference& ref, const HostParent& parent) {
    if (!parent) { throw artifact::ArtifactError("Muse vision CPU binding requires a host-parent resolver"); }
    WeightView out{.shape = ref.shape};
    out.parts.reserve(ref.binding.parts.size());
    for (const auto& part : ref.binding.parts) {
        const auto& from = parent(part.object);
        if (!from.data || part.end > from.geometry.elements) {
            throw artifact::ArtifactError(ref.name + ": missing or invalid host storage");
        }
        out.parts.push_back({&from, part.begin, part.end});
    }
    return out;
}

HostAffine host_affine(const Affine& a, const HostParent& parent) {
    return {host_view(a.weight, parent), host_view(a.bias, parent)};
}

} // namespace

TowerBindings prepare_tower_bindings(const artifact::Directory& directory) {
    TowerBindings out{.parameters = inspect_parameters(directory)};
    for (std::size_t i = 0; i < out.qkv.size(); ++i) {
        const auto& p = out.parameters.layers[i];
        const auto prefix = "vision/layers/" + std::to_string(i) + "/attention/qkv/";
        out.qkv[i] = {
            whole_parent(directory, p.query.weight, p.key.weight, p.value.weight, prefix + "weight"),
            whole_parent(directory, p.query.bias, p.key.bias, p.value.bias, prefix + "bias"),
        };
    }
    return out;
}

TowerBindings request_tower_device(artifact::Binder& binder, artifact::Residency residency) {
    auto out = prepare_tower_bindings(binder.reader().directory());
    const auto request = [&](artifact::ParameterReference& p) {
        p.residency = residency;
        (void)binder.binding(p.name, p.binding, p.shape, residency);
    };
    const auto affine = [&](Affine& a) { request(a.weight); request(a.bias); };
    auto& p           = out.parameters;
    request(p.patch_embedding);
    request(p.position_embedding);
    request(p.adapter_fc1);
    request(p.adapter_fc2);
    request(p.projection);
    affine(p.pre_norm);
    affine(p.post_norm);
    for (std::size_t i = 0; i < out.qkv.size(); ++i) {
        request(out.qkv[i].matrix);
        request(out.qkv[i].bias);
        auto& l = p.layers[i];
        affine(l.attention_output);
        affine(l.fc1);
        affine(l.fc2);
        affine(l.norm1);
        affine(l.norm2);
    }
    (void)binder.resource("vision", "processor_config.json");
    return out;
}

HostPatchEmbed bind_host_embed(const TowerBindings& tower, const HostParent& parent) {
    const auto& p = tower.parameters;
    return {{host_view(p.patch_embedding, parent), {}}, host_view(p.position_embedding, parent),
            host_affine(p.pre_norm, parent)};
}

HostVisionLayer bind_host_layer(const TowerBindings& tower, std::size_t i, const HostParent& parent) {
    const auto& p = tower.parameters.layers.at(i);
    const auto& qkv = tower.qkv.at(i);
    return {{host_view(qkv.matrix, parent), host_view(qkv.bias, parent)},
            host_affine(p.attention_output, parent), host_affine(p.fc1, parent), host_affine(p.fc2, parent),
            host_affine(p.norm1, parent), host_affine(p.norm2, parent)};
}

HostVisionProjector bind_host_projector(const TowerBindings& tower, const HostParent& parent) {
    const auto& p = tower.parameters;
    return {host_affine(p.post_norm, parent), {host_view(p.adapter_fc1, parent), {}},
            {host_view(p.adapter_fc2, parent), {}}, {host_view(p.projection, parent), {}}};
}

} // namespace infernix::models::muse_glimmer::vision
