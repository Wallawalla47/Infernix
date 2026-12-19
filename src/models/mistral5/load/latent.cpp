#include "models/mistral5/load/latent.h"

#include "artifact/views.h"

namespace infernix::models::mistral5 {

using artifact::Residency;

LatentBinding bind_latent(artifact::Binder& binder, LoadMatrixPlan& plan, std::optional<std::uint32_t> block,
                          WeightSet set, const TextConfig& cfg) {
    if (cfg.moe.experts != 512 || cfg.moe.top_k != 10 || cfg.moe.latent != 768 || cfg.norm_eps != 1e-5F ||
        cfg.hidden != 3072 || cfg.moe.intermediate != 4096) {
        throw artifact::ArtifactError("unsupported Mistral 5 latent geometry or epsilon");
    }
    const std::string a = block ? "text/blocks/" + std::to_string(*block) + "/moe/" : "mtp/moe/";
    const bool mixed = block && set == WeightSet::Default;
    const auto where = mixed ? Residency::Values : Residency::Device;
    LatentBinding b;
    b.router = binder.parameter(a + "router", {512, 3072}, where, QType::BF16);
    b.down = binder.parameter(a + "latent_down", {768, 3072}, where);
    const auto& router = binder.use(b.router.name, a + "input");
    const auto& down = binder.use(b.down.name, a + "input");
    if (!router.activation_policy || !down.activation_policy) {
        throw artifact::ArtifactError(a + "missing activation policy");
    }
    if (mixed) {
        const artifact::Use* suffix[] = {&down};
        plan.add(binder.reader(), suffix, artifact::LoadForm::Q8G32Canonical, &router);
    }
    b.bias = binder.parameter(a + "router_bias", {512}, Residency::Device, QType::FP32);
    b.norm = binder.parameter(a + "latent_norm", {768}, Residency::Device, QType::BF16);
    const auto mode = !block ? ProjectionForm::Draft : mixed ? ProjectionForm::Q8 : ProjectionForm::Stored;
    b.up = projection(binder, plan, {{a + "latent_up", 3072}}, 768, a + "combined", mode);
    b.scale = cfg.moe.routed_scale;
    return b;
}

LatentOperands latent_operands(const LatentBinding& b, const artifact::MaterializedArtifact& backing,
                               const LoadedMatrices& converted) {
    LatentOperands p;
    if (b.router.residency == Residency::Values) {
        const auto object = b.router.binding.parts.front().object;
        const auto& parent = converted.prefixes.at(object.index);
        p.router = native_weight({b.router.shape, {{&parent, 0, parent.geometry.elements}}});
        p.down = projection_weight(object, backing, converted);
    } else {
        p.router = native_weight(artifact::bind_view(b.router, backing));
        const auto down = artifact::bind_view(b.down, backing);
        p.down = native_weight(down, down.parts.front().parent->geometry.format == QType::NVFP4 ? 1.0F : 0.0F);
    }
    p.norm = weight_tensor(artifact::bind_view(b.norm, backing), {768});
    p.bias = weight_tensor(artifact::bind_view(b.bias, backing), {512});
    p.up = projection_weight(b.up, backing, converted);
    p.scale = b.scale;
    return p;
}

} // namespace infernix::models::mistral5
