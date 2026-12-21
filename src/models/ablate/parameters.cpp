#include "models/ablate/parameters.h"

#include <stdexcept>

namespace infernix::models {

std::vector<std::array<float, 2>> ablate_visit_alphas(const artifact::AblateSidecar& sidecar,
                                                      const std::span<const AblateVisit> visits) {
    using Lane = artifact::AblateSidecar::Lane;
    std::vector<AblateVisit> once;
    if (visits.empty()) {
        for (std::uint32_t layer = 0; layer < sidecar.n_layers; ++layer) { once.push_back({.layer = layer, .pass = 0}); }
    }
    const std::span<const AblateVisit> order = visits.empty() ? std::span<const AblateVisit>(once) : visits;
    std::vector<std::array<float, 2>> out(order.size(), {0.0F, 0.0F});
    for (std::size_t v = 0; v < order.size(); ++v) {
        const AblateVisit visit = order[v];
        if (visit.layer >= sidecar.n_layers || visit.pass >= sidecar.passes[visit.layer]) {
            throw std::logic_error("--ablate: a visit outside the sidecar's layers and passes");
        }
        for (const Lane lane : {Lane::Attn, Lane::Mlp}) {
            out[v][static_cast<std::size_t>(lane)] = sidecar.alpha_for(visit.layer, lane, visit.pass);
        }
    }
    return out;
}

std::optional<AblateParameters> prepare_ablate(const AblateSidecarBinding* binding, std::uint32_t layers,
                                               std::uint32_t hidden_size, const std::span<const AblateVisit> visits) {
    if (!binding || binding->gate_only()) { return std::nullopt; }
    const artifact::AblateSidecar& sidecar = binding->sidecar;
    if (sidecar.n_layers != layers || sidecar.hidden_size != hidden_size ||
        sidecar.d_host.size() != static_cast<std::size_t>(sidecar.rows()) * sidecar.hidden_size) {
        throw std::logic_error("--ablate: the sidecar does not match the model it was bound to");
    }
    const std::vector<std::array<float, 2>> alphas = ablate_visit_alphas(sidecar, visits);
    AblateParameters out;
    out.direction = DeviceBuffer(sidecar.d_host.size() * sizeof(float));
    out.direction.copy_from_host(sidecar.d_host.data(), out.direction.bytes);
    const auto* base = static_cast<const float*>(out.direction.p);
    out.cuts.resize(alphas.size());
    for (std::size_t v = 0; v < alphas.size(); ++v) {
        const std::uint32_t layer = visits.empty() ? static_cast<std::uint32_t>(v) : visits[v].layer;
        for (const AblateParameters::Lane lane : {AblateParameters::Lane::Attn, AblateParameters::Lane::Mlp}) {
            const float alpha = alphas[v][static_cast<std::size_t>(lane)];
            if (alpha != 0.0F) {
                out.cuts[v][static_cast<std::size_t>(lane)] =
                    ops::DirectionCut{.direction = base + sidecar.d_row_offset(layer), .alpha = alpha};
            }
        }
    }
    return out;
}

} // namespace infernix::models
