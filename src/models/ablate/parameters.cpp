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
        ((!sidecar.d_host.empty() && sidecar.d_host.size() != static_cast<std::size_t>(sidecar.rows()) * sidecar.hidden_size) ||
        (sidecar.lane_directions() &&
         (sidecar.d_lane_host[0].size() != static_cast<std::size_t>(sidecar.per_layer_direction_lane[0] ? layers : 1U) * hidden_size ||
          sidecar.d_lane_host[1].size() != static_cast<std::size_t>(sidecar.per_layer_direction_lane[1] ? layers : 1U) * hidden_size)))) {
        throw std::logic_error("--ablate: the sidecar does not match the model it was bound to");
    }
    const std::vector<std::array<float, 2>> alphas = ablate_visit_alphas(sidecar, visits);
    AblateParameters out;
    if (!sidecar.lane_directions() && !sidecar.d_host.empty()) {
        out.direction = DeviceBuffer(sidecar.d_host.size() * sizeof(float));
        out.direction.copy_from_host(sidecar.d_host.data(), out.direction.bytes);
    }
    const float* lane_base[2] = {nullptr, nullptr};
    if (sidecar.lane_directions()) {
        for (const AblateParameters::Lane lane : {AblateParameters::Lane::Attn, AblateParameters::Lane::Mlp}) {
            const std::size_t li = static_cast<std::size_t>(lane);
            out.direction_lane[li] = DeviceBuffer(sidecar.d_lane_host[li].size() * sizeof(float));
            out.direction_lane[li].copy_from_host(sidecar.d_lane_host[li].data(), out.direction_lane[li].bytes);
            lane_base[li] = static_cast<const float*>(out.direction_lane[li].p);
        }
    }
    const auto* base = static_cast<const float*>(out.direction.p);
    out.cuts.resize(alphas.size());
    for (std::size_t v = 0; v < alphas.size(); ++v) {
        const std::uint32_t layer = visits.empty() ? static_cast<std::uint32_t>(v) : visits[v].layer;
        for (const AblateParameters::Lane lane : {AblateParameters::Lane::Attn, AblateParameters::Lane::Mlp}) {
            const float alpha = alphas[v][static_cast<std::size_t>(lane)];
            if (alpha != 0.0F) {
                const std::size_t li = static_cast<std::size_t>(lane);
                const float* row = sidecar.lane_directions() ? lane_base[li] + sidecar.d_row_offset(layer, lane)
                                                              : base + sidecar.d_row_offset(layer);
                out.cuts[v][li] = ops::DirectionCut{.direction = row, .alpha = alpha};
            }
        }
    }
    return out;
}

} // namespace infernix::models
