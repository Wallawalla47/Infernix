#include "models/ablate/binding.h"

#include <cstddef>
#include <cstdio>
#include <string>

namespace infernix::models {
namespace {

// "8-47" for a contiguous run of the layers `pick` holds, "8-20, 30" otherwise; empty when it holds none.
template <class Pick> std::string layer_ranges(const std::uint32_t n_layers, const Pick& pick) {
    std::string out;
    std::uint32_t l = 0;
    while (l < n_layers) {
        if (!pick(l)) {
            ++l;
            continue;
        }
        const std::uint32_t first = l;
        while (l < n_layers && pick(l)) { ++l; }
        if (!out.empty()) { out += ", "; }
        out += std::to_string(first);
        if (l - 1 != first) { out += "-" + std::to_string(l - 1); }
    }
    return out;
}

// "16 layers (8-23)", "16 layers (8-23; per pass on 8-17)" or "0 layers (none)".
std::string lane_summary(const artifact::AblateSidecar& sidecar, const artifact::AblateSidecar::Lane lane) {
    const std::string cut = layer_ranges(sidecar.n_layers, [&](std::uint32_t l) { return sidecar.lane_cut(l, lane); });
    const std::string per_pass =
        layer_ranges(sidecar.n_layers, [&](std::uint32_t l) { return sidecar.per_pass(l, lane); });
    return std::to_string(sidecar.layers_cut(lane)) + " layers (" + (cut.empty() ? "none" : cut) +
           (per_pass.empty() ? "" : "; per pass on " + per_pass) + ")";
}

} // namespace

AblateSidecarBinding bind_ablate(const std::filesystem::path& path, std::uint32_t layers, std::uint32_t hidden_size,
                                 const std::span<const std::uint32_t> layer_passes) {
    return AblateSidecarBinding{.path    = path,
                                .sidecar = artifact::AblateSidecar::load(path, layers, hidden_size, layer_passes)};
}
AblateSidecarBinding bind_gate(const std::filesystem::path& path, std::uint32_t layers, std::uint32_t hidden_size) {
    using Sidecar = artifact::AblateSidecar;
    return {.path = path, .sidecar = Sidecar::load(path, layers, hidden_size, {}, Sidecar::Use::GateOnly)};
}
std::string AblateSidecarBinding::describe() const {
    if (gate_only()) { return "refusal gate for dynamic LoRA"; }
    using Lane = artifact::AblateSidecar::Lane;
    std::string line;
    if (sidecar.lane_directions()) {
        line = "per-lane directions";
    } else if (sidecar.per_layer_direction) {
        line = "a per-layer direction";
    } else {
        line = "one shared direction";
    }
    line += ", attn lane " + lane_summary(sidecar, Lane::Attn) + ", mlp lane " + lane_summary(sidecar, Lane::Mlp);
    if (!sidecar.generation.empty()) { line += "; " + sidecar.generation; }
    if (const auto& gate = sidecar.gate) {
        char tau[96];
        std::snprintf(tau, sizeof(tau), "thresholds %.6g (thinking off) / %.6g (on)", gate->threshold_off,
                      gate->threshold_on);
        const std::string layers = gate->layers.size() == 1
                                       ? "layer " + std::to_string(gate->layers.front())
                                       : "layers " + std::to_string(gate->layers.front()) + "-" +
                                             std::to_string(gate->layers.back()) + " (" +
                                             std::to_string(gate->layers.size()) + ")";
        line += "; gate: " + layers + ", " + tau + " (" + gate->calibration + ")";
    }
    return line;
}

std::string AblateSidecarBinding::artifact_mismatch(const artifact::ArtifactId& loaded) const {
    constexpr char kHex[] = "0123456789abcdef";
    std::string here;
    for (const std::byte byte : loaded) {
        here += kHex[std::to_integer<unsigned>(byte) >> 4U];
        here += kHex[std::to_integer<unsigned>(byte) & 15U];
    }
    if (sidecar.artifact_id.empty() || sidecar.artifact_id == here) { return {}; }
    if (gate_only()) {
        return "the LoRA gate was fitted on artifact " + sidecar.artifact_id +
               " and has not been qualified on this artifact (" + here + ")";
    }
    return "the ablation sidecar was fitted on artifact " + sidecar.artifact_id + ", not this one (" + here +
           "): it loads, as the geometry matches, but its cut was not measured on this artifact";
}

} // namespace infernix::models
