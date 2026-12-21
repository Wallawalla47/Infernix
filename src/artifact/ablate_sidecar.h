#pragma once

// Ablation sidecar (`--ablate`, docs/ablate.md): one write direction d plus a per-layer, per-lane alpha table, read
// from one safetensors file. A model that takes it cuts, at each hooked lane of layer L and per token column:
//     y -= alpha * dot(d, y_col) * d
// Two lanes are cut independently: `attn` is the attention (mixer) output before it is added to the residual, `mlp`
// the MLP output before it is added.
//
// This is the format reader and its validation, host only. A model binds a sidecar to its own geometry and owns the
// device copy (models/ablate/binding.h and parameters.h).
//
// FORMAT "ablate-direction-v3": a safetensors file whose __metadata__ holds exactly "format" (this name) and "config"
// (one JSON object, as text: safetensors metadata values are strings), and whose tensors are "direction" (F32,
// [1, H] for a shared unit direction or [n_layers, H] for a per-layer stack) and, with a gate, "gate". The config holds
// alpha_attn_per_layer / alpha_mlp_per_layer (or alpha_per_layer for both lanes), a REQUIRED "generation" block saying
// where the direction came from (the engine logs it, so a running server names the cut it applies), an optional
// "artifact_id" naming the artifact it was fitted on, and an optional "gate_fit" (the fitter's record of the gate's
// calibration, not read). Every other key or tensor is refused, so a misspelt table cannot load as an uncut lane.
//
// A table's value for a layer is one alpha, the cut on every pass of that layer; on a layer the model runs more than
// once (Inkling 2's looped core) it may instead be a list of one alpha per pass, in pass order. A list on a layer the
// model runs once, or of another length, is refused.
//
// An optional "gate" object (--dynamic-ablation on, docs/ablate.md): {"layers": [L...], "weights": [w...],
// "thresholds": {"off": tau_off, "on": tau_on}, "calibration": how the thresholds were chosen}, with its rows in the
// "gate" tensor (F32 [layers, H], each row unit length). A request is cut when sum_i w_i dot(row_i, layer L_i's output at the
// end of one of its user messages, on the layer's last visit) reaches the threshold of its form (and every later
// request of the conversation is cut too); the rows are the gate's own (the cut's direction may be one shared vector),
// used as stored.
//
// The alpha table is concrete on purpose. Parameterizations (bands, tapers, heretic-style shapes) belong in the
// fitter, which expands them into this table before it writes a sidecar; the engine stays a plain, deterministic
// applier.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::artifact {

class AblateSidecar {
public:
    // Which residual-write lane of a layer a cut applies to.
    enum class Lane : std::uint8_t { Attn = 0, Mlp = 1, kLanes = 2 };

    std::uint32_t hidden_size = 0;
    std::uint32_t n_layers    = 0;
    bool per_layer_direction  = false;
    std::string generation;  // provenance, flattened to one line for the startup log
    std::string artifact_id; // the artifact the direction was fitted on; empty when the sidecar names none
    std::vector<float> d_host; // shared: [H]; per-layer stack: [n_layers * H]; every row unit length or zero
    // Per-lane direction stacks (tensors `direction_attn` / `direction_mlp`), when the file carries them instead of
    // (or beside) `direction`: [lane][row * H], each stack [1, H] shared or [n_layers, H] per layer. A lane reads its
    // own stack when present, else the shared `direction` row.
    std::array<std::vector<float>, 2> d_lane_host;
    std::array<bool, 2>               per_layer_direction_lane{};
    [[nodiscard]] bool lane_directions() const noexcept { return !d_lane_host[static_cast<std::size_t>(Lane::Attn)].empty(); }
    std::vector<std::uint32_t> passes; // [layer]: how many times one forward runs the layer (1 outside a loop)
    // [lane][layer][pass]; layers absent from a table are 0 on every pass (no cut on that lane).
    std::array<std::vector<std::vector<float>>, 2> alpha;

    // The refusal gate (--dynamic-ablation): a request's score is sum_i weights[i] * dot(row i, layer layers[i]'s output
    // at the end of each of its user messages), in FP64 (each dot over the BF16 output in index order, the rows in order);
    // the request is cut when one of them reaches the threshold of its form (thinking off: the template's lowest effort;
    // on: every other), and the conversation stays cut.
    struct Gate {
        std::vector<std::uint32_t> layers; // ascending, distinct
        std::vector<double> weights;       // one a layer, finite
        double threshold_off = 0.0, threshold_on = 0.0;
        std::vector<float> direction; // [layers][H], each row unit length (checked), used as stored
        std::string calibration;      // the rule and the prompts the thresholds came from (the startup log names it)
        [[nodiscard]] double threshold(bool thinking) const noexcept { return thinking ? threshold_on : threshold_off; }
    };
    std::optional<Gate> gate;

    // Reads and validates the sidecar file `path` against a model's geometry: its layer count, write width and, for a
    // model that runs some layers more than once, each layer's pass count (`layer_passes`, one entry per layer; empty
    // when every layer runs once). Any contract violation (missing file, not safetensors, an unknown metadata key,
    // config key or tensor, unsupported or missing format, a tensor not F32 or of the wrong shape, a non-finite or
    // out-of-range alpha, an out-of-range layer key, a per-pass list on a layer run once or of the wrong length, a
    // degenerate direction on a cut layer, no `generation.source`; for a gate, its own violations) throws
    // std::runtime_error. Never a silent no-op: a flag pointing at a broken sidecar must fail the boot, not serve uncut.
    enum class Use { Direction, GateOnly };
    [[nodiscard]] static AblateSidecar load(const std::filesystem::path& path, std::uint32_t n_layers,
                                            std::uint32_t hidden_size,
                                            std::span<const std::uint32_t> layer_passes = {},
                                            Use use = Use::Direction);

    // The alpha a lane cuts with on `pass` (0-based) of `layer`; 0 outside the tables.
    [[nodiscard]] float alpha_for(const std::uint32_t layer, const Lane lane, const std::uint32_t pass = 0) const noexcept {
        const auto& a = alpha[static_cast<std::size_t>(lane >= Lane::kLanes ? Lane::Mlp : lane)];
        if (layer >= static_cast<std::uint32_t>(a.size())) { return 0.0F; }
        const auto& per_pass = a[layer];
        return pass < static_cast<std::uint32_t>(per_pass.size()) ? per_pass[pass] : 0.0F;
    }
    // True when the lane cuts this layer on any pass.
    [[nodiscard]] bool lane_cut(std::uint32_t layer, Lane lane) const noexcept;
    // True when either lane cuts this layer on any pass (its direction row is then read).
    [[nodiscard]] bool layer_cut(const std::uint32_t layer) const noexcept {
        return lane_cut(layer, Lane::Attn) || lane_cut(layer, Lane::Mlp);
    }
    // True when the lane cuts the layer's passes with different alphas.
    [[nodiscard]] bool per_pass(std::uint32_t layer, Lane lane) const noexcept;
    // How many layers a lane cuts on any pass (for the startup log).
    [[nodiscard]] std::uint32_t layers_cut(Lane lane) const noexcept;
    // Direction rows: one shared vector, or one per layer.
    [[nodiscard]] std::uint32_t rows() const noexcept { return per_layer_direction ? n_layers : 1U; }
    // Row offset into a lane's direction: its own stack when the file carries one, else the shared row.
    [[nodiscard]] std::size_t d_row_offset(const std::uint32_t layer, const Lane lane) const noexcept {
        const std::size_t li = static_cast<std::size_t>(lane >= Lane::kLanes ? Lane::Mlp : lane);
        if (lane_directions()) {
            return per_layer_direction_lane[li] ? static_cast<std::size_t>(layer) * hidden_size : 0U;
        }
        return per_layer_direction ? static_cast<std::size_t>(layer) * hidden_size : 0U;
    }
    // Row offset into the direction: one row per layer for a stack, always row 0 when shared. One expression serves
    // the host view and a model's device copy, so the two can never walk differently.
    [[nodiscard]] std::size_t d_row_offset(const std::uint32_t layer) const noexcept {
        return per_layer_direction ? static_cast<std::size_t>(layer) * hidden_size : 0U;
    }
    // The direction this layer cuts along, host side: the shared vector, or its row of the stack.
    [[nodiscard]] const float* host_d(const std::uint32_t layer = 0) const noexcept {
        return d_host.empty() ? nullptr : d_host.data() + d_row_offset(layer);
    }
};

inline const char* to_string(AblateSidecar::Lane lane) {
    return lane == AblateSidecar::Lane::Attn ? "attn" : "mlp";
}

} // namespace infernix::artifact
