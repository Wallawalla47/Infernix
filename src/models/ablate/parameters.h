#pragma once

#include "core/arena.h"
#include "infernix/ops/direction_cut.h"
#include "models/ablate/binding.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models {

// One layer visit of a forward: the layer it runs and which of that layer's passes it is (0 on a layer run once).
// A model without a loop visits each layer once, in order.
struct AblateVisit {
    std::uint32_t layer = 0;
    std::uint32_t pass  = 0;
};

// --ablate (docs/ablate.md): the operands of a forward's cuts. The sidecar (AblateSidecarBinding, Model data read at
// load) gives the direction and each layer's alphas, per pass; this holds the direction's device copy and each visit's
// two cuts, as a LoRA adapter's factors are a Qwen3.5 Parameters' (qwen3_5::execution::prepare_lora). The Parameters of
// a Model loaded without --ablate hold none.
struct AblateParameters {
    using Lane = artifact::AblateSidecar::Lane;

    DeviceBuffer direction;                              // FP32 [rows, H]: one shared row, or one per layer
    std::array<DeviceBuffer, 2> direction_lane;          // per-lane stacks, when the sidecar carries them; unused otherwise
    std::vector<std::array<ops::DirectionCut, 2>> cuts; // [visit][Lane]: inactive where the lane is uncut
    // A visit's cut (on a model without a loop, the visit is the layer).
    [[nodiscard]] ops::DirectionCut cut(std::uint32_t visit, Lane lane) const noexcept {
        return visit < cuts.size() ? cuts[visit][static_cast<std::size_t>(lane)] : ops::DirectionCut{};
    }
    // True when the sidecar cuts this visit's lane (the forward then forms the lane's output before the residual add).
    [[nodiscard]] bool cuts_lane(std::uint32_t visit, Lane lane) const noexcept { return cut(visit, lane).active(); }
};

// Each visit's two alphas ([visit][Lane]) in `visits`' order; one visit a layer, in order, when `visits` is empty.
[[nodiscard]] std::vector<std::array<float, 2>> ablate_visit_alphas(const artifact::AblateSidecar& sidecar,
                                                                    std::span<const AblateVisit> visits = {});

// The device direction and cuts of `binding` (nullopt without one), checked against the model's geometry. `visits` is
// the forward's visit order for a model that runs some layers more than once (empty: one visit a layer, in order).
[[nodiscard]] std::optional<AblateParameters> prepare_ablate(const AblateSidecarBinding* binding, std::uint32_t layers,
                                                             std::uint32_t hidden_size,
                                                             std::span<const AblateVisit> visits = {});

} // namespace infernix::models
