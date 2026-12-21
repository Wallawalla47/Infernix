#pragma once

#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/expert_state.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace infernix::models::mistral5::calibration {

// A prior for cache placement only. Each layer ranks its own
// experts. Payloads always come from the current artifact.
#include "models/mistral5/program/calibrated_order.inc"

static_assert(kTableLayers == 28 && kTableExperts == 512 && kTableTopK == 10);
static_assert(kTable.size() == static_cast<std::size_t>(kTableLayers) * kTableExperts);

inline const runtime::expert_offload::expert_cache::SavedState*
order(const runtime::expert_offload::ExpertLayout& shape) {
    if (shape.layers != kTableLayers || shape.experts != kTableExperts || shape.top_k != kTableTopK) {
        return nullptr;
    }
    static const auto prior = runtime::expert_offload::expert_cache::calibrated_order_state(
        kTableLayers, kTableExperts, [](std::uint32_t layer, std::uint32_t rank) {
            return kTable[static_cast<std::size_t>(layer) * kTableExperts + rank];
        });
    return &prior;
}

} // namespace infernix::models::mistral5::calibration
