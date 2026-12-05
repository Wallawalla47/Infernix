#pragma once

// The calibrated expert orders of the offloaded Qwen4Exp geometries: the expert cache's seed when no saved state
// exists (design §19.3.5 S4b). Qwen3.8-Flash-Next's is NInfer's table; Qwen4-35B-A3B's (its FP8 artifact offloads
// the experts) is generated from route traces by tools/expert_cache_replay/calibrated_order.py
// (calibrated_order_35b.inc). Every artifact of a geometry uses its order (formats and re-quantized drafters route
// through the same experts); the program looks the order up by the model's shape.

#include "runtime/expert_offload/expert_cache.h"

#include <cstdint>

namespace infernix::models::qwen4_exp {

// The geometry an order ranks: the router's input and expert count, the cache's keys (layers x experts) and the
// experts' shape. An order applies to a model only when every field is equal.
struct ExpertOrderShape {
    std::uint32_t hidden = 0, layers = 0, experts = 0, top_k = 0, intermediate = 0, shared_intermediate = 0;
    friend bool operator==(const ExpertOrderShape&, const ExpertOrderShape&) = default;
};
// Qwen3.8-Flash-Next: H 2560, 48 layers, 512 experts top-10, I 640, shared 640.
inline constexpr ExpertOrderShape kFlashNextOrderShape{2560, 48, 512, 10, 640, 640};
// Qwen4-35B-A3B: H 2048, 40 layers, 256 experts top-8, I 512, shared 512.
inline constexpr ExpertOrderShape kQwen4_35BOrderShape{2048, 40, 256, 8, 512, 512};

// The built-in order for a model of shape `model` as a saved state of layers x experts keys (key = layer * experts +
// expert), built once per process: counts are the ranks reversed, and the ranked list takes every layer's first
// expert, then every layer's second, and so on. Null for a shape without an order.
[[nodiscard]] const runtime::expert_offload::expert_cache::SavedState* calibrated_expert_order(
    const ExpertOrderShape& model);

} // namespace infernix::models::qwen4_exp
