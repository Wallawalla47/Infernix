#pragma once

// --dynamic-ablation on (docs/ablate.md): a request's gate decision as the request log's `request_done` record, the
// /v1/score response and GET /metrics?format=json's request rows render it (one shape for all three). `score` is NaN
// (rendered null) when no turn's score was finite; `turn` the user turn whose score cut the request (its index among the
// prompt's user messages), or null.

#include "infernix/types/generation.h"

namespace infernix::serve {

template <class Json>
[[nodiscard]] Json ablation_gate_json(const infernix::AblationGateDecision& gate) {
    return Json{{"score", gate.score},
                {"threshold", gate.threshold},
                {"cut", gate.cut},
                {"cut_prefill_tokens", gate.cut_prefill_tokens},
                {"stock_prefill_tokens", gate.stock_prefill_tokens},
                {"turn", gate.turn ? Json(*gate.turn) : Json(nullptr)}};
}

} // namespace infernix::serve
