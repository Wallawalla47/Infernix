#pragma once

// --dynamic-ablation (docs/ablate.md#dynamic-ablation): one request's gate as the Programs of the Qwen chat template
// carry it (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B): planned from the decision table at admission, advanced by
// the stock prefill's probes, reported when it ends. Where a model reads its gate rows, how its prefill reaches a turn's
// end and how it restarts a cut request stay the model's.

#include "infernix/types/generation.h"
#include "models/ablate/gate.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace infernix::models::ablate {

// One user message's end in a prompt (the <|im_end|> closing a <|im_start|>user message, models/ablate/turns.h), with
// the decision table's key of the prompt through it.
struct GateTurn {
    std::uint32_t position = 0;
    std::uint64_t key      = 0;
};

// A request's gate. `turns`: the ends of the prompt's user messages, ascending (none for a prompt the gate never reads:
// raw tokens, no user message, the Engine's next-turn history pass, which runs stock). A request is cut when the highest
// of its turns' scores reaches its form's threshold. The table holds, per turn, the highest score of the turns through
// it: the turns before `first` are known (their highest is `max`); those from `first` on are probed in order by the
// stock prefill.
struct RequestGate {
    enum class State : std::uint8_t { Off, Undecided, Stock, Cut };
    State state = State::Off; // Off: not gated (the option is off, or the gate does not read this prompt)
    std::vector<GateTurn> turns;
    std::size_t first = 0;
    double max        = -std::numeric_limits<double>::infinity();
    bool thinking     = true;             // the form whose threshold applies (thinking off, or any other effort)
    std::optional<std::uint32_t> trigger; // the first turn at the threshold (none: an entry before it is gone)
    // The positions the stock pass computed past the reused prefix before the probe cut it, and those the cut pass
    // computed (AblationGateDecision::stock_prefill_tokens, cut_prefill_tokens).
    std::uint32_t stock_tokens = 0, cut_tokens = 0;
    // The cut pass's positions below this one were computed again below the frontier the Engine was told of
    // (PrefillProgress::recut_prompt_tokens); 0 outside a cut pass that followed a stock one.
    std::uint32_t recut_below = 0;

    [[nodiscard]] bool cut() const noexcept { return state == State::Cut; }
    [[nodiscard]] bool undecided() const noexcept { return state == State::Undecided && first < turns.size(); }
    // The next user message's end the stock pass still probes (a source past it would skip its column).
    [[nodiscard]] std::optional<std::uint32_t> limit() const noexcept {
        return undecided() ? std::optional<std::uint32_t>(turns[first].position) : std::nullopt;
    }
    // The unread ends in [begin, end).
    [[nodiscard]] std::size_t pending(std::uint32_t begin, std::uint32_t end) const noexcept;
};

// The gate of a request with `turns` in the form `thinking`, as `table` decides it: Off without turns; Cut when the
// deepest turn the table knows reaches the form's threshold (trigger the first known turn at it); Stock when the table
// knows every turn below it; else Undecided from the first unknown turn.
[[nodiscard]] RequestGate plan_request_gate(std::vector<GateTurn> turns, bool thinking, const Gate& gate,
                                            GateTable& table);

// The next unread turn's probe `score`: kept in the table as the highest through that turn (a non-finite score adds
// nothing, and this returns false for it), and the request decided when it reaches the threshold or its last turn is
// read. Throws unless the gate is undecided.
bool record_gate_score(RequestGate& request, double score, const Gate& gate, GateTable& table);

// The request's decision once its gate has one (Stock or Cut).
[[nodiscard]] std::optional<AblationGateDecision> gate_decision(const RequestGate& request, const Gate& gate);

} // namespace infernix::models::ablate
