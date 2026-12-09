#include "models/ablate/request_gate.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace infernix::models::ablate {

std::size_t RequestGate::pending(std::uint32_t begin, std::uint32_t end) const noexcept {
    if (!undecided()) { return 0; }
    std::size_t n = 0;
    for (std::size_t t = first; t < turns.size(); ++t) {
        n += turns[t].position >= begin && turns[t].position < end ? 1U : 0U;
    }
    return n;
}

RequestGate plan_request_gate(std::vector<GateTurn> turns, bool thinking, const Gate& gate, GateTable& table) {
    RequestGate g;
    g.thinking = thinking;
    g.turns    = std::move(turns);
    if (g.turns.empty()) { return g; }
    // The deepest turn the table knows gives the highest score through it; the turns past it are probed.
    for (std::size_t t = g.turns.size(); t > 0; --t) {
        if (const std::optional<double> score = table.find(g.turns[t - 1].key)) {
            g.max   = *score;
            g.first = t;
            break;
        }
    }
    const double threshold = gate.threshold(thinking);
    if (g.first > 0 && g.max >= threshold) {
        g.state = RequestGate::State::Cut;
        // The first turn that fired, from the table's highest scores through each. A turn the table no longer holds
        // leaves it unknown (a later turn's highest may be that turn's score): the report's `turn` is then null.
        for (std::size_t t = 0; t < g.first && !g.trigger; ++t) {
            const std::optional<double> score = table.find(g.turns[t].key);
            if (!score) { break; }
            if (*score >= threshold) { g.trigger = static_cast<std::uint32_t>(t); }
        }
        return g;
    }
    g.state = g.first == g.turns.size() ? RequestGate::State::Stock : RequestGate::State::Undecided;
    return g;
}

bool record_gate_score(RequestGate& g, double score, const Gate& gate, GateTable& table) {
    if (!g.undecided()) { throw std::logic_error("--dynamic-ablation: a probe read a turn of a decided gate"); }
    const GateTurn turn = g.turns[g.first];
    const std::size_t t = g.first++;
    // A turn's score is a function of the prompt's tokens through it, and so is the highest of the turns': the table
    // keeps that (a non-finite hidden state adds nothing and never reaches a threshold).
    const bool finite = std::isfinite(score);
    if (finite) {
        g.max = std::max(g.max, score);
        table.put(turn.key, g.max);
    }
    if (g.max >= gate.threshold(g.thinking)) {
        g.state   = RequestGate::State::Cut; // one turn's is enough: the conversation stays cut
        g.trigger = static_cast<std::uint32_t>(t);
    } else if (g.first == g.turns.size()) {
        g.state = RequestGate::State::Stock;
    }
    return finite;
}

std::optional<AblationGateDecision> gate_decision(const RequestGate& g, const Gate& gate) {
    if (g.state != RequestGate::State::Cut && g.state != RequestGate::State::Stock) { return std::nullopt; }
    return AblationGateDecision{.score = std::isfinite(g.max) ? g.max : std::numeric_limits<double>::quiet_NaN(),
                                .threshold            = gate.threshold(g.thinking),
                                .cut                  = g.cut(),
                                .cut_prefill_tokens   = g.cut() ? g.cut_tokens : 0U,
                                .stock_prefill_tokens = g.cut() ? g.stock_tokens : 0U,
                                .turn                 = g.cut() ? g.trigger : std::nullopt};
}

} // namespace infernix::models::ablate
