#pragma once

// sample()'s cuts (top_k, top_p, min_p) on a drafter's law of one position's candidates, in FP64: the oracle of
// candidate_selector.h's laws.

#include "infernix/ops/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace infernix::test {

// `law`: the softmax over the candidates at the row's temperature; becomes the cut law, renormalized. A greedy row's stays.
// Returns the distance of the closest top-p or min-p decision from its threshold, relative to the whole mass.
template <class Law>
double cut_law(Law& law, const ops::SamplingConfig& config) {
    double margin = std::numeric_limits<double>::infinity();
    if (!(config.temperature > 0.0F)) { return margin; }
    const std::size_t n = law.size();
    std::vector<double> left(law.begin(), law.end());
    std::sort(left.begin(), left.end(), std::greater<>());
    // top_p counts the mass of the top_k best alone.
    double total = 0.0, top = left.front();
    for (std::size_t c = 0; c < (config.top_k > 0 ? std::min(n, static_cast<std::size_t>(config.top_k)) : n); ++c) { total += left[c]; }
    double mass = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        double ahead    = 0.0;
        int before      = 0;
        for (std::size_t other = 0; other < n; ++other) {
            if (law[other] > law[c] || (law[other] == law[c] && other < c)) {
                ahead += law[other];
                ++before;
            }
        }
        bool kept = true;
        if (before != 0) {
            const double reach = static_cast<double>(config.top_p) * total, floor = static_cast<double>(config.min_p) * top;
            kept = (config.top_k <= 0 || before < config.top_k) && (config.top_p >= 1.0F || ahead < reach) &&
                   (config.min_p <= 0.0F || law[c] >= floor);
            if (config.top_p < 1.0F) { margin = std::min(margin, std::abs(ahead - reach) / total); }
            if (config.min_p > 0.0F) { margin = std::min(margin, std::abs(law[c] - floor) / total); }
        }
        left[c] = kept ? static_cast<double>(law[c]) : 0.0;
        mass += left[c];
    }
    for (std::size_t c = 0; c < n; ++c) { law[c] = left[c] / mass; }
    return margin;
}

} // namespace infernix::test
