#pragma once

#include "infernix/types/basic.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::runtime {

// The tokens the presence and frequency penalties count when a resume rebuilds them: the outputs of `ledger` (from
// `prompt` on) that the model sampled. Forced control (a thinking budget's close and its message) is never counted, live
// or on a resume, on every family (resource-scheduling-and-context-cache.md §5.3, CU-03). `forced`: the ledger positions
// of the forced tokens, ascending.
[[nodiscard]] inline std::vector<TokenId> sampled_outputs(std::span<const TokenId> ledger, std::size_t prompt,
                                                          std::span<const std::uint32_t> forced) {
    std::vector<TokenId> out;
    if (ledger.size() <= prompt) { return out; }
    out.reserve(ledger.size() - prompt);
    auto next = forced.begin();
    for (std::size_t at = prompt; at < ledger.size(); ++at) {
        while (next != forced.end() && *next < at) { ++next; }
        if (next != forced.end() && *next == at) { continue; }
        out.push_back(ledger[at]);
    }
    return out;
}

} // namespace infernix::runtime
