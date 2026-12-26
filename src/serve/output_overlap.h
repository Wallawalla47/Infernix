#pragma once

// The request log's output-overlap figure (CF-07): how many of the output's token 4-grams also occur in the prompt, the
// room copy proposals from the prompt would have. The output is indexed and the prompt read once, both after the reply:
// a prompt of 131,072 tokens costs its first token nothing.

#include "infernix/types/basic.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::serve {

struct OutputOverlap {
    std::uint64_t total = 0; // the output's 4-grams, repeated ones counted each time
    std::uint64_t found = 0; // those that occur in the prompt
};

// Unset when either side is shorter than a 4-gram.
inline std::optional<OutputOverlap> output_overlap(std::span<const infernix::TokenId> prompt,
                                                   std::span<const infernix::TokenId> output) {
    using Gram = std::array<infernix::TokenId, 4>;
    constexpr std::size_t kGram = 4;
    if (prompt.size() < kGram || output.size() < kGram) { return std::nullopt; }
    const auto gram = [](const infernix::TokenId* at) { return Gram{at[0], at[1], at[2], at[3]}; };
    const auto word = [](infernix::TokenId token) { return static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)); };
    const auto hash = [&](const infernix::TokenId* at) {
        std::uint64_t h = (word(at[0]) | word(at[1]) << 32) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        h = (h ^ (word(at[2]) | word(at[3]) << 32)) * 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 32);
    };
    struct Entry {
        Gram gram{};
        std::uint32_t count = 0; // 0: an empty slot
        bool found          = false;
    };
    const std::size_t grams = output.size() - kGram + 1;
    std::vector<Entry> table(std::bit_ceil(2 * grams));
    const std::size_t mask = table.size() - 1;
    std::size_t distinct   = 0;
    for (std::size_t i = 0; i < grams; ++i) {
        const Gram key = gram(&output[i]);
        std::size_t at = hash(&output[i]) & mask;
        while (table[at].count != 0 && table[at].gram != key) { at = (at + 1) & mask; }
        distinct += table[at].count == 0;
        table[at].gram = key;
        ++table[at].count;
    }
    OutputOverlap overlap{.total = grams};
    for (std::size_t i = 0; i + kGram <= prompt.size() && distinct != 0; ++i) {
        std::size_t at = hash(&prompt[i]) & mask;
        if (table[at].count == 0) { continue; }
        const Gram key = gram(&prompt[i]);
        while (table[at].count != 0 && table[at].gram != key) { at = (at + 1) & mask; }
        if (table[at].count == 0 || table[at].found) { continue; }
        table[at].found = true;
        overlap.found += table[at].count;
        --distinct;
    }
    return overlap;
}

} // namespace infernix::serve
