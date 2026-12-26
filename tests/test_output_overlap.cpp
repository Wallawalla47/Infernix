// The request log's output-overlap figure (serve/output_overlap.h) against sets of 4-grams built the plain way: short and
// empty sides, repeated 4-grams on both, outputs longer than the prompt, texts copied whole and ones that share nothing.

#include "serve/output_overlap.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using infernix::TokenId;
using infernix::serve::output_overlap;
using infernix::serve::OutputOverlap;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
        ++failures;
    }
}

std::optional<OutputOverlap> plain(const std::vector<TokenId>& prompt, const std::vector<TokenId>& output) {
    if (prompt.size() < 4 || output.size() < 4) { return std::nullopt; }
    std::set<std::array<TokenId, 4>> grams;
    for (std::size_t i = 0; i + 4 <= prompt.size(); ++i) { grams.insert({prompt[i], prompt[i + 1], prompt[i + 2], prompt[i + 3]}); }
    OutputOverlap out;
    for (std::size_t i = 0; i + 4 <= output.size(); ++i) {
        ++out.total;
        out.found += grams.count({output[i], output[i + 1], output[i + 2], output[i + 3]});
    }
    return out;
}

void compare(const std::vector<TokenId>& prompt, const std::vector<TokenId>& output, const std::string& what) {
    const auto want = plain(prompt, output), got = output_overlap(prompt, output);
    check(want.has_value() == got.has_value(), what + ": set or unset");
    if (want && got) {
        check(want->total == got->total && want->found == got->found,
              what + ": " + std::to_string(got->found) + " of " + std::to_string(got->total) + ", expected " +
                  std::to_string(want->found) + " of " + std::to_string(want->total));
    }
}

} // namespace

int main() {
    const std::vector<TokenId> text = {5, 6, 7, 8, 9, 5, 6, 7, 8, 10};
    compare({}, text, "no prompt");
    compare({1, 2, 3}, text, "a prompt of three tokens");
    compare(text, {5, 6, 7}, "an output of three tokens");
    compare(text, {5, 6, 7, 8}, "one 4-gram, twice in the prompt");
    compare(text, text, "the prompt itself");
    compare(text, {11, 12, 13, 14, 15}, "nothing shared");
    compare(text, {5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8}, "a repeated output");
    check(output_overlap(text, std::vector<TokenId>{5, 6, 7, 8, 5, 6, 7, 8})->found == 2, "each repeat counts");

    std::mt19937 rng(395);
    for (int round = 0; round < 4000; ++round) {
        // A small alphabet repeats 4-grams on both sides; a large one shares only what is copied.
        const TokenId alphabet = std::array<TokenId, 4>{2, 5, 40, 250000}[static_cast<std::size_t>(rng() % 4)];
        const auto draw        = [&](std::size_t n) {
            std::vector<TokenId> out(n);
            for (TokenId& t : out) { t = static_cast<TokenId>(rng() % static_cast<std::uint32_t>(alphabet)); }
            return out;
        };
        const std::vector<TokenId> prompt = draw(rng() % 300);
        std::vector<TokenId> output       = draw(rng() % 120);
        if (prompt.size() > 20 && rng() % 2 == 0) { // a copied stretch
            const std::size_t from = rng() % (prompt.size() - 10);
            output.insert(output.begin() + static_cast<std::ptrdiff_t>(rng() % (output.size() + 1)), prompt.begin() + static_cast<std::ptrdiff_t>(from),
                          prompt.begin() + static_cast<std::ptrdiff_t>(from + 10));
        }
        compare(prompt, output, "round " + std::to_string(round));
        if (failures > 5) { break; }
    }
    if (failures == 0) { std::puts("output overlap: ok"); }
    return failures == 0 ? 0 : 1;
}
