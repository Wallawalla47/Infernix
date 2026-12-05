#pragma once

// --dynamic-ablation's refusal gate (docs/ablate.md#dynamic-ablation), the parts every Program that gates its requests
// shares (Inkling 2, Qwen4-35B-A3B): a probe's score, the decision table of recent user turns, its digest and the bytes
// the saved prefix cache keeps it in, and the tag a cut request's prefix-cache keys carry. Where a model reads its gate
// rows and how it finds its user turns stay the model's.

#include "artifact/ablate_sidecar.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace infernix::models::ablate {

using Gate = artifact::AblateSidecar::Gate;

// A probe's score: for each gate layer in order, its row's dot with the BF16 hidden state `rows` ([layers][hidden], in
// the gate's layer order) summed in FP64 in index order (each product exact), times its weight, added in FP64
// (tools/ablate's calibration computes the same sums). A non-finite hidden state gives a non-finite score.
[[nodiscard]] double gate_score(const Gate& gate, const std::uint16_t* rows, std::uint32_t hidden) noexcept;

// A cut request's prefix-cache block extra: the frontend's (0 without images) mixed with the cut's tag (splitmix64's
// finalizer), so a cut request's blocks and snapshots are never a stock request's, and the reverse.
[[nodiscard]] std::uint64_t cut_extra(std::uint64_t extra) noexcept;
// A prompt of `tokens` tokens' cut extras: one a full block (kBlockTokens), each the frontend's (0 where it has none)
// tagged.
[[nodiscard]] std::vector<std::uint64_t> cut_extras(std::vector<std::uint64_t> extras, std::size_t tokens);

// The decision table: the highest score of a prompt's user turns through one (a function of its tokens alone), by the
// prompt's key through it. A lookup counts as a use: the least recently used is forgotten past kEntries.
class GateTable {
public:
    static constexpr std::size_t kEntries = 16384;
    [[nodiscard]] std::optional<double> find(std::uint64_t key);
    void put(std::uint64_t key, double score);

    // Every entry, least recently used first.
    template <class Visit>
    void for_each(const Visit& visit) const {
        for (const std::uint64_t key : order_) { visit(key, map_.at(key).score); }
    }
    [[nodiscard]] std::size_t size() const noexcept { return order_.size(); }

private:
    struct Entry {
        double score = 0.0;
        std::list<std::uint64_t>::iterator order;
    };
    std::unordered_map<std::uint64_t, Entry> map_;
    std::list<std::uint64_t> order_;
};

// A score depends on the gate's layers, weights and rows (not on its thresholds): their content hash.
[[nodiscard]] std::uint64_t gate_digest(const Gate& gate);

// The table as the prefix cache file keeps it (--prefix-cache-file, the family's bytes): the gate's digest, the count,
// then each turn's key and score, least recently used first.
[[nodiscard]] std::vector<std::byte> save_gate_scores(const Gate& gate, const GateTable& table);
// The scores a prefix cache file kept, into `table`; bytes of another gate (digest), or that are not this layout, are
// ignored. Returns the entries taken.
std::size_t load_gate_scores(const Gate& gate, std::span<const std::byte> bytes, GateTable& table) noexcept;

} // namespace infernix::models::ablate
