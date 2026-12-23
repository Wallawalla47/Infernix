#pragma once

// --lm-head-draft on Inkling 2 (design docs/maintainer/inkling2_mini-design.md §13.6): the drafter (DSpark or DFlash2)
// reads only the vocabulary's most frequent tokens. The artifact stores their rank order (`proposal/token_rank`, the measured ranking of
// tools/freq_corpus); the rows of the target head, the Fold and fold_bias are gathered at load and the two matrices made
// 8-bit. Row r of each table is the r-th listed token in ascending id, so ties break as over the whole vocabulary. Only
// the drafts depend on these tables: a draft is kept only when it equals the target's own token.

#include "core/arena.h"
#include "core/weight.h"
#include "infernix/ops/screened_head.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::models::inkling2 {

struct DraftHead {
    DeviceBuffer storage;
    std::int32_t rows = 0;
    Weight head;                               // Q8_G32_FP16 RowSplit [rows, H]
    const std::int8_t* fold_codes    = nullptr; // Q8 [rows][rank] (DSpark's; null for DFlash2)
    const std::uint16_t* fold_scales = nullptr; // FP16 [rows][rank / 32]
    const std::uint16_t* fold_bias   = nullptr; // BF16 [rows]
    const std::int32_t* token_ids    = nullptr; // [rows], ascending
};

// The target head's 2-bit screen (ops/screened_head.h), fitted at load from its BF16 rows: a DFlash2 drafter without a shortlist finds its
// candidates in it and reads their rows alone.
struct HeadScreen {
    DeviceBuffer storage;
    Weight screen; // q2_g64_fp16 [V rounded up to 16, H]; rows of zeros past the vocabulary
};
// What the rounds and the drafts read of the head under it: each column's 128 best screen rows, whatever their distance (the softcap draws
// distant logits together).
inline constexpr ops::ScreenedHeadPolicy kHeadScreenPolicy{.margin = 1.0e6F, .rescored = 128};
// The screen's rows for a vocabulary, and the screen of its BF16 head (contiguous rows).
[[nodiscard]] constexpr std::int32_t head_screen_rows(std::int32_t vocabulary) noexcept { return (vocabulary + 15) / 16 * 16; }
[[nodiscard]] HeadScreen build_head_screen(const Weight& head, DeviceContext& device);

// The tokens a draft head of the artifact's ranking holds, ascending. `rank` must be a permutation of the vocabulary.
[[nodiscard]] std::vector<std::int32_t> draft_head_ids(std::span<const std::int32_t> rank);

// The device bytes of a draft head of `rows` tokens (markov_rank 0: the head's rows alone, DFlash2's).
[[nodiscard]] std::uint64_t draft_head_bytes(std::int32_t rows, std::int32_t hidden, std::int32_t markov_rank);

// Gathers and converts the tables on the device. `head` and `fold` are BF16 Contiguous [V, H] and [V, rank]; a null
// `fold` (DFlash2) builds the head's rows alone.
[[nodiscard]] DraftHead build_draft_head(const Weight& head, const Weight* fold, const std::uint16_t* fold_bias,
                                         std::span<const std::int32_t> token_ids, DeviceContext& device);

} // namespace infernix::models::inkling2
