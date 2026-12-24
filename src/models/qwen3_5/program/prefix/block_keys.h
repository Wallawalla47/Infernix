#pragma once

// Hybrid prefix-cache lookup keys of a prepared prompt (docs/maintainer/hybrid-prefix-cache-spec.md
// §5.1): the chained 64-token block hashes and, for prompts with media, the cumulative Vision key
// each block carries. Preparation computes them once; the Program's quotes and admission read them.

#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::qwen3_5::detail {

struct VisionTokenRange {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    std::uint64_t key   = 0;
};

// Every Vision item's covered token range and identity key, ordered by first token. The key binds
// content, modality, grid, patches, timing and token placement: positions after an item depend
// on its grid, so later text blocks carry it too.
[[nodiscard]] std::vector<VisionTokenRange> vision_ranges(const PreparedPromptData& prompt);

[[nodiscard]] std::uint64_t accumulate_vision(std::uint64_t cumulative, std::uint64_t key) noexcept;

// `key` marked with the loop the prompt runs: its passes, where they are fewer than the adapter's (PreparedPromptData::loop_mark), and a run
// without LoopCD-Hidden (loop_cd_off). What a prompt computes depends on both, so neither its blocks nor a gate's score of one of its turns
// (ablate::GateTurn) may stand for a prompt of another depth. A prompt of the full depth, or of a model without a loop, keeps `key`.
[[nodiscard]] std::uint64_t prompt_loop_key(const PreparedPromptData& prompt, std::uint64_t key) noexcept;

// A block's extra key with the prompt's own identity mixed into its Vision key: a prompt that runs without
// LoopCD-Hidden (PreparedPromptData::loop_cd_off) marks every block, so no state crosses between the two.
[[nodiscard]] std::uint64_t prompt_identity_extra(const PreparedPromptData& prompt, std::uint64_t vision) noexcept;

// The block hashes of every full block of the prompt's tokens, and one extra key per block: its
// cumulative Vision key marked by prompt_identity_extra (empty for a text-only prompt it leaves
// unmarked).
void prompt_block_keys(const PreparedPromptData& prompt, std::vector<std::uint64_t>& hashes,
                       std::vector<std::uint64_t>& extras);

// How much of `shared` equal leading tokens `waiting` really shares with `sibling`: Vision
// placeholders are equal tokens for every image, so the agreement ends where the first media item
// the two prompts do not carry identically (content, grid, timing, placement) begins.
[[nodiscard]] std::uint32_t media_agreed_prefix(const PreparedPromptData& waiting,
                                                const PreparedPromptData& sibling,
                                                std::uint32_t shared) noexcept;

} // namespace infernix::models::qwen3_5::detail
