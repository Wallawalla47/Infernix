#pragma once

// --dynamic-ablation on Qwen4-35B-A3B (dynamic_ablation.cpp): where a prompt's user messages end, and the decision
// table's key of the prompt through each.

#include "infernix/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::qwen4_exp {

// One user message's end: the position of the <|im_end|> that closes it, and the table's key of the prompt through it.
struct UserTurnEnd {
    std::uint32_t position = 0;
    std::uint64_t key      = 0;
};

// A media item of the prompt: its first token and its content key (qwen3_5::detail::vision_ranges), ascending by begin.
struct TurnMedia {
    std::uint32_t begin = 0;
    std::uint64_t key   = 0;
};

// The chat template's control tokens: `open` <|im_start|>, `user` the role's token right after it, `end` <|im_end|>.
struct TurnTokens {
    TokenId open = -1, user = -1, end = -1;
};

// The ends of `tokens`' user messages, ascending: a message opens at an `open` token directly followed by `user` and
// ends at the first `end` after it (the segment encoder writes control tokens only from the template, so a tool result
// (role `tool`), an assistant turn or an answer opener is never one). Each key is FNV-1a over the ids through the end,
// mixed with the position and, when media items begin at or before it, with the cumulative key of those items
// (`accumulate`, the frontend's Vision key chain): the same prompt through the same turn, the same key.
template <class Accumulate>
[[nodiscard]] std::vector<UserTurnEnd> user_turn_ends(std::span<const TokenId> tokens, const TurnTokens& t,
                                                      std::span<const TurnMedia> media, const Accumulate& accumulate) {
    std::vector<UserTurnEnd> out;
    std::uint64_t h      = 0xcbf29ce484222325ULL;
    std::uint64_t vision = 0;
    std::size_t next     = 0;
    bool open            = false;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        h ^= static_cast<std::uint32_t>(tokens[i]);
        h *= 0x100000001b3ULL;
        if (tokens[i] == t.open) {
            open = i + 1 < tokens.size() && tokens[i + 1] == t.user;
            continue;
        }
        if (!open || tokens[i] != t.end) { continue; }
        open = false;
        while (next < media.size() && media[next].begin <= i) {
            vision = accumulate(vision, media[next].key);
            ++next;
        }
        std::uint64_t key = h ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        if (vision != 0) {
            key ^= vision;
            key *= 0x100000001b3ULL;
        }
        out.push_back({static_cast<std::uint32_t>(i), key});
    }
    return out;
}

} // namespace infernix::models::qwen4_exp
