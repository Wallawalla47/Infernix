#pragma once

// --dynamic-ablation on the Qwen chat templates (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B; docs/ablate.md): where
// a prompt's user messages end, and the decision table's key of the prompt through each.

#include "infernix/types/basic.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::ablate {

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

// The chat template's control tokens: `open` <|im_start|>, `user` the role's token right after it, `end` <|im_end|>,
// and `tool` <tool_response> (-1 when the tokenizer has none).
struct TurnTokens {
    TokenId open = -1, user = -1, end = -1, tool = -1;
};

// The ends of `tokens`' user messages, ascending: a message opens at an `open` token directly followed by `user` and
// ends at the first `end` after it. A message holding a `tool` token is a tool result, not the user's: the Qwen3.8
// templates render role `tool` as a user message of <tool_response> blocks, and the frontend encodes message data
// without matching added tokens (Tokenizer::encode_with_boundaries' literal spans), so `tool` comes only from the
// template; on Qwen4-35B-A3B's template (role `tool` its own message) none occurs. The segment encoder writes control
// tokens only from the template, so an assistant turn or an answer opener is never one either. Each key is FNV-1a over
// the ids through the end, mixed with the position and, when media items begin at or before it, with the cumulative
// key of those items (`accumulate`, the frontend's Vision key chain): the same prompt through the same turn, the same
// key.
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
        if (open && t.tool >= 0 && tokens[i] == t.tool) {
            open = false; // a tool result's message: its end is no user turn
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

// The end of the last user message inside the prompt part of a scored window (ScoreOptions::hidden_states_at_last_user_end):
// the scan covers the tokens before `first_target` only, so a user turn in the teacher-forced continuation is neither a
// turn nor a way to hide the prompt's own. An end at first_target - 1 (the prompt's last position) counts. None when the
// prompt holds no user message.
template <class Accumulate>
[[nodiscard]] std::optional<std::uint32_t> last_user_end_in_prompt(std::span<const TokenId> tokens, std::size_t first_target,
                                                                   const TurnTokens& t, std::span<const TurnMedia> media,
                                                                   const Accumulate& accumulate) {
    const std::vector<UserTurnEnd> ends =
        user_turn_ends(tokens.first(std::min(first_target, tokens.size())), t, media, accumulate);
    if (ends.empty()) { return std::nullopt; }
    return ends.back().position;
}

} // namespace infernix::models::ablate
