#pragma once

// Prefix-reuse miss record (candidates CF-08): explains a large re-prefill by comparing the prompt
// with the contexts (prompt and output) of the last requests. Its kind shows in the `req#N done`
// line; the request JSONL records it whole.

#include "infernix/engine.h"
#include "infernix/types/basic.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::serve {

// Tokens [first, first + token_ids.size()) of one context and their text. The text always holds
// valid UTF-8: a window cut between two bytes of one character replaces that character's bytes with
// U+FFFD, and a decoder that rejects the window outright costs this window's text alone, which then
// holds one U+FFFD (and its settlement says the diagnosis failed).
struct PrefixMissWindow {
    std::uint32_t first = 0;
    std::vector<infernix::TokenId> token_ids;
    std::string text;
};

struct PrefixMiss {
    // Diverged: the prompt departs from the earlier context inside it (the client changed history
    // there). Evicted: the earlier context is a prefix of the prompt (or the prompt of it), yet much
    // less of it was reused.
    enum class Kind : std::uint8_t { Diverged, Evicted };
    Kind kind                                 = Kind::Diverged;
    std::uint64_t earlier_engine_request_id   = 0;
    std::uint32_t earlier_context_tokens      = 0;
    std::uint32_t common_prefix_tokens        = 0;
    std::uint32_t reused_tokens               = 0;
    std::uint32_t computed_prefill_tokens     = 0;
    // Prefix tokens the cache could have supplied but did not: min(common prefix, prompt - 1) less
    // the reused tokens.
    std::uint32_t lost_reuse_tokens           = 0;
    // Diverged only: the window around the divergence in each context.
    std::optional<PrefixMissWindow> earlier;
    std::optional<PrefixMissWindow> current;
};

[[nodiscard]] const char* prefix_miss_kind_name(PrefixMiss::Kind kind) noexcept;

// What settling a request recorded: its miss record, if any, and whether its own diagnosis gave up
// somewhere (a window text the decoder rejected, or a std::exception it absorbed).
struct PrefixMissSettlement {
    std::optional<PrefixMiss> miss;
    bool diagnostic_failed = false;
};

class PrefixMissTracker {
public:
    // Joins the ids of a window into the text to record. It returns the artifact's bytes for them,
    // incomplete characters included (Engine::detokenize_bytes): a window starts and ends on a
    // token, not on a codepoint. A decoder that validates anyway only costs that window's text.
    // Empty: a diverged miss carries no windows (nothing reads them without the request log).
    using Detokenize = std::function<std::string(std::span<const infernix::TokenId>)>;

    // `contexts` recent contexts are kept; a request computing at least `min_tokens` prompt tokens
    // is compared with them; windows hold `window` tokens on each side of a divergence.
    explicit PrefixMissTracker(Detokenize detokenize, std::size_t contexts = 16,
                               std::uint32_t min_tokens = 4096, std::uint32_t window = 64);

    // A settled request: its miss record, if any, against the earlier contexts; then its own
    // context joins them. The diagnosis is optional and never fails the finished generation it only
    // describes: whatever it cannot carry out (a window text the decoder rejects, a std::exception)
    // costs the record it was building and sets `diagnostic_failed`, and no std::exception escapes.
    // The flag is this request's own: settling holds the tracker's lock throughout. Anything a
    // decoder throws that is not a std::exception is a programming error and propagates. `media`
    // are the prompt's media items (PreparedPrompt::media_items): two contexts share a prefix only
    // up to the first item whose content differs, whose placeholder ids are the same.
    // `cache_participated` is whether the request could read and write the prefix cache. A request
    // that bypassed it (--no-prefix-reuse, the startup warm-up) had no reuse to lose: it is neither
    // diagnosed nor kept as an earlier context (the cache holds nothing of it for a later request to
    // have reused), and its settlement is empty. So is one that neither reused nor computed a prompt token: it ran
    // no prefill (a request for zero output tokens is answered at submission), so the cache holds nothing of it
    // either and it had nothing to miss.
    [[nodiscard]] PrefixMissSettlement settle(std::uint64_t engine_request_id,
                                              std::span<const infernix::TokenId> prompt,
                                              std::span<const infernix::TokenId> output,
                                              std::uint32_t reused_tokens,
                                              std::uint32_t computed_prefill_tokens,
                                              bool cache_participated,
                                              std::span<const infernix::PromptMediaItem> media = {});

private:
    struct Context {
        std::uint64_t engine_request_id = 0;
        std::vector<infernix::TokenId> tokens;
        std::vector<infernix::PromptMediaItem> media;
    };

    [[nodiscard]] PrefixMissWindow window(std::span<const infernix::TokenId> tokens, std::size_t at,
                                          bool& failed) const;
    [[nodiscard]] std::optional<PrefixMiss> diagnose(std::span<const infernix::TokenId> prompt,
                                                     std::span<const infernix::PromptMediaItem> media,
                                                     std::uint32_t reused_tokens,
                                                     std::uint32_t computed_prefill_tokens,
                                                     bool& failed) const;

    Detokenize detokenize_;
    std::size_t capacity_;
    std::uint32_t min_tokens_;
    std::uint32_t window_;
    std::mutex mutex_;
    std::deque<Context> contexts_;
};

} // namespace infernix::serve
