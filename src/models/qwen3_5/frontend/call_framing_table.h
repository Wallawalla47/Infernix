#pragma once

#include "models/qwen3_5/frontend/call_framing.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

// How each vocabulary token reads from a call's framing state, for the constrained route's mask (the grammar's
// companion, ToolCallRules): one table per vocabulary, its entries made on first use and shared by every request.
//
// A token is refused when CallFraming reads it as Invalid, allowed when it reads it without one of the reader's
// decisions on names (function, parameter, takes), and uncertain when it reaches one: the companion reads those
// with the request's names. An entry lists only a universe of tokens; every other token is
// - allowed (inert) in a value or a name: a raw value ends only at its terminator's `>`, and the call's closing lines
//   that more text follows continue the value; a JSON value is refused or ends only at a `}`, `]` or line break; a
//   name is refused or decided only at a `<`, `>`, `\r` or line break;
// - refused anywhere else (the literal framing): its first byte is.
// Tokens with no bytes (special tokens, the turn's end among them) and the `<tool_call>` token are never listed: the
// companion reads the token itself, and an empty token reads as nothing.
class CallFramingTable {
public:
    // What the framing asks the reader that is not about names: whether calls may follow one another (parallel), whether
    // the call names only its declared parameters (declared), and whether the parameter being opened has a JSON value.
    struct Key {
        CallFraming::Key framing;
        bool parallel = false;
        bool declared = false;
        bool json     = false;

        friend bool operator==(const Key&, const Key&) = default;
    };

    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept;
    };

    struct Entry {
        // true: `tokens` are the allowed ones and every unlisted token with bytes is refused (the literal framing);
        // false: `tokens` are the refused ones and every unlisted token is allowed.
        bool allowed_list = false;
        std::vector<std::int32_t> tokens;
        std::vector<std::int32_t> uncertain;
    };

    enum class Reading : std::uint8_t { Allowed, Refused, Uncertain };

    CallFramingTable(std::shared_ptr<const std::vector<std::string>> vocabulary, std::int32_t tool_call);

    // `key` as the table stores it: a JSON depth past the longest token's reads like that depth.
    [[nodiscard]] Key normalized(Key key) const noexcept;
    // The entry of a normalized key.
    [[nodiscard]] const Entry& entry(const Key& key) const;
    // How `bytes` read from `key` (no `<tool_call>` token among them).
    [[nodiscard]] static Reading read(const Key& key, std::string_view bytes);

    [[nodiscard]] const std::vector<std::string>& vocabulary() const noexcept { return *vocabulary_; }
    // The tokens with no bytes, other than the `<tool_call>` token.
    [[nodiscard]] const std::vector<std::int32_t>& empty_tokens() const noexcept { return empty_; }

private:
    [[nodiscard]] Entry make(const Key& key) const;

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::int32_t tool_call_;
    int longest_ = 0;
    std::vector<std::int32_t> empty_;
    std::vector<std::int32_t> value_ends_; // a `>`
    std::vector<std::int32_t> json_ends_;  // a `}`, `]` or line break
    std::vector<std::int32_t> name_ends_;  // a `<`, `>`, `\r` or line break
    std::vector<std::vector<std::int32_t>> first_byte_;
    mutable std::mutex mutex_;
    mutable std::unordered_map<Key, Entry, KeyHash> entries_;
};

} // namespace infernix::models::qwen3_5::frontend
