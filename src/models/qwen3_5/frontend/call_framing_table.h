#pragma once

#include "models/qwen3_5/frontend/call_framing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::text {
class GrammarCompiler;
}

namespace infernix::models::qwen3_5::frontend {

// How each vocabulary token reads from a call's framing state, for the constrained route's mask (the grammar's
// companion, ToolCallRules): one table per vocabulary, its entries made on first use and shared by every request.
//
// A token is read with the companion's answers that do not depend on the request's names (raw values and names are
// UTF-8 text, the next call opens only with the model's token, only a free-text value goes on after quoted closing
// lines): it is allowed when CallFraming reads it without a decision on the call's names or parameters (a function
// name, a parameter name a strict or declared call takes from a finite set, function, parameter, takes, may_open,
// may_close), refused when CallFraming reads it as Invalid, also after such decisions assumed taken (every one but
// takes() makes the framing Invalid when refused, so the token is refused whatever they are), and uncertain otherwise:
// the companion reads those with the request's state. The reading stops at takes(), and at a question the key no
// longer answers once an assumed decision chose the call's tool or a parameter.
// An entry lists only some tokens; every other token is
// - read by its bytes' UTF-8 alone in a raw value or an open parameter name: a raw value ends only at its
//   terminator's `>` (and the call's closing lines that more text follows continue a free-text value), and a name is
//   refused or decided only at a `<`, `>`, `\r` or line break;
// - allowed (inert) in a JSON value: it is refused or ends only at a `}`, `]` or line break;
// - refused anywhere else (the literal framing): its first byte is.
// The table has no entry for a function name or a parameter name from a finite set (tabled()): the companion reads
// those with the name index (starting()). Tokens with no bytes (special tokens, the turn's end among them) and the
// `<tool_call>` token are never listed: the companion reads the token itself and decides tokens with no bytes from the
// call's state.
class CallFramingTable {
public:
    // What the framing asks the reader that does not depend on the request's names: whether calls may follow one
    // another (parallel), whether the call names only its declared parameters (declared), whether the parameter being
    // opened has a JSON value, whether the raw value being read or opened is free text (plain: it continues past the
    // call's closing lines and may quote calls), and whether the call's parameter names are open (any name it has not
    // given: a call that is neither strict nor declared).
    struct Key {
        CallFraming::Key framing;
        bool parallel = false;
        bool declared = false;
        bool json     = false;
        bool plain    = false;
        bool open     = false;

        friend bool operator==(const Key&, const Key&) = default;
    };

    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept;
    };

    struct Entry {
        // true: `tokens` are the allowed ones and every unlisted token with bytes is refused;
        // false: `tokens` are the refused ones and every unlisted token is allowed.
        bool allowed_list = false;
        std::vector<std::int32_t> tokens;
        std::vector<std::int32_t> uncertain;
        // In a value the values grammar reads (value_key()): the allowed tokens whose reading leaves the value, which
        // the companion reads whole (every other allowed token stays in the value, where the value's matcher decides).
        std::vector<std::int32_t> leaving;
    };

    enum class Reading : std::uint8_t { Allowed, Refused, Uncertain };

    // Whether the key's state is in a value the values grammar reads (a JSON or constrained raw value, from the line
    // break after its name to the line break after its terminator).
    [[nodiscard]] static bool value_key(const Key& key) noexcept;

    CallFramingTable(const text::GrammarCompiler& compiler, std::int32_t tool_call);

    // `key` as the table stores it: a JSON depth past the longest token's reads like that depth, and the flags a state
    // cannot ask are cleared.
    [[nodiscard]] Key normalized(Key key) const noexcept;
    // Whether the table has entries for the key's state: not a function name, nor a parameter name off a deferred line
    // whose call's names are not open.
    [[nodiscard]] static bool tabled(const Key& key) noexcept;
    // The entry of a normalized, tabled key.
    [[nodiscard]] const Entry& entry(const Key& key) const;
    // How `bytes` read from `key` (no `<tool_call>` token among them); `left`, when given: whether the reading left the
    // value of a value_key() state.
    [[nodiscard]] static Reading read(const Key& key, std::string_view bytes, bool* left = nullptr);

    // The name index: the tokens whose bytes begin with `prefix`, in byte order (those equal to it first).
    [[nodiscard]] std::span<const std::int32_t> starting(std::string_view prefix) const;

    [[nodiscard]] const std::vector<std::string>& vocabulary() const noexcept { return *vocabulary_; }
    // The tokens with no bytes, other than the `<tool_call>` token.
    [[nodiscard]] const std::vector<std::int32_t>& empty_tokens() const noexcept { return empty_; }

private:
    // The refused tokens at a character boundary, the allowed tokens inside a character.
    struct Utf8Tokens {
        bool allowed_list = false;
        std::vector<std::int32_t> tokens;
    };

    [[nodiscard]] Entry make(const Key& key) const;

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::int32_t tool_call_;
    int longest_ = 0;
    std::vector<std::int32_t> empty_;
    std::vector<std::int32_t> value_ends_; // a `>`
    std::vector<std::int32_t> json_ends_;  // a `}`, `]` or line break
    std::vector<std::int32_t> name_ends_;  // a `<`, `>`, `\r` or line break
    std::vector<std::uint8_t> ends_;       // each token's membership of those three, as bits
    std::vector<std::vector<std::int32_t>> first_byte_;
    std::array<Utf8Tokens, kUtf8States> utf8_;
    std::vector<std::int32_t> sorted_; // the tokens with bytes but the `<tool_call>` token, in byte order
    mutable std::mutex mutex_;
    mutable std::unordered_map<Key, Entry, KeyHash> entries_;
};

} // namespace infernix::models::qwen3_5::frontend
