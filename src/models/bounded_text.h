#pragma once

// A strict tool call's raw string value whose schema bounds nothing but its length (`maxLength`, `minLength`), read by
// counting (docs/maintainer/constrained-decoding.md §4.3). As a grammar such a bound is one rule for each length and each
// part of the value's terminator, whose token masks took minutes to compile at 1,000 characters (IC-D270). Counted, nothing
// compiles: a value far from its bounds costs a comparison a mask, and one close to them a few passes over short token lists.
//
// The value is the text up to the first `terminator`, of which only the first byte may begin another one (Qwen's
// "\n</parameter>", Muse's "</atem:parameter>"). It is UTF-8, which the caller's reading of the call sees to.

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models {

// The length in characters (Unicode scalar values) a value may have; `null`: the text `null` is a value as well.
struct TextBounds {
    std::int64_t least = 0;
    std::int64_t most  = 0;
    bool null          = false;
};

// The bounds of a property whose values are raw strings with a length bound and no other assertion, `null` beside them
// allowed; nullopt for any other property, and for bounds that admit no value. `document` resolves its references.
[[nodiscard]] std::optional<TextBounds> length_bounds(const nlohmann::ordered_json& property, const nlohmann::ordered_json& document);

// The reading of one value: the characters so far, and how much of the terminator is held after them (it may still turn out
// to be text).
class BoundedText {
public:
    explicit BoundedText(const TextBounds& bounds) noexcept : bounds_(bounds) {}

    // Reads a byte of the value or its terminator. Ended, Refused: the terminator is complete, after a value within the bounds or
    // not; a value past its upper bound is not refused here but by open().
    enum class Step : std::uint8_t { Text, Ended, Refused };
    [[nodiscard]] Step step(char byte, std::string_view terminator) noexcept;
    // Whether some continuation still gives a value within the bounds.
    [[nodiscard]] bool open() const noexcept;

    [[nodiscard]] const TextBounds& bounds() const noexcept { return bounds_; }
    [[nodiscard]] std::int64_t count() const noexcept { return count_; }
    [[nodiscard]] std::size_t held() const noexcept { return held_; }
    // How many bytes of `null` the text is so far; -1: it is something else.
    [[nodiscard]] int spelled() const noexcept { return spelled_; }

private:
    void text(char byte) noexcept;

    TextBounds bounds_;
    std::int64_t count_ = 0;
    std::uint8_t held_  = 0;
    std::int8_t spelled_ = 0;
};

// A vocabulary's tokens as such a value reads them; built once per vocabulary and terminator.
class BoundedTextTokens {
public:
    BoundedTextTokens(std::shared_ptr<const std::vector<std::string>> vocabulary, std::string terminator);

    [[nodiscard]] std::string_view terminator() const noexcept { return terminator_; }
    // Reads `bytes` until the terminator is complete; false when no continuation (or, past the terminator, no value) is within
    // the bounds.
    [[nodiscard]] bool admits(BoundedText value, std::string_view bytes) const noexcept;
    // Clears the tokens of `mask` that no value within the bounds takes at `value`. Tokens without bytes are left as they are.
    void filter(const BoundedText& value, std::span<std::uint32_t> mask) const;

private:
    // Tokens of up to this many characters are cleared through one bitset for each number, longer ones one by one.
    static constexpr std::int64_t kTabled = 64;
    struct Token {
        std::int32_t id;
        std::int32_t characters; // in all
        std::int32_t held;       // of them at the end, the bytes that may begin the terminator
    };

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::string terminator_;
    std::int64_t longest_ = 0; // characters of the longest token
    // For a room of n - 1 characters: every token but the plain ones (no terminator in them or begun at their end) that need more.
    // A room of -1 has no place even for the later bytes of a character.
    std::vector<std::vector<std::uint32_t>> fits_;
    std::vector<Token> long_;     // the plain tokens of more than kTabled characters
    std::vector<Token> begins_;   // the tokens that end with the terminator's beginning
    std::vector<std::int32_t> ends_; // the tokens that hold the whole terminator
    std::vector<std::vector<std::int32_t>> continues_; // per byte of the terminator but the first: the tokens that begin with it
    std::vector<std::vector<std::int32_t>> null_;      // per byte of `null`: the tokens that spell its rest, or a part of it
};

} // namespace infernix::models
