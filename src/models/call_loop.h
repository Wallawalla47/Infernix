#pragma once

// The guard on a tool call that never ends. Under the tool constraints a turn cannot end inside a call, so a model that
// lost its way there (a string whose closing quote it takes for written, a parameter it did not mean to open) can only write on, and
// soon repeats itself to the output's limit. A session reads the bytes of its calls through this guard and ends the turn where it
// fires, as the output's limit does: the calls completed before stay, the open one is never called.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace infernix::models {

inline constexpr std::uint32_t kCallLoopCheckTokens = 256; // of the calls' tokens, between two looks
inline constexpr std::size_t kCallLoopRepeats       = 4;   // how often the end of the text repeats one passage at least
// The end that repeats: as written, and with every run of digits read as one digit (a counting loop), which a table of
// numbers also does, so that reading looks at four times as much.
inline constexpr std::size_t kCallLoopBytes       = 8192;
inline constexpr std::size_t kCallLoopFoldedBytes = 4 * kCallLoopBytes;

// Whether the last `bytes` of `text` are one passage repeated at least kCallLoopRepeats times (the first may be cut).
[[nodiscard]] bool repeats_at_end(std::string_view text, std::size_t bytes);

// Part of what a session's preview copies.
class CallLoopGuard {
public:
    // `counting`: also read with every run of digits as one digit.
    explicit CallLoopGuard(bool counting = true) noexcept : counting_(counting) {}
    // Reads one generated token of a call. It looks at fixed counts of the request's own tokens, never at a round's end,
    // so the drafts cannot move where it fires.
    void read(std::string_view bytes);
    [[nodiscard]] bool detected() const noexcept { return detected_; }

private:
    std::string tail_, folded_;
    std::uint32_t tokens_ = 0;
    bool counting_ = true, digits_ = false, detected_ = false;
};

// The same trap in a JSON answer (response_format): inside a string that is open the turn cannot end, so a model that lost its way
// there writes on to the output's limit. Everywhere else in the answer the grammar lets it close what is open, so a long table of
// equal rows is its own choice and stays: each string is read for itself. As written only: a string may hold a long table of numbers.
class JsonAnswerLoopGuard {
public:
    // Reads one generated token of the answer (or, once, the part of it the prompt already holds).
    void read(std::string_view bytes);
    [[nodiscard]] bool detected() const noexcept { return string_.detected(); }

private:
    CallLoopGuard string_{false};
    bool open_ = false, escaped_ = false;
};

} // namespace infernix::models
