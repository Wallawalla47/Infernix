#pragma once

// A round's published text and the stop strings over it, shared by the output sessions of Inkling 2, Mistral 5 and Muse
// Glimmer. A session decides which channel a token's text goes to; this decides what of it may be published.

#include "infernix/types/generation.h"
#include "infernix/types/request.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models {

// The text one committed round publishes, a delta a run of one channel.
class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept { return values_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }
    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }
    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }
    // Constrained calls' steps: such a call is published while it is written. Free ones arrive whole at the turn's end
    // (OutputSession::take_tool_calls).
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return tool_calls_; }
    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return tool_calls_; }

    void clear() noexcept {
        values_.clear();
        tool_calls_.clear();
    }
    // Appends `text` to the last delta when it is the channel's, else as a new delta.
    void append(OutputChannel channel, std::string_view text);
    // Joins a step to the last one when it goes on with the same call.
    void append(ToolCallDelta step);

private:
    std::vector<OutputDelta> values_;
    std::vector<ToolCallDelta> tool_calls_;
};

// The stop string that ends a round, and the round's output up to it.
struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0; // its index in StopPolicy::strings
    PublishedOutput output;
};

// Whether a match there comes before `current`: by token, then by byte, then by declaration.
[[nodiscard]] bool precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut, std::uint32_t declaration_order,
                            const StopMatch& current) noexcept;

// What each channel holds back because it may start a stop string. Part of a session's round state: a preview works on a
// copy.
class StopChannels {
public:
    // Publishes `text` on `channel` into `emitted`, all but what may start a stop string. With `best`, the round's
    // earliest match so far, a match of this text that precedes it replaces it.
    void feed(OutputChannel channel, std::string_view text, const StopPolicy& policy, PublishedOutput& emitted,
              std::uint32_t committed_tokens, StopMatch* best);
    // Publishes what `channel` held: the text a stop string can span ends here.
    void flush(OutputChannel channel, PublishedOutput& emitted);
    // Drops what both hold (a match ended the output).
    void drop() noexcept { held_ = {}; }

private:
    std::array<std::string, 2> held_;
    std::uint64_t fed_ = 0; // bytes of both channels: a match's place in the round
};

} // namespace infernix::models
