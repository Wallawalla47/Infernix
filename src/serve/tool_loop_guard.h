#pragma once

// The cross-turn tool-loop guard (--tool-loop-guard on; candidates BQ-02). An agent client that re-runs a failing call
// sends a conversation that ends in the same (call, result) step over and over, and the model, shown the same history,
// keeps choosing it. The guard reads the conversation's trailing tool steps and, when one step (or a cycle of up to
// kToolLoopMaxPeriod steps) has repeated 3, 6 or 12 times, then every 24 more, changes the turn it fires on:
//
//   - a note is appended to the latest tool result, saying how often that result has come back unchanged;
//   - thinking is turned on where the request left it to the server's default (a client's explicit
//     enable_thinking / reasoning_effort choice stands);
//   - the presence penalty is raised to at least kToolLoopPresencePenalty.
//
// A step is one assistant turn's tool calls with the results that answer them. Two steps are equal when they call the
// same functions with the same arguments (JSON compared after parsing, so key order and spacing do not count; call ids
// never count) and got the same results (text and error flag). A call whose result changes (a poll that is making
// progress) is a different step, so it never counts as a loop; nor does a result with an image or video (a screenshot
// is not compared), which ends the count there. The user, system and developer text turns that follow a step's results
// (Anthropic tool results with text beside them, which Claude Code attaches its reminders to, and mid-conversation
// system messages) belong to the step and count in its comparison, so a new instruction ends a loop. The note goes
// only into this request, on the latest tool result: the client's next request carries
// the model's reply, not the note, so later turns count from the same history.
//
// The guard changes only the request it fires on, and only a turn after a repeated step: off by default, as
// --reasoning-loop is (the note's words and the default are the owner's call).

#include "serve/request.h"

#include <cstdint>
#include <optional>
#include <string>

namespace infernix::serve {

inline constexpr std::uint32_t kToolLoopMaxPeriod    = 4;
inline constexpr double kToolLoopPresencePenalty = 1.5;
inline constexpr std::uint32_t kToolLoopFirstRepeats = 3;

// The trailing repetition a conversation ends in.
struct ToolLoop {
    std::uint32_t period  = 0; // steps in the repeated cycle (1: the same step each time)
    std::uint32_t repeats = 0; // whole cycles in the trailing run (at least 2 when period != 0)
    std::uint32_t steps   = 0; // steps in the trailing run (repeats * period, plus a partial cycle's)
};

// The longest trailing repetition of the conversation's tool steps, or nullopt when it does not end in a tool step
// (its results and the text turns that came with them) after at least two equal cycles. The shortest period wins a tie.
[[nodiscard]] std::optional<ToolLoop> trailing_tool_loop(const GenerationRequest& request);

// Whether the guard fires at `loop`: the turn a cycle completes its 3rd, 6th or 12th repeat, then every 24th after.
[[nodiscard]] bool tool_loop_guard_fires(const ToolLoop& loop) noexcept;

// The note appended to the latest tool result when the guard fires.
[[nodiscard]] std::string tool_loop_note(const ToolLoop& loop);

// The request the guard runs instead of `request`, with the loop it fired on, or nullopt when it does not fire. The
// guarded request does not fire again: its note makes its latest step differ from the ones before.
struct GuardedRequest {
    GenerationRequest request;
    ToolLoop loop;
};
// `server_presence_penalty` is the server's own preset, which a request without one inherits, and `artifact` the model's, which
// holds where the server has none: the guard only raises them.
[[nodiscard]] std::optional<GuardedRequest> apply_tool_loop_guard(const GenerationRequest& request,
                                                                  std::optional<float> server_presence_penalty = std::nullopt,
                                                                  const infernix::ModelSamplingDefaults& artifact = {});

} // namespace infernix::serve
