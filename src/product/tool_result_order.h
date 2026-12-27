#pragma once

#include "infernix/types/prompt.h"

#include <cstddef>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::product {

// The tool results that answer one assistant turn's calls follow the calls' order, as on the
// Responses and Messages endpoints: the template renders results without their ids, so results a
// client returns as they finish (parallel tool runners) would otherwise read as answers to the wrong
// calls. A run that is a prefix of the turn's calls is put into call order. Turn is a chat message with role, tool_calls and tool_call_id (the
// Engine's ChatMessage, or the serving layer's ChatTurn): the CLI history and the Chat endpoint
// share this one implementation.
//
// The results after a turn of two or more calls must be a prefix of the calls, each once, as on the
// Responses endpoint: a run that answers a later call without the earlier ones, repeats an id or names
// another call would read as the answers of the earlier calls, so it is refused. Where two calls share
// an id (the empty one included), only position says which result answers which: one result per call,
// each with its call's id, is taken as sent, and anything else is refused. A single call needs no id to
// be matched. The returned text is the refusal reason (empty when the history is accepted); the caller
// reports it in its own way.
template <class Turn> [[nodiscard]] std::string order_tool_results(std::vector<Turn>& messages) {
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const auto& calls = messages[index].tool_calls;
        if (messages[index].role != ChatRole::Assistant || calls.size() < 2) { continue; }
        const std::size_t first = index + 1;
        std::size_t end         = first;
        while (end < messages.size() && messages[end].role == ChatRole::Tool) { ++end; }
        if (end == first) { continue; }
        std::unordered_map<std::string_view, std::size_t> position;
        position.reserve(calls.size());
        const std::string* shared = nullptr;
        for (std::size_t call = 0; call < calls.size(); ++call) {
            if (!position.emplace(calls[call].id, call).second) { shared = &calls[call].id; }
        }
        const std::size_t count = end - first;
        if (shared != nullptr) {
            bool by_position = count == calls.size();
            for (std::size_t call = 0; by_position && call < count; ++call) {
                by_position = messages[first + call].tool_call_id == calls[call].id;
            }
            if (by_position) { continue; }
            return "tool results cannot be matched: two calls of the preceding assistant message have the "
                   "same id \"" + *shared + "\"; give each call its own id";
        }
        std::vector<std::size_t> slot(count);
        std::vector<bool> taken(calls.size(), false);
        bool ordered = true;
        for (std::size_t result = first; result < end; ++result) {
            const std::string& id = messages[result].tool_call_id;
            const auto found      = position.find(id);
            if (found == position.end()) {
                return "tool result \"" + id + "\" names no call of the preceding assistant message";
            }
            if (taken[found->second]) { return "tool result \"" + id + "\" is repeated"; }
            taken[found->second] = true;
            slot[result - first] = found->second;
            ordered              = ordered && found->second == result - first;
        }
        for (std::size_t call = 0; call < count; ++call) {
            if (!taken[call]) {
                return "the tool results must answer the preceding assistant message's calls from the first, "
                       "but the result of call " + std::to_string(call + 1) + " (id \"" + calls[call].id +
                       "\") is missing";
            }
        }
        if (ordered) { continue; }
        std::vector<Turn> results(count);
        for (std::size_t result = first; result < end; ++result) {
            results[slot[result - first]] = std::move(messages[result]);
        }
        std::move(results.begin(), results.end(), messages.begin() + static_cast<std::ptrdiff_t>(first));
        index = end - 1;
    }
    return {};
}

} // namespace infernix::product
