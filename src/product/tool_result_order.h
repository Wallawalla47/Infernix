#pragma once

#include "infernix/types.h"

#include <cstddef>
#include <iterator>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::product {

// The tool results that answer one assistant turn's calls follow the calls' order, as on the
// Responses and Messages endpoints: the template renders results without their ids, so results a
// client returns as they finish (parallel tool runners) would otherwise read as answers to the wrong
// calls. Only a run whose ids are unique and name exactly the turn's calls is reordered; any other
// run keeps the order received. Turn is a chat message with role, tool_calls and tool_call_id (the
// Engine's ChatMessage, or the serving layer's ChatTurn): the CLI history and the Chat endpoint
// share this one implementation.
template <class Turn> void order_tool_results(std::vector<Turn>& messages) {
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const auto& calls = messages[index].tool_calls;
        if (messages[index].role != ChatRole::Assistant || calls.size() < 2) { continue; }
        const std::size_t first = index + 1;
        std::size_t end         = first;
        while (end < messages.size() && messages[end].role == ChatRole::Tool) { ++end; }
        if (end - first != calls.size()) { continue; }
        std::unordered_map<std::string_view, std::size_t> position;
        position.reserve(calls.size());
        bool ordered = true, unique = true;
        for (std::size_t call = 0; call < calls.size() && unique; ++call) {
            unique = !calls[call].id.empty() && position.emplace(calls[call].id, call).second;
        }
        std::vector<std::size_t> slot(calls.size());
        std::vector<bool> taken(calls.size(), false);
        for (std::size_t result = first; result < end && unique; ++result) {
            const auto found = position.find(messages[result].tool_call_id);
            unique           = found != position.end() && !taken[found->second];
            if (!unique) { break; }
            taken[found->second] = true;
            slot[result - first] = found->second;
            ordered              = ordered && found->second == result - first;
        }
        if (!unique || ordered) { continue; }
        std::vector<Turn> results(calls.size());
        for (std::size_t result = first; result < end; ++result) {
            results[slot[result - first]] = std::move(messages[result]);
        }
        std::move(results.begin(), results.end(), messages.begin() + static_cast<std::ptrdiff_t>(first));
        index = end - 1;
    }
}

} // namespace infernix::product
