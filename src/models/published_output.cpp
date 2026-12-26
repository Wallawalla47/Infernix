#include "models/published_output.h"

#include "models/output_text.h"

#include <utility>

namespace infernix::models {
namespace {

std::size_t channel_index(OutputChannel channel) noexcept { return channel == OutputChannel::Reasoning ? 0 : 1; }

} // namespace

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!values_.empty() && values_.back().channel == channel) {
        values_.back().text.append(text);
    } else {
        values_.push_back(OutputDelta{.channel = channel, .text = std::string(text)});
    }
}

void PublishedOutput::append(ToolCallDelta step) {
    if (tool_calls_.empty() || tool_calls_.back().index != step.index || tool_calls_.back().complete) {
        tool_calls_.push_back(std::move(step));
        return;
    }
    tool_calls_.back().arguments.append(step.arguments);
    tool_calls_.back().complete = step.complete;
}

bool precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut, std::uint32_t declaration_order,
              const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) { return committed_tokens < current.committed_tokens; }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

void StopChannels::feed(OutputChannel channel, std::string_view text, const StopPolicy& policy, PublishedOutput& emitted,
                        std::uint32_t committed_tokens, StopMatch* best) {
    if (text.empty()) { return; }
    std::string& held          = held_[channel_index(channel)];
    std::string combined       = held;
    const std::size_t old_held = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = fed_ - old_held;
    if (best != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel || stop.text.empty()) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const auto order = static_cast<std::uint32_t>(declaration);
            if (!precedes(committed_tokens, combined_start + found, order, *best)) { continue; }
            PublishedOutput candidate = emitted;
            candidate.append(channel, std::string_view(combined).substr(0, found));
            if (stop.include_in_output) { candidate.append(channel, stop.text); }
            *best = StopMatch{.found             = true,
                              .committed_tokens  = committed_tokens,
                              .byte_cut          = combined_start + found,
                              .declaration_order = order,
                              .output            = std::move(candidate)};
        }
    }
    const std::size_t hold = stop_hold_size(combined, channel, policy);
    emitted.append(channel, std::string_view(combined).substr(0, combined.size() - hold));
    held = combined.substr(combined.size() - hold);
    fed_ += text.size();
}

void StopChannels::flush(OutputChannel channel, PublishedOutput& emitted) {
    std::string& held = held_[channel_index(channel)];
    emitted.append(channel, held);
    held.clear();
}

} // namespace infernix::models
