#include "serve/tool_loop_guard.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace infernix::serve {
namespace {

// Arguments compared as JSON: nlohmann::json keeps object keys sorted, so key order and spacing drop out. Text that
// does not parse compares as sent.
std::string canonical_arguments(const std::string& arguments) {
    try {
        return nlohmann::json::parse(arguments).dump();
    } catch (const nlohmann::json::exception&) { return arguments; }
}

// A tool result's comparable text (the error flag, then each text part, length-prefixed), or nullopt when it carries
// media.
std::optional<std::string> result_key(const ChatTurn& turn) {
    std::string key = turn.tool_result_is_error ? "E" : "O";
    for (const ContentPart& part : turn.content) {
        if (part.kind != ContentKind::Text || part.omitted_media) { return std::nullopt; }
        key += std::to_string(part.text.size());
        key += ':';
        key += part.text;
    }
    // The definitions a search result loads are what the model reads of it.
    for (const ToolDefinition& tool : turn.loaded_tools) {
        for (const std::string* field : {&tool.name, &tool.description, &tool.input_schema_json}) {
            key += 'T' + std::to_string(field->size()) + ':' + *field;
        }
    }
    return key;
}

// One step's key: each call's name, canonical arguments and result, sorted (parallel calls in any order are the same
// step). `results` are the tool turns that follow the assistant turn.
std::optional<std::string> step_key(const ChatTurn& assistant, std::span<const ChatTurn> results) {
    std::vector<std::string> calls;
    calls.reserve(assistant.tool_calls.size());
    for (std::size_t i = 0; i < assistant.tool_calls.size(); ++i) {
        const ToolCall& call = assistant.tool_calls[i];
        const ChatTurn* answer = nullptr;
        for (const ChatTurn& result : results) {
            if (!call.id.empty() && result.tool_call_id == call.id) { answer = &result; }
        }
        if (answer == nullptr && i < results.size() && results[i].tool_call_id.empty()) { answer = &results[i]; }
        std::string entry = std::to_string(call.name.size()) + ':' + call.name;
        const std::string arguments = canonical_arguments(call.arguments_json);
        entry += std::to_string(arguments.size()) + ':' + arguments;
        if (answer != nullptr) {
            const std::optional<std::string> result = result_key(*answer);
            if (!result) { return std::nullopt; }
            entry += *result;
        } else {
            entry += '-';
        }
        calls.push_back(std::move(entry));
    }
    std::sort(calls.begin(), calls.end());
    std::string key;
    for (const std::string& call : calls) {
        key += std::to_string(call.size());
        key += '|';
        key += call;
    }
    return key;
}

// A text turn that came with a step's results: Anthropic tool results with text beside them lower to the tool turns
// and then a user turn (Claude Code attaches its reminders so), and mid-conversation system messages follow them.
bool annotation(const ChatTurn& turn) noexcept {
    return (turn.role == ChatRole::User || turn.role == ChatRole::System || turn.role == ChatRole::Developer) &&
           turn.tool_calls.empty();
}

struct TrailingSteps {
    std::vector<std::string> keys; // oldest first
    std::size_t last_result = 0;   // the latest step's last tool turn (valid when keys is not empty)
};

// The conversation's trailing tool steps: (assistant turn with calls, the tool turns after it, the text turns that came
// with them) groups, back from the end to the first message that is none of these. A step's text turns are part of
// its key, so a new instruction from the user makes its step differ.
TrailingSteps trailing_steps(const std::vector<ChatTurn>& messages) {
    TrailingSteps out;
    std::size_t end = messages.size();
    while (end > 0) {
        std::size_t results_end = end;
        while (results_end > 0 && annotation(messages[results_end - 1])) { --results_end; }
        if (results_end == 0 || messages[results_end - 1].role != ChatRole::Tool) { break; }
        std::size_t begin = results_end;
        while (begin > 0 && messages[begin - 1].role == ChatRole::Tool) { --begin; }
        if (begin == 0) { break; }
        const ChatTurn& assistant = messages[begin - 1];
        if (assistant.role != ChatRole::Assistant || assistant.tool_calls.empty()) { break; }
        std::optional<std::string> key =
            step_key(assistant, std::span<const ChatTurn>(messages.data() + begin, results_end - begin));
        if (!key) { break; }
        bool comparable = true;
        for (std::size_t i = results_end; i < end && comparable; ++i) {
            const std::optional<std::string> text = result_key(messages[i]);
            comparable = text.has_value();
            if (comparable) { *key += "|t" + std::to_string(static_cast<int>(messages[i].role)) + *text; }
        }
        if (!comparable) { break; }
        if (out.keys.empty()) { out.last_result = results_end - 1; }
        out.keys.push_back(std::move(*key));
        end = begin - 1;
    }
    std::reverse(out.keys.begin(), out.keys.end());
    return out;
}

// Whether the request chose its thinking itself: the field, an effort, or either as a template kwarg (not null).
bool chose_thinking(const GenerationRequest& request) {
    if (request.enable_thinking || request.reasoning_effort) { return true; }
    if (request.chat_template_kwargs_json.empty()) { return false; }
    try {
        const nlohmann::json kwargs = nlohmann::json::parse(request.chat_template_kwargs_json);
        if (!kwargs.is_object()) { return false; }
        for (const char* key : {"enable_thinking", "reasoning_effort"}) {
            if (kwargs.contains(key) && !kwargs[key].is_null()) { return true; }
        }
    } catch (const nlohmann::json::exception&) { return true; } // resolve_prompt_semantics refuses it anyway
    return false;
}

// The loop that the steps end in.
std::optional<ToolLoop> loop_of(const std::vector<std::string>& steps) {
    std::optional<ToolLoop> best;
    for (std::uint32_t period = 1; period <= kToolLoopMaxPeriod && 2 * period <= steps.size(); ++period) {
        std::size_t run = period; // steps[i] == steps[i - period] for every i in the run past its first cycle
        while (run < steps.size() && steps[steps.size() - 1 - run] == steps[steps.size() - 1 - run + period]) { ++run; }
        const auto repeats = static_cast<std::uint32_t>(run / period);
        if (repeats < 2) { continue; }
        // A cycle that is itself a shorter cycle repeated (AAA of A) is that shorter loop, already a candidate.
        bool primitive = true;
        for (std::uint32_t divisor = 1; divisor < period && primitive; ++divisor) {
            if (period % divisor != 0) { continue; }
            bool periodic = true;
            for (std::uint32_t i = 0; i + divisor < period && periodic; ++i) {
                periodic = steps[steps.size() - period + i] == steps[steps.size() - period + i + divisor];
            }
            primitive = !periodic;
        }
        if (!primitive) { continue; }
        const ToolLoop candidate{.period = period, .repeats = repeats, .steps = static_cast<std::uint32_t>(run)};
        // A cycle the guard fires on outranks one it does not, so a long ineligible cycle cannot mask a short loop;
        // among equals the most repeats win, and the shortest period a tie.
        const bool fires = tool_loop_guard_fires(candidate);
        if (!best || (fires && !tool_loop_guard_fires(*best)) ||
            (fires == tool_loop_guard_fires(*best) && repeats > best->repeats)) {
            best = candidate;
        }
    }
    return best;
}

} // namespace

std::optional<ToolLoop> trailing_tool_loop(const GenerationRequest& request) { return loop_of(trailing_steps(request.messages).keys); }

bool tool_loop_guard_fires(const ToolLoop& loop) noexcept {
    // Only the turn a cycle completes on: a cycle of several steps would otherwise fire on each of them.
    if (loop.period == 0 || loop.steps % loop.period != 0) { return false; }
    const std::uint32_t r = loop.repeats;
    return r == kToolLoopFirstRepeats || r == 2 * kToolLoopFirstRepeats || r == 4 * kToolLoopFirstRepeats ||
           (r > 4 * kToolLoopFirstRepeats && (r - 4 * kToolLoopFirstRepeats) % (8 * kToolLoopFirstRepeats) == 0);
}

std::string tool_loop_note(const ToolLoop& loop) {
    const std::string times = std::to_string(loop.repeats);
    if (loop.period == 1) {
        return "[Note: this same tool call has now returned this same result " + times +
               " times in a row. Repeating it will not change the result. Try a different approach, or tell the "
               "user what is blocking you.]";
    }
    return "[Note: the same sequence of " + std::to_string(loop.period) +
           " tool calls has now returned the same results " + times +
           " times in a row. Repeating it will not change the results. Try a different approach, or tell the user "
           "what is blocking you.]";
}

std::optional<GuardedRequest> apply_tool_loop_guard(const GenerationRequest& request, std::optional<float> server_presence_penalty,
                                                    const infernix::ModelSamplingDefaults& artifact) {
    const TrailingSteps steps          = trailing_steps(request.messages);
    const std::optional<ToolLoop> loop = loop_of(steps.keys);
    if (!loop || !tool_loop_guard_fires(*loop)) { return std::nullopt; }
    GenerationRequest out = request;
    ContentPart note;
    note.kind     = ContentKind::Text;
    note.type_raw = "text";
    note.text     = "\n\n" + tool_loop_note(*loop);
    // On the latest step's last tool result, before any text turn that came with it.
    out.messages[steps.last_result].content.push_back(std::move(note));
    // Thinking on where the request left it to the server: an explicit choice (the field, an effort, or either as a
    // template kwarg) stands, and resolve_prompt_semantics would refuse a conflicting pair.
    if (!chose_thinking(request)) { out.enable_thinking = true; }
    // Raised from the penalty the request would run with: its own, else the server's preset, else the artifact's (of the
    // two, the larger: the guard can turn thinking on).
    const double inherited = request.sampling.presence_penalty.value_or(
        server_presence_penalty.value_or(std::max(artifact.thinking.presence_penalty, artifact.non_thinking.presence_penalty)));
    out.sampling.presence_penalty = std::max(inherited, kToolLoopPresencePenalty);
    return GuardedRequest{.request = std::move(out), .loop = *loop};
}

} // namespace infernix::serve
