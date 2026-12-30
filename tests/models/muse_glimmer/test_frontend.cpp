
#include "slower.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "runtime/contract/execution.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace muse = infernix::models::muse_glimmer;
using namespace infernix;
using Json = nlohmann::ordered_json;
using Path = std::filesystem::path;

std::string read(const Path& file) {
    std::ifstream f(file, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot read " + file.string()); }
    return {std::istreambuf_iterator<char>(f), {}};
}

void require(bool good, std::string_view why) {
    if (!good) { throw std::runtime_error(std::string(why)); }
}

template<class F>
void rejects(F action, std::string_view why) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    require(false, why);
}

ChatRole role(std::string_view name) {
    if (name == "system") { return ChatRole::System; }
    if (name == "developer") { return ChatRole::Developer; }
    if (name == "user") { return ChatRole::User; }
    if (name == "assistant") { return ChatRole::Assistant; }
    if (name == "tool") { return ChatRole::Tool; }
    throw std::runtime_error("bad goldens role");
}

PromptInput prompt(const Json& data) {
    PromptInput out;
    out.options.chat_template_kwargs_json = data["kwargs"].dump();
    if (data.contains("tools")) {
        for (auto tool : data["tools"]) {
            if (tool.value("defer_loading", false)) {
                tool.erase("defer_loading");
                out.options.deferred_tool_jsons.push_back(tool.dump());
            } else {
                out.options.tool_jsons.push_back(tool.dump());
            }
        }
    }
    for (const auto& item : data["messages"]) {
        ChatMessage msg;
        msg.role = role(item["role"].get<std::string>());
        const auto& content = item["content"];
        if (content.is_string()) {
            msg.parts.push_back({.text = content.get<std::string>()});
        } else {
            for (const auto& part : content) {
                const auto type = part["type"].get<std::string>();
                if (type == "text") {
                    msg.parts.push_back({.text = part["text"].get<std::string>()});
                } else {
                    require(type == "image" || type == "video", "unknown test content part");
                    msg.parts.push_back({.kind = MessagePartKind::Media,
                        .media = {.kind = type == "image" ? MediaKind::Image : MediaKind::Video}});
                }
            }
        }
        msg.reasoning_content = item.value("reasoning_content", std::string{});
        msg.tool_call_id = item.value("tool_call_id", std::string{});
        if (item.contains("tool_calls")) {
            for (const auto& c : item["tool_calls"]) {
                msg.tool_calls.push_back({c["id"].get<std::string>(), c["function"]["name"].get<std::string>(),
                                          c["function"]["arguments"].dump()});
            }
        }
        out.messages.push_back(std::move(msg));
    }
    return out;
}

// The tokens of generated text whose <|start|>, <|message|>, <|eom|> and <|eot|> are the model's own.
std::vector<TokenId> generated(const muse::Frontend& f, std::string_view text) {
    static constexpr std::array marks{std::pair{"<|start|>", muse::kMessageStart}, std::pair{"<|message|>", muse::kMessageBody},
                                      std::pair{"<|eom|>", muse::kEndMessage}, std::pair{"<|eot|>", muse::kEndTurn}};
    std::vector<TokenId> out;
    while (!text.empty()) {
        std::size_t at = text.size();
        const std::pair<const char*, TokenId>* next = nullptr;
        for (const auto& mark : marks) {
            if (const auto found = text.find(mark.first); found < at) { at = found, next = &mark; }
        }
        for (const TokenId id : f.tokenize_text(text.substr(0, at))) { out.push_back(id); }
        if (!next) { break; }
        out.push_back(next->second);
        text.remove_prefix(at + std::string_view(next->first).size());
    }
    return out;
}

struct Walk {
    bool legal = true;       // every token was in its position's mask
    std::size_t refused = 0; // the first that was not
    bool finished = false;
    std::string content, reasoning;
    std::vector<GeneratedToolCall> calls;
    std::vector<ToolCallDelta> steps; // the calls as a stream received them, one entry a call
    std::size_t pieces = 0;           // the steps that brought them
};

// Feeds a turn token by token, each checked against its position's mask. `strays`: tokens no mask may hold. At every position
// of a constrained turn an end the mask does not hold is refused, and the session goes on from its committed state.
Walk walk(const muse::Frontend& f, muse::OutputSession& session, std::string_view turn, std::span<const TokenId> strays = {}) {
    Walk out;
    const auto ids = generated(f, turn);
    std::vector<std::uint32_t> words((202048 + 31) / 32);
    const auto held = [&](TokenId id) { return (words[static_cast<std::size_t>(id) / 32] >> (id % 32) & 1U) != 0; };
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (session.constrained()) {
            require((session.grammar_masks({}, words, {}).dead & 1U) == 0, "a legal turn met a dead end");
            for (const TokenId id : strays) { require(!held(id), "a mask holds a token the turn never admits"); }
            if (!held(ids[i])) {
                out.legal = false, out.refused = i;
                return out;
            }
            for (const TokenId end : {muse::kEndTurn, muse::kEndMessage, muse::kMessageBody}) {
                if (held(end)) { continue; }
                bool refused = false;
                try {
                    (void)session.preview_model({&end, 1}, 4096, FinishReason::OutputLimit);
                } catch (const runtime::RequestOutputError&) { refused = true; }
                require(refused, "an end outside the mask was not refused");
                session.discard_preview();
            }
        }
        const auto step = [&] {
            try {
                return session.preview_model(std::span(ids).subspan(i, 1), 4096, FinishReason::OutputLimit);
            } catch (const std::exception& error) {
                throw std::runtime_error(std::string(error.what()) + " at token " + std::to_string(i) + " (" +
                                         std::to_string(ids[i]) + ") of " + std::string(turn));
            }
        }();
        const auto published = session.commit_preview();
        for (const auto& delta : published) {
            (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
        }
        for (const auto& piece : published.tool_calls()) {
            ++out.pieces;
            const bool opens = piece.index == out.steps.size();
            require(opens ? !piece.name.empty() : piece.name.empty() && piece.index + 1U == out.steps.size() && !out.steps.back().complete,
                    "a call's steps come in order, the name first");
            if (opens) {
                out.steps.push_back(piece);
            } else {
                out.steps.back().arguments += piece.arguments;
                out.steps.back().complete = piece.complete;
            }
        }
        out.finished = step.finished();
    }
    out.calls = session.take_tool_calls();
    if (session.constrained() && out.finished) {
        require(out.steps.size() == out.calls.size(), "the stream's calls are the turn's");
        for (std::size_t i = 0; i < out.calls.size(); ++i) {
            require(out.steps[i].complete && out.steps[i].name == out.calls[i].name && out.steps[i].arguments == out.calls[i].arguments_json,
                    "a call is what its steps say");
        }
    }
    return out;
}

constexpr std::string_view kThink = " to=self<|message|>Let me see.<|eom|><|start|>assistant";

void constrained_turns(const muse::Frontend& f) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Weather?"}}});
    input.options.chat_template_kwargs_json = R"({"current_date":"2026-12-19"})";
    const auto bare = f.prepare(input);
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"weather","strict":true,"parameters":{"type":"object","properties":{)"
        R"("city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}}})",
        R"({"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})"};
    const auto tools = f.prepare(input);
    const auto turn  = [](std::string_view body) { return std::string(kThink) + std::string(body) + "<|eot|>"; };
    const auto call  = [](std::string_view name, std::string_view lines) {
        return " to=" + std::string(name) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + std::string(name) +
               "\">\n" + std::string(lines) + "</atem:invoke>\n</atem:function_calls>";
    };
    const std::string city = "<atem:parameter name=\"city\">Z\xC3\xBCrich <b>&</atem:parameter>\n";
    const std::string days = "<atem:parameter name=\"days\">3</atem:parameter>\n";
    const std::array<TokenId, 2> strays{muse::kBos, 200018};

    const OutputConstraint schema{.kind = OutputConstraintKind::JsonSchema,
        .source = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})"};
    auto json = f.make_output_session(bare, {}, {}, {}, schema);
    auto got  = walk(f, json, turn(" to=user<|message|>{\"ok\": true}"), strays);
    require(got.legal && got.finished && got.content == "{\"ok\": true}" && got.reasoning == "Let me see.", "JSON answer");
    auto loose = f.make_output_session(bare, {}, {}, {}, schema);
    require(!walk(f, loose, turn(" to=user<|message|>Sure")).legal, "a schema's answer took free text");
    auto early = f.make_output_session(bare, {}, {}, {}, schema);
    require(!walk(f, early, " to=self<|message|>Hm<|eot|>").legal, "a constrained turn ended inside its reasoning");

    const auto session = [&](ToolChoice choice) { return f.make_output_session(tools, {}, {}, {}, {}, choice); };
    auto one = session({.mode = ToolChoiceMode::Required});
    got      = walk(f, one, turn(call("weather", city + days)), strays);
    require(got.legal && got.calls.size() == 1 && got.calls[0].name == "weather" &&
            Json::parse(got.calls[0].arguments_json) == Json({{"city", "Z\xC3\xBCrich <b>&"}, {"days", 3}}) && got.pieces > 5,
            "required strict call, as it is written");
    {
        auto multiple = input;
        auto forecast = input.options.tool_jsons.front();
        forecast.replace(forecast.find("weather"), 7, "forecast");
        multiple.options.tool_jsons.push_back(forecast);
        multiple.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"label","strict":true,"parameters":{"type":"object","properties":{)"
            R"("text":{"type":"string"},"code":{"type":"string","pattern":"^A+$"}},"required":["text","code"],"additionalProperties":false}}})");
        const auto prompt = f.prepare(multiple);
        const auto make = [&] { return f.make_output_session(prompt, {}, {}, {}, {}, {.mode = ToolChoiceMode::Required}); };
        auto parallel = make();
        const auto reply = walk(f, parallel, turn(call("weather", city + days) + "<|eom|><|start|>assistant" +
                                                  call("forecast", city + days)));
        require(reply.legal && reply.calls.size() == 2 && reply.calls[0].name == "weather" &&
                reply.calls[1].name == "forecast", "strict calls with identical schemas lost their names");
        const std::string text = "<atem:parameter name=\"text\">a</atem:parX></atem:parameter>\n";
        const std::string code = "<atem:parameter name=\"code\">AA</atem:parameter>\n";
        auto label = make();
        const auto both = walk(f, label, turn(call("weather", city + days) + "<|eom|><|start|>assistant" +
                                              call("label", text + code)));
        require(both.legal && both.calls.size() == 2 &&
                Json::parse(both.calls[1].arguments_json) == Json({{"text", "a</atem:parX>"}, {"code", "AA"}}),
                "different strict schemas lost a raw string or its delimiter");
        auto bad = make();
        require(!walk(f, bad, turn(call("label", text + "<atem:parameter name=\"code\">AB</atem:parameter>\n"))).legal,
                "label lost its pattern");
        auto incomplete = make();
        require(!walk(f, incomplete, turn(call("forecast", city))).legal, "second strict tool lost a required parameter");
    }
    // A client that keeps its own tools: any name it can send back is one, if the message's recipient and its invocation agree.
    {
        PromptInput open = input;
        open.options.open_tool_names = true;
        const auto prompt  = f.prepare(open);
        const auto invoked = [&](std::string_view to, std::string_view name) {
            auto s = f.make_output_session(prompt, {}, {}, {}, {}, ToolChoice{.mode = ToolChoiceMode::Required});
            return walk(f, s, turn(" to=" + std::string(to) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + std::string(name) +
                                   "\">\n</atem:invoke>\n</atem:function_calls>"));
        };
        const auto same = invoked("mcp__a", "mcp__a"), other = invoked("mcp__a", "mcp__b");
        require(same.legal && same.calls.size() == 1 && same.calls[0].name == "mcp__a" && same.steps.size() == 1, "a call to a tool the client keeps");
        require(other.legal && other.calls.empty() && other.steps.empty() && other.content.find("mcp__b") != std::string::npos,
                "a call whose invocation names another tool is text");
    }
    {
        // Without a grammar: a call that leaves out a property its tool requires is published, and counted (IC-D327).
        auto loose_calls = session({.constraints = ToolConstraintMode::Automatic});
        const auto part  = walk(f, loose_calls, turn(call("note", "")));
        require(part.calls.size() == 1 && loose_calls.tool_call_parse_diagnostics().required_arguments_missing == 0, "a tool that requires nothing");
        PromptInput wanting = input;
        wanting.options.tool_jsons = {R"({"type":"function","function":{"name":"note","parameters":{"type":"object","properties":)"
                                      R"({"text":{"type":"string"}},"required":["text"]}}})"};
        const auto wants = f.prepare(wanting);
        auto counted     = f.make_output_session(wants, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
        const auto bare_call = walk(f, counted, turn(call("note", "")));
        require(bare_call.calls.size() == 1 && counted.tool_call_parse_diagnostics().required_arguments_missing == 1,
                "a missing required argument was not counted");
    }
    {
        auto several = input;
        several.options.tool_jsons.push_back(R"({"type":"function","function":{"name":"save"}})");
        const auto prompt = f.prepare(several);
        auto parallel = f.make_output_session(prompt, {}, {}, {}, {}, {.mode = ToolChoiceMode::Required});
        const auto reply = walk(f, parallel, turn(call("note", city) + "<|eom|><|start|>assistant" + call("save", days)));
        require(reply.legal && reply.calls.size() == 2 && reply.calls[0].name == "note" && reply.calls[1].name == "save" &&
                    Json::parse(reply.calls[1].arguments_json) == Json({{"days", 3}}), "shared parameter rules mixed calls");
        auto mismatched = f.make_output_session(prompt, {}, {}, {}, {}, {.mode = ToolChoiceMode::Required});
        auto wrong = call("note", days);
        wrong.replace(wrong.find("note"), 4, "save");
        require(!walk(f, mismatched, turn(wrong)).legal, "recipient took another tool's invocation");
    }
    auto two                = session({.mode = ToolChoiceMode::Required});
    const std::string calls = turn(call("weather", city + days) + "<|eom|><|start|>assistant" +
                                   call("note", "<atem:parameter name=\"any\">[1, 2]</atem:parameter>\n"));
    got                     = walk(f, two, calls);
    require(got.legal && got.calls.size() == 2 && got.calls[1].arguments_json == R"({"any":[1, 2]})", "parallel calls");
    // Wherever the output's limit falls, the calls whole by then are the turn's and nothing of the open one becomes text.
    const auto ids         = generated(f, calls);
    std::size_t second_cut = 0;
    for (std::size_t n = 1; n < ids.size(); ++n) {
        auto cut        = session({.mode = ToolChoiceMode::Required});
        const auto end  = cut.preview_model(std::span(ids).first(n), static_cast<std::uint32_t>(n), FinishReason::OutputLimit);
        const auto sent = cut.commit_preview();
        std::size_t opened = 0, closed = 0;
        for (const auto& piece : sent.tool_calls()) {
            opened += piece.name.empty() ? 0U : 1U;
            closed += piece.complete ? 1U : 0U;
        }
        const auto kept = cut.take_tool_calls();
        require(end.finish_reason == FinishReason::OutputLimit && kept.size() == closed && opened - closed <= 1, "a cut turn's calls");
        for (const auto& delta : sent) { require(delta.channel != OutputChannel::Content, "a cut call became text: " + delta.text); }
        for (std::size_t i = 0; i < kept.size(); ++i) {
            require(kept[i].name == got.calls[i].name && kept[i].arguments_json == got.calls[i].arguments_json, "a call before the cut changed");
        }
        second_cut += closed == 1 && opened == 2 ? 1U : 0U;
    }
    require(second_cut > 0, "no cut fell inside the second call");
    auto single = session({.mode = ToolChoiceMode::Required, .parallel = false});
    require(!walk(f, single, turn(call("weather", city + days) + "<|eom|><|start|>assistant" + call("note", ""))).legal,
            "parallel false took two calls");
    auto missing = session({.mode = ToolChoiceMode::Required});
    require(!walk(f, missing, turn(call("weather", city))).legal, "a strict call left out a required parameter");
    auto wrong = session({.mode = ToolChoiceMode::Required});
    require(!walk(f, wrong, turn(call("weather", city + "<atem:parameter name=\"days\">three</atem:parameter>\n"))).legal,
            "a strict integer took a word");
    auto answered = session({.mode = ToolChoiceMode::Required});
    require(!walk(f, answered, turn(" to=user<|message|>No")).legal, "a required choice answered");
    auto named = session({.mode = ToolChoiceMode::Required, .allowed_names = std::vector<std::string>{"note"}});
    require(!walk(f, named, turn(call("weather", city + days))).legal, "a named choice called another tool");
    auto never = session({.mode = ToolChoiceMode::None});
    require(!walk(f, never, turn(call("note", ""))).legal, "tool choice none called");
    auto free = session({.mode = ToolChoiceMode::Auto});
    got       = walk(f, free, turn(" to=commentary<|message|>Checking.<|eom|><|start|>assistant to=user<|message|>Fine."));
    require(got.legal && got.content == "Checking.\n\nFine.", "auto choice's commentary and answer");
    rejects([&] { (void)session({.allowed_names = std::vector<std::string>{"gone"}}); }, "an undeclared choice was accepted");
}

void thinking_budget(const muse::Frontend& f) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Why?"}}});
    const auto prepared = f.prepare(input);
    auto session        = f.make_output_session(prepared, {}, {}, {.budget = 4});
    const auto opener   = generated(f, " to=self<|message|>"), thought = generated(f, "one two three four five six");
    const auto feed     = [&](std::span<const TokenId> ids) {
        const auto step = session.preview_model(ids, 512, FinishReason::OutputLimit);
        (void)session.commit_preview();
        return step;
    };
    require(session.model_token_budget_remaining(512) == 5, "the license before the reasoning");
    for (const TokenId id : opener) { (void)feed({&id, 1}); }
    require(session.model_token_budget_remaining(512) == 4 && session.reasoning_ban().close == muse::kEndMessage, "open reasoning");
    const auto step = feed(std::span(thought).first(4));
    require(step.continuation == runtime::ContinuationAction::ApplyTargetControl && !session.pending_control_tokens().empty() &&
            session.model_token_budget_remaining(512) == 0, "a used-up budget asks for its control");
    const std::vector<TokenId> control(session.pending_control_tokens().begin(), session.pending_control_tokens().end());
    require(control == generated(f, "<|eom|><|start|>assistant"), "the control closes the reasoning");
    (void)session.preview_control(control, 512);
    (void)session.commit_preview();
    for (const TokenId id : generated(f, " to=user<|message|>Because")) { (void)feed({&id, 1}); }
    require(session.thinking_stats().applied && session.reasoning_tokens() == 4 && session.model_token_budget_remaining(512) == 512,
            "the answer runs free after the control");
    // Raw output counts no reasoning, so a budget there would never act: refused, not ignored.
    rejects([&] { (void)f.make_output_session(prepared, {}, {.raw = true}, {.budget = 4}); }, "raw output took a thinking budget");
}

// Reasoning that rewrites one passage: stop ends the turn, conclude closes the reasoning, and reasoning opened again after
// that gets the answer's opener. Reasoning that repeats nothing, and the default, run on.
void reasoning_loop(const muse::Frontend& f) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Why?"}}});
    const auto prepared = f.prepare(input);
    std::string looped, varied; // varied: random words, as the guard also compares words with their digits folded
    std::minstd_rand letters(7);
    for (int i = 0; i < 400; ++i) {
        looped += "Wait, let me check the second case again because the bound may be off by one here. ";
        for (int w = 0; w < 14; ++w) {
            for (int c = 0; c < 5; ++c) { varied += static_cast<char>('a' + letters() % 26); }
            varied += ' ';
        }
    }
    const auto run = [&](std::string_view thought, ReasoningLoopAction action) {
        auto session = f.make_output_session(prepared, {}, {}, {.loop = action});
        auto ids     = generated(f, " to=self<|message|>");
        for (const TokenId id : generated(f, thought)) { ids.push_back(id); }
        runtime::OutputDecision last;
        for (std::size_t at = 0; at < ids.size(); at += 3) { // rounds of three
            last = session.preview_model(std::span(ids).subspan(at, std::min<std::size_t>(3, ids.size() - at)), 1 << 20, FinishReason::ContextCapacity);
            (void)session.commit_preview();
            if (last.finished() || !session.pending_control_tokens().empty()) { break; }
        }
        return std::pair{std::move(session), last};
    };
    for (const auto& [text, action] : {std::pair{&looped, ReasoningLoopAction::Off}, std::pair{&varied, ReasoningLoopAction::Stop}}) {
        const auto [session, last] = run(*text, action);
        require(!last.finished() && !session.thinking_stats().loop_detected, "the guard fired without a loop, or turned off");
    }
    {
        const auto [session, last] = run(looped, ReasoningLoopAction::Stop);
        const auto stats           = session.thinking_stats();
        require(last.finish_reason == FinishReason::OutputLimit && stats.loop_detected && stats.loop_thinking_tokens % 512 < 3 &&
                    stats.loop_coverage >= 0.25F && !stats.applied, "stop ends a looping turn");
    }
    {
        // Rounds as the Engine licenses them end at the check, so the guard acts at one token whatever their width.
        auto ids = generated(f, " to=self<|message|>");
        for (const TokenId id : generated(f, looped)) { ids.push_back(id); }
        const auto fires = [&](std::size_t width) {
            auto s = f.make_output_session(prepared, {}, {}, {.loop = ReasoningLoopAction::Stop});
            for (std::size_t at = 0; at < ids.size();) {
                const std::size_t n = std::min({width, ids.size() - at, static_cast<std::size_t>(s.model_token_budget_remaining(1 << 20))});
                const auto step     = s.preview_model(std::span(ids).subspan(at, n), 1 << 20, FinishReason::OutputLimit);
                (void)s.commit_preview();
                at += step.accepted_tokens;
                if (step.finished()) { return at; }
            }
            return std::size_t{0};
        };
        const std::size_t alone = fires(1);
        require(alone != 0 && fires(3) == alone && fires(8) == alone && fires(100) == alone, "a round's width moved the loop guard");
    }
    auto [session, last] = run(looped, ReasoningLoopAction::Conclude);
    const auto conclude  = [&](std::string_view with) {
        const std::vector<TokenId> control(session.pending_control_tokens().begin(), session.pending_control_tokens().end());
        require(control == generated(f, with), "the guard's control");
        (void)session.preview_control(control, 512);
        (void)session.commit_preview();
    };
    require(last.continuation == runtime::ContinuationAction::ApplyTargetControl, "conclude asks for its control");
    conclude("<|eom|><|start|>assistant");
    for (const TokenId id : generated(f, " to=self<|message|>")) { // reasoning again: its control is due at once
        (void)session.preview_model({&id, 1}, 512, FinishReason::OutputLimit);
        (void)session.commit_preview();
    }
    conclude("<|eom|><|start|>assistant to=user<|message|>");
    require(session.thinking_stats().loop_detected && session.thinking_stats().applied, "the guard's statistics");
}

void opened_answers(const muse::Frontend& f) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Is it?"}}});
    input.options.open_answer = true;
    const auto open           = f.prepare(input);
    const auto opener         = generated(f, "<|start|>assistant to=user<|message|>");
    require(std::ranges::equal(open.token_ids().last(opener.size()), opener) && !open.summary().opens_reasoning, "open answer");
    require(open.data().reply_header.empty(), "an opened answer has no header to come");
    auto session = f.make_output_session(open, {});
    auto got     = walk(f, session, "Yes<|eot|>");
    require(got.finished && got.content == "Yes", "an opened answer's first token is content");

    // /v1/decide: thinking off is the lowest effort, which an explicit one overrides.
    const auto tokens = [&] {
        const auto prompt = f.prepare(input);
        return std::vector<TokenId>(prompt.token_ids().begin(), prompt.token_ids().end());
    };
    const auto usual              = tokens();
    input.options.enable_thinking = false;
    const auto off                = tokens();
    input.options.reasoning_effort = ReasoningEffort::Low;
    require(off == tokens() && off != usual, "thinking off renders the lowest effort");
    input.options.reasoning_effort = ReasoningEffort::High;
    require(off != tokens(), "an explicit effort stays");
    { // The header a prompt's last call may verify is what the model writes first, and the text after it the first a client sees.
        input.options.open_answer = false;
        const auto header         = f.prepare(input).data().reply_header;
        input.options.open_answer = true;
        require(header == generated(f, " to=self<|message|>") && header.size() <= muse::kMostReplyHeader, "the reply's header");
        require(f.prepare_tokens({200000, 5}).data().reply_header.empty(), "a raw prompt has a header");
    }
    input.options.reasoning_effort.reset();
    input.options.enable_thinking.reset();

    input.options.open_answer  = false;
    input.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
    rejects([&] { (void)f.prepare(input); }, "continued a user message");
    input.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "It is"}}});
    const auto continued = f.prepare(input);
    const auto tail      = generated(f, "<|start|>assistant to=user<|message|>It is");
    require(std::ranges::equal(continued.token_ids().last(tail.size()), tail), "a continued message stays open");
}

// A request cancelled or expired while its prompt is prepared ends as it does on every family (PreparationControl), with or
// without media: the server answers it by its kind, not as an internal error.
void preparation_control(const muse::Frontend& f) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Hello"}}});
    const auto kind = [&](const PreparationControl& control, bool count) {
        try {
            if (count) {
                (void)f.count_tokens(input, control);
            } else {
                (void)f.prepare(input, control);
            }
        } catch (const RequestError& error) { return std::optional(error.kind()); }
        return std::optional<RequestErrorKind>{};
    };
    PreparationControl cancelled, expired;
    cancelled.cancellation = CancellationView([] { return true; });
    expired.deadline       = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    for (const bool count : {false, true}) {
        require(kind(cancelled, count) == RequestErrorKind::Cancelled, "a cancelled preparation has another kind of error");
        require(kind(expired, count) == RequestErrorKind::QueueTimeout, "an expired preparation has another kind of error");
    }
}

// Tools the conversation withdrew or redefined (PromptOptions::withdrawn_tool_names): the prompt stays as it was, and only what
// is still offered can be called.
void withdrawn_tools(const muse::Frontend& f) {
    const auto tool = [](std::string_view name, std::string_view field) {
        return R"({"type":"function","function":{"name":")" + std::string(name) +
               R"(","description":"d","parameters":{"type":"object","properties":{")" + std::string(field) +
               R"(":{"type":"string"}}}}})";
    };
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Hello"}}});
    input.options.tool_jsons = {tool("weather", "city"), tool("clock", "zone")};
    const auto listed        = f.prepare(input);
    const auto named = [&](const muse::PreparedPrompt& prompt, const char* name) {
        ToolChoice choice;
        choice.mode          = ToolChoiceMode::Required;
        choice.allowed_names = std::vector<std::string>{name};
        (void)f.make_output_session(prompt, {}, {}, {}, {}, choice);
    };
    named(listed, "weather");
    input.options.withdrawn_tool_names = {"weather"};
    const auto removed                 = f.prepare(input);
    require(std::ranges::equal(removed.token_ids(), listed.token_ids()), "a withdrawn tool changed the prompt");
    named(removed, "clock");
    bool refused = false;
    try {
        named(removed, "weather");
    } catch (const std::exception&) { refused = true; }
    require(refused, "a withdrawn tool can still be named");
    input.options.deferred_tool_jsons = {tool("weather", "place")};
    const auto redefined              = f.prepare(input);
    require(std::ranges::equal(redefined.token_ids(), listed.token_ids()), "a redefined tool changed the prompt");
    named(redefined, "weather");
    const auto& tools = redefined.data().tools->schemas;
    require(tools.size() == 2 && tools.at("weather").find("place") != std::string::npos, "a redefined tool kept its first schema");
}

// Whatever the model writes is a turn: garbled headers, missing ends and stray control tokens are text or nothing.
void garbled_turns(const muse::Frontend& f, const muse::PreparedPrompt& prompt) {
    const auto content = [&](std::string_view turn) {
        auto session   = f.make_output_session(prompt, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
        const auto got = walk(f, session, turn);
        require(got.finished, "a garbled turn did not end at its stop token");
        return got.content;
    };
    require(content(" for nobody<|message|>Hi<|eot|>") == "Hi", "a garbled header");
    require(content(" to=user<|message|>A<|start|>assistant to=user<|message|>B<|eot|>") == "A\n\nB", "a message without its end");
    require(content(" to=self<|eom|><|start|>assistant to=user<|message|>C<|eot|>") == "C", "a message without a body");
    require(content(" to=user<|message|>D<|eom|>E<|eot|>") == "DE", "text without a header");
    require(content(" to=nobody_known<|message|>F<|eot|>") == "F", "an undeclared recipient");
}

void fallbacks(const muse::Frontend& f, const muse::PreparedPrompt& with_tools, std::string_view tool) {
    const std::string open = " to=" + std::string(tool) + "<|message|><atem:function_calls>\n<atem:invoke";
    auto broken = f.make_output_session(with_tools, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
    const auto got = walk(f, broken, open + "<|eot|>");
    require(got.finished && got.calls.empty() && got.content == "<atem:function_calls>\n<atem:invoke" &&
            broken.tool_call_parse_diagnostics().fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
            "a malformed call is text");
    auto cut       = f.make_output_session(with_tools, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
    const auto ids = generated(f, open);
    const auto end = cut.preview_model(ids, static_cast<std::uint32_t>(ids.size()), FinishReason::OutputLimit);
    require(end.finish_reason == FinishReason::OutputLimit && !cut.commit_preview().empty() && !cut.has_tool_calls(),
            "an output limit inside a call ends the turn");
}

// --chat-template: a replacement renders the prompt. The session's copy archive: each message's body by who wrote it, and a second
// request of the session sees the first one's, another session's does not.
void replaced_template_and_archive(const Path& root) {
    namespace rs = runtime::speculative;
    const auto with = [&](std::string chat_template, muse::FrontendOptions options) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"),
                               read(root / "generation_config.json"), std::move(chat_template)}, std::move(options));
    };
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Name three rivers that flow into the North Sea."}}});
    const auto plain = with("{{ bos_token }}{% for m in messages %}<|start|>user<|message|>{{ m.content }}<|eot|>{% endfor %}<|start|>assistant",
                            {.max_context = 4096});
    const auto text  = plain.render(input).text;
    require(text.find("<|start|>user<|message|>") != std::string::npos && text.ends_with("<|start|>assistant") &&
                text.find("system") == std::string::npos, "the replaced template was not used");

    const auto f = with(read(root / "chat_template.jinja"), {.max_context = 4096, .ngram_archive = true});
    input.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "The Rhine, the Elbe and the Thames all flow into it."}}});
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Which of them is the longest, and by how much?"}}});
    auto first = f.prepare(input);
    const auto& data = first.data();
    const auto holds = [&](rs::NgramSourceKind kind, std::string_view words) {
        return std::ranges::any_of(data.copy_sources, [&](const auto& source) {
            const auto body = std::span<const TokenId>(data.token_ids).subspan(source.begin, source.end - source.begin);
            return source.kind == kind && f.detokenize(body) == words;
        });
    };
    require(holds(rs::NgramSourceKind::Text, "Name three rivers that flow into the North Sea.") &&
                holds(rs::NgramSourceKind::Generated, "The Rhine, the Elbe and the Thames all flow into it."),
            "a message's body is missing from the archive's sources");
    require(plain.prepare(input).data().copy_sources.empty(), "sources were named without an archive");

    rs::NgramArchive archive({.session_bytes = 32ULL << 20, .total_bytes = 64ULL << 20}); // its own bookkeeping takes some MiB
    auto request = first.bind_ngram(archive, {.key = "a"});
    require(request != nullptr && archive.publish(std::move(request), std::span<const TokenId>{}, 0), "the session kept nothing");
    auto same = f.prepare(input), other = f.prepare(input), none = f.prepare(input);
    const auto again = same.bind_ngram(archive, {.key = "a"}), apart = other.bind_ngram(archive, {.key = "b"});
    require(same.data().copy_snapshot && same.data().copy_snapshot->source_count() != 0, "a session does not see its earlier request");
    require(!other.data().copy_snapshot || other.data().copy_snapshot->source_count() == 0, "a session sees another's text");
    require(none.bind_ngram(archive, {}) == nullptr && !none.data().copy_snapshot, "a request without a session was bound");
}

// Prompts with the same beginning: a snapshot is planned where they part, at the end of the system turn, of the evidence a client's
// breakpoint closes, or of the last media item; never in text only one of them has.
void shared_beginnings(const Path& root) {
    namespace pc = runtime::prefix_cache;
    const auto assets = [&](bool vision) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"),
                               read(root / "generation_config.json"), read(root / "chat_template.jinja")}, {.max_context = 65536, .vision = vision});
    };
    const auto f = assets(false), seeing = assets(true);
    const auto part = [](std::string text) { return MessagePart{.text = std::move(text)}; };
    const auto common = [](const muse::PreparedPrompt& a, const muse::PreparedPrompt& b) {
        const auto x = a.token_ids(), y = b.token_ids();
        return static_cast<std::uint32_t>(std::ranges::mismatch(x, y).in1 - x.begin());
    };
    const auto taps = [](const muse::PreparedPrompt& p, std::uint32_t base = 0) {
        return pc::plan_taps(static_cast<std::uint32_t>(p.token_ids().size()), base, p.data().tap_hints, {}, p.data().media_exclusions, {});
    };
    const auto planned = [&](const muse::PreparedPrompt& p, std::uint32_t at) { return std::ranges::any_of(taps(p), [&](const auto& tap) { return tap.position == at && tap.boundary; }); };
    const auto deepest = [&](const muse::PreparedPrompt& p, std::uint32_t shared) { // the last planned position both prompts have
        std::uint32_t at = 0;
        for (const auto& tap : taps(p)) { at = tap.position <= shared ? std::max(at, tap.position) : at; }
        return at;
    };
    const auto marker = [](PromptCacheMarkerLocation location, std::uint32_t messages, std::uint32_t parts = 0) {
        PromptCacheMarker m;
        m.location                 = location;
        m.after_message_count      = messages;
        m.after_message_part_count = parts;
        return m;
    };
    std::string evidence;
    for (int i = 0; i < 300; ++i) { evidence += "Row " + std::to_string(i * 37) + ": the pump ran for " + std::to_string(i % 24) + " hours.\n"; }
    const auto ask = [](int question) { return "{\"criterion\":\"Question " + std::to_string(question) + "?\"}"; };

    // Evidence in the system message.
    const auto stated = [&](int question) {
        PromptInput in;
        in.messages.resize(2);
        in.messages[0].role = ChatRole::System, in.messages[1].role = ChatRole::User;
        in.messages[0].parts = {part("Answer with one letter.\n\n{\"evidence\":\"" + evidence + "\"}")};
        in.messages[1].parts = {part(ask(question))};
        return in;
    };
    {
        const auto a = f.prepare(stated(1)), b = f.prepare(stated(2));
        const auto ids      = a.token_ids();
        const auto user     = static_cast<std::uint32_t>(std::find(ids.begin() + 2, ids.end(), muse::kMessageStart) - ids.begin());
        const auto shared   = common(a, b);
        require(shared > user && planned(a, user) && shared - deepest(a, shared) < 32, "no snapshot at the end of the shared system turn");
        // The template's own few lines, which every prompt without a system message begins with.
        PromptInput plain = stated(1), other = stated(2);
        plain.messages.erase(plain.messages.begin()), other.messages.erase(other.messages.begin());
        const auto brief       = f.prepare(plain), beside = f.prepare(other);
        const auto brief_ids   = brief.token_ids();
        const auto brief_user  = static_cast<std::uint32_t>(std::find(brief_ids.begin() + 2, brief_ids.end(), muse::kMessageStart) - brief_ids.begin());
        require(brief_user >= pc::kBlockTokens && brief_user < 256 && common(brief, beside) > brief_user && planned(brief, brief_user) && planned(beside, brief_user),
                "no snapshot at the end of the template's own system turn");
    }
    // In a user message's first parts, a breakpoint behind them. With markup the template rewrites the text, and the place moves with it.
    for (const std::string& extra : {std::string(), std::string(" <image> <|start|>")}) {
        const auto parted = [&](int question, bool marked) {
            PromptInput in;
            in.messages.resize(2);
            in.messages[0].role = ChatRole::System, in.messages[1].role = ChatRole::User;
            in.messages[0].parts = {part("Answer with one letter.")};
            in.messages[1].parts = {part("Evidence:\n"), part(evidence + extra), part(ask(question))};
            if (marked) { in.context_cache.markers = {marker(PromptCacheMarkerLocation::MessagePartBoundary, 2, 2)}; }
            return in;
        };
        const auto a = f.prepare(parted(1, true)), b = f.prepare(parted(2, true)), without = f.prepare(parted(1, false));
        require(std::ranges::equal(a.token_ids(), without.token_ids()), "a breakpoint changed the prompt");
        const auto shared = common(a, b);
        std::cout << "evidence of " << shared << " shared tokens: a snapshot at " << deepest(a, shared) << ", without a breakpoint at " << deepest(without, shared) << '\n';
        // The question's first words are shared too.
        require(extra.empty() ? shared - deepest(a, shared) < 32 : deepest(a, shared) >= deepest(without, shared), "no snapshot at the end of the shared evidence");
        for (const auto& hint : a.data().tap_hints) {
            require(hint.kind != pc::TapHintKind::Explicit || hint.position <= shared, "a breakpoint past what the prompts share");
        }
    }
    { // Breakpoints behind messages and tools.
        PromptInput in = stated(1);
        in.messages.push_back({.role = ChatRole::Assistant, .parts = {part("B")}});
        in.messages.push_back({.role = ChatRole::User, .parts = {part("Why?")}});
        in.options.tool_jsons = {R"({"type":"function","function":{"name":"look","description":"d","parameters":{"type":"object","properties":{}}}})"};
        const auto base = f.prepare(in);
        std::vector<std::uint32_t> frames;
        for (std::uint32_t at = 0; at < base.token_ids().size(); ++at) {
            if (base.token_ids()[at] == muse::kMessageStart) { frames.push_back(at); }
        }
        require(frames.size() == 5, "the conversation's frames"); // system, user, assistant, user, opener
        const auto marked = [&](PromptCacheMarker m) {
            in.context_cache.markers = {m};
            std::uint32_t at         = 0;
            const auto prepared = f.prepare(in); // tap_hints is its own
            for (const auto& hint : prepared.data().tap_hints) { at = hint.kind == pc::TapHintKind::Explicit ? hint.position : at; }
            return at;
        };
        PromptCacheMarker tools = marker(PromptCacheMarkerLocation::ToolBoundary, 0), leading = marker(PromptCacheMarkerLocation::LeadingInstructionBoundary, 0);
        tools.after_tool_count            = 1;
        leading.leading_instruction_bytes = 23; // "Answer with one letter."
        require(marked(marker(PromptCacheMarkerLocation::MessageBoundary, 1)) == frames[1] && marked(marker(PromptCacheMarkerLocation::MessageBoundary, 3)) == frames[3] &&
                    marked(marker(PromptCacheMarkerLocation::MessageBoundary, 4)) == frames[4], "a breakpoint behind a message");
        require(marked(marker(PromptCacheMarkerLocation::MessageBoundary, 2)) == 0, "a breakpoint before a reply has a place"); // counted from the end
        require(marked(tools) == frames[1], "a breakpoint behind the tools");
        const auto text = f.detokenize_bytes(base.token_ids().first(marked(leading)));
        require(text.ends_with("Answer with one letter"), "a breakpoint inside the instructions");
        in.context_cache.markers.assign(5, tools);
        rejects([&] { (void)f.prepare(in); }, "five breakpoints accepted");
    }
    { // The same picture under two questions, with a breakpoint behind it and without.
        const std::string bytes = read(Path(INFERNIX_SOURCE_DIR) / "tests/models/muse_glimmer/fixtures/codec/one.png");
        const auto pictured = [&](int question, bool marked) {
            PromptInput in;
            in.messages.resize(1);
            in.messages[0].role = ChatRole::User;
            MessagePart picture{.kind = MessagePartKind::Media};
            picture.media.bytes.assign(bytes.begin(), bytes.end());
            in.messages[0].parts = {part(evidence), picture, part(evidence), picture, part(ask(question))};
            if (marked) { in.context_cache.markers = {marker(PromptCacheMarkerLocation::MessagePartBoundary, 1, 4)}; }
            return in;
        };
        for (const bool marked : {false, true}) {
            const auto a = seeing.prepare(pictured(1, marked)), b = seeing.prepare(pictured(2, marked));
            const auto shared = common(a, b);
            const auto at     = deepest(a, shared);
            const auto end    = a.data().media->back().positions.back() + 1;
            require(a.token_ids()[end] == muse::vision::kImageEnd, "the picture's end");
            std::uint32_t explicit_at = 0;
            for (const auto& hint : a.data().tap_hints) { explicit_at = hint.kind == pc::TapHintKind::Explicit ? hint.position : explicit_at; }
            require(!marked || explicit_at == end + 1, "a breakpoint behind a picture");
            // The rest of the block a picture begins in can hold no snapshot: before the picture, or at its breakpoint.
            require(at + 2 * pc::kBlockTokens > shared && a.data().can_restore(at), "no snapshot near the shared picture");
        }
    }
}

// Copy drafting's sources: a numbered tool listing without its numbers, beside an unchanged prompt.
void listed_files(const Path& root) {
    const auto with = [&](bool listings) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"),
                               read(root / "generation_config.json"), read(root / "chat_template.jinja")},
                              {.max_context = 4096, .listings = listings});
    };
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "1: read\n2: the\n3: file"}}});
    input.messages.push_back({.role = ChatRole::Assistant, .tool_calls = {{.id = "a", .name = "read", .arguments_json = "{}"}}});
    input.messages.push_back({.role = ChatRole::Tool,
                              .parts = {{.text = "   9\tdef f():\n  10\t    x = \"<|eot|>\"\n  11\t    return x\n"}}, .tool_call_id = "a"});
    const muse::Frontend plain = with(false), listed = with(true);
    const auto a = plain.prepare(input), b = listed.prepare(input);
    require(a.data().token_ids == b.data().token_ids && a.data().block_hashes == b.data().block_hashes, "listings changed the prompt");
    require(a.data().listings.empty() && b.data().listings.size() == 1 &&
                listed.detokenize(b.data().listings[0]) == "def f():\n    x = \"<|eot|>\"\n    return x\n" &&
                std::ranges::count(b.data().listings[0], muse::kEos) == 0,
            "a numbered listing's source");
}

// A call the conversation holds keeps the digits of a number that no int64 or double does; one past int64 refused every later turn
// (IC-D164).
void history_numbers(const Path& root) {
    const muse::Frontend f({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"), read(root / "generation_config.json"),
                            read(root / "chat_template.jinja")}, {.max_context = 4096});
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Go"}}});
    input.messages.push_back({.role = ChatRole::Assistant,
                              .tool_calls = {{.id = "a", .name = "read", .arguments_json = R"({"id":18446744073709551615,"n":[0.1234567890123456789012]})"}}});
    input.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = "ok"}}, .tool_call_id = "a"});
    const std::string text = f.render(input).text;
    require(text.find("18446744073709551615") != std::string::npos && text.find("0.1234567890123456789012") != std::string::npos,
            "a history call's number changed");
}

// Prompts with images and videos: the official template's tokens, each marker's expansion, and the prefix cache's keys.
void media_prompts(const Path& root, const Json& golden) {
    const auto assets = [&](muse::FrontendOptions options) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"),
                               read(root / "generation_config.json"), read(root / "chat_template.jinja")}, std::move(options));
    };
    const auto file = [](std::string_view name) {
        const std::string data = read(Path(INFERNIX_SOURCE_DIR) / "tests/models/muse_glimmer/fixtures/codec" / name);
        return std::vector<std::uint8_t>(data.begin(), data.end());
    };
    const muse::Frontend f = assets({.max_context = 4096, .vision = true});
    const auto& mixed      = golden.at("media");
    auto visual            = prompt(mixed);
    auto& parts            = visual.messages.back().parts;
    parts[1].media.bytes   = file("one.png");
    parts[3].media.bytes   = file("exact.mkv");

    const auto official = mixed["expected_ids"].get<std::vector<TokenId>>();
    const auto rendered = f.render(visual);
    require(rendered.text == mixed["expected_text"].get<std::string>() && rendered.ids == official,
            "the official template's media prompt differs");

    namespace v = muse::vision;
    const auto prepared = f.prepare(visual);
    const auto& data    = prepared.data();
    const auto image_at = mixed["slots"][0][0].get<std::size_t>(), video_at = mixed["slots"][1][0].get<std::size_t>();
    const auto ids      = prepared.token_ids();
    require(data.media && data.media->size() == 2, "the prompt's media");
    const auto &image = data.media->at(0), &video = data.media->at(1);
    // A 28 x 28 image is one token between its two sentinels.
    require(std::equal(official.begin(), official.begin() + static_cast<std::ptrdiff_t>(image_at), ids.begin()) &&
                ids[image_at] == v::kImageStart && ids[image_at + 1] == v::kImagePatch && ids[image_at + 2] == v::kImageEnd &&
                image.positions == std::vector{static_cast<std::uint32_t>(image_at + 1)},
            "the image's expansion");
    const std::size_t video_start = video_at + 2;
    const std::size_t video_size  = ids.size() - (official.size() + 2 - 1);
    require(ids[video_start] == v::kVideoStart && ids[video_start + video_size - 1] == v::kVideoEnd &&
                std::equal(official.begin() + static_cast<std::ptrdiff_t>(video_at + 1), official.end(),
                           ids.begin() + static_cast<std::ptrdiff_t>(video_start + video_size)),
            "the video's expansion");
    require(video.layout.grid_t == 2 && video.positions.size() == video.layout.projected_tokens() &&
                std::ranges::is_sorted(video.positions) &&
                std::ranges::all_of(video.positions, [&](std::uint32_t at) { return ids[at] == v::kVideoPatch; }) &&
                std::ranges::count(ids, v::kVideoPatch) == static_cast<std::ptrdiff_t>(video.positions.size()),
            "the video's token positions");
    require(image.patches->size() == image.layout.patch_rows() * v::kFrameElements &&
                video.patches->size() == video.layout.patch_rows() * v::kPatchElements,
            "the patches' size");
    const auto summary = prepared.summary();
    require(summary.has_media && summary.media.size() == 2 && summary.media[0] == MediaGeometry{28, 28} &&
                summary.prompt_tokens == ids.size() && f.count_tokens(visual) == ids.size(),
            "the summary of a media prompt");

    // No snapshot may end between an item's start and the end of that block: its tokens alone do not tell it from another's.
    for (const auto& item : *data.media) {
        const std::uint32_t begin = item.positions.front(), blocks = runtime::prefix_cache::kBlockTokens;
        const std::uint32_t end   = std::max(item.positions.back() + 1, (begin / blocks + 1) * blocks);
        for (std::uint32_t at = begin + 1; at < end; ++at) {
            require(!data.can_restore(at), "a snapshot could be another image's");
        }
        require(&item != &data.media->front() || data.can_restore(begin), "the text before the first item can be reused");
    }
    // Another image changes the cache keys from the block that holds it, and none before.
    auto other                        = visual;
    other.messages.back().parts[1].media.bytes = file("one.jpg");
    const auto changed                = f.prepare(other);
    const std::size_t block           = (image_at + 1) / runtime::prefix_cache::kBlockTokens;
    require(std::ranges::equal(changed.token_ids(), ids) && block < data.block_hashes.size() && block > 0,
            "the second image's prompt");
    for (std::size_t i = 0; i < data.block_hashes.size(); ++i) {
        require((changed.data().block_hashes[i] == data.block_hashes[i]) == (i < block), "a media prompt's cache keys");
    }
    require(f.prepare(visual).data().block_hashes == data.block_hashes, "the same media prompt's cache keys");

    rejects([&] { (void)f.tokenize_chat(visual); }, "media entered chat scoring");
    rejects([&] { (void)assets({.max_context = static_cast<std::uint32_t>(ids.size() - 1), .vision = true}).prepare(visual); },
            "a media prompt past the context accepted");
    // A count has no limit: a client measures a conversation it means to shorten.
    const muse::Frontend narrow = assets({.max_context = 16, .vision = true});
    rejects([&] { (void)narrow.prepare(visual); }, "a media prompt past a short context accepted");
    require(narrow.count_tokens(visual) == ids.size(), "the count of a media prompt past the context");
    auto words = visual;
    words.messages.back().parts = {{.text = "Which of these is the larger one, and by how much? Answer in one short sentence, please."}};
    require(narrow.count_tokens(words) == f.prepare(words).token_ids().size(), "the count of a text prompt past the context");

    // Two items of a kind bind to the markers by position: the official template keeps their order, in one message or in several,
    // with text of any kind around them; a template that turns the messages round is refused, and served with one image.
    auto pair = visual;
    pair.messages.back().parts.push_back(pair.messages.back().parts[1]);
    pair.messages.back().parts.back().media.bytes = file("one.jpg");
    pair.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "They look alike."}}});
    pair.messages.push_back({.role = ChatRole::User, .parts = {pair.messages[pair.messages.size() - 2].parts[1], {.text = "And <|image|> this one?"}}});
    const auto in_order = f.prepare(pair);
    require(in_order.data().media->size() == 4 && in_order.token_ids().size() == f.count_tokens(pair), "a prompt of several images");
    const auto turned = [&](std::string_view messages) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"), read(root / "generation_config.json"),
                               "{{ bos_token }}{% for m in " + std::string(messages) +
                                   " %}<|start|>user<|message|>{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
                                   "{% if p.type == 'text' %}{{ p.text }}{% else %}" + f.detokenize(std::array{v::kImagePatch}) +
                                   "{% endif %}{% endfor %}{% endif %}<|eot|>{% endfor %}<|start|>assistant"},
                              {.max_context = 4096, .vision = true});
    };
    PromptInput images;
    images.messages.push_back({.role = ChatRole::User, .parts = {visual.messages.back().parts[1], {.text = "First."}}});
    require(turned("messages|reverse").prepare(images).data().media->size() == 1, "one image needs no order");
    images.messages.push_back({.role = ChatRole::User, .parts = {pair.messages[pair.messages.size() - 3].parts.back(), {.text = "Second."}}});
    require(turned("messages").prepare(images).data().media->size() == 2, "a template that keeps the images' order was refused");
    rejects([&] { (void)turned("messages|reverse").prepare(images); }, "a template that turns the images round was accepted");

    other.messages.back().role = ChatRole::System;
    rejects([&] { (void)f.prepare(other); }, "media in a system message accepted");
    other                                      = visual;
    other.messages.back().parts[1].media.bytes = {1, 2, 3};
    try {
        (void)f.prepare(other);
        require(false, "a broken image accepted");
    } catch (const RequestError& error) {
        require(error.kind() == RequestErrorKind::InvalidMedia, "a broken image is not the request's fault");
    }
    // The long side's cap applies before the processor's own resize, which gives a small image at least one token.
    other                                                    = visual;
    other.messages.back().parts[1].media.image_max_long_side = 14;
    const auto capped                                        = f.prepare(other);
    require(capped.summary().media[0] == MediaGeometry{28, 28} && capped.data().media->at(0).positions.size() == 1,
            "a capped image");

    // The media cache: a later prompt with the same image or video takes it from there, whatever else the prompt holds.
    const auto fresh = assets({.max_context = 4096, .vision = true, .media_preprocess_threads = 2});
    const auto first = fresh.prepare(visual), second = fresh.prepare(visual);
    const auto counts = [](const muse::PreparedPrompt& p) {
        const auto& s = p.data().stats;
        return std::array{s.media_cache_misses, s.media_cache_hits, s.media_singleflight_waits};
    };
    const auto same = [](const muse::PreparedPrompt& a, const muse::PreparedPrompt& b) {
        return std::ranges::equal(a.token_ids(), b.token_ids()) && a.data().block_extras == b.data().block_extras &&
               std::ranges::equal(*a.data().media, *b.data().media, [](const auto& x, const auto& y) { return *x.patches == *y.patches && x.positions == y.positions; });
    };
    require(counts(first) == std::array<std::size_t, 3>{2, 0, 0} && counts(second) == std::array<std::size_t, 3>{0, 2, 0}, "a repeated prompt's media were built again");
    require(same(first, prepared) && same(second, prepared) && second.data().media->at(1).patches == first.data().media->at(1).patches &&
                second.data().stats.reused_patch_bytes == image.patches->size() + video.patches->size() && second.data().stats.built_patch_bytes == 0,
            "the cache changed a prompt");
    require(counts(fresh.prepare(other)) == std::array<std::size_t, 3>{1, 1, 0}, "a capped image is another one, the video is not");
    auto twice                         = visual;
    twice.messages.back().parts[3]     = twice.messages.back().parts[1];
    require(counts(fresh.prepare(twice)) == std::array<std::size_t, 3>{0, 2, 0}, "an image twice in a prompt");
    const auto summary_of = fresh.media_cache_summary();
    require(summary_of.entries == 3 && summary_of.misses == 3 && summary_of.hits == 4 && summary_of.inflight == 0 && summary_of.preprocess_threads == 2,
            "the cache's summary: a prompt asks it once for an image it holds twice");
    // Several requests at once build each of them once, and each gets the prompt it gets alone.
    const auto shared = assets({.max_context = 4096, .vision = true});
    std::atomic<int> right{0};
    {
        std::vector<std::jthread> clients;
        for (int i = 0; i < 8; ++i) { clients.emplace_back([&] { right += same(shared.prepare(visual), prepared) ? 1 : 0; }); }
    }
    require(right == 8 && shared.media_cache_summary().misses == 2, "requests at once");
    // Switched off it keeps nothing; a broken item fails its prompt alone; media over the limit are refused.
    const auto none = assets({.max_context = 4096, .vision = true, .media_cache_bytes = 0});
    (void)none.prepare(visual);
    require(same(none.prepare(visual), prepared) && none.media_cache_summary().retained_bytes == 0, "a cache of no bytes");
    auto broken                               = visual;
    broken.messages.back().parts[3].media.bytes = {1, 2, 3};
    const auto refusal = [](const muse::Frontend& frontend, const PromptInput& input) {
        try {
            (void)frontend.prepare(input);
        } catch (const RequestError& error) { return std::optional(error.kind()); }
        return std::optional<RequestErrorKind>();
    };
    require(refusal(fresh, broken) == RequestErrorKind::InvalidMedia && same(fresh.prepare(visual), prepared), "a broken video beside an image");
    const std::size_t bytes = image.patches->size() + video.patches->size();
    require(!refusal(assets({.max_context = 4096, .vision = true, .media_live_bytes = bytes}), visual) &&
                refusal(assets({.max_context = 4096, .vision = true, .media_live_bytes = bytes - 1}), visual) == RequestErrorKind::MediaBudgetExceeded &&
                refusal(assets({.max_context = 4096, .vision = true, .media_live_bytes = image.patches->size() - 1}), visual) == RequestErrorKind::MediaBudgetExceeded,
            "the limit of a prompt's media");
    // One the cache holds counts too: the image, then the same prompt with less room than both take.
    const auto tight = assets({.max_context = 4096, .vision = true, .media_live_bytes = bytes - 1});
    auto alone       = visual;
    alone.messages.back().parts.resize(3); // before the video
    require(!refusal(tight, alone) && refusal(tight, visual) == RequestErrorKind::MediaBudgetExceeded && !refusal(tight, alone),
            "a cached image beside a video over the limit");
    // The same media again and again take their bytes once, with a cache that keeps nothing as well: the prompt never waits for itself.
    auto again = visual;
    for (int i = 0; i < 6; ++i) {
        for (const std::size_t part : {std::size_t{3}, std::size_t{1}}) { // the video, then the image
            auto copy = visual.messages.back().parts[part];
            again.messages.back().parts.push_back(std::move(copy));
        }
    }
    const auto within = [&](std::size_t cache, std::size_t live) {
        PreparationControl soon;
        soon.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20 * infernix::test::kSlower);
        return assets({.max_context = 4096, .vision = true, .media_cache_bytes = cache, .media_live_bytes = live, .media_preprocess_threads = 1}).prepare(again, soon);
    };
    const auto roomy = within(std::size_t{64} << 20, std::size_t{64} << 20), bare = within(0, bytes);
    require(bare.data().media->size() == 14 && same(roomy, bare) && counts(bare) == std::array<std::size_t, 3>{2, 12, 0} &&
                bare.data().stats.built_patch_bytes == bytes && bare.data().stats.reused_patch_bytes == 6 * bytes &&
                bare.data().media->at(1).patches == bare.data().media->at(12).patches,
            "media that come again in a prompt");
    // A still image takes the bytes it is kept in, one frame's.
    require(!refusal(assets({.max_context = 4096, .vision = true, .media_cache_bytes = 0, .media_live_bytes = image.patches->size()}), alone),
            "an image that fills the limit");
}

std::string atem(std::string_view name, std::string_view lines) {
    return " to=" + std::string(name) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + std::string(name) + "\">\n" +
           std::string(lines) + "</atem:invoke>\n</atem:function_calls>";
}

PromptInput asked(std::string text, std::vector<std::string> tools = {}) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = std::move(text)}}});
    input.options.tool_jsons = std::move(tools);
    return input;
}

constexpr ToolChoice kFree{.constraints = ToolConstraintMode::Automatic};

// The template writes a string argument bare, so the schema alone says that `007` or `true` is one.
void argument_types(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {
        R"({"type":"function","function":{"name":"set","parameters":{"type":"object","$defs":{"id":{"type":"string"}},"properties":{)"
        R"("plain":{"type":"string"},"nullable":{"type":["string","null"]},"unit":{"enum":["1","2"]},"either":{"anyOf":[{"type":"string"},{"type":"null"}]},)"
        R"("named":{"$ref":"#/$defs/id"},"count":{"type":"integer"},"flag":{"type":"boolean"},"loose":{},)"
        R"("zip":{"type":["string","integer"],"maxLength":5},"code":{"type":["string","integer"],"pattern":"^[0-9]+$"},)"
        R"("short":{"type":["string","integer"],"maxLength":2},)"
        R"("gap":{"anyOf":[{"type":"string","maxLength":1},{"type":"string","minLength":4},{"type":"integer"}]},)"
        R"("gap2":{"anyOf":[{"type":"integer"},{"type":"string","minLength":4},{"type":"string","maxLength":1}]},)"
        R"("met":{"anyOf":[{"type":"string","maxLength":2},{"type":"string","minLength":2},{"type":"integer"}]},)"
        R"("held":{"allOf":[{"maxLength":5},{"anyOf":[{"type":"string","maxLength":1},{"type":"string","minLength":4},{"type":"integer"}]}]},)"
        R"("unit2":{"anyOf":[{"enum":["12"]},{"type":"string","minLength":4},{"type":"integer"}]}}}}})"}));
    const auto text = [&](std::string_view name, std::string_view body) {
        auto session   = f.make_output_session(prepared, {}, {}, {}, {}, kFree);
        const auto got = walk(f, session, atem("set", "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(body) +
                                                          "</atem:parameter>\n") + "<|eot|>");
        require(got.calls.size() == 1, "the call was not read");
        return got.calls[0].arguments_json;
    };
    const auto value = [&](std::string_view name, std::string_view body) { return Json::parse(text(name, body)).at(std::string(name)); };
    for (const char* name : {"plain", "nullable", "either", "named"}) {
        for (const char* body : {"007", "true", R"({"a": 1})", "[1]"}) {
            require(value(name, body) == Json(body), std::string(name) + ": a string that looks like JSON changed its type");
        }
    }
    require(value("unit", "1") == Json("1"), "an enum of strings took a number");
    require(value("plain", "null") == Json("null") && value("nullable", "null").is_null() && value("either", "null").is_null(), "null");
    require(value("count", "3") == Json(3) && value("flag", "true") == Json(true), "a number or a boolean became text");
    require(value("loose", "3") == Json(3) && value("other", "[1]") == Json::array({1}), "an untyped argument takes JSON");
    require(value("zip", "12345") == Json("12345") && value("code", "7") == Json("7"), "a string that its limits allow became a number");
    require(value("zip", "123456") == Json(123456), "a number too long for the strings beside it stayed text");
    // An integer is one however it is written, and past 64 bits; what a client would read as infinity stays text.
    for (const char* body : {"123", "18446744073709551615", "18446744073709551616", "-9223372036854775809", "18446744073709551617", "1.0", "1e3", "10e-1", "-2.50e1"}) {
        require(text("short", body) == "{\"short\":" + std::string(body) + "}", std::string("an integer became text: ") + body);
    }
    for (const char* body : {"99", "1.5", "1e-1", "1e400", "true", "[1]"}) {
        require(value("short", body) == Json(body), std::string("what is no integer, or fits the strings, is text: ") + body);
    }
    // Two lengths that strings may have, and nothing between them.
    for (const char* name : {"gap", "gap2", "held"}) {
        require(value(name, "1") == Json("1") && value(name, "12") == Json(12) && value(name, "123") == Json(123) && value(name, "1234") == Json("1234"),
                std::string(name) + ": a length between the strings' was one of them");
    }
    require(value("held", "123456") == Json(123456) && value("gap", "123456") == Json("123456"), "a rule around the choice");
    require(value("met", "12") == Json("12") && value("met", "123") == Json("123"), "strings of every length");
    require(value("gap", "\xC3\xA9") == Json("\xC3\xA9") && value("gap", "ab") == Json("ab"), "text that is no number");
    require(value("unit2", "12") == Json("12") && value("unit2", "13") == Json(13) && value("unit2", "1234") == Json("1234"), "a listed string beside lengths");
    // JSON is published as it was written: a parser would round these numbers.
    for (const char* body : {"18446744073709551617", "3.14159265358979323846", "1.50", "[123456789012345678901, {\"a\": 1e300}]"}) {
        for (const char* name : {"count", "loose", "other"}) {
            const std::string got = text(name, " " + std::string(body) + "\n");
            require(got == "{\"" + std::string(name) + "\":" + body + "}", "a number lost its digits: " + got);
        }
    }
    // Nor is a number no double holds, a short commit hash among them: a client would read infinity, and the history could not be read.
    for (const char* body : {"1,\"b\":2", "1}", "01", "\"1\"", "[1", "1 2", "", " ", "12e4567", "[1e400]"}) {
        require(text("loose", body) == "{\"loose\":" + Json(body).dump() + "}", std::string("text that is no JSON value: ") + body);
    }
}

// A tool whose root is a union of object variants (a zod or Pydantic discriminated union) declares its parameters there.
void variant_types(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {
        R"({"type":"function","function":{"name":"set","parameters":{"type":"object","$defs":{"b":{"properties":{"kind":{"const":"b"},)"
        R"("name":{"type":["string","null"]},"size":{"type":"integer"}}}},"properties":{"id":{"type":"string"}},)"
        R"("anyOf":[{"properties":{"kind":{"const":"a"},"name":{"type":"string"},"free":{}}},{"$ref":"#/$defs/b"}]}}})",
        R"({"type":"function","function":{"name":"odd","parameters":{"type":"object","oneOf":[{"properties":{"name":{"type":"string"}}},{"$ref":"https://x/y"}]}}})"}));
    const auto text = [&](std::string_view tool, std::string_view name, std::string_view body) {
        auto session   = f.make_output_session(prepared, {}, {}, {}, {}, kFree);
        const auto got = walk(f, session, atem(tool, "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(body) + "</atem:parameter>\n") + "<|eot|>");
        require(got.calls.size() == 1, "the call was not read");
        return got.calls[0].arguments_json;
    };
    require(text("set", "name", "2026") == R"({"name":"2026"})" && text("set", "name", "true") == R"({"name":"true"})" && text("set", "kind", "1") == R"({"kind":"1"})" &&
                text("set", "id", "7") == R"({"id":"7"})", "a string that only a union's variants declare changed its type");
    require(text("set", "name", "null") == R"({"name":null})" && text("set", "size", "3") == R"({"size":3})", "a variant's null or number became text");
    require(text("set", "free", "3") == R"({"free":3})" && text("odd", "name", "3") == R"({"name":3})", "a variant that leaves a type open takes JSON");
}

// A constrained call names each parameter once: the reader takes one that repeats a name for text, so no mask may let the model write it.
void repeated_names(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {R"({"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})"}));
    const auto line = [](std::string_view name, std::string_view value) {
        return "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(value) + "</atem:parameter>\n";
    };
    const auto taken = [&](const std::string& turn) {
        auto session = f.make_output_session(prepared, {}, {});
        return walk(f, session, turn + "<|eot|>");
    };
    for (const std::string& lines : {line("city", "a") + line("city", "b"), line("x", "1") + line("city", "a") + line("y", "") + line("x", "2"),
                                    line("city", "<atem:parameter name=\"day\">") + line("day", "1") + line("city", "b")}) {
        require(!taken(atem("set", lines)).legal, "a second value for a name was legal: " + lines);
    }
    // Other names stay legal, also one that a given name begins or that begins it; so do a name in another call, and a tag in a text.
    const auto others = taken(atem("set", line("city", "a") + line("cit", "b") + line("city_id", "c") + line("City", "d")));
    require(others.legal && others.calls.size() == 1 && others.calls[0].arguments_json == R"({"city":"a","cit":"b","city_id":"c","City":"d"})", "names like a given one");
    const auto twice = taken(atem("set", line("city", "a")) + "<|eom|><|start|>assistant" + atem("set", line("city", "b")));
    require(twice.legal && twice.calls.size() == 2, "a name in a second call");
    const auto quoted = taken(" to=self<|message|>" + line("city", "a") + line("city", "b") + "<|eom|><|start|>assistant" +
                              atem("set", line("text", "<atem:parameter name=\"city\">") + line("city", "a")));
    require(quoted.legal && quoted.calls.size() == 1, "tags in a reasoning and in a value");

    // A round's masks read ahead over its drafts and leave the call where it was.
    auto session   = f.make_output_session(prepared, {}, {});
    const auto ids = generated(f, atem("set", line("city", "a") + line("city", "b")));
    const auto n   = std::min<std::size_t>(ids.size() - 1, 63), words = std::size_t{(202048 + 31) / 32};
    std::vector<std::uint32_t> masks(words * (n + 1));
    const auto refused = [&] { // the first token that its position's mask leaves out
        (void)session.grammar_masks(std::span(ids).first(n), masks, {});
        std::size_t at = 0;
        while (at <= n && (masks[at * words + static_cast<std::size_t>(ids[at]) / 32] >> (ids[at] % 32) & 1U) != 0) { ++at; }
        return at;
    };
    const std::size_t at = refused();
    require(at <= n && refused() == at, "the masks of a round's drafts");
    const auto names = [&](std::size_t tokens) { // how many whole names the first tokens hold
        const std::string text = f.detokenize_bytes(std::span(ids).first(tokens));
        const std::size_t one  = text.find("city\"");
        return one == text.npos ? 0 : text.find("city\"", one + 1) == text.npos ? 1 : 2;
    };
    require(names(at) == 1 && names(at + 1) == 2, "the masks refuse another token than the one that repeats the name");
}

// What a strict tool returns is what its schema admits, also where a parameter mixes strings with another type.
void strict_unions(const muse::Frontend& f) {
    const auto tool = [](const std::string& properties) {
        return R"({"type":"function","function":{"name":"set","strict":true,"parameters":{"type":"object","properties":{)" + properties +
               R"(},"additionalProperties":false}}})";
    };
    const auto prepared = f.prepare(asked("Go", {tool(
        R"("width":{"anyOf":[{"type":"string","enum":["auto","7"]},{"type":"integer"}]},"level":{"enum":["off",5,null]},"any":{"type":["string","integer"]},)"
        R"("short":{"anyOf":[{"type":"string","minLength":1},{"type":"boolean"}]})")}));
    const auto text = [&](std::string_view name, std::string_view body) {
        auto session   = f.make_output_session(prepared, {}, {});
        const auto got = walk(f, session, atem("set", "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(body) + "</atem:parameter>\n") + "<|eot|>");
        require(got.legal && got.calls.size() == 1, std::string(name) + ": the strict call was not taken");
        return got.calls[0].arguments_json;
    };
    require(text("width", "5") == R"({"width":5})" && text("level", "5") == R"({"level":5})" && text("level", "null") == R"({"level":null})",
            "a strict value came back as a string that its enum does not have");
    require(text("width", "auto") == R"({"width":"auto"})" && text("width", "7") == R"({"width":"7"})" && text("level", "off") == R"({"level":"off"})",
            "a listed string changed its type");
    require(text("any", "5") == R"({"any":"5"})" && text("short", "true") == R"({"short":"true"})", "text that the string's schema takes is a string");
    // Where a pattern or a length limits the strings, text that is a value of the other type is one.
    const auto limited = f.prepare(asked("Go", {tool(
        R"("id":{"anyOf":[{"type":"string","pattern":"^a[0-9]*$"},{"type":"integer"}]},"tags":{"anyOf":[{"type":"string","maxLength":5},{"type":"array","items":{"type":"integer"}}]},)"
        R"("month":{"anyOf":[{"type":"string","maxLength":3},{"type":"integer","minimum":1,"maximum":12}]},)"
        R"("code":{"$ref":"#/properties/a%3Cb%3E"},"a<b>":{"type":"string"})")}));
    const auto one = [&](std::string_view name, std::string_view body) {
        auto session   = f.make_output_session(limited, {}, {});
        const auto got = walk(f, session, atem("set", "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(body) + "</atem:parameter>\n") + "<|eot|>");
        require(got.legal && got.calls.size() == 1, std::string(name) + ": the strict call was not taken");
        return got.calls[0].arguments_json;
    };
    require(one("id", "a7") == R"({"id":"a7"})" && one("id", "7") == R"({"id":7})" && one("tags", "[1, 2]") == R"({"tags":[1, 2]})" &&
                one("tags", "true") == R"({"tags":"true"})" && one("month", "40") == R"({"month":"40"})",
            "a value beside limited strings came back as another type");
    require(one("code", "7") == R"({"code":"7"})", "a string behind an encoded reference became a number");
}

// IC-D270: a strict string's length bound is counted, not compiled: 1,000 characters took minutes and more than 5,000 were refused.
void strict_lengths(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {
        R"({"type":"function","function":{"name":"set","strict":true,"parameters":{"type":"object","properties":{"text":{"type":"string","minLength":2,"maxLength":1000},)"
        R"("note":{"anyOf":[{"type":"string","minLength":6,"maxLength":20000},{"type":"null"}]},"a<b":{"type":"string","maxLength":3},"free":{"type":"string"}},)"
        R"("additionalProperties":false}}})"}));
    const auto started = std::chrono::steady_clock::now();
    const auto legal   = [&](std::string_view name, const std::string& body) {
        auto session = f.make_output_session(prepared, {}, {});
        return walk(f, session, atem("set", "<atem:parameter name=\"" + std::string(name) + "\">" + body + "</atem:parameter>\n") + "<|eot|>").legal;
    };
    require(legal("text", std::string(1000, '7')) && !legal("text", std::string(1001, '7')) && legal("text", "ab") && !legal("text", "a"),
            "the bounds of a string of up to 1,000 characters");
    require(legal("text", "a < b, </atem:x> and </atem:parameter") && legal("free", "a"), "text that begins as the closing tag does");
    require(legal("note", "null") && legal("note", "nullify") && !legal("note", "nul") && !legal("note", "nulls"), "null beside a bounded string");
    require(legal("a&lt;b", "abc") && !legal("a&lt;b", "abcd") && legal("a&lt;b", "") && legal("a&lt;b", "\xC3\xA9\xC3\xA9\xC3\xA9"),
            "a bounded string whose name the tag escapes");
    require(std::chrono::steady_clock::now() - started < std::chrono::seconds(30), "length bounds were compiled");
}

// A strict tool's whole schema is held, whatever its preparation has to reduce: numeric bounds, a oneOf, assertions that meet, references,
// also where the parameters themselves lie behind one. A schema that cannot be held is refused.
void strict_schemas(const muse::Frontend& f) {
    const std::string held =
        R"({"type":"object","properties":{"size":{"type":"integer","minimum":1,"maximum":12},"mode":{"oneOf":[{"const":"fast"},{"type":"integer","minimum":100}]},)"
        R"("name":{"allOf":[{"type":"string","minLength":2},{"type":"string","maxLength":3}]},"unit":{"$ref":"#/$defs/unit","enum":["c"]}},)"
        R"("required":["size"],"additionalProperties":false,"$defs":{"unit":{"type":"string"}}})";
    const std::string behind =
        R"({"$ref":"#/$defs/set","$defs":{"set":{"type":"object","properties":{"id":{"type":"string"}},"required":["id"],"additionalProperties":false}}})";
    const auto line = [](std::string_view name, std::string_view value) {
        return "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(value) + "</atem:parameter>\n";
    };
    const auto called = [&](const std::string& parameters, const std::string& lines) { // the call's arguments, or what became of it
        const auto prepared = f.prepare(asked("Go", {R"({"type":"function","function":{"name":"set","strict":true,"parameters":)" + parameters + "}}"}));
        try {
            auto session   = f.make_output_session(prepared, {}, {});
            const auto got = walk(f, session, atem("set", lines) + "<|eot|>");
            return !got.legal ? std::string("illegal") : got.calls.size() == 1 ? got.calls[0].arguments_json : std::string("no call");
        } catch (const RequestError& error) {
            return std::string(error.kind() == RequestErrorKind::UnsupportedJsonSchema ? "unsupported: " : "refused: ") + error.what();
        }
    };
    const auto is = [&](const std::string& parameters, const std::string& lines, std::string_view expected) {
        const std::string got = called(parameters, lines);
        require(got.starts_with(expected), lines + "gave " + got);
    };
    is(held, line("size", "12") + line("mode", "150") + line("name", "ab") + line("unit", "c"), R"({"size":12,"mode":150,"name":"ab","unit":"c"})");
    is(held, line("size", "1") + line("mode", "fast"), R"({"size":1,"mode":"fast"})");
    for (const std::string& bad : {line("size", "13"), line("size", "0"), line("size", "1") + line("mode", "99"), line("size", "1") + line("mode", "slow"),
                                   line("size", "1") + line("name", "a"), line("size", "1") + line("name", "abcd"), line("size", "1") + line("unit", "d"),
                                   line("mode", "fast")}) {
        is(held, bad, "illegal");
    }
    is(behind, line("id", "7"), R"({"id":"7"})"); // a string, though it looks like a number
    is(behind, "", "illegal");
    is(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]})", line("a", "x"), "refused");
    is(R"({"type":"object","properties":{"a":{"type":"integer","multipleOf":2}}})", line("a", "2"), "unsupported");
}

// --tolerant-tool-calls: what a badly framed call means, and what stays text all the same. Strict, each of them is text.
void tolerant_calls(const muse::Frontend& f) {
    using Reason        = ToolCallParseFallbackReason;
    const auto prepared = f.prepare(asked("Go", {
        R"({"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})",
        R"({"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})"}));
    const auto session = [&](bool tolerant, bool end_in_thinking = false) {
        return f.make_output_session(prepared, {}, {.tolerant_tool_calls = tolerant}, {.end_turn_in_thinking = end_in_thinking}, {}, kFree);
    };
    const std::string open = "<atem:function_calls>\n<atem:invoke name=\"set\">\n", close = "</atem:invoke>\n</atem:function_calls>";
    const std::string city = "<atem:parameter name=\"city\">Paris</atem:parameter>\n", days = "<atem:parameter name=\"days\">3</atem:parameter>\n";
    const std::string both = R"(set{"city":"Paris","days":3};)";
    const std::string noted = "<atem:invoke name=\"note\">\n<atem:parameter name=\"text\">x</atem:parameter>\n</atem:invoke>";
    struct Case {
        std::string_view name;
        std::string body, calls; // no calls: text
        Reason reason = Reason::None;
        std::string_view recipient = "set";
    };
    const Case cases[] = {
        {"no wrapper", "<atem:invoke name=\"set\">\n" + city + days + "</atem:invoke>", both},
        {"no closing wrapper", open + city + days + "</atem:invoke>", both},
        {"no closing invocation", open + city + days + "</atem:function_calls>", both},
        {"no invocation opener", "<atem:function_calls>\n" + city + days + close, both},
        {"single quotes and none", "<atem:function_calls><atem:invoke name='set'><atem:parameter name=city>Paris</atem:parameter>" + days + close, both},
        {"two calls", open + city + "</atem:invoke>\n<atem:invoke name=\"note\">\n<atem:parameter name=\"text\">x</atem:parameter>\n" + close,
         R"(set{"city":"Paris"};note{"text":"x"};)"},
        {"JSON", R"({"city":"Paris","days":3})", both},
        {"the tag names the tool", "<atem:function_calls><atem:invoke name=\"note\">" + close, "note{};", Reason::None, "nota"},
        {"the header names the tool", "<atem:function_calls><atem:invoke name=\"sett\">" + city + close, R"(set{"city":"Paris"};)"},
        {"an undeclared tool", "<atem:function_calls><atem:invoke name=\"other\">" + close, "other{};", Reason::None, "other"},
        {"a namespace before a declared tool", open + city + days + close, both, Reason::None, "functions.set"},
        {"a namespace in the tag too", "<atem:function_calls>\n<atem:invoke name=\"functions.set\">\n" + city + days + close, both, Reason::None, "functions.set"},
        {"a namespace of no declared tool", "<atem:function_calls><atem:invoke name=\"functions.other\">" + close, "", Reason::InvalidToolName, "functions.other"},
        {"every closing tag skipped", open + "<atem:parameter name=\"city\">Paris\n<atem:parameter name=\"days\">3\n" + close, both},
        {"the last closing tag skipped", open + days + "<atem:parameter name=\"city\">Paris\n" + close, R"(set{"days":3,"city":"Paris"};)"},
        {"text after it", open + city + close + "\nDone.", R"(set{"city":"Paris"};)", Reason::TruncatedTail},
        {"a broken second call", open + city + "</atem:invoke>\n<atem:invoke name=\"note\">\n<atem:para", R"(set{"city":"Paris"};)", Reason::TruncatedTail},
        // A whole call is read as it stands, also where a value quotes the format.
        {"a quoted parameter", open + "<atem:parameter name=\"city\">see\n<atem:parameter name=\"days\">3</atem:parameter>\n" + close,
         R"(set{"city":"see\n<atem:parameter name=\"days\">3"};)"},
        // A value that quotes a whole call and goes on: neither the call nor half the value may run.
        {"a quoted call", open + "<atem:parameter name=\"city\">see\n<atem:function_calls>\n" + noted + "\n</atem:function_calls>\nand more</atem:parameter>\n" + close,
         "", Reason::TruncatedTail},
        {"a quoted invocation", open + "<atem:parameter name=\"city\">see " + noted + " and more</atem:parameter>\n" + close, "", Reason::TruncatedTail},
        {"ended inside a value", open + "<atem:parameter name=\"city\">Par", "", Reason::TruncatedTail},
        {"ended after a value", open + city + days, both},
        {"a repeated parameter", open + city + city + close, "", Reason::MalformedStructure},
        {"prose", "Paris, three days", "", Reason::MalformedStructure},
        {"a list", R"(["Paris"])", "", Reason::MalformedStructure},
    };
    const auto joined = [](const std::vector<GeneratedToolCall>& calls) {
        std::string out;
        for (const auto& call : calls) { out += call.name + call.arguments_json + ";"; }
        return out;
    };
    for (const Case& c : cases) {
        const std::string name(c.name), turn = " to=" + std::string(c.recipient) + "<|message|>" + c.body + "<|eot|>";
        auto strict     = session(false);
        const auto text = walk(f, strict, turn);
        // Whole without a tolerant read: a model that ends a message right after a value, or within the closing tags, has written its call.
        const bool whole = name == "a quoted parameter" || name == "no closing wrapper" || name == "ended after a value";
        require(text.finished && (whole ? joined(text.calls) == c.calls : text.calls.empty() && text.content == c.body), name + ": strict");
        auto tolerant  = session(true);
        const auto got = walk(f, tolerant, turn);
        const auto d   = tolerant.tool_call_parse_diagnostics();
        require(joined(got.calls) == c.calls, name + ": " + joined(got.calls));
        require(got.finished && got.content == (c.calls.empty() ? c.body : std::string()) && d.fallback_reason == c.reason &&
                    d.tolerant_recovered == (!whole && !c.calls.empty()) && d.structured_call_count == got.calls.size(),
                name + ": the text or the diagnostics");
    }

    // Wherever the output's limit falls, the call keeps the values it has, each a beginning of the whole one's.
    const std::string whole = " to=set<|message|>" + open + "<atem:parameter name=\"city\">a <b> \xC3\xA9\n</atem:parameter>\n" + days + close;
    const auto ids          = generated(f, whole);
    std::size_t kept        = 0;
    for (std::size_t n = 1; n <= ids.size(); ++n) {
        auto cut       = session(true);
        const auto end = cut.preview_model(std::span(ids).first(n), static_cast<std::uint32_t>(n), FinishReason::OutputLimit);
        (void)cut.commit_preview();
        const auto calls = cut.take_tool_calls();
        require(end.finish_reason == FinishReason::OutputLimit && calls.size() <= 1, "a cut call");
        if (calls.empty()) {
            require(kept == 0, "a longer output lost the call");
            continue;
        }
        ++kept;
        const auto args = Json::parse(calls[0].arguments_json);
        const std::string value = args.value("city", std::string());
        require(calls[0].name == "set" && std::string_view("a <b> \xC3\xA9\n").starts_with(value) &&
                    (!args.contains("days") || (args["days"] == Json(3) && value.size() == 9)),
                "a cut call's values: " + calls[0].arguments_json);
        require(n != ids.size() || (value.size() == 9 && args.contains("days")), "the whole call at the limit");
        const bool ended = f.detokenize_bytes(std::span(ids).first(n)).find("</atem:invoke>") != std::string::npos; // nothing of it is lost
        require(cut.tool_call_parse_diagnostics().fallback_reason == (ended ? Reason::None : Reason::TruncatedTail), "a cut call's reason");
    }
    require(kept > 10, "no cut call was kept");
    const auto cut_at = [&](const std::string& body) {
        auto s         = session(true);
        const auto cut = generated(f, " to=set<|message|>" + open + body);
        (void)s.preview_model(cut, static_cast<std::uint32_t>(cut.size()), FinishReason::ContextCapacity);
        (void)s.commit_preview();
        return joined(s.take_tool_calls());
    };
    require(cut_at(city + "<atem:parameter name=\"days\">3") == R"(set{"city":"Paris"};)" && cut_at(city + "<atem:parameter name=\"days\">") == R"(set{"city":"Paris"};)" &&
                cut_at("<atem:parameter name=\"city\">") == "set{};" && cut_at("<atem:parameter name=\"other\">12") == R"(set{"other":"12"};)",
            "a cut value that is no text");
    // Cut inside its second value, with the first one's closing tag skipped: it reads two ways.
    const auto two  = generated(f, " to=set<|message|>" + open + "<atem:parameter name=\"city\">Paris\n<atem:parameter name=\"days\">3");
    auto either     = session(true);
    (void)either.preview_model(two, static_cast<std::uint32_t>(two.size()), FinishReason::OutputLimit);
    require(!either.commit_preview().empty() && !either.has_tool_calls(), "a call that reads two ways was guessed at");

    // Calls in a reasoning the turn ends in, where it may.
    const std::string call = open + city + close;
    const auto thought     = [&](const std::string& reasoning, bool allowed = true, const std::string& before = "") {
        auto s = session(true, allowed);
        auto out = walk(f, s, before + " to=self<|message|>" + reasoning + "<|eot|>");
        require(out.reasoning == reasoning, "the reasoning's text");
        return joined(out.calls);
    };
    const std::string one = R"(set{"city":"Paris"};)";
    require(thought("I set it.\n" + call) == one && thought(call + "\n" + call) == one + one, "a call at a reasoning's end");
    require(thought("First " + call + " and then\n" + call) == one, "only what ends the reasoning counts");
    require(thought(call, false).empty() && thought(call + "\nor not").empty() && thought("The tag <atem:function_calls> opens calls.").empty() &&
                thought(open + "<atem:parameter name=\"city\">" + call).empty() && thought("<atem:function_calls><atem:invoke name=\"other\">" + close).empty(),
            "a reasoning that ends otherwise");
    require(thought(call, true, " to=user<|message|>Hi<|eom|><|start|>assistant").empty(), "a turn that answered");

    // Past a MiB from a wrapper on, what ends the reasoning is not known: the call that ended what was held of it is none. In two
    // previews, the first of them discarded once; and the next reasoning message is read again.
    const auto long_thought = [&](std::size_t bytes, const std::string& after) {
        const std::string head = open + "<atem:parameter name=\"city\">", tail = "</atem:parameter>\n" + close;
        auto s                 = session(true, true);
        auto ids               = generated(f, " to=self<|message|>" + head);
        const auto word        = generated(f, " Paris"), rest = generated(f, tail + after + "<|eot|>");
        const std::size_t each = f.detokenize_bytes(word).size(), room = bytes - head.size() - tail.size();
        for (std::size_t n = room / each; n != 0; --n) { ids.insert(ids.end(), word.begin(), word.end()); }
        for (std::size_t n = room % each; n != 0; --n) { ids.push_back(generated(f, "x")[0]); }
        ids.insert(ids.end(), rest.begin(), rest.end());
        const std::span<const TokenId> all(ids), first = all.first(ids.size() - rest.size());
        constexpr std::uint32_t kRoom = 1U << 24;
        (void)s.preview_model(first, kRoom, FinishReason::OutputLimit);
        s.discard_preview();
        (void)s.preview_model(first, kRoom, FinishReason::OutputLimit);
        (void)s.commit_preview();
        (void)s.preview_model(all.last(rest.size()), kRoom, FinishReason::OutputLimit);
        (void)s.commit_preview();
        return s.take_tool_calls().size();
    };
    constexpr std::size_t kHeld = 1U << 20;
    require(long_thought(1024, "") == 1 && long_thought(1024, " or not") == 0, "a short reasoning's call");
    require(long_thought(kHeld, "") == 1 && long_thought(kHeld, " or not") == 0, "a reasoning of a MiB");
    require(long_thought(kHeld + 1, "") == 0 && long_thought(kHeld + 1, " or not") == 0, "the end of a reasoning that is not held");
    require(long_thought(kHeld + 1, "<|eom|><|start|>assistant to=self<|message|>" + call) == 1, "the reasoning after it");
}

// A call that is not UTF-8 cannot be JSON: the reply keeps it as text, U+FFFD for the broken character.
void broken_utf8(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {R"({"type":"function","function":{"name":"set","parameters":{"type":"object"}}})"}));
    TokenId lead = -1; // a token of one byte, the first of a two-byte character
    for (TokenId id = 0; id < 200000 && lead < 0; ++id) {
        if (f.detokenize_bytes({&id, 1}) == "\xC3") { lead = id; }
    }
    require(lead >= 0, "the vocabulary has no such byte");
    auto ids = generated(f, " to=set<|message|><atem:function_calls>\n<atem:invoke name=\"set\">\n<atem:parameter name=\"a\">x");
    ids.push_back(lead);
    for (const TokenId id : generated(f, "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>")) { ids.push_back(id); }
    auto session = f.make_output_session(prepared, {}, {}, {}, {}, kFree);
    std::string text;
    bool finished = false;
    for (const TokenId id : ids) {
        finished = session.preview_model({&id, 1}, 4096, FinishReason::OutputLimit).finished();
        for (const auto& delta : session.commit_preview()) { text += delta.text; }
    }
    require(finished && !session.has_tool_calls() && text.find("x\xEF\xBF\xBD") != std::string::npos, "a call with a broken character");
}

// ignore_eos (no default stops): an end token ends its message, and the reply goes on.
void ignored_end(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go"));
    const auto run      = [&](bool defaults, std::string_view turn) {
        auto session = f.make_output_session(prepared, {.include_model_defaults = defaults}, {});
        return walk(f, session, turn);
    };
    require(run(true, " to=user<|message|>One<|eot|>").finished, "the reply's end token did not end it");
    const auto on = run(false, " to=user<|message|>One<|eot|><|start|>assistant to=user<|message|>Two");
    require(!on.finished && on.content == "One\n\nTwo", "ignore_eos ended the reply");
}

// Where the thinking budget closes does not depend on how many tokens a round holds, reasoning after an answer included; what a
// control injects is not the model's thinking.
void budget_rounds(const Path& root) {
    const auto with = [&](bool exact, std::string message) {
        return muse::Frontend({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"), read(root / "generation_config.json"),
                               read(root / "chat_template.jinja")},
                              {.max_context = 4096, .thinking_budget_message = std::move(message), .exact_budget = exact});
    };
    const auto exact = with(true, "Enough."), fast = with(false, "");
    const auto prepared = exact.prepare(asked("Why?"));
    const auto ids = generated(exact, " to=user<|message|>Hello<|eom|><|start|>assistant to=self<|message|>one two three four five six seven eight nine");
    // The tokens accepted when the budget asks for its control, in rounds of at most `width`.
    const auto closes = [&](std::size_t width) {
        auto session = exact.make_output_session(prepared, {}, {}, {.budget = 4});
        for (std::size_t at = 0; at < ids.size();) {
            const std::size_t n = std::min({width, ids.size() - at, static_cast<std::size_t>(session.model_token_budget_remaining(512))});
            const auto step     = session.preview_model(std::span(ids).subspan(at, n), 512, FinishReason::OutputLimit);
            (void)session.commit_preview();
            at += step.accepted_tokens;
            if (step.continuation == runtime::ContinuationAction::ApplyTargetControl) { return at; }
        }
        return std::size_t{0};
    };
    const std::size_t alone = closes(1);
    require(alone != 0, "the budget never closed");
    for (std::size_t width = 2; width <= 12; ++width) { require(closes(width) == alone, "a round's width moved the budget's close"); }

    const auto after = [&](const muse::Frontend& f) {
        auto session    = f.make_output_session(f.prepare(asked("Why?")), {}, {}, {.budget = 4});
        const auto feed = [&](std::string_view text) {
            for (const TokenId id : generated(f, text)) {
                (void)session.preview_model({&id, 1}, 512, FinishReason::OutputLimit);
                (void)session.commit_preview();
                if (!session.pending_control_tokens().empty()) { break; }
            }
        };
        feed(" to=self<|message|>one two three four five");
        const std::vector<TokenId> control(session.pending_control_tokens().begin(), session.pending_control_tokens().end());
        (void)session.preview_control(control, 512);
        (void)session.commit_preview();
        require(session.thinking_stats().model_thinking_tokens == 4, "an injected message counted as the model's thinking");
        if (&f == &fast) {
            const auto reopen = generated(f, " to=self<|message|>");
            require(session.model_token_budget_remaining(512) == reopen.size() && session.model_token_budget_remaining(2) == 2,
                    "after control the recipient fits, but no new reasoning fits");
            const auto step = session.preview_model(reopen, 512, FinishReason::OutputLimit);
            require(step.continuation == runtime::ContinuationAction::ApplyTargetControl && step.accepted_tokens == reopen.size(),
                    "opening reasoning again must ask for the next control before any thought");
            session.discard_preview();
            require(session.thinking_stats().model_thinking_tokens == 4 && session.pending_control_tokens().empty(),
                    "discarded recipient changed the thinking budget");
        }
        feed(" to=user<|message|>Because");
        return session.model_token_budget_remaining(512);
    };
    require(after(fast) == 512, "the default route drafts an answer freely after a control");
    require(after(exact) < 16, "the reproducible route's rounds after a control hold no more than an opener");
}

// Tools a message loads are declared in it, and every later turn of the conversation is accepted.
void loaded_tools(const muse::Frontend& f) {
    const std::string late = R"({"type":"function","function":{"name":"late_tool","description":"Runs late.","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})";
    auto input = asked("Find it", {R"({"type":"function","function":{"name":"search","parameters":{"type":"object"}}})"});
    input.messages.push_back({.role = ChatRole::Assistant, .tool_calls = {{"c1", "search", "{}"}}});
    input.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = "One match."}}, .tool_call_id = "c1"});
    MessagePart part;
    part.kind       = MessagePartKind::LoadedTools;
    part.tool_jsons = {late};
    input.messages.back().parts.push_back(part);
    input.options.deferred_tool_jsons = {late};
    const auto text = f.render(input).text;
    const auto found = text.find("One match.\n\nThese functions are now also available");
    require(found != std::string::npos && text.find("\"name\": \"late_tool\"", found) != std::string::npos, "a loaded tool is not declared");
    input.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "Done."}}});
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Again"}}});
    require(!f.prepare(input).token_ids().empty(), "a later turn");
    auto session = f.make_output_session(f.prepare(input), {}, {});
    const auto got = walk(f, session, atem("late_tool", "<atem:parameter name=\"q\">x</atem:parameter>\n") + "<|eot|>");
    require(got.legal && got.calls.size() == 1, "a loaded tool cannot be called");
}

// preserve_thinking false leaves out the reasoning of the turns that are over, not that of a turn still in its tool loop.
void closed_reasoning(const muse::Frontend& f) {
    auto input = asked("Find it", {R"({"type":"function","function":{"name":"search","parameters":{"type":"object"}}})"});
    const auto step = [&](const std::string& id, const std::string& reasoning) {
        input.messages.push_back({.role = ChatRole::Assistant, .reasoning_content = reasoning, .tool_calls = {{id, "search", "{}"}}});
        input.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = "Found."}}, .tool_call_id = id});
    };
    const auto shown = [&](std::optional<bool> preserve) { // which of the reasonings the prompt holds
        input.options.preserve_thinking = preserve;
        const std::string text          = f.render(input).text;
        std::string out;
        for (const char* one : {"alpha", "beta", "gamma"}) { out += text.find(one) != text.npos ? one[0] : '-'; }
        return out;
    };
    step("c1", "alpha");
    step("c2", "beta");
    require(shown(false) == "ab-" && shown(true) == "ab-" && shown({}) == "ab-", "the running turn lost its reasoning");
    input.messages.push_back({.role = ChatRole::Developer, .parts = {{.text = "Be quick."}}});
    require(shown(false) == "ab-", "an instruction ended the turn");
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "And then?"}}});
    require(shown(false) == "---" && shown(true) == "ab-" && shown({}) == "ab-", "the reasoning of a turn that is over");
    step("c3", "gamma");
    require(shown(false) == "--g" && shown(true) == "abg", "the next turn's reasoning");
}

// The idle prefill's history (PromptContinuationMode::NextTurnHistory) is the beginning of the next request's prompt, up to that
// turn's opener. What the model wrote begins that prompt too when the client sends all of it back.
void next_turns(const muse::Frontend& f) {
    struct Turn {
        std::string name, reasoning, text;
        std::vector<ToolCall> calls;
        std::string written; // by the model, after the generation prompt
    };
    const std::string one = "<atem:parameter name=\"q\">x</atem:parameter>\n";
    const std::vector<Turn> turns{
        {"an answer", "", "Forty-two.", {}, " to=user<|message|>Forty-two.<|eot|>"},
        {"a reasoned answer", "6 times 7", "Forty-two.", {}, " to=self<|message|>6 times 7<|eom|><|start|>assistant to=user<|message|>Forty-two.<|eot|>"},
        {"a call", "Look first", "", {{"c1", "search", R"({"q":"x"})"}}, " to=self<|message|>Look first<|eom|><|start|>assistant" + atem("search", one) + "<|eot|>"},
        {"two calls after a remark", "", "Looking.", {{"c1", "search", R"({"q":"x"})"}, {"c2", "search", R"({"q":"y"})"}}, ""}};
    for (std::size_t at = 0; at < 2 * turns.size(); ++at) {
        const Turn& turn = turns[at % turns.size()];
        const bool drops = at >= turns.size(); // the reasoning of the turns that are over
        auto input       = asked("What is it?", {R"({"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})"});
        if (drops) { input.options.preserve_thinking = false; }
        const auto first = f.prepare(input);
        ChatMessage reply{.role = ChatRole::Assistant};
        if (!turn.text.empty()) { reply.parts.push_back({.text = turn.text}); }
        reply.reasoning_content = turn.reasoning;
        reply.tool_calls        = turn.calls;
        input.messages.push_back(reply);
        auto past                 = input;
        past.options.continuation = PromptContinuationMode::NextTurnHistory;
        const auto history        = f.prepare(past);
        for (const ToolCall& call : turn.calls) { input.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = "Found " + call.id}}, .tool_call_id = call.id}); }
        if (turn.calls.empty()) { input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "And then?"}}}); }
        const auto next = f.prepare(input);
        const auto ids  = history.token_ids(), all = next.token_ids();
        require(ids.size() < all.size() && std::equal(ids.begin(), ids.end(), all.begin()), turn.name + ": the history is not where the next prompt begins");
        require(ids.size() > first.token_ids().size() && ids.back() == muse::kEndTurn && all[ids.size()] == muse::kMessageStart,
                turn.name + ": the history does not end where the next turn begins");
        if (turn.written.empty() || (drops && turn.calls.empty() && !turn.reasoning.empty())) { continue; }
        std::vector<TokenId> decoded(first.token_ids().begin(), first.token_ids().end());
        for (const TokenId id : generated(f, turn.written)) { decoded.push_back(id); }
        require(std::ranges::equal(decoded, ids), turn.name + ": the next prompt does not repeat what the model wrote");
    }
}

// Histories the APIs accept whose calls and results do not pair one to one: each prompt is the one of its paired form.
void unpaired_histories(const muse::Frontend& f) {
    const auto say = [](ChatRole role, std::string text) { return ChatMessage{.role = role, .parts = {{.text = std::move(text)}}}; };
    const auto calls = [](std::vector<ToolCall> list) { return ChatMessage{.role = ChatRole::Assistant, .tool_calls = std::move(list)}; };
    const auto result = [&](std::string id, std::string text) {
        ChatMessage out  = say(ChatRole::Tool, std::move(text));
        out.tool_call_id = std::move(id);
        return out;
    };
    std::string wrong;
    const auto expect = [&](bool good, std::string_view what) { wrong += good ? "" : (wrong.empty() ? "" : ", ") + std::string(what); };
    const auto shown  = [&](std::vector<ChatMessage> messages) {
        PromptInput input;
        input.messages = std::move(messages);
        try {
            const std::string text = f.render(input).text;
            require(!f.prepare(input).token_ids().empty(), "a rendered history was not prepared");
            return text.substr(text.find("<|eot|>") + std::string_view("<|eot|>").size()); // without the template's system turn
        } catch (const std::invalid_argument& error) {
            std::cerr << error.what() << '\n';
            return std::string("refused");
        }
    };
    const auto same = [&](std::vector<ChatMessage> given, std::vector<ChatMessage> paired, std::string_view what) {
        const std::string text = shown(std::move(given));
        expect(text != "refused" && text == shown(std::move(paired)), what);
    };
    const ChatMessage ask = say(ChatRole::User, "q"), next = say(ChatRole::User, "again"), answer = say(ChatRole::Assistant, "A.");
    const std::string turn = "<|start|>user<|message|>again<|eot|><|start|>assistant";
    const auto frame = [](std::string name, std::string text) {
        return "<|start|>tool " + name + "<|message|><tool_output name=\"" + name + "\">\n" + text + "\n</tool_output><|eot|>";
    };

    // A trimmed conversation: the template names a result whose call is gone by its id.
    expect(shown({result("c7", "sunny"), next}) == frame("c7", "sunny") + turn, "begins with a result");
    expect(shown({say(ChatRole::System, "Be brief."), result("c7", "sunny"), result("", "rain"), next}) ==
               frame("c7", "sunny") + frame("tool", "rain") + turn, "begins with a system message and results");

    // The legacy function calls have no id.
    same({ask, calls({{"", "look", R"({"q":"x"})"}}), result("", "one"), calls({{"", "find", R"({"q":"y"})"}}), result("", "two"), answer, next},
         {ask, calls({{"a", "look", R"({"q":"x"})"}}), result("a", "one"), calls({{"b", "find", R"({"q":"y"})"}}), result("b", "two"), answer, next},
         "legacy function calls");
    same({ask, calls({{"", "look", "{}"}, {"b", "find", "{}"}}), result("b", "two"), result("", "one"), next},
         {ask, calls({{"a", "look", "{}"}, {"b", "find", "{}"}}), result("a", "one"), result("b", "two"), next}, "a call without an id beside one with");

    same({ask, calls({{"a", "look", ""}}), result("a", "one")}, {ask, calls({{"a", "look", "{}"}}), result("a", "one")}, "empty arguments");
    same({ask, calls({{"a", "look", "{}"}}), result("a", "one"), calls({{"a", "find", "{}"}}), result("a", "two"), next},
         {ask, calls({{"a", "look", "{}"}}), result("a", "one"), calls({{"b", "find", "{}"}}), result("b", "two"), next}, "an id used again in a later turn");

    // The template needs no result for a call, and a new reply may follow a finished one.
    const ChatMessage both = calls({{"a", "look", "{}"}, {"b", "find", "{}"}});
    const std::string head = shown({ask, both}).substr(0, shown({ask, both}).rfind("<|start|>assistant"));
    expect(shown({ask, both, result("a", "one"), next}) == head + frame("look", "one") + turn, "two calls and one result");
    expect(shown({ask, both, next}) == head + turn, "calls without a result");
    expect(shown({ask, answer}).ends_with("<|start|>assistant to=user<|message|>A.<|eot|><|start|>assistant"), "ends with a reply");

    // What names no call of its turn is refused.
    expect(shown({ask, result("a", "one")}) == "refused" && shown({ask, both, result("c", "one")}) == "refused" &&
               shown({ask, both, result("a", "one"), result("a", "two")}) == "refused", "a result of no call was accepted");
    require(wrong.empty(), "a history: " + wrong);
}

// The efforts the model lacks run as the nearest it has, and null members of a tool are absent ones.
void lenient_options(const muse::Frontend& f) {
    const auto tokens = [&](std::optional<ReasoningEffort> effort) {
        auto input                    = asked("Hi");
        input.options.reasoning_effort = effort;
        const auto prepared           = f.prepare(input);
        return std::vector<TokenId>(prepared.token_ids().begin(), prepared.token_ids().end());
    };
    const auto low = tokens(ReasoningEffort::Low), xhigh = tokens(ReasoningEffort::XHigh);
    require(tokens(ReasoningEffort::None) == low && tokens(ReasoningEffort::Minimal) == low && tokens(ReasoningEffort::Max) == xhigh && low != xhigh,
            "efforts the model lacks");
    const auto nulls  = f.prepare(asked("Hi", {R"({"type":"function","function":{"name":"t","description":null,"parameters":null,"strict":null}})"}));
    auto session      = f.make_output_session(nulls, {}, {});
    require(walk(f, session, atem("t", "") + "<|eot|>").calls.size() == 1, "a tool with null members");
}

// A client that keeps tools of its own (open_tool_names) gets calls to any name; a declared strict tool keeps its schema, and a choice
// that names tools, or none, admits no other. A JSON answer beside tools leaves the calls open whatever the constraint mode.
void open_names(const muse::Frontend& f) {
    auto input = asked("Go", {R"({"type":"function","function":{"name":"mcp__a__b","strict":true,"parameters":{"type":"object","properties":{)"
                              R"("n":{"type":"integer"}},"required":["n"],"additionalProperties":false}}})"});
    const auto closed = f.prepare(input);
    input.options.open_tool_names = true;
    const auto open = f.prepare(input);
    const auto turn = [](std::string_view name, std::string_view lines) { return std::string(kThink) + atem(name, lines) + "<|eot|>"; };
    const std::string any = "<atem:parameter name=\"q\">x</atem:parameter>\n", good = "<atem:parameter name=\"n\">3</atem:parameter>\n";
    const auto legal = [&](const muse::PreparedPrompt& prompt, const ToolChoice& choice, const std::string& text,
                           const std::optional<OutputConstraint>& answer = {}) {
        auto session   = f.make_output_session(prompt, {}, {}, {}, answer, choice);
        const auto got = walk(f, session, text);
        return got.legal && got.finished && got.calls.size() == 1;
    };
    for (const char* name : {"mcp__a__c", "mcp__a", "mcp__a__bc", "Bash", "x"}) {
        require(legal(open, {}, turn(name, any)), std::string("an undeclared tool cannot be called: ") + name);
        require(!legal(closed, {}, turn(name, any)), std::string("a closed set admits another name: ") + name);
    }
    require(legal(open, {}, turn("mcp__a__b", good)) && !legal(open, {}, turn("mcp__a__b", any)), "a strict tool lost its schema");
    require(legal(open, {.mode = ToolChoiceMode::Required}, turn("Bash", any)), "a required call to an undeclared tool");
    require(!legal(open, {.allowed_names = std::vector<std::string>{"mcp__a__b"}}, turn("Bash", any)), "a named choice called another tool");
    require(!legal(open, {.mode = ToolChoiceMode::None}, turn("Bash", any)), "tool choice none called");
    // A name the API does not take back would end the conversation.
    require(legal(open, kFree, turn("other", any)) && !legal(open, kFree, turn("functions.other", any)), "a call that cannot be sent back");
    const auto json = OutputConstraint::json_object();
    require(legal(closed, kFree, turn("mcp__a__b", good), json) && legal(open, kFree, turn("Bash", any), json), "a JSON answer took the calls away");
}

// Muse Glimmer often ends a call right after its last parameter. The grammar admits the end there, as at any point of the closing tags, and
// the call is whole; nowhere else.
void unwritten_closing_tags(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {
        R"({"type":"function","function":{"name":"set","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},)"
        R"("days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}}})",
        R"({"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})"}));
    const auto open  = [](std::string_view name) {
        return " to=" + std::string(name) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + std::string(name) + "\">\n";
    };
    const std::string text = "<atem:parameter name=\"text\">a\n</atem:parameter>", city = "<atem:parameter name=\"city\">Paris</atem:parameter>",
                      days = "<atem:parameter name=\"days\">3</atem:parameter>";
    const auto run = [&](const std::string& turn, const ToolChoice& choice = {}) {
        auto session = f.make_output_session(prepared, {}, {}, {}, {}, choice);
        auto out     = walk(f, session, std::string(kThink) + turn);
        if (out.finished) { require(session.constraint_observation()->terminated, "the grammar did not see the turn's end"); }
        return out;
    };
    for (const char* written : {"", "\n", "\n</atem:invoke>", "\n</atem:invoke>\n", "\n</atem:invoke>\n</atem:function_calls>"}) {
        const auto got = run(open("note") + text + written + "<|eot|>");
        require(got.legal && got.finished && got.content.empty() && got.calls.size() == 1 && got.calls[0].arguments_json == R"({"text":"a\n"})",
                std::string("a call that ends after its parameter and '") + written + "'");
    }
    // A call without parameters: from its own closing tag on.
    for (const char* written : {"</atem:invoke>", "</atem:invoke>\n", "</atem:invoke>\n</atem:func", "</atem:invoke>\n</atem:function_calls>"}) {
        const auto got = run(open("note") + written + "<|eot|>");
        require(got.legal && got.finished && got.content.empty() && got.calls.size() == 1 && got.calls[0].arguments_json == "{}",
                std::string("a call without parameters that ends after '") + written + "'");
    }
    require(!run(open("note") + "</atem:inv<|eot|>").legal && !run(open("set") + "</atem:invoke><|eot|>").legal, "a call without parameters that ends elsewhere");
    const std::string next = "<|eom|><|start|>assistant";
    auto got = run(open("note") + text + next + open("set") + city + "\n" + days + "<|eot|>");
    require(got.legal && got.calls.size() == 2 && got.calls[1].arguments_json == R"({"city":"Paris","days":3})", "a call after one without its closing tags");
    require(!run(open("note") + text + next + open("note") + text + "<|eot|>", {.parallel = false}).legal, "parallel false took two calls");
    require(run(open("note") + text + "<|eot|>", {.mode = ToolChoiceMode::Required}).calls.size() == 1, "a required call");
    // A strict tool still needs what its schema requires, and no message ends inside a value, a tag or before the first parameter.
    require(!run(open("set") + city + "<|eot|>").legal && !run(open("note") + "<|eot|>").legal && !run(open("note") + "<atem:parameter name=\"text\">a<|eot|>").legal &&
                !run(open("note") + text + "\n<atem:parameter name=\"b<|eot|>").legal && !run(open("note") + text + "\n<atem:parameter name=\"b\">c<|eot|>").legal,
            "a call that ends elsewhere");
    // Drafts past such an end, and a round that is discarded, leave the grammar as they found it.
    auto session       = f.make_output_session(prepared, {}, {}, {}, {}, ToolChoice{});
    const auto before  = generated(f, std::string(kThink) + open("note") + text);
    const auto after   = generated(f, next + open("note") + text + "<|eot|>");
    (void)session.preview_model(before, 4096, FinishReason::OutputLimit);
    (void)session.commit_preview();
    std::vector<std::uint32_t> words(((202048 + 31) / 32) * (after.size() + 1)), again(words.size());
    require(session.grammar_masks(after, words, {}).dead == (std::uint64_t{0}), "a legal draft met a dead end");
    (void)session.preview_model(after, 4096, FinishReason::OutputLimit);
    session.discard_preview();
    (void)session.grammar_masks(after, again, {});
    require(words == again, "a discarded round moved the grammar");
    const auto end = session.preview_model(after, 4096, FinishReason::OutputLimit);
    (void)session.commit_preview();
    require(end.finish_reason == FinishReason::StopToken && session.take_tool_calls().size() == 2, "the calls of one round");
}

// A call that only repeats itself ends as at the output's limit, at one token whatever the rounds, and is never made.
void repeated_call_text(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {R"({"type":"function","function":{"name":"set","parameters":{"type":"object"}}})"}));
    const std::string call = " to=set<|message|><atem:function_calls>\n<atem:invoke name=\"set\">\n<atem:parameter name=\"a\">";
    auto ids               = generated(f, call + "1</atem:parameter><|eom|><|start|>assistant" + call);
    const auto loop        = generated(f, "value_value_value_value_value_value_value_value_");
    while (ids.size() < 12000) { ids.insert(ids.end(), loop.begin(), loop.end()); }
    const auto run = [&](std::size_t width, bool tolerant) {
        auto session = f.make_output_session(prepared, {}, {.tolerant_tool_calls = tolerant}, {}, {}, tolerant ? kFree : ToolChoice{});
        std::size_t used = 0;
        for (;;) {
            require(used < ids.size(), "a call that repeats itself went on");
            const auto step = session.preview_model(std::span(ids).subspan(used, std::min(width, ids.size() - used)), 64000, FinishReason::OutputLimit);
            const auto sent = session.commit_preview();
            for (const auto& delta : sent) { require(tolerant || delta.channel != OutputChannel::Content, "a constrained call that repeats itself became text"); }
            for (const auto& piece : sent.tool_calls()) { require(!piece.complete || piece.index == 0, "a call that repeats itself was closed"); }
            used += step.accepted_tokens;
            if (!step.finished()) { continue; }
            const auto calls = session.take_tool_calls();
            require(step.finish_reason == FinishReason::OutputLimit && calls.size() == 1 && calls[0].arguments_json == R"({"a":1})" &&
                        session.tool_call_parse_diagnostics().repeated_call_text,
                    "a call that repeats itself");
            return used;
        }
    };
    const std::size_t alone = run(1, false);
    require(alone < 8192 && run(7, false) == alone && run(500, false) == alone && run(7, true) == alone, "a round's width moved the end");
}

// So does a string of a JSON answer.
void repeated_answer_text(const muse::Frontend& f) {
    const auto prepared = f.prepare(asked("Go", {}));
    auto ids            = generated(f, " to=user<|message|>{\"text\": \"");
    const auto loop     = generated(f, "value_value_value_value_value_value_value_value_");
    while (ids.size() < 12000) { ids.insert(ids.end(), loop.begin(), loop.end()); }
    const auto run = [&](std::size_t width) {
        auto session     = f.make_output_session(prepared, {}, {}, {}, OutputConstraint::json_object());
        std::size_t used = 0;
        for (;;) {
            require(used < ids.size(), "a JSON string that repeats itself went on");
            const auto step = session.preview_model(std::span(ids).subspan(used, std::min(width, ids.size() - used)), 64000, FinishReason::OutputLimit);
            (void)session.commit_preview();
            used += step.accepted_tokens;
            if (!step.finished()) { continue; }
            require(step.finish_reason == FinishReason::OutputLimit && session.tool_call_parse_diagnostics().repeated_answer_text, "a JSON string that repeats itself");
            return used;
        }
    };
    const std::size_t alone = run(1);
    require(alone < 8192 && run(7) == alone && run(500) == alone, "a round's width moved the end");
}

} // namespace

int main() {
    const auto* dir = std::getenv("INFERNIX_TEST_MUSE_RELEASE_METADATA");
    if (dir == nullptr || *dir == '\0') {
        std::cout << "Need INFERNIX_TEST_MUSE_RELEASE_METADATA with pinned NVFP4 frontend assets\n";
        return 77;
    }
    try {
        const Path root(dir);
        const auto golden = Json::parse(read(Path(INFERNIX_SOURCE_DIR) /
            "tests/models/muse_glimmer/fixtures/frontend_golden.json"));
        const muse::Frontend f({read(root / "tokenizer.json"), read(root / "tokenizer_config.json"),
            read(root / "generation_config.json"), read(root / "chat_template.jinja")}, {.max_context = 4096});
        for (const auto& item : golden["chat"]) {
            auto p = prompt(item);
            // Infernix's tool-result adapter uses ids and canonical call order rather than
            // trusting caller-supplied tool names or the arrival order of parallel results.
            if (p.messages.back().role == ChatRole::Tool) {
                std::iter_swap(p.messages.end() - 1, p.messages.end() - 2);
            }
            const auto name = item["name"].get<std::string>();
            const auto expected = item["expected_ids"].get<std::vector<TokenId>>();
            const auto rendered = f.render(p);
            require(rendered.text == item["expected_text"].get_ref<const std::string&>(), name + ": official prompt bytes differ");
            require(rendered.ids == expected, name + ": official prompt token ids differ");
            const auto prepared = f.prepare(p);
            require(std::ranges::equal(prepared.token_ids(), expected), name + ": prepare ids differ");
            require(f.count_tokens(p) == expected.size(), name + ": count differs");
            require(prepared.summary().opens_reasoning && !prepared.summary().starts_in_reasoning,
                    name + ": prompt does not yet open a private reasoning frame");
        }

        replaced_template_and_archive(root);
        shared_beginnings(root);
        const std::pair<const char*, std::function<void()>> behaviours[] = {
            {"argument types", [&] { argument_types(f); }}, {"variant types", [&] { variant_types(f); }}, {"broken UTF-8", [&] { broken_utf8(f); }},
            {"strict unions", [&] { strict_unions(f); }},   {"strict schemas", [&] { strict_schemas(f); }}, {"strict lengths", [&] { strict_lengths(f); }}, {"repeated names", [&] { repeated_names(f); }},
            {"tolerant calls", [&] { tolerant_calls(f); }},
            {"ignored end", [&] { ignored_end(f); }},       {"budget rounds", [&] { budget_rounds(root); }},
            {"loaded tools", [&] { loaded_tools(f); }},     {"lenient options", [&] { lenient_options(f); }},
            {"unwritten closing tags", [&] { unwritten_closing_tags(f); }}, {"repeated call text", [&] { repeated_call_text(f); }},
            {"repeated answer text", [&] { repeated_answer_text(f); }},
            {"open names", [&] { open_names(f); }},         {"preparation control", [&] { preparation_control(f); }},
            {"withdrawn tools", [&] { withdrawn_tools(f); }}, {"next turns", [&] { next_turns(f); }},
            {"closed reasoning", [&] { closed_reasoning(f); }},
            {"unpaired histories", [&] { unpaired_histories(f); }}};
        std::string failed; // each on its own, so one failure does not hide the rest
        for (const auto& [name, run] : behaviours) {
            try {
                run();
            } catch (const std::exception& error) {
                std::cerr << name << ": " << error.what() << '\n';
                failed += std::string(failed.empty() ? "" : ", ") + name;
            }
        }
        require(failed.empty(), "failed: " + failed);
        auto p = prompt(golden["chat"][1]);
        const auto chat = f.tokenize_chat(p);
        require(chat.generated_marked && !chat.generated.empty() && chat.generated[0] == 0,
                "model-origin indexing failed");
        std::string model_generated;
        for (std::size_t i = 0; i < chat.ids.size(); ++i) {
            if (chat.generated[i] != 0) {
                model_generated += f.detokenize_bytes(std::span(chat.ids).subspan(i, 1));
            }
        }
        require(model_generated.starts_with(" to=self"), "the prompt-owned opener was scored as model output");

        p.options.chat_template_kwargs_json = R"({"current_date":"2026-02-29"})";
        rejects([&] { (void)f.count_tokens(p); }, "accepted invalid date");
        p = prompt(golden["chat"][0]);
        p.messages.back().parts.push_back({.kind = MessagePartKind::Media});
        rejects([&] { (void)f.count_tokens(p); }, "text-only count accepted image");
        rejects([&] { (void)f.prepare(p); }, "text-only prepare accepted image");

        const auto& mixed = golden.at("media");
        auto visual = prompt(mixed);
        rejects([&] { (void)f.prepare(visual); }, "a text frontend accepted media");
        rejects([&] { (void)f.render(visual); }, "a text frontend rendered media");
        media_prompts(root, golden);
        listed_files(root);
        history_numbers(root);

        const auto raw = golden["raw"]["text"].get<std::string>();
        const auto raw_ids = golden["raw"]["ids"].get<std::vector<TokenId>>();
        require(f.tokenize_text(raw) == raw_ids, "official raw tokenizer ids differ");
        require(f.detokenize_bytes(raw_ids) == raw, "raw byte round-trip differs");
        const auto literal = f.tokenize_text("<|begin_of_text|><|eot|>");
        require(std::find(literal.begin(), literal.end(), muse::kBos) == literal.end() &&
                std::find(literal.begin(), literal.end(), muse::kEndTurn) == literal.end(),
                "literal input manufactured a model control token");

        const auto prepared = f.prepare(prompt(golden["chat"][2]));
        const auto input = golden["output"]["ids"].get<std::vector<TokenId>>();
        auto out = f.make_output_session(prepared, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
        // Preview a batch and discard it; the partitioned replay below must still behave
        // exactly like a fresh, never-previewed session and produce its tool call once.
        const auto speculative = out.preview_model(input, 4096, FinishReason::OutputLimit);
        require(speculative.finish_reason == FinishReason::StopToken, "EOM ended speculative batch early");
        out.discard_preview();
        require(!out.has_tool_calls() && out.reasoning_tokens() == 0, "discard published model state");

        std::string text;
        std::string reasons;
        for (std::size_t i = 0; i < input.size(); ++i) {
            const auto step = out.preview_model(std::span(input).subspan(i, 1), 4096, FinishReason::OutputLimit);
            require(step.accepted_tokens == 1, "single-token replay rejected token");
            require(step.finish_reason == (i + 1 == input.size() ? FinishReason::StopToken : FinishReason::None),
                    "EOM/EOT stop distinction failed");
            for (const auto& delta : out.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? reasons : text) += delta.text;
            }
        }
        // The fixture's turn holds the commentary "wait.", which Meta's response template drops and this session publishes.
        require(text == "wait.\n\n" + golden["output"]["content"].get<std::string>() && reasons == golden["output"]["reasoning"].get_ref<const std::string&>(),
                "stream channel or incremental UTF-8 mismatch");
        const auto calls = out.take_tool_calls();
        const auto& call = golden["output"]["call"];
        require(calls.size() == 1 && calls[0].name == call["name"].get_ref<const std::string&>() &&
                Json::parse(calls[0].arguments_json) == call["arguments"], "ATEM normalization failed");

        // The default mode protects every call, so its turn cannot be empty; a free one can.
        auto guarded = f.make_output_session(prepared, {});
        require(guarded.constrained() && !walk(f, guarded, "<|eot|>").legal, "a protected turn may be empty");
        auto empty = f.make_output_session(prepared, {}, {}, {}, {}, {.constraints = ToolConstraintMode::Automatic});
        require(empty.preview_model(std::array{muse::kEos}, 64, FinishReason::OutputLimit).finish_reason ==
                FinishReason::StopToken && empty.commit_preview().empty(), "empty EOS is not an empty turn");
        auto limited = f.make_output_session(prepared, {});
        require(limited.preview_model({}, 0, FinishReason::OutputLimit).finish_reason == FinishReason::OutputLimit &&
                limited.commit_preview().empty(), "empty length-capped turn is not empty");

        constrained_turns(f);
        thinking_budget(f);
        reasoning_loop(f);
        opened_answers(f);
        garbled_turns(f, prepared);
        fallbacks(f, prepared, call["name"].get_ref<const std::string&>());

        std::cout << "Muse prompt, tokenizer, reasoning, ATEM, constraint, thinking-budget and reasoning-loop cases passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
