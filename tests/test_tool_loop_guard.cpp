// The cross-turn tool-loop guard (serve/tool_loop_guard.h, candidates BQ-02): which conversations count as a loop,
// the turns it fires on, and what it changes in the request it fires on (CPU only).
#include "serve/anthropic_messages.h"
#include "serve/request_json.h"
#include "serve/serve_options.h"
#include "serve/tool_loop_guard.h"
#include "serve/translate.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::serve;
using infernix::ChatRole;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ChatTurn text_turn(ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = "text";
    part.text     = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}

struct Call {
    std::string name;
    std::string arguments;
    std::string result;
    bool error = false;
};

// One step: an assistant turn with `calls` (ids unique per step, so ids never match across steps) and their results.
void add_step(GenerationRequest& request, const std::vector<Call>& calls) {
    static int next_id = 0;
    ChatTurn assistant = text_turn(ChatRole::Assistant, "Let me try that.");
    std::vector<ChatTurn> results;
    for (const Call& call : calls) {
        const std::string id = "call_" + std::to_string(next_id++);
        assistant.tool_calls.push_back(ToolCall{id, call.name, call.arguments});
        ChatTurn result           = text_turn(ChatRole::Tool, call.result);
        result.tool_call_id       = id;
        result.tool_result_is_error = call.error;
        results.push_back(std::move(result));
    }
    request.messages.push_back(std::move(assistant));
    for (ChatTurn& result : results) { request.messages.push_back(std::move(result)); }
}

GenerationRequest conversation() {
    GenerationRequest request;
    request.messages.push_back(text_turn(ChatRole::System, "You are an agent."));
    request.messages.push_back(text_turn(ChatRole::User, "Build the project."));
    return request;
}

const Call kBuild{"run", R"({"command": "make", "cwd": "/src"})", "error: missing header foo.h", true};

int test_counts() {
    int failures = 0;
    GenerationRequest request = conversation();
    add_step(request, {kBuild});
    failures += check(!trailing_tool_loop(request), "a single step counted as a loop");
    add_step(request, {kBuild});
    const auto two = trailing_tool_loop(request);
    failures += check(two && two->period == 1 && two->repeats == 2 && !tool_loop_guard_fires(*two),
                      "two equal steps: repeats 2, the guard must not fire");
    // Key order and spacing in the arguments, and a different call id, do not make a step different.
    add_step(request, {Call{"run", R"({"cwd":"/src","command":"make"})", kBuild.result, true}});
    const auto three = trailing_tool_loop(request);
    failures += check(three && three->period == 1 && three->repeats == 3 && tool_loop_guard_fires(*three),
                      "three equal steps (arguments reordered): the guard must fire");
    // Fires at 3, 6, 12, then every 24 more.
    std::vector<std::uint32_t> fired;
    for (std::uint32_t repeats = 4; repeats <= 60; ++repeats) {
        add_step(request, {kBuild});
        const auto loop = trailing_tool_loop(request);
        if (!loop || loop->repeats != repeats) {
            failures += check(false, "a run of equal steps miscounted");
            break;
        }
        if (tool_loop_guard_fires(*loop)) { fired.push_back(repeats); }
    }
    failures += check(fired == std::vector<std::uint32_t>{6, 12, 36, 60}, "the guard's back-off is not 3/6/12, +24");
    return failures;
}

int test_not_loops() {
    int failures = 0;
    // A poll whose result changes is making progress.
    GenerationRequest poll = conversation();
    for (int i = 0; i < 5; ++i) { add_step(poll, {Call{"status", "{}", "progress " + std::to_string(i * 20) + "%"}}); }
    failures += check(!trailing_tool_loop(poll), "a poll with changing results counted as a loop");
    // The same result once marked an error and once not: different steps.
    GenerationRequest flag = conversation();
    add_step(flag, {kBuild});
    add_step(flag, {Call{kBuild.name, kBuild.arguments, kBuild.result, false}});
    add_step(flag, {kBuild});
    failures += check(!trailing_tool_loop(flag), "an error result equalled a success result");
    // A user turn ends the count: the loop must be the conversation's trailing run.
    GenerationRequest interrupted = conversation();
    add_step(interrupted, {kBuild});
    add_step(interrupted, {kBuild});
    interrupted.messages.push_back(text_turn(ChatRole::User, "Keep going."));
    add_step(interrupted, {kBuild});
    const auto after_user = trailing_tool_loop(interrupted);
    failures += check(!after_user, "steps before a user turn counted");
    // A conversation that ends in a user turn or an assistant reply is not after a tool result.
    GenerationRequest ends_user = conversation();
    for (int i = 0; i < 3; ++i) { add_step(ends_user, {kBuild}); }
    ends_user.messages.push_back(text_turn(ChatRole::User, "Why?"));
    failures += check(!trailing_tool_loop(ends_user) && !apply_tool_loop_guard(ends_user),
                      "a conversation ending in a user turn fired the guard");
    // It raises the penalty the request would run with, the artifact's own included, and never lowers it.
    GenerationRequest stuck = conversation();
    for (int i = 0; i < 3; ++i) { add_step(stuck, {kBuild}); }
    infernix::ModelSamplingDefaults artifact;
    artifact.thinking.presence_penalty = 1.75F;
    const auto kept = apply_tool_loop_guard(stuck, std::nullopt, artifact), raised = apply_tool_loop_guard(stuck);
    failures += check(kept && kept->request.sampling.presence_penalty == 1.75F && raised && raised->request.sampling.presence_penalty == 1.5F,
                      "the guard lowered the artifact's presence penalty, or did not raise none");
    // A result with an image is not compared (screenshots), and ends the count there.
    GenerationRequest screenshot = conversation();
    for (int i = 0; i < 3; ++i) {
        add_step(screenshot, {Call{"screenshot", "{}", "the screen"}});
        ContentPart image;
        image.kind     = ContentKind::Image;
        image.type_raw = "image_url";
        screenshot.messages.back().content.push_back(std::move(image));
    }
    failures += check(!trailing_tool_loop(screenshot), "results with images were compared");
    // IC-D412: nor once a server without vision has put the same note where each image was.
    for (const ContentKind kind : {ContentKind::Image, ContentKind::Video}) {
        for (ChatTurn& turn : screenshot.messages) {
            if (turn.role == ChatRole::Tool) { turn.content.back().kind = kind; }
        }
        const auto noted = omit_tool_result_media(screenshot);
        failures += check(noted && !apply_tool_loop_guard(*noted), "results whose media was omitted were compared");
    }
    // A client's own text of the same words is compared as any text, and so is a fresh run after media.
    GenerationRequest literal = *omit_tool_result_media(screenshot);
    for (int i = 0; i < 3; ++i) { add_step(literal, {Call{"screenshot", "{}", std::string(kToolImageOmittedNote)}}); }
    const auto fresh = trailing_tool_loop(literal);
    failures += check(fresh && fresh->repeats == 3, "a text result was not compared after results with media");
    return failures;
}

int test_cycles_and_parallel() {
    int failures = 0;
    // A two-step cycle: fires on the turn its third cycle completes, not on the step inside it.
    const Call edit{"edit", R"({"file":"a.c"})", "ok"};
    GenerationRequest cycle = conversation();
    add_step(cycle, {edit});
    add_step(cycle, {kBuild});
    add_step(cycle, {edit});
    add_step(cycle, {kBuild});
    add_step(cycle, {edit});
    const auto partial = trailing_tool_loop(cycle);
    failures += check(partial && partial->period == 2 && partial->repeats == 2 && !tool_loop_guard_fires(*partial),
                      "two and a half cycles fired the guard");
    add_step(cycle, {kBuild});
    const auto whole = trailing_tool_loop(cycle);
    failures += check(whole && whole->period == 2 && whole->repeats == 3 && tool_loop_guard_fires(*whole),
                      "three whole two-step cycles did not fire the guard");
    // Parallel calls in another order are the same step.
    const Call read{"read", R"({"path":"foo.h"})", "no such file"};
    GenerationRequest parallel = conversation();
    add_step(parallel, {read, kBuild});
    add_step(parallel, {kBuild, read});
    add_step(parallel, {read, kBuild});
    const auto loop = trailing_tool_loop(parallel);
    failures += check(loop && loop->period == 1 && loop->repeats == 3, "parallel calls in another order differed");
    return failures;
}

int test_guarded_request() {
    int failures = 0;
    GenerationRequest request = conversation();
    for (int i = 0; i < 3; ++i) { add_step(request, {kBuild}); }
    request.sampling.presence_penalty = 0.5;
    const auto guarded = apply_tool_loop_guard(request);
    if (!guarded) { return check(false, "the guard did not fire on three equal steps"); }
    const ChatTurn& last = guarded->request.messages.back();
    failures += check(last.role == ChatRole::Tool && last.content.size() == 2 &&
                          last.content[0].text == kBuild.result &&
                          last.content[1].text.find("3 times in a row") != std::string::npos,
                      "the note was not appended to the latest tool result");
    failures += check(guarded->request.messages.size() == request.messages.size(), "the guard added a turn");
    failures += check(guarded->request.enable_thinking == true, "thinking was not turned on");
    failures += check(guarded->request.sampling.presence_penalty == kToolLoopPresencePenalty,
                      "the presence penalty was not raised to 1.5");
    failures += check(guarded->loop.period == 1 && guarded->loop.repeats == 3, "the fired loop was not reported");
    failures += check(!apply_tool_loop_guard(guarded->request), "the guarded request fired again");
    // An explicit thinking choice stands; a higher presence penalty stays.
    GenerationRequest chose = request;
    chose.enable_thinking            = false;
    chose.sampling.presence_penalty  = 1.8;
    const auto kept = apply_tool_loop_guard(chose);
    failures += check(kept && kept->request.enable_thinking == false &&
                          kept->request.sampling.presence_penalty == 1.8,
                      "the guard overrode the client's thinking choice or lowered its penalty");
    GenerationRequest effort = request;
    effort.reasoning_effort = RequestedReasoningEffort::None;
    const auto effort_kept = apply_tool_loop_guard(effort);
    failures += check(effort_kept && !effort_kept->request.enable_thinking,
                      "the guard set enable_thinking beside an explicit effort");
    for (const char* kwargs : {R"({"enable_thinking": false})", R"({"reasoning_effort": "none"})"}) {
        GenerationRequest kwarg = request;
        kwarg.chat_template_kwargs_json = kwargs;
        const auto kwarg_kept = apply_tool_loop_guard(kwarg);
        failures += check(kwarg_kept && !kwarg_kept->request.enable_thinking,
                          "the guard set enable_thinking beside a template kwarg's choice");
    }
    GenerationRequest null_kwarg = request;
    null_kwarg.chat_template_kwargs_json = R"({"enable_thinking": null, "other": 1})";
    const auto null_on = apply_tool_loop_guard(null_kwarg);
    failures += check(null_on && null_on->request.enable_thinking == true,
                      "a null kwarg was taken as the client's thinking choice");
    return failures;
}

// RX-619: an ineligible long cycle does not mask an eligible short loop. RX-623: the guard raises the penalty a
// request inherits from the server, and never lowers it.
int test_masking_and_inherited_penalty() {
    int failures = 0;
    const Call other{"run", R"({"command": "ls"})", "file list", false};
    GenerationRequest request = conversation();
    for (int round = 0; round < 4; ++round) {
        add_step(request, {other});
        for (int i = 0; i < 3; ++i) { add_step(request, {kBuild}); }
    }
    const auto loop = trailing_tool_loop(request);
    failures += check(loop && loop->period == 1 && loop->repeats == 3 && tool_loop_guard_fires(*loop),
                      "a 4-step cycle repeated 4 times masked the 3 equal trailing steps");
    failures += check(apply_tool_loop_guard(request).has_value(), "the guard did not fire on the short loop");

    GenerationRequest plain = conversation();
    for (int i = 0; i < 3; ++i) { add_step(plain, {kBuild}); }
    const auto inherited = apply_tool_loop_guard(plain, 1.8F);
    failures += check(inherited && inherited->request.sampling.presence_penalty &&
                          *inherited->request.sampling.presence_penalty > 1.79,
                      "the guard lowered the server's presence penalty of 1.8");
    const auto low = apply_tool_loop_guard(plain, 0.5F);
    failures += check(low && low->request.sampling.presence_penalty == kToolLoopPresencePenalty,
                      "the guard did not raise a lower server penalty to the floor");

    // DR-556: one search returning another tool's definition each time is no repeated result.
    const Call search{"tool_search", R"({"query": "weather"})", "loaded", false};
    for (const bool same : {false, true}) {
        GenerationRequest searches = conversation();
        for (int i = 0; i < 3; ++i) {
            add_step(searches, {search});
            ToolDefinition tool;
            tool.name              = same ? "lookup" : "lookup" + std::to_string(i);
            tool.input_schema_json = "{}";
            searches.messages.back().loaded_tools.push_back(std::move(tool));
        }
        failures += check(trailing_tool_loop(searches).has_value() == same,
                          same ? "equal search results with equal loaded tools were not a loop"
                               : "searches loading different tools counted as a repeated result");
    }
    return failures;
}

// Text turns that came with a step's results (Claude Code's reminders beside a tool result, mid-conversation system
// messages) belong to the step.
int test_annotations() {
    int failures = 0;
    GenerationRequest reminded = conversation();
    for (int i = 0; i < 3; ++i) {
        add_step(reminded, {kBuild});
        reminded.messages.push_back(text_turn(ChatRole::User, "<system-reminder>Keep the todo list current.</system-reminder>"));
    }
    reminded.messages.push_back(text_turn(ChatRole::System, "The following deferred tools are now available: beta"));
    const auto loop = trailing_tool_loop(reminded);
    failures += check(!loop, "a step with a trailing system message equalled the steps without one");
    reminded.messages.pop_back();
    const auto fired = apply_tool_loop_guard(reminded);
    failures += check(fired && fired->loop.period == 1 && fired->loop.repeats == 3,
                      "equal steps with equal reminders beside their results did not fire the guard");
    if (fired) {
        const auto& messages = fired->request.messages;
        const ChatTurn& result = messages[messages.size() - 2];
        failures += check(result.role == ChatRole::Tool && result.content.size() == 2 &&
                              messages.back().role == ChatRole::User && messages.back().content.size() == 1,
                          "the note was not put on the latest tool result, before the reminder");
        failures += check(!apply_tool_loop_guard(fired->request), "the guarded request fired again");
    }
    // A reminder that changes makes its step differ; so does a new instruction from the user.
    GenerationRequest changed = conversation();
    for (int i = 0; i < 3; ++i) {
        add_step(changed, {kBuild});
        changed.messages.push_back(text_turn(ChatRole::User, "<system-reminder>turn " + std::to_string(i) + "</system-reminder>"));
    }
    failures += check(!trailing_tool_loop(changed), "steps whose reminders differ counted as a loop");
    // A system message that came with each result, the same every time, keeps the steps equal.
    GenerationRequest system = conversation();
    for (int i = 0; i < 3; ++i) {
        add_step(system, {kBuild});
        system.messages.push_back(text_turn(ChatRole::System, "Tool list unchanged."));
    }
    const auto with_system = apply_tool_loop_guard(system);
    failures += check(with_system && with_system->request.messages.back().role == ChatRole::System &&
                          with_system->request.messages.back().content.size() == 1,
                      "equal steps each followed by the same system message did not fire, or the note went on it");
    return failures;
}

// The shape Claude Code sends, through the Anthropic parser: tool_use, then a user message of the tool_result and a
// reminder text block.
int test_anthropic_shape() {
    using Json = RequestJson;
    Json messages = Json::array({Json{{"role", "user"}, {"content", "Build the project."}}});
    for (int i = 0; i < 3; ++i) {
        const std::string id = "toolu_" + std::to_string(i);
        messages.push_back(Json{{"role", "assistant"},
                                {"content", Json::array({Json{{"type", "tool_use"},
                                                              {"id", id},
                                                              {"name", "Bash"},
                                                              {"input", Json{{"command", "make"}}}}})}});
        messages.push_back(Json{{"role", "user"},
                                {"content", Json::array({Json{{"type", "tool_result"},
                                                              {"tool_use_id", id},
                                                              {"content", "error: missing header foo.h"},
                                                              {"is_error", true}},
                                                         Json{{"type", "text"},
                                                              {"text", "<system-reminder>Keep going.</system-reminder>"}}})}});
    }
    const Json body{{"model", "qwen"},
                    {"max_tokens", 1024},
                    {"tools", Json::array({Json{{"name", "Bash"},
                                                {"description", "Run a command"},
                                                {"input_schema", Json{{"type", "object"},
                                                                      {"properties", Json{{"command", Json{{"type", "string"}}}}}}}}})},
                    {"messages", messages}};
    const GenerationRequest request = parse_anthropic_messages_request(body, RequestLimits{}).generation;
    const auto fired = apply_tool_loop_guard(request);
    return check(fired && fired->loop.period == 1 && fired->loop.repeats == 3,
                 "Claude Code's tool_result + reminder shape did not fire the guard");
}

int test_option() {
    const auto parse = [](std::vector<std::string> arguments) {
        std::vector<char*> argv;
        for (std::string& argument : arguments) { argv.push_back(argument.data()); }
        return parse_serve_options(static_cast<int>(argv.size()), argv.data());
    };
    int failures = check(!parse({"infernix-serve", "model.infernix"}).tool_loop_guard, "the guard is on by default");
    failures += check(parse({"infernix-serve", "model.infernix", "--tool-loop-guard", "on"}).tool_loop_guard,
                      "--tool-loop-guard on did not turn it on");
    failures += check(!parse({"infernix-serve", "model.infernix", "--tool-loop-guard", "off"}).tool_loop_guard,
                      "--tool-loop-guard off did not turn it off");
    bool refused = false;
    try {
        (void)parse({"infernix-serve", "model.infernix", "--tool-loop-guard", "yes"});
    } catch (const std::invalid_argument&) { refused = true; }
    failures += check(refused, "--tool-loop-guard yes was accepted");
    return failures;
}

} // namespace

int main() {
    int failures = test_counts() + test_not_loops() + test_cycles_and_parallel() + test_guarded_request() + test_masking_and_inherited_penalty() + test_annotations() +
                   test_anthropic_shape() + test_option();
    if (failures == 0) { std::cout << "tool loop guard tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
