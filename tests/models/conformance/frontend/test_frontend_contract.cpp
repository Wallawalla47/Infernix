// The four chat frontends held to the same rules of the public API (CPU only): one function a rule, one record a family
// (family.h). A rule learnt from one family's defect then holds every other to it. A family that cannot follow a rule
// states it (`absent`) or is listed as differing (`differs`); a listed difference that no longer occurs fails the test as
// an unlisted one does, so neither list can go stale. Qwen's frontend needs no model's files; the others are skipped by
// name without theirs: INFERNIX_TEST_INKLING_TOKENIZER_DIR, INFERNIX_TEST_MISTRAL5_TEKKEN,
// INFERNIX_TEST_MUSE_RELEASE_METADATA.

#include "driver.h"
#include "family.h"

#include <chrono>
#include <cstdio>
#include <functional>
#include <set>

namespace infernix::test::frontend_contract {
namespace {

int failures = 0;

// ---- judging -------------------------------------------------------------------------------------------------------

struct Judge {
    std::string_view family;
    std::span<const Note> absent, differs;
    std::set<std::string, std::less<>> judged;

    static const Note* find(std::span<const Note> notes, std::string_view id) {
        for (const Note& note : notes) {
            if (note.rule == id) { return &note; }
        }
        return nullptr;
    }

    // `body` returns what is wrong, or nothing. An exception it lets out is a failure of this check alone.
    void operator()(const std::string& id, const std::function<std::string()>& body) {
        const std::string what = std::string(family) + " " + id;
        judged.insert(id);
        if (const Note* note = find(absent, id)) {
            std::printf("  --   %s: not applicable: %s\n", what.c_str(), std::string(note->reason).c_str());
            return;
        }
        std::string wrong;
        try {
            wrong = body();
        } catch (const std::exception& e) { wrong = std::string("threw: ") + e.what(); }
        const Note* known = find(differs, id);
        if (wrong.empty() && known == nullptr) {
            std::printf("  ok   %s\n", what.c_str());
        } else if (!wrong.empty() && known != nullptr) {
            std::printf("  ~~   %s: known difference: %s (%s)\n", what.c_str(), std::string(known->reason).c_str(), wrong.c_str());
        } else {
            ++failures;
            std::printf("  FAIL %s: %s\n", what.c_str(), wrong.empty() ? "a listed difference no longer occurs" : wrong.c_str());
        }
    }

    // Every listed rule must be one this run judged.
    void finish() {
        for (const std::span<const Note> notes : {absent, differs}) {
            for (const Note& note : notes) {
                if (!note.rule.empty() && !judged.contains(note.rule)) {
                    ++failures;
                    std::printf("  FAIL %s: the record lists no rule of this name: %s\n", std::string(family).c_str(),
                                std::string(note.rule).c_str());
                }
            }
        }
    }
};

std::string expect(bool ok, const std::string& otherwise) { return ok ? std::string{} : otherwise; }

template <class Action>
bool refuses(Action&& action) {
    try {
        action();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

// ---- requests ------------------------------------------------------------------------------------------------------

constexpr const char* kWeather =
    R"({"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object",)"
    R"("properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}})";
constexpr const char* kOther =
    R"({"type":"function","function":{"name":"other","description":"Another tool.","parameters":{"type":"object","properties":{}}}})";

ChatMessage message(ChatRole role, std::string text) { return {.role = role, .parts = {MessagePart{.text = std::move(text)}}}; }

PromptInput question(std::vector<std::string> tools = {}) {
    PromptInput input;
    input.messages = {message(ChatRole::User, "What is the weather in Paris?")};
    input.options.tool_jsons = std::move(tools);
    return input;
}

ChatMessage calling(const std::string& id) {
    ChatMessage out = message(ChatRole::Assistant, "");
    out.tool_calls  = {{.id = id, .name = "get_weather", .arguments_json = R"({"city":"Paris"})"}};
    return out;
}

ChatMessage result(const std::string& id) {
    ChatMessage out  = message(ChatRole::Tool, "sunny");
    out.tool_call_id = id;
    return out;
}

const Call kParis{"get_weather", {{"city", "\"Paris\""}}};
const Call kRome{"get_weather", {{"city", "\"Rome\""}, {"days", "3"}}};
constexpr const char* kThought = "The user asks about Paris, so the weather tool is the thing to use here.";
constexpr const char* kAnswer  = "I will look the weather up for you right now.";

std::string repeated(std::string_view passage, int times) {
    std::string out;
    for (int i = 0; i < times; ++i) { out += passage; }
    return out;
}

// ---- the rules -----------------------------------------------------------------------------------------------------

template <class F>
struct Rules {
    const typename F::Frontend& f;
    Judge& judge;

    struct Turn {
        std::optional<std::string> thought;
        std::string answer;
        std::vector<Call> calls;
        bool ended = true;
    };

    auto prompt(const PromptInput& input = question()) const { return f.prepare(input); }

    // The session of a fresh request; a request with tools takes free calls unless it says otherwise.
    auto session(const StopPolicy& stop = {}, const OutputOptions& output = {}, const ThinkingControlOptions& thinking = {},
                 const PromptInput& input = question({kWeather}), const std::optional<OutputConstraint>& constraint = {}) const {
        const auto prepared = prompt(input);
        return f.make_output_session(prepared, stop, output, thinking, constraint,
                                     ToolChoice{.constraints = ToolConstraintMode::Automatic});
    }

    // The reply in the family's syntax. A prompt that opened the thinking has it closed whether or not anything was thought.
    Tokens say(const Turn& turn) const {
        Reply r;
        if (turn.thought || prompt().summary().starts_in_reasoning) {
            F::think(r, f);
            r.add(f.tokenize_text(turn.thought.value_or("")));
            F::close(r, f);
        }
        return rest(std::move(r), turn);
    }

    Tokens rest(Reply r, const Turn& turn) const {
        if (!turn.answer.empty()) {
            F::answer(r, f);
            r.add(f.tokenize_text(turn.answer));
        }
        for (const Call& call : turn.calls) { F::call(r, f, call); }
        if (turn.ended) {
            F::seal(r, f);
            r.add({F::end(f)});
        }
        return r.ids;
    }

    // The reply up to the end of its thinking's text, which stays open.
    Tokens open_thought(const std::string& thought) const {
        Reply r;
        F::think(r, f);
        return r.add(f.tokenize_text(thought)).ids;
    }

    // What the model writes after an injected control closed its thinking.
    Tokens after_control() const { return rest(Reply{}, {.answer = kAnswer}); }

    Run run(const Turn& turn, const Drive& how = {}) const {
        auto s = session();
        return drive(s, say(turn), how);
    }

    void stop_policy() const {
        judge("stop/unknown-id", [&] {
            return expect(refuses([&] { (void)session({.token_ids = {100'000'000}}); }), "a stop id outside the vocabulary is taken");
        });
        judge("stop/empty-string", [&] {
            return expect(refuses([&] { (void)session({.strings = {{.text = ""}}}); }), "an empty stop string is taken");
        });
        judge("stop/repeated", [&] {
            const Turn turn{.answer = "one two STOP three"};
            const StopString stop{.text = "STOP"};
            auto once  = session({.token_ids = {F::end(f)}, .strings = {stop}});
            auto twice = session({.token_ids = {F::end(f), F::end(f)}, .strings = {stop, stop}});
            const Run a = drive(once, say(turn)), b = drive(twice, say(turn));
            return expect(a.content == b.content && a.finish == b.finish && a.matched == b.matched && a.finish == FinishReason::StopString,
                          "a repeated stop changes the reply: '" + a.content + "' and '" + b.content + "'");
        });
    }

    void raw_output() const {
        const OutputOptions raw{.raw = true};
        judge("raw/thinking-budget", [&] {
            return expect(refuses([&] { (void)session({}, raw, {.budget = 8}, question()); }), "a budget is taken with raw output");
        });
        judge("raw/loop-guard", [&] {
            // Refused, or it acts.
            Run r;
            const bool refused = refuses([&] {
                auto s = session({}, raw, {.loop = ReasoningLoopAction::Stop}, question());
                r      = drive(s, open_thought(thinking_loop()), {.total = 30000});
            });
            return expect(refused || r.thinking.loop_detected, "the guard is taken with raw output and never fires");
        });
        judge("raw/stop-token", [&] {
            auto ended = session({}, raw, {}, question());
            auto open  = session({}, raw, {}, question());
            const Run a = drive(ended, say({.answer = kAnswer})), b = drive(open, say({.answer = kAnswer, .ended = false}));
            return expect(a.finish == FinishReason::StopToken && a.content == b.content,
                          "the stop token is published unasked: '" + a.content.substr(std::min(a.content.size(), b.content.size())) + "'");
        });
    }

    void preparation_stopped() const {
        const auto stopped_as = [&](const PreparationControl& control, RequestErrorKind kind) {
            for (const bool counting : {false, true}) {
                try {
                    if (counting) {
                        (void)f.count_tokens(question(), control);
                    } else {
                        (void)f.prepare(question(), control);
                    }
                    return std::string(counting ? "count_tokens" : "prepare") + " went on";
                } catch (const RequestError& e) {
                    if (e.kind() != kind) { return std::string("another error kind: ") + e.what(); }
                }
            }
            return std::string{};
        };
        judge("prepare/cancelled", [&] {
            return stopped_as({.cancellation = CancellationView([] { return true; })}, RequestErrorKind::Cancelled);
        });
        judge("prepare/expired", [&] {
            return stopped_as({.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1)}, RequestErrorKind::QueueTimeout);
        });
    }

    // A request cancelled at each stage: its session ends, publishes only what the whole reply would, and no half call.
    void cancelled_reply() const {
        const Turn whole{.thought = kThought, .answer = kAnswer, .calls = {kParis, kRome}};
        Run full;
        judge("cancel/whole-reply", [&] {
            full = run(whole);
            return expect(full.finish == FinishReason::StopToken && full.calls.size() == 2 && !full.content.empty() &&
                              !full.reasoning.empty(),
                          "the reply did not parse: " + std::to_string(full.calls.size()) + " calls, content '" + full.content + "'");
        });
        const auto cut = [&](const std::string& id, std::size_t after, std::size_t calls) {
            judge(id, [&] {
                const Run r = run(whole, {.round = 3, .cancel_after = after});
                if (r.finish != FinishReason::Cancelled || !r.ended_for_good) { return std::string("the session did not end"); }
                if (!full.content.starts_with(r.content) || !full.reasoning.starts_with(r.reasoning)) {
                    return "published what the whole reply does not: '" + r.content + "'";
                }
                std::size_t complete = 0;
                for (const ToolCallDelta& step : r.steps) { complete += step.complete ? 1 : 0; }
                return expect(r.calls.size() <= calls && complete <= calls, // Qwen reads its free calls at the turn's end, which never comes
                              std::to_string(r.calls.size()) + " calls offered where " + std::to_string(calls) + " were whole");
            });
        };
        cut("cancel/before-first-token", 0, 0);
        cut("cancel/in-thinking", open_thought(kThought).size() - 3, 0);
        cut("cancel/in-answer", say({.thought = kThought, .answer = kAnswer, .ended = false}).size() - 2, 0);
        cut("cancel/inside-call", say({.thought = kThought, .answer = kAnswer, .calls = {kParis}, .ended = false}).size() - 6, 0);
        cut("cancel/after-one-call", say({.thought = kThought, .answer = kAnswer, .calls = {kParis, kRome}, .ended = false}).size() - 6,
            1);
        judge("cancel/control-pending", [&] {
            auto s      = session({}, {}, {.budget = 16});
            const Run r = drive(s, open_thought(repeated("one two three four five ", 20)), {.cancel_at_control = true});
            return expect(r.finish == FinishReason::Cancelled && r.ended_for_good && r.calls.empty() && r.thinking.injected_tokens == 0,
                          "a cancelled request keeps its control pending or injects it");
        });
    }

    static std::string thinking_loop() { return repeated("The value must be checked once more before we go on. ", 400); }

    // The same outcome however the reply is cut into rounds, drafts discarded or not.
    std::string same_at_every_cut(const ThinkingControlOptions& thinking, const Tokens& reply, bool loop) const {
        std::optional<Run> first;
        for (const std::uint32_t round : {1U, 3U, 7U, std::numeric_limits<std::uint32_t>::max()}) {
            auto s      = session({}, {}, thinking);
            const Run r = drive(s, reply, {.round = round, .total = 30000, .after_control = after_control()});
            if (loop ? !r.thinking.loop_detected : !r.thinking.applied) { return "nothing fired in rounds of " + std::to_string(round); }
            if (!first) {
                first = r;
            } else if (r.control_at != first->control_at || r.model_tokens != first->model_tokens || r.finish != first->finish ||
                       r.content != first->content || r.reasoning != first->reasoning ||
                       r.thinking.model_thinking_tokens != first->thinking.model_thinking_tokens ||
                       r.thinking.injected_tokens != first->thinking.injected_tokens ||
                       r.thinking.loop_thinking_tokens != first->thinking.loop_thinking_tokens) {
                return "rounds of " + std::to_string(round) + " end elsewhere: after " + std::to_string(r.model_tokens) + " tokens, not " +
                       std::to_string(first->model_tokens);
            }
        }
        return {};
    }

    void round_cuts() const {
        judge("cuts/thinking-budget", [&] {
            return same_at_every_cut({.budget = 40}, open_thought(repeated("one two three four five ", 40)), false);
        });
        // A family without the guard must refuse it, not run it unguarded.
        if (Judge::find(judge.absent, "cuts/loop-guard-stop") != nullptr) {
            judge("cuts/loop-guard-refused", [&] {
                return expect(refuses([&] { (void)session({}, {}, {.loop = ReasoningLoopAction::Stop}); }), "the guard is taken");
            });
        }
        judge("cuts/loop-guard-stop",
              [&] { return same_at_every_cut({.loop = ReasoningLoopAction::Stop}, open_thought(thinking_loop()), true); });
        judge("cuts/loop-guard-conclude",
              [&] { return same_at_every_cut({.loop = ReasoningLoopAction::Conclude}, open_thought(thinking_loop()), true); });
    }

    void history() const {
        const auto prepared_or_refused = [&](std::vector<ChatMessage> messages) {
            PromptInput input = question({kWeather});
            input.messages    = std::move(messages);
            return refuses([&] { (void)f.prepare(input); });
        };
        const ChatMessage ask = message(ChatRole::User, "weather?"), again = message(ChatRole::User, "never mind");
        judge("history/call-without-result", [&] {
            // A client may drop a turn's results: the history is still a conversation (Nano closes the call, Muse leaves it open).
            return expect(!prepared_or_refused({ask, calling("abc123def"), again}), "a call nobody answered is refused");
        });
        judge("history/result-without-call", [&] {
            return expect(prepared_or_refused({ask, result("abc123def"), again}), "a result of no call is accepted");
        });
    }

    // The calls a reply that calls `call` yields, under the request's declarations.
    Run calls_of(const PromptInput& input, const Call& call) const {
        auto s = session({}, {}, {}, input);
        return drive(s, say({.calls = {call}}));
    }

    void declarations() const {
        judge("tools/withdrawn", [&] {
            PromptInput input                  = question({kWeather, kOther});
            input.options.withdrawn_tool_names = {"other"};
            const Run gone = calls_of(input, {"other", {}}), kept = calls_of(input, kParis);
            return expect(gone.calls.empty() && kept.calls.size() == 1, "a withdrawn tool is called, or a kept one is not");
        });
        judge("tools/redefined", [&] {
            PromptInput input                  = question({kWeather, kOther});
            input.options.withdrawn_tool_names = {"other"};
            input.options.deferred_tool_jsons  = {kOther};
            return expect(calls_of(input, {"other", {}}).calls.size() == 1, "a redefined tool is not callable");
        });
        judge("tools/repeated-name", [&] {
            return expect(refuses([&] { (void)f.prepare(question({kWeather, kWeather})); }), "two tools of one name are accepted");
        });
        judge("tools/null-members", [&] {
            const PromptInput input =
                question({R"({"type":"function","function":{"name":"ping","description":null,"parameters":null,"strict":null}})"});
            return expect(calls_of(input, {"ping", {}}).calls.size() == 1, "a tool with null members is not callable");
        });
    }

    void calls() const {
        const PromptInput input = question({kWeather});
        judge("calls/missing-required", [&] {
            const Run r = calls_of(input, {"get_weather", {{"days", "3"}}});
            return expect(r.calls.size() == 1 && r.parse.required_arguments_missing == 1,
                          std::to_string(r.calls.size()) + " calls, " + std::to_string(r.parse.required_arguments_missing) +
                              " counted as missing an argument");
        });
        judge("calls/repeated-key", [&] {
            const Run r = calls_of(input, {"get_weather", {{"city", "\"Paris\""}, {"city", "\"Rome\""}}});
            for (const GeneratedToolCall& call : r.calls) {
                const std::size_t first = call.arguments_json.find("\"city\"");
                if (first != std::string::npos && call.arguments_json.find("\"city\"", first + 1) != std::string::npos) {
                    return "a call goes out with a key twice: " + call.arguments_json;
                }
            }
            return std::string{};
        });
        judge("calls/undeclared-name", [&] {
            const Run r = calls_of(input, {"nobody_declared", {}});
            return expect(r.calls.empty() && r.steps.empty(), "a call to an undeclared tool is offered");
        });
    }

    void prompt_length() const {
        PromptInput input = question({kWeather});
        input.messages    = {message(ChatRole::System, "Be brief."), message(ChatRole::User, "weather?"), calling("abc123def"),
                             result("abc123def"), message(ChatRole::Assistant, "Sunny."), message(ChatRole::User, "And Rome?")};
        const auto prepared = [&] { return f.prepare(input).token_ids().size(); };
        judge("length/count-tokens", [&] {
            const std::size_t length = prepared(), counted = f.count_tokens(input);
            return expect(length == counted, "count_tokens " + std::to_string(counted) + ", prepared " + std::to_string(length));
        });
        judge("length/tokenize-chat", [&] {
            const std::size_t length = prepared(), chat = f.tokenize_chat(input).ids.size();
            return expect(length == chat, "tokenize_chat " + std::to_string(chat) + ", prepared " + std::to_string(length));
        });
    }

    void json_answer() const {
        judge("json/repeating-string", [&] {
            auto s = session({}, {}, {}, question(), OutputConstraint::json_object());
            const Tokens reply =
                say({.thought = "ok", .answer = R"({"a":")" + repeated("again and again ", 1000), .ended = false});
            const Run r = drive(s, reply, {.total = 60000});
            return expect(r.finish == FinishReason::OutputLimit && r.parse.repeated_answer_text && r.model_tokens < reply.size(),
                          "a string that only repeats itself goes on: " + std::to_string(r.model_tokens) + " tokens taken");
        });
    }

    void discarded_round() const {
        const auto same = [](const Run& a, const Run& b) {
            return b.same_after_discard && a.content == b.content && a.reasoning == b.reasoning && a.finish == b.finish &&
                   a.calls.size() == b.calls.size() && a.steps.size() == b.steps.size() && a.control_at == b.control_at &&
                   a.thinking.model_thinking_tokens == b.thinking.model_thinking_tokens && a.parse == b.parse;
        };
        judge("discard/reply", [&] {
            const Turn turn{.thought = kThought, .answer = kAnswer, .calls = {kParis, kRome}};
            return expect(same(run(turn, {.round = 3}), run(turn, {.round = 3, .discard_first = true})),
                          "a discarded round left something behind");
        });
        judge("discard/budget-control", [&] {
            const Tokens reply = open_thought(repeated("one two three four five ", 20));
            auto once = session({}, {}, {.budget = 16}), twice = session({}, {}, {.budget = 16});
            const Run a = drive(once, reply, {.round = 3, .after_control = after_control()});
            const Run b = drive(twice, reply, {.round = 3, .discard_first = true, .after_control = after_control()});
            return expect(a.thinking.applied && same(a, b), "a discarded control left something behind");
        });
    }
};

// Runs every rule on the family; false when its files are not there.
template <class F>
bool contract(const std::filesystem::path& source) {
    const std::string name(F::name);
    try {
        const std::optional<typename F::Frontend> frontend = F::make(source);
        if (!frontend) {
            std::printf("skip %s: its files' variable is not set\n", name.c_str());
            return false;
        }
        std::printf("%s\n", name.c_str());
        Judge judge{F::name, F::absent, F::differs, {}};
        const Rules<F> rules{*frontend, judge};
        rules.stop_policy();
        rules.raw_output();
        rules.preparation_stopped();
        rules.cancelled_reply();
        rules.round_cuts();
        rules.history();
        rules.declarations();
        rules.calls();
        rules.prompt_length();
        rules.json_answer();
        rules.discarded_round();
        judge.finish();
    } catch (const std::exception& e) {
        ++failures;
        std::printf("  FAIL %s: %s\n", name.c_str(), e.what());
    }
    return true;
}

} // namespace
} // namespace infernix::test::frontend_contract

int main() {
    using namespace infernix::test::frontend_contract;
    std::setvbuf(stdout, nullptr, _IONBF, 0); // the check a crash came in is the last one named
    const std::filesystem::path source(INFERNIX_SOURCE_DIR);
    int ran = contract<Qwen>(source);
    ran += contract<Inkling>(source);
    ran += contract<Mistral>(source);
    ran += contract<Muse>(source);
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("%d of 4 frontends held to the contract\n", ran);
    return ran > 0 ? 0 : 77;
}
