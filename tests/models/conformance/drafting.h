#pragma once

// Drafting's edge cases, on the reproducible route at one lane, where a request's tokens are the same with and without a
// drafter. The family's drafter is on for each:
//
//   drafting   no top-k; a presence penalty; one token left at every step (a one-token constraint); a grammar of one
//              literal; output budgets that end inside a round. Greedy, each equals plain decoding; drawn with a fixed
//              seed, each runs without an error.

#include "models/conformance/family_record.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace infernix::test::conformance {

inline int drafting(const FamilyRecord& family, const char* artifact) {
    struct Case {
        std::string name;
        Tokens ids; // empty: `chat`
        RequestOptions options;
        bool must_draft = false; // long and free enough that a drafter left out would show
    };
    const std::string literal = "The answer is forty-two.";
    PromptInput chat;
    chat.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Say something about the sea."}}});
    if (family.always_reasons) {
        chat.options.reasoning_effort = ReasoningEffort::Low;
    } else {
        chat.options.enable_thinking = false;
    }

    std::vector<Case> cases;
    std::vector<Tokens> plain;
    std::vector<std::string> plain_content;
    Tokens forced;
    int failures = 0;
    const auto run = [&](Engine& engine, const Case& c, const RequestOptions& options) {
        return engine.generate(c.ids.empty() ? engine.prepare(chat) : engine.prepare_tokens(c.ids), options);
    };
    {
        Engine engine    = start_engine(start_options(family, artifact, 1));
        const Tokens ids = prompt(engine, 400, 60000); // numbered sentences go on predictably, so drafts are accepted
        forced           = engine.tokenize_text(" zebra quartz seven lamp violin orange eleven cloud anchor violet");

        cases.push_back({"an ordinary request", ids, greedy(64, false), true});
        cases.push_back({"no top-k", ids, greedy(64, false), true});
        cases.back().options.execution.sampling.top_k = 0;
        cases.push_back({"a presence penalty", ids, greedy(64, false), !family.penalties_plain});
        cases.back().options.execution.sampling.presence_penalty = 0.5F;
        cases.push_back({"one token left at every step", ids, greedy(static_cast<std::uint32_t>(forced.size()), false)});
        for (const TokenId token : forced) { cases.back().options.execution.constraint.steps.push_back({token}); }
        cases.push_back({"a grammar of one literal", {}, greedy(96, false)});
        cases.back().options.constraint                   = OutputConstraint::grammar("root ::= \"" + literal + "\"");
        cases.back().options.stop.include_model_defaults = true;
        if (family.always_reasons) { cases.back().options.execution.thinking.budget = 4; }
        for (const std::uint32_t outputs : {1U, 2U, 3U, 5U, 9U}) {
            cases.push_back({"an output budget of " + std::to_string(outputs), ids, greedy(outputs, false)});
        }

        for (const Case& c : cases) {
            const GenerationResult result = run(engine, c, c.options);
            plain.push_back(result.generated_token_ids);
            plain_content.push_back(result.content);
        }
    }

    Engine engine = start_engine(drafted_options(family, artifact, 1));
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        std::printf("== %s\n", c.name.c_str());
        try {
            const GenerationResult result = run(engine, c, c.options);
            const std::uint64_t rounds    = result.speculative.rounds;
            failures += check(!plain[i].empty() && result.generated_token_ids == plain[i],
                              "greedy equals plain decoding (" + std::to_string(result.generated_token_ids.size()) + " tokens, " +
                                  std::to_string(rounds) + " drafted rounds)");
            if (c.must_draft) { failures += check(rounds != 0, "the drafter ran"); }
            if (family.penalties_plain && c.options.execution.sampling.presence_penalty.value_or(0.0F) != 0.0F) { failures += check(rounds == 0, "a penalty decodes plainly"); }
            if (!c.options.execution.constraint.empty()) { failures += check(result.generated_token_ids == forced, "the forced tokens"); }
            if (c.options.constraint) {
                failures += check(result.content == literal && plain_content[i] == literal, "the literal (" + result.content + ")");
            }

            RequestOptions drawn                     = c.options;
            drawn.execution.sampling.temperature     = 1.0F;
            drawn.execution.sampling.top_p           = 1.0F;
            drawn.execution.sampling.min_p           = 0.0F;
            drawn.execution.sampling.seed            = 20261227;
            const GenerationResult sampled = run(engine, c, drawn);
            failures += check(!sampled.generated_token_ids.empty(),
                              "drawn with a seed, it ends without an error (" + std::to_string(sampled.generated_token_ids.size()) + " tokens)");
        } catch (const std::exception& error) { failures += check(false, error.what()); }
    }
    return failures;
}

} // namespace infernix::test::conformance
