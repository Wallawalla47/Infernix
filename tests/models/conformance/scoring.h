#pragma once

// Scoring windows that share a beginning (models/score_beginning.h; Mistral 5 Nano and Muse Glimmer have their own): on the
// reproducible and on the default route
//
//   a window's scores, logits and hidden states have the bits that they have where the window before it shares nothing: with one
//   prompt before several continuations, several questions behind one context, a prompt that ends earlier than the last one, and
//   windows that wait together;
//   the second continuation of a prompt does not compute the prompt again.
//
// Two Engine starts.

#include "models/conformance/family_record.h"
#include "models/qwen4/resident_experts.h"

#include <chrono>
#include <future>
#include <string>
#include <utility>
#include <vector>

namespace infernix::test::conformance {

inline int scoring(const FamilyRecord& family, const char* artifact) {
    int failures = 0;
    for (const bool fast : {false, true}) {
        const std::string route = fast ? "default route: " : "reproducible route: ";
        EngineOptions options   = start_options(family, artifact, 1);
        options.purpose         = EnginePurpose::CausalScoring;
        options.max_context     = 8192;
        options.kv_capacity     = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.context_cache   = {};
        options.context_cache.enabled = false;
        options.prefill_chunk   = EngineOptions{}.prefill_chunk;
        options.fast_paths      = fast;
        options.fast_path_candidates.clear();
        // With offloaded experts nothing is kept on the qwen4 family: the windows are only held to their bits.
        const bool keeps = family.absent_offloaded.empty() || resident_experts(options);
        Engine engine    = start_engine(options);

        const Tokens context = prompt(engine, 6000, 1), questions = prompt(engine, 900, 500), unrelated = prompt(engine, 700, 9000);
        // `shared` tokens of the context, a question of `question` tokens from `salt` on, and a continuation of 40.
        const auto window = [&](std::size_t shared, std::size_t question, std::size_t salt) {
            Tokens out(context.begin(), context.begin() + static_cast<std::ptrdiff_t>(shared));
            const auto from = questions.begin() + static_cast<std::ptrdiff_t>(salt);
            out.insert(out.end(), from, from + static_cast<std::ptrdiff_t>(question + 40));
            return out;
        };
        const auto score = [&](const Tokens& ids) {
            ScoreOptions asked;
            asked.top_k                = 8;
            asked.logits_positions     = {0, 39};
            asked.prompt_hidden_states = true;
            asked.shared_prompt        = true;
            const auto began  = std::chrono::steady_clock::now();
            ScoreResult result = engine.score_tokens(ids, static_cast<std::uint32_t>(ids.size() - 40), asked);
            return std::pair{std::move(result), std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()};
        };
        const auto same = [](const ScoreResult& a, const ScoreResult& b) {
            return a.logprobs == b.logprobs && a.logits == b.logits && a.top_ids == b.top_ids && a.hidden_states == b.hidden_states;
        };
        const auto alone = [&](const Tokens& ids) {
            (void)score(unrelated);
            return score(ids);
        };

        std::vector<Tokens> windows;
        for (std::size_t i = 0; i < 3; ++i) { windows.push_back(window(6000, 0, 50 * i)); }       // one prompt, three continuations
        for (std::size_t i = 0; i < 3; ++i) { windows.push_back(window(5000, 300, 100 * i)); }    // one context, three questions
        windows.push_back(window(3000, 0, 7));                                                   // shorter than what is kept
        windows.push_back(window(6000, 0, 0));
        std::vector<ScoreResult> fresh;
        double whole = 0, rest = 0;
        for (const Tokens& ids : windows) {
            auto [result, seconds] = alone(ids);
            if (fresh.size() == 1) { whole = seconds; }
            fresh.push_back(std::move(result));
        }
        (void)score(unrelated);
        bool equal = true;
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const auto [result, seconds] = score(windows[i]);
            if (i == 1) { rest = seconds; }
            equal = equal && same(result, fresh[i]);
        }
        failures += check(equal, route + "a window behind one with the same beginning scores as it does alone");
        std::printf("        6,040 tokens %.1f ms, with the prompt computed before %.1f ms\n", 1e3 * whole, 1e3 * rest);
        failures += check(!keeps || rest < 0.6 * whole, route + "the prompt's second continuation does not compute it again");

        // The first one runs while the others wait, so each sees the one behind it.
        (void)score(unrelated);
        std::vector<std::future<ScoreResult>> waiting;
        for (const Tokens& ids : windows) {
            waiting.push_back(std::async(std::launch::async, [&score, &ids] { return score(ids).first; }));
        }
        equal = true;
        for (std::size_t i = 0; i < windows.size(); ++i) { equal = same(waiting[i].get(), fresh[i]) && equal; }
        failures += check(equal, route + "windows that wait together score as they do alone");
    }
    return failures;
}

} // namespace infernix::test::conformance
