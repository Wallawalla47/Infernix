// Constrained generation (TokenConstraint) on the real artifact, with and without DFlash2
// speculation, seven drafts a round or automatic lengths (whose rounds verify trees where the configuration
// measured them faster). Every committed token belongs to its step's set, a one-token step forces its
// token, a stop token among the permitted tokens ends the run, an unconstrained request sharing
// the rounds generates what it generates alone, and each step's reported distribution matches the
// CausalScoring oracle (score_tokens over prompt + output with the step's tokens as candidates).
// A request the Program refuses to plan on the worker fails alone, and the Engine serves on.
// With n-gram trees on, a constrained request verifies its copies as chains only (a tree's side column is no step).
// A used-up thinking budget writes the Engine's --thinking-budget-message.
// Requires INFERNIX_TEST_ARTIFACT (an artifact with a DFlash2 drafter).

#include "real_family.h"
#include "real_test_artifact.h"
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "text/grammar.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kMaxContext = 2048;
// BF16 logits from two routes over the same weights; restricted probabilities are compared.
constexpr double kProbabilityTolerance = 0.03;
constexpr const char* kBudgetMessage   = " Time is up, so I will answer now with what I have.";

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::vector<infernix::TokenId> single(infernix::Engine& engine, const std::string& text) {
    const std::vector<infernix::TokenId> ids = engine.tokenize_text(text);
    if (ids.size() != 1) { throw std::runtime_error("fixture text is not one token: " + text); }
    return ids;
}

infernix::RequestOptions constrained(infernix::TokenConstraint constraint, float temperature,
                                   std::uint64_t seed) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens =
        static_cast<std::uint32_t>(constraint.steps.size());
    options.execution.sampling.temperature = temperature;
    options.execution.sampling.seed        = seed;
    options.execution.constraint           = std::move(constraint);
    options.stop.include_model_defaults    = false;
    return options;
}

infernix::EngineOptions engine_options(const char* artifact, infernix::SpeculativeBackend backend, bool automatic) {
    infernix::EngineOptions options;
    options.artifact_path   = artifact;
    options.context_cache.host_capacity_bytes = infernix::test::kTestHostTierBytes;
    options.max_context     = kMaxContext;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.kv_cache        = infernix::KvCacheStorage::BFloat16;
    options.max_concurrency = 2;
    options.thinking_budget_message = kBudgetMessage;
    // /v1/decide runs on infernix-serve's default cache, whose capacity may exceed the lanes' sum.
    options.speculative.backend = backend;
    if (automatic) {
        options.speculative.draft_tokens_auto = true;
    } else if (backend == infernix::SpeculativeBackend::DFlash2) {
        options.speculative.draft_tokens = 7;
    }
    return options;
}

std::vector<infernix::TokenId> prompt_tokens(infernix::Engine& engine) {
    return engine.tokenize_text(
        "The warehouse shipped 4417 parcels on Monday, 3920 on Tuesday and 5102 on Wednesday. "
        "Answer as JSON. The number of parcels shipped on Tuesday was {\"value\":");
}

struct Run {
    std::vector<infernix::TokenId> prompt;
    infernix::TokenConstraint constraint;
    infernix::GenerationResult result;
};

void check_run(const std::string& label, const Run& run) {
    const auto& tokens = run.result.generated_token_ids;
    check(!tokens.empty() && tokens.size() <= run.constraint.steps.size(),
          label + ": the run is empty or longer than its schedule");
    check(run.result.constrained_draws.size() == tokens.size(),
          label + ": one draw per generated token");
    for (std::size_t i = 0; i < tokens.size() && i < run.result.constrained_draws.size(); ++i) {
        const auto& step = run.constraint.steps[i];
        const auto& draw = run.result.constrained_draws[i];
        check(std::find(step.begin(), step.end(), tokens[i]) != step.end(),
              label + ": step " + std::to_string(i) + " committed a token it does not permit");
        check(draw.token == tokens[i] && draw.probabilities.size() == step.size(),
              label + ": draw " + std::to_string(i) + " does not describe its token and step");
        double sum = 0.0;
        for (const float p : draw.probabilities) { sum += p; }
        check(std::fabs(sum - 1.0) < 1e-3 && draw.mass >= 0.0F && draw.mass <= 1.0F,
              label + ": draw " + std::to_string(i) + " is not a distribution");
    }
}

} // namespace

INFERNIX_REAL_TEST(constraint) {
    const char* artifact = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: INFERNIX_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        std::vector<Run> greedy_runs;
        for (const auto& [backend, automatic, name] :
             {std::tuple{infernix::SpeculativeBackend::None, false, std::string("plain")},
              std::tuple{infernix::SpeculativeBackend::DFlash2, false, std::string("dflash2")},
              std::tuple{infernix::SpeculativeBackend::DFlash2, true, std::string("dflash2, automatic lengths")}}) {
            infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, backend, automatic));
            std::vector<infernix::TokenId> digits;
            for (char c = '0'; c <= '9'; ++c) { digits.push_back(single(engine, std::string(1, c)).front()); }
            const infernix::TokenId brace = single(engine, "}").front();
            const std::vector<infernix::TokenId> prompt = prompt_tokens(engine);

            // Four digit steps, then a forced brace.
            infernix::TokenConstraint field;
            field.steps.assign(4, digits);
            field.steps.push_back({brace});
            Run greedy{prompt, field,
                       engine.generate(engine.prepare_tokens(prompt), constrained(field, 0.0F, 1))};
            check_run(name + " greedy", greedy);
            check(greedy.result.generated_token_ids.size() == 5 &&
                      greedy.result.generated_token_ids.back() == brace,
                  name + ": the forced brace closes the field");
            for (std::size_t i = 0; i + 1 < greedy.result.constrained_draws.size(); ++i) {
                const auto& draw = greedy.result.constrained_draws[i];
                const auto best =
                    std::max_element(draw.probabilities.begin(), draw.probabilities.end()) -
                    draw.probabilities.begin();
                check(digits[static_cast<std::size_t>(best)] == draw.token,
                      name + ": greedy step " + std::to_string(i) +
                          " did not take its most probable permitted token");
            }
            greedy_runs.push_back(greedy);

            if (backend == infernix::SpeculativeBackend::None) {
                // A request the Program refuses to plan on the worker (capture_logits beside CUDA
                // Graphs, which this Engine uses) fails alone, and the Engine serves on.
                infernix::TokenConstraint capture = field;
                capture.capture_logits            = true;
                std::string refusal;
                try {
                    (void)engine.generate(engine.prepare_tokens(prompt), constrained(capture, 0.0F, 1));
                } catch (const std::invalid_argument& error) { refusal = error.what(); }
                check(refusal.find("capture_logits") != std::string::npos,
                      "a capture_logits request beside CUDA Graphs was not refused alone: '" + refusal + "'");
                Run after{prompt, field,
                          engine.generate(engine.prepare_tokens(prompt), constrained(field, 0.0F, 1))};
                check_run(name + " after a refused plan", after);
                check(after.result.generated_token_ids.size() == 5,
                      "the Engine did not serve on after refusing a request's plan");

                infernix::PromptInput question;
                infernix::ChatMessage user;
                user.role = infernix::ChatRole::User;
                user.parts.push_back(infernix::MessagePart{
                    .kind = infernix::MessagePartKind::Text, .text = "Plan a three-day trip to Rome.", .media = {}});
                question.messages.push_back(std::move(user));
                question.options.enable_thinking = true;
                constexpr std::uint32_t kBudget = 9;
                infernix::RequestOptions budgeted;
                budgeted.execution.requested_output_tokens = 96;
                budgeted.execution.sampling.temperature    = 0.0F;
                budgeted.execution.thinking.budget         = kBudget;
                const infernix::GenerationResult thought = engine.generate(engine.prepare(std::move(question)), budgeted);
                // The close joins the message's last token in no Qwen tokenizer: a line break or a special token follows it.
                const std::vector<infernix::TokenId> message = engine.tokenize_text(kBudgetMessage);
                const auto& written = thought.generated_token_ids;
                check(thought.thinking.applied && written.size() >= kBudget + message.size() &&
                          std::equal(message.begin(), message.end(), written.begin() + kBudget),
                      "a used-up thinking budget did not write the Engine's message");
            }

            if (backend == infernix::SpeculativeBackend::None) {
                // IC-D269: a request alone in the Engine whose grammar compiles for long keeps nobody waiting. One that arrives
                // meanwhile is served, a cancel takes effect, and the first request is answered once its grammar is there.
                using Clock      = std::chrono::steady_clock;
                const auto since = [](Clock::time_point at) { return std::chrono::duration<double>(Clock::now() - at).count(); };
                const auto slow  = [&](const char* property) {
                    infernix::RequestOptions options;
                    options.constraint = infernix::OutputConstraint::json_schema(
                        std::string(R"({"type":"object","properties":{")") + property + R"(":{"type":"integer"}},"required":[")" + property +
                        R"("],"additionalProperties":false})");
                    options.execution.requested_output_tokens = 32;
                    options.execution.sampling.temperature    = 0.0F;
                    infernix::testing::delay_next_grammar_compile(3000);
                    return engine.submit(engine.prepare_tokens(prompt), options);
                };
                const auto started              = Clock::now();
                infernix::GenerationHandle held = slow("parcels");
                std::this_thread::sleep_for(std::chrono::milliseconds(200)); // its prompt would be running by now
                infernix::RequestOptions plain;
                plain.execution.requested_output_tokens = 4;
                plain.execution.sampling.temperature    = 0.0F;
                plain.stop.include_model_defaults       = false;
                const infernix::GenerationResult passed = engine.generate(engine.prepare_tokens(prompt), plain);
                check(passed.generated_token_ids.size() == 4 && since(started) < 2.0,
                      "a request beside one whose grammar compiles waited " + std::to_string(since(started)) + " s");
                const infernix::GenerationResult answered = held.wait();
                check(!answered.generated_token_ids.empty() && since(started) >= 2.9, "the request whose grammar compiled was not answered after it");

                const auto cancelled_at          = Clock::now();
                infernix::GenerationHandle ended = slow("boxes");
                const infernix::GenerationResult cancelled =
                    ended.wait(nullptr, infernix::CancellationView([&] { return since(cancelled_at) > 0.2; }));
                check(cancelled.finish_reason == infernix::FinishReason::Cancelled && since(cancelled_at) < 2.0,
                      "a cancel waited for the grammar: " + std::to_string(since(cancelled_at)) + " s");
            }

            for (std::uint64_t seed = 1; seed <= 3; ++seed) {
                Run sampled{prompt, field,
                            engine.generate(engine.prepare_tokens(prompt),
                                            constrained(field, 1.0F, seed))};
                check_run(name + " sampled seed " + std::to_string(seed), sampled);
            }

            // A schedule past the drafter's block whose neighbouring steps permit different tokens: a list of digits.
            const infernix::TokenId comma = single(engine, ",").front();
            infernix::TokenConstraint list;
            for (int i = 0; i < 24; ++i) { list.steps.push_back(i % 2 == 0 ? digits : std::vector<infernix::TokenId>{comma}); }
            const std::vector<infernix::TokenId> counting =
                engine.tokenize_text("Count from one to nine, digits separated by commas without spaces: 1,2,3,4,5,6,7,8,9,1,2,3,");
            for (const float temperature : {0.0F, 1.0F}) {
                Run long_run{counting, list, engine.generate(engine.prepare_tokens(counting), constrained(list, temperature, 5))};
                check_run(name + " a list at temperature " + std::to_string(temperature), long_run);
                check(long_run.result.generated_token_ids.size() == list.steps.size(), name + ": the list is not whole");
            }

            // A stop token among the permitted tokens ends the run where it is drawn.
            std::vector<infernix::TokenId> closing = digits;
            closing.push_back(brace);
            infernix::TokenConstraint open;
            open.steps.assign(8, closing);
            infernix::RequestOptions stop = constrained(open, 0.0F, 1);
            stop.stop.token_ids         = {brace};
            const infernix::GenerationResult stopped =
                engine.generate(engine.prepare_tokens(prompt), std::move(stop));
            check(stopped.finish_reason == infernix::FinishReason::StopToken &&
                      !stopped.generated_token_ids.empty() &&
                      stopped.generated_token_ids.back() == brace &&
                      stopped.constrained_draws.size() == stopped.generated_token_ids.size(),
                  name + ": a permitted stop token ends the run and keeps its draw");

            // An unconstrained request sharing the rounds is unaffected by its neighbour's masks.
            infernix::RequestOptions free;
            free.execution.requested_output_tokens = 24;
            free.execution.sampling.temperature    = 0.0F;
            free.stop.include_model_defaults       = false;
            // (Batched rounds may round differently from solo ones, so the checks are about the
            // masks: the neighbour keeps writing non-digits, the constrained run keeps its steps.)
            const std::vector<infernix::TokenId> other =
                engine.tokenize_text("List the first ten prime numbers separated by commas:");
            infernix::GenerationHandle masked =
                engine.submit(engine.prepare_tokens(prompt), constrained(field, 0.0F, 1));
            infernix::GenerationHandle beside = engine.submit(engine.prepare_tokens(other), free);
            Run masked_run{prompt, field, masked.wait()};
            const infernix::GenerationResult beside_result = beside.wait();
            check_run(name + " beside a neighbour", masked_run);
            check(std::any_of(beside_result.generated_token_ids.begin(),
                              beside_result.generated_token_ids.end(),
                              [&](infernix::TokenId id) {
                                  return std::find(digits.begin(), digits.end(), id) ==
                                         digits.end();
                              }) &&
                      beside_result.constrained_draws.empty(),
                  name + ": an unconstrained neighbour was constrained");
        }

        // Two lists that part after a common beginning, three numbers into the reply (its first token alone would settle which list it
        // copies), so that an unconstrained copy of them verifies a tree. The schedule's
        // neighbouring steps permit different tokens; its two lengths put a tree's side columns at either parity.
        {
            infernix::EngineOptions trees = engine_options(artifact, infernix::SpeculativeBackend::DFlash2, false);
            trees.speculative.ngram_draft_tokens = 31;
            trees.speculative.ngram_tree_nodes   = 32;
            infernix::Engine engine = infernix::test::start_engine(trees);
            std::vector<infernix::TokenId> digits;
            for (char c = '0'; c <= '9'; ++c) { digits.push_back(single(engine, std::string(1, c)).front()); }
            const infernix::TokenId comma = single(engine, ",").front();
            const std::string opening = "3,1,4,1,5,9,2,6,5,", shared = opening + "3,5,8,";
            const std::string first  = shared + "9,7,9,3,2,3,8,4,6,2,6,4,3,3,8,3,2,7,9,5";
            const std::string second = shared + "0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9";
            std::uint64_t free_trees = 0;
            for (const bool swapped : {false, true}) {
                const std::vector<infernix::TokenId> prompt = engine.tokenize_text(
                    "List A: " + (swapped ? second : first) + "\nList B: " + (swapped ? first : second) + "\nList A again: " + opening);
                infernix::RequestOptions free;
                free.execution.requested_output_tokens = 24;
                free.execution.sampling.temperature    = 0.0F;
                free.stop.include_model_defaults       = false;
                const infernix::GenerationResult unconstrained = engine.generate(engine.prepare_tokens(prompt), free);
                free_trees += unconstrained.speculative.ngram_tree_rounds;
                for (const std::size_t length : {23U, 24U}) {
                    const std::string label = "n-gram trees, order " + std::to_string(swapped) + ", " + std::to_string(length) + " steps";
                    infernix::TokenConstraint list;
                    for (std::size_t i = 0; i < length; ++i) {
                        list.steps.push_back(i % 2 == 0 ? digits : std::vector<infernix::TokenId>{comma});
                    }
                    Run run{prompt, list, engine.generate(engine.prepare_tokens(prompt), constrained(list, 0.0F, 1))};
                    check_run(label, run);
                    check(run.result.generated_token_ids.size() == length, label + ": the list is not whole");
                    check(run.result.speculative.ngram_accepted_tokens > 0, label + ": the constrained request accepted no copy");
                    check(run.result.speculative.ngram_tree_rounds == 0, label + ": a constrained request verified a tree");
                }
            }
            check(free_trees > 0, "the lists gave an unconstrained request no n-gram tree, so the check above says nothing");
        }

        // The oracle: CausalScoring scores each output position with the step's tokens.
        infernix::EngineOptions scoring;
        scoring.artifact_path = artifact;
        scoring.purpose       = infernix::EnginePurpose::CausalScoring;
        scoring.max_context   = kMaxContext;
        scoring.kv_cache      = infernix::KvCacheStorage::BFloat16;
        infernix::Engine oracle = infernix::test::start_engine(scoring);
        double worst = 0.0;
        for (const Run& run : greedy_runs) {
            std::vector<infernix::TokenId> tokens = run.prompt;
            const auto digit_steps              = run.result.generated_token_ids.size() - 1;
            tokens.insert(tokens.end(), run.result.generated_token_ids.begin(),
                          run.result.generated_token_ids.begin() +
                              static_cast<std::ptrdiff_t>(digit_steps));
            infernix::ScoreOptions options{.candidates_per_position = 10};
            for (std::size_t i = 0; i < digit_steps; ++i) {
                options.candidates.insert(options.candidates.end(), run.constraint.steps[i].begin(),
                                          run.constraint.steps[i].end());
            }
            const infernix::ScoreResult expected = oracle.score_tokens(
                tokens, static_cast<std::uint32_t>(run.prompt.size()), std::move(options));
            for (std::size_t i = 0; i < digit_steps; ++i) {
                double total = 0.0;
                for (std::size_t c = 0; c < 10; ++c) {
                    total += std::exp(static_cast<double>(expected.candidate_logprobs[i * 10 + c]));
                }
                for (std::size_t c = 0; c < 10; ++c) {
                    const double restricted =
                        std::exp(static_cast<double>(expected.candidate_logprobs[i * 10 + c])) /
                        total;
                    worst = std::max(worst,
                                     std::fabs(restricted - static_cast<double>(
                                                                run.result.constrained_draws[i]
                                                                    .probabilities[c])));
                }
            }
        }
        std::cout << "constraint draws vs CausalScoring: worst |d p| = " << worst << '\n';
        check(worst <= kProbabilityTolerance, "the reported distributions disagree with the oracle");
    } catch (const std::exception& error) {
        std::cerr << "constraint real test failed: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "OK constraint_real\n";
    return 0;
}
