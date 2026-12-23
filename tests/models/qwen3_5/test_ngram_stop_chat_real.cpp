#include "real_family.h"
#include "real_test_artifact.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
// A digit ends a tokenizer word, so extending this prefix cannot merge its final token. A finishing
// request publishes its decode-computed endpoint only kMinimumTapSeparation (64) or more tokens past its
// deepest snapshot (runtime/prefix_cache/tap_planner.h), and the prompt's last one lies before this
// prefix: the prefix holds whole functions so that a stop a few tokens into the reply lies past that.
// (The model ends its reply after about one more function, so the stops cannot come later.)
const std::string kAssistantPrefix = "def transform_0(value):\n    offset = 17\n    return value * 2 + offset\n\n"
                                     "def transform_1(value):\n    offset = 18\n    return value * 3 + offset\n\n"
                                     "def transform_2(value):\n    offset = 19\n    return value * 4 + offset\n\n"
                                     "def transform_3(value):\n    offset = 20";
constexpr unsigned kMinimumTapSeparation = 64;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

infernix::RequestOptions request(unsigned count, bool reuse) {
    infernix::RequestOptions result;
    result.execution.requested_output_tokens    = count;
    result.execution.allow_prefix_reuse         = reuse;
    result.execution.sampling.temperature       = 0.0f;
    result.execution.sampling.presence_penalty  = 0.0f;
    result.execution.sampling.frequency_penalty = 0.0f;
    // Continue the complete committed prefix, including the caller's stop token.
    result.stop.publish_stop_token = true;
    return result;
}

infernix::PromptInput prompt(const std::string& source,
                           const std::optional<std::string>& continuation = std::nullopt) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back(infernix::MessagePart{
        .kind = infernix::MessagePartKind::Text,
        .text = "Repeat the following Python file exactly. Output only the file, with no "
                "explanation or Markdown fences. Preserve every space and newline.\n\n" +
                source,
        .media = {}});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking   = false;
    input.options.preserve_thinking = true;
    infernix::ChatMessage assistant;
    assistant.role = infernix::ChatRole::Assistant;
    assistant.parts.push_back(
        infernix::MessagePart{.kind  = infernix::MessagePartKind::Text,
                            .text  = kAssistantPrefix + continuation.value_or(""),
                            .media = {}});
    input.messages.push_back(std::move(assistant));
    input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
    return input;
}
} // namespace

INFERNIX_REAL_TEST(ngram_stop_chat) {
    const char* artifact = infernix::test::real_test_artifact(infernix::test::kDenseArtifactVariable);
    if (artifact == nullptr) { return 77; }
    try {
        const std::string backend         = argc > 1 ? argv[1] : "mtp";
        const std::string_view width_text = argc > 2 ? argv[2] : "15";
        unsigned ngram                    = 0;
        const auto parsed =
            std::from_chars(width_text.data(), width_text.data() + width_text.size(), ngram);
        require(parsed.ec == std::errc{} && parsed.ptr == width_text.data() + width_text.size() &&
                    ngram <= 63,
                "ngram width must be an integer in 0..63");
        bool strict_fresh = false, graphs = true;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--strict-fresh" && !strict_fresh) {
                strict_fresh = true;
            } else if (option == "--no-cuda-graph" && graphs) {
                graphs = false;
            } else {
                throw std::invalid_argument("invalid or duplicate test option");
            }
        }
        infernix::EngineOptions options;
        options.artifact_path   = artifact;
        options.max_context     = 4096;
        options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(4096);
        options.max_concurrency = 1;
        options.prefill_chunk   = 1024;
        options.enable_vision   = false;
        options.use_cuda_graph  = graphs;
        options.kv_cache        = infernix::KvCacheStorage::Nvfp4Group16;
        if (backend == "mtp") {
            options.speculative.backend = infernix::SpeculativeBackend::Mtp;
        } else if (backend == "dflash") {
            options.speculative.backend = infernix::SpeculativeBackend::DFlash;
        } else if (backend == "dflash2") {
            options.speculative.backend = infernix::SpeculativeBackend::DFlash2;
        } else {
            throw std::invalid_argument("unsupported backend");
        }
        options.speculative.draft_tokens                        = 5;
        options.speculative.ngram_draft_tokens                  = ngram;
        options.speculative.proposal_head                       = infernix::ProposalHead::Optimized;
        options.context_cache.hybrid.device_snapshot_slots                = 1;
        options.context_cache.host_capacity_bytes = 1ULL << 30;
        infernix::Engine engine = infernix::test::start_engine(options);
        std::string source;
        for (unsigned i = 0; i < 20; ++i) {
            source += "def transform_" + std::to_string(i) +
                      "(value):\n    offset = " + std::to_string(i + 17) + "\n    return value * " +
                      std::to_string(i + 2) + " + offset\n\n";
        }
        auto prepared              = engine.prepare(prompt(source));
        const auto prompt_tokens   = prepared.summary().prompt_tokens;
        const auto reference       = engine.generate(std::move(prepared), request(256, true));
        const auto reference_text  = kAssistantPrefix + reference.content;
        const auto reference_count = reference.generated_token_ids.size();
        const bool reference_budget =
            reference_count > 16 && reference_count <= 256 &&
            ((reference.finish_reason == infernix::FinishReason::OutputLimit &&
              reference_count == 256) ||
             reference.finish_reason == infernix::FinishReason::StopToken);
        if (!reference_budget || !source.starts_with(reference_text)) {
            const auto mismatch = std::mismatch(reference_text.begin(), reference_text.end(),
                                                source.begin(), source.end());
            const auto position = static_cast<std::size_t>(mismatch.first - reference_text.begin());
            std::cerr << "reference diagnostic backend=" << backend << " ngram=" << ngram
                      << " graphs=" << graphs << " tokens=" << reference.generated_token_ids.size()
                      << " finish=" << static_cast<int>(reference.finish_reason)
                      << " source_prefix=" << source.starts_with(reference_text)
                      << " first_difference=" << position
                      << " expected=" << std::quoted(source.substr(position, 96))
                      << " actual=" << std::quoted(reference_text.substr(position, 96))
                      << " content=" << std::quoted(reference.content) << std::endl;
        }
        // Natural stops can leave a shorter reference. The case-count assertion below
        // still requires four distinct, verified partial stops and continuations.
        require(reference_budget, "reference is too short or has an invalid finish/output budget");
        require(source.starts_with(reference_text), "reference is not an exact source prefix");
        const auto selection_end = std::min<std::size_t>(96, reference_count - 1);
        std::cout << "reference tokens=" << reference_count
                  << " finish=" << static_cast<int>(reference.finish_reason)
                  << " stop_selection_end=" << selection_end << " exact=1"
                  << " content=" << std::quoted(reference.content) << std::endl;
        require(ngram == 0 || reference.speculative.ngram_accepted_tokens > 0,
                "reference did not exercise ngram");
        std::size_t first_stop = 1;
        for (const unsigned budget : {1U, 2U}) {
            const auto tail =
                engine.generate(engine.prepare(prompt(source)), request(budget, true));
            // A one-token continuation resumes at the prompt's deepest snapshot.
            if (budget == 1U) {
                std::cout << "prompt snapshot at " << tail.reused_prompt_tokens << " of " << prompt_tokens
                          << " prompt tokens" << std::endl;
                // The first stop whose endpoint is published: far enough past that snapshot.
                const std::size_t published = tail.reused_prompt_tokens + kMinimumTapSeparation;
                if (published > prompt_tokens + first_stop) { first_stop = published - prompt_tokens; }
                require(first_stop <= 16,
                        "the prompt's last snapshot lies too close to its end for a stop's endpoint to publish");
            }
            require(tail.generated_token_ids.size() == budget &&
                        source.starts_with(kAssistantPrefix + tail.content),
                    "anchor-only tail changed the output budget or source prefix");
            require(tail.speculative.ngram_rounds == 0 &&
                        tail.speculative.ngram_drafted_tokens == 0,
                    "ngram ran when no draft fit the remaining output budget");
        }
        unsigned cases = 0, partial_cases = 0, fresh_differences = 0;
        std::uint64_t accepted = 0;
        for (std::size_t i = first_stop; i < selection_end && cases < 12; ++i) {
            const auto token = reference.generated_token_ids[i];
            if (std::find(reference.generated_token_ids.begin(),
                          reference.generated_token_ids.begin() + i,
                          token) != reference.generated_token_ids.begin() + i) {
                continue;
            }
            auto stop = request(256, true);
            stop.stop.token_ids.push_back(token);
            const auto stopped = engine.generate(engine.prepare(prompt(source)), stop);
            require(stopped.finish_reason == infernix::FinishReason::StopToken &&
                        stopped.generated_token_ids.size() == i + 1 &&
                        std::equal(stopped.generated_token_ids.begin(),
                                   stopped.generated_token_ids.end(),
                                   reference.generated_token_ids.begin()) &&
                        source.starts_with(kAssistantPrefix + stopped.content),
                    "stopped answer differs from exact reference prefix");
            const auto tail     = [&] { return engine.prepare(prompt(source, stopped.content)); };
            const auto reused   = engine.generate(tail(), request(16, true));
            const auto fresh    = engine.generate(tail(), request(16, false));
            const auto repeated = engine.generate(engine.prepare(prompt(source)), stop);
            const auto reused_again = engine.generate(tail(), request(16, true));
            require(repeated.generated_token_ids == stopped.generated_token_ids &&
                        repeated.content == stopped.content,
                    "repeated stop changed output");
            const auto limited =
                engine.generate(engine.prepare(prompt(source)), request(i + 1, true));
            require(limited.generated_token_ids == stopped.generated_token_ids &&
                        limited.content == stopped.content,
                    "output-limit and token-stop prefixes differ");
            const auto limited_tail = engine.generate(tail(), request(16, true));
            const auto equal        = [](const auto& a, const auto& b) {
                return a.generated_token_ids == b.generated_token_ids && a.content == b.content &&
                       a.finish_reason == b.finish_reason;
            };
            require(equal(reused, reused_again), "repeated retained continuation changed output");
            if (!equal(reused, limited_tail)) {
                std::cerr << "stop/limit diagnostic index=" << i
                          << " stopped=" << std::quoted(stopped.content)
                          << " reused_count=" << reused.generated_token_ids.size()
                          << " reused_finish=" << static_cast<int>(reused.finish_reason)
                          << " limited_count=" << limited_tail.generated_token_ids.size()
                          << " limited_finish=" << static_cast<int>(limited_tail.finish_reason)
                          << " reused=" << std::quoted(reused.content)
                          << " limited=" << std::quoted(limited_tail.content) << std::endl;
            }
            require(equal(reused, limited_tail),
                    "token-stop and output-limit continuations differ");
            fresh_differences += !equal(reused, fresh);
            std::cout << "continuation counts index=" << i
                      << " reused=" << reused.generated_token_ids.size()
                      << " fresh=" << fresh.generated_token_ids.size()
                      << " repeated=" << reused_again.generated_token_ids.size()
                      << " limited=" << limited_tail.generated_token_ids.size() << std::endl;
            for (const auto* result : {&reused, &fresh, &reused_again, &limited_tail}) {
                if (!source.starts_with(kAssistantPrefix + stopped.content + result->content)) {
                    std::cerr << "source mismatch index=" << i
                              << " stopped=" << std::quoted(stopped.content)
                              << " continuation=" << std::quoted(result->content)
                              << " reused=" << result->reused_prompt_tokens << std::endl;
                }
                const auto count = result->generated_token_ids.size();
                require(count > 0 && count <= 16 &&
                            ((result->finish_reason == infernix::FinishReason::OutputLimit &&
                              count == 16) ||
                             result->finish_reason == infernix::FinishReason::StopToken),
                        "continuation violated its output budget or finish contract");
                require(source.starts_with(kAssistantPrefix + stopped.content + result->content),
                        "continuation is not an exact source prefix");
                accepted += result->speculative.ngram_accepted_tokens;
            }
            std::cout << "cache diagnostic index=" << i << " prompt=" << prompt_tokens
                      << " stopped=" << stopped.generated_token_ids.size()
                      << " follow_prompt=" << tail().summary().prompt_tokens
                      << " reused=" << reused.reused_prompt_tokens
                      << " repeated=" << reused_again.reused_prompt_tokens
                      << " limited=" << limited_tail.reused_prompt_tokens << std::endl;
            require(fresh.reused_prompt_tokens == 0 &&
                        reused.reused_prompt_tokens + 2 >= prompt_tokens + i + 1 &&
                        reused_again.reused_prompt_tokens + 2 >= prompt_tokens + i + 1 &&
                        limited_tail.reused_prompt_tokens + 2 >= prompt_tokens + i + 1,
                    "stop continuation did not reuse its generated prefix");
            const auto licensed = 1 + stopped.speculative.rounds +
                                  stopped.speculative.accepted_tokens +
                                  stopped.speculative.fallback_steps;
            partial_cases += stopped.generated_token_ids.size() < licensed;
            std::cout << "stop index=" << i
                      << " partial=" << (stopped.generated_token_ids.size() < licensed)
                      << " reused=" << reused.reused_prompt_tokens << " exact=1" << std::endl;
            ++cases;
        }
        require(cases >= 4 && partial_cases > 0, "insufficient partial-stop cases");
        require(ngram == 0 || accepted > 0, "continuations never accepted ngram drafts");
        std::cout << "canonical stop controls passed cases=" << cases
                  << " partial=" << partial_cases << " ngram_accepted=" << accepted
                  << " fresh_differences=" << fresh_differences << std::endl;
        // NInfer also differs between fresh prefill and a retained decode prefix.
        // Keep that stronger numerical diagnostic separate from commit/reuse correctness.
        return strict_fresh && fresh_differences ? 2 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
