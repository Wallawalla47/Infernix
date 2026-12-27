#include "serve/server_tools.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace infernix::serve {

GenerationOutcome settled_outcome(GenerationOutcome outcome, std::optional<infernix::FinishReason> settled) {
    if (settled && *settled != outcome.finish_reason) {
        outcome.model_finish_reason = outcome.finish_reason;
        outcome.finish_reason       = *settled;
    }
    return outcome;
}

GenerationOutcome combine_round_outcomes(std::span<const ServerToolRound> rounds,
                                         GenerationOutcome final_round) {
    if (rounds.empty()) { return final_round; }
    GenerationOutcome total    = std::move(final_round);
    const double final_prepare = total.timings.prepare_seconds; // before the earlier generations' are added
    // Each generation's wall spans only its own output tokens, so the summed walls cover each generation's
    // intervals and none across a tool round.
    std::uint32_t intervals = output_token_intervals(total);
    std::vector<infernix::TokenId> generated;
    std::vector<infernix::SpeculativeStats::RoundStep> steps; // the earlier generations' rounds, in order
    const auto add_counts = [](std::vector<std::uint64_t>& into, const std::vector<std::uint64_t>& from) {
        if (into.size() < from.size()) { into.resize(from.size()); }
        for (std::size_t i = 0; i < from.size(); ++i) { into[i] += from[i]; }
    };
    // --dynamic-ablation on: every generation's prompt passed the gate, so the response's decision is theirs together:
    // cut when any ran cut (its first cutting turn), the highest finite score, each generation's prefill passes summed;
    // the threshold is the server's for the request's thinking mode, the same in each.
    std::optional<infernix::AblationGateDecision> gate;
    const auto fold_gate = [&gate](const std::optional<infernix::AblationGateDecision>& round) {
        if (!round) { return; }
        if (!gate) {
            gate = round;
            return;
        }
        if (std::isnan(gate->score) || round->score > gate->score) { gate->score = round->score; }
        gate->threshold = round->threshold;
        gate->cut_prefill_tokens += round->cut_prefill_tokens;
        gate->stock_prefill_tokens += round->stock_prefill_tokens;
        if (!gate->cut && round->cut) {
            gate->cut  = true;
            gate->turn = round->turn;
        }
    };
    // Decoder diagnostics: the counts add over the generations, the flags hold when any generation set
    // them, and the fallback reason is the final generation's, else the first earlier one's.
    const auto fold_parse = [&total](const infernix::ToolCallParseDiagnostics& round) {
        auto& into = total.tool_call_parse;
        into.marker_seen = into.marker_seen || round.marker_seen;
        into.structured_call_count += round.structured_call_count;
        into.empty_arguments_omitted += round.empty_arguments_omitted;
        into.schema_mismatch_arguments += round.schema_mismatch_arguments;
        into.duplicate_parameters_repaired += round.duplicate_parameters_repaired;
        into.arguments_unwrapped += round.arguments_unwrapped;
        into.required_arguments_missing += round.required_arguments_missing;
        into.notation_calls += round.notation_calls;
        into.repeated_call_text = into.repeated_call_text || round.repeated_call_text;
        into.repeated_answer_text = into.repeated_answer_text || round.repeated_answer_text;
        into.tolerant_recovered = into.tolerant_recovered || round.tolerant_recovered;
        into.recovered_from_reasoning = into.recovered_from_reasoning || round.recovered_from_reasoning;
        if (into.fallback_reason == infernix::ToolCallParseFallbackReason::None) {
            into.fallback_reason = round.fallback_reason;
        }
    };
    // The lost reuse the response's prefill tells of: that of the generation that lost the most, the earliest of equals. A
    // continuation reuses the prompt before it and has none, so it is usually the first generation's.
    std::optional<PrefixMiss> miss;
    const auto fold_miss = [&miss](const std::optional<PrefixMiss>& round) {
        if (round && (!miss || round->lost_reuse_tokens > miss->lost_reuse_tokens)) { miss = round; }
    };
    // The thinking counts add over the generations. Each had a budget of its own, so the budgets add too, and the control
    // was applied when any generation's was. A reasoning loop is the first generation's that met one.
    infernix::ThinkingBudgetStats thinking;
    const auto fold_thinking = [&thinking](const infernix::ThinkingBudgetStats& round) {
        if (round.configured_budget) {
            const std::uint64_t budgets =
                std::uint64_t{thinking.configured_budget.value_or(0U)} + *round.configured_budget;
            thinking.configured_budget =
                static_cast<std::uint32_t>(std::min(budgets, std::uint64_t{std::numeric_limits<std::uint32_t>::max()}));
        }
        thinking.model_thinking_tokens += round.model_thinking_tokens;
        thinking.injected_tokens += round.injected_tokens;
        thinking.applied = thinking.applied || round.applied;
        if (round.loop_detected && !thinking.loop_detected) {
            thinking.loop_detected        = true;
            thinking.loop_thinking_tokens = round.loop_thinking_tokens;
            thinking.loop_coverage        = round.loop_coverage;
            thinking.loop_run_on_chars    = round.loop_run_on_chars;
        }
    };
    // The draft archive's generation the response reports: the last generation's, or, when it published none, the
    // latest an earlier generation published (RX-301).
    const auto published = [](const infernix::NgramArchiveStats& stats) {
        return stats.enabled && stats.bound && stats.published && stats.generation != 0;
    };
    if (!published(total.ngram_archive)) {
        for (auto round = rounds.rbegin(); round != rounds.rend(); ++round) {
            if (published(round->outcome.ngram_archive)) {
                total.ngram_archive = round->outcome.ngram_archive;
                break;
            }
        }
    }
    // Prompt-copy room (RX-459): each generation measures its output 4-grams against its own prompt, so the response's
    // counts are the sums over the generations, never the last one's alone. A generation that produced four or more
    // tokens but was not measured (no prompt 4-gram) has unknown counts, so the response reports none rather than a
    // partial sum; a shorter generation has no 4-gram and adds nothing.
    {
        const auto has_grams = [](const GenerationOutcome& outcome) { return outcome.generated_token_ids.size() >= 4; };
        std::uint64_t grams = 0, in_prompt = 0;
        bool measured = false, complete = true;
        const auto fold = [&](const GenerationOutcome& outcome) {
            if (outcome.output_4grams && outcome.output_4grams_in_prompt) {
                measured = true;
                grams += *outcome.output_4grams;
                in_prompt += *outcome.output_4grams_in_prompt;
            } else if (has_grams(outcome)) {
                complete = false;
            }
        };
        for (const ServerToolRound& round : rounds) { fold(round.outcome); }
        fold(total);
        if (measured && complete) {
            total.output_4grams           = grams;
            total.output_4grams_in_prompt = in_prompt;
        } else {
            total.output_4grams.reset();
            total.output_4grams_in_prompt.reset();
        }
    }
    for (const ServerToolRound& round : rounds) {
        const GenerationOutcome& earlier = round.outcome;
        total.prompt_tokens += earlier.prompt_tokens;
        total.completion_tokens += earlier.completion_tokens;
        total.reasoning_tokens += earlier.reasoning_tokens;
        generated.insert(generated.end(), earlier.generated_token_ids.begin(),
                         earlier.generated_token_ids.end());

        total.reused_prompt_tokens += earlier.reused_prompt_tokens;
        // Cache creation is one generation's own measurement past that generation's reused prefix
        // (infernix::GenerationResult), so every generation counts its own published creation once
        // and only the sum is the response's. A continuation that reused the whole earlier prefix
        // then holds the earlier creation inside its own reused prefix; after an eviction or a
        // failed reuse it does not: that round reports less reused, and the blocks it prefills
        // and publishes again are its own creation, so a position can count in two rounds, each
        // time for a creation that really ran. The optional stays unset when no generation
        // published creation.
        if (earlier.cache_created_prompt_tokens) {
            total.cache_created_prompt_tokens =
                total.cache_created_prompt_tokens.value_or(std::uint32_t{}) +
                *earlier.cache_created_prompt_tokens;
        }
        // Each generation's cached blocks are measured against its own reused prefix, so the
        // response's re-prefilled cached blocks are the summed blocks past the summed reuse.
        total.cached_block_tokens += earlier.cached_block_tokens;
        total.computed_prefill_tokens += earlier.computed_prefill_tokens;
        total.prefilled_tokens += earlier.prefilled_tokens;
        total.ablated = total.ablated || earlier.ablated;
        fold_gate(earlier.ablation_gate);
        fold_miss(earlier.prefix_miss);
        total.prefix_miss_diagnostic_failed = total.prefix_miss_diagnostic_failed || earlier.prefix_miss_diagnostic_failed;
        fold_thinking(earlier.thinking);
        total.timings.prepare_seconds += earlier.timings.prepare_seconds;
        total.timings.vision_seconds += earlier.timings.vision_seconds;
        // Vision-offload time and traffic are per-generation work, so the response's are the sums.
        total.timings.vision_offload_window_seconds  += earlier.timings.vision_offload_window_seconds;
        total.timings.vision_offload_evict_seconds   += earlier.timings.vision_offload_evict_seconds;
        total.timings.vision_offload_restore_seconds += earlier.timings.vision_offload_restore_seconds;
        total.timings.vision_offload_evicted_bytes   += earlier.timings.vision_offload_evicted_bytes;
        total.timings.vision_offload_staged_bytes    += earlier.timings.vision_offload_staged_bytes;
        // Scheduling counters are request-owned totals of events, all additive across generations.
        total.scheduling.preemptions       += earlier.scheduling.preemptions;
        total.scheduling.snapshot_restores += earlier.scheduling.snapshot_restores;
        total.scheduling.replay_restores   += earlier.scheduling.replay_restores;
        total.scheduling.replayed_tokens   += earlier.scheduling.replayed_tokens;
        total.scheduling.paused_ns         += earlier.scheduling.paused_ns;
        total.timings.prefill_seconds += earlier.timings.prefill_seconds;
        total.timings.decode_seconds += earlier.timings.decode_seconds;
        total.timings.decode_share_seconds += earlier.timings.decode_share_seconds;
        total.timings.prompt_wall_seconds += earlier.timings.prompt_wall_seconds;
        total.timings.generation_wall_seconds += earlier.timings.generation_wall_seconds;
        intervals += output_token_intervals(earlier);
        // The longest pause inside any one generation (the time a server-side tool round takes between two
        // generations is not an output pause of either).
        if (earlier.timings.max_output_gap_seconds) {
            total.timings.max_output_gap_seconds =
                std::max(total.timings.max_output_gap_seconds.value_or(0.0), *earlier.timings.max_output_gap_seconds);
        }
        total.timings.total_seconds += earlier.timings.total_seconds;
        // The response's queue time is the generations' waits summed (the exposure fields beside it
        // are per-generation latency, not additive).
        total.engine_timing.queue_wait_seconds += earlier.engine_timing.queue_wait_seconds;
        fold_parse(earlier.tool_call_parse);
        total.speculative.rounds += earlier.speculative.rounds;
        total.speculative.drafted_tokens += earlier.speculative.drafted_tokens;
        total.speculative.accepted_tokens += earlier.speculative.accepted_tokens;
        total.speculative.fallback_steps += earlier.speculative.fallback_steps;
        total.speculative.ngram_rounds += earlier.speculative.ngram_rounds;
        total.speculative.ngram_drafted_tokens += earlier.speculative.ngram_drafted_tokens;
        total.speculative.ngram_accepted_tokens += earlier.speculative.ngram_accepted_tokens;
        total.speculative.ngram_archive_rounds += earlier.speculative.ngram_archive_rounds;
        total.speculative.ngram_archive_drafted_tokens += earlier.speculative.ngram_archive_drafted_tokens;
        total.speculative.ngram_archive_accepted_tokens += earlier.speculative.ngram_archive_accepted_tokens;
        total.speculative.tree_rounds += earlier.speculative.tree_rounds;
        total.speculative.tree_side_rounds += earlier.speculative.tree_side_rounds;
        total.speculative.tree_side_accepted_tokens += earlier.speculative.tree_side_accepted_tokens;
        total.speculative.ngram_tree_rounds += earlier.speculative.ngram_tree_rounds;
        total.speculative.ngram_tree_side_rounds += earlier.speculative.ngram_tree_side_rounds;
        total.speculative.ngram_tree_side_accepted_tokens += earlier.speculative.ngram_tree_side_accepted_tokens;
        add_counts(total.speculative.accepted_per_position, earlier.speculative.accepted_per_position);
        add_counts(total.speculative.rounds_by_draft_length, earlier.speculative.rounds_by_draft_length);
        steps.insert(steps.end(), earlier.speculative.round_steps.begin(), earlier.speculative.round_steps.end());
        // Per-request counters (ExpertCacheStats), so the response's are the generations' sum.
        if (earlier.expert_cache) {
            infernix::ExpertCacheStats& cache = total.expert_cache.emplace(total.expert_cache.value_or(
                infernix::ExpertCacheStats{}));
            cache.routed += earlier.expert_cache->routed;
            cache.hits += earlier.expert_cache->hits;
            cache.decode_routed += earlier.expert_cache->decode_routed;
            cache.decode_hits += earlier.expert_cache->decode_hits;
        }
    }
    fold_gate(total.ablation_gate);
    total.ablation_gate = gate;
    fold_miss(total.prefix_miss);
    total.prefix_miss = std::move(miss);
    fold_thinking(total.thinking);
    total.thinking = thinking;
    // The response's first token came from the first generation.
    total.timings.first_token_seconds = rounds.front().outcome.timings.first_token_seconds;
    // The first public output is the earliest generation's that emitted one: its snapshot (Engine-submission clock,
    // its own scheduling at that moment) stands whole, else the final generation's.
    // The preparation before that output: the generations' up to and including the one that emitted it (DR-885); a
    // later generation's preparation came after the client's first output.
    double prepare_through = 0.0;
    bool first_found       = false;
    for (const ServerToolRound& round : rounds) {
        prepare_through += round.outcome.timings.prepare_seconds;
        if (round.outcome.first_output_timing) {
            total.first_output_timing = round.outcome.first_output_timing;
            first_found               = true;
            break;
        }
    }
    total.first_output_prepare_seconds = first_found ? prepare_through : prepare_through + final_prepare;
    generated.insert(generated.end(), total.generated_token_ids.begin(),
                     total.generated_token_ids.end());
    total.generated_token_ids = std::move(generated);
    steps.insert(steps.end(), total.speculative.round_steps.begin(), total.speculative.round_steps.end());
    total.speculative.round_steps = std::move(steps);
    total.merged_output_intervals = intervals;
    return total;
}

void append_server_round(GenerationRequest& request, const ServerToolRound& round,
                         std::span<const std::string> server_tool_names) {
    const GenerationOutcome& outcome = round.outcome;
    ContentPart text;
    text.kind     = ContentKind::Text;
    text.type_raw = "text";
    text.text     = outcome.text;

    // An Assistant prefill was continued by the round's output: the call ends that same turn.
    const bool continued = request.continuation == infernix::PromptContinuationMode::ContinueFinalAssistant &&
                           !request.messages.empty() &&
                           request.messages.back().role == ChatRole::Assistant;
    if (continued) {
        ChatTurn& assistant = request.messages.back();
        assistant.reasoning_content += outcome.reasoning;
        if (!text.text.empty()) { assistant.content.push_back(std::move(text)); }
        assistant.tool_calls.insert(assistant.tool_calls.end(), round.calls.begin(),
                                    round.calls.end());
    } else {
        ChatTurn assistant;
        assistant.role              = ChatRole::Assistant;
        assistant.reasoning_content = outcome.reasoning;
        if (!text.text.empty()) { assistant.content.push_back(std::move(text)); }
        assistant.tool_calls = round.calls;
        request.messages.push_back(std::move(assistant));
    }
    request.messages.insert(request.messages.end(), round.results.begin(), round.results.end());
    request.continuation = infernix::PromptContinuationMode::NewAssistantTurn;
    request.max_tokens   = std::max(0, request.max_tokens - outcome.completion_tokens);
    // The client's draft-archive instructions are one-shot: its first generation reset or forked the key and published
    // there, so a continuation binds the same key as it stands (a reset again would revoke that publication, a fork
    // again would be refused as a merge into a published destination: candidates RX-301).
    request.ngram_session.reset = false;
    request.ngram_session.parent.clear();
    request.ngram_session.parent_generation = 0;

    ToolChoice& choice = request.tool_choice;
    if (choice.mode == ToolChoiceMode::Required) { choice.mode = ToolChoiceMode::Auto; }
    if (choice.allowed_names &&
        std::all_of(choice.allowed_names->begin(), choice.allowed_names->end(),
                    [&](const std::string& name) {
                        return std::find(server_tool_names.begin(), server_tool_names.end(),
                                         name) != server_tool_names.end();
                    })) {
        choice.allowed_names.reset();
    }
}

} // namespace infernix::serve
