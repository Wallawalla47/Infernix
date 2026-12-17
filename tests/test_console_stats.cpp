#include "product/logging/logging.h"
#include "serve/console_stats.h"
#include "serve/server_tools.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace infernix::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool contains(std::string_view text, std::string_view needle) {
    return text.find(needle) != std::string_view::npos;
}

GenerationOutcome outcome(int prompt, std::uint32_t cache_hit, int completion, double ttft,
                          double prefill_seconds, double decode_seconds) {
    GenerationOutcome result;
    result.prompt_tokens                   = prompt;
    result.completion_tokens               = completion;
    result.reused_prompt_tokens            = cache_hit;
    result.prefilled_tokens                = static_cast<std::uint32_t>(prompt) - cache_hit; // as GenerationService::run
    result.timings.first_token_seconds     = ttft;
    result.timings.prefill_seconds         = prefill_seconds;
    result.timings.decode_seconds          = decode_seconds;
    result.timings.decode_share_seconds    = decode_seconds;
    return result;
}

} // namespace

int main() {
    int failures = 0;

    // Engine speculative totals include n-gram rounds; the model drafter gets only the remainder.
    GenerationOutcome mixed                     = outcome(1000, 600, 101, 0.25, 0.2, 2.0);
    mixed.timings.decode_share_seconds              = 0.8;
    mixed.speculative.backend                       = infernix::SpeculativeBackend::DFlash2;
    mixed.speculative.rounds                        = 30;
    mixed.speculative.drafted_tokens                = 300;
    mixed.speculative.accepted_tokens               = 150;
    mixed.speculative.ngram_rounds                  = 10;
    mixed.speculative.ngram_drafted_tokens          = 100;
    mixed.speculative.ngram_accepted_tokens         = 70;
    mixed.speculative.ngram_archive_drafted_tokens  = 40;
    mixed.speculative.ngram_archive_accepted_tokens = 10;
    const ConsoleRequestSample sample           = make_console_request_sample(mixed);
    failures += check(sample.computed_prefill_tokens == 400,
                      "computed prefill must exclude cache-hit prompt tokens");
    // --dynamic-ablation: a request the gate cut prefilled 380 positions stock and 1,000 again with the cut, and its
    // prefill_seconds timed both: the rate's work is both passes, not the prompt past the cache once.
    GenerationOutcome cut   = outcome(1000, 600, 101, 0.25, 0.2, 2.0);
    cut.prefilled_tokens    = 380 + 1000;
    failures += check(make_console_request_sample(cut).computed_prefill_tokens == 1380 &&
                          make_console_request_sample(cut).cache_hit_tokens == 600,
                      "a gated cut's prefill work must count both passes, its cache hit the stock pass's");
    failures += check(sample.decode_tokens == 100,
                      "decode tokens must exclude the first token emitted by prefill");
    // A response that continued after a server-side tool (issue #98): each generation's first token came from its
    // prefill, so two generations of three tokens decoded four.
    {
        const ServerToolRound search{.outcome = outcome(40, 0, 3, 0.1, 0.05, 0.04)};
        const ConsoleRequestSample merged =
            make_console_request_sample(combine_round_outcomes(std::span(&search, 1), outcome(48, 40, 3, 0.1, 0.01, 0.04)));
        failures += check(merged.decode_tokens == 4 && std::abs(merged.decode_seconds - 0.08) < 1e-12,
                          "a response's decode tokens must exclude every generation's first token");
    }
    failures += check(sample.model_rounds == 20 && sample.model_drafted_tokens == 200 &&
                          sample.model_accepted_tokens == 80,
                      "model-drafter totals must exclude n-gram rounds");
    failures += check(sample.ngram_rounds == 10 && sample.ngram_drafted_tokens == 100 &&
                          sample.ngram_accepted_tokens == 70,
                      "n-gram totals must be carried unchanged");
    failures += check(sample.speculative_backend == infernix::SpeculativeBackend::DFlash2,
                      "a request with model drafts must name its drafter");

    GenerationOutcome ngram_only                = outcome(10, 0, 5, 0.1, 0.01, 0.1);
    ngram_only.speculative.backend              = infernix::SpeculativeBackend::Mtp;
    ngram_only.speculative.rounds               = 2;
    ngram_only.speculative.drafted_tokens       = 8;
    ngram_only.speculative.ngram_rounds         = 2;
    ngram_only.speculative.ngram_drafted_tokens = 8;
    failures += check(make_console_request_sample(ngram_only).speculative_backend ==
                          infernix::SpeculativeBackend::None,
                      "a request without model drafts must not name a drafter");

    // Ratios and rates weigh requests by tokens and time; zero-duration phases do not dilute them.
    ConsoleStatsTotals totals;
    totals.add(make_console_request_sample(outcome(1000, 900, 11, 0.1, 0.05, 0.5)));
    totals.add(make_console_request_sample(outcome(3000, 0, 1, 0.3, 1.0, 0.0)));
    totals.add(make_console_request_sample(outcome(500, 500, 21, 0.2, 0.0, 1.0)));
    failures += check(totals.requests == 3, "totals must count every completed request");
    failures += check(totals.sum.prompt_tokens == 4500 && totals.sum.cache_hit_tokens == 1400,
                      "cache ratio must be token weighted");
    failures += check(totals.sum.computed_prefill_tokens == 3100 &&
                          std::abs(totals.sum.prefill_seconds - 1.05) < 1e-12,
                      "prefill rate must pair tokens only with requests that ran prefill");
    failures += check(totals.sum.decode_tokens == 30 && totals.sum.decode_seconds == 1.5,
                      "decode rate must pair tokens only with requests that ran decode");

    // Two requests decoding in the same batched rounds each see 1 s of per-stream decode time but
    // own half of it; the panel rate is their combined throughput, not either stream's rate.
    ConsoleStatsTotals batched;
    for (int index = 0; index < 2; ++index) {
        GenerationOutcome lane             = outcome(10, 0, 51, 0.1, 0.01, 1.0);
        lane.timings.decode_share_seconds  = 0.5;
        batched.add(make_console_request_sample(lane));
    }
    failures += check(batched.sum.decode_tokens == 100 && batched.sum.decode_seconds == 1.0,
                      "decode rate must count each shared batched round once");
    failures += check(batched.sum.decode_round_seconds / batched.sum.decode_seconds == 2.0,
                      "two requests sharing every decode round must average a batch of two");

    // A round's batch weighs by its duration: 1 s solo followed by 3 s at batch 3 averages 2.5,
    // not the 2.0 of counting the two rounds equally.
    ConsoleStatsTotals weighted;
    GenerationOutcome long_lane            = outcome(10, 0, 3, 0.1, 0.01, 4.0);
    long_lane.timings.decode_share_seconds = 1.0 + 3.0 / 3.0;
    weighted.add(make_console_request_sample(long_lane));
    for (int index = 0; index < 2; ++index) {
        GenerationOutcome short_lane            = outcome(10, 0, 2, 0.1, 0.01, 3.0);
        short_lane.timings.decode_share_seconds = 3.0 / 3.0;
        weighted.add(make_console_request_sample(short_lane));
    }
    failures += check(std::abs(weighted.sum.decode_round_seconds / weighted.sum.decode_seconds -
                               2.5) < 1e-12,
                      "mean decode batch must weigh each round by its duration");

    ConsoleStatsSnapshot snapshot;
    snapshot.completed           = 1;
    snapshot.failed              = 2;
    snapshot.running             = 1;
    snapshot.waiting             = 0;
    snapshot.recent_window       = 10;
    snapshot.speculative_backend = infernix::SpeculativeBackend::DFlash2;
    snapshot.ngram_enabled       = true;
    snapshot.session.add(sample);
    snapshot.recent                      = snapshot.session;
    const std::vector<std::string> lines = render_console_stats_panel(snapshot);
    failures += check(lines.size() == 3, "a session inside the recent window shows one data row");
    if (lines.size() == 3) {
        failures += check(contains(lines[0], "1 done, 2 failed") &&
                              contains(lines[0], "running 1 | waiting 0"),
                          "title must carry request outcomes and live occupancy");
        failures += check(contains(lines[0], "rates in tok/s"),
                          "title must name the unit the rate cells omit");
        failures += check(contains(lines[1], "DFLASH2") && contains(lines[1], "archive"),
                          "headings must name the drafter and show the archive when used");
        const std::string& row = lines[2];
        failures += check(contains(row, "250 ms"), "row must show the mean TTFT");
        failures += check(contains(row, "60.0%"), "row must show the cache-hit ratio");
        failures += check(contains(row, " 2.00k ") && !contains(row, "tok/s"),
                          "row must show the prefill rate without repeating its unit");
        failures += check(contains(row, " 125.0 "), "row must show the decode rate");
        failures += check(contains(lines[1], "decode  batch") && contains(row, " 125.0   2.50 "),
                          "the mean decode batch must follow the decode rate");
        failures += check(contains(row, "40.0%") && contains(row, "4.00"),
                          "row must show model-drafter acceptance and accepted per round");
        failures += check(contains(row, "70.0%") && contains(row, "25.0%"),
                          "row must show n-gram and archive acceptance");
        // Every column shown, the table still fits a console snapped to half of a 1920-pixel
        // screen.
        for (std::size_t index = 1; index < lines.size(); ++index) {
            failures += check(infernix::product::terminal_display_width(lines[index]) <= 93,
                              "panel table must fit a half-width console");
        }
    }

    // Without n-gram drafting the n-gram and archive columns are omitted and the table narrows.
    ConsoleStatsSnapshot model_only = snapshot;
    model_only.ngram_enabled        = false;
    const std::vector<std::string> model_only_lines = render_console_stats_panel(model_only);
    failures += check(model_only_lines.size() == 3, "a model-only session lost its data row");
    if (model_only_lines.size() == 3) {
        failures += check(contains(model_only_lines[1], "DFLASH2") &&
                              contains(model_only_lines[1], "acc/rnd") &&
                              !contains(model_only_lines[1], "ngram") &&
                              !contains(model_only_lines[1], "ng rnds") &&
                              !contains(model_only_lines[1], "archive"),
                          "headings without n-gram drafting must omit the n-gram columns");
        failures += check(contains(model_only_lines[2], "40.0%") &&
                              !contains(model_only_lines[2], "70.0%") &&
                              !contains(model_only_lines[2], "25.0%"),
                          "rows without n-gram drafting must omit n-gram and archive acceptance");
        for (std::size_t index = 1; index < model_only_lines.size(); ++index) {
            failures +=
                check(infernix::product::terminal_display_width(model_only_lines[index]) == 66,
                      "a table without n-gram columns must be 66 columns wide");
        }
    }

    // A model with a VRAM expert cache (Qwen3.8-Flash-Next): the experts column follows "cached" and
    // weighs requests by their routed experts (900 of 1,000 and 1,500 of 3,000 hit: 60.0 %, not the
    // 70.0 % mean of the two requests' rates); requests without the stats add nothing.
    ConsoleStatsSnapshot experts;
    experts.completed     = 3;
    experts.recent_window = 10;
    for (const auto& [routed, hits] : {std::pair<std::uint64_t, std::uint64_t>{1000, 900}, {3000, 1500}}) {
        GenerationOutcome request    = outcome(1000, 0, 11, 0.1, 0.05, 0.5);
        request.expert_cache         = infernix::ExpertCacheStats{.routed = routed, .hits = hits};
        experts.session.add(make_console_request_sample(request));
    }
    experts.session.add(make_console_request_sample(outcome(1000, 0, 11, 0.1, 0.05, 0.5)));
    experts.recent                               = experts.session;
    const std::vector<std::string> expert_lines = render_console_stats_panel(experts);
    failures += check(experts.session.sum.routed_experts == 4000 && experts.session.sum.vram_expert_hits == 2400,
                      "expert-cache lookups must be summed, requests without them adding nothing");
    failures += check(expert_lines.size() == 3, "an expert-cache session lost its data row");
    if (expert_lines.size() == 3) {
        failures += check(contains(expert_lines[1], "cached experts") && contains(expert_lines[2], " 60.0% "),
                          "the experts column must follow cached and weigh by routed experts");
        for (std::size_t index = 1; index < expert_lines.size(); ++index) {
            failures += check(infernix::product::terminal_display_width(expert_lines[index]) == 74,
                              "a table with the experts column must be 74 columns wide");
        }
    }
    failures += check(!contains(render_console_stats_panel(model_only)[1], "experts"),
                      "a model without an expert cache must not show the experts column");

    // A session whose requests never decoded shows no decode rate and no batch, not a division by
    // zero: one request of a single output token has no decode tokens or decode time.
    ConsoleStatsSnapshot undecoded;
    undecoded.completed     = 1;
    undecoded.recent_window = 10;
    undecoded.session.add(make_console_request_sample(outcome(100, 0, 1, 0.1, 0.05, 0.0)));
    undecoded.recent                               = undecoded.session;
    const std::vector<std::string> undecoded_lines = render_console_stats_panel(undecoded);
    failures += check(undecoded_lines.size() == 3 &&
                          contains(undecoded_lines[2], " 2.00k       -      - ") &&
                          !contains(undecoded_lines[2], "nan") &&
                          !contains(undecoded_lines[2], "inf"),
                      "a session without decode did not show empty decode rate and batch cells");

    // The recent row appears once the session outgrows the window and covers only its requests.
    const auto logging = std::make_unique<infernix::product::LoggingRuntime>(
        infernix::product::LoggingOptions{.logger_name = "console-stats-test"});
    ConsoleStatsPanel panel(logging->terminal_panel(), false);
    for (int index = 0; index < 12; ++index) {
        panel.request_done(outcome(100, 0, 2, index < 2 ? 5.0 : 0.5, 0.1, 0.1));
    }
    panel.request_failure(
        RequestFailure{.classification = RequestFailureClass::ClientDisconnected});
    panel.request_rejected(RequestFailure{.classification = RequestFailureClass::Overload});
    const ConsoleStatsSnapshot rolled = panel.snapshot();
    failures += check(rolled.completed == 12 && rolled.session.requests == 12,
                      "session totals must keep every request");
    failures += check(rolled.recent.requests == 10 && rolled.recent.sum.ttft_seconds == 5.0,
                      "recent totals must hold only the last requests");
    // DR-261: requests that produced no first token are no sample of the mean time to it.
    {
        infernix::serve::ConsoleStatsTotals totals;
        totals.add(infernix::serve::make_console_request_sample(outcome(100, 0, 2, 1.0, 0.1, 0.1)));
        for (int index = 0; index < 9; ++index) {
            totals.add(infernix::serve::make_console_request_sample(outcome(100, 0, 0, 0.0, 0.1, 0.0)));
        }
        failures += check(totals.requests == 10 && totals.ttft_samples == 1 && totals.sum.ttft_seconds == 1.0,
                          "zero-output requests were counted as first-token samples");
    }
    failures += check(rolled.cancelled == 1 && rolled.rejected == 1 && rolled.failed == 0,
                      "disconnects count as cancelled and admission refusals as rejected");
    const std::vector<std::string> rolled_lines = render_console_stats_panel(rolled);
    failures += check(rolled_lines.size() == 4 && contains(rolled_lines[3], "last 10"),
                      "a session beyond the window shows the recent row");
    // A cancelled outcome counts as cancelled, as /metrics's totals count it, and adds nothing to the session's
    // rates or first-token mean (audit 2026-11-17 SS-06).
    GenerationOutcome cancelled = outcome(100, 0, 0, 0.0, 0.0, 0.0);
    cancelled.finish_reason     = infernix::FinishReason::Cancelled;
    panel.request_done(cancelled);
    const ConsoleStatsSnapshot after = panel.snapshot();
    failures += check(after.completed == 12 && after.cancelled == 2 && after.session.requests == 12 &&
                          after.session.sum.ttft_seconds == rolled.session.sum.ttft_seconds,
                      "a cancelled outcome counted as a completed request");

    // Terminal fitting counts visible columns only and never splits an escape sequence.
    using infernix::product::fit_terminal_line;
    using infernix::product::terminal_display_width;
    const std::string styled = "\x1b[1mabcdef\x1b[0m";
    failures += check(terminal_display_width(styled) == 6, "escapes must occupy no columns");
    failures += check(fit_terminal_line(styled, 3) == "\x1b[1mabc\x1b[0m",
                      "a cut styled line must keep its escape and reset attributes");
    failures += check(fit_terminal_line(styled, 6) == styled, "a fitting line must be unchanged");
    failures += check(terminal_display_width("a\xe2\x94\x80z") == 3,
                      "a UTF-8 code point must occupy one column");
    failures += check(fit_terminal_line("a\xe2\x94\x80z", 2) == "a\xe2\x94\x80",
                      "fitting must not split a UTF-8 code point");
    // DR-925: fullwidth CJK characters take two columns and a combining mark none.
    failures += check(terminal_display_width("a\xe4\xb8\xad\xe6\x96\x87") == 5 && terminal_display_width("e\xcc\x81") == 1,
                      "wide characters or combining marks were measured one column each");
    failures += check(fit_terminal_line("\xe4\xb8\xad\xe6\x96\x87\xe5\xad\x97", 5) == "\xe4\xb8\xad\xe6\x96\x87" &&
                          fit_terminal_line("ab\xe4\xb8\xad", 3) == "ab",
                      "a wide character was fitted past the last column");

    if (failures == 0) { std::cout << "console stats tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
