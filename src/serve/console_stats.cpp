#include "serve/console_stats.h"

#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"
#include "product/speculative_options.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string_view>
#include <utility>

namespace infernix::serve {
namespace {

constexpr std::string_view kBold  = "\x1b[1m";
constexpr std::string_view kDim   = "\x1b[2m";
constexpr std::string_view kReset = "\x1b[0m";
constexpr std::string_view kNone  = "-";

std::uint64_t saturating_sub(std::uint64_t total, std::uint64_t part) noexcept {
    return total >= part ? total - part : 0;
}

std::string ratio_cell(std::uint64_t part, std::uint64_t whole) {
    if (whole == 0) { return std::string(kNone); }
    return product::format_pretty_percent(static_cast<double>(part) / static_cast<double>(whole));
}

// The title names the tok/s unit once, so a rate cell keeps only its scaled number ("7.46k").
std::string rate_cell(std::uint64_t tokens, double seconds) {
    if (seconds <= 0.0) { return std::string(kNone); }
    std::string text = product::format_pretty_rate(static_cast<double>(tokens) / seconds, "tok");
    constexpr std::string_view kUnit = " tok/s";
    if (std::string_view(text).ends_with(kUnit)) { text.resize(text.size() - kUnit.size()); }
    return text;
}

std::string mean_cell(double total, double count) {
    if (count <= 0.0) { return std::string(kNone); }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.2f", total / count);
    return buffer;
}

struct Column {
    std::string_view heading;
    std::size_t width;
};

// The row label is left-aligned; every value column is right-aligned under its heading. The
// table is 84 columns wide (93 with the archive column), so it fits a console window snapped to
// half of a 1920-pixel screen. The n-gram columns come last and appear only when the server runs
// n-gram drafting, which leaves 66 columns. A model with a VRAM expert cache (Qwen3.8-Flash-Next)
// adds the expert hit column after "cached" once a request reported it (74 columns without n-gram
// drafting).
constexpr std::size_t kLabelWidth   = 7;
constexpr std::size_t kArchiveWidth = 9;
constexpr std::size_t kExpertWidth  = 8;
constexpr std::size_t kExpertAfter  = 1; // the "cached" column
constexpr Column kColumns[]         = {
    {"TTFT", 8},  {"cached", 8},  {"prefill", 9}, {"decode", 8},   {"batch", 7},
    {"draft", 9}, {"acc/rnd", 9}, {"ngram", 8},   {"ng rnds", 10},
};
constexpr std::size_t kColumnCount      = std::size(kColumns);
constexpr std::size_t kNgramColumnCount = 2;
constexpr std::size_t kDrafterColumn    = 5; // heading names the configured model drafter

std::size_t visible_columns(bool ngram) noexcept {
    return ngram ? kColumnCount : kColumnCount - kNgramColumnCount;
}

void append_right(std::string& out, std::string_view text, std::size_t width) {
    if (text.size() < width) { out.append(width - text.size(), ' '); }
    out.append(text);
}

void append_left(std::string& out, std::string_view text, std::size_t width) {
    out.append(text);
    if (text.size() < width) { out.append(width - text.size(), ' '); }
}

std::string drafter_heading(SpeculativeBackend backend) {
    if (backend == SpeculativeBackend::None) { return "draft"; }
    std::string heading = product::speculative_backend_name(backend);
    for (char& ch : heading) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return heading;
}

std::string render_row(std::string_view label, const ConsoleStatsTotals& totals, bool ngram,
                       bool show_archive, bool show_experts) {
    const ConsoleRequestSample& sum       = totals.sum;
    const std::string cells[kColumnCount] = {
        totals.ttft_samples == 0 ? std::string(kNone)
                             : product::format_pretty_duration(
                                   sum.ttft_seconds / static_cast<double>(totals.ttft_samples)),
        ratio_cell(sum.cache_hit_tokens, sum.prompt_tokens),
        rate_cell(sum.computed_prefill_tokens, sum.prefill_seconds),
        rate_cell(sum.decode_tokens, sum.decode_seconds),
        mean_cell(sum.decode_round_seconds, sum.decode_seconds),
        ratio_cell(sum.model_accepted_tokens, sum.model_drafted_tokens),
        mean_cell(static_cast<double>(sum.model_accepted_tokens),
                  static_cast<double>(sum.model_rounds)),
        ratio_cell(sum.ngram_accepted_tokens, sum.ngram_drafted_tokens),
        sum.ngram_rounds == 0 ? std::string(kNone) : product::format_pretty_count(sum.ngram_rounds),
    };
    std::string row = " ";
    append_left(row, label, kLabelWidth);
    for (std::size_t index = 0; index < visible_columns(ngram); ++index) {
        append_right(row, cells[index], kColumns[index].width);
        if (show_experts && index == kExpertAfter) {
            append_right(row, ratio_cell(sum.vram_expert_hits, sum.routed_experts), kExpertWidth);
        }
    }
    if (show_archive) {
        append_right(row, ratio_cell(sum.archive_accepted_tokens, sum.archive_drafted_tokens),
                     kArchiveWidth);
    }
    return row;
}

} // namespace

ConsoleRequestSample make_console_request_sample(const GenerationOutcome& outcome) {
    const auto prompt_tokens = static_cast<std::uint64_t>(std::max(outcome.prompt_tokens, 0));
    const std::uint64_t cache_hit_tokens                     = outcome.reused_prompt_tokens;
    const std::optional<infernix::ExpertCacheStats>& experts = outcome.expert_cache;
    const SpeculativeBackend backend =
        outcome.speculative.drafted_tokens > outcome.speculative.ngram_drafted_tokens
            ? outcome.speculative.backend
            : SpeculativeBackend::None;
    return ConsoleRequestSample{
        .speculative_backend     = backend,
        .ttft_seconds            = outcome.timings.first_token_seconds,
        .prompt_tokens           = prompt_tokens,
        .cache_hit_tokens        = cache_hit_tokens,
        // The prompt past the cache, both passes of a request the ablation gate cut: the work prefill_seconds timed.
        .computed_prefill_tokens = outcome.prefilled_tokens,
        .prefill_seconds         = outcome.timings.prefill_seconds,
        // Each generation's first output token comes from prefill; the decode rate covers the rest
        // (output_token_intervals: one fewer per generation of a response that ran server-side tools), as the
        // request-done record does. The time is this request's share of each batched decode unit,
        // so the summed rate is aggregate throughput, not the per-stream rate the record prints.
        .decode_tokens = output_token_intervals(outcome),
        // Each round's elapsed time over this request's share of it is that round's batch size, so
        // the summed ratio weighs each round's batch by its duration.
        .decode_seconds       = outcome.timings.decode_share_seconds,
        .decode_round_seconds = outcome.timings.decode_seconds,
        .model_rounds =
            saturating_sub(outcome.speculative.rounds, outcome.speculative.ngram_rounds),
        .model_drafted_tokens    = saturating_sub(outcome.speculative.drafted_tokens,
                                                  outcome.speculative.ngram_drafted_tokens),
        .model_accepted_tokens   = saturating_sub(outcome.speculative.accepted_tokens,
                                                  outcome.speculative.ngram_accepted_tokens),
        .ngram_rounds            = outcome.speculative.ngram_rounds,
        .ngram_drafted_tokens    = outcome.speculative.ngram_drafted_tokens,
        .ngram_accepted_tokens   = outcome.speculative.ngram_accepted_tokens,
        .archive_drafted_tokens  = outcome.speculative.ngram_archive_drafted_tokens,
        .archive_accepted_tokens = outcome.speculative.ngram_archive_accepted_tokens,
        .routed_experts          = experts ? experts->routed : 0,
        .vram_expert_hits        = experts ? experts->hits : 0,
    };
}

void ConsoleStatsTotals::add(const ConsoleRequestSample& sample) noexcept {
    ++requests;
    // Only a request that produced a first token has a time to it: a zero-output one is no sample of the mean.
    if (sample.ttft_seconds > 0.0) {
        sum.ttft_seconds += sample.ttft_seconds;
        ++ttft_samples;
    }
    sum.prompt_tokens += sample.prompt_tokens;
    sum.cache_hit_tokens += sample.cache_hit_tokens;
    // Rates pair tokens with time only where the phase ran, so a request that reused its whole
    // prompt or stopped after one token does not dilute the rate with zero-duration phases.
    if (sample.prefill_seconds > 0.0) {
        sum.computed_prefill_tokens += sample.computed_prefill_tokens;
        sum.prefill_seconds += sample.prefill_seconds;
    }
    if (sample.decode_seconds > 0.0) {
        sum.decode_tokens += sample.decode_tokens;
        sum.decode_seconds += sample.decode_seconds;
        sum.decode_round_seconds += sample.decode_round_seconds;
    }
    sum.model_rounds += sample.model_rounds;
    sum.model_drafted_tokens += sample.model_drafted_tokens;
    sum.model_accepted_tokens += sample.model_accepted_tokens;
    sum.ngram_rounds += sample.ngram_rounds;
    sum.ngram_drafted_tokens += sample.ngram_drafted_tokens;
    sum.ngram_accepted_tokens += sample.ngram_accepted_tokens;
    sum.archive_drafted_tokens += sample.archive_drafted_tokens;
    sum.archive_accepted_tokens += sample.archive_accepted_tokens;
    sum.routed_experts += sample.routed_experts;
    sum.vram_expert_hits += sample.vram_expert_hits;
}

std::vector<std::string> render_console_stats_panel(const ConsoleStatsSnapshot& snapshot) {
    const bool ngram        = snapshot.ngram_enabled;
    const bool show_archive = ngram && snapshot.session.sum.archive_drafted_tokens != 0;
    const bool show_experts = snapshot.session.sum.routed_experts != 0;
    const std::size_t columns = visible_columns(ngram);
    std::size_t table_width   = 1 + kLabelWidth + (show_archive ? kArchiveWidth : 0) +
                              (show_experts ? kExpertWidth : 0);
    for (std::size_t index = 0; index < columns; ++index) { table_width += kColumns[index].width; }

    std::string title = "-- session stats, rates in tok/s | " +
                        product::format_pretty_count(snapshot.completed) + " done";
    if (snapshot.failed != 0) {
        title += ", " + product::format_pretty_count(snapshot.failed) + " failed";
    }
    if (snapshot.cancelled != 0) {
        title += ", " + product::format_pretty_count(snapshot.cancelled) + " cancelled";
    }
    if (snapshot.rejected != 0) {
        title += ", " + product::format_pretty_count(snapshot.rejected) + " rejected";
    }
    if (snapshot.running) { title += " | running " + std::to_string(*snapshot.running); }
    if (snapshot.waiting) { title += " | waiting " + std::to_string(*snapshot.waiting); }
    title += ' ';
    if (title.size() < table_width) { title.append(table_width - title.size(), '-'); }

    std::string headings = " ";
    append_left(headings, "", kLabelWidth);
    for (std::size_t index = 0; index < columns; ++index) {
        const Column& column = kColumns[index];
        append_right(headings,
                     index == kDrafterColumn ? drafter_heading(snapshot.speculative_backend)
                                             : std::string(column.heading),
                     column.width);
        if (show_experts && index == kExpertAfter) { append_right(headings, "experts", kExpertWidth); }
    }
    if (show_archive) { append_right(headings, "archive", kArchiveWidth); }

    std::vector<std::string> lines;
    lines.reserve(4);
    lines.push_back(std::string(kBold) + title + std::string(kReset));
    lines.push_back(std::string(kDim) + headings + std::string(kReset));
    lines.push_back(render_row("session", snapshot.session, ngram, show_archive, show_experts));
    // Until the session outgrows the window, the recent row would repeat the session row.
    if (snapshot.completed > snapshot.recent_window) {
        lines.push_back(render_row("last " + std::to_string(snapshot.recent.requests),
                                   snapshot.recent, ngram, show_archive, show_experts));
    }
    return lines;
}

ConsoleStatsPanel::ConsoleStatsPanel(std::shared_ptr<product::TerminalPanel> panel,
                                     bool ngram_enabled)
    : panel_(std::move(panel)) {
    state_.recent_window = kRecentRequests;
    state_.ngram_enabled = ngram_enabled;
}

void ConsoleStatsPanel::set_ngram_enabled(bool enabled) {
    std::lock_guard lock(mutex_);
    state_.ngram_enabled = enabled;
}

void ConsoleStatsPanel::request_done(const GenerationOutcome& outcome) {
    const ConsoleRequestSample sample = make_console_request_sample(outcome);
    Frame frame;
    {
        std::lock_guard lock(mutex_);
        // A cancelled request is no completion (as Metrics::done counts it): it neither adds a sample to the
        // session's rates nor a zero first-token time to its mean.
        if (outcome.finish_reason == FinishReason::Cancelled) {
            ++state_.cancelled;
        } else {
            ++state_.completed;
            if (sample.speculative_backend != SpeculativeBackend::None) {
                state_.speculative_backend = sample.speculative_backend;
            }
            state_.session.add(sample);
            recent_.push_back(sample);
            if (recent_.size() > kRecentRequests) { recent_.pop_front(); }
            state_.recent = {};
            for (const ConsoleRequestSample& entry : recent_) { state_.recent.add(entry); }
        }
        frame = render_locked();
    }
    draw(std::move(frame));
}

void ConsoleStatsPanel::request_failure(const RequestFailure& failure) {
    Frame frame;
    {
        std::lock_guard lock(mutex_);
        if (failure_counts_as_cancelled(failure)) {
            ++state_.cancelled;
        } else {
            ++state_.failed;
        }
        frame = render_locked();
    }
    draw(std::move(frame));
}

void ConsoleStatsPanel::request_rejected(const RequestFailure& failure) {
    Frame frame;
    {
        std::lock_guard lock(mutex_);
        if (failure_counts_as_cancelled(failure)) {
            ++state_.cancelled;
        } else {
            ++state_.rejected;
        }
        frame = render_locked();
    }
    draw(std::move(frame));
}

void ConsoleStatsPanel::runtime(const infernix::RuntimeStats& current) {
    Frame frame;
    {
        std::lock_guard lock(mutex_);
        if (state_.running == current.running_requests && state_.waiting == current.waiting_requests) {
            return;
        }
        state_.running = current.running_requests;
        state_.waiting = current.waiting_requests;
        frame = render_locked();
    }
    draw(std::move(frame));
}

void ConsoleStatsPanel::show() {
    Frame frame;
    {
        std::lock_guard lock(mutex_);
        frame = render_locked();
    }
    draw(std::move(frame));
}

ConsoleStatsSnapshot ConsoleStatsPanel::snapshot() const {
    std::lock_guard lock(mutex_);
    return state_;
}

ConsoleStatsPanel::Frame ConsoleStatsPanel::render_locked() {
    // Without a terminal panel the statistics still accumulate for /metrics?format=json.
    if (!panel_) { return {}; }
    return {++rendered_, render_console_stats_panel(state_)};
}

void ConsoleStatsPanel::draw(Frame frame) {
    if (!panel_ || frame.sequence == 0) { return; }
    // The terminal write (which a console paused by a selection stalls) holds only the drawing lock: the
    // statistics stay readable. Frames reach it out of order at most by a race between two updates, and the older
    // one is then dropped, so the panel always ends at the newest statistics.
    std::lock_guard lock(draw_mutex_);
    if (frame.sequence <= drawn_) { return; }
    drawn_ = frame.sequence;
    panel_->update(std::move(frame.lines));
}

} // namespace infernix::serve
