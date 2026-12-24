#pragma once

// Session statistics panel pinned beneath the scrolling operational console log. It aggregates the
// same completed-request measurements the `req#N done` records print, over the whole session and
// over the most recent requests, and redraws product::TerminalPanel after every change. The
// aggregates also feed `session_stats` in GET /metrics?format=json, so they accumulate without a
// terminal panel too (a null panel draws nothing).

#include "serve/request_events.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace infernix::product {
class TerminalPanel;
}

namespace infernix::serve {

// One completed request's contribution. Speculative totals from the Engine include n-gram rounds;
// the model fields here are the remainder (MTP or DFlash drafting), so the two sources never double
// count.
struct ConsoleRequestSample {
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    double ttft_seconds                    = 0.0;
    std::uint64_t prompt_tokens            = 0;
    std::uint64_t cache_hit_tokens         = 0;
    std::uint64_t computed_prefill_tokens  = 0;
    double prefill_seconds                 = 0.0;
    std::uint64_t decode_tokens            = 0;
    // The request's share of each batched decode round, and the full elapsed time of those rounds;
    // their sums give aggregate decode throughput and the time-weighted mean decode batch size.
    double decode_seconds                  = 0.0;
    double decode_round_seconds            = 0.0;
    std::uint64_t model_rounds             = 0;
    std::uint64_t model_drafted_tokens     = 0;
    std::uint64_t model_accepted_tokens    = 0;
    std::uint64_t ngram_rounds             = 0;
    std::uint64_t ngram_drafted_tokens     = 0;
    std::uint64_t ngram_accepted_tokens    = 0;
    std::uint64_t archive_drafted_tokens   = 0;
    std::uint64_t archive_accepted_tokens  = 0;
    // Qwen3.8-Flash-Next: routed-expert lookups and those the VRAM expert cache served.
    std::uint64_t routed_experts           = 0;
    std::uint64_t vram_expert_hits         = 0;
};

[[nodiscard]] ConsoleRequestSample make_console_request_sample(const GenerationOutcome& outcome);

// Sums over a set of completed requests. Rates and ratios are formed from the sums, so each request
// weighs by its tokens and time rather than counting as one equal vote.
struct ConsoleStatsTotals {
    std::uint64_t requests = 0;
    std::uint64_t ttft_samples = 0; // requests that reached a first token; the mean is over these
    ConsoleRequestSample sum;

    void add(const ConsoleRequestSample& sample) noexcept;
};

struct ConsoleStatsSnapshot {
    std::uint64_t completed = 0;
    std::uint64_t failed    = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t rejected  = 0;
    std::optional<std::uint32_t> running;
    std::optional<std::uint32_t> waiting;
    std::size_t recent_window = 0;
    // Model drafter that produced the speculative columns; None until a request used one.
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    // The server runs n-gram drafting; without it the n-gram and archive columns are omitted.
    bool ngram_enabled = false;
    ConsoleStatsTotals session;
    ConsoleStatsTotals recent;
};

// Pure rendering of the panel rows; the terminal fits them to its width.
[[nodiscard]] std::vector<std::string>
render_console_stats_panel(const ConsoleStatsSnapshot& snapshot);

class ConsoleStatsPanel {
public:
    static constexpr std::size_t kRecentRequests = 10;

    ConsoleStatsPanel(std::shared_ptr<product::TerminalPanel> panel, bool ngram_enabled);

    // Once the Engine has resolved its options: --ngram-draft-tokens auto, and --spec auto by itself, choose there.
    void set_ngram_enabled(bool enabled);

    void request_done(const GenerationOutcome& outcome);
    void request_failure(const RequestFailure& failure);
    void request_rejected(const RequestFailure& failure);
    void runtime(const infernix::RuntimeStats& current);
    void show();

    [[nodiscard]] ConsoleStatsSnapshot snapshot() const;

private:
    // Renders the panel under mutex_ and returns its lines with their sequence number; draw() writes them to the
    // terminal outside mutex_, so snapshot() (/metrics?format=json) never waits on a stalled console.
    struct Frame {
        std::uint64_t sequence = 0;
        std::vector<std::string> lines;
    };
    [[nodiscard]] Frame render_locked();
    void draw(Frame frame);

    std::shared_ptr<product::TerminalPanel> panel_;
    mutable std::mutex mutex_;
    ConsoleStatsSnapshot state_;
    std::deque<ConsoleRequestSample> recent_;
    std::uint64_t rendered_ = 0; // frames rendered (mutex_)
    std::mutex draw_mutex_;      // one writer at a time; a frame older than the last drawn is dropped
    std::uint64_t drawn_ = 0;    // the newest frame drawn (draw_mutex_)
};

} // namespace infernix::serve
