#pragma once

#include "serve/generation_service.h"
#include "serve/reasoning_store.h"
#include "serve/request_events.h"

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

namespace infernix::serve {

// Fixed-size request aggregates. Runtime counters remain owned and published by Engine.
class Metrics {
public:
    void configure(std::string model, const EngineOptions& options, const MemorySummary& memory,
                   RuntimeStats baseline);
    void first_token(const GenerationFirstTokenObservation& observation);
    // `wall_seconds`: the whole request, from the server taking it to its settlement (hosted-tool waits
    // included); absent when the start is unknown.
    void done(const GenerationOutcome& outcome, std::optional<double> wall_seconds = std::nullopt);
    // A request refused before generation: rejected, or cancelled when its client left during preparation
    // (every summary counts a disconnect as cancelled).
    void rejected(const RequestFailure& failure);
    void failed(bool cancelled);
    void response_failed();
    // A Chat Completions request's assistant messages sent without reasoning, and those restored
    // (--restore-reasoning).
    void reasoning(const ReasoningRestore& counts);
    [[nodiscard]] std::string render(const RuntimeStats& runtime, bool ready) const;

    struct RequestCounts {
        std::uint64_t completed         = 0;
        std::uint64_t cancelled         = 0;
        std::uint64_t failed            = 0;
        std::uint64_t rejected          = 0;
        std::uint64_t response_failures = 0;
    };
    [[nodiscard]] RequestCounts counts() const;
    [[nodiscard]] double start_time_seconds() const noexcept { return start_seconds_; }

private:
    struct Histogram {
        // Disjoint bins while recording; cumulative buckets are produced only when scraped.
        std::array<std::uint64_t, 21> bins{};
        double sum = 0.0;
        void observe(double seconds);
    };

    struct Requests {
        std::uint64_t completed         = 0;
        std::uint64_t cancelled         = 0;
        std::uint64_t failed            = 0;
        std::uint64_t rejected          = 0;
        std::uint64_t response_failures = 0;
        ReasoningRestore reasoning;
        std::uint64_t tool_arguments_unwrapped = 0;
        std::uint64_t tool_required_arguments_missing = 0;
        std::uint64_t tool_notation_calls             = 0;
        std::uint64_t tool_repeated_call_text         = 0;
        std::uint64_t repeated_answer_text            = 0;
        std::array<std::uint64_t, 3> constraint_outcomes{};
        std::array<std::uint64_t, 3> constraint_cache{};
        double constraint_prepare_seconds     = 0;
        double constraint_compile_seconds     = 0;
        double constraint_wait_seconds        = 0;
        double constraint_mask_seconds        = 0;
        double constraint_matcher_seconds     = 0;
        std::uint64_t constraint_positions    = 0;
        std::uint64_t constraint_upload_bytes = 0;
        Histogram ttft;
        Histogram duration;
        Histogram wall; // whole request wall time, hosted-tool waits included
        Histogram queue;
        Histogram output_pause; // GenerationTimings::max_output_gap_seconds, when observed
    };

    std::string model_;
    EngineOptions options_;
    MemorySummary memory_;
    RuntimeStats baseline_;
    double start_seconds_ = 0.0;
    mutable std::mutex mutex_;
    Requests requests_;
};

} // namespace infernix::serve
