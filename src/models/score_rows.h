#pragma once

// A scored window's numbers from its FP32 logits rows on the host: the target's log probability, the ranked tokens and the
// candidates' (ScoreResult). A row is worked on by one thread, in one fixed order, so its numbers do not depend on how many threads
// share the rows; the rows of a tile are shared among several, while the device computes and copies the next tile. One thread took
// about a millisecond a row of 200,058 values, longer than the device took for the row's whole forward.

#include "core/host_worker_pool.h"
#include "infernix/types.h"
#include "models/score_logits.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models {

struct ScoredRow {
    // A NaN or +infinity logit is a failed forward: the row would poison the normalizer and the ordering (a masked -infinity is fine,
    // DR-572). A row with every entry masked has no distribution to normalize (RX-955).
    enum class Fault : std::uint8_t { None, NonFinite, Masked };

    Fault fault   = Fault::None;
    float logprob = 0.0F;
    std::vector<TokenId> top_ids;
    std::vector<float> top_logprobs;
    std::vector<float> candidate_logprobs;
};

// `out`'s vectors are reused. `ids`: the caller's scratch.
inline void score_row(std::span<const float> row, TokenId target, std::uint32_t top_k, std::span<const TokenId> candidates, ScoredRow& out,
                      std::vector<TokenId>& ids) {
    out.fault = ScoredRow::Fault::None;
    out.top_ids.clear();
    out.top_logprobs.clear();
    out.candidate_logprobs.clear();
    bool any_finite = false;
    for (const float v : row) {
        if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
            out.fault = ScoredRow::Fault::NonFinite;
            return;
        }
        any_finite = any_finite || std::isfinite(v);
    }
    if (!any_finite) {
        out.fault = ScoredRow::Fault::Masked;
        return;
    }
    // log1p of the sum beside the maximum: a near-certain token keeps its tiny log-probability (DR-613).
    const LogNormalizer norm = log_normalizer(row);
    const auto logprob       = [&](TokenId id) { return static_cast<float>(norm.logprob(row[static_cast<std::size_t>(id)])); };
    out.logprob              = logprob(target);
    if (top_k != 0) {
        ids.resize(row.size());
        std::iota(ids.begin(), ids.end(), TokenId{0});
        std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](TokenId a, TokenId b) {
            const float x = row[static_cast<std::size_t>(a)], y = row[static_cast<std::size_t>(b)];
            return x > y || (x == y && a < b);
        });
        out.top_ids.assign(ids.begin(), ids.begin() + top_k);
        for (const TokenId id : out.top_ids) { out.top_logprobs.push_back(logprob(id)); }
    }
    for (const TokenId id : candidates) { out.candidate_logprobs.push_back(logprob(id)); }
}

// Two tiles of rows in the caller's memory: the threads work on one while the caller fills the other. Results leave in row order.
class ScoreRows {
public:
    static constexpr std::size_t kTileRows = 32;

    // `memory`: 2 x kTileRows x vocabulary values. `who` begins an error's text.
    ScoreRows(std::string who, float* memory, std::size_t vocabulary, unsigned threads)
        : who_(std::move(who)), memory_(memory), vocabulary_(vocabulary), threads_(std::max(1U, threads)), workers_(threads_, threads_),
          rows_(kTileRows), scratch_(threads_) {}
    ~ScoreRows() { drop(); }
    ScoreRows(const ScoreRows&)            = delete;
    ScoreRows& operator=(const ScoreRows&) = delete;

    // Where the caller writes the next tile's rows, one after another. The threads may still work on the tile before.
    [[nodiscard]] float* next() noexcept { return memory_ + filling_ * kTileRows * vocabulary_; }

    // The rows just written: scored positions `first` to `first + count - 1`, whose tokens are `targets`. Appends the tile before
    // them to `out`. `targets` and `options` are read until those rows are taken.
    void start(std::uint32_t first, std::span<const TokenId> targets, const ScoreOptions& options, ScoreResult& out) {
        if (targets.empty() || targets.size() > kTileRows) { throw std::logic_error("score rows: a tile of another size"); }
        take(out);
        values_  = next();
        filling_ ^= 1U;
        first_   = first;
        count_   = targets.size();
        targets_ = targets;
        options_ = &options;
        claimed_.store(0, std::memory_order_relaxed);
        const auto tasks = std::min<std::size_t>(threads_, count_);
        for (std::size_t t = 0; t < tasks; ++t) {
            running_[t] = workers_.submit([this, t] {
                for (std::size_t i = claimed_.fetch_add(1); i < count_; i = claimed_.fetch_add(1)) {
                    const std::size_t each = options_->candidates_per_position;
                    score_row({values_ + i * vocabulary_, vocabulary_}, targets_[i], options_->top_k,
                              std::span(options_->candidates).subspan((first_ + i) * each, each), rows_[i], scratch_[t]);
                }
            });
            ++submitted_;
        }
    }

    // Appends the rows that were started and not taken, in order.
    void take(ScoreResult& out) {
        const std::size_t count = count_;
        wait();
        for (std::size_t i = 0; i < count; ++i) {
            const ScoredRow& row = rows_[i];
            if (row.fault == ScoredRow::Fault::NonFinite) { throw std::runtime_error(who_ + ": the model produced a non-finite logit"); }
            if (row.fault == ScoredRow::Fault::Masked) { throw std::runtime_error(who_ + ": the model produced a row with no finite logit"); }
            out.logprobs.push_back(row.logprob);
            out.top_ids.insert(out.top_ids.end(), row.top_ids.begin(), row.top_ids.end());
            out.top_logprobs.insert(out.top_logprobs.end(), row.top_logprobs.begin(), row.top_logprobs.end());
            out.candidate_logprobs.insert(out.candidate_logprobs.end(), row.candidate_logprobs.begin(), row.candidate_logprobs.end());
            if (logits_ < options_->logits_positions.size() && options_->logits_positions[logits_] == first_ + i) {
                out.logits.insert(out.logits.end(), values_ + i * vocabulary_, values_ + (i + 1) * vocabulary_);
                ++logits_;
            }
        }
    }

    // Forgets what was started: a window that ends early, or starts over.
    void drop() noexcept {
        try {
            wait();
        } catch (...) {} // the rows are not wanted, nor is why one of them failed
        logits_ = 0;
    }

private:
    void wait() {
        const auto tasks = std::span(running_).first(std::exchange(submitted_, 0U));
        for (auto& task : tasks) { task.wait(); } // every one, before the first that failed throws
        count_ = 0;
        for (auto& task : tasks) { task.get(); }
    }

    std::string who_;
    float* memory_;
    std::size_t vocabulary_;
    unsigned threads_;
    HostWorkerPool workers_;
    std::vector<ScoredRow> rows_;
    std::vector<std::vector<TokenId>> scratch_; // by task
    // Each accepted task has a slot before enqueue. A failure submitting the next task leaves drop() able to join all of them.
    std::array<std::future<void>, kTileRows> running_;
    std::size_t submitted_ = 0;
    std::atomic<std::size_t> claimed_{0};
    std::size_t filling_ = 0;
    // The tile the threads work on.
    const float* values_ = nullptr;
    std::uint32_t first_ = 0;
    std::size_t count_   = 0;
    std::span<const TokenId> targets_;
    const ScoreOptions* options_ = nullptr;
    std::size_t logits_          = 0; // of ScoreOptions::logits_positions, taken
};

} // namespace infernix::models
