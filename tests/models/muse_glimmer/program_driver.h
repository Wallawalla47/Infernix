#pragma once

// Drives a Muse Glimmer Program as the Engine does, without its scheduler: bind, prompt calls, rounds over chosen rows.

#include "models/muse_glimmer/program/program.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::muse_glimmer::testing {

// `spec` for the trunk's artifact: with 8-bit weights the 4-bit activations of the NVFP4 ones do not apply.
inline ProgramSpec fitted(const TextTrunk& trunk, ProgramSpec spec) {
    spec.weights = trunk.weights();
    if (spec.weights == WeightPrecision::Q8G128) { spec.terms = spec.head_terms = false; }
    return spec;
}

// Masks that follow the path, as a grammar's do: no token of the remainder (mod 8) of either token before it.
class PathMasks final : public runtime::TokenMaskProvider {
public:
    struct Row {
        bool ruled = false;
        std::array<TokenId, 2> last{}; // the committed text's last two tokens, the last one first
    };
    std::vector<Row> rows;

    [[nodiscard]] bool constrained(std::size_t row) const noexcept override { return rows[row].ruled; }
    [[nodiscard]] runtime::MaskFill fill(std::size_t row, std::span<const TokenId> drafts, std::span<const std::uint8_t> parents,
                                         std::span<std::uint32_t> words, std::span<const std::uint32_t*>) override {
        if (drafts.size() >= runtime::kMaskedNodes) { throw std::logic_error("more drafts than a grammar's masks reach"); } // as GrammarSession
        const std::size_t stride = words.size() / (drafts.size() + 1);
        const auto parent        = [&](std::size_t p) { return parents.empty() ? p - 1 : std::size_t{parents[p - 1]}; };
        for (std::size_t p = 0; p <= drafts.size(); ++p) {
            const TokenId first  = p == 0 ? rows[row].last[0] : drafts[p - 1];
            const TokenId second = p == 0 ? rows[row].last[1] : parent(p) == 0 ? rows[row].last[0] : drafts[parent(p) - 1];
            const std::uint32_t refused = 0x01010101U << (first % 8) | 0x01010101U << (second % 8);
            std::fill_n(words.begin() + static_cast<std::ptrdiff_t>(p * stride), stride, ~refused);
        }
        return {.written = (std::uint64_t{2} << drafts.size()) - 1U};
    }
    void uploaded(std::size_t, std::size_t) noexcept override {}
};

struct Request {
    std::vector<TokenId> ids;
    bool ruled = false; // its tokens under PathMasks
    std::uint32_t tokens = 0; // to generate
    ResolvedSamplingParameters sampling;
    TokenConstraint constraint;
    std::vector<TokenId> readout_tokens;
    std::vector<TokenId> header; // PreparedPromptData::reply_header, for prompt-headers
    std::vector<TokenId> recipient; // proposal following a forced close

    std::vector<TokenId> out;
    std::size_t first = 0; // the tokens its prompt's last call gave
    std::uint32_t reused = 0;
    std::uint64_t rounds = 0, drafted = 0, accepted = 0, plain = 0; // plain: its rounds without a draft
    std::uint64_t copies = 0, copied = 0; // rounds that verified a copy, and the copied tokens they accepted
    std::uint64_t recalled = 0;           // of those tokens, the ones from the session's archive
    std::uint64_t trees = 0, sides = 0, copy_trees = 0, copy_sides = 0; // tree rounds, and those a side path won
    std::vector<ConstrainedDraw> draws;   // a step-constrained request's
    std::optional<PromptReadout> readout; // with readout_tokens
    std::optional<RequestBasePlan> base;
    SequenceHandle sequence;
    double last_call = 0; // seconds of the prompt's last call, with the first token's draw
    [[nodiscard]] bool done() const noexcept { return out.size() >= tokens; }
};

class Driver {
public:
    Driver(Program& program, const Frontend& frontend) : program_(program), frontend_(frontend) {}

    std::unique_ptr<runtime::speculative::NgramArchive::Request> archived; // what its session keeps of the last one started with an archive

    // Binds the request to `lane` from the best cached prefix (`reuse`) or the root, and computes its first token.
    // `archive`: it may copy from its one session.
    void start(Request& r, std::uint32_t lane, bool reuse = false, runtime::speculative::NgramArchive* archive = nullptr) {
        runtime::ResolvedExecutionOptions options;
        options.requested_output_tokens = r.tokens;
        options.allow_prefix_reuse      = reuse;
        options.sampling                = r.sampling;
        options.constraint              = r.constraint;
        options.readout_tokens          = r.readout_tokens;
        auto prompt = frontend_.prepare_tokens(r.ids);
        if (archive != nullptr) { archived = prompt.bind_ngram(*archive, {.key = "session"}); }
        if (!r.header.empty() || !r.recipient.empty()) {
            auto data          = std::move(prompt).take();
            data->reply_header = r.header;
            data->answer_header = r.recipient;
            prompt             = PreparedPrompt(std::move(data));
        }
        r.base.emplace(program_.plan_request(std::move(prompt), options));
        SourceCandidate source;
        if (reuse) { source = program_.hybrid_sources(*r.base, nullptr).front(); }
        r.reused = source.reused_tokens;
        bind(r, lane, source, nullptr);
        prefill(r);
    }

    // Binds the requests to lanes 0, 1, ... from the root (or, with `reuse`, the best cached prefix) and computes their first tokens in one
    // prompt call.
    void start_group(std::span<Request* const> rows, bool reuse = false) {
        std::vector<SequenceHandle> sequences;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            Request& r = *rows[i];
            runtime::ResolvedExecutionOptions options;
            options.requested_output_tokens = r.tokens;
            options.sampling                = r.sampling;
            options.readout_tokens          = r.readout_tokens;
            options.allow_prefix_reuse      = reuse;
            r.base.emplace(program_.plan_request(frontend_.prepare_tokens(r.ids), options));
            SourceCandidate source;
            if (reuse) { source = program_.hybrid_sources(*r.base, nullptr).front(); }
            r.reused = source.reused_tokens;
            bind(r, static_cast<std::uint32_t>(i), source, nullptr);
            if (i != 0 && !program_.prefill_joins(sequences, r.sequence)) { throw std::runtime_error("a short prompt may not join"); }
            const std::array<ExecutionUnit, 1> unit{{{r.sequence, ExecutionUnitKind::Prefill, 1}}};
            if (!program_.reserve_units(unit)) { throw std::runtime_error("no pages for a prompt call"); }
            sequences.push_back(r.sequence);
        }
        auto progress = program_.advance_prefill_group(sequences);
        for (std::size_t i = 0; i < rows.size(); ++i) { rows[i]->readout = std::move(progress.lanes[i].readout); }
        commit(std::move(*progress.pending), rows);
    }

    // One round of every unfinished row.
    void round(std::span<Request* const> rows) {
        std::vector<SequenceHandle> sequences;
        std::vector<runtime::RoundBudget> budgets;
        std::vector<Request*> live;
        std::vector<ExecutionUnit> units;
        for (Request* r : rows) {
            if (r->done()) { continue; }
            live.push_back(r);
            sequences.push_back(r->sequence);
            budgets.push_back({.generated_tokens_remaining = r->tokens - static_cast<std::uint32_t>(r->out.size())});
            units.push_back({r->sequence, ExecutionUnitKind::Decode, 1});
        }
        if (!program_.reserve_units(units)) { throw std::runtime_error("no pages for a round"); }
        PathMasks masks = rules(live);
        commit(program_.decode(sequences, budgets, nullptr, ruled(live) ? &masks : nullptr), live);
    }

    void finish(Request& r) {
        auto result = program_.finish(r.sequence);
        r.draws     = std::move(result.constrained_draws);
        r.copies    = result.speculative.ngram_rounds;
        r.copied    = result.speculative.ngram_accepted_tokens;
        r.recalled  = result.speculative.ngram_archive_accepted_tokens;
        r.trees = result.speculative.tree_rounds, r.sides = result.speculative.tree_side_rounds;
        r.copy_trees = result.speculative.ngram_tree_rounds, r.copy_sides = result.speculative.ngram_tree_side_rounds;
    }

    void run(std::span<Request* const> rows) {
        while (std::ranges::any_of(rows, [](const Request* r) { return !r->done(); })) { round(rows); }
        for (Request* r : rows) { finish(*r); }
    }

    // Pauses the row and resumes it on `lane`, recomputing its state.
    void replay(Request& r, std::uint32_t lane) {
        if (!program_.start_pause(r.sequence)) { throw std::runtime_error("the pause was refused"); }
        auto paused = program_.poll_context({});
        if (!paused.paused) { throw std::runtime_error("no paused state"); }
        ResumeState state = std::move(*paused.paused);
        bind(r, lane, {}, &state);
        while (!program_.advance_replay(r.sequence).complete) {}
        if (r.out.empty()) { prefill(r); }
    }

private:
    static bool ruled(std::span<Request* const> rows) {
        return std::ranges::any_of(rows, [](const Request* r) { return r->ruled; });
    }
    static PathMasks rules(std::span<Request* const> rows) {
        PathMasks masks;
        for (const Request* r : rows) {
            const auto from_end = [&](std::size_t n) { return n <= r->out.size() ? r->out[r->out.size() - n] : r->ids[r->ids.size() - (n - r->out.size())]; };
            masks.rows.push_back({r->ruled, {from_end(1), from_end(2)}});
        }
        return masks;
    }
    void bind(Request& r, std::uint32_t lane, const SourceCandidate& source, ResumeState* resume) {
        const auto bound = program_.start_binding(*r.base, {lane}, source, resume, ExecutionUnitKind::Prefill, 1);
        if (!bound) { throw std::runtime_error("the lane could not be bound"); }
        r.sequence = program_.poll_context({}).sequence.value();
    }
    void prefill(Request& r) {
        for (;;) {
            const std::array<ExecutionUnit, 1> unit{{{r.sequence, ExecutionUnitKind::Prefill, 1}}};
            if (!program_.reserve_units(unit)) { throw std::runtime_error("no pages for a prompt call"); }
            const auto began = std::chrono::steady_clock::now();
            Request* const row = &r;
            PathMasks masks    = rules({&row, 1});
            auto progress      = program_.advance_prefill(r.sequence, nullptr, r.ruled ? &masks : nullptr);
            if (!progress.complete) { continue; }
            commit(std::move(*progress.pending), {&row, 1});
            r.first     = r.out.size();
            r.readout   = std::move(progress.readout);
            r.last_call = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            return;
        }
    }
    void commit(PendingBatch&& batch, std::span<Request* const> rows) {
        std::vector<runtime::CommitDecision> decisions;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (batch.row_failure(i) != runtime::PendingRowFailure::None) { throw std::runtime_error("a row failed"); }
            const auto counts   = batch.row_counts();
            const auto licensed = counts.empty() ? 1U : static_cast<std::uint32_t>(counts[i]);
            const auto accepted = std::min(licensed, rows[i]->tokens - static_cast<std::uint32_t>(rows[i]->out.size()));
            const auto got      = batch.tokens().subspan(i * batch.row_stride(), accepted);
            rows[i]->out.insert(rows[i]->out.end(), got.begin(), got.end());
            decisions.push_back({.accepted_tokens = accepted, .terminal = rows[i]->done()});
        }
        const auto done = program_.commit(std::move(batch), decisions, runtime::CommitObservation::AllRows);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& counters = done.rows[i].speculative_counters;
            rows[i]->rounds      = counters.rounds;
            rows[i]->drafted     = counters.drafted_tokens;
            rows[i]->accepted    = counters.accepted_tokens;
            rows[i]->plain       = counters.fallback_steps;
        }
    }

    Program& program_;
    const Frontend& frontend_;
};

} // namespace infernix::models::muse_glimmer::testing
