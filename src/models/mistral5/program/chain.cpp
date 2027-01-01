#include "models/mistral5/program/program.h"

#include "infernix/ops/argmax.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/certified_head.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/vocabulary_filter.h"
#include "infernix/ops/vocabulary_rejection.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/top_logprobs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5 {

SparseMqaCall Program::draft_call(std::span<const SequenceHandle> rows, int shift, int width) {
    // Only an uncached single lane can use identity draft pages.
    // Shared pages follow the trunk table even with one active lane.
    if (!identity_drafts()) { return page_call(rows, shift, width); }
    const int start = static_cast<int>(lane(rows.front()).processed) + shift;
    if (start < 0 || width < 1 || start + width > plan_.context) {
        throw std::logic_error("Mistral 5 draft history range");
    }
    const auto absolute = plan_.positions.bind(backing_);
    const auto pages = absolute.slice(0, 0, plan_.pages_per_lane).view({plan_.pages_per_lane, 1});
    const auto positions = absolute.slice(0, start, width);
    return {.batch = {.block_tables = pages, .table_rows = absolute.slice(0, 0, 1), .positions = positions,
                      .batch = 1, .width = width, .context_bound = start + width},
            .index_tables = pages, .index_slots = positions, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
}

// Input t supplies the successor embedding of hidden[t-1]. At a
// committed frontier N, draft rows [0,N-1) are valid and carry contains
// hidden[N-1]. Later provisional rows are overwritten before any use.
void Program::record_history(SequenceHandle s, int offset, int width, bool first_ready, Tensor embedded, int at) {
    const int start = static_cast<int>(lane(s).processed) + at;
    const auto stream = device_.stream;
    auto carry = plan_.carry.bind(backing_).slice(1, static_cast<int>(s.lane), 1);
    const auto hidden = prompt_rows(PromptRows::Hidden, offset + width).slice(1, offset, width);
    // Proposal zero already stored the true predecessor/anchor pair.
    // Every later proposal used a draft hidden, even when its ID matched.
    const int skip = (start == 0 || first_ready) ? 1 : 0;
    const int n = width - skip;
    if (n && skip && start && !offset && !embedded.data && !histories_.empty() &&
        width - 2 < static_cast<int>(histories_.size())) {
        histories_[width - 2].launch(stream);
        return;
    }
    if (n) {
        auto previous = hidden.slice(1, 0, n);
        if (!skip) {
            previous = prompt_rows(PromptRows::Previous, n);
            CUDA_CHECK(cudaMemcpyAsync(previous.data, carry.data, carry.bytes(), cudaMemcpyDeviceToDevice, stream));
            if (n > 1) {
                CUDA_CHECK(cudaMemcpyAsync(previous.slice(1, 1, n - 1).data, hidden.data,
                                           (n - 1) * carry.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
        }
        const auto ids = plan_.ids.bind(backing_).slice(0, offset + skip, n);
        auto embedding = embedded.data ? embedded.slice(1, skip, n) : prompt_rows(PromptRows::Embeddings, n);
        if (!embedded.data) { ops::embedding(ids, model_.embedding, embedding, stream); }
        mtp_history(model_.draft->stem, embedding, previous, *state_.draft, draft_call({&s, 1}, at + skip - 1, n),
                    main_, stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(carry.data, hidden.slice(1, width - 1, 1).data, carry.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
}

void Program::store_pairs(const SparseMqaCall& pairs, int width, int offset) {
    const int n = width - 1;
    const auto stream = device_.stream;
    const auto hidden = plan_.hidden.bind(backing_).slice(1, offset, width);
    auto embedding = plan_.embeddings.bind(backing_).slice(1, 0, n);
    ops::embedding(plan_.ids.bind(backing_).slice(0, offset + 1, n), model_.embedding, embedding, stream);
    mtp_history(model_.draft->stem, embedding, hidden.slice(1, 0, n), *state_.draft, pairs, main_, stream);
    if (plan_.lanes > 1) { return; } // copy to the actual lane after replay
    const auto carry = plan_.carry.bind(backing_).slice(1, 0, 1);
    CUDA_CHECK(cudaMemcpyAsync(carry.data, hidden.slice(1, n, 1).data, carry.bytes(), cudaMemcpyDeviceToDevice, stream));
}

// A round's small results, at the front of results_. Returns with the device idle.
void Program::read_results(std::span<const PinnedResult> results) {
    store_pinned_group(results, device_.stream);
    sync();
}

int Program::propose_ahead(SequenceHandle s, int drafts, std::span<const PinnedUpload> inputs) {
    const auto stream = device_.stream;
    const auto target = page_call({&s, 1}, 0, drafts + 1, true, 0, 0, inputs);
    staged_columns_ = true; // the columns of every narrower verification are its first ones
    const auto& request = lane(s).depth;
    const bool logarithm = model_.draft->proposal && model_.draft->proposal->screen;
    const int variants = plan_.context > 2048 ? 2 : 1, stages = plan_.stages();
    proposed_ = 0;
    proposal_ms_ = 0;
    for (int stage = 0; stage < stages; ++stage) {
        const int from = proposed_, to = proposal_end(stage, drafts);
        if (stage && !depth_policy_.extend(request, std::span(odds_).first(from), to - from, proposal_ms_)) { break; }
        const auto start = std::chrono::steady_clock::now();
        if (!proposals_.empty()) {
            proposals_.at(stage * variants + (target.batch.context_bound > 2048)).launch(stream);
        } else {
            (void)propose(target, false, from, to);
        }
        if (cache_) { cache_->release_loads(); }
        // Each step writes the head of a column, as a logarithm when
        // its head is screened. The proposal stored them in results_.
        constexpr int pitch = 4;
        sync();
        const auto* words = reinterpret_cast<const float*>(results_->data());
        for (int i = from; i < to; ++i) {
            const float word = words[pitch * (i - from)];
            odds_[i] = std::clamp(logarithm ? std::exp(word) : word, 0.0F, 1.0F);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (stage) { depth_policy_.extended(to - from, ms); }
        proposal_ms_ += ms;
        proposed_ = to;
        // The target draws one token after the verified prefix. When that
        // token looks like the end of the turn, omit later proposal stages.
        const auto stop = std::find(proposed_ids() + from, proposed_ids() + to, lane(s).source->turn_end);
        if (stop != proposed_ids() + to) {
            const auto before = static_cast<int>(stop - proposed_ids());
            if (!before) { return 0; }
            return std::min(before, depth_policy_.choose(request, std::span(odds_).first(proposed_), proposal_ms_));
        }
    }
    return depth_policy_.choose(request, std::span(odds_).first(proposed_), proposal_ms_);
}

int Program::propose(const SparseMqaCall& target, bool runners, int from, int to) {
    const int batch = target.batch.batch;
    const int width = target.batch.width, drafts = width - 1, columns = batch * width;
    const int vocab = model_.head.n;
    const auto stream = device_.stream;
    const auto data = plan_.acceptance.bind(backing_);
    const auto extents = data.slice(0, 0, batch), frontiers = data.slice(0, batch, batch),
               anchors = data.slice(0, 2 * batch, batch);
    const auto positions = plan_.locations.bind(backing_);
    const auto physical = plan_.append.bind(backing_);
    const bool identity = identity_drafts();
    const auto pages = identity ? plan_.positions.bind(backing_).slice(0, 0, plan_.pages_per_lane)
                                               .view({plan_.pages_per_lane, 1})
                                : target.batch.block_tables;
    auto previous = plan_.lanes == 1 ? plan_.carry.bind(backing_)
                                     : plan_.previous.bind(backing_).slice(1, 0, batch);
    auto ids = plan_.ids.bind(backing_).slice(0, 0, columns);
    auto embedding = plan_.embeddings.bind(backing_).slice(1, 0, batch);
    auto next = plan_.draft_hidden.bind(backing_);
    auto logits = plan_.logits.bind(backing_).slice(1, 0, columns);
    const auto& indexed = model_.draft->proposal;
    const int rows = indexed ? indexed->weight.n : vocab;
    // The proposal is dead before target verification. Pack its
    // columns contiguously in the front of the target logit tile.
    Tensor proposal(logits.data, DType::FP32, {rows, batch});
    auto winners = plan_.winners.bind(backing_).slice(0, 0, columns);
    auto offered = batch == 1 ? ids.slice(0, 1, drafts)
                              : plan_.draft_ids.bind(backing_).slice(0, 0, batch * drafts);
    auto token = anchors;
    if (!to) { to = drafts; }
    if (from < 0 || to > drafts || from >= to || (batch > 1 && (from || to < drafts))) {
        throw std::invalid_argument("invalid Mistral 5 draft stage");
    }
    if (from) { // the last stage's token and hidden state
        token = offered.slice(0, from - 1, 1);
        previous = next.slice(1, (from - 1) % 2, 1);
    }
    const auto beside = experts_beside();
    for (int i = from; i < to; ++i) {
        ops::embedding(token, model_.embedding, embedding, stream);
        auto hidden = next.slice(1, i % 2 * batch, batch);
        const auto location = positions.slice(0, columns + i * batch, batch);
        const auto slots = identity ? location : physical.slice(0, columns + i * batch, batch);
        const SparseMqaCall step{
            .batch = {.block_tables = pages, .table_rows = target.batch.table_rows, .positions = location,
                      .batch = batch, .width = 1, .context_bound = target.batch.context_bound},
            .index_tables = pages, .index_slots = slots, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
        draft_forward(*model_.draft, embedding, previous, *state_.draft, step,
                      model_.expert_activation, hidden, main_, stream, &beside);
        const bool screened = indexed && indexed->screen;
        if (indexed && !screened) {
            ops::projection_fp32(hidden, indexed->weight, proposal, stream);
            if (model_.bf16_logits) { ops::round_bf16_in_place(proposal, stream); }
        } else if (!indexed) {
            vocabulary_logits(model_, hidden, proposal, main_, stream);
        }
        // Argmax returns one packed column per active row. The
        // verifier consumes all proposals of row b contiguously.
        const bool strided = batch > 1 && drafts > 1;
        token = strided ? winners.slice(0, 0, batch) : offered.slice(0, i, batch);
        if (runners) {
            auto best = plan_.runner_ids.bind(backing_).slice(1, i, 1);
            auto scores = plan_.runner_scores.bind(backing_).slice(1, i, 1);
            if (screened) {
                Tensor unused;
                WorkspaceArena work(plan_.sample.bind(backing_));
                ops::screened_head_top(hidden, indexed->weight, *indexed->screen, rows, {}, best, scores,
                                       {}, unused, work, stream);
            } else {
                ops::top_logprobs(proposal, rows, best, scores, stream);
            }
            auto ranked = best.view({4});
            if (indexed) {
                ops::proposal_remap_token_ids(ranked, static_cast<const std::int32_t*>(indexed->ids.data), rows, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(token.data, ranked.data, sizeof(int), cudaMemcpyDeviceToDevice, stream));
        } else if (plan_.sampled_drafts) {
            // The verification tile has at least twice as many columns
            // as this step. Pack both top-four outputs beyond its head.
            constexpr int ranks = 4, support = ops::kSparseSpeculativeCandidates;
            auto* tail = static_cast<float*>(logits.data) + vocab * batch;
            Tensor best(tail, DType::I32, {ranks, batch});
            Tensor scores(tail + ranks * batch, DType::FP32, {ranks, batch});
            Tensor unused;
            if (screened) {
                WorkspaceArena work(plan_.sample.bind(backing_));
                ops::screened_head_top(hidden, indexed->weight, *indexed->screen, rows, {}, best, scores,
                                       {}, unused, work, stream);
            } else {
                ops::top_logprobs(proposal, rows, best, scores, stream);
            }
            const auto ids_by_row = plan_.draft_candidates.bind(backing_);
            const auto probabilities = plan_.draft_q.bind(backing_);
            const int offset = strided ? batch * drafts : i;
            auto candidates = ids_by_row.slice(1, offset, batch);
            auto q = probabilities.slice(1, offset, batch);
            const auto* configs = static_cast<const ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
            const auto* mapping = indexed ? static_cast<const std::int32_t*>(indexed->ids.data) : nullptr;
            ops::speculative_sample_sparse_drafts(best, scores, mapping, configs, location, i, token,
                                                  candidates, q, unused, stream);
            if (strided) {
                // Each packed column is 16 words. Preserve its complete
                // normalized law at the same (lane, depth) as its draw.
                constexpr auto bytes = support * sizeof(int);
                for (const auto& plane : {ids_by_row, probabilities}) {
                    CUDA_CHECK(cudaMemcpy2DAsync(plane.slice(1, i, 1).data, drafts * bytes,
                                                 plane.slice(1, offset, batch).data, bytes, bytes, batch,
                                                 cudaMemcpyDeviceToDevice, stream));
                }
            }
        } else if (screened) {
            // Four ranks in the unused target logit tile. A sampled
            // request drafts the one its target's own draw favours, a
            // greedy one the best.
            constexpr int ranks = 4;
            auto* scratch = static_cast<float*>(logits.data);
            Tensor best(scratch, DType::I32, {ranks, batch}), scores(scratch + ranks * batch, DType::FP32, {ranks, batch});
            Tensor odds, unused;
            if (batch == 1 && plan_.auto_drafts) {
                odds = Tensor(plan_.confidence.bind(backing_).slice(1, i, 1).data, DType::FP32, {1});
            }
            WorkspaceArena work(plan_.sample.bind(backing_));
            ops::screened_head_top(hidden, indexed->weight, *indexed->screen, rows, {}, best, scores, {}, unused, work, stream);
            ops::speculative_couple_sparse_drafts(best, scores, static_cast<const std::int32_t*>(indexed->ids.data),
                                                  static_cast<const ops::SamplingConfig*>(plan_.configs.bind(backing_).data),
                                                  frontiers, i + 1, token, odds, stream);
        } else if (batch == 1 && plan_.auto_drafts) {
            WorkspaceArena work(plan_.sample.bind(backing_));
            Tensor probability(plan_.confidence.bind(backing_).slice(1, i, 1).data, DType::FP32, {1});
            ops::argmax_with_probability(proposal, token, probability, rows, work, stream);
            if (indexed) {
                ops::proposal_remap_token_ids(token, static_cast<const std::int32_t*>(indexed->ids.data), rows, stream);
            }
        } else if (batch == 1 && plan_.draft_min_p > 0) {
            // The candidate is always the greedy head winner, including
            // with a sampled target. No target draw feeds this cut.
            auto confidence = plan_.confidence.bind(backing_);
            WorkspaceArena work(plan_.sample.bind(backing_));
            ops::argmax_with_probability(proposal, token, confidence, rows, work, stream);
            float probability = 0;
            CUDA_CHECK(cudaMemcpyAsync(&probability, confidence.data, sizeof(probability), cudaMemcpyDeviceToHost, stream));
            sync();
            if (!(probability >= plan_.draft_min_p)) { return i; }
            if (indexed) {
                ops::proposal_remap_token_ids(token, static_cast<const std::int32_t*>(indexed->ids.data), rows, stream);
            }
        } else if (indexed) {
            ops::argmax(proposal, indexed->ids, token, rows, stream);
        } else {
            ops::argmax(proposal, token, vocab, stream);
        }
        if (strided) {
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<int*>(offered.data) + i, drafts * sizeof(int),
                                         token.data, sizeof(int), sizeof(int), batch, cudaMemcpyDeviceToDevice, stream));
        }
        previous = hidden;
    }
    if (batch == 1 && plan_.auto_drafts && !runners) {
        const auto words = plan_.confidence.bind(backing_).slice(1, from, to - from);
        const auto guesses = offered.slice(0, from, to - from);
        const std::array<PinnedResult, 2> told{{{results_->data(), words.data, words.bytes()},
                                                 {proposed_ids() + from, guesses.data, guesses.bytes()}}};
        store_pinned_group(told, stream);
    }
    if (batch > 1) {
        auto verify = ids.view({width, batch});
        ops::speculative_prepare_verify_ids(anchors, offered.view({drafts, batch}), extents, verify, stream);
    }
    return drafts;
}

PendingBatch Program::speculate(std::span<const SequenceHandle> rows, std::span<const int> extents, int drafts,
                                runtime::TokenMaskProvider* provider, std::span<const std::span<const TokenId>> copied,
                                const DraftPaths* paths, bool ahead) {
    const int batch = paths ? paths->count : static_cast<int>(rows.size());
    // Every path of a tree is a row of its one lane.
    const auto seat = [&](int b) { return paths ? 0 : b; };
    // A copy is a deterministic proposal: it takes the target's own draw.
    const bool sampled = plan_.sampled_drafts && copied.empty() && !paths;
    if (!copied.empty() && (batch > 2 || copied.size() != rows.size() || (batch == 2 && drafts > plan_.pair_drafts()) ||
                            !std::ranges::equal(copied, extents.first(copied.size()),
                                                [](auto row, int extent) { return row.size() == static_cast<std::size_t>(extent); }))) {
        throw std::logic_error("Mistral 5 copies draft one row or two");
    }
    // Drafts the host has made, for more rows than one: they come with the anchors, and beside them for the acceptance.
    const bool packed = paths || (!copied.empty() && batch > 1);
    int width = drafts + 1, columns = batch * width;
    staged_columns_ = false; // of a round that failed between its proposal and its verification
    const auto stream = device_.stream;
    const int vocab = model_.head.n;
    static_assert(kMaxPaths <= kMaxLanes);
    std::array<int, kMaxLanes> slots{}, bad{};
    std::array<int, 3 * kMaxLanes> params{};
    std::array<ops::SamplingConfig, kMaxLanes> sampling{};
    auto faults = plan_.nonfinite.bind(backing_).slice(0, 0, batch);
    bool need_argmax = false, masked = false;
    for (int b = 0; b < batch; ++b) {
        auto& l = lane(rows[seat(b)]);
        const int start = static_cast<int>(l.processed);
        if (start < 1 || l.tokens.size() != l.processed + 1 || drafts < 1 || drafts > (paths ? plan_.tree_drafts() : copied.empty() ? plan_.drafts : plan_.copies) ||
            extents[b] < 0 || extents[b] > drafts || start + width > plan_.context) {
            throw std::logic_error("Mistral 5 invalid chain frontier");
        }
        slots[b] = static_cast<int>(rows[seat(b)].lane);
        params[b] = extents[b];
        params[batch + b] = start;
        params[2 * batch + b] = l.tokens.back();
        const auto& s = l.options.sampling;
        auto& cfg = sampling[b];
        if (!l.options.constraint.empty()) {
            // The target is a point mass. The ordinary history
            // update for the accepted prefix still happens on commit.
            cfg.nonfinite = static_cast<int*>(faults.data) + b;
            continue;
        }
        cfg.temperature = s.temperature;
        cfg.top_k = s.top_k;
        cfg.top_p = s.top_p;
        cfg.min_p = s.min_p;
        cfg.seed = s.seed;
        cfg.gumbel_max = !sampled;
        cfg.frequency_penalty = s.frequency_penalty;
        cfg.presence_penalty = s.presence_penalty;
        cfg.nonfinite = static_cast<int*>(faults.data) + b;
        if (cfg.presence_penalty != 0 || cfg.frequency_penalty != 0) {
            // Verification mutates compact scratch counts. Each lane
            // counts just the published prefix on commit.
            auto copy = plan_.counts_copy.bind(backing_).slice(1, b, 1);
            const auto counts = plan_.counts.bind(backing_).slice(1, slots[b], 1);
            CUDA_CHECK(cudaMemcpyAsync(copy.data, counts.data, copy.bytes(), cudaMemcpyDeviceToDevice, stream));
            cfg.token_counts = static_cast<int*>(copy.data);
        }
        if (provider) {
            const auto ban = provider->reasoning_ban(seat(b));
            cfg.reasoning_close = ban.close;
            cfg.reasoning_ends[0] = ban.ends[0];
            cfg.reasoning_ends[1] = ban.ends[1];
            cfg.reasoning_withheld = ban.withheld;
        }
        const bool constrained = provider && provider->constrained(seat(b));
        if (constrained && paths) { throw std::logic_error("Mistral 5 trees take no grammar row"); }
        masked |= constrained;
        need_argmax |= cfg.temperature <= 0 && !cfg.token_counts && cfg.reasoning_close < 0 && !constrained;
    }
    auto* configs = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    const auto data = plan_.acceptance.bind(backing_);
    // Drafts take the noise of the draws that verify them, at half the request's temperature: the drafter's law is
    // flatter than the target's, so its own unlikely tokens won draws the target's did not. Only acceptance
    // depends on it (temperature 1: decode time -0.9 % against always drafting the likeliest token).
    const auto* proposal = model_.draft ? &model_.draft->proposal : nullptr;
    const bool coupled = proposal && *proposal && (*proposal)->screen && !plan_.sampled_drafts && copied.empty() &&
                         !paths;
    std::array<ops::SamplingConfig, kMaxLanes> draft_draws{};
    for (int b = 0; coupled && b < batch; ++b) {
        auto& draw = draft_draws[b];
        draw.temperature = std::max(sampling[b].temperature, 0.0F) / 2;
        draw.seed = sampling[b].seed;
        draw.full_vocabulary = draw.temperature > 0 && !sampling[b].top_k;
        draw.gumbel_max = draw.temperature > 0 && sampling[b].top_k;
    }
    // The round's inputs, taken in one launch with its page maps.
    std::array<PinnedUpload, 4> grouped{{{configs, coupled ? draft_draws.data() : sampling.data(),
                                          sampled || coupled ? sizeof(sampling[0]) * batch : 0},
                                         {data.data, params.data(), 3 * batch * sizeof(int)}}};
    std::array<TokenId, std::max(kMaxPaths, 1) * (kMaxDrafts + 1)> inputs{};
    std::array<TokenId, kMaxPaths * kMaxDrafts> proposed{};
    // A memset would wait in the copy queue behind expert uploads.
    const std::array<int, kMaxLanes> clear{};
    if (packed) {
        CUDA_CHECK(cudaMemsetAsync(faults.data, 0, faults.bytes(), stream));
    } else {
        grouped[3] = {faults.data, clear.data(), faults.bytes()};
    }
    const auto available = data.slice(0, 0, batch);
    auto lengths = data.slice(0, batch, batch), anchors = data.slice(0, 2 * batch, batch);
    auto licensed = data.slice(0, 3 * batch, batch), accepted = data.slice(0, 4 * batch, batch);
    auto ids = plan_.ids.bind(backing_).slice(0, 0, columns);
    if (plan_.mtp && plan_.lanes > 1 && copied.empty() && !paths) {
        auto previous = plan_.previous.bind(backing_).slice(1, 0, batch);
        ops::gather_listed_columns(plan_.carry.bind(backing_), std::span(slots).first(batch), previous, stream);
    }
    if (packed) {
        // Drafts that end before the round repeat their last token. Those
        // columns are never read.
        for (int b = 0; b < batch; ++b) {
            inputs[b * width] = params[2 * batch + b];
            const std::span<const TokenId> own = paths ? std::span<const TokenId>(paths->drafts[b]) : copied[b];
            for (int j = 0; j < drafts; ++j) {
                proposed[b * drafts + j] = inputs[b * width + j + 1] =
                    own.empty() ? inputs[b * width] : own[std::min<std::size_t>(j, own.size() - 1)];
            }
        }
        grouped[2] = {ids.data, inputs.data(), columns * sizeof(int)};
        grouped[3] = {plan_.draft_ids.bind(backing_).data, proposed.data(), batch * drafts * sizeof(int)};
    } else if (batch == 1) {
        const auto own = copied.empty() ? std::span<const TokenId>{} : copied[0];
        inputs[0] = params[2];
        std::ranges::copy(own, inputs.begin() + 1);
        grouped[2] = {ids.data, inputs.data(), (1 + own.size()) * sizeof(int)};
    }
    std::span<const PinnedUpload> beside = grouped;
    if (packed) {
        upload_pinned_group(grouped, stream);
        beside = {};
    }
    PinnedUpload shorter;
    if (ahead || (batch == 1 && plan_.draft_min_p > 0 && copied.empty())) {
        const int kept = ahead ? propose_ahead(rows[0], drafts, grouped)
                               : propose(page_call(rows, 0, width, true, 0, 0, grouped));
        beside = {};
        if (!kept) {
            run(rows, 1, true, true, false, provider);
            return draw(rows, true, provider);
        }
        if (kept < drafts) {
            drafts = params[0] = kept;
            columns = width = kept + 1;
            shorter = {data.data, params.data(), sizeof(int)};
            beside = {&shorter, 1};
        }
    }
    auto logits = plan_.logits.bind(backing_).slice(1, 0, columns);
    auto winners = plan_.winners.bind(backing_).slice(0, 0, columns);
    auto offered = batch == 1 ? ids.slice(0, 1, drafts)
                              : plan_.draft_ids.bind(backing_).slice(0, 0, batch * drafts);
    // Automatic proposals already arrived with their confidence scores.
    if (masked && copied.empty() && !ahead && batch == 1 && plan_.draft_min_p > 0) { tell_proposals(batch, drafts); }
    run(rows, width, true, true, true, provider, !copied.empty() || paths || ahead, paths, beside);
    std::array<std::uint64_t, kMaxLanes> dead{};
    std::array<int, kMaxVerifyColumns> unpackable;
    PendingBatch result;
    if (masked) {
        // A grammar advances over the host's copy of the proposals, which come while the card verifies them.
        std::array<TokenId, kMaxLanes * kMaxDrafts> proposed{};
        if (copied.empty()) {
            if (!ahead) {
                const auto from = std::chrono::steady_clock::now();
                proposed_told_.synchronize();
                wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count();
            }
            std::copy_n(proposed_ids(), batch * drafts, proposed.begin());
        } else {
            for (std::size_t b = 0; b < copied.size(); ++b) { std::ranges::copy(copied[b], proposed.begin() + static_cast<std::ptrdiff_t>(b) * drafts); }
        }
        const int stride = (vocab + 31) / 32;
        auto* words = static_cast<std::uint32_t*>(plan_.masks.bind(backing_).data);
        std::array<std::uint8_t, ops::kCertifiedHeadMaxColumns> own{};
        const bool certified = certified_round(rows, columns);
        for (int b = 0; b < batch; ++b) {
            const int first = b * width * stride;
            const auto mask = std::span(masks_).subspan(first, (params[b] + 1) * stride);
            if (!provider->constrained(b)) { continue; }
            dead[b] = provider->fill(b, std::span(proposed).subspan(b * drafts, params[b]), {}, mask, {}).dead;
            provider->uploaded(b, mask.size_bytes());
            sampling[b].mask = {words + first, stride};
            upload_pinned(words + first, mask.data(), mask.size_bytes(), stream);
            if (certified) { std::fill_n(own.begin() + b * width, params[b] + 1, std::uint8_t{1}); }
        }
        if (certified) { decode_head(rows, columns, std::span(own).first(columns)); }
    }
    if (need_argmax) { ops::argmax(logits, winners, vocab, stream); }
    auto out = plan_.sampled.bind(backing_).slice(0, 0, columns).view({width, batch});
    WorkspaceArena work(plan_.sample.bind(backing_));
    for (int b = 0; b < batch; ++b) {
        auto& cfg = sampling[b];
        const auto& l = lane(rows[seat(b)]);
        const int extent = params[b], reachable = extent + 1;
        if (!l.options.constraint.empty()) {
            std::array<int, kMaxDrafts + 1> forced{};
            const auto start = l.tokens.size() - l.prompt;
            for (int j = 0; j < reachable; ++j) {
                forced[j] = l.options.constraint.steps[start + j].front();
            }
            upload_pinned(winners.slice(0, b * width, reachable).data, forced.data(), sizeof(int) * reachable, stream);
            continue;
        }
        if (!(cfg.temperature > 0) || cfg.top_k) { continue; }
        // Every reachable column has the preceding proposals as its
        // exact history. Apply its penalties and filters just once.
        auto values = logits.slice(1, b * width, reachable);
        const auto prefix = offered.slice(0, b * drafts, std::max(1, extent));
        ops::vocabulary_filter(values, cfg, extent ? &prefix : nullptr, work, stream);
        auto selected = winners.slice(0, b * width, reachable);
        const int start = params[batch + b];
        if (sampled && extent) {
            const auto support = plan_.draft_candidates.bind(backing_).slice(1, b * drafts, extent);
            const auto q = plan_.draft_q.bind(backing_).slice(1, b * drafts, extent);
            ops::vocabulary_rejection(values, prefix, support, q, cfg.temperature, cfg.seed, start + 1,
                                      selected, work, stream);
        } else {
            std::array<ops::SamplingConfig, kMaxCopies + 1> draws{};
            for (int i = 0; i < reachable; ++i) {
                draws[i].temperature = cfg.temperature;
                draws[i].seed = cfg.seed;
                draws[i].full_vocabulary = true;
                draws[i].top_k = 0;
            }
            upload_pinned(configs, draws.data(), sizeof(draws[0]) * reachable, stream);
            const auto logical = plan_.positions.bind(backing_).slice(0, start, reachable);
            ops::sample(values, selected, vocab, configs, logical, ops::kSamplePurposeDecode, work, stream, true);
        }
        // Greedy acceptance compares these sampled IDs and checks
        // finiteness only through the reached correction or bonus.
        // Counts are updated for the published prefix on commit.
        cfg = {};
        cfg.nonfinite = static_cast<int*>(faults.data) + b;
    }
    upload_pinned(configs, sampling.data(), sizeof(sampling[0]) * batch, stream);
    if (sampled) {
        const auto laws = [&](const TensorRegion& region) {
            return region.bind(backing_).slice(1, 0, batch * drafts)
                .view({ops::kSparseSpeculativeCandidates, drafts, batch});
        };
        const bool raw = std::all_of(sampling.begin(), sampling.begin() + batch, [](const auto& cfg) {
            return !(cfg.temperature > 0) && !cfg.token_counts && cfg.reasoning_close < 0 && !cfg.mask.words;
        });
        ops::speculative_accept_sparse_drafts(winners.view({width, batch}), logits.view({vocab, width, batch}),
                                              offered.view({drafts, batch}), laws(plan_.draft_candidates),
                                              laws(plan_.draft_q), available, lengths, anchors, out, licensed,
                                              accepted, vocab, configs, {raw}, work, stream);
    } else {
        ops::speculative_accept_greedy_drafts(winners.view({width, batch}), logits.view({vocab, width, batch}),
                                              offered.view({drafts, batch}), available, lengths, anchors, out, licensed,
                                              accepted, vocab, configs, work, stream);
    }
    auto* drawn = static_cast<int*>(results_->data());
    auto* counts = drawn + columns;
    auto* failed = counts + batch;
    const std::array<PinnedResult, 4> told{{
        {drawn, out.data, out.bytes()}, {counts, licensed.data, licensed.bytes()}, {failed, faults.data, faults.bytes()},
        {failed + batch, flags_ ? plan_.packed_failures.bind(backing_).data : nullptr, flags_ ? columns * sizeof(int) : 0}}};
    read_results(told);
    std::copy_n(drawn, columns, result.tokens_.begin());
    std::copy_n(counts, batch, result.licensed_.begin());
    std::copy_n(failed, batch, bad.begin());
    if (flags_) { std::copy_n(failed + batch, columns, unpackable.begin()); }
    if (paths) {
        // All paths draw from one lane's keys and positions, so the path
        // that matched furthest holds the tokens plain decoding gives.
        // The main chain wins a tie.
        int best = 0;
        for (int b = 0; b < batch; ++b) {
            if (result.licensed_[b] < 1 || result.licensed_[b] > params[b] + 1) { throw std::logic_error("bad path acceptance"); }
            if (result.licensed_[b] > result.licensed_[best]) { best = b; }
        }
        result.main_accepted_ = result.licensed_[0] - 1;
        const int kept = result.licensed_[best];
        std::copy_n(result.tokens_.begin() + best * width, kept, result.tokens_.begin());
        result.licensed_[0] = kept;
        result.extents_[0] = paths->drafted;
        if (bad[best] || runtime::testing::take_nonfinite_fault()) {
            result.failures_[0] = runtime::PendingRowFailure::NonFiniteLogits;
        }
        result.paths_ = batch;
        result.winner_ = best;
        result.side_ = best ? std::max(0, kept - 1 - paths->branch[best]) : 0;
        result.neural_ = paths->neural;
        current_[0] = rows[0];
    }
    for (int b = 0; b < (paths ? 0 : batch); ++b) {
        result.extents_[b] = params[b];
        if (result.licensed_[b] < 1 || result.licensed_[b] > params[b] + 1) {
            throw std::logic_error("bad MTP acceptance count");
        }
        // Replayed history and forced control tokens use the ordinary
        // lane flag before the compact verification call.
        if (flags_ && (static_cast<const int*>(flags_->data())[slots[b]] ||
                       reached_unpackable(unpackable, b, width, result.licensed_[b]))) {
            static_cast<int*>(flags_->data())[slots[b]] = 1;
            result.failures_[b] = runtime::PendingRowFailure::UnpackableKv;
        } else if (bad[b] || runtime::testing::take_nonfinite_fault()) {
            result.failures_[b] = runtime::PendingRowFailure::NonFiniteLogits;
        } else if (dead[b] & ((std::uint64_t{1} << result.licensed_[b]) - 1)) {
            result.failures_[b] = runtime::PendingRowFailure::ConstraintDeadEnd;
        } else if (const auto& l = lane(rows[b]); !l.options.constraint.empty()) {
            const auto start = l.tokens.size() - l.prompt;
            for (int j = 0; j < result.licensed_[b]; ++j) {
                const int c = b * width + j;
                trace_draw(draws_[c], l.options.constraint, start + j,
                           static_cast<const float*>(logits.data) + c * vocab);
            }
        }
        current_[b] = rows[b];
    }
    result.rows_ = paths ? 1 : batch;
    result.width_ = width;
    result.copied_ = !copied.empty() || (paths && !paths->neural);
    result.owner_ = this;
    result.serial_ = pending_ = ++serial_;
    return result;
}

} // namespace infernix::models::mistral5
