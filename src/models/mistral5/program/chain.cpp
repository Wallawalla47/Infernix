#include "models/mistral5/program/program.h"

#include "infernix/ops/argmax.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"

#include <stdexcept>

namespace infernix::models::mistral5 {

SparseMqaCall Program::draft_call(int start, int width) const {
    if (start < 0 || width < 1 || start + width > plan_.context) {
        throw std::logic_error("Mistral 5 draft history range");
    }
    const auto pages = plan_.draft_table.bind(backing_);
    const auto absolute = plan_.positions.bind(backing_);
    const auto rows = absolute.slice(0, start, width);
    return {.batch = {.block_tables = pages, .table_rows = absolute.slice(0, 0, 1), .positions = rows,
                      .batch = 1, .width = width, .context_bound = start + width},
            .index_tables = pages, .index_slots = rows, .max_context = plan_.context};
}

// Input t supplies the successor embedding of hidden[t-1]. At a
// committed frontier N, draft rows [0,N-1) are valid and carry contains
// hidden[N-1]. Later provisional rows are overwritten before any use.
void Program::record_history(int start, int width, bool first_ready) {
    const auto stream = device_.stream;
    auto carry = plan_.carry.bind(backing_);
    const auto hidden = plan_.hidden.bind(backing_);
    // Proposal zero already stored the true predecessor/anchor pair.
    // Every later proposal used a draft hidden, even when its ID matched.
    const int skip = (start == 0 || first_ready) ? 1 : 0;
    const int n = width - skip;
    if (n) {
        auto previous = hidden.slice(1, 0, n);
        if (!skip) {
            previous = plan_.previous.bind(backing_).slice(1, 0, n);
            CUDA_CHECK(cudaMemcpyAsync(previous.data, carry.data, carry.bytes(), cudaMemcpyDeviceToDevice, stream));
            if (n > 1) {
                CUDA_CHECK(cudaMemcpyAsync(previous.slice(1, 1, n - 1).data, hidden.data,
                                           (n - 1) * carry.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
        }
        const auto ids = plan_.ids.bind(backing_).slice(0, skip, n);
        auto embedding = plan_.embeddings.bind(backing_).slice(1, 0, n);
        ops::embedding(ids, model_.embedding, embedding, stream);
        mtp_history(model_.draft->stem, embedding, previous, *state_.draft, draft_call(start + skip - 1, n),
                    main_, stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(carry.data, hidden.slice(1, width - 1, 1).data, carry.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
}

PendingBatch Program::speculate(SequenceHandle s, int drafts, runtime::TokenMaskProvider* provider) {
    auto& l = lane(s);
    const int start = static_cast<int>(l.processed);
    const int width = drafts + 1;
    if (start < 1 || l.tokens.size() != l.processed + 1 || drafts < 1 || drafts > plan_.drafts ||
        start + width > plan_.context) {
        throw std::logic_error("Mistral 5 invalid chain frontier");
    }
    const auto stream = device_.stream;
    const int vocab = model_.head.n;
    auto ids = plan_.ids.bind(backing_).slice(0, 0, width);
    upload_pinned(ids.data, &l.tokens.back(), sizeof(TokenId), stream);
    auto embedding = plan_.embeddings.bind(backing_).slice(1, 0, 1);
    auto next = plan_.draft_hidden.bind(backing_);
    auto previous = plan_.carry.bind(backing_);
    auto logits = plan_.logits.bind(backing_).slice(1, 0, width);
    auto proposal = logits.slice(1, 0, 1);
    for (int i = 0; i < drafts; ++i) {
        ops::embedding(ids.slice(0, i, 1), model_.embedding, embedding, stream);
        auto hidden = next.slice(1, i % 2, 1);
        draft_forward(*model_.draft, embedding, previous, *state_.draft, draft_call(start - 1 + i, 1),
                      model_.expert_activation, hidden, main_, stream);
        vocabulary_logits(model_, hidden, proposal, main_, stream);
        auto token = ids.slice(0, i + 1, 1);
        ops::argmax(proposal, token, vocab, stream);
        previous = hidden;
    }
    // All K proposals and their anchor stay on device. GDP writes only
    // transition records. Main KV is private and visible up to each query.
    run({&s, 1}, width, true, true, true);
    auto winners = plan_.winners.bind(backing_).slice(0, 0, width);
    const auto& sampling = l.options.sampling;
    ops::SamplingConfig cfg;
    cfg.temperature = sampling.temperature;
    cfg.top_k = sampling.top_k;
    cfg.top_p = sampling.top_p;
    cfg.min_p = sampling.min_p;
    cfg.seed = sampling.seed;
    cfg.gumbel_max = true;
    cfg.frequency_penalty = sampling.frequency_penalty;
    cfg.presence_penalty = sampling.presence_penalty;
    if (cfg.presence_penalty != 0 || cfg.frequency_penalty != 0) {
        // Acceptance updates these counts speculatively. The lane counts
        // change only after the output session has shortened the batch.
        auto copy = plan_.counts_copy.bind(backing_);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, plan_.counts.bind(backing_).data, copy.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        cfg.token_counts = static_cast<int*>(copy.data);
    }
    if (provider) {
        const auto ban = provider->reasoning_ban(0);
        cfg.reasoning_close = ban.close;
        cfg.reasoning_ends[0] = ban.ends[0];
        cfg.reasoning_ends[1] = ban.ends[1];
        cfg.reasoning_withheld = ban.withheld;
    }
    if (cfg.temperature <= 0 && !cfg.token_counts && cfg.reasoning_close < 0) {
        ops::argmax(logits, winners, vocab, stream);
    }
    auto* configs = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    const auto faults = plan_.nonfinite.bind(backing_);
    cfg.nonfinite = static_cast<int*>(faults.data);
    CUDA_CHECK(cudaMemsetAsync(faults.data, 0, faults.bytes(), stream));
    upload_pinned(configs, &cfg, sizeof(cfg), stream);
    const auto data = plan_.acceptance.bind(backing_);
    const int params[] = {drafts, start, l.tokens.back()};
    upload_pinned(data.data, params, sizeof(params), stream);
    auto length = data.slice(0, 1, 1), anchor = data.slice(0, 2, 1);
    auto licensed = data.slice(0, 3, 1), accepted = data.slice(0, 4, 1);
    auto out = plan_.sampled.bind(backing_).slice(0, 0, width);
    WorkspaceArena work(plan_.sample.bind(backing_));
    ops::speculative_accept_greedy_drafts(winners, logits, ids.slice(0, 1, drafts), data.slice(0, 0, 1),
                                          length, anchor, out, licensed, accepted, vocab, configs, work, stream);
    PendingBatch result;
    int bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(result.tokens_.data(), out.data, out.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&result.licensed_, licensed.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&bad, faults.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
    sync();
    if (result.licensed_ < 1 || result.licensed_ > width) { throw std::logic_error("bad MTP acceptance count"); }
    if (bad || runtime::testing::take_nonfinite_fault()) {
        result.failures_[0] = runtime::PendingRowFailure::NonFiniteLogits;
    }
    current_[0] = s;
    result.rows_ = 1;
    result.width_ = width;
    result.owner_ = this;
    result.serial_ = pending_ = ++serial_;
    return result;
}

} // namespace infernix::models::mistral5
