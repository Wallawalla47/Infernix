#include "models/mistral5/program/program.h"

#include "infernix/ops/sampling.h"
#include "models/score_logits.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5 {

void Program::count(int index, std::span<const TokenId> tokens) {
    const auto& s = lanes_[index].options.sampling;
    if (tokens.empty() || (s.presence_penalty == 0 && s.frequency_penalty == 0)) { return; }
    auto counts = plan_.counts.bind(backing_).slice(1, index, 1);
    auto ids = plan_.ids.bind(backing_).slice(0, 0, static_cast<int>(tokens.size()));
    upload_pinned(ids.data, tokens.data(), tokens.size_bytes(), device_.stream);
    ops::increment_token_counts(ids, counts, device_.stream);
}

// Main and draft pages belong to the same lease. Every compact row
// carries its own table selector, absolute positions and physical slots.
SparseMqaCall Program::page_call(std::span<const SequenceHandle> rows, int shift, int width, bool verify) {
    const int batch = static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || batch > plan_.lanes || width < 1 || n > plan_.columns() ||
        (batch > 1 && n > kMaxVerifyColumns)) {
        throw std::logic_error("Mistral 5 invalid page call");
    }
    const auto stream = device_.stream;
    auto selectors = plan_.rows.bind(backing_).slice(0, 0, batch);
    auto positions = plan_.locations.bind(backing_).slice(0, 0, n);
    auto append = plan_.append.bind(backing_).slice(0, 0, n);
    std::array<int, kMaxLanes> slots{};
    const int drafts = verify ? width - 1 : 0;
    const auto mapped_bytes = (n + batch * drafts) * sizeof(int);
    std::array<int, 2 * kMaxVerifyColumns> absolute{};
    int bound = 0;
    // Prefill can cross a logical page boundary into a non-adjacent
    // physical group. KV and index writes share this exact slot list.
    std::array<int, kMaxPrefillChunk> physical;
    const auto pages = plan_.pages.bind(backing_);
    for (int i = 0; i < batch; ++i) {
        auto& l = lane(rows[i]);
        const int start = static_cast<int>(l.processed) + shift;
        if (start < 0 || start + width > plan_.context) {
            throw std::logic_error("Mistral 5 page call beyond sequence");
        }
        slots[i] = static_cast<int>(rows[i].lane);
        bound = std::max(bound, start + width);
        const auto needed = static_cast<std::size_t>((start + width + kPagedKVPageSize - 1) / kPagedKVPageSize);
        if (l.pages.size() < needed) {
            const auto old = l.pages.size();
            std::array<int, kMaxPrefillChunk / kPagedKVPageSize + 1> added;
            while (l.pages.size() < needed) {
                auto page = pool_->materialize_one(l.permit);
                added[l.pages.size() - old] = static_cast<int>(pool_->page_number(page.handle()));
                l.pages.push_back(std::move(page));
            }
            auto* row = static_cast<int*>(pages.data) + slots[i] * plan_.pages_per_lane;
            upload_pinned(row + old, added.data(), (needed - old) * sizeof(int), stream);
        }
        for (int j = 0; j < width; ++j) {
            const int logical = start + j;
            if (batch > 1 || verify) { absolute[i * width + j] = logical; }
            const auto page = pool_->page_number(l.pages[logical / kPagedKVPageSize].handle());
            physical[i * width + j] = static_cast<int>(page) * kPagedKVPageSize + logical % kPagedKVPageSize;
        }
        for (int j = 0; j < drafts; ++j) {
            // Proposal j writes the predecessor of target column j.
            // Even the first pair can straddle two physical pages.
            const int t = start + j - 1;
            const int at = n + j * batch + i;
            absolute[at] = t;
            const auto page = pool_->page_number(l.pages[t / kPagedKVPageSize].handle());
            physical[at] = static_cast<int>(page) * kPagedKVPageSize + t % kPagedKVPageSize;
        }
    }
    upload_pinned(selectors.data, slots.data(), selectors.bytes(), stream);
    upload_pinned(append.data, physical.data(), mapped_bytes, stream);
    if (batch == 1 && !verify) { positions = plan_.positions.bind(backing_).slice(0, bound - width, width); }
    else { upload_pinned(positions.data, absolute.data(), mapped_bytes, stream); }
    return {.batch = {.block_tables = pages, .table_rows = selectors, .positions = positions,
                      .batch = batch, .width = width, .context_bound = bound},
            .index_tables = pages, .index_slots = append, .blocked_slots = append, .max_context = plan_.context};
}

void Program::forward_body(const SparseMqaCall& sparse, std::span<GdpState> recurrent,
                           bool decode, bool head, int landing_slots) {
    const auto stream = device_.stream;
    const auto selectors = sparse.batch.table_rows;
    const int batch = sparse.batch.batch, width = sparse.batch.width;
    const int n = batch * width;
    const bool verify = decode && width > 1;
    if (verify) { propose(sparse); }
    const auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
    for (auto& cache : state_.attention) {
        if (cache.layer.kv.window.present()) { cache.layer.kv.window.slots = selectors; }
    }
    TrunkCall call{.recurrent = recurrent, .attention = state_.attention, .residency = sources_};
    if (cache_) {
        for (auto& source : sources_) {
            source.landing_slots = landing_slots;
        }
        call.route_log = cache_->route_log();
        call.route_stride = cache_->route_stride();
    }
    call.sparse = sparse;
    GdnReplayRecords records;
    if (verify) {
        records = records_.narrowed(width, plan_.lanes);
        call.source_slots = selectors;
        call.records = &records;
    } else if (decode) { call.source_slots = call.destination_slots = selectors; }
    auto hidden = plan_.hidden.bind(backing_).slice(1, 0, n);
    trunk_forward(model_, ids, call, hidden, nullptr, main_, expert_, device_.execution_view(),
                  {device_.transfer_stream, ready_, done_});
    if (head) {
        const int scores = verify ? n : batch;
        auto logits = plan_.logits.bind(backing_).slice(1, 0, scores);
        vocabulary_logits(model_, hidden.slice(1, n - scores, scores), logits, main_, stream);
    }
}

void Program::run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify) {
    const int batch = static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || batch > plan_.lanes || width < 1 ||
        (verify ? (!decode || !head || width < 2 || width > plan_.drafts + 1)
                : (width > plan_.chunk || (decode ? width != 1 : batch != 1)))) {
        throw std::logic_error("Mistral 5 generation batch");
    }
    const auto stream = device_.stream;
    auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
    std::array<int, kMaxLanes> input{};
    for (int i = 0; i < batch; ++i) {
        const auto& l = lane(rows[i]);
        if (l.processed + (verify ? 1 : width) > l.tokens.size()) {
            throw std::logic_error("Mistral 5 forward beyond sequence");
        }
        input[i] = l.tokens[l.processed];
    }
    const auto sparse = page_call(rows, 0, width, verify);
    std::array<GdpState, 32> sequence;
    std::span<GdpState> recurrent = state_.recurrent;
    // Verification already has packed anchors and proposals on device.
    if (!decode) {
        const auto& l = lane(rows.front());
        const int slot = static_cast<int>(rows.front().lane);
        upload_pinned(ids.data, l.tokens.data() + l.processed, ids.bytes(), stream);
        if (recurrent.size() > sequence.size()) { throw std::invalid_argument("too many Mistral 5 GDP layers"); }
        for (std::size_t i = 0; i < recurrent.size(); ++i) {
            sequence[i] = {recurrent[i].history.slice(2, slot, 1),
                           recurrent[i].recurrent.slice(3, slot, 1)};
        }
        recurrent = std::span(sequence).first(recurrent.size());
    } else if (!verify) {
        upload_pinned(ids.data, input.data(), ids.bytes(), stream);
    }
    if (cache_) { cache_->before_round(stream, !model_.lossless && decode); }
    if (decode && !graphs_.empty()) {
        if (batch == 1 && !verify) {
            // The eager single-row position view moves along the
            // resident ramp. A graph always reads a fixed address.
            CUDA_CHECK(cudaMemcpyAsync(plan_.locations.bind(backing_).data, sparse.batch.positions.data,
                                       sparse.batch.positions.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
        graph(batch, width, sparse.batch.context_bound).launch(stream);
    } else {
        forward_body(sparse, recurrent, decode, head, cache_ ? static_cast<int>(cache_->reserved_per_layer()) : 0);
    }
    if (plan_.drafts && !verify) {
        for (int i = 0; i < batch; ++i) { record_history(rows[i], i * width, width); }
    }
    if (cache_) {
        // The compute stream has joined the expert stream at every merge.
        // Reuse the sampler's fence for a final chunk or decode batch.
        cache_->enqueue_route_download(stream, n);
        if (trace_) {
            namespace eo = runtime::expert_offload;
            using Kind = eo::RouteTraceKind;
            const auto& first = lane(rows.front());
            trace_round_.kind = verify ? Kind::Verify : decode ? Kind::Decode :
                                first.processed >= first.prompt ? Kind::ForcedTokens : Kind::PrefillChunk;
            trace_round_.rows = batch;
            trace_round_.width = width;
            trace_round_.tokens = width;
            trace_round_.position = decode ? eo::RouteTrace::kUnknownPosition : first.processed;
            trace_round_.frames = cache_->frames();
            for (int i = 0; i < batch; ++i) { trace_lanes_[i] = static_cast<int>(rows[i].lane); }
        }
        route_columns_ = n;
        route_decode_ = decode;
    }
}

PendingBatch Program::draw(std::span<const SequenceHandle> rows, bool decode, runtime::TokenMaskProvider* provider,
                           PromptReadout* readout) {
    const int n = static_cast<int>(rows.size()), vocab = model_.head.n;
    const auto stream = device_.stream;
    auto logits = plan_.logits.bind(backing_).slice(1, 0, n);
    auto out = plan_.sampled.bind(backing_).slice(0, 0, n);
    auto faults = plan_.nonfinite.bind(backing_);
    auto positions = plan_.slots.bind(backing_).slice(0, 0, n);
    auto* configs = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    CUDA_CHECK(cudaMemsetAsync(faults.data, 0, faults.bytes(), stream));
    PendingBatch result;
    std::array<ops::SamplingConfig, kMaxLanes> params{};
    std::array<int, kMaxLanes> position{}, failed{};
    const int stride = (vocab + 31) / 32;
    bool full = false;
    for (int i = 0; i < n; ++i) {
        auto& l = lane(rows[i]);
        const auto& s = l.options.sampling;
        position[i] = decode ? static_cast<int>(l.tokens.size()) - 1 : static_cast<int>(l.processed);
        auto& cfg = params[i];
        cfg.temperature = s.temperature;
        cfg.top_k = s.top_k;
        cfg.top_p = s.top_p;
        cfg.min_p = s.min_p;
        cfg.presence_penalty = s.presence_penalty;
        cfg.frequency_penalty = s.frequency_penalty;
        cfg.seed = s.seed;
        cfg.gumbel_max = true;
        cfg.full_vocabulary = s.top_k == 0 && s.top_p >= 1 && s.min_p <= 0;
        full = full || cfg.full_vocabulary;
        cfg.nonfinite = static_cast<int*>(faults.data) + i;
        if (s.presence_penalty != 0 || s.frequency_penalty != 0) {
            cfg.token_counts = static_cast<int*>(plan_.counts.bind(backing_).data) + rows[i].lane * vocab;
        }
        auto mask = std::span(masks_).subspan(i * stride, stride);
        bool constrained = provider && provider->constrained(i);
        if (provider) {
            const auto ban = provider->reasoning_ban(i);
            cfg.reasoning_close = ban.close;
            cfg.reasoning_ends[0] = ban.ends[0];
            cfg.reasoning_ends[1] = ban.ends[1];
            cfg.reasoning_withheld = ban.withheld;
            if (constrained) {
                const auto fill = provider->fill(i, {}, mask, {});
                if (fill.dead) { result.failures_[i] = runtime::PendingRowFailure::ConstraintDeadEnd; }
                provider->uploaded(i, mask.size_bytes());
            }
        }
        const auto& constraint = l.options.constraint;
        draws_[i] = {};
        if (!constraint.empty() || readout) {
            host_logits_.resize(vocab);
            sync();
            CUDA_CHECK(cudaMemcpy(host_logits_.data(), static_cast<const float*>(logits.data) + i * vocab,
                                  vocab * sizeof(float), cudaMemcpyDeviceToHost));
            const auto normalizer = log_normalizer(host_logits_);
            if (readout) {
                readout->top_token = static_cast<TokenId>(std::max_element(host_logits_.begin(), host_logits_.end()) -
                                                         host_logits_.begin());
                readout->top_logprob = static_cast<float>(normalizer.logprob(host_logits_[readout->top_token]));
                for (int id : l.options.readout_tokens) {
                    readout->logprobs.push_back(static_cast<float>(normalizer.logprob(host_logits_[id])));
                }
            }
            if (!constraint.empty()) {
                const auto step = l.tokens.size() - l.prompt;
                const auto& allowed = constraint.steps.at(step);
                std::fill(mask.begin(), mask.end(), 0);
                std::vector<float> values;
                for (int id : allowed) {
                    mask[id / 32] |= 1U << (id % 32);
                    values.push_back(host_logits_[id]);
                }
                constrained = true;
                const auto selected = log_normalizer(values);
                auto& trace = draws_[i];
                for (float v : values) {
                    trace.probabilities.push_back(static_cast<float>(std::exp(selected.logprob(v))));
                }
                const double mass = normalizer.logprob(static_cast<float>(selected.maximum)) + selected.log1p_rest;
                trace.log_mass = static_cast<float>(mass);
                trace.mass = static_cast<float>(std::exp(mass));
                if (step < constraint.observe.size() && !constraint.observe[step].empty()) {
                    trace.top_logprob = static_cast<float>(-normalizer.log1p_rest);
                    for (int id : constraint.observe[step]) {
                        trace.observed_logprobs.push_back(static_cast<float>(normalizer.logprob(host_logits_[id])));
                    }
                }
                if (constraint.capture_logits) { trace.logits = host_logits_; }
            }
        }
        if (constrained) {
            auto* dst = static_cast<std::uint32_t*>(plan_.masks.bind(backing_).data) + i * stride;
            upload_pinned(dst, mask.data(), mask.size_bytes(), stream);
            cfg.mask = {dst, stride};
        }
    }
    upload_pinned(configs, params.data(), sizeof(params[0]) * n, stream);
    upload_pinned(positions.data, position.data(), positions.bytes(), stream);
    WorkspaceArena workspace(plan_.sample.bind(backing_));
    ops::sample(logits, out, vocab, configs, positions, decode ? ops::kSamplePurposeDecode : ops::kSamplePurposePrefill,
                workspace, stream, full);
    sync();
    CUDA_CHECK(cudaMemcpy(result.tokens_.data(), out.data, out.bytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(failed.data(), faults.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        current_[i] = rows[i];
        result.licensed_[i] = 1;
        if (failed[i] || runtime::testing::take_nonfinite_fault()) {
            result.failures_[i] = runtime::PendingRowFailure::NonFiniteLogits;
        }
        if (flags_ && static_cast<int*>(flags_->data())[rows[i].lane]) {
            result.failures_[i] = runtime::PendingRowFailure::UnpackableKv;
        }
    }
    result.owner_ = this;
    result.serial_ = pending_ = ++serial_;
    result.rows_ = n;
    return result;
}

} // namespace infernix::models::mistral5
