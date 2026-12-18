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

void Program::run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify) {
    const int batch = static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || batch > plan_.lanes || width < 1 ||
        (verify ? (!decode || !head || batch != 1 || width < 2 || width > plan_.drafts + 1)
                : (width > plan_.chunk || (decode ? width != 1 : batch != 1)))) {
        throw std::logic_error("Mistral 5 generation batch");
    }
    const auto stream = device_.stream;
    auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
    auto selectors = plan_.rows.bind(backing_).slice(0, 0, batch);
    auto positions = plan_.locations.bind(backing_).slice(0, 0, n);
    auto append = plan_.append.bind(backing_).slice(0, 0, n);
    std::array<int, kMaxLanes> slots{}, input{}, pos{};
    // Prefill can cross a logical page boundary into a non-adjacent
    // physical group. KV and index writes share this exact slot list.
    std::array<int, kMaxPrefillChunk> physical;
    const auto pages = plan_.pages.bind(backing_);
    for (int i = 0; i < batch; ++i) {
        auto& l = lane(rows[i]);
        if ((!verify && l.processed + width > l.tokens.size()) || l.processed + width > plan_.context) {
            throw std::logic_error("Mistral 5 forward beyond sequence");
        }
        slots[i] = static_cast<int>(rows[i].lane);
        input[i] = l.tokens[l.processed];
        pos[i] = static_cast<int>(l.processed);
        const auto needed = (l.processed + width + kPagedKVPageSize - 1) / kPagedKVPageSize;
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
            const int logical = pos[i] + j;
            const auto page = pool_->page_number(l.pages[logical / kPagedKVPageSize].handle());
            physical[i * width + j] = static_cast<int>(page) * kPagedKVPageSize + logical % kPagedKVPageSize;
        }
    }
    upload_pinned(selectors.data, slots.data(), selectors.bytes(), stream);
    upload_pinned(append.data, physical.data(), append.bytes(), stream);
    std::array<GdpState, 32> sequence;
    std::span<GdpState> recurrent = state_.recurrent;
    if (verify) {
        // The anchor and proposals are already contiguous on device.
        positions = plan_.positions.bind(backing_).slice(0, pos[0], width);
    } else if (decode) {
        upload_pinned(ids.data, input.data(), ids.bytes(), stream);
        upload_pinned(positions.data, pos.data(), positions.bytes(), stream);
    } else {
        upload_pinned(ids.data, lane(rows[0]).tokens.data() + pos[0], ids.bytes(), stream);
        positions = plan_.positions.bind(backing_).slice(0, pos[0], width);
        if (recurrent.size() > sequence.size()) { throw std::invalid_argument("too many Mistral 5 GDP layers"); }
        for (std::size_t i = 0; i < recurrent.size(); ++i) {
            sequence[i] = {recurrent[i].history.slice(2, slots[0], 1),
                           recurrent[i].recurrent.slice(3, slots[0], 1)};
        }
        recurrent = std::span(sequence).first(recurrent.size());
    }
    for (auto& cache : state_.attention) {
        if (cache.layer.kv.window.present()) { cache.layer.kv.window.slots = selectors; }
    }
    TrunkCall call{.recurrent = recurrent, .attention = state_.attention, .residency = sources_};
    if (cache_) {
        // Only single-pass calls can land. Larger batches reuse the
        // same staging slots over multiple passes.
        cache_->before_round(stream, !model_.lossless && decode && n * 10 <= plan_.staging_slots);
        call.route_log = cache_->route_log();
        call.route_stride = cache_->route_stride();
    }
    call.sparse = {.batch = {.block_tables = pages, .table_rows = selectors, .positions = positions,
                              .batch = batch, .width = width,
                              .context_bound = *std::max_element(pos.begin(), pos.begin() + batch) + width},
                   .index_tables = pages, .index_slots = append, .max_context = plan_.context};
    GdnReplayRecords records;
    if (verify) {
        records = records_.narrowed(width, 1);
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
    if (plan_.drafts && !verify) { record_history(pos[0], width); }
    if (cache_) {
        // The compute stream has joined the expert stream at every merge.
        // Reuse the sampler's fence for a final chunk or decode batch.
        cache_->enqueue_route_download(stream, n);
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
