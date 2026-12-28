#include "infernix/ops/token_penalties.h"
#include "models/inkling2/program/program_impl.h"
#include "models/score_logits.h"

namespace infernix::models::inkling2::detail {

std::shared_ptr<const ConstraintPlan> ProgramImpl::compile_constraint(const TokenConstraint& constraint) {
    if (constraint.empty()) {
        // Observe lists and logits capture belong to steps: without any they would be dropped.
        if (!constraint.observe.empty() || constraint.capture_logits) {
            throw std::invalid_argument("constraint observations need constraint steps");
        }
        return nullptr;
    }
    auto plan = std::make_shared<ConstraintPlan>();
    for (const std::vector<TokenId>& step : constraint.steps) {
        if (step.empty() || step.size() > kMaximumConstraintChoices) {
            throw std::invalid_argument("constraint step has an invalid token count");
        }
        for (const TokenId id : step) {
            if (id < 0 || id >= vocab_) { throw std::invalid_argument("constraint token is outside the public token domain"); }
        }
        if (step.size() == 1) {
            plan->steps.push_back(-2 - step.front());
            continue;
        }
        auto set = std::find(plan->sets.begin(), plan->sets.end(), step);
        if (set == plan->sets.end()) {
            if (plan->sets.size() == kMaximumConstraintSets) {
                throw std::invalid_argument("constraint uses too many distinct token sets");
            }
            set = plan->sets.insert(plan->sets.end(), step);
        }
        plan->steps.push_back(static_cast<std::int32_t>(set - plan->sets.begin()));
    }
    for (const std::vector<TokenId>& observed : constraint.observe) {
        if (observed.size() > static_cast<std::size_t>(ops::kTokenObserveTokens)) {
            throw std::invalid_argument("constraint step observes too many tokens");
        }
        for (const TokenId id : observed) {
            if (id < 0 || id >= vocab_) { throw std::invalid_argument("observed token is outside the public token domain"); }
        }
    }
    plan->observe        = constraint.observe;
    plan->capture_logits = constraint.capture_logits;
    plan->serial         = next_constraint_serial_++;
    return plan;
}

void ProgramImpl::stage_constraints(std::span<const std::uint32_t> lanes) {
    staged_constraint_      = false;
    staged_constraint_rows_ = lanes.size();
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        staged_descriptors_[row] = -1;
        const Lane& lane         = lanes_[lanes[row]];
        if (!lane.constraint) { continue; }
        const std::size_t step = lane.tokens.size() - lane.prompt_tokens;
        if (step >= lane.constraint->steps.size()) {
            throw std::logic_error("Inkling 2: a constrained row samples past its last step");
        }
        const std::int32_t d     = lane.constraint->steps[step];
        staged_descriptors_[row] = d >= 0 ? static_cast<std::int32_t>(lanes[row] * kMaximumConstraintSets) + d : d;
        staged_steps_[row]       = step;
        staged_constraint_       = true;
    }
    if (!staged_constraint_) { return; }
    const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
    auto* host              = static_cast<std::int32_t*>(constraint_host_->data());
    auto* device            = static_cast<std::int32_t*>(constraint_.p);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t index = lanes[row];
        const Lane& lane          = lanes_[index];
        if (!lane.constraint || constraint_serials_[index] == lane.constraint->serial) { continue; }
        const std::size_t first = static_cast<std::size_t>(index) * kMaximumConstraintSets;
        std::int32_t* choices   = host + w.choices + first * ops::kTokenConstraintChoices;
        std::int32_t* counts    = host + w.counts + first;
        std::fill(choices, choices + kMaximumConstraintSets * ops::kTokenConstraintChoices, 0);
        std::fill(counts, counts + kMaximumConstraintSets, 0);
        for (std::size_t set = 0; set < lane.constraint->sets.size(); ++set) {
            std::copy(lane.constraint->sets[set].begin(), lane.constraint->sets[set].end(),
                      choices + set * ops::kTokenConstraintChoices);
            counts[set] = static_cast<std::int32_t>(lane.constraint->sets[set].size());
        }
        upload_pinned(device + w.choices + first * ops::kTokenConstraintChoices, choices,
                      4ULL * kMaximumConstraintSets * ops::kTokenConstraintChoices, device_.stream);
        upload_pinned(device + w.counts + first, counts, 4ULL * kMaximumConstraintSets, device_.stream);
        constraint_serials_[index] = lane.constraint->serial;
    }
    std::copy_n(staged_descriptors_.begin(), lanes.size(), host + w.descriptors);
    upload_pinned(device + w.descriptors, host + w.descriptors, 4ULL * lanes.size(), device_.stream);
    std::int32_t* observe = host + w.observe;
    std::fill(observe, observe + lanes.size() * ops::kTokenObserveTokens, -1);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const Lane& lane = lanes_[lanes[row]];
        if (staged_descriptors_[row] == -1 || staged_steps_[row] >= lane.constraint->observe.size()) { continue; }
        const std::vector<TokenId>& tokens = lane.constraint->observe[staged_steps_[row]];
        std::copy(tokens.begin(), tokens.end(), observe + row * ops::kTokenObserveTokens);
    }
    upload_pinned(device + w.observe, observe, 4ULL * lanes.size() * ops::kTokenObserveTokens, device_.stream);
}

void ProgramImpl::constrain_staged(float* logits, std::size_t rows) {
    const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
    auto* device            = static_cast<std::int32_t*>(constraint_.p);
    const auto columns      = static_cast<std::int32_t>(rows);
    captured_rows_.clear();
    for (std::size_t row = 0; row < rows; ++row) {
        const Lane& lane = lanes_[sample_lanes_[row]];
        if (staged_descriptors_[row] == -1 || !lane.constraint->capture_logits) { continue; }
        captured_rows_.resize(rows * static_cast<std::size_t>(vocab_));
        CUDA_CHECK(cudaMemcpyAsync(captured_rows_.data() + row * vocab_, logits + row * vocab_,
                                   static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToHost, device_.stream));
    }
    const auto sets = static_cast<std::int32_t>(w.sets);
    Tensor in(logits, DType::FP32, {vocab_, columns});
    const Tensor choices(device + w.choices, DType::I32, {ops::kTokenConstraintChoices, sets});
    const Tensor counts(device + w.counts, DType::I32, {sets});
    const Tensor descriptors(device + w.descriptors, DType::I32, {columns});
    Tensor records(device + w.records, DType::FP32, {ops::kTokenConstraintRecord, columns});
    const Tensor observe(device + w.observe, DType::I32, {ops::kTokenObserveTokens, columns});
    Tensor observed(device + w.observed, DType::FP32, {ops::kTokenObserveRecord, columns});
    ops::constrain_logits(in, nullptr, descriptors, choices, counts, vocab_, records, &observe, &observed,
                          device_.stream);
    auto* const host             = static_cast<std::int32_t*>(constraint_host_->data());
    const PinnedResult results[] = {{host + w.records, device + w.records, 4 * rows * ops::kTokenConstraintRecord},
                                    {host + w.observed, device + w.observed, 4 * rows * ops::kTokenObserveRecord}};
    store_pinned_group(results, device_.stream);
}

void ProgramImpl::take_constraint_draws(std::size_t rows) {
    const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
    const auto* const host = static_cast<const float*>(constraint_host_->data()); // finish_sample has waited for the stream
    const std::span<const float> records(host + w.records, rows * ops::kTokenConstraintRecord);
    const std::span<const float> observed(host + w.observed, rows * ops::kTokenObserveRecord);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::int32_t d = staged_descriptors_[row];
        if (d == -1) { continue; }
        Lane& lane              = lanes_[sample_lanes_[row]];
        const ConstraintPlan& p = *lane.constraint;
        const std::int32_t set  = d >= 0 ? d - static_cast<std::int32_t>(sample_lanes_[row] * kMaximumConstraintSets) : -1;
        const std::size_t count = set >= 0 ? p.sets[static_cast<std::size_t>(set)].size() : 1U;
        const float* record     = records.data() + row * ops::kTokenConstraintRecord;
        ConstrainedDraw draw{.token         = sampled_tokens_[row],
                             .probabilities = std::vector<float>(record, record + count),
                             .mass          = record[ops::kTokenConstraintChoices],
                             .log_mass      = record[ops::kTokenConstraintChoices + 1]};
        if (staged_steps_[row] < p.observe.size()) {
            const float* values = observed.data() + row * ops::kTokenObserveRecord;
            draw.observed_logprobs.assign(values, values + p.observe[staged_steps_[row]].size());
            draw.top_logprob = values[ops::kTokenObserveTokens];
        }
        if (p.capture_logits) {
            draw.logits.assign(captured_rows_.begin() + static_cast<std::ptrdiff_t>(row * vocab_),
                               captured_rows_.begin() + static_cast<std::ptrdiff_t>((row + 1) * vocab_));
        }
        lane.constraint_round = {std::move(draw)};
    }
}

void ProgramImpl::launch_sample(std::size_t rows, std::span<const std::int32_t> logit_rows, std::int32_t purpose, const float* logits) {
        if (logits == nullptr) { logits = call_logits(); }
        bool identity = true;
        for (std::size_t i = 0; i < rows; ++i) { identity = identity && logit_rows[i] == static_cast<std::int32_t>(i); }
        if (!identity) {
            // Plain rounds only (at most a row a lane): a verify call samples its columns in order.
            if (rows > lanes_.size()) { throw std::logic_error("Inkling 2: a gathered sample of more rows than lanes"); }
            if (gathered_.bytes == 0) { gathered_ = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * lanes_.size()); }
            for (std::size_t i = 0; i < rows; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(gathered_.p) + i * vocab_,
                    logits + static_cast<std::size_t>(logit_rows[i]) * vocab_,
                    static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToDevice, device_.stream));
            }
            logits = static_cast<const float*>(gathered_.p);
        }
        // A token-constrained row's logits are masked to its step's tokens (records written) before the sampler reads them.
        if (staged_constraint_) { constrain_staged(const_cast<float*>(logits), rows); }
        // Any lane may sample the whole vocabulary (top_k 0, JM-40) and the call is in captured graphs, so every call
        // but the lossless route's (which never does) declares such rows. A DSpark round of several rows samples its
        // columns 8 at a time: the sampler's own route for the widths plain decoding and a one-row round use, so each
        // column draws as it would there (and the workspace stays sized for 8 rows).
        for (std::size_t first = 0; first < rows; first += kMaximumConcurrency) {
            const auto count = static_cast<std::int32_t>(std::min<std::size_t>(kMaximumConcurrency, rows - first));
            const Tensor in(const_cast<float*>(logits) + first * static_cast<std::size_t>(vocab_), DType::FP32,
     {vocab_, count});
            Tensor out(static_cast<std::int32_t*>(sampled_.p) + first, DType::I32, {count});
            const Tensor positions(static_cast<std::int32_t*>(positions_.p) + first, DType::I32, {count});
            ops::sample(in, out, vocab_, static_cast<const ops::SamplingConfig*>(configs_.p) + first, positions, purpose,
 sampling_, device_.stream, !o_.lossless);
        }
        // By the SMs: a snapshot on its way to the Host may hold the copy engine for milliseconds.
        const PinnedResult result{host_sampled_, sampled_.p, 4 * rows};
        store_pinned_group({&result, 1}, device_.stream);
    }

void ProgramImpl::penalize_columns(std::uint32_t index, std::span<const TokenId> inputs) {
    if (!staged_penalties_) { return; }
    const ResolvedSamplingParameters& s = lanes_[index].options.sampling;
    std::array<ops::TokenPenalty, kMaxSampleRows> columns{};
    const std::size_t n = inputs.size();
    if (n > columns.size()) { throw std::logic_error("Inkling 2: a penalised verify call of too many columns"); }
    for (std::size_t c = 0; c < n; ++c) {
        columns[c] = {.token_counts = lane_counts(index), .presence = s.presence_penalty, .frequency = s.frequency_penalty, .drafts = static_cast<std::int32_t>(c)};
    }
    if (column_penalties_.bytes == 0) { column_penalties_ = DeviceBuffer((sizeof(ops::TokenPenalty) + sizeof(TokenId)) * kMaxSampleRows); }
    auto* const ids = static_cast<std::byte*>(column_penalties_.p) + sizeof(ops::TokenPenalty) * kMaxSampleRows;
    const PinnedUpload uploads[] = {{column_penalties_.p, columns.data(), sizeof(ops::TokenPenalty) * n}, {ids, inputs.data(), sizeof(TokenId) * n}};
    upload_pinned_group(uploads, device_.stream);
    Tensor logits(const_cast<float*>(call_logits()), DType::FP32, {vocab_, static_cast<std::int32_t>(n)});
    ops::apply_token_penalties(logits, vocab_, static_cast<const ops::TokenPenalty*>(column_penalties_.p), reinterpret_cast<const std::int32_t*>(ids),
                               device_.stream);
}

void ProgramImpl::count_kept(std::uint32_t index, std::int32_t kept) {
    if (!staged_penalties_) { return; }
    const Tensor ids(sampled_.p, DType::I32, {kept});
    Tensor counts(lane_counts(index), DType::I32, {vocab_});
    ops::increment_token_counts(ids, counts, device_.stream);
}

void ProgramImpl::check_moe_error() {
    if (inkling2::testing::take_forced_stall()) {
        // A real stall's aftermath: the error word and the counters the stalled call left.
        // moe_single runs in decode calls, on their A16 workspace.
        ops::w4a4_moe::testing::leave_stalled_single_counters(forward_.buffers().moe_decode, device_.stream);
        *forward_.buffers().moe.error |= ops::w4a4_moe::kErrorDownStalled; // through the kernels' own pointer
    }
    const std::uint32_t word = *static_cast<volatile std::uint32_t*>(moe_error_);
    if (word == 0) { return; }
    *moe_error_ = 0;
    forward_.clear_moe_counters(device_.stream);
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    for (Lane& lane : lanes_) {
        if (lane.bound) { lane.prefix.withdraw = true; }
    }
    throw runtime::RecoverableExecutionError(
        "Inkling 2: an expert's down pass waited past its bound for its h (error word " + std::to_string(word) +
        "); the call's expert output is incomplete");
}

void ProgramImpl::synchronize_seen() {
    if (unpackable_.p != nullptr) {
        const PinnedResult result{host_unpackable_, unpackable_.p, 4 * kMaximumConcurrency};
        store_pinned_group({&result, 1}, device_.stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    if (unpackable_.p != nullptr) { std::copy_n(host_unpackable_, kMaximumConcurrency, unpackable_seen_.begin()); }
}

void ProgramImpl::finish_sample(std::size_t rows, bool verify) {
    const auto wait = Clock::now();
    synchronize_seen();
    wait_ns_ += elapsed_ns(wait);
    check_moe_error();
    for (std::size_t row = 0; row < rows; ++row) {
        sampled_tokens_[row] = host_sampled_[row];
        const bool unpackable = !verify && unpackable_seen_[sample_lanes_[row]] != kNoPosition;
        // A plain row's one position with no legal token (its sampler drew the filler) fails it; a verify call's
        // dead positions count only where they are accepted (decode_dspark).
        const bool dead       = !verify && (mask_dead_[row] & 1U) != 0;
        // runtime::testing's fault injection reports a plain row as non-finite, as the other families do.
        const bool nonfinite  = nonfinite_[row] != 0 || (!verify && runtime::testing::take_nonfinite_fault());
        failures_[row]        = nonfinite            ? runtime::PendingRowFailure::NonFiniteLogits
                                : unpackable         ? runtime::PendingRowFailure::UnpackableKv
                                : dead               ? runtime::PendingRowFailure::ConstraintDeadEnd
                                                     : runtime::PendingRowFailure::None;
        // A request whose state may be wrong takes back what it published (release_prefix); a dead end's state is
        // right. A verify call's columns count only where kept (decode_dspark decides).
        if (!verify && failures_[row] != runtime::PendingRowFailure::None &&
            failures_[row] != runtime::PendingRowFailure::ConstraintDeadEnd && sample_lanes_[row] < lanes_.size()) {
            lanes_[sample_lanes_[row]].prefix.withdraw = true;
        }
    }
    if (!verify && staged_constraint_) { take_constraint_draws(rows); }
}

void ProgramImpl::decode_graph(std::int32_t lanes, std::int32_t columns, std::span<const std::uint32_t> rows, std::span<const std::int32_t> logit_rows, runtime::TokenMaskProvider* masks, float* device_ms) {
        stage_sample(rows, logit_rows, ops::kSamplePurposeDecode, masks);
        // A round with a constrained row (a grammar's masks, a token constraint) runs the forward's graph alone, fills
        // the masks while it runs, then constrains and samples.
        const bool sample        = draws_in_graph();
        const std::uint64_t key  = (sample ? 0ULL : kForwardOnlyGraph) | static_cast<std::uint64_t>(lanes) << 32 |
            static_cast<std::uint32_t>(columns);
        // A graph samples the call's rows in column order; rows given in another order are gathered eagerly.
        bool identity = true;
        for (std::size_t i = 0; i < rows.size(); ++i) { identity = identity && logit_rows[i] == static_cast<std::int32_t>(i); }
        if (!identity) {
            run_decode_call(columns, DraftContext::Columns);
            fill_staged_masks(masks);
            launch_sample(rows.size(), logit_rows, ops::kSamplePurposeDecode);
            finish_sample(rows.size());
            return;
        }
        auto found = graphs_.find(key);
        if (found == graphs_.end()) { found = capture_decode(lanes, columns, sample); }
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream)); }
        found->second.launch(device_.stream);
        if (!sample) {
            fill_staged_masks(masks);
            launch_sample(rows.size(), logit_rows, ops::kSamplePurposeDecode);
        }
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream)); }
        finish_sample(rows.size());
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventElapsedTime(device_ms, round_events_[2], round_events_[3])); }
    }

std::map<std::uint64_t, DecodeGraphExecutable>::iterator ProgramImpl::capture_decode(std::int32_t lanes, std::int32_t columns, bool sample) {
        std::vector<std::int32_t> identity(static_cast<std::size_t>(columns));
        for (std::int32_t i = 0; i < columns; ++i) { identity[static_cast<std::size_t>(i)] = i; }
        DecodeGraphDefinition definition;
        definition.capture(device_.stream, [&] {
            run_decode_call(columns, DraftContext::Columns);
            if (sample) { launch_sample(static_cast<std::size_t>(columns), identity, ops::kSamplePurposeDecode); }
        });
        const std::uint64_t key = (sample ? 0ULL : kForwardOnlyGraph) | static_cast<std::uint64_t>(lanes) << 32 |
                                  static_cast<std::uint32_t>(columns);
        DecodeGraphExecutable exec;
        instantiate_graph(exec, definition, key);
        return graphs_.emplace(key, std::move(exec)).first;
    }

void ProgramImpl::instantiate_graph(DecodeGraphExecutable& exec, const DecodeGraphDefinition& definition, std::uint64_t key) {
    round_captured_ = true; // the round's times are no sample of the cost line (decode_dspark_rows)
    const std::uint64_t before = device_use();
    exec.instantiate(definition);
    exec.upload(device_.stream);
    const std::uint64_t after = device_use();
    const std::uint64_t taken = after > before ? after - before : 0U;
    graph_bytes_.fetch_add(taken, std::memory_order_relaxed);
    const std::uint32_t count = graph_executables_.fetch_add(1, std::memory_order_relaxed) + 1U;
    if (o_.diagnostics.callback) {
        constexpr double kMiB = 1024.0 * 1024.0;
        char text[200];
        std::snprintf(text, sizeof(text),
                      "Inkling 2: CUDA graph %u (key %016llx) took %.1f MiB; %u executables %.1f MiB of the %.0f MiB "
                      "allowance",
                      count, static_cast<unsigned long long>(key), static_cast<double>(taken) / kMiB, count,
                      static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / kMiB,
                      static_cast<double>(plan_.graphs) / kMiB);
        report(DiagnosticLevel::Debug, text); // never throws: the graph is not yet the cache's (RX-1000)
    }
}

void ProgramImpl::capture_round_graphs() {
    const auto max = static_cast<std::int32_t>(lanes_.size());
    for (std::int32_t lanes = 1; lanes <= max; ++lanes) {
        for (std::int32_t columns = 1; columns <= lanes; ++columns) {
            CallPlan call;
            call.first.assign(static_cast<std::size_t>(lanes), 0);
            for (std::int32_t c = 0; c < columns; ++c) {
                call.tokens.push_back(0);
                call.lane.push_back(lanes - columns + c);
                call.position.push_back(0);
            }
            upload(call, false);
            (void)capture_decode(lanes, columns, false);
        }
    }
    if (!drafting() && copy_window() == 0) { return; }
    // A one-row round verifies its anchor and k drafts: DSpark's and DFlash2's at most a block's, copies' their window.
    const std::int32_t widest =
        std::max(drafting() ? ops::inkling2::kDSparkBlock : 0, static_cast<std::int32_t>(copy_window()) + 1);
    for (std::int32_t lane = 0; lane < max; ++lane) {
        for (std::int32_t columns = 1; columns <= widest; ++columns) {
            CallPlan call;
            call.first.assign(static_cast<std::size_t>(lane) + 1, 0);
            for (std::int32_t i = 0; i < columns; ++i) {
                call.tokens.push_back(0);
                call.lane.push_back(lane);
                call.position.push_back(i);
            }
            for (const bool sample : {true, false}) {
                upload(call, false);
                (void)verify_graph(static_cast<std::uint32_t>(lane), columns, sample);
            }
        }
    }
    if (dflash2_) {
        (void)draft_graph(DFlash2Drafter::kDrafts);
        for (std::int32_t rows = 1; rows <= max; ++rows) { (void)commit_graph(rows); }
    } else if (drafter_) {
        for (std::int32_t steps = 1; steps <= ops::inkling2::kMarkovSteps; ++steps) { (void)draft_graph(steps); }
    }
    // Rounds of several rows: each batch size's verify widths (2 .. a block) and draft step counts.
    const std::int32_t draft_counts = dflash2_ ? 1 : drafter_ ? ops::inkling2::kMarkovSteps : 0;
    const std::int64_t rows_graphs  = static_cast<std::int64_t>(max - 1) * (ops::inkling2::kDSparkBlock - 1 + draft_counts);
    if (max < 2 || rows_graphs > kRowsGraphs) { return; }
    for (std::int32_t rows = 2; rows <= max; ++rows) {
        for (std::int32_t width = 2; width <= ops::inkling2::kDSparkBlock; ++width) {
            CallPlan call;
            call.first.assign(lanes_.size(), 0);
            call.group_width = ops::inkling2::kDSparkBlock;
            for (std::int32_t r = 0; r < rows; ++r) {
                for (std::int32_t i = 0; i < width; ++i) {
                    call.tokens.push_back(0);
                    call.lane.push_back(r);
                    call.position.push_back(i);
                }
            }
            upload(call, false);
            (void)rows_verify_graph(rows, width);
        }
        if (dflash2_) {
            (void)rows_draft_graph(rows, DFlash2Drafter::kDrafts);
        } else if (drafter_) {
            for (std::int32_t steps = 1; steps <= ops::inkling2::kMarkovSteps; ++steps) { (void)rows_draft_graph(rows, steps); }
        }
    }
}

void ProgramImpl::capture_decode_graphs() {
    const auto max = static_cast<std::int32_t>(lanes_.size());
    for (std::int32_t lanes = 1; lanes <= max; ++lanes) {
        for (std::int32_t columns = 1; columns <= lanes; ++columns) {
            CallPlan call;
            call.first.assign(static_cast<std::size_t>(lanes), 0);
            for (std::int32_t c = 0; c < columns; ++c) {
                call.tokens.push_back(0);
                call.lane.push_back(lanes - columns + c);
                call.position.push_back(0);
            }
            upload(call, false); // free lanes: their rows name the scratch page
            (void)capture_decode(lanes, columns);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
}

bool ProgramImpl::device_readout() const {
    if (o_.lossless || testing::host_prompt_readout()) { return false; }
    return true;
}

void ProgramImpl::enqueue_readouts(std::span<const std::uint32_t> lanes) {
    if (lanes.size() > kMaximumConcurrency) { throw std::logic_error("Inkling 2: a readout of more than 8 rows"); }
    const bool any = std::any_of(lanes.begin(), lanes.end(), [&](std::uint32_t index) {
        return !lanes_[index].options.readout_tokens.empty();
    });
    if (!any) { return; }
    const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
    auto* host              = static_cast<std::int32_t*>(constraint_host_->data());
    auto* device            = static_cast<std::int32_t*>(constraint_.p);
    const auto columns      = static_cast<std::int32_t>(lanes.size());
    std::int32_t* ids       = host + w.readout_ids;
    std::int32_t* counts    = host + w.readout_counts;
    for (std::size_t column = 0; column < lanes.size(); ++column) {
        const std::vector<TokenId>& tokens = lanes_[lanes[column]].options.readout_tokens;
        counts[column]                     = tokens.empty() ? -1 : static_cast<std::int32_t>(tokens.size());
        std::copy(tokens.begin(), tokens.end(), ids + column * ops::kReadoutIds);
    }
    upload_pinned(device + w.readout_ids, ids, 4ULL * ops::kReadoutIds * lanes.size(), device_.stream);
    upload_pinned(device + w.readout_counts, counts, 4ULL * lanes.size(), device_.stream);
    const Tensor logits(const_cast<float*>(call_logits()), DType::FP32, {vocab_, columns});
    const Tensor id_tensor(device + w.readout_ids, DType::I32, {ops::kReadoutIds, columns});
    const Tensor count_tensor(device + w.readout_counts, DType::I32, {columns});
    const std::int32_t tiles = ops::readout_tiles(vocab_);
    Tensor work(device + w.readout_work, DType::FP32, {ops::kReadoutTileWords * tiles, columns});
    Tensor records(device + w.readout_records, DType::FP32, {ops::kReadoutRecord, columns});
    ops::readout_logits(logits, id_tensor, count_tensor, vocab_, work, records, device_.stream);
    const PinnedResult result{host + w.readout_records, device + w.readout_records, 4ULL * ops::kReadoutRecord * lanes.size()};
    store_pinned_group({&result, 1}, device_.stream);
}

PromptReadout ProgramImpl::take_readout(const Lane& lane, std::size_t column) const {
    const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
    const auto* record =
        static_cast<const float*>(constraint_host_->data()) + w.readout_records + column * ops::kReadoutRecord;
    PromptReadout out;
    for (std::size_t i = 0; i < lane.options.readout_tokens.size(); ++i) { out.logprobs.push_back(record[2 + i]); }
    out.top_token   = static_cast<TokenId>(record[1]);
    out.top_logprob = record[0];
    return out;
}

PromptReadout ProgramImpl::readout(const Lane& lane, std::int32_t column) {
    std::vector<float> row(static_cast<std::size_t>(vocab_));
    CUDA_CHECK(cudaMemcpyAsync(row.data(), call_logits() + static_cast<std::size_t>(column) * vocab_, row.size() * 4,
                               cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    std::int32_t top = 0;
    for (std::int32_t v = 1; v < vocab_; ++v) {
        if (row[v] > row[top]) { top = v; }
    }
    // log1p of the sum beside the maximum: a near-certain token keeps its tiny log-probability (DR-613).
    const LogNormalizer norm = log_normalizer(row);
    PromptReadout out;
    for (const TokenId id : lane.options.readout_tokens) { out.logprobs.push_back(static_cast<float>(norm.logprob(row[id]))); }
    out.top_token   = top;
    out.top_logprob = static_cast<float>(norm.logprob(row[top]));
    return out;
}

} // namespace infernix::models::inkling2::detail
