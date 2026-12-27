// /v1/decide for Qwen4: constrained generation (TokenConstraint) and prompt readouts. A round's
// constrained rows mask their logits with ops::constrain_logits before the sampler or the draft
// acceptance reads them; the probability records of the tokens a round produced become the request's
// ConstrainedDraws as its tokens commit. A readout reads the prompt's next-token distribution from the
// logits its first token is sampled from, before any mask.

#include "models/qwen4/program/program_impl.h"
#include "core/plan_exceeded.h"

#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen4::detail {

namespace {

constexpr std::size_t kSets     = kMaximumConstraintSets;
constexpr std::size_t kChoices  = ops::kTokenConstraintChoices;
constexpr std::size_t kRecord   = ops::kTokenConstraintRecord;
constexpr std::size_t kObserve  = ops::kTokenObserveTokens;
constexpr std::size_t kObserved = ops::kTokenObserveRecord;

} // namespace

// The constraint_ buffer: choices [kChoices, lanes x kSets], counts [lanes x kSets], descriptors
// [columns], records [kRecord, columns], observe [kObserve, columns], observed [kObserved, columns]
// (all 4-byte words; columns = lanes x max width).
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
            if (id < 0 || id >= token_domain_) {
                throw std::invalid_argument("constraint token is outside the public token domain");
            }
        }
        if (step.size() == 1) {
            plan->steps.push_back(-2 - step.front());
            continue;
        }
        auto set = std::find(plan->sets.begin(), plan->sets.end(), step);
        if (set == plan->sets.end()) {
            if (plan->sets.size() == kSets) { throw std::invalid_argument("constraint uses too many distinct token sets"); }
            set = plan->sets.insert(plan->sets.end(), step);
        }
        plan->steps.push_back(static_cast<std::int32_t>(set - plan->sets.begin()));
    }
    for (const std::vector<TokenId>& observed : constraint.observe) {
        if (observed.size() > kObserve) { throw std::invalid_argument("constraint step observes too many tokens"); }
        for (const TokenId id : observed) {
            if (id < 0 || id >= token_domain_) {
                throw std::invalid_argument("observed token is outside the public token domain");
            }
        }
    }
    plan->observe        = constraint.observe;
    plan->capture_logits = constraint.capture_logits;
    plan->serial         = next_constraint_serial_++;
    return plan;
}

bool ProgramImpl::stage_constraints(std::span<const std::uint32_t> lanes, const RoundColumns& round) {
    constraint_columns_ = 0;
    if (std::none_of(lanes.begin(), lanes.end(), [&](std::uint32_t l) { return lanes_[l].constraint != nullptr; })) {
        return false;
    }
    const cudaStream_t s = device_.stream;
    const auto columns   = static_cast<std::size_t>(round.columns());
    const auto begin     = [&](std::size_t row) { return static_cast<std::size_t>(round.begin(static_cast<std::int32_t>(row))); };
    const auto width     = [&](std::size_t row) { return static_cast<std::size_t>(round.count(static_cast<std::int32_t>(row))); };
    if (!within_plan(columns <= constraint_host_.size())) { throw PlanExceeded("Qwen4: a constrained round is wider than its table"); }
    const std::size_t sets_total = static_cast<std::size_t>(options_.max_concurrency) * kSets;
    auto* const words            = static_cast<std::int32_t*>(constraint_.p);
    // Every upload stages its words at their offsets in constraint_pinned_ and is read by the SMs
    // (upload_pinned), so a constrained round never waits on the copy engine or on a pageable
    // staging copy (W7). Both callers synchronize the device before they stage again.
    auto* const pinned = static_cast<std::int32_t*>(constraint_pinned_.data());
    std::fill(constraint_host_.begin(), constraint_host_.begin() + static_cast<std::ptrdiff_t>(columns), -1);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t index = lanes[row];
        const Lane& lane          = lanes_[index];
        if (!lane.constraint) { continue; }
        const ConstraintPlan& plan = *lane.constraint;
        if (constraint_serials_[index] != plan.serial) {
            // The lane's set columns: written once per request.
            std::int32_t* choices = pinned + index * kSets * kChoices;
            std::int32_t* counts  = pinned + sets_total * kChoices + index * kSets;
            std::fill(choices, choices + kSets * kChoices, 0);
            std::fill(counts, counts + kSets, 0);
            for (std::size_t set = 0; set < plan.sets.size(); ++set) {
                std::copy(plan.sets[set].begin(), plan.sets[set].end(), choices + set * kChoices);
                counts[set] = static_cast<std::int32_t>(plan.sets[set].size());
            }
            upload_pinned(words + index * kSets * kChoices, choices, 4ULL * kSets * kChoices, s);
            upload_pinned(words + sets_total * kChoices + index * kSets, counts, 4ULL * kSets, s);
            constraint_serials_[index] = plan.serial;
        }
        // Column j of the row samples output step (generated tokens) + j.
        const std::size_t first = lane.history.size() - lane.prompt_tokens;
        for (std::size_t j = 0; j < width(row) && first + j < plan.steps.size(); ++j) {
            const std::int32_t d              = plan.steps[first + j];
            constraint_host_[begin(row) + j] = d >= 0 ? static_cast<std::int32_t>(index * kSets) + d : d;
        }
    }
    std::int32_t* descriptors = pinned + sets_total * (kChoices + 1);
    std::copy_n(constraint_host_.begin(), columns, descriptors);
    upload_pinned(words + sets_total * (kChoices + 1), descriptors, 4ULL * columns, s);
    // Every constrained round stages its observe lists: -1 where the step observes nothing.
    std::int32_t* observe = pinned + observe_offset();
    std::fill(observe, observe + columns * kObserve, -1);
    constraint_observes_ = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const Lane& lane = lanes_[lanes[row]];
        if (!lane.constraint || lane.constraint->observe.empty()) { continue; }
        constraint_observes_    = true;
        const std::size_t first = lane.history.size() - lane.prompt_tokens;
        for (std::size_t j = 0; j < width(row) && first + j < lane.constraint->observe.size(); ++j) {
            const std::vector<TokenId>& tokens = lane.constraint->observe[first + j];
            std::copy(tokens.begin(), tokens.end(), observe + (begin(row) + j) * kObserve);
        }
    }
    upload_pinned(words + observe_offset(), observe, 4ULL * columns * kObserve, s);
    // The columns whose whole rows constrain() copies (TokenConstraint::capture_logits).
    capture_columns_.assign(columns, 0);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const Lane& lane = lanes_[lanes[row]];
        if (!lane.constraint || !lane.constraint->capture_logits) { continue; }
        const std::size_t first = lane.history.size() - lane.prompt_tokens;
        for (std::size_t j = 0; j < width(row) && first + j < lane.constraint->steps.size(); ++j) {
            capture_columns_[begin(row) + j] = 1;
        }
    }
    constraint_columns_ = static_cast<std::int32_t>(columns);
    return true;
}

std::size_t ProgramImpl::observe_offset() const noexcept {
    const std::size_t sets_total = static_cast<std::size_t>(options_.max_concurrency) * kSets;
    return sets_total * (kChoices + 1) + constraint_host_.size() * (1 + kRecord);
}

void ProgramImpl::constrain(Tensor& logits, Tensor* argmax) {
    const std::int32_t columns = constraint_columns_;
    if (columns == 0 || logits.ne[1] != columns) { throw std::logic_error("Qwen4: constrained logits do not match the staged round"); }
    const auto sets_total = static_cast<std::int32_t>(options_.max_concurrency * kSets);
    auto* const words     = static_cast<std::int32_t*>(constraint_.p);
    const Tensor choices(words, DType::I32, {static_cast<std::int32_t>(kChoices), sets_total});
    const Tensor counts(words + sets_total * kChoices, DType::I32, {sets_total});
    const Tensor descriptors(words + sets_total * (kChoices + 1), DType::I32, {columns});
    Tensor records(words + sets_total * (kChoices + 1) + constraint_host_.size(), DType::FP32,
                   {static_cast<std::int32_t>(kRecord), columns});
    const Tensor observe(words + observe_offset(), DType::I32, {static_cast<std::int32_t>(kObserve), columns});
    Tensor observed(words + observe_offset() + constraint_host_.size() * kObserve, DType::FP32,
                    {static_cast<std::int32_t>(kObserved), columns});
    if (std::find(capture_columns_.begin(), capture_columns_.end(), std::uint8_t{1}) != capture_columns_.end()) {
        // The capturing columns' whole head rows, before the mask, as CausalScoring returns them (padding columns
        // past the token domain included). Measurement only: the copies wait for the round. Every caller is a
        // host-launched step after the forward, never a captured graph.
        const std::size_t element = logits.dtype == DType::FP32 ? 4 : 2;
        const std::size_t row     = static_cast<std::size_t>(logits.ne[0]) * element;
        capture_dtype_            = logits.dtype;
        capture_vocab_            = static_cast<std::size_t>(logits.ne[0]);
        capture_rows_.resize(static_cast<std::size_t>(columns) * row);
        for (std::int32_t c = 0; c < columns; ++c) {
            if (capture_columns_[static_cast<std::size_t>(c)] == 0) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(capture_rows_.data() + static_cast<std::size_t>(c) * row,
                                       static_cast<const std::byte*>(logits.data) +
                                           static_cast<std::size_t>(c) * static_cast<std::size_t>(logits.ne[0]) * element,
                                       row, cudaMemcpyDeviceToHost, device_.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    }
    ops::constrain_logits(logits, argmax, descriptors, choices, counts, token_domain_, records, &observe, &observed,
                          device_.stream);
    // The records and observations land in the buffer's pinned image with the round's results (take_constraint_draws).
    auto* const image = static_cast<std::byte*>(constraint_pinned_.data());
    for (const Tensor* const written : {&records, &observed}) {
        if (written == &observed && !constraint_observes_) { continue; }
        CUDA_CHECK(cudaMemcpyAsync(image + (static_cast<const std::byte*>(written->data) - static_cast<const std::byte*>(constraint_.p)),
                                   written->data, written->bytes(), cudaMemcpyDeviceToHost, device_.stream));
    }
}

std::vector<float> ProgramImpl::captured_row(std::size_t column) const {
    const std::size_t vocab = capture_vocab_;
    if (column >= capture_columns_.size() || capture_columns_[column] == 0) {
        throw std::logic_error("Qwen4: a capturing step's logits row was not copied");
    }
    std::vector<float> out(vocab);
    if (capture_dtype_ == DType::FP32) {
        std::memcpy(out.data(), capture_rows_.data() + column * vocab * 4, vocab * 4);
    } else {
        const auto* words = reinterpret_cast<const std::uint16_t*>(capture_rows_.data() + column * vocab * 2);
        for (std::size_t i = 0; i < vocab; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(words[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof bits);
        }
    }
    return out;
}

void ProgramImpl::take_constraint_draws(Lane& lane, std::size_t first_column, std::span<const std::int32_t> tokens) {
    if (!lane.constraint) { return; }
    const ConstraintPlan& plan = *lane.constraint;
    if (first_column + tokens.size() > static_cast<std::size_t>(constraint_columns_)) {
        throw std::logic_error("Qwen4: constraint records are outside the round");
    }
    const std::size_t sets_total = static_cast<std::size_t>(options_.max_concurrency) * kSets;
    // Copied by constrain(), before the round's results the caller waited for.
    const auto* const image = static_cast<const std::int32_t*>(constraint_pinned_.data());
    const auto* const host  = reinterpret_cast<const float*>(image + sets_total * (kChoices + 1) + constraint_host_.size()) +
                             first_column * kRecord;
    const auto* const observed = reinterpret_cast<const float*>(image + observe_offset() + constraint_host_.size() * kObserve) +
                                 first_column * kObserved;
    const std::size_t first = lane.history.size() - lane.prompt_tokens;
    lane.constraint_round.clear();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (first + i >= plan.steps.size()) {
            throw std::logic_error("Qwen4: a constrained request produced a token past its last step");
        }
        const std::int32_t d     = plan.steps[first + i];
        const std::size_t count  = d >= 0 ? plan.sets[static_cast<std::size_t>(d)].size() : 1U;
        const float* record      = host + i * kRecord;
        ConstrainedDraw draw{.token         = tokens[i],
                             .probabilities = std::vector<float>(record, record + count),
                             .mass          = record[kChoices],
                             .log_mass      = record[kChoices + 1]};
        if (!plan.observe.empty()) {
            const float* values = observed + i * kObserved;
            draw.observed_logprobs.assign(values, values + plan.observe[first + i].size());
            draw.top_logprob = values[kObserve];
        }
        if (plan.capture_logits) { draw.logits = captured_row(first_column + i); }
        lane.constraint_round.push_back(std::move(draw));
    }
}

void ProgramImpl::commit_constraint_draws(Lane& lane, std::size_t accepted) {
    if (lane.constraint_round.empty()) { return; }
    if (accepted > lane.constraint_round.size()) {
        throw std::logic_error("Qwen4: a constrained row commits more tokens than it drew");
    }
    lane.constraint_trace.insert(lane.constraint_trace.end(), std::make_move_iterator(lane.constraint_round.begin()),
                                 std::make_move_iterator(lane.constraint_round.begin() + static_cast<std::ptrdiff_t>(accepted)));
    lane.constraint_round.clear();
}

void ProgramImpl::enqueue_prompt_readout(const Lane& lane, std::int32_t column) {
    const std::size_t n = lane.readout.size();
    if (n == 0 || n > kMaximumReadoutTokens) { throw std::invalid_argument("prompt readout names an invalid token count"); }
    const cudaStream_t s = device_.stream;
    // The logits the sampler reads next (before its constraints mask them).
    Tensor logits = read_logits(column + 1).slice(1, column, 1);
    auto scope          = work_->scope();
    const auto count    = static_cast<std::int32_t>(n);
    Tensor ids          = work_->alloc(DType::I32, {count, 1});
    Tensor logprobs     = work_->alloc(DType::FP32, {count, 1});
    Tensor top_id       = work_->alloc(DType::I32, {1, 1});
    Tensor top_logprob  = work_->alloc(DType::FP32, {1, 1});
    upload_pinned(ids.data, lane.readout.data(), 4ULL * n, s);
    ops::target_logprobs(logits, ids, token_domain_, logprobs, s);
    ops::top_logprobs(logits, token_domain_, top_id, top_logprob, s);
    ReadoutRecord& record = readout_record(column);
    CUDA_CHECK(cudaMemcpyAsync(record.logprobs, logprobs.data, 4ULL * n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&record.top_token, top_id.data, sizeof(TokenId), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&record.top_logprob, top_logprob.data, sizeof(float), cudaMemcpyDeviceToHost, s));
}

PromptReadout ProgramImpl::take_prompt_readout(const Lane& lane, std::int32_t column) const {
    const ReadoutRecord& record = readout_record(column);
    PromptReadout readout;
    readout.logprobs.assign(record.logprobs, record.logprobs + lane.readout.size());
    readout.top_token   = record.top_token;
    readout.top_logprob = record.top_logprob;
    return readout;
}

ProgramImpl::ReadoutRecord& ProgramImpl::readout_record(std::int32_t column) const {
    if (column < 0 || static_cast<std::uint32_t>(column) >= options_.max_concurrency) {
        throw std::logic_error("Qwen4: a prompt readout names a row past the lanes");
    }
    return static_cast<ReadoutRecord*>(readout_host_.data())[column];
}

ops::SamplingMask ProgramImpl::grammar_mask(std::size_t row, std::span<const TokenId> drafts) {
    grammar_dead_[row] = 0;
    if (grammar_ == nullptr || !grammar_->constrained(row)) { return {}; }
    if (!within_plan(drafts.size() + 1 <= static_cast<std::size_t>(max_width_))) {
        throw PlanExceeded("Qwen4: a constrained row verifies more positions than its mask holds");
    }
    const std::size_t words     = (static_cast<std::size_t>(token_domain_) + 31) / 32;
    const std::size_t offset    = row * static_cast<std::size_t>(max_width_) * words;
    const std::size_t positions = drafts.size() + 1;
    std::span<std::uint32_t> host(static_cast<std::uint32_t*>(grammar_host_.data()) + offset, positions * words);
    // The slots keep a fixed mask (free text, the reasoning) across rounds: only the positions whose mask changed
    // are written and uploaded.
    const std::span<const std::uint32_t*> held(grammar_held_.data() + row * static_cast<std::size_t>(max_width_),
                                               positions);
    const runtime::MaskFill fill = grammar_->fill(row, drafts, {}, host, held);
    grammar_dead_[row]           = fill.dead;
    auto* device_words           = static_cast<std::uint32_t*>(grammar_masks_.p) + offset;
    std::size_t uploaded         = 0;
    for (std::size_t first = 0; first < positions;) {
        if (((fill.written >> first) & 1U) == 0) {
            ++first;
            continue;
        }
        std::size_t end = first + 1;
        while (end < positions && ((fill.written >> end) & 1U) != 0) { ++end; }
        // Read through the host mapping: a copy-engine copy would wait behind expert promotions.
        const std::size_t bytes = (end - first) * words * sizeof(std::uint32_t);
        upload_pinned(device_words + first * words, host.data() + first * words, bytes, device_.stream);
        uploaded += bytes;
        first = end;
    }
    grammar_->uploaded(row, uploaded);
    return {device_words, static_cast<std::int32_t>(words)};
}

void ProgramImpl::mark_row_failures(PendingBatch& pending, std::span<const std::int32_t> counts) noexcept {
    const auto rows = ContractAccess::rows(pending);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto count = counts.empty() ? 1 : counts[row];
        const std::uint64_t reached = count >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1U;
        std::int32_t* const nonfinite = nonfinite_flag(ContractAccess::lane(rows[row]));
        const bool nonfinite_row      = std::exchange(*nonfinite, 0) != 0;
        // Likewise the packed BF16 KV's flag: a row with no packed form left the KV unlike the bf16 storage's. A
        // tree round (one lane) also wrote its side rows' KV through their own table rows, after the lanes'.
        bool unpackable_row = std::exchange(*unpackable_flag(ContractAccess::lane(rows[row])), 0) != 0;
        if (rows.size() == 1) {
            for (std::int32_t side = plan_.lanes; side < plan_.lanes + std::max(0, plan_.tree_paths - 1); ++side) {
                unpackable_row = std::exchange(*unpackable_flag(static_cast<std::uint32_t>(side)), 0) != 0 ||
                                 unpackable_row;
            }
        }
        ContractAccess::set_row_failure(pending, row,
                                        unpackable_row ? runtime::PendingRowFailure::UnpackableKv
                                        : nonfinite_row || runtime::testing::take_nonfinite_fault()
                                            ? runtime::PendingRowFailure::NonFiniteLogits
                                        : (grammar_dead_[row] & reached) != 0
                                            ? runtime::PendingRowFailure::ConstraintDeadEnd
                                            : runtime::PendingRowFailure::None);
    }
}

} // namespace infernix::models::qwen4::detail
