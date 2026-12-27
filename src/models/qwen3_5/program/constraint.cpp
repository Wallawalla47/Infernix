// Constrained generation (TokenConstraint): staging each round's per-column descriptors for
// ops::constrain_logits and reading back the probability records of the tokens it produced.
#include "models/qwen3_5/program/program_impl.h"

#include "core/device.h"
#include "core/plan_exceeded.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::detail {

// The Engine admits observe lists of up to kMaximumObservedTokens; each column's staged list holds that many.
static_assert(kMaximumObservedTokens <= static_cast<std::uint32_t>(ops::kTokenObserveTokens));

void ProgramImpl::bind_constraint_sets(std::uint32_t lane, const RequestConstraintPlan* plan) {
    if (!io.constraint || lane >= max_concurrency) {
        throw std::logic_error("constraint controls are unavailable for this lane");
    }
    const std::uint64_t serial = plan != nullptr ? plan->serial : 0U;
    if (constraint_bound_serials_[lane] == serial) { return; }
    constexpr std::size_t kSets    = kMaximumConstraintSets;
    constexpr std::size_t kChoices = ops::kTokenConstraintChoices;
    std::vector<std::int32_t> choices(kSets * kChoices, 0);
    std::vector<std::int32_t> counts(kSets, 0);
    if (plan != nullptr) {
        for (std::size_t set = 0; set < plan->sets.size(); ++set) {
            std::copy(plan->sets[set].begin(), plan->sets[set].end(),
                      choices.begin() + static_cast<std::ptrdiff_t>(set * kChoices));
            counts[set] = static_cast<std::int32_t>(plan->sets[set].size());
        }
    }
    auto* const device_choices = static_cast<std::int32_t*>(io.constraint->choices.data);
    auto* const device_counts  = static_cast<std::int32_t*>(io.constraint->counts.data);
    CUDA_CHECK(cudaMemcpyAsync(device_choices + lane * kSets * kChoices, choices.data(),
                               choices.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream));
    CUDA_CHECK(cudaMemcpyAsync(device_counts + lane * kSets, counts.data(),
                               counts.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream));
    constraint_bound_serials_[lane] = serial;
}

void ProgramImpl::stage_constraint_columns(std::span<const ConstraintRow> rows,
                                           std::uint32_t width) {
    if (!io.constraint) { return; }
    const std::size_t columns = rows.size() * width;
    if (!within_plan(columns <= static_cast<std::size_t>(kTokenConstraintColumns))) {
        throw PlanExceeded("constrained round is wider than its descriptor table");
    }
    bool constrained = false;
    for (const ConstraintRow& row : rows) { constrained = constrained || row.plan != nullptr; }
    // The columns whose whole rows constrain_round_logits copies (TokenConstraint::capture_logits).
    logits_capture_.columns.assign(columns, 0);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const ConstraintRow& row = rows[index];
        if (row.plan == nullptr || !row.plan->capture_logits) { continue; }
        for (std::uint32_t column = 0; column < width; ++column) {
            if (static_cast<std::size_t>(row.first_step) + column >= row.plan->step_descriptors.size()) { break; }
            logits_capture_.columns[index * width + column] = 1;
        }
    }
    if (!constrained && constraint_device_columns_ == 0) { return; }

    std::vector<std::int32_t>& host = constraint_descriptors_host_;
    std::fill(host.begin(), host.begin() + static_cast<std::ptrdiff_t>(columns), -1);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const ConstraintRow& row = rows[index];
        if (row.plan == nullptr) { continue; }
        bind_constraint_sets(row.lane, row.plan);
        const auto& steps = row.plan->step_descriptors;
        for (std::uint32_t column = 0; column < width; ++column) {
            const std::size_t step = static_cast<std::size_t>(row.first_step) + column;
            if (step >= steps.size()) { break; }
            const std::int32_t descriptor = steps[step];
            host[index * width + column] =
                descriptor >= 0
                    ? static_cast<std::int32_t>(row.lane * kMaximumConstraintSets) + descriptor
                    : descriptor;
        }
    }
    // Columns a previous round constrained beyond this round's extent return to -1 as well.
    const std::size_t extent = std::max(columns, constraint_device_columns_);
    std::fill(host.begin() + static_cast<std::ptrdiff_t>(columns),
              host.begin() + static_cast<std::ptrdiff_t>(extent), -1);
    CUDA_CHECK(cudaMemcpyAsync(io.constraint->descriptors.data, host.data(),
                               extent * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream));
    constraint_device_columns_ = constrained ? columns : 0;
    stage_constraint_observations(rows, width);
}

void ProgramImpl::stage_constraint_observations(std::span<const ConstraintRow> rows,
                                                std::uint32_t width) {
    // Lists a round stages for columns it does not observe are -1; the observations a column
    // left from an earlier round are never read, since only observing steps read theirs back.
    const bool observing = std::any_of(rows.begin(), rows.end(), [](const ConstraintRow& row) {
        return row.plan != nullptr && !row.plan->observe.empty();
    });
    if (!observing) { return; }
    constexpr std::size_t kObserve = ops::kTokenObserveTokens;
    const std::size_t columns      = rows.size() * width;
    std::vector<std::int32_t>& host = constraint_observe_host_;
    std::fill(host.begin(), host.begin() + static_cast<std::ptrdiff_t>(columns * kObserve), -1);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const ConstraintRow& row = rows[index];
        if (row.plan == nullptr || row.plan->observe.empty()) { continue; }
        for (std::uint32_t column = 0; column < width; ++column) {
            const std::size_t step = static_cast<std::size_t>(row.first_step) + column;
            if (step >= row.plan->observe.size()) { break; }
            const std::vector<TokenId>& tokens = row.plan->observe[step];
            std::copy(tokens.begin(), tokens.end(),
                      host.begin() + static_cast<std::ptrdiff_t>((index * width + column) * kObserve));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(io.constraint->observe.data, host.data(),
                               columns * kObserve * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream));
}

std::vector<ConstrainedDraw>
ProgramImpl::read_constraint_draws(const RequestConstraintPlan& plan, std::uint32_t first_step,
                                   std::size_t first_column, std::span<const TokenId> tokens) {
    if (!io.constraint || first_column + tokens.size() > kTokenConstraintColumns) {
        throw std::logic_error("constraint records are outside the round");
    }
    constexpr std::size_t kRecord = ops::kTokenConstraintRecord;
    std::vector<float> records(tokens.size() * kRecord);
    CUDA_CHECK(cudaMemcpy(records.data(),
                          static_cast<const float*>(io.constraint->records.data) +
                              first_column * kRecord,
                          records.size() * sizeof(float), cudaMemcpyDeviceToHost));
    constexpr std::size_t kObserved = ops::kTokenObserveRecord;
    std::vector<float> observed;
    if (!plan.observe.empty()) {
        observed.resize(tokens.size() * kObserved);
        CUDA_CHECK(cudaMemcpy(observed.data(),
                              static_cast<const float*>(io.constraint->observed.data) +
                                  first_column * kObserved,
                              observed.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    std::vector<ConstrainedDraw> draws;
    draws.reserve(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::size_t step = static_cast<std::size_t>(first_step) + index;
        if (step >= plan.step_descriptors.size()) {
            throw std::logic_error("constrained request produced a token past its last step");
        }
        const std::int32_t descriptor = plan.step_descriptors[step];
        const std::size_t permitted =
            descriptor >= 0 ? plan.sets[static_cast<std::size_t>(descriptor)].size() : 1U;
        const float* record = records.data() + index * kRecord;
        ConstrainedDraw draw{
            .token         = tokens[index],
            .probabilities = std::vector<float>(record, record + permitted),
            .mass          = record[ops::kTokenConstraintChoices],
            .log_mass      = record[ops::kTokenConstraintChoices + 1],
        };
        if (!plan.observe.empty()) {
            const float* values = observed.data() + index * kObserved;
            draw.observed_logprobs.assign(values, values + plan.observe[step].size());
            draw.top_logprob = values[ops::kTokenObserveTokens];
        }
        if (plan.capture_logits) { draw.logits = logits_capture_.row(first_column + index); }
        draws.push_back(std::move(draw));
    }
    return draws;
}

const RequestConstraintPlan* ProgramImpl::constraint_plan(std::uint32_t lane) const noexcept {
    const RequestControl& request = requests[lane];
    return request.base && !request.base->constraint.empty() ? &request.base->constraint : nullptr;
}

std::uint32_t ProgramImpl::constraint_first_step(std::uint32_t lane) const {
    const SequenceState& sequence = sequences[lane];
    const std::uint32_t prompt    = requests[lane].base->summary.prompt_tokens;
    if (sequence.ledger.size() < prompt) {
        throw std::logic_error("constrained sequence ledger is shorter than its prompt");
    }
    return static_cast<std::uint32_t>(sequence.ledger.size() - prompt);
}

} // namespace infernix::models::qwen3_5::detail
