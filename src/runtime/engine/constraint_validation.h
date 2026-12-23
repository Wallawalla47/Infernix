#pragma once

// The public checks of a TokenConstraint (include/infernix/types.h): Engine::submit runs them before it answers a
// request, a zero-output one included.

#include "infernix/types/basic.h"
#include "infernix/types/request.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::runtime {

// Shape and limits. A constraint without steps is the unconstrained default and carries nothing else: observe lists
// and capture_logits are per output step, so a request that names them without steps would have them silently
// dropped, and is refused.
inline void validate_constraint_shape(const TokenConstraint& constraint, const ThinkingControlOptions& thinking,
                                      std::uint32_t requested_output_tokens) {
    if (constraint.empty()) {
        if (!constraint.observe.empty()) {
            throw std::invalid_argument("constraint observe needs one list per step, and the constraint has no steps");
        }
        if (constraint.capture_logits) {
            throw std::invalid_argument("constraint capture_logits needs constraint steps");
        }
        return;
    }
    if (constraint.steps.size() > kMaximumConstraintSteps) {
        throw std::invalid_argument("constraint has more than kMaximumConstraintSteps steps");
    }
    if (thinking.budget) {
        // The budget's injected close would occupy steps the constraint owns.
        throw std::invalid_argument("constraint cannot be combined with a thinking budget");
    }
    if (thinking.loop == ReasoningLoopAction::Conclude) {
        // So would the loop guard's.
        throw std::invalid_argument("constraint cannot be combined with reasoning-loop conclude");
    }
    if (requested_output_tokens > constraint.steps.size()) {
        throw std::invalid_argument("constraint has fewer steps than requested output tokens");
    }
    std::vector<std::vector<TokenId>> sets;
    for (const std::vector<TokenId>& step : constraint.steps) {
        if (step.empty() || step.size() > kMaximumConstraintChoices) {
            throw std::invalid_argument("constraint step must permit 1 to kMaximumConstraintChoices tokens");
        }
        std::vector<TokenId> sorted = step;
        std::ranges::sort(sorted);
        if (std::ranges::adjacent_find(sorted) != sorted.end()) {
            throw std::invalid_argument("constraint step tokens must be distinct");
        }
        if (step.size() > 1 && std::ranges::find(sets, step) == sets.end()) { sets.push_back(step); }
    }
    if (sets.size() > kMaximumConstraintSets) {
        throw std::invalid_argument("constraint uses more than kMaximumConstraintSets distinct multi-token steps");
    }
    if (!constraint.observe.empty() && constraint.observe.size() != constraint.steps.size()) {
        throw std::invalid_argument("constraint observe needs one list per step");
    }
    for (const std::vector<TokenId>& observed : constraint.observe) {
        if (observed.size() > kMaximumObservedTokens) {
            throw std::invalid_argument("constraint step observes more than kMaximumObservedTokens tokens");
        }
        std::vector<TokenId> sorted = observed;
        std::ranges::sort(sorted);
        if (std::ranges::adjacent_find(sorted) != sorted.end()) {
            throw std::invalid_argument("constraint observed tokens must be distinct");
        }
    }
}

// Every permitted and observed id lies in the tokenizer domain, whatever the output budget.
template <class InDomain>
void validate_constraint_domain(const TokenConstraint& constraint, InDomain&& in_domain) {
    for (const std::vector<TokenId>& step : constraint.steps) {
        if (!std::ranges::all_of(step, in_domain)) {
            throw std::invalid_argument("constraint token is outside the tokenizer domain");
        }
    }
    for (const std::vector<TokenId>& observed : constraint.observe) {
        if (!std::ranges::all_of(observed, in_domain)) {
            throw std::invalid_argument("observed token is outside the tokenizer domain");
        }
    }
}

} // namespace infernix::runtime
