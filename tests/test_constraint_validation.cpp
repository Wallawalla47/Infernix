// The facade checks of a TokenConstraint (runtime/engine/constraint_validation.h): observations without steps,
// and observed ids outside the tokenizer domain.
#include "runtime/engine/constraint_validation.h"

#include <iostream>
#include <stdexcept>

namespace {

using infernix::ThinkingControlOptions;
using infernix::TokenConstraint;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

bool shape_refused(const TokenConstraint& constraint, std::uint32_t output_tokens) {
    try {
        infernix::runtime::validate_constraint_shape(constraint, ThinkingControlOptions{}, output_tokens);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool domain_refused(const TokenConstraint& constraint) {
    constexpr infernix::TokenId vocab = 100;
    try {
        infernix::runtime::validate_constraint_domain(constraint, [](infernix::TokenId id) { return id >= 0 && id < vocab; });
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    // The empty default constrains nothing and is accepted at any output budget.
    check(!shape_refused(TokenConstraint{}, 0), "empty default refused at budget 0");
    check(!shape_refused(TokenConstraint{}, 8), "empty default refused at budget 8");

    // Observations are one list per step: with no steps they would silently vanish, so they are refused.
    TokenConstraint observe_only;
    observe_only.observe = {{5}};
    check(shape_refused(observe_only, 1), "observe without steps accepted at budget 1");
    check(shape_refused(observe_only, 0), "observe without steps accepted at budget 0");
    TokenConstraint empty_lists;
    empty_lists.observe = {{}};
    check(shape_refused(empty_lists, 1), "an empty observe list without steps accepted");
    // Logits capture is per step as well.
    TokenConstraint capture_only;
    capture_only.capture_logits = true;
    check(shape_refused(capture_only, 1), "capture_logits without steps accepted");

    // Matched control: one observe list per step.
    TokenConstraint matched;
    matched.steps   = {{7}, {8, 9}};
    matched.observe = {{5}, {6, 7}};
    check(!shape_refused(matched, 2), "matched steps and observe refused");
    matched.capture_logits = true;
    check(!shape_refused(matched, 2), "matched steps with capture_logits refused");
    matched.observe = {{5}};
    check(shape_refused(matched, 2), "observe with fewer lists than steps accepted");

    // Observed ids are checked like permitted ids, whatever the output budget.
    TokenConstraint in_range;
    in_range.steps   = {{7}};
    in_range.observe = {{99}};
    check(!domain_refused(in_range), "in-domain observed id refused");
    for (const infernix::TokenId bad : {infernix::TokenId{100}, infernix::TokenId{-1}}) {
        TokenConstraint observed_bad = in_range;
        observed_bad.observe         = {{3, bad}};
        check(domain_refused(observed_bad), "out-of-domain observed id accepted");
    }
    TokenConstraint allowed_bad = in_range;
    allowed_bad.steps           = {{100}};
    check(domain_refused(allowed_bad), "out-of-domain allowed id accepted");

    if (failures == 0) { std::cout << "constraint validation ok\n"; }
    return failures == 0 ? 0 : 1;
}
