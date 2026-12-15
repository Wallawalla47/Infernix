#include "evaluation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int require(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

int check_partition(std::size_t tokens, std::uint32_t context, std::uint32_t stride) {
    const auto windows   = infernix::perplexity::plan_windows(tokens, context, stride);
    int failures         = 0;
    std::size_t frontier = 1;
    for (const auto& window : windows) {
        failures += require(window.input_begin < window.input_end, "window input is nonempty");
        failures +=
            require(window.input_end - window.input_begin <= context, "window respects context");
        failures += require(window.target_begin == frontier, "target ranges are contiguous");
        failures +=
            require(window.target_end <= window.input_end, "targets are inside input window");
        failures += require(window.first_target == window.target_begin - window.input_begin,
                            "local target matches global range");
        frontier = window.target_end;
    }
    failures += require(frontier == tokens, "targets cover every token after the first");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += check_partition(2, 4096, 2048);
    failures += check_partition(4096, 4096, 2048);
    failures += check_partition(4097, 4096, 2048);
    failures += check_partition(12001, 4096, 2048);

    const std::array<infernix::perplexity::WindowPlan, 3> expected{{
        {.input_begin = 0, .input_end = 6, .target_begin = 1, .target_end = 6, .first_target = 1},
        {.input_begin = 2, .input_end = 8, .target_begin = 6, .target_end = 8, .first_target = 4},
        {.input_begin = 4, .input_end = 10, .target_begin = 8, .target_end = 10, .first_target = 4},
    }};
    const auto planned = infernix::perplexity::plan_windows(10, 6, 2);
    failures += require(planned.size() == expected.size(), "window count matches the protocol");
    for (std::size_t index = 0; index < std::min(planned.size(), expected.size()); ++index) {
        const auto& actual = planned[index];
        const auto& wanted = expected[index];
        failures += require(actual.input_begin == wanted.input_begin &&
                                actual.input_end == wanted.input_end &&
                                actual.target_begin == wanted.target_begin &&
                                actual.target_end == wanted.target_end &&
                                actual.first_target == wanted.first_target,
                            "window boundaries match the protocol");
    }

    const std::vector<float> first{-1.0F, -2.0F};
    const std::vector<float> second{-3.0F};
    infernix::perplexity::ScoreAggregate a;
    infernix::perplexity::ScoreAggregate b;
    a.add(first);
    b.add(second);
    a.add(b);
    failures += require(a.scored_tokens == 3, "aggregate counts target tokens");
    failures += require(std::abs(a.total_nll - 6.0) < 1e-12, "aggregate accumulates FP64 NLL");
    failures += require(std::abs(a.mean_nll() - 2.0) < 1e-12, "aggregate computes mean NLL");
    failures += require(std::abs(a.ppl() - std::exp(2.0)) < 1e-12, "aggregate computes perplexity");

    // RX-361: a log-probability above 0 by more than FP32 rounding is refused before the aggregate changes; tiny
    // overshoot and exact 0 are used as they are.
    const auto refuses = [](const std::vector<float>& values) {
        infernix::perplexity::ScoreAggregate aggregate;
        aggregate.add(std::vector<float>{-1.0F});
        try {
            aggregate.add(values);
        } catch (const std::runtime_error&) {
            return aggregate.scored_tokens == 1 && aggregate.total_nll == 1.0;
        }
        return false;
    };
    const float inf = std::numeric_limits<float>::infinity();
    failures += require(refuses({-1.0F, 0.25F}), "a materially positive log-probability is refused");
    failures += require(refuses({0.25F, 0.25F}), "two +0.25 log-probabilities are refused");
    failures += require(refuses({-2.0F, std::numeric_limits<float>::quiet_NaN()}), "NaN is refused");
    failures += require(refuses({-2.0F, inf}) && refuses({-inf}), "an infinite log-probability is refused");
    failures += require(refuses({0.01F}), "a value just beyond the tolerance is refused");
    {
        infernix::perplexity::ScoreAggregate tolerated;
        tolerated.add(std::vector<float>{0.0F, 1.0e-7F, -1.0F});
        failures += require(tolerated.scored_tokens == 3 && std::abs(tolerated.total_nll - (1.0 - 1.0e-7F)) < 1e-12,
                            "zero and FP32-rounding overshoot are accepted as they are");
    }

    // RX-363: exp(mean_nll) on both sides of the double boundary (ln DBL_MAX = 709.78...).
    {
        infernix::perplexity::ScoreAggregate fits;
        fits.add(std::vector<float>{-709.0F});
        failures += require(!fits.ppl_overflows() && std::isfinite(fits.ppl()), "mean NLL 709 is representable");
        infernix::perplexity::ScoreAggregate over;
        over.add(std::vector<float>{-720.0F});
        failures += require(over.ppl_overflows() && std::isinf(over.ppl()) && over.mean_nll() == 720.0,
                            "mean NLL 720 overflows while mean_nll stays finite");
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " perplexity_evaluation\n";
    return failures == 0 ? 0 : 1;
}
