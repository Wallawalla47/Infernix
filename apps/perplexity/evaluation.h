#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::perplexity {

struct WindowPlan {
    std::size_t input_begin    = 0;
    std::size_t input_end      = 0;
    std::size_t target_begin   = 0;
    std::size_t target_end     = 0;
    std::uint32_t first_target = 0;
};

[[nodiscard]] std::vector<WindowPlan> plan_windows(std::size_t tokens, std::uint32_t context,
                                                   std::uint32_t stride);

// A log-probability is log(p) with p <= 1, but one rounded from FP32 (a logit minus a log-sum-exp) can land a few
// units in the last place above 0 (about 1e-7 at unit scale, more where the logits are large). More than this is no
// log-probability (candidates RX-178, RX-361). Every consumer of a target log-probability applies this one rule:
// the aggregate (below), the reference reader and the divergence (distribution.h). A value inside the tolerance is
// used as it is, so a token's NLL may be as low as -kLogProbabilityOvershoot.
inline constexpr double kLogProbabilityOvershoot = 1.0e-3;

// True for a finite log-probability not above kLogProbabilityOvershoot.
[[nodiscard]] inline bool is_valid_logprob(double logprob) noexcept {
    return std::isfinite(logprob) && logprob <= kLogProbabilityOvershoot;
}

struct ScoreAggregate {
    std::uint64_t scored_tokens = 0;
    double total_nll            = 0.0;

    // Throws, leaving the aggregate unchanged, when any value is not a valid log-probability.
    void add(std::span<const float> logprobs);
    void add(const ScoreAggregate& other) noexcept;
    [[nodiscard]] double mean_nll() const;
    // exp(mean_nll), or +infinity when that exceeds the largest double (mean_nll above about 709.78).
    [[nodiscard]] double ppl() const;
    // True when exp(mean_nll) is not representable: the perplexity is then unmeasured only in the sense of
    // overflow, and mean_nll (the log-perplexity) is still the finite measure.
    [[nodiscard]] bool ppl_overflows() const;
};

} // namespace infernix::perplexity
