#pragma once

// A copy from a request's own history that its round did not verify. The tokens written since show what the copy would have kept, and
// they teach the acceptance the copies are chosen by. Without it a request whose first copies failed never copied again: a copy not
// chosen was never measured. It never decides a token.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::runtime::speculative {

// An offer's weight, of a verified copy's. Offers come with every other round: at the full weight a few matches in a row brought back copies that the next
// number of a list broke (a JSON list on Qwen4-35B-A3B 3 % slower, 28 December 2026). At a fifth such lists keep their speed, and a text that goes on along
// its source still gets its copies back.
inline constexpr double kOfferShare = 0.2;

// Moves `accept`, a copied draft's acceptance given the ones before it, by the drafts of `offered` that `gave` holds, up to the first that differs.
// `weight`: a verified copy's.
inline void observe_offered(double& accept, double weight, std::span<const std::int32_t> offered, std::span<const std::int32_t> gave) noexcept {
    weight *= kOfferShare;
    for (std::size_t j = 0; j < std::min(offered.size(), gave.size()); ++j) {
        const bool kept = offered[j] == gave[j];
        accept += weight * ((kept ? 1.0 : 0.0) - accept);
        if (!kept) { return; }
    }
}

class CopyOffer {
public:
    static constexpr std::size_t kMost = 32; // drafts remembered of an offer

    // The copy `tokens` for the positions from `at` on (the history's length), behind a match of acceptance bucket `bucket`.
    void put(std::size_t at, std::size_t bucket, std::span<const std::int32_t> tokens) noexcept {
        at_     = at;
        bucket_ = bucket;
        count_  = std::min(tokens.size(), kMost);
        std::copy_n(tokens.begin(), count_, tokens_.begin());
    }

    // A round verified the copy: it observes the acceptance itself.
    void drop() noexcept { count_ = 0; }

    // Before the request's next search, with its history as committed.
    template <std::size_t N>
    void settle(std::span<const std::int32_t> history, std::array<double, N>& accept, double weight) noexcept {
        if (count_ != 0 && bucket_ < N && at_ < history.size()) {
            observe_offered(accept[bucket_], weight, std::span(tokens_).first(count_), history.subspan(at_));
        }
        count_ = 0;
    }

private:
    std::array<std::int32_t, kMost> tokens_{};
    std::size_t at_ = 0, bucket_ = 0, count_ = 0;
};

} // namespace infernix::runtime::speculative
