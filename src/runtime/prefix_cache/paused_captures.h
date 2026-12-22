#pragma once

// The capture ids of paused requests. A cache keeps a capture's result by its id until the id is forgotten; a paused request
// needs its results after its resume, to withdraw what it published before the pause (hybrid-prefix-cache-spec §7.8). Its
// ResumeState holds the token keep() returns. The Engine drops the state of a request cancelled while paused without telling
// the Program, so the ids of a token that is gone are forgotten at the next sweep().

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace infernix::runtime::prefix_cache {

class PausedCaptures {
public:
    using Token = std::shared_ptr<const void>;

    // Null for a request that captured nothing.
    [[nodiscard]] Token keep(std::span<const std::uint64_t> ids) {
        if (ids.empty()) { return {}; }
        Token token = std::make_shared<const int>(0);
        kept_.push_back({token, {ids.begin(), ids.end()}});
        return token;
    }
    // The resumed lane has its ids back and forgets them at its release.
    void resumed(Token& token) noexcept {
        if (!token) { return; }
        std::erase_if(kept_, [&](const Kept& kept) { return !kept.token.owner_before(token) && !token.owner_before(kept.token); });
        token.reset();
    }
    // Forgets the captures of the requests dropped since. `Cache`: forget_capture(id).
    template <class Cache>
    void sweep(Cache& cache) noexcept {
        std::erase_if(kept_, [&](const Kept& kept) {
            if (!kept.token.expired()) { return false; }
            for (const std::uint64_t id : kept.ids) { cache.forget_capture(id); }
            return true;
        });
    }
    // A rebuilt cache knows no capture.
    void clear() noexcept { kept_.clear(); }

private:
    struct Kept {
        std::weak_ptr<const void> token;
        std::vector<std::uint64_t> ids;
    };
    std::vector<Kept> kept_;
};

} // namespace infernix::runtime::prefix_cache
