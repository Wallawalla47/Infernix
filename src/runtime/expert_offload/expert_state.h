#pragma once

// The expert cache's saved state (design §19.3.5 S4b, warm start): every expert's LFRU count and the
// resident experts, highest score first, written at stop and between requests and read at the next
// start to fill the VRAM frames before the first request. A file is used only when its identity
// (the artifact and the key count) matches; anything else is ignored with a reason.

#include "runtime/expert_offload/expert_cache.h"

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <cstdint>
#include <string_view>
#include <vector>

namespace infernix::runtime::expert_offload::expert_cache {

struct ExpertStateLoad {
    std::optional<SavedState> state;
    std::string message; // why nothing was loaded
};

// Writes `state` to `path` through a new file beside it and a rename; returns an error message, empty on success.
[[nodiscard]] std::string save_expert_state(const std::filesystem::path& path, std::string_view identity,
                                            const SavedState& state);

// When a program saves its state again: `routed` is the route count the file on disk reflects (moved only by a
// successful save or a warm start), `attempted` the last try, so a save that fails is retried every interval
// while routing continues or stands, without spinning or flooding the log. Both offload routes use it.
struct StateSaveSchedule {
    using Clock = std::chrono::steady_clock;
    Clock::time_point attempted{};
    std::uint64_t routed = 0;

    // The state is clean: just loaded, or empty with nothing routed.
    void mark_clean(Clock::time_point now, std::uint64_t routed_now) {
        attempted = now;
        routed    = routed_now;
    }
    // Nothing routed since the file was read or last written: a save would only put back what the program started
    // from, over whatever another engine has saved since (RX-1294).
    [[nodiscard]] bool unchanged(std::uint64_t routed_now) const { return routed_now == routed; }
    [[nodiscard]] bool due(Clock::time_point now, std::uint64_t routed_now, Clock::duration interval) const {
        return routed_now != routed && now - attempted >= interval;
    }
    // Records one try; `error` is save_expert_state's result. Returns it.
    const std::string& finish(Clock::time_point now, std::uint64_t routed_now, const std::string& error) {
        attempted = now;
        if (error.empty()) { routed = routed_now; }
        return error;
    }
};

// Reads a state saved for `identity` with `keys` keys. A repeated key in the ranking is damage (it would cost a
// seed slot), so the file is refused and the caller falls back to the calibrated order.
[[nodiscard]] ExpertStateLoad load_expert_state(const std::filesystem::path& path, std::string_view identity,
                                                std::uint32_t keys);

// A model's calibrated expert order as a saved state (S4b's seed without a saved state; Qwen3.8-Flash-Next's
// program/calibrated_order.h, the Qwen3.5-122B-A10B's models/qwen3_5/program/calibrated_order.h):
// `expert_at(layer, rank)` is the expert of `layer` at `rank` (0: the highest cache priority), each of the `layers`
// rows a permutation of [0, experts). Key = layer * experts + expert. Counts are the ranks reversed (experts - rank,
// a weak prior that real use soon outweighs), and the ranked list takes every layer's first expert, then every
// layer's second, and so on. Throws std::invalid_argument when a row is not a permutation.
[[nodiscard]] SavedState calibrated_order_state(std::uint32_t layers, std::uint32_t experts,
                                               const std::function<std::uint32_t(std::uint32_t, std::uint32_t)>& expert_at);

// Where a warm start's seed came from.
enum class WarmStartSource : std::uint8_t { None, Saved, Calibrated };
struct WarmStartSeed {
    WarmStartSource source = WarmStartSource::None;
    std::optional<SavedState> state; // the seed (Saved, Calibrated)
    std::string message;             // why no saved state was used (empty: one was, or no file was given)
};
// The warm start's seed: the state saved at `path` (empty: no file) whenever it is usable; else, unless seeding is
// off (`seed` false: --expert-state off), the model's calibrated order (`calibrated`; null when the model has none);
// else none.
[[nodiscard]] WarmStartSeed choose_warm_start(const std::filesystem::path& path, std::string_view identity,
                                              std::uint32_t keys, bool seed, const SavedState* calibrated);

// A warm start that fills an SSD tier's RAM along `fill_order` (which begins with the seed's own ranking) seeds the
// frames along it too: a ranking shorter than the order (saved by a session with fewer frames, or with the full RAM
// layout, whose warm start seeds half the frames) continues with the order's next keys, so the frames and RAM
// together hold the experts the tier sized RAM for (RX-46: a 512-key saved ranking left 1,024 of the 122B's keys
// outside RAM and VRAM on the exclusive layout). Both offloaded families' warm starts apply it.
void continue_ranking(SavedState& seed, const std::vector<std::uint32_t>& fill_order);

} // namespace infernix::runtime::expert_offload::expert_cache
