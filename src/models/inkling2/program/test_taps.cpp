#include "core/device.h"
#include "models/inkling2/program/test_taps.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::inkling2::testing {
namespace {

std::atomic<std::uint32_t> forced_stalls{0};
std::atomic<std::uint64_t> rows_drafted{0};
std::atomic<std::uint64_t> unequal_rounds{0}, empty_rows{0}, full_rows{0};
std::atomic<bool> skewed{false};
std::atomic<bool> host_readout{false};
std::atomic<bool> copy_all{false};
std::atomic<std::uint64_t> copy_round_count{0}, copy_wide_rejected{0}, copy_closed{0};
std::atomic<std::uint32_t> copy_corrupt_every{0}, copy_wide_seen{0};
std::atomic<bool> probe_trees{false};
std::mutex probe_mutex;
TreeProbe probe_counts; // probe_mutex
std::atomic<std::uint64_t> captures_known{0};
std::atomic<TreePolicy> trees_policy{TreePolicy::Cost};
std::atomic<std::uint64_t> tree_round_count{0}, tree_side_wins{0}, tree_side_tokens{0}, shadow_full_syncs{0},
    shadow_syncs{0};
std::mutex ram_mutex;
std::function<std::uint64_t()> ram_reader; // ram_mutex
ContextObserver context_watcher;           // ram_mutex

} // namespace

void set_ram_available(std::function<std::uint64_t()> reader) {
    const std::lock_guard<std::mutex> lock(ram_mutex);
    ram_reader = std::move(reader);
}

std::function<std::uint64_t()> ram_available() {
    const std::lock_guard<std::mutex> lock(ram_mutex);
    return ram_reader;
}

void set_context_observer(ContextObserver observer) {
    const std::lock_guard<std::mutex> lock(ram_mutex);
    context_watcher = std::move(observer);
}

ContextObserver context_observer() {
    const std::lock_guard<std::mutex> lock(ram_mutex);
    return context_watcher;
}

void force_moe_stall(std::uint32_t rounds) noexcept { forced_stalls.store(rounds); }

void count_rows_drafted(std::uint64_t rows) noexcept { rows_drafted.fetch_add(rows, std::memory_order_relaxed); }
std::uint64_t rows_drafted_together() noexcept { return rows_drafted.load(std::memory_order_relaxed); }

void count_dealing(std::span<const std::int32_t> drafts, std::int32_t steps) noexcept {
    if (drafts.empty()) { return; }
    const auto [lo, hi] = std::minmax_element(drafts.begin(), drafts.end());
    if (*lo != *hi) { unequal_rounds.fetch_add(1, std::memory_order_relaxed); }
    for (const std::int32_t d : drafts) {
        if (d == 0) { empty_rows.fetch_add(1, std::memory_order_relaxed); }
        if (d == steps) { full_rows.fetch_add(1, std::memory_order_relaxed); }
    }
}

Dealing dealing() noexcept {
    return {unequal_rounds.load(std::memory_order_relaxed), empty_rows.load(std::memory_order_relaxed),
            full_rows.load(std::memory_order_relaxed)};
}

void set_skewed_dealing(bool on) noexcept { skewed.store(on, std::memory_order_relaxed); }
bool skewed_dealing() noexcept { return skewed.load(std::memory_order_relaxed); }

void set_host_prompt_readout(bool on) noexcept { host_readout.store(on, std::memory_order_relaxed); }
bool host_prompt_readout() noexcept { return host_readout.load(std::memory_order_relaxed); }

void set_copy_everything(bool on, std::uint32_t corrupt_every) noexcept {
    copy_all.store(on, std::memory_order_relaxed);
    copy_corrupt_every.store(on ? corrupt_every : 0U, std::memory_order_relaxed);
}
bool copy_everything() noexcept { return copy_all.load(std::memory_order_relaxed); }
bool corrupt_copy() noexcept {
    const std::uint32_t every = copy_corrupt_every.load(std::memory_order_relaxed);
    return every != 0 && copy_wide_seen.fetch_add(1, std::memory_order_relaxed) % every == every - 1;
}
void count_copy_round(std::int32_t drafts, std::int32_t accepted, bool closed) noexcept {
    copy_round_count.fetch_add(1, std::memory_order_relaxed);
    if (drafts >= 8 && accepted == 0) { copy_wide_rejected.fetch_add(1, std::memory_order_relaxed); }
    if (closed) { copy_closed.fetch_add(1, std::memory_order_relaxed); }
}
void set_tree_probe(bool on) noexcept { probe_trees.store(on, std::memory_order_relaxed); }
bool tree_probe() noexcept { return probe_trees.load(std::memory_order_relaxed); }
void count_copy_probe(std::int32_t at, std::int32_t source) noexcept {
    const std::lock_guard<std::mutex> lock(probe_mutex);
    TreeProbe& p = probe_counts;
    ++p.copy_rejected;
    ++p.copy_at[static_cast<std::size_t>(std::clamp(at, 0, 15))];
    if (source >= 1) {
        ++p.copy_side_hits;
        ++p.copy_source[static_cast<std::size_t>(std::min(source, 4) - 1)];
    }
}
void count_neural_probe(std::int32_t at, std::int32_t rank, bool least) noexcept {
    const std::lock_guard<std::mutex> lock(probe_mutex);
    TreeProbe& p = probe_counts;
    ++p.neural_rejected;
    ++p.neural_at[static_cast<std::size_t>(std::clamp(at, 0, 7))];
    p.neural_candidate_hits += rank >= 0 ? 1U : 0U;
    p.neural_rank[rank < 0 ? 5U : rank <= 2 ? static_cast<std::size_t>(rank) : rank <= 7 ? 3U : 4U] += 1;
    p.neural_least += least ? 1U : 0U;
    p.neural_least_top2 += least && rank >= 0 && rank <= 1 ? 1U : 0U;
}
TreeProbe tree_probes() noexcept {
    const std::lock_guard<std::mutex> lock(probe_mutex);
    return probe_counts;
}
CopyRounds copy_rounds() noexcept {
    return {copy_round_count.load(std::memory_order_relaxed), copy_wide_rejected.load(std::memory_order_relaxed),
            copy_closed.load(std::memory_order_relaxed)};
}

void set_tree_policy(TreePolicy policy) noexcept { trees_policy.store(policy, std::memory_order_relaxed); }
TreePolicy tree_policy() noexcept { return trees_policy.load(std::memory_order_relaxed); }
void count_tree_round(bool side, std::int32_t side_tokens) noexcept {
    tree_round_count.fetch_add(1, std::memory_order_relaxed);
    if (side) {
        tree_side_wins.fetch_add(1, std::memory_order_relaxed);
        tree_side_tokens.fetch_add(static_cast<std::uint64_t>(side_tokens), std::memory_order_relaxed);
    }
}
void count_shadow_sync(bool full) noexcept {
    shadow_syncs.fetch_add(1, std::memory_order_relaxed);
    if (full) { shadow_full_syncs.fetch_add(1, std::memory_order_relaxed); }
}
TreeRounds tree_rounds() noexcept {
    return {tree_round_count.load(std::memory_order_relaxed), tree_side_wins.load(std::memory_order_relaxed),
            tree_side_tokens.load(std::memory_order_relaxed), shadow_full_syncs.load(std::memory_order_relaxed),
            shadow_syncs.load(std::memory_order_relaxed)};
}

void record_known_captures(std::uint64_t count) noexcept { captures_known.store(count, std::memory_order_relaxed); }
std::uint64_t known_captures() noexcept { return captures_known.load(std::memory_order_relaxed); }

bool take_forced_stall() noexcept {
    std::uint32_t left = forced_stalls.load();
    while (left != 0 && !forced_stalls.compare_exchange_weak(left, left - 1U)) {}
    return left != 0;
}

} // namespace infernix::models::inkling2::testing
