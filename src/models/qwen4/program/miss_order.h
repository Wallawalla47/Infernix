#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::qwen4 {

// The n-gram volume's missing rows ordered by (block, index). A miss is (block << 32) | index, and misses
// arrive in increasing index order, so a stable sort on the block alone gives the order of sorting the whole key.
// At `radix_threshold` misses or more, with every block below 2^24, two stable 12-bit passes replace the 64-bit
// sort; anything else, and every smaller list, takes std::sort.
class MissOrder {
public:
    static constexpr std::size_t kDefaultThreshold = 1024;
    // The scratch array is at most this many keys (32 MiB); a longer list uses std::sort.
    static constexpr std::size_t kMaximumRadixMisses = std::size_t{1} << 22;

    // Sorts `misses` in place, by the radix route where it applies and by std::sort of the full key otherwise.
    void sort(std::vector<std::uint64_t>& misses, std::size_t radix_threshold = kDefaultThreshold) {
        used_radix_ = false;
        if (misses.size() < std::max<std::size_t>(radix_threshold, 2) || misses.size() > kMaximumRadixMisses ||
            !radix_sort(misses)) {
            std::sort(misses.begin(), misses.end());
        }
    }

    // Whether the last sort() took the radix route (tests).
    [[nodiscard]] bool used_radix() const noexcept { return used_radix_; }

private:
    static constexpr std::size_t kDigit = 4096;

    bool radix_sort(std::vector<std::uint64_t>& misses) {
        used_radix_ = false;
        std::uint64_t any_bits = 0;
        low_.fill(0);
        high_.fill(0);
        for (const std::uint64_t miss : misses) {
            const std::uint64_t block = miss >> 32U;
            any_bits |= block;
            ++low_[block & (kDigit - 1)];
            ++high_[(block >> 12U) & (kDigit - 1)];
        }
        if ((any_bits >> 24U) != 0) { return false; }
        std::uint32_t low_sum = 0, high_sum = 0;
        for (std::size_t d = 0; d < kDigit; ++d) {
            const std::uint32_t l = low_[d], h = high_[d];
            low_[d]               = low_sum;
            high_[d]              = high_sum;
            low_sum += l;
            high_sum += h;
        }
        scratch_.resize(misses.size());
        for (const std::uint64_t miss : misses) { scratch_[low_[(miss >> 32U) & (kDigit - 1)]++] = miss; }
        for (const std::uint64_t miss : scratch_) { misses[high_[((miss >> 32U) >> 12U) & (kDigit - 1)]++] = miss; }
        used_radix_ = true;
        return true;
    }

    std::array<std::uint32_t, kDigit> low_{};
    std::array<std::uint32_t, kDigit> high_{};
    std::vector<std::uint64_t> scratch_; // reused, at most kMaximumRadixMisses keys
    bool used_radix_ = false;
};

} // namespace infernix::models::qwen4
