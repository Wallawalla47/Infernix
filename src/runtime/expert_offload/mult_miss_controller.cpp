#include "mult_miss_controller.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace infernix::runtime::expert_offload {

void assign_host_tiers_popularity_sorted(std::span<const std::uint32_t> ranked, std::uint32_t layers,
                                         std::uint32_t experts, const std::function<bool(std::uint32_t)>& in_vram,
                                         std::size_t max_pinned, std::size_t max_unpinned,
                                         ops::offloaded_moe::ExpertTierEntry* tier_table_out) {
    const std::size_t keys = static_cast<std::size_t>(layers) * experts;
    if (ranked.size() != keys) { throw std::invalid_argument("miss planner placement: ranked must hold every key"); }

    std::vector<char> seen(keys, 0);
    std::size_t pinned_used = 0, unpinned_used = 0;
    for (const std::uint32_t key : ranked) {
        if (key >= keys) { throw std::invalid_argument("miss planner placement: ranked holds an unknown key"); }
        if (seen[key] != 0) { throw std::invalid_argument("miss planner placement: ranked repeats a key"); }
        seen[key] = 1;
        auto& dst = tier_table_out[key];
        if (in_vram(key)) {
            dst = ops::offloaded_moe::ExpertTierEntry{0xFFFFu,
                                                      static_cast<std::uint8_t>(ops::offloaded_moe::ExpertTier::kVramLfru),
                                                      0};
        } else if (pinned_used < max_pinned) {
            dst = ops::offloaded_moe::ExpertTierEntry{static_cast<std::uint16_t>(pinned_used++),
                                                      static_cast<std::uint8_t>(ops::offloaded_moe::ExpertTier::kHostPinned),
                                                      0};
        } else if (unpinned_used < max_unpinned) {
            dst = ops::offloaded_moe::ExpertTierEntry{
                static_cast<std::uint16_t>(unpinned_used++),
                static_cast<std::uint8_t>(ops::offloaded_moe::ExpertTier::kHostUnpinned), 0};
        } else {
            dst = ops::offloaded_moe::ExpertTierEntry{0xFFFFu,
                                                      static_cast<std::uint8_t>(ops::offloaded_moe::ExpertTier::kSsdTier),
                                                      0};
        }
    }
}

ops::offloaded_moe::MissCostParams calibrate_mult_cost_params(std::uint64_t record_bytes, double link_bytes_per_second,
                                                              double cpu_expert_rate, double cpu_column_rate,
                                                              std::uint16_t max_pcie_staged_slots,
                                                              std::uint16_t max_cpu_jobs,
                                                              std::uint16_t max_cpu_job_columns) noexcept {
    ops::offloaded_moe::MissCostParams p{};
    p.pcie_expert_us =
        (record_bytes > 0 && link_bytes_per_second > 0.0 && std::isfinite(link_bytes_per_second))
            ? static_cast<float>(std::clamp(1e6 * static_cast<double>(record_bytes) / link_bytes_per_second, 1.0, 5000.0))
            : 52.0F;
    p.gpu_mma_per_col_us = 1.8F;
    if (cpu_expert_rate > 0.0 && std::isfinite(cpu_expert_rate)) {
        const double t1_us = 1e6 / cpu_expert_rate;
        if (cpu_column_rate > 0.0 && std::isfinite(cpu_column_rate)) {
            const double t8_us = 8.0e6 / cpu_column_rate;
            const double per_col = std::clamp((t8_us - t1_us) / 7.0, 0.5, 5000.0);
            const double base    = std::clamp(t1_us - per_col, 1.0, 5000.0);
            p.cpu_base_us        = static_cast<float>(base);
            p.cpu_per_col_us     = static_cast<float>(per_col);
        } else {
            p.cpu_base_us    = static_cast<float>(std::clamp(t1_us * 0.72, 1.0, 5000.0));
            p.cpu_per_col_us = static_cast<float>(std::clamp(t1_us * 0.28, 0.5, 5000.0));
        }
    } else {
        p.cpu_base_us    = 42.0F;
        p.cpu_per_col_us = 16.0F;
    }
    p.max_pcie_staged_slots = max_pcie_staged_slots;
    p.max_cpu_jobs          = max_cpu_jobs;
    p.max_cpu_job_columns   = max_cpu_job_columns;
    p.pad                   = 0;
    return p;
}

void LayerSkewController::update_after_round(float dt_pcie_us, float dt_cpu_us,
                                             ops::offloaded_moe::MissCostParams* h_mapped_params) {
    if (reproducible_) { return; }

    const float skew_us  = dt_cpu_us - dt_pcie_us;
    const float norm_err = std::clamp(skew_us / (48.0f * 25.0f), -1.0f, 1.0f);

    scale_ = std::clamp(scale_ * (1.0f - 0.08f * norm_err), 0.55f, 1.80f);

    live_.pcie_expert_us = base_.pcie_expert_us * scale_;
    if (h_mapped_params != nullptr) {
        std::atomic_ref<float>(h_mapped_params->pcie_expert_us).store(live_.pcie_expert_us, std::memory_order_release);
    }
}

void LayerSkewController::update_from_cpu_speed_ratio(double speed_ratio,
                                                      ops::offloaded_moe::MissCostParams* h_mapped_params) {
    if (reproducible_ || !std::isfinite(speed_ratio) || speed_ratio <= 0.0) { return; }

    const float target = std::clamp(static_cast<float>(speed_ratio), 0.55f, 1.80f);
    scale_             = std::clamp(0.90f * scale_ + 0.10f * target, 0.55f, 1.80f);

    live_.pcie_expert_us = base_.pcie_expert_us * scale_;
    if (h_mapped_params != nullptr) {
        std::atomic_ref<float>(h_mapped_params->pcie_expert_us).store(live_.pcie_expert_us, std::memory_order_release);
    }
}

} // namespace infernix::runtime::expert_offload
