#include "mult_miss_controller.h"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace infernix::runtime::expert_offload {

double mult_link_factor(double link_bytes_per_second) noexcept {
    if (!(link_bytes_per_second > 0.0) || !std::isfinite(link_bytes_per_second)) { return kMultLinkFactorX8; }
    // Above the x16 anchor the price holds at the anchor's: the factor rises with the rate, so a faster copy-engine
    // reading prices a staged miss no cheaper than the fastest link measured (issue #114).
    if (link_bytes_per_second >= kMultLinkX16) { return link_bytes_per_second / kMultLinkX16; }
    const double t = std::log(kMultLinkX16 / link_bytes_per_second) / std::log(kMultLinkX16 / kMultLinkX8);
    return std::clamp(1.0 + (kMultLinkFactorX8 - 1.0) * t, 1.0, kMultLinkFactorMax);
}

ops::offloaded_moe::MissCostParams calibrate_mult_cost_params(std::uint64_t record_bytes, double link_bytes_per_second,
                                                              double link_factor, double cpu_expert_rate,
                                                              double cpu_column_rate,
                                                              std::uint16_t max_cpu_jobs,
                                                              std::uint16_t max_cpu_job_columns) noexcept {
    ops::offloaded_moe::MissCostParams p{};
    p.pcie_expert_us =
        (record_bytes > 0 && link_bytes_per_second > 0.0 && std::isfinite(link_bytes_per_second))
            ? static_cast<float>(std::clamp(1e6 * static_cast<double>(record_bytes) / link_bytes_per_second * link_factor,
                                            1.0, 20000.0))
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
    p.max_cpu_jobs          = max_cpu_jobs;
    p.max_cpu_job_columns   = max_cpu_job_columns;
    p.max_forced_cpu_jobs   = 0;
    p.pad                   = 0;
    return p;
}

void LayerSkewController::update_from_cpu_time_ratio(double time_ratio,
                                                     ops::offloaded_moe::MissCostParams* h_mapped_params) {
    if (reproducible_ || !std::isfinite(time_ratio) || time_ratio <= 0.0) { return; }

    const float target = std::clamp(static_cast<float>(1.0 / time_ratio), 0.55f, 1.80f); // the team's speed
    scale_             = std::clamp(0.90f * scale_ + 0.10f * target, 0.55f, 1.80f);

    live_.pcie_expert_us = base_.pcie_expert_us * scale_;
    if (h_mapped_params != nullptr) {
        std::atomic_ref<float>(h_mapped_params->pcie_expert_us).store(live_.pcie_expert_us, std::memory_order_release);
    }
}

} // namespace infernix::runtime::expert_offload
