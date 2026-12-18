#include "models/mistral5/program/program.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {

void Program::start_cache(std::uint32_t frames, VramBudgetSource& vram, runtime::expert_offload::GrowthLimit limit) {
    if (!frames || sources_.empty() || !plan_.generation || cache_) {
        throw std::logic_error("invalid Mistral 5 frame cache start");
    }
    const runtime::expert_offload::ExpertLayout shape{static_cast<std::uint32_t>(sources_.size()), 512, 10};
    std::vector<const std::uint8_t*> banks;
    const auto stride = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    for (const auto& layer : model_.layers) {
        if (!layer.bank) { continue; }
        const auto& bank = *layer.bank;
        if (!bank.records || bank.experts != shape.experts || bank.record_stride != stride) {
            throw std::logic_error("Mistral 5 frame and pinned record geometry differ");
        }
        banks.push_back(reinterpret_cast<const std::uint8_t*>(bank.records));
    }
    auto cache = std::make_unique<runtime::expert_offload::ExpertResidency>(
        shape, std::move(banks), stride, plan_.columns(), device_.device);
    const auto grown = cache->resize(frames, device_.stream, vram, limit);
    if (!grown.frames) { return; } // the pinned bank still serves every miss
    for (std::uint32_t i = 0; i < shape.layers; ++i) {
        auto& source = sources_[i];
        source.frame_base = cache->frame_base(i);
        source.frames = cache->table(i);
        source.frame_stride = cache->frame_pitch(i);
    }
    cache_ = std::move(cache);
}

void Program::settle_experts(std::span<const std::uint8_t> live) {
    // Bound extra PCIe traffic to one promotion per bank per decode
    // and at most one per input column per bank on prefill.
    const int columns = std::exchange(route_columns_, 0);
    cache_->after_round(device_.stream, columns, route_decode_ ? 1 : std::min(columns, 10), live);
    const auto& totals = cache_->stats();
    // The common controller records decode-only hits with the landing
    // path. This Program instead stages misses and explicitly names
    // decode/verification rounds when settling the downloaded routes.
    if (route_decode_) {
        cache_stats_.decode_hits += totals.hits - cache_stats_.hits;
        cache_stats_.decode_routed += totals.routed - cache_stats_.routed;
    }
    cache_stats_.hits = totals.hits;
    cache_stats_.routed = totals.routed;
}

std::optional<ExpertCacheTotals> Program::expert_cache_totals() const noexcept {
    if (!cache_) { return {}; }
    const auto& stats = cache_->stats();
    return ExpertCacheTotals{.frames = cache_->frames(), .routed = stats.routed, .hits = stats.hits,
                             .promotions = stats.promotions, .landed = stats.landed};
}

} // namespace infernix::models::mistral5
