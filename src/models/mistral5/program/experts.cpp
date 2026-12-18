#include "models/mistral5/program/program.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {

Program::ExpertFork::~ExpertFork() {
    for (auto event : events) {
        if (event) { (void)cudaEventDestroy(event); }
    }
    if (stream) { (void)cudaStreamDestroy(stream); }
}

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
    if (!model_.lossless) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&fork_.stream, cudaStreamNonBlocking));
        for (auto& event : fork_.events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    }
    constexpr auto slots = runtime::expert_offload::ExpertResidency::kLandingSlots;
    for (std::uint32_t i = 0; i < shape.layers; ++i) {
        auto& source = sources_[i];
        source.frame_base = cache->frame_base(i);
        source.frames = cache->table(i);
        source.frame_stride = cache->frame_pitch(i);
        if (model_.lossless) { continue; }
        source.fork_stream = fork_.stream;
        source.fork_events[0] = fork_.events[0];
        source.fork_events[1] = fork_.events[1];
        source.landing = cache->landing_table() + i * slots;
        source.landed = cache->landed_log() + i * slots;
        source.landing_slots = slots;
    }
    cache_ = std::move(cache);
}

void Program::settle_experts(std::span<const std::uint8_t> live) {
    // Adopt completed records first. Bound additional PCIe transfers
    // to one per bank on decode and up to ten per bank on prefill.
    const int columns = std::exchange(route_columns_, 0);
    cache_->after_round(device_.stream, columns, route_decode_ ? 1 : std::min(columns, 10), live);
    const auto& totals = cache_->stats();
    // Include wider decode rounds that could not reserve landing frames.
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
