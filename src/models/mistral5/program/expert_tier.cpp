#include "models/mistral5/program/program.h"
#include "models/mistral5/program/calibrated_order.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace eo = runtime::expert_offload;
namespace moe = ops::offloaded_moe;

namespace {
constexpr std::uint32_t kRing = 96;
}

std::uint32_t tier_list_slots() {
    const eo::HostExpertTier::Options o;
    return kRing + o.prefetch + o.demotion;
}

ExpertTierPlan plan_expert_tier(const eo::ExpertStore& store, std::uint64_t pinned,
                                std::uint64_t pageable, std::uint64_t reserve, bool exclusive) {
    ExpertTierPlan plan;
    plan.exclusive = exclusive;
    auto& o = plan.options;
    // Each pass stages at most 32 records, and the CPU can have
    // 16 more outstanding. Leave room for the next bank's read-ahead.
    o.ring = kRing;
    o.pin_reserve = reserve;
    o.slots = eo::HostExpertTier::slots_for_bytes(store, pinned, o);
    const auto keys = store.layers() * store.experts();
    const auto stride = store.record_bytes();
    const auto transit = tier_list_slots();
    const auto held = transit + (pageable >= stride ? o.bounce : 0);
    if (o.slots <= held) {
        throw std::invalid_argument("Mistral 5 SSD tier needs at least " +
            std::to_string(held + 1) + " pinned expert slots including staging");
    }
    o.unpinned = static_cast<std::uint32_t>(std::min<std::uint64_t>(pageable / stride, keys - (o.slots - held)));
    return plan;
}

std::uint64_t fetch_channel_bytes() {
    return sizeof(moe::FetchRequest) + sizeof(moe::FetchResponse) + 64;
}

std::vector<std::uint32_t> Program::start_tier(const ExpertTierPlan& plan, const eo::expert_cache::SavedState* seed) {
    const auto& store = *model_.expert_store;
    const auto shape = expert_layout(store.layers(), model_.lossless);
    const auto keys = shape.layers * shape.experts;
    std::vector<std::uint32_t> order;
    order.reserve(keys);
    std::vector<bool> seen(keys);
    auto add = [&](std::uint32_t key) {
        if (key < keys && !seen[key]) {
            order.push_back(key);
            seen[key] = true;
        }
    };
    if (seed) {
        for (auto k : seed->ranked) { add(k); }
        if (const auto* prior = calibration::order(shape)) {
            for (auto k : prior->ranked) { add(k); }
        }
    }
    // With state disabled spread equal capacity across all banks.
    for (std::uint32_t e = 0; e < shape.experts; ++e) {
        for (std::uint32_t l = 0; l < shape.layers; ++l) { add(l * shape.experts + e); }
    }
    fetch_ = std::make_unique<moe::FetchChannel>();
    auto options = plan.options;
    options.fetch = fetch_.get();
    tier_ = std::make_unique<eo::HostExpertTier>(store, std::move(options));
    if (seed && seed->counts.size() == keys) { tier_->controller().seed_uses(seed->counts, 16); }
    tier_->prefill(order);
    cache_->attach_tier(tier_.get(), plan.exclusive);
    for (std::uint32_t i = 0; i < shape.layers; ++i) {
        sources_[i].host_table = cache_->record_table(i);
        sources_[i].fetch = fetch_->channel(static_cast<int>(i));
    }
    return order;
}

void Program::finish_tier(std::span<const std::uint32_t> order, LoadSummary& load) {
    const auto holds = [map = cache_->host_table()](std::uint32_t k) { return map[k] >= 0; };
    if (tier_->controller().shadow_count()) { tier_->refill_over_seeds(order, holds); }
    tier_->fill_unpinned(order, holds);
    if (!tier_->unpinned_lock_failure().empty()) {
        expert_diagnostic(DiagnosticLevel::Warning, tier_->unpinned_lock_failure());
    }
    const auto& stats = tier_->stats();
    load.expert_ram_records_read = stats.prefill_reads;
    load.expert_ram_records_kept = stats.kept;
    load.artifact_bytes_read += stats.prefill_reads * tier_->record_bytes();
    expert_diagnostic(DiagnosticLevel::Info, "Mistral 5 SSD expert tier, " +
        std::to_string(tier_->pinned_slots()) + " pinned slots, " +
        std::to_string(tier_->unpinned_held()) + " pageable records, " +
        std::to_string(stats.prefill_reads) + " records read at startup");
}

void Program::close_tier_round() noexcept {
    if (tier_) { tier_->end_round(); }
}

std::uint64_t Program::host_expert_bytes() const noexcept {
    return tier_ ? tier_->pinned_bytes() + tier_->unpinned_committed() * tier_->record_bytes()
                 : model_.backing.stats().pinned_bytes - model_.pinned_weights();
}

std::uint64_t Program::channel_staging() const noexcept {
    return (cpu_ ? cpu_channel_bytes() : expert_error_ ? sizeof(std::uint32_t) : 0) +
           (fetch_ ? fetch_channel_bytes() : 0);
}

} // namespace infernix::models::mistral5
