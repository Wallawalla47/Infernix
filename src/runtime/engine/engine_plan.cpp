#include "runtime/engine/engine_plan.h"

#include "core/paged_kv_cache.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/expert_offload/memory_plan.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::runtime {

void plan_readings(EnginePlan& plan, std::string gpu_name, const VramSnapshot& vram, const HostMemorySnapshot& host,
                   const EngineOptions& options) {
    plan.gpu.name        = std::move(gpu_name);
    plan.gpu.total_bytes = vram.device_total;
    plan.gpu.free_bytes  = vram.device_free;
    plan.gpu.budget_bytes.reset();
    if (vram.has_budget) { plan.gpu.budget_bytes = vram.local_budget; }
    plan.ram.total_bytes     = host.total_physical;
    plan.ram.available_bytes = host.available_physical;
    plan.ram.ram_free_bytes  = options.ram_free_bytes;
}

void plan_refuse(EnginePlan& plan, std::string refusal) {
    if (plan.fits) { plan.error = std::move(refusal); }
    plan.fits = false;
}

std::size_t free_device_bytes(const VramSnapshot& s) noexcept {
    if (!s.has_budget) { return s.device_free; }
    const std::uint64_t left = s.local_budget > s.local_usage ? s.local_budget - s.local_usage : 0U;
    return static_cast<std::size_t>(std::min<std::uint64_t>(s.device_free, left));
}

std::size_t kv_sizing_bytes(const VramSnapshot& s, bool automatic, std::size_t headroom, std::size_t retry_headroom) {
    std::optional<std::uint64_t> budget_left;
    if (s.has_budget && s.budget_allowance == 0) {
        budget_left = s.local_budget > s.local_usage ? s.local_budget - s.local_usage : 0U;
    } else if (s.has_budget) {
        return free_device_bytes(s);
    }
    return kv_available_bytes(automatic, s.device_free, budget_left, headroom,
                              static_cast<std::size_t>(expert_offload::kVramBudgetMarginBytes) + retry_headroom);
}

std::size_t planned_free_after_weights(std::size_t free_now, std::uint64_t weights_bytes,
                                       std::uint64_t beside_weights_bytes) noexcept {
    const std::uint64_t taken = weights_bytes + beside_weights_bytes;
    return free_now > taken ? static_cast<std::size_t>(free_now - taken) : 0;
}

std::uint64_t planned_start_device_bytes(std::span<const std::uint64_t> allocations) noexcept {
    constexpr std::uint64_t kPage = 2ULL << 20;
    std::uint64_t bytes           = kPage;
    for (const std::uint64_t allocation : allocations) { bytes += (allocation + kPage - 1) / kPage * kPage; }
    return bytes;
}

std::uint64_t planned_offload_start_device_bytes(std::span<const std::uint64_t> allocations) noexcept {
    constexpr std::uint64_t kPage = 2ULL << 20;
    std::uint64_t bytes           = 2 * kPage; // the kernel images' block and the small allocations' chunk
    for (const std::uint64_t allocation : allocations) {
        if (allocation >= kPage) { bytes += (allocation + kPage - 1) / kPage * kPage; }
    }
    return bytes;
}

std::uint64_t planned_start_device_bytes(std::uint64_t weights_bytes, std::uint64_t screen_bytes,
                                         std::uint64_t dspine_bytes, std::uint64_t adapter_bytes) noexcept {
    const std::uint64_t allocations[] = {weights_bytes, screen_bytes, dspine_bytes, adapter_bytes};
    return planned_start_device_bytes(allocations);
}

std::uint64_t planned_beside_weights_bytes(const EnginePlanVram& vram) noexcept {
    return vram.draft_screen_bytes.value_or(0) + vram.dspine_head_write_bytes.value_or(0) + vram.adapter_bytes.value_or(0);
}

std::optional<KvCapacityResolution> plan_capacity(EnginePlan& plan, const KvCapacityPolicy& policy,
                                                  const SequenceCapacityCurve& curve,
                                                  std::size_t free_after_weights, std::size_t headroom) {
    EnginePlanVram& vram           = plan.vram;
    vram.minimum_reservation_bytes = curve.minimum_device_reservation_bytes;
    vram.bytes_per_page_group      = curve.bytes_per_additional_main_page_group;
    vram.page_group_tokens         = curve.main_page_tokens;
    // resolve_kv_capacity applies the headroom to an automatic capacity only.
    vram.headroom_bytes = policy.mode == KvCapacityMode::Automatic ? headroom : 0;
    try {
        const KvCapacityResolution resolution = resolve_kv_capacity(policy, curve, free_after_weights, headroom);
        vram.kv_tokens     = resolution.resolved_tokens;
        vram.planned_bytes = vram.weights_bytes + planned_beside_weights_bytes(vram) + resolution.runtime_reservation_bytes;
        const std::uint64_t used =
            static_cast<std::uint64_t>(resolution.runtime_reservation_bytes) + vram.headroom_bytes;
        vram.left_bytes = free_after_weights > used ? free_after_weights - used : 0;
        return resolution;
    } catch (const std::invalid_argument& refusal) {
        if (const auto* shortfall = dynamic_cast<const KvCapacityShortfall*>(&refusal)) { vram.shortfall = shortfall->figures(); }
        vram.kv_tokens     = 0;
        vram.kv_bytes      = 0;
        vram.planned_bytes = vram.weights_bytes + planned_beside_weights_bytes(vram) + curve.minimum_device_reservation_bytes;
        vram.left_bytes    = 0;
        plan_refuse(plan, refusal.what());
        return std::nullopt;
    }
}

void plan_ram_totals(EnginePlan& plan, std::uint64_t planned) noexcept {
    plan.ram.planned_bytes   = planned;
    // Subtract the reserve, then the plan, each with a zero floor: their sum can wrap.
    const std::uint64_t after_reserve =
        plan.ram.available_bytes > plan.ram.ram_free_bytes ? plan.ram.available_bytes - plan.ram.ram_free_bytes : 0;
    plan.ram.left_bytes = after_reserve > planned ? after_reserve - planned : 0;
}

std::uint32_t kv_pool_page_groups(std::uint64_t tokens, std::uint32_t page_tokens) {
    const std::uint64_t pages = page_tokens == 0 ? 0 : tokens / page_tokens + (tokens % page_tokens != 0 ? 1 : 0);
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("the KV pool's page count does not fit 32 bits");
    }
    return static_cast<std::uint32_t>(pages);
}

void validate_fixed_kv_pool(const EngineOptions& options) {
    if (options.kv_capacity.mode != KvCapacityMode::Explicit) { return; }
    // Causal scoring runs one window at a time and sizes its own KV for it (as Qwen3.5 and Inkling 2 do), so the
    // generation pool is not compared with its window: infernix-perplexity's 4,096-token default window beside
    // EngineOptions' 2,048-token default pool.
    if (options.purpose != EnginePurpose::CausalScoring && !options.max_context_auto &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("kv_capacity must hold one request's whole context (max_context)");
    }
    (void)kv_pool_page_groups(options.kv_capacity.explicit_tokens, static_cast<std::uint32_t>(kPagedKVPageSize));
}

std::optional<std::uint32_t> largest_fitting_context(std::uint32_t upper, std::uint32_t hint,
                                                     const std::function<bool(std::uint32_t)>& fits, std::uint32_t lower) {
    const auto test = [&](std::uint32_t context) {
        try {
            return fits(context);
        } catch (const std::invalid_argument&) { return false; }
    };
    if (lower == 0 || upper < lower) { return std::nullopt; }
    hint = std::clamp<std::uint32_t>(hint, lower, upper);
    // test(low) holds and test(high) does not.
    std::uint32_t low = 0, high = 0;
    if (test(hint)) {
        if (hint == upper || test(upper)) { return upper; }
        low  = hint;
        high = upper;
    } else {
        if (hint == lower || !test(lower)) { return std::nullopt; }
        low  = lower;
        high = hint;
    }
    while (high - low > 1) {
        const std::uint32_t middle = low + (high - low) / 2;
        if (test(middle)) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

std::uint32_t settle_fitting_context(std::uint32_t edge, std::uint32_t upper, std::uint32_t above, std::uint32_t step,
                                     const std::function<bool(std::uint32_t)>& fits) {
    std::uint32_t largest = edge;
    step                  = std::max<std::uint32_t>(step, 1);
    const std::uint64_t last = std::min<std::uint64_t>(upper, static_cast<std::uint64_t>(edge) + above);
    for (std::uint64_t context = static_cast<std::uint64_t>(edge) + step; context <= last; context += step) {
        try {
            if (fits(static_cast<std::uint32_t>(context))) { largest = static_cast<std::uint32_t>(context); }
        } catch (const std::invalid_argument&) {}
    }
    return largest;
}

} // namespace infernix::runtime
