#include "models/qwen4/program/vision_window.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace infernix::models::qwen4 {

double vision_seconds(std::uint64_t patches, std::uint64_t attention_pairs, std::uint32_t hidden, std::uint32_t depth) {
    // Attention per layer: QK^T and PV, 2 FLOP per multiply-add each, over the pairs the segments score.
    return kVisionGemmFlopsPerPatch * static_cast<double>(patches) / kVisionGemmFlops +
           static_cast<double>(depth) * 4.0 * static_cast<double>(attention_pairs) * hidden / kVisionAttentionFlops;
}

std::size_t vision_pass_bound(const qwen3_5::VisionConfig& config, const qwen3_5::execution::VisionPassGeometry& geometry,
                              std::uint64_t item_tokens, std::uint64_t aggregate_tokens) {
    if (item_tokens == 0 || aggregate_tokens == 0 || config.spatial_merge_size == 0) {
        throw std::invalid_argument("Vision pass bound: bad limits");
    }
    const std::uint64_t merge2  = std::uint64_t{config.spatial_merge_size} * config.spatial_merge_size;
    const std::uint64_t largest = std::min(item_tokens, aggregate_tokens);
    std::vector<std::size_t> patches;
    patches.reserve(static_cast<std::size_t>(1 + aggregate_tokens - largest));
    patches.push_back(static_cast<std::size_t>(largest * merge2));
    patches.insert(patches.end(), static_cast<std::size_t>(aggregate_tokens - largest), static_cast<std::size_t>(merge2));
    return qwen3_5::execution::plan_vision_pass(config, geometry, patches).bytes;
}

std::uint64_t resident_vision_window_bound(const qwen3_5::VisionConfig& config,
                                           const qwen3_5::execution::VisionPassGeometry& geometry, std::uint32_t out,
                                           std::uint64_t staging_bytes, std::uint64_t item_tokens,
                                           std::uint64_t aggregate_tokens) {
    const std::uint64_t handoff = (2ULL * out * aggregate_tokens + 255) / 256 * 256;
    return handoff + staging_bytes + vision_pass_bound(config, geometry, item_tokens, aggregate_tokens);
}

VisionWindowPlan plan_vision_window(std::span<const VisionWindowItem> items, std::uint32_t reused,
                                    std::size_t pass_bytes, std::size_t staging_bytes, std::size_t work_capacity,
                                    std::uint64_t frame_bytes, std::uint32_t out, std::uint32_t hidden,
                                    std::uint32_t depth) {
    if (frame_bytes == 0 || out == 0 || depth == 0) { throw std::invalid_argument("Vision window: bad geometry"); }
    VisionWindowPlan plan;
    std::uint64_t patches = 0, attention_pairs = 0;
    for (std::uint32_t i = 0; i < items.size(); ++i) {
        const VisionWindowItem& item = items[i];
        if (item.token_end <= reused) { continue; }
        // A frontier strictly inside an item is never a resume point (the prefix cache drops them).
        if (item.token_begin < reused) { throw std::logic_error("Vision window: the reused prefix ends inside an item"); }
        plan.items.push_back(i);
        plan.encoded_tokens += item.merged;
        patches += item.patches;
        attention_pairs += item.attention_pairs;
    }
    if (plan.items.empty()) { return plan; }
    plan.passes        = {static_cast<std::uint32_t>(plan.items.size())};
    plan.handoff_bytes = 2ULL * out * plan.encoded_tokens;
    plan.window_bytes  = staging_bytes + pass_bytes;
    plan.seconds       = vision_seconds(patches, attention_pairs, hidden, depth);
    const auto frames_for = [&](std::size_t bytes) {
        return static_cast<std::uint32_t>((bytes + frame_bytes - 1) / frame_bytes);
    };
    if (plan.window_bytes <= work_capacity && plan.seconds <= kVisionStepSeconds) {
        plan.lease           = false;
        plan.lease_bytes     = plan.handoff_bytes;
        plan.frames          = frames_for(plan.lease_bytes);
        plan.steps           = 1;
        plan.layers_per_step = depth;
    } else {
        plan.lease           = true;
        // The handoff first, then the window, each starting on a 256-byte boundary.
        plan.lease_bytes     = (plan.handoff_bytes + 255) / 256 * 256 + plan.window_bytes;
        plan.frames          = frames_for(plan.lease_bytes);
        // The most layers one call may run within the step budget (rounded down, so a pass just over the threshold
        // splits instead of taking every layer in one call; the epsilon keeps an exact fit whole).
        const double fit = depth * kVisionStepSeconds / std::max(plan.seconds, 1e-9);
        plan.layers_per_step = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::floor(fit + 1e-9)));
        plan.layers_per_step = std::min(plan.layers_per_step, depth);
        // Stage 0 (embedding) and the merger ride with the first and last layer steps.
        plan.steps = (depth + plan.layers_per_step - 1) / plan.layers_per_step;
    }
    return plan;
}

std::optional<VisionWindowPlan> divide_vision_window(const VisionWindowPlan& plan, std::uint64_t limit, std::size_t staging_bytes,
                                                     std::uint64_t frame_bytes,
                                                     const std::function<std::size_t(std::size_t, std::size_t)>& pass_bytes) {
    if (frame_bytes == 0) { throw std::invalid_argument("Vision window: bad geometry"); }
    const std::uint64_t kept = (std::uint64_t{plan.handoff_bytes} + 255) / 256 * 256 + staging_bytes;
    if (!plan.lease || plan.items.size() < 2 || kept >= limit) { return std::nullopt; }
    VisionWindowPlan out = plan;
    out.passes.clear();
    std::size_t arena = 0;
    for (std::size_t first = 0; first < plan.items.size();) {
        std::size_t count = 0, bytes = 0;
        while (first + count < plan.items.size()) {
            const std::size_t more = pass_bytes(first, count + 1);
            if (more > limit - kept) { break; }
            bytes = more;
            ++count;
        }
        if (count == 0) { return std::nullopt; }
        out.passes.push_back(static_cast<std::uint32_t>(count));
        arena = std::max(arena, bytes);
        first += count;
    }
    out.window_bytes = staging_bytes + arena;
    out.lease_bytes  = kept + arena;
    out.frames       = static_cast<std::uint32_t>((out.lease_bytes + frame_bytes - 1) / frame_bytes);
    out.steps        = plan.steps * static_cast<std::uint32_t>(out.passes.size());
    return out;
}

VisualSlice visual_slice(std::span<const std::uint32_t> visual, std::uint32_t a, std::uint32_t b, std::uint32_t base,
                         std::span<std::int32_t> columns) {
    const auto lo = std::lower_bound(visual.begin(), visual.end(), a);
    const auto hi = std::lower_bound(lo, visual.end(), b);
    VisualSlice out{static_cast<std::uint32_t>(lo - visual.begin()), static_cast<std::uint32_t>(hi - lo)};
    if (columns.size() < out.count) { throw std::invalid_argument("Vision: too few column words"); }
    for (std::uint32_t i = 0; i < out.count; ++i) {
        columns[i] = static_cast<std::int32_t>(visual[out.first + i] - base);
    }
    return out;
}

namespace testing {

namespace {
std::atomic<std::uint64_t> g_vision_lend_limit{0};
} // namespace

void set_vision_lend_limit(std::uint64_t bytes) noexcept { g_vision_lend_limit.store(bytes); }

std::uint64_t vision_lend_limit() noexcept { return g_vision_lend_limit.load(std::memory_order_relaxed); }

} // namespace testing

} // namespace infernix::models::qwen4
