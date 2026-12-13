#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

void validate_curve(const SequenceCapacityCurve& curve) {
    if (curve.main_page_tokens == 0 || curve.minimum_main_page_groups == 0 ||
        curve.minimum_main_page_groups > curve.maximum_main_page_groups ||
        curve.minimum_device_reservation_bytes == 0) {
        throw std::invalid_argument("sequence capacity curve is invalid");
    }
    if (curve.minimum_main_page_groups < curve.maximum_main_page_groups &&
        curve.bytes_per_additional_main_page_group == 0) {
        throw std::invalid_argument("expandable sequence capacity curve has zero byte stride");
    }
}

std::uint32_t explicit_page_groups(const KvCapacityPolicy& policy,
                                   const SequenceCapacityCurve& curve) {
    if (policy.explicit_tokens == 0) {
        throw std::invalid_argument("explicit KV capacity must be positive");
    }
    const std::uint64_t pages =
        1ULL + (static_cast<std::uint64_t>(policy.explicit_tokens) - 1ULL) / curve.main_page_tokens;
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("explicit KV page count exceeds uint32");
    }
    return static_cast<std::uint32_t>(pages);
}

} // namespace

std::size_t SequenceCapacityCurve::reservation_bytes(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::size_t additional =
        static_cast<std::size_t>(main_page_groups - minimum_main_page_groups);
    return checked_add(minimum_device_reservation_bytes,
                       checked_mul(additional, bytes_per_additional_main_page_group,
                                   "sequence capacity increment overflows size_t"),
                       "sequence capacity reservation overflows size_t");
}

std::uint32_t SequenceCapacityCurve::resolved_tokens(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::uint64_t tokens = static_cast<std::uint64_t>(main_page_groups) * main_page_tokens;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resolved KV token capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

std::size_t kv_available_bytes(bool automatic, std::size_t device_free, std::optional<std::uint64_t> budget_left,
                               std::size_t automatic_headroom_bytes, std::size_t budget_margin_bytes) noexcept {
    if (!budget_left) { return device_free; }
    std::uint64_t bound = *budget_left;
    if (automatic) {
        bound = bound > budget_margin_bytes ? bound - budget_margin_bytes : 0U;
        // Saturating: a bound past size_t leaves free device memory the limit.
        bound = automatic_headroom_bytes > std::numeric_limits<std::uint64_t>::max() - bound
                    ? std::numeric_limits<std::uint64_t>::max()
                    : bound + automatic_headroom_bytes;
    }
    return static_cast<std::size_t>(std::min<std::uint64_t>(device_free, bound));
}

KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve,
                                         std::size_t available_runtime_bytes,
                                         std::size_t automatic_headroom_bytes) {
    validate_curve(curve);

    std::uint32_t pages         = curve.minimum_main_page_groups;
    std::size_t capacity_budget = available_runtime_bytes;
    std::size_t headroom        = 0;
    switch (policy.mode) {
    case KvCapacityMode::Explicit:
        pages = explicit_page_groups(policy, curve);
        break;
    case KvCapacityMode::Automatic:
        headroom = automatic_headroom_bytes;
        if (available_runtime_bytes < headroom) {
            throw KvCapacityShortfall(
                "automatic KV headroom requires " + std::to_string(headroom) +
                    " bytes, but only " + std::to_string(available_runtime_bytes) +
                    " bytes are available after weights",
                {.required_bytes  = curve.minimum_device_reservation_bytes,
                 .headroom_bytes  = headroom,
                 .available_bytes = available_runtime_bytes});
        }
        capacity_budget -= headroom;
        if (capacity_budget < curve.minimum_device_reservation_bytes) {
            const std::size_t required_total =
                checked_add(curve.minimum_device_reservation_bytes, headroom,
                            "automatic KV capacity requirement overflows size_t");
            throw KvCapacityShortfall(
                "automatic KV capacity requires " + std::to_string(required_total) +
                    " bytes total (" + std::to_string(curve.minimum_device_reservation_bytes) +
                    " bytes minimum Engine runtime reservation + " + std::to_string(headroom) +
                    " bytes automatic headroom), but only " +
                    std::to_string(available_runtime_bytes) + " bytes are available after weights",
                {.required_bytes  = curve.minimum_device_reservation_bytes,
                 .headroom_bytes  = headroom,
                 .available_bytes = available_runtime_bytes});
        }
        if (curve.minimum_main_page_groups < curve.maximum_main_page_groups) {
            const std::size_t additional =
                (capacity_budget - curve.minimum_device_reservation_bytes) /
                curve.bytes_per_additional_main_page_group;
            const std::uint64_t candidate =
                static_cast<std::uint64_t>(curve.minimum_main_page_groups) + additional;
            pages = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(candidate, curve.maximum_main_page_groups));
        }
        break;
    default:
        throw std::invalid_argument("unknown KV capacity policy");
    }

    const std::size_t reservation = curve.reservation_bytes(pages);
    if (reservation > capacity_budget) {
        // Explicit mode is the only reachable path here: automatic mode caps pages so that the
        // reservation fits the budget by construction, and explicit mode carries no headroom, so
        // the budget is the full after-weights allowance.
        throw KvCapacityShortfall("requested Engine runtime reservation requires " + std::to_string(reservation) +
                                      " bytes, but only " + std::to_string(capacity_budget) +
                                      " bytes are available after weights",
                                  {.required_bytes = reservation, .headroom_bytes = 0, .available_bytes = capacity_budget});
    }

    return KvCapacityResolution{
        .mode                                 = policy.mode,
        .main_page_groups                     = pages,
        .maximum_main_page_groups             = curve.maximum_main_page_groups,
        .resolved_tokens                      = curve.resolved_tokens(pages),
        .minimum_runtime_reservation_bytes    = curve.minimum_device_reservation_bytes,
        .bytes_per_additional_main_page_group = curve.bytes_per_additional_main_page_group,
        .runtime_reservation_bytes            = reservation,
        .available_after_weights_bytes        = available_runtime_bytes,
        .automatic_headroom_bytes             = headroom,
        .planned_slack_bytes                  = available_runtime_bytes - reservation,
    };
}

std::optional<KvCapacityResolution>
resolve_kv_capacity_beside(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                           std::size_t available_runtime_bytes,
                           std::size_t automatic_headroom_bytes,
                           const KvCapacityResolution& ordinary, std::uint64_t lane_page_groups) {
    KvCapacityResolution grown;
    try {
        grown = resolve_kv_capacity(policy, curve, available_runtime_bytes,
                                    automatic_headroom_bytes);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    const std::uint64_t required =
        policy.mode == KvCapacityMode::Automatic
            ? std::min<std::uint64_t>(ordinary.main_page_groups, lane_page_groups)
            : ordinary.main_page_groups;
    if (grown.main_page_groups < required) { return std::nullopt; }
    return grown;
}

MemorySummary with_kv_capacity(MemorySummary summary, const KvCapacityResolution& resolution) {
    summary.kv_capacity_mode                  = resolution.mode;
    summary.kv_capacity_page_groups           = resolution.main_page_groups;
    summary.kv_capacity_max_page_groups       = resolution.maximum_main_page_groups;
    summary.minimum_runtime_reservation_bytes = resolution.minimum_runtime_reservation_bytes;
    summary.kv_capacity_increment_bytes       = resolution.bytes_per_additional_main_page_group;
    summary.runtime_reservation_bytes         = resolution.runtime_reservation_bytes;
    summary.available_after_weights_bytes     = resolution.available_after_weights_bytes;
    summary.available_after_startup_bytes     = resolution.available_after_startup_bytes;
    summary.vram_headroom_bytes               = resolution.automatic_headroom_bytes;
    summary.planned_slack_bytes               = resolution.planned_slack_bytes;
    return summary;
}

} // namespace infernix::runtime
