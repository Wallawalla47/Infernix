#pragma once

#include "infernix/ops/gated_delta_net.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops::detail::gated_delta_net {

// Shape, element type and minimum stride have been checked by the caller.
inline std::size_t gate_extent(const Tensor& t) {
    const auto last = static_cast<std::size_t>(t.ne[1] - 1);
    const auto width = static_cast<std::size_t>(t.ne[0]) * 2;
    const auto stride = static_cast<std::size_t>(t.nb[1]);
    constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
    const auto base = reinterpret_cast<std::uintptr_t>(t.data);
    if (base % 2 || width > limit - base || (last && stride > (limit - base - width) / last)) {
        throw std::invalid_argument("gated_delta_net: misaligned or overflowing gate columns");
    }
    return last * stride + width;
}

inline void validate_norm(const GdnHeadNorm& norm, const Tensor& out, int sequences,
                          const Tensor& a, const Tensor& b, std::initializer_list<const Tensor*> others) {
    const auto& [weight, gate, normed, arrivals, kind, eps] = norm;
    const auto flat = [](const Tensor& t, DType type) {
        return t.data && t.dtype == type && reinterpret_cast<std::uintptr_t>(t.data) % 4 == 0 && t.is_contiguous();
    };
    const auto rows = [&](const Tensor& t) {
        // Head rows may be grouped by token (the projection), or flattened for RMSNorm.
        return flat(t, DType::BF16) && t.numel() == out.numel() &&
               (t.ne[0] == 128 || t.ne[0] == 128LL * out.ne[1]);
    };
    if (!flat(out, DType::BF16) || !rows(gate) || !rows(normed) ||
        !flat(weight, DType::BF16) || weight.ne[0] != 128 || weight.numel() != 128 ||
        !flat(arrivals, DType::I32) || arrivals.ne[0] != out.ne[1] || arrivals.ne[1] < sequences ||
        arrivals.ne[2] != 1 || arrivals.ne[3] != 1 || !(eps > 0) || !std::isfinite(eps) ||
        (kind != RmsGate::Silu && kind != RmsGate::Sigmoid)) {
        throw std::invalid_argument("gated_delta_net: invalid head norm shape, layout, alignment, gate or epsilon");
    }

    struct Range { std::uintptr_t begin, end; };
    const auto range = [](const Tensor& t, std::size_t bytes) {
        const auto base = reinterpret_cast<std::uintptr_t>(t.data);
        if (bytes > std::numeric_limits<std::uintptr_t>::max() - base) {
            throw std::invalid_argument("gated_delta_net: head norm address overflow");
        }
        return Range{base, base + bytes};
    };
    std::array<Range, 5> operands{};
    std::size_t count = 0;
    const auto check = [&](Range other) {
        for (std::size_t i = 0; i < count; ++i) {
            if (other.begin < operands[i].end && operands[i].begin < other.end) {
                throw std::invalid_argument("gated_delta_net: overlapping head norm operands");
            }
        }
    };
    for (const Tensor* t : {&out, &gate, &normed, &weight, &arrivals}) {
        const auto r = range(*t, t->bytes());
        check(r);
        operands[count++] = r;
    }
    for (const Tensor* t : others) {
        if (t) { check(range(*t, t->bytes())); }
    }
    check(range(a, gate_extent(a)));
    check(range(b, gate_extent(b)));
}

} // namespace infernix::ops::detail::gated_delta_net
