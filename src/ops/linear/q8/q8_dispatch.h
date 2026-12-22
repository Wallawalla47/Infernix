#pragma once

#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/linear/q8/q8_launch.h"

#include <cstdint>

namespace infernix::ops::detail {

Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearRoutes routes);
// Whether the shape table has the problem; without an entry it runs the runtime-shape kernels.
[[nodiscard]] bool q8_shape_registered(std::int32_t n, std::int32_t k) noexcept;
// Whether the problem registers a dedicated column-invariant route.
[[nodiscard]] bool q8_column_invariant_route(std::int32_t n, std::int32_t k) noexcept;
Q8Launch select_q8_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                          LinearRoutes routes);
// The adapter instance of the route select_q8_launch takes (BF16 output), or null where that route has none: Qwen4-35B-A3B's
// [2048,4096] (its GDN and attention output projections) under A16Only at T <= 128.
[[nodiscard]] Q8LoraLaunch select_q8_lora_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                                                 LinearRoutes routes) noexcept;

// The exact Q8 routes, or LinearRoutes::Q8SlicedK's where a problem registers it; Q8 has no
// f16-accumulate route (it measured 1.6-1.9 % slower on Dense8 pp32K/64K prefill, removed 2026-10-28).
void q8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 LinearRoutes routes, cudaStream_t stream);

} // namespace infernix::ops::detail
