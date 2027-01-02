#pragma once

// Private launch declarations of the screened-head Ops (include/infernix/ops/screened_head.h).

#include "infernix/ops/screened_head.h"

#include <cstdint>

namespace infernix::ops::detail::screened_head {

inline constexpr std::int32_t kListLength = 8;    // screen candidates a thread keeps, and a CTA of the 5,120-wide screen
inline constexpr std::int32_t kCtaRows    = 16;   // and a CTA of the narrower screens a column: eight for each half of its items
inline constexpr std::int32_t kMaxGrid    = 256;  // screen CTAs at most (one per SM)

} // namespace infernix::ops::detail::screened_head
