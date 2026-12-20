#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MUSE_MX_HD __host__ __device__
#else
#define MUSE_MX_HD
#endif

namespace infernix::models::muse_glimmer::vision::detail {

inline constexpr std::uint32_t kMxWarpOut = 16, kMxWarpTokens = 8, kMxWarpK = 32;
inline constexpr std::uint32_t kMxCtaWarps = 4, kMxCtaOut = kMxWarpOut * kMxCtaWarps;
inline constexpr std::uint32_t kMxMaxTokens = 1U << 20;

[[nodiscard]] constexpr bool muse_mx_tensorcore_shape(int n, int k) noexcept {
    return (n == 4608 && k == 1536) || (n == 1536 && (k == 1536 || k == 8960));
}

[[nodiscard]] constexpr std::uint32_t muse_mx_token_tiles(std::uint32_t t) noexcept {
    return t > 16 ? 4U : t > 8 ? 2U : 1U;
}

// PTX mma.sync m16n8k32 with weights as A and token codes as B. scale_thread=0
// supplies A from lanes 4g,4g+1 and B from lane 4g. Other copies are redundant.
struct MxWarpLane {
    std::uint32_t g, t;
    explicit MUSE_MX_HD constexpr MxWarpLane(std::uint32_t lane) : g(lane / 4U), t(lane % 4U) {}
    [[nodiscard]] MUSE_MX_HD constexpr std::uint32_t k() const noexcept { return 4U * t; }
    [[nodiscard]] MUSE_MX_HD constexpr std::uint32_t weight_scale_row() const noexcept { return g + 8U * (t & 1U); }
    [[nodiscard]] MUSE_MX_HD constexpr std::uint32_t out_row(std::uint32_t acc) const noexcept {
        return g + (acc >= 2 ? 8U : 0U);
    }
    [[nodiscard]] MUSE_MX_HD constexpr std::uint32_t out_token(std::uint32_t acc) const noexcept {
        return 2U * t + (acc & 1U);
    }
};

[[nodiscard]] MUSE_MX_HD constexpr std::uint64_t mxfp8_weight_scale_offset(
    std::uint32_t row, std::uint32_t block, std::uint32_t groups) noexcept {
    return (std::uint64_t(row / 16) * groups + block) * 16 + row % 16;
}

} // namespace infernix::models::muse_glimmer::vision::detail

#undef MUSE_MX_HD
