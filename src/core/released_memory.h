#pragma once

// Memory another process holds that a plan counts as free (Engine::plan's EnginePlanRelease): a server that will have
// stopped by the time the planned one starts. The synchronous planner's own Host and VRAM queries
// see the credit. Other plans and sampling threads see their own readings, including during unwind.

#include <cstdint>

namespace infernix {

namespace detail {
struct ReleaseCredit {
    std::uint64_t vram, ram;
};
inline thread_local ReleaseCredit plan_credit{};
} // namespace detail

[[nodiscard]] inline std::uint64_t released_vram_bytes() noexcept { return detail::plan_credit.vram; }
[[nodiscard]] inline std::uint64_t released_ram_bytes() noexcept { return detail::plan_credit.ram; }

class ScopedReleasedMemory {
public:
    ScopedReleasedMemory(std::uint64_t vram_bytes, std::uint64_t ram_bytes) noexcept : previous_(detail::plan_credit) {
        detail::plan_credit = {vram_bytes, ram_bytes};
    }
    ~ScopedReleasedMemory() { detail::plan_credit = previous_; }
    ScopedReleasedMemory(const ScopedReleasedMemory&)            = delete;
    ScopedReleasedMemory& operator=(const ScopedReleasedMemory&) = delete;

private:
    detail::ReleaseCredit previous_;
};

} // namespace infernix
