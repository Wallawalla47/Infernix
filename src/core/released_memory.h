#pragma once

// Memory another process holds that a plan counts as free (Engine::plan's EnginePlanRelease): a server that will have
// stopped by the time the planned one starts. While a ScopedReleasedMemory lives, host_memory_snapshot() and every real
// VRAM source add it to what they read, so each family's sizing takes it in without a term of its own. Only a plan sets
// it: it allocates nothing, so nothing is ever placed in memory that is not free.

#include <atomic>
#include <cstdint>

namespace infernix {

namespace detail {
inline std::atomic<std::uint64_t> g_released_vram{0};
inline std::atomic<std::uint64_t> g_released_ram{0};
} // namespace detail

[[nodiscard]] inline std::uint64_t released_vram_bytes() noexcept { return detail::g_released_vram.load(); }
[[nodiscard]] inline std::uint64_t released_ram_bytes() noexcept { return detail::g_released_ram.load(); }

class ScopedReleasedMemory {
public:
    ScopedReleasedMemory(std::uint64_t vram_bytes, std::uint64_t ram_bytes) noexcept
        : vram_(detail::g_released_vram.exchange(vram_bytes)), ram_(detail::g_released_ram.exchange(ram_bytes)) {}
    ~ScopedReleasedMemory() {
        detail::g_released_vram.store(vram_);
        detail::g_released_ram.store(ram_);
    }
    ScopedReleasedMemory(const ScopedReleasedMemory&)            = delete;
    ScopedReleasedMemory& operator=(const ScopedReleasedMemory&) = delete;

private:
    std::uint64_t vram_;
    std::uint64_t ram_;
};

} // namespace infernix
