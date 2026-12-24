#pragma once

#include <cstdint>

namespace infernix::ops {

// The low-rank factors of one layer's routed experts (expert_lora.h), BF16, in device memory (the CPU expert engine's: host memory), at the adapter's own ranks. A factor that every expert shares is stored once.
struct ExpertLoraFactors {
    // Over the experts' input: [experts or 1, in_rank, H]. The gate's rows take ranks [gate.first, gate.first + gate.rank) of it, the up rows theirs.
    const std::uint16_t* in_a = nullptr;
    std::int32_t in_rank      = 0;
    bool in_a_shared          = false;
    struct Rows {
        const std::uint16_t* b = nullptr; // [experts or 1, rank, I]; null: no term on these rows
        std::int32_t first = 0, rank = 0;
        bool shared = false;
        std::int32_t always = 0; // the first ranks of these, which are an always-on adapter's: a column that a lane mask leaves out takes them too
    };
    Rows gate, up;
    bool gate_rows = true; // the experts have a gate, so a call's terms hold its rows before the up rows, zero where the adapter has none
    // Over h: A [experts or 1, down_rank, I], B [experts or 1, down_rank, H].
    const std::uint16_t* down_a = nullptr;
    const std::uint16_t* down_b = nullptr;
    std::int32_t down_rank      = 0;
    bool down_a_shared = false, down_b_shared = false;
    std::int32_t down_always = 0; // as Rows::always

    [[nodiscard]] bool gate_up() const noexcept { return in_a != nullptr; }
    [[nodiscard]] bool down() const noexcept { return down_a != nullptr; }
    [[nodiscard]] bool present() const noexcept { return gate_up() || down(); }
    [[nodiscard]] bool any_always() const noexcept { return gate.always + up.always + down_always > 0; }
};

// The largest number of ranks over one input (gate's and up's together, or down's).
inline constexpr std::int32_t kExpertLoraMaxRank = 256;

} // namespace infernix::ops
