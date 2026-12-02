#pragma once

// --loop-cd-omega, which infernix, infernix-serve and infernix-perplexity share (docs/looped-qwen.md).

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

// LoopCD-Hidden's weight: a finite number from 0 (off) up.
[[nodiscard]] inline float parse_loop_cd_omega(std::string_view text) {
    const std::string value(text);
    std::size_t used = 0;
    float omega      = -1.0F;
    try {
        omega = std::stof(value, &used);
    } catch (const std::exception&) { used = 0; }
    if (value.empty() || used != value.size() || !std::isfinite(omega) || omega < 0.0F) {
        throw std::invalid_argument("--loop-cd-omega must be a finite number of 0 or more");
    }
    return omega;
}

// A loop depth option's value: 1 to 8 passes.
[[nodiscard]] inline std::uint32_t parse_loop_depth(std::string_view option, std::string_view text) {
    if (text.size() != 1 || text[0] < '1' || text[0] > '8') {
        throw std::invalid_argument(std::string(option) + " must be 1 to 8");
    }
    return static_cast<std::uint32_t>(text[0] - '0');
}

} // namespace infernix::product
