#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models {

using Sha256Digest = std::array<std::uint8_t, 32>;

[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> input);
[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> input,
                                  const std::function<void()>& checkpoint);
[[nodiscard]] Sha256Digest sha256(std::string_view input);
// Each input's, on up to four threads when there is much of it: an agent sends all its screenshots again on every turn, and each is
// known by its hash. `checkpoint` may run on those threads; what it throws ends them all and is thrown here.
[[nodiscard]] std::vector<Sha256Digest> sha256_each(std::span<const std::span<const std::uint8_t>> inputs,
                                                    const std::function<void()>& checkpoint);
[[nodiscard]] std::string sha256_hex(const Sha256Digest& digest);

namespace testing {
// Hash without the CPU's SHA instructions, as a CPU that has none does.
void sha256_plain_rounds(bool plain) noexcept;
} // namespace testing

} // namespace infernix::models
