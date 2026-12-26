#pragma once

#include <chrono>

namespace infernix::models::qwen4::testing {

// Hold the next decode or verification round's n-gram publication after graph submission.
// Process-wide, for the Engine recovery test. Zero disarms it.
void delay_next_ngram_publication(std::chrono::milliseconds delay) noexcept;

// Hold the rows of the next prompt call that reads them behind the gate. Process-wide; zero disarms it. The delay
// stays armed until such a call takes it: a prompt call that reads its rows before the launch leaves it.
void delay_next_gated_prompt_rows(std::chrono::milliseconds delay) noexcept;
[[nodiscard]] bool gated_prompt_rows_delay_armed() noexcept;

// Keep the device from the next prompt call that reads its rows behind the gate for this long, as one that is behind would
// be: the host goes on to the next round meanwhile. Process-wide; zero disarms it.
void hold_next_gated_prompt_call(std::chrono::milliseconds hold) noexcept;
[[nodiscard]] bool gated_prompt_hold_armed() noexcept;

// Take the n-gram volume's drive for one of this many random reads a second in place of the start's probe.
// Process-wide; zero returns to the probe.
void assume_ngram_read_rate(double reads_per_second) noexcept;

} // namespace infernix::models::qwen4::testing
