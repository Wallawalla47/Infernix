#pragma once

#include <chrono>

namespace infernix::models::qwen4::testing {

// Hold the next decode or verification round's n-gram publication after graph submission.
// Process-wide, for the Engine recovery test. Zero disarms it.
void delay_next_ngram_publication(std::chrono::milliseconds delay) noexcept;

} // namespace infernix::models::qwen4::testing
