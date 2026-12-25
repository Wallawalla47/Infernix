#pragma once

#include <string>

namespace infernix::text {

// repr(float) of a binary64 as Python's json.dumps writes it (NaN, Infinity, -Infinity for the non-finite): the shortest digits
// that read back as the value, which is what every model's official template puts into its prompts.
[[nodiscard]] std::string python_float(double value);

} // namespace infernix::text
