#pragma once

// How much longer a test may take that limits its own time: a checked build (INFERNIX_MEMORY_CHECKS, tests/README.md) runs up to twenty times slower.
namespace infernix::test {
#ifdef INFERNIX_MEMORY_CHECKS
inline constexpr int kSlower = 20;
#else
inline constexpr int kSlower = 1;
#endif
} // namespace infernix::test
