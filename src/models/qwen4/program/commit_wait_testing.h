#pragma once

namespace infernix::models::qwen4::testing {

// The next verification round whose commit graph was launched ahead, behind its gate, finds no device memory while it waits for its results, as a CUDA
// call there does under VRAM pressure. Process-wide, for the Engine recovery test; one round takes it.
void fail_next_commit_wait() noexcept;

} // namespace infernix::models::qwen4::testing
