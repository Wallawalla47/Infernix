#pragma once

#include "artifact/peft_lora.h"
#include "artifact/schema.h"

namespace infernix::models::muse_glimmer::lora_layout {

constexpr std::size_t kAlignment = 256;

inline std::uint32_t round_up16(std::uint32_t value) { return (value + 15U) / 16U * 16U; }
inline std::size_t region(std::size_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

[[noreturn]] inline void refuse(const artifact::PeftLoraAdapter& adapter, const std::string& what) {
    throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " + what);
}

} // namespace infernix::models::muse_glimmer::lora_layout
