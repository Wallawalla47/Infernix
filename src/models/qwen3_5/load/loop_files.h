#pragma once

#include <filesystem>

namespace infernix::models::qwen3_5 {

// The loop adapter's files at `path`: its directory (which must hold exactly one ckpt_*.safetensors) or that file, and
// the .json of the same name beside it. Refuses a path without them.
struct LoopAdapterFiles {
    std::filesystem::path weights;
    std::filesystem::path config;
};
[[nodiscard]] LoopAdapterFiles loop_adapter_files(const std::filesystem::path& path);

} // namespace infernix::models::qwen3_5
