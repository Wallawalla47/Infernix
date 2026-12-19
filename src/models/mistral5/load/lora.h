#pragma once

#include "artifact/peft_lora.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/lora.h"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::mistral5 {

struct LayerBinding;

struct LoraBinding {
    struct Site {
        std::uint32_t block;
        LoraGroup LoraLayer::* parent;
        int k = 0, rank = 0;
        std::size_t a = 0;
        struct Slice {
            std::size_t module, b;
            int first;
        };
        std::vector<Slice> slices;
    };

    std::shared_ptr<const artifact::PeftLoraAdapter> adapter;
    std::vector<Site> sites;
    std::size_t bytes = 0;
    bool lossless = false;
};

struct LoraParameters {
    DeviceBuffer factors;
    std::vector<LoraLayer> layers;
};

// The checkpoint numbers dense FFNs separately. Resolve PEFT names
// against pattern positions before assigning physical output rows.
[[nodiscard]] LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers,
                                    const std::filesystem::path& path, bool lossless);
[[nodiscard]] LoraParameters prepare_lora(const LoraBinding& binding, std::size_t blocks, bool upload);

} // namespace infernix::models::mistral5
