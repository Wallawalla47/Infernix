#pragma once

#include "artifact/peft_lora.h"
#include "models/expert_lora_bank.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/lora.h"
#include "models/token_lora.h"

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
    // The routed experts' factors by block, at `experts_at` of the device buffer. Null: none.
    std::shared_ptr<const ExpertLoraBank> experts;
    std::size_t experts_at = 0;
    // The output head's and the token embedding's, at `tokens_at`. Null: none.
    std::shared_ptr<const TokenLora> tokens;
    std::size_t tokens_at = 0;
    std::size_t bytes = 0;
    bool lossless = false;
};

struct LoraParameters {
    DeviceBuffer factors;
    std::vector<LoraLayer> layers;
    std::shared_ptr<const ExpertLoraBank> experts; // the CPU expert engine reads its host copy
    HeadLora head;
    EmbeddingLora embedding;
};

// The checkpoint numbers dense FFNs separately. Resolve PEFT names
// against pattern positions before assigning physical output rows.
[[nodiscard]] LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers,
                                    std::shared_ptr<const artifact::PeftLoraAdapter> adapter, bool lossless);
[[nodiscard]] LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers,
                                    const std::filesystem::path& path, bool lossless);
[[nodiscard]] artifact::PeftParts lora_parts(bool lossless) noexcept;
// A module's name in the checkpoint, for models/lora_pair.h: an export that counts blocks spells it otherwise.
[[nodiscard]] std::string lora_key(const TextConfig& cfg, const std::string& module);
[[nodiscard]] LoraParameters prepare_lora(const LoraBinding& binding, std::size_t blocks, bool upload);

} // namespace infernix::models::mistral5
