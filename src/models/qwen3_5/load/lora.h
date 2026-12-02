#pragma once

#include "artifact/peft_lora.h"
#include "models/qwen3_5/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen3_5 {

// The PEFT modules (indices into PeftLoraAdapter::modules()) an adapter targets in one text layer.
struct LoraLayer {
    // Gated full attention: q_proj (its rows are each head's query then output gate), k_proj, v_proj, o_proj.
    std::optional<std::size_t> query, key, value, output;
    // The dense MLP: gate_proj, up_proj, down_proj.
    std::optional<std::size_t> gate, up, down;
    // Gated DeltaNet (linear attention): in_proj_qkv (query, key and value channels, the convolution's input),
    // in_proj_z (the output gate), in_proj_a and in_proj_b (the decay and beta controls), out_proj.
    std::optional<std::size_t> gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_output;

    [[nodiscard]] bool attention_input() const noexcept { return query || key || value; }
    [[nodiscard]] bool mlp_input() const noexcept { return gate || up; }
    [[nodiscard]] bool gdn_projection() const noexcept { return gdn_qkv || gdn_z; }
    [[nodiscard]] bool gdn_control() const noexcept { return gdn_a || gdn_b; }
    [[nodiscard]] bool gdn_input() const noexcept { return gdn_projection() || gdn_control(); }
    [[nodiscard]] bool any() const noexcept {
        return attention_input() || output || mlp_input() || down || gdn_input() || gdn_output;
    }
};

// A LoRA adapter (`--lora`) bound to a Qwen3.5 text configuration: every module mapped to its layer and projection
// and checked against the configuration's shapes. Refuses modules this route does not adapt (MoE experts, vision, MTP,
// embeddings and heads), naming them.
struct LoraBinding {
    // The safetensors file the factors are read from: the PEFT adapter's (--lora), or a loop adapter's
    // (--loop-adapter, load/loop.h), whose updates are bound as one module per visit and projection.
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::vector<artifact::PeftLoraModule> modules;
    // Per module (empty, or one value per rank): B's column j multiplied by b_rank_scales[i][j] in FP32 before the
    // factors' BF16 rounding (a loop adapter's per-pass gate, folded into B). Empty for every --lora module.
    std::vector<std::vector<float>> b_rank_scales;
    std::vector<LoraLayer> layers; // one per text layer
    // Every module's rank rounded up to a multiple of 16 (ops::LoraAddend::rank): the largest.
    std::uint32_t padded_rank = 0;
    // The adapter's directory (log and summary), its factors' stored type and the base model it names.
    std::filesystem::path source;
    std::string dtype, base_model;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const { return modules.at(index); }
    [[nodiscard]] std::vector<float> read_a(std::size_t index) const { return file->read_f32(module(index).a_tensor); }
    [[nodiscard]] std::vector<float> read_b(std::size_t index) const;
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe() const;
};

[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text);

} // namespace infernix::models::qwen3_5
