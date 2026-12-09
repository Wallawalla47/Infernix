#pragma once

#include "artifact/peft_lora.h"
#include "models/qwen4/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen4 {

// A rank's step on the device: each module's rank is padded with zeros to a multiple of it (ops::lowrank_expand_add
// reads rank values four at a time).
inline constexpr std::uint32_t kLoraRankStep = 4;
// The largest rank (padded) one module may have: ops::lowrank_project's product.
inline constexpr std::uint32_t kLoraMaxRank = 128;

[[nodiscard]] constexpr std::uint32_t lora_padded_rank(std::uint32_t rank) noexcept {
    return (rank + kLoraRankStep - 1) / kLoraRankStep * kLoraRankStep;
}

// The PEFT modules (indices into the adapter's modules()) an adapter targets in one stored text layer.
struct LoraLayer {
    // Gated DeltaNet: in_proj_qkv (query, key and value channels), in_proj_z (the output gate), in_proj_a and
    // in_proj_b (decay and beta controls), out_proj.
    std::optional<std::size_t> gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    // Gated attention: q_proj (each head's query rows, then its output gate's), k_proj, v_proj, the QSA indexer's
    // index_qk_proj (the index query's rows, then the index key's), o_proj.
    std::optional<std::size_t> query, key, value, index_qk, output;
    // The shared expert: gate_proj, up_proj, down_proj, and its score (shared_expert_gate, one row).
    std::optional<std::size_t> shared_gate, shared_up, shared_down, shared_score;

    [[nodiscard]] bool any() const noexcept {
        return gdn_qkv || gdn_z || gdn_a || gdn_b || gdn_out || query || key || value || index_qk || output ||
               shared_gate || shared_up || shared_down || shared_score;
    }
};

// A PEFT LoRA adapter (`--lora`, docs/lora.md) bound to a Qwen4-35B-A3B text configuration: every module mapped to its
// stored layer and projection and checked against the configuration's shapes. Refuses Qwen3.8-Flash-Next, the modules
// this route does not adapt (the router, the routed experts, PLE, the hyper-connections, vision, MTP, the drafter,
// the embeddings and the head), a rank above kLoraMaxRank, and the shared expert's modules on a shared expert bank,
// naming them.
struct LoraBinding {
    std::shared_ptr<const artifact::PeftLoraAdapter> adapter;
    std::vector<LoraLayer> layers; // one per stored text layer
    std::uint32_t max_rank = 0;    // the largest module rank (unpadded)
    // The --lossless route (TextConfig::lossless): A is stored as its three exact BF16 planes (ops::lossless_lora_split3)
    // instead of FP32.
    bool lossless = false;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const {
        return adapter->modules().at(index);
    }
    // The adapter's directory (the startup log and the load summary).
    [[nodiscard]] std::filesystem::path source() const { return adapter->weights_path().parent_path(); }
    // The device bytes of the factors as Parameters uploads them: each module's A [padded rank, in] in FP32 (on the
    // lossless route its three BF16 planes [padded rank, 3 in]) and B [out, padded rank] in FP32, each from a 256-byte
    // boundary.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // A one-line description for the startup log: modules, layers, ranks, the factors' stored type.
    [[nodiscard]] std::string describe() const;
};

[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text);

// q_proj's lora_B [2 * heads * head_dim, rank] in Hugging Face's row order (per head its query rows, then its gate rows)
// put into the converter's: every head's query rows, then every head's gate rows (the query and gate parents).
[[nodiscard]] std::vector<float> lora_query_rows(const std::vector<float>& b, std::uint32_t heads, std::uint32_t head_dim,
                                                 std::uint32_t rank);

} // namespace infernix::models::qwen4
