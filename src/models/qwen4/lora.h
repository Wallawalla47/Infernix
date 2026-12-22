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

// The lossless route's rank step: each module's rank is padded with zeros to a multiple of it (its FP32 B columns).
inline constexpr std::uint32_t kLoraRankStep = 4;
// The fast routes' rank step: a site's modules share one rank padded to a multiple of 16 (ops::lora_shrink's row tiles,
// ops::lora_term_add's k-steps).
inline constexpr std::uint32_t kLoraTermRankStep = 16;
// The largest rank (padded) one module may have: ops::lora_term_add's and the lossless Ops'.
inline constexpr std::uint32_t kLoraMaxRank = 128;

[[nodiscard]] constexpr std::uint32_t lora_padded_rank(std::uint32_t rank) noexcept {
    return (rank + kLoraRankStep - 1) / kLoraRankStep * kLoraRankStep;
}
[[nodiscard]] constexpr std::uint32_t lora_term_rank(std::uint32_t rank) noexcept {
    return (rank + kLoraTermRankStep - 1) / kLoraTermRankStep * kLoraTermRankStep;
}

// The fast routes' sites (every route but --lossless): the modules that read one input share one ops::lora_shrink
// (their A stacked). SharedInput holds the shared expert's gate and up and its score (shared_expert_gate, added to the
// router's FP32 logit row): one input, one shrink.
enum class LoraSiteKind : std::uint8_t { GdnInput, AttentionInput, MixerOutput, SharedInput, SharedDown };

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

// One site's factors on the fast routes, in the device buffer Parameters uploads: A BF16 [modules x rank, in] (module j's
// rows from j x rank, its rank's rows then zeros) and B BF16 [rows, rank] (its rank's columns then zeros) of each parent
// projection the site's modules adapt: every row of the parent (the parent's modules in order, each out rounded up to
// 16), so an adapted projection's term reads one B over its rows; a module the adapter leaves out keeps zero rows.
// Each region from a 256-byte boundary.
struct LoraSiteLayout {
    std::size_t layer = 0;
    LoraSiteKind kind = LoraSiteKind::GdnInput;
    std::vector<std::size_t> modules;        // the binding's module indices, in U's order
    std::uint32_t rank = 0;                  // the modules' largest rank, padded to kLoraTermRankStep
    std::uint64_t in   = 0;                  // the input's width (K)
    std::uint64_t a_offset = 0;              // bytes
    std::vector<std::uint64_t> b_offsets;    // bytes, one per module: its first row of B
    std::vector<std::uint32_t> parent_rows;  // one per module: its first row in its parent projection
};

// The rows of each module of an adapted parent (TextConfig's shapes): a parent's B holds all of its modules' rows.
struct LoraParentRows {
    std::uint32_t gdn_qkv = 0, gdn_z = 0, gdn_control = 0;      // [qkv | z] and [a | b] (each control value_heads)
    std::uint32_t query = 0, key = 0, value = 0, index_qk = 0; // [query | gate | k | v | index q | index k]
    std::uint32_t shared = 0;                                  // [gate | up], each the shared intermediate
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
    LoraParentRows rows;           // the parents' module rows (site_layout)
    // The --lossless route (TextConfig::lossless): A is stored as its three exact BF16 planes (ops::lossless_lora_split3)
    // instead of FP32.
    bool lossless = false;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const {
        return adapter->modules().at(index);
    }
    // The adapter's directory (the startup log and the load summary).
    [[nodiscard]] std::filesystem::path source() const { return adapter->weights_path().parent_path(); }
    // The device bytes of the factors as Parameters uploads them: on the fast routes the sites' BF16 factors
    // (site_layout); on the lossless route each module's A as its three BF16 planes [padded rank, 3 in] and B [out,
    // padded rank] in FP32, each from a 256-byte boundary.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // The fast routes' sites, layer by layer in LoraSiteKind order, and (bytes) the buffer's size.
    [[nodiscard]] std::vector<LoraSiteLayout> site_layout(std::uint64_t* bytes = nullptr) const;
    // A one-line description for the startup log: modules, layers, ranks, the factors' stored type.
    [[nodiscard]] std::string describe() const;
};

[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text);

// The routes but the lossless one: refuses (artifact::ArtifactError) an adapter on the shared expert's down_proj where its
// input is no whole number of the shrink's chunks (ops::kLoraShrinkChunk): Flash-Next's 640. The lossless route has a
// product of its own, for any width.
void require_lora_widths(const LoraBinding& binding, const TextConfig& text);

// q_proj's lora_B [2 * heads * head_dim, rank] in Hugging Face's row order (per head its query rows, then its gate rows)
// put into the converter's: every head's query rows, then every head's gate rows (the query and gate parents).
[[nodiscard]] std::vector<float> lora_query_rows(const std::vector<float>& b, std::uint32_t heads, std::uint32_t head_dim,
                                                 std::uint32_t rank);

} // namespace infernix::models::qwen4
