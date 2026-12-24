#pragma once

#include "artifact/peft_lora.h"
#include "models/expert_lora_bank.h"
#include "models/token_lora.h"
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
// (their A stacked). SharedInput holds the shared expert's gate and up, the router and the shared expert's score
// (shared_expert_gate), the last two added to the router's FP32 logit rows: one input, one shrink.
// Ple: the per-layer embeddings' key_proj and value_proj, over the n-gram embedding.
enum class LoraSiteKind : std::uint8_t { GdnInput, AttentionInput, MixerOutput, SharedInput, SharedDown, Ple };

// The modules of one hyper-connection mix: input_mix_weight_down, block_inject_weight and input_mix_weight_up. They run as no site: Parameters merges them into the
// mix's matrices (execution/merged_lora.h).
struct LoraMix {
    std::optional<std::size_t> down, inject, up;
    [[nodiscard]] bool any() const noexcept { return down || inject || up; }
};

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
    // The router (mlp.gate), one row an expert.
    std::optional<std::size_t> router;
    // The per-layer embeddings' projections (PleConfig::layer alone has them).
    std::optional<std::size_t> ple_key, ple_value;
    LoraMix attn_hc, mlp_hc;
    // The router's rows and the shared expert's score, trained whole (modules_to_save): indices into the adapter's whole_weights().
    std::optional<std::size_t> whole_router, whole_score;

    [[nodiscard]] bool any() const noexcept {
        return gdn_qkv || gdn_z || gdn_a || gdn_b || gdn_out || query || key || value || index_qk || output ||
               shared_gate || shared_up || shared_down || shared_score || router || ple_key || ple_value || attn_hc.any() || mlp_hc.any() || whole_router || whole_score;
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
    std::uint64_t in   = 0;                  // A's width (K): the input's, rounded up to the shrink's chunk (ops::kLoraShrinkChunk) with zero columns
    std::uint64_t a_offset = 0;              // bytes
    std::vector<std::uint64_t> b_offsets;    // bytes, one per module: its first row of B
    std::vector<std::uint32_t> parent_rows;  // one per module: its first row in its parent projection
};

// The rows of each module of an adapted parent (TextConfig's shapes): a parent's B holds all of its modules' rows.
struct LoraParentRows {
    std::uint32_t gdn_qkv = 0, gdn_z = 0, gdn_control = 0;      // [qkv | z] and [a | b] (each control value_heads)
    std::uint32_t query = 0, key = 0, value = 0, index_qk = 0; // [query | gate | k | v | index q | index k]
    std::uint32_t shared = 0;                                  // [gate | up], each the shared intermediate
    std::uint32_t router = 0;                                  // [router | score]
    std::uint32_t ple_key = 0, ple_value = 0;                  // [key | value]
};

// A PEFT LoRA adapter (`--lora`, docs/lora.md) bound to a Qwen4-35B-A3B text configuration: every module mapped to its
// stored layer and projection and checked against the configuration's shapes. Refuses the modules this route does not
// adapt (vision, MTP and the drafter; on the lossless route the routed experts, the router, the hyper-connections, the
// per-layer embeddings, the token embedding, the head and a shared expert bank too) and a rank above kLoraMaxRank, naming them.
struct LoraBinding {
    std::shared_ptr<const artifact::PeftLoraAdapter> adapter;
    std::vector<LoraLayer> layers; // one per stored text layer
    LoraMix final_mixer;           // the hyper-connection mix before the final norm
    std::uint32_t max_rank = 0;    // the largest module rank (unpadded)
    LoraParentRows rows;           // the parents' module rows (site_layout)
    // The routed experts' factors and a shared expert bank's, one layer each (null: the adapter has none), after the sites' in the device buffer.
    std::shared_ptr<ExpertLoraBank> experts;
    // The output head's and the token embedding's, after the experts'. Null: none.
    std::shared_ptr<const TokenLora> tokens;
    // The --lossless route (TextConfig::lossless): A is stored as its three exact BF16 planes (ops::lossless_lora_split3)
    // instead of FP32.
    bool lossless = false;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const {
        return adapter->modules().at(index);
    }
    // The adapter's directory (the startup log and the load summary).
    [[nodiscard]] std::filesystem::path source() const { return adapter->weights_path().parent_path(); }
    // The device bytes of the factors as Parameters uploads them: on the fast routes the sites' BF16 factors
    // (site_layout), then the routed experts'; on the lossless route each module's A as its three BF16 planes [padded rank, 3 in] and B [out,
    // padded rank] in FP32, each from a 256-byte boundary.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // The fast routes' sites, layer by layer in LoraSiteKind order, and (bytes) the buffer's size.
    [[nodiscard]] std::vector<LoraSiteLayout> site_layout(std::uint64_t* bytes = nullptr) const;
    // Whether the adapter changes matrices that Parameters rewrites for every request: --dynamic-lora then has no stock ones left.
    [[nodiscard]] bool rewrites() const noexcept;
    // A one-line description for the startup log: modules, layers, ranks, the factors' stored type.
    [[nodiscard]] std::string describe() const;
};

// `looped`: a loop adapter follows, whose visits may run a shared expert bank's layer dense: its modules then bind as the dense projections' too.
[[nodiscard]] LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const TextConfig& text, bool looped = false);
[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text, bool looped = false);
// The parts of an adapter that the route takes, and a module's name for joining two (models/lora_pair.h).
[[nodiscard]] artifact::PeftParts lora_parts(const TextConfig& text) noexcept;
[[nodiscard]] std::string lora_key(const std::string& module);

// The routes but the lossless one: refuses (artifact::ArtifactError) an adapter on a projection whose input's width ops::lora_shrink takes neither as it is nor
// padded. The lossless route has a product of its own, for any width.
void require_lora_widths(const LoraBinding& binding, const TextConfig& text);

// q_proj's lora_B [2 * heads * head_dim, rank] in Hugging Face's row order (per head its query rows, then its gate rows)
// put into the converter's: every head's query rows, then every head's gate rows (the query and gate parents).
[[nodiscard]] std::vector<float> lora_query_rows(const std::vector<float>& b, std::uint32_t heads, std::uint32_t head_dim,
                                                 std::uint32_t rank);

} // namespace infernix::models::qwen4
