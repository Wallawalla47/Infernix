#pragma once

#include "artifact/peft_lora.h"
#include "models/expert_lora_bank.h"
#include "models/moe_lora.h"
#include "models/token_lora.h"
#include "models/qwen3_5/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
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

// One adapter's factors inside a module that concatenates two (a loop adapter's update and a --lora module on the same
// visit and projection, merge_lora): its A rows and B columns from rank `offset` (a multiple of 16, so each part's
// rank steps stay their own), B's column j multiplied by b_rank_scale[j] (empty: 1) and by b_factor in FP32 before the
// factors' BF16 rounding.
struct LoraPart {
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::string a_tensor, b_tensor;
    std::uint32_t rank = 0, offset = 0;
    std::vector<float> b_rank_scale;
    float b_factor = 1.0F;
    // The --lora adapter's part (the loop update's otherwise): its B columns are the same on every visit of its stored
    // layer, so a site that holds both kinds keeps them in a B of their own, shared by those visits
    // (ops::LoraAddend::split, execution/lora_parameters.h).
    bool lora = false;
};

// A LoRA adapter (`--lora`) bound to a Qwen3.5 text configuration: every module mapped to its layer and projection
// and checked against the configuration's shapes. Refuses modules this route does not adapt (vision, MTP), naming them.
struct LoraBinding {
    // The safetensors file the factors are read from: the PEFT adapter's (--lora), or a loop adapter's
    // (--loop-adapter, load/loop.h), whose updates are bound as one module per visit and projection.
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::vector<artifact::PeftLoraModule> modules;
    // Per module (empty, or one value per rank): B's column j multiplied by b_rank_scales[i][j] in FP32 before the
    // factors' BF16 rounding (a loop adapter's per-pass gate, folded into B). Empty for every --lora module.
    std::vector<std::vector<float>> b_rank_scales;
    // Per module (empty, or the parts it concatenates): a merged module's factors come from its parts' files, and its
    // rank covers them all (merge_lora). Empty for a module read from `file` alone.
    std::vector<std::vector<LoraPart>> parts;
    std::vector<LoraLayer> layers; // one per text layer
    // A mixture's modules, not in `layers`: the router, the shared expert and its score; and its routed experts. Null: none.
    std::shared_ptr<const MoeLora> moe;
    std::shared_ptr<const ExpertLoraBank> experts;
    // The output head's and the token embedding's. Null: none.
    std::shared_ptr<const TokenLora> tokens;
    // Every module's rank rounded up to a multiple of 16 (ops::LoraAddend::rank): the largest.
    std::uint32_t padded_rank = 0;
    // The adapter's directory (log and summary), its factors' stored type and the base model it names.
    std::filesystem::path source;
    std::string dtype, base_model;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const { return modules.at(index); }
    [[nodiscard]] std::vector<float> read_a(std::size_t index) const;
    [[nodiscard]] std::vector<float> read_b(std::size_t index) const;
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe() const;
};

// `shared_bank`: the artifact stores the mixture's shared expert in the routed experts' bank (OffloadedMoeWeights::shared_expert).
[[nodiscard]] LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const TextConfig& text, bool shared_bank = false);
[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text, bool shared_bank = false);
// The parts of an adapter that the model takes (models/lora_pair.h).
[[nodiscard]] artifact::PeftParts lora_parts(const TextConfig& text) noexcept;

// --dynamic-lora on the reproducible route: refuses (artifact::ArtifactError) an adapter on in_proj_a or in_proj_b of a layer where `always` (the --lora adapter
// beside it, or null) has none there. They run other kernels than the unadapted model (execution/gdn.cpp), so a request the gate leaves alone would change beside a
// selected one, whose round runs them for every column.
void require_invariant_lora(const LoraBinding& binding, const LoraBinding* always = nullptr);

// A loop adapter's updates (`loop`, a binding over the visits or depth variants, load/loop.h) together with a --lora
// adapter (`user`, bound to the stored layers): binding layer i takes stored layer layer_of[i]'s --lora modules beside
// its own updates. A projection both adapt becomes one module whose rank holds the update first (its factors, scale and
// bits as alone) and the --lora module from the next multiple of 16, its B multiplied by its scale over the update's;
// a projection one adapts keeps that module. The update's ranks are an always-on adapter's (PeftLoraModule::always), before those of `user` that are.
// Refuses a merged rank above ops::kLoraMaxRank.
[[nodiscard]] LoraBinding merge_lora(const LoraBinding& loop, const LoraBinding& user,
                                     std::span<const std::uint32_t> layer_of);

// How many of module `index`'s rank rows, as a site stores them, every request takes (ops::LoraAlwaysRows). `split`: the site's (0: it keeps its modules' ranks as the
// binding numbers them). A site with a split stores a --lora part from row `split`, also of a module that the loop leaves alone, whose own numbering starts at 0.
[[nodiscard]] std::uint32_t site_always_ranks(const LoraBinding& binding, std::size_t index, std::uint32_t split);

} // namespace infernix::models::qwen3_5
