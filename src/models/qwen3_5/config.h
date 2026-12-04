#pragma once

#include "models/load_options.h"
#include "models/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::qwen3_5 {

enum class MixerKind { FullAttention, LinearAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
    // Startup override only; original positions remain TextConfig::max_position_embeddings.
    float yarn_factor = 1.0F;
};

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

// A recurrent-depth loop adapter (--loop-adapter, load/loop.h, docs/looped-qwen.md): the core layers
// [core_begin, core_end) run `passes` times, the later passes through a workspace entry, a cross-pass mixer before
// each core layer and per-pass low-rank updates of the core layers' projections; the coda layers
// [core_end, coda_end) take ungated low-rank updates when the core loops. With passes > 1 the text configuration's
// layers are the visits: visit v runs stored layer visits[v].layer, each with its own KV or Gated DeltaNet state.
struct LoopVisit {
    std::uint32_t layer = 0; // the stored layer the visit runs
    std::uint32_t pass  = 0; // its pass over the core (0 outside the core)
};

// A request may run fewer passes than the visits hold (--loop-default-passes, the request's loop_passes): a request of
// depth d runs the core visits of passes 0 .. d - 1, then the coda, with the gates of a d-pass run. The visits whose
// operands differ from the full depth's are its depth variants: a core layer at pass p of a shallower depth d (its
// low-rank updates gated for d), and at depth 1 the coda layers without their updates (pass 0).
struct LoopVariant {
    std::uint32_t layer = 0;
    std::uint32_t pass  = 0;
    std::uint32_t depth = 0;
};

struct LoopConfig {
    std::uint32_t stored_layers = 0;
    std::uint32_t core_begin    = 0;
    std::uint32_t core_end      = 0;
    std::uint32_t coda_end      = 0;
    std::uint32_t lora_rank     = 0;
    std::uint32_t mixer_rank    = 0;
    std::uint32_t entry_rank    = 0;
    float lora_scale            = 0; // lora_alpha / lora_rank
    // Rows of the per-pass gate tables (max_passes - 1), and the pass count the adapter trained up to (T_max).
    std::uint32_t gate_slots     = 0;
    std::uint32_t trained_passes = 0;
    std::uint32_t max_passes     = 0;
    // The visits hold `passes` passes (--loop-passes, the deepest a request may run); a request that names no depth runs
    // default_passes (--loop-default-passes, 1 .. passes).
    std::uint32_t passes         = 1;
    std::uint32_t default_passes = 1;
    // LoopCD-Hidden (--loop-cd-omega): the last pass's output becomes h = m + omega (m - r) against the previous
    // pass's output r, RMS-matched to m, for requests that think (a request with thinking off runs with 0). 0: off.
    float cd_omega = 0;
    std::vector<LoopVisit> visits;

    [[nodiscard]] bool looping() const noexcept { return passes > 1; }
    [[nodiscard]] bool contrasts() const noexcept { return looping() && cd_omega != 0.0F; }
    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_begin; }
    // The gate-table rows pass p (1 .. passes - 1) reads (the reference's p - 1 and passes - 1 - p, clamped to the
    // trained slots as the reference clamps them).
    [[nodiscard]] std::uint32_t pass_slot(std::uint32_t pass) const noexcept { return slot(pass - 1); }
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass) const noexcept { return slot(passes - 1 - pass); }
    // ... in a run of `depth` passes.
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass, std::uint32_t depth) const noexcept {
        return slot(depth - 1 - pass);
    }
    // The visit that leaves stored layer `layer`'s output in the residual: the last pass's for a core layer.
    [[nodiscard]] std::uint32_t visit_of(std::uint32_t layer) const noexcept {
        return layer < core_begin ? layer : layer + (passes - 1) * core_layers();
    }
    // The visit of stored layer `layer` at pass `pass` (a core layer), or its only visit (any other).
    [[nodiscard]] std::uint32_t visit_at(std::uint32_t layer, std::uint32_t pass) const noexcept {
        if (layer < core_begin) { return layer; }
        if (layer < core_end) { return layer + pass * core_layers(); }
        return layer + (passes - 1) * core_layers();
    }
    // The depth variants, in a fixed order: depths 1 .. passes - 1, each its passes 1 .. depth - 1 over the core
    // layers, and depth 1's coda layers.
    [[nodiscard]] std::vector<LoopVariant> variants() const {
        std::vector<LoopVariant> out;
        for (std::uint32_t depth = 1; looping() && depth < passes; ++depth) {
            for (std::uint32_t pass = 1; pass < depth; ++pass) {
                for (std::uint32_t layer = core_begin; layer < core_end; ++layer) { out.push_back({layer, pass, depth}); }
            }
            if (depth == 1) {
                for (std::uint32_t layer = core_end; layer < coda_end; ++layer) { out.push_back({layer, 0, 1}); }
            }
        }
        return out;
    }

private:
    [[nodiscard]] std::uint32_t slot(std::uint32_t index) const noexcept {
        return std::min(index, std::min(gate_slots - 1, trained_passes - 2));
    }
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers   = 0;
    std::uint32_t linear_attention_layers = 0;
    std::optional<AttentionConfig> attention;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    // Set by the load plan: the text blocks store their routed experts as one bank each
    // (weights.h OffloadedMoeWeights), which the Program serves through its expert cache.
    bool offloaded_experts = false;
    // Set by the load plan with --loop-adapter: the layers above are then its visits (LoopConfig::visits) once it
    // loops, the artifact's own layers its stored layers.
    std::optional<LoopConfig> loop;

    [[nodiscard]] std::uint32_t stored_layers() const noexcept {
        return loop && loop->looping() ? loop->stored_layers : num_hidden_layers;
    }
    // The visit index of each stored layer's output (identity without a looping adapter).
    [[nodiscard]] std::uint32_t visit_of(std::uint32_t layer) const noexcept {
        return loop && loop->looping() ? loop->visit_of(layer) : layer;
    }
};

struct VisionConfig {
    std::uint32_t depth                   = 0;
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_heads               = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t temporal_patch_size     = 0;
    std::uint32_t spatial_merge_size      = 0;
    std::uint32_t num_position_embeddings = 0;
    std::uint32_t position_grid_side      = 0;
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merger_width() const;
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
};

// A DSpine drafter's code bridge (docs/maintainer/dspine.md): code width C, message rank R, the
// head's candidates a draft row chains (16) and the bridge's epsilon; the trained block (the anchor
// and block_size - 1 masks) and window. Its layers are the DraftConfig's: every one sliding at the
// trained window, causal inside the drafted block.
struct DSpineConfig {
    std::uint32_t block_size     = 0;
    std::uint32_t trained_window = 0;
    std::uint32_t code_size      = 0;
    std::uint32_t rank           = 0;
    std::uint32_t head_top_k     = 0;
    float bridge_eps             = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    float yarn_factor                     = 1.0F;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;
    // --spec dspine: the standalone drafter artifact's bridge (LoadOptions::draft_model). Its layers bind
    // as a DFlash drafter's, under the component dspine; sliding_window is its ring and attention window.
    std::optional<DSpineConfig> dspine;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
    // LoadOptions::mtp_expert_pool: with offloaded experts, the MTP drafter's routed experts are pinned in host memory
    // and its draft steps route among those held by this many device slots
    // (runtime/expert_offload/drafter_pool.h); mtp_expert_bytes is one expert's gate/up and down rows (set by the load
    // plan). 0: the drafter's bank is device-resident.
    std::uint32_t mtp_expert_slots = 0;
    std::uint64_t mtp_expert_bytes = 0;
};

// Runtime position envelope; native max_position_embeddings remains artifact metadata.
// The same ceiling bounds Text and each selected draft, without enlarging default context.
[[nodiscard]] std::uint32_t rope_context_ceiling(std::uint32_t native_positions, float factor);

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// The DraftConfig of the standalone DSpine drafter whose artifact directory is `drafter` (its only
// component dspine, architecture DSpineDraftModel), checked against the target it drafts for: its
// hidden width, vocabulary and layer count. Throws artifact::ArtifactError naming the field that is
// missing, malformed or outside what the engine implements.
[[nodiscard]] DraftConfig parse_dspine_config(const artifact::Directory& drafter, const TextConfig& target);

} // namespace infernix::models::qwen3_5
