#pragma once

// Qwen4Exp (Qwen3.8-Flash-Next) instance configuration as recorded by the converter
// (tools/convert/qwen4_exp.py). The mathematics is fixed by this implementation; the config only
// supplies dimensions and the n-gram hash and table geometry
// (docs/maintainer/qwen3_8-flash-next-design.md §2, §12).

#include "core/weight.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include "models/qwen4_exp/frontend/ngram_hash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::qwen4_exp {

enum class MixerKind : std::uint8_t { Attention, Gdn };
enum class GateActivation : std::uint8_t { Sigmoid, Silu };

struct AttentionConfig {
    std::uint32_t heads    = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t key_width() const noexcept { return kv_heads * head_dim; }
};

// Interleaved MRoPE on the first rotary_dim dimensions of a head (half-split rotation).
struct RopeConfig {
    float theta                = 0;
    std::uint32_t rotary_dim   = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::vector<std::uint8_t> pair_axes; // [rotary_dim / 2]: 0 = T, 1 = H, 2 = W
    // Text YaRN (the startup option rope_yarn_factor, [1, 4]; 1 = none): like the reference's one
    // shared rotary embedding, it scales every text rotation (attention Q/K, the QSA indexer's
    // queries and pooled keys, the MTP layer), with max_position_embeddings as the original span.
    float yarn_factor = 1.0F;
};

struct GdnConfig {
    std::uint32_t key_heads     = 0;
    std::uint32_t key_head_dim  = 0;
    std::uint32_t value_heads   = 0;
    std::uint32_t value_head_dim = 0;
    std::uint32_t conv_kernel   = 0;
    GateActivation output_gate  = GateActivation::Sigmoid;
    // A GGUF import (tools/convert/qwen4_exp_gguf.py): the output projection reads its value heads
    // in ggml's tiled order (slot g holds head (g % key_heads) * per_key + g / key_heads), and the
    // decay parameter is A = -exp(A_log) itself (gdn/a), not A_log.
    bool output_ggml_tiled = false;
    bool a_direct          = false;

    [[nodiscard]] std::uint32_t key_width() const noexcept { return key_heads * key_head_dim; }
    [[nodiscard]] std::uint32_t value_width() const noexcept { return value_heads * value_head_dim; }
    [[nodiscard]] std::uint32_t conv_channels() const noexcept { return 2 * key_width() + value_width(); }
};

struct MoeConfig {
    std::uint32_t experts             = 0;
    std::uint32_t top_k               = 0;
    std::uint32_t intermediate        = 0;
    std::uint32_t shared_intermediate = 0;
    // The routed experts' arithmetic (parse_config): W4A16 when the banks carry no activation scales
    // (design §16.2.1), else W4A4 (§16.2); banks whose 4-bit activations are optional run W4A16
    // unless LoadOptions::expert_a4_activations asks for W4A4, and W4A4 banks run W4A16 when
    // LoadOptions::expert_a16_activations asks for it.
    bool a16_experts = false;
    // The banks are W4A4 by their checkpoint: they carry activation scales that are not optional (NVIDIA's
    // NVFP4 recipes A and B), whatever a16_experts resolved to.
    bool a4_native = false;
    // The text config's expert_a4_activations: optional (NVIDIA FP4-Local, design §6.1.2; Qwen4-35B-A3B): the banks
    // carry their calibrated activation scales and permit 4-bit activations, but default to 16-bit.
    bool a4_optional = false;
    // The 16-bit banks' prompt calls run W4A4 on the banks' calibrated activation scales (LoadOptions::
    // expert_a4_activations at Qwen4-35B-A3B's 2,048 x 512 experts, qwen4_35b_a3b-design.md §9.4): the prompt class's
    // arithmetic, while decode and verification keep the 16-bit route a16_experts names. False elsewhere: Flash-Next's
    // option runs W4A4 in every call (a16_experts false).
    bool a4_prompts = false;
    // Every layer stores its shared expert as a one-record NVFP4 bank of the routed bank's layout (NVIDIA's
    // NVFP4-QAD): the routed experts' call runs it as its last job, in the routed bank's arithmetic (load_plan).
    bool shared_bank = false;
};

struct HyperConnectionConfig {
    std::uint32_t streams = 0; // hc_count
    std::uint32_t rank    = 0; // hc_lowrank
};

struct QsaConfig {
    std::uint32_t index_heads    = 0;
    std::uint32_t index_head_dim = 0;
    std::uint32_t budget         = 0; // tokens of complete blocks a query selects at most
    std::uint32_t compress_ratio = 0; // tokens pooled into one index block

    [[nodiscard]] std::uint32_t block_budget() const noexcept { return budget / compress_ratio; }
    // Tokens a query attends to at most: the selected blocks plus its incomplete tail block.
    [[nodiscard]] std::uint32_t max_selected() const noexcept {
        return budget + compress_ratio - 1;
    }
};

// The n-gram table volume written beside the artifact (design §12.2): FP8 E4M3FN rows with one
// per-tensor scale, a GGUF's IQ4_NL rows (design §12.5), the unquantized table's BF16 rows (an exact
// conversion bound to a BF16 volume), or NVIDIA FP4-Local's NVFP4 rows (E2M1 codes, then one E4M3FN
// scale per 16 elements, with one FP32 multiplier for the table; design §12.5), or Q8_0 rows (a GGUF's
// or a .basalt pack's, verbatim: one FP16 scale and 32 int8 codes per block), or BF16 P12 rows (a
// lossless 12-bit row: a sign-and-mantissa byte and a 4-bit exponent offset per value from a per-row
// base, with up to four inline escapes). Any volume of the model's table, in any of the six formats,
// may replace the artifact's at run time (resolve_ngram_volume).
enum class NgramRowFormat : std::uint8_t { Fp8E4m3, Iq4Nl, Bf16, Nvfp4, Q8_0, Bf16P12 };

struct NgramTableConfig {
    NgramRowFormat format = NgramRowFormat::Fp8E4m3;
    // An FP8 volume that is not the artifact's own: its per-tensor scale (BF16 bits), from its header
    // or its known volume id. Empty for the artifact's own table (its ngram_scale parameter) and other formats.
    std::optional<std::uint16_t> fp8_scale;
    // An NVFP4 volume that is not the artifact's own: its FP32 multiplier (bits), from its header.
    // Empty for the artifact's own table (its FP32 ngram_scale parameter) and other formats.
    std::optional<std::uint32_t> nvfp4_scale;
    std::uint64_t rows            = 0;
    std::uint32_t row_bytes       = 0;
    std::uint32_t rows_per_block  = 0;
    std::uint32_t block_bytes     = 0;
    std::uint32_t header_bytes    = 0;
    std::uint64_t blocks          = 0;
    std::uint64_t file_bytes      = 0;
    std::array<std::uint8_t, 16> volume_id{};
};

struct PleConfig {
    std::uint32_t layer        = 0; // zero-based decoder layer the injection precedes
    std::uint32_t embed_dim    = 0;
    std::uint32_t conv_kernel  = 0;
    std::uint32_t conv_dilation = 0; // ngram_size
    NgramConfig ngram;
    std::uint32_t split_parts  = 0;
    NgramTableConfig table;

    [[nodiscard]] std::uint32_t heads() const noexcept {
        return (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    }
    [[nodiscard]] std::uint32_t head_width() const noexcept { return embed_dim / heads(); }
    // Past positions the dilated convolution reads: (kernel - 1) * dilation.
    [[nodiscard]] std::uint32_t conv_span() const noexcept {
        return (conv_kernel - 1) * conv_dilation;
    }
};

// A recurrent-depth loop adapter's run (--loop-adapter; docs/looped-qwen.md, "Looped Qwen4-35B-A3B"): the stored layers
// [core_begin, core_end) run `passes` times, each later pass entering from a gated workspace update of the anchor (the
// residual before the core) and the previous pass's core exit, its cross-pass mixers before their core layers, every
// pass on its own GDN and QSA state. A run of one pass is the base model. Read from the adapter's .json at
// parse_config (apply_loop_config); its tensors are read at load (read_loop_adapter).
struct LoopConfig {
    std::uint32_t core_begin     = 0;
    std::uint32_t core_end       = 0;
    std::uint32_t passes         = 1;
    std::uint32_t max_passes     = 0; // the adapter's gate tables hold max_passes - 1 slots
    std::uint32_t trained_passes = 0; // max_trained_passes: slots past trained_passes - 2 clamp to it
    std::uint32_t entry_rank     = 0;
    std::uint32_t mixer_rank     = 0;
    std::vector<std::uint32_t> mixer_steps; // core steps (layer - core_begin) with a cross-pass mixer, ascending
    bool delta_rms_match = false;           // the v4 form (ops::LoopStreamForm)
    bool mul_ref_rms     = false;           // s_hat = ns * rms(a) (the v3 Flash-Next form)
    // LoopCD-Hidden before the coda (--loop-cd-omega; 0 = off): per-stream or whole-column RMS match, against the
    // first pass's core exit or the penultimate pass's.
    float cd_omega          = 0;
    bool cd_rms_match       = true;
    bool cd_per_stream      = true;
    bool cd_reference_first = true;
    // Prompt split (--loop-prompt-split): calls that are not decode or verification rounds run pass 0 alone, and each
    // core layer copies its pass-0 state into its later passes' slots (Forward::loop_core_impl).
    bool prompt_split = false;
    // The state slot of core layer core_begin + j on pass p >= 1: state_index[(p - 1) * core_layers() + j], its
    // index among the mixers of its kind, numbered after every stored layer's (TextConfig::compact_layer_indices).
    std::vector<std::uint32_t> state_index;

    [[nodiscard]] bool active() const noexcept { return passes > 1; }
    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_begin; }
    [[nodiscard]] bool in_core(std::uint32_t layer) const noexcept { return layer >= core_begin && layer < core_end; }
    // The gate slots of pass p >= 1 of `passes` (the trainer's pass_indices): p - 1 and passes - 1 - p, clamped to
    // the slots the adapter trained.
    [[nodiscard]] std::uint32_t pass_slot(std::uint32_t pass) const noexcept { return clamp_slot(pass - 1); }
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass) const noexcept {
        return clamp_slot(passes - 1 - pass);
    }
    // The index of core step `step`'s mixer in mixer_steps, -1 without one.
    [[nodiscard]] std::int32_t mixer_of(std::uint32_t step) const noexcept {
        const auto it = std::find(mixer_steps.begin(), mixer_steps.end(), step);
        return it == mixer_steps.end() ? -1 : static_cast<std::int32_t>(it - mixer_steps.begin());
    }

private:
    [[nodiscard]] std::uint32_t clamp_slot(std::uint32_t slot) const noexcept {
        const std::uint32_t slots   = max_passes > 1 ? max_passes - 2 : 0;
        const std::uint32_t trained = trained_passes > 2 ? trained_passes - 2 : 0;
        return std::min({slot, slots, trained});
    }
};

struct TextConfig {
    // The artifact's architecture name: Qwen4ExpForCausalLM (Qwen3.8-Flash-Next) or Qwen4MoeForCausalLM (Qwen4).
    std::string architecture_name;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    std::int32_t eos_token_id             = 0;
    std::vector<MixerKind> layer_types;
    // Index of each layer among the layers of its kind.
    std::vector<std::uint32_t> compact_layer_indices;
    // The state slots of each kind: the stored layers' and, with a loop, its later passes' (LoopConfig::state_index).
    std::uint32_t attention_layers = 0;
    std::uint32_t gdn_layers       = 0;
    LoopConfig loop;
    AttentionConfig attention;
    RopeConfig rope;
    GdnConfig gdn;
    MoeConfig moe;
    HyperConnectionConfig hc;
    QsaConfig qsa;
    PleConfig ple;
    // Weights imported from a GGUF (tools/convert/qwen4_exp_gguf.py; the converter writes the gdn_a and
    // gdn_output_order keys): ggml block formats, an IQ4_XS embedding and ggml expert banks.
    bool ggml_weights = false;
    // The lossless route (LoadOptions::lossless; docs/maintainer/lossless-route.md §2a): one scored window
    // per call, every operation correctly rounded (Forward's lossless_* steps).
    bool lossless = false;
    // The design reference (LoadOptions::reference, with lossless; lossless-route.md §3b): the lossless window
    // with a W4A4 bank's declared expert activations and the KV format's codec (design_kv).
    bool design_reference   = false;
    KvCacheStorage design_kv = KvCacheStorage::BFloat16;
    // The routed experts run exact A16 arithmetic over their records' own block scales: a GGUF
    // import's ggml banks or Qwen's block-FP8 banks (fp8_expert_b128_v1). Set by the loader.
    bool exact_experts = false;
    // The largest record stride of exact banks (a GGUF import's strides differ by layer: staging,
    // stream-ring and RAM slots take it), set by the loader from the stored banks; 0 means the NVFP4
    // record's. expert_frame_bytes: the mean stride, rounded up (the expert cache's sizing unit: its
    // pools give every layer the same frame count; ExpertResidency::average_frame_bytes).
    // expert_frame_pools: the cache's pools, one per distinct stride (runtime::expert_offload::frame_pools).
    std::uint64_t expert_frame_stride = 0;
    std::uint64_t expert_frame_bytes  = 0;
    std::uint32_t expert_frame_pools  = 1;
    // What the fast-path selection and --a8-activations' routes read of the weights (program/fast_paths.h),
    // set by the loader from their stored formats, so a start decides before it reads them and Engine::plan
    // as it does: the GDN q/k/v/z projection's format (one dense kernel family serves every layer; a BF16
    // one packed at load runs the BF16 kernels' arithmetic), the routed experts' gate/up plane format
    // (ExpertBankPlanes::gate_up_format), and how many dense projections are GGUF blocks (each layer's mixer
    // input and output and its shared expert's gate/up and down).
    QType dense_format             = QType::BF16;
    QType expert_format            = QType::NVFP4_MUL;
    std::uint32_t ggml_projections = 0;

    // The positions a context may use: the native ones times the YaRN factor, at most 1,048,576.
    [[nodiscard]] std::uint32_t context_ceiling() const noexcept {
        return static_cast<std::uint32_t>(
            std::min(double(max_position_embeddings) * double(rope.yarn_factor), 1048576.0));
    }

    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hc.streams * hidden_size; }

    // The mixers' state slots in order (the prefix cache's groups): one a stored layer, then one per core layer of
    // each later loop pass.
    [[nodiscard]] std::uint32_t state_layers() const noexcept {
        return num_hidden_layers + (loop.active() ? loop.core_layers() * (loop.passes - 1) : 0);
    }
    [[nodiscard]] std::vector<MixerKind> state_layer_types() const {
        std::vector<MixerKind> out = layer_types;
        for (std::uint32_t p = 1; loop.active() && p < loop.passes; ++p) {
            for (std::uint32_t l = loop.core_begin; l < loop.core_end; ++l) { out.push_back(layer_types[l]); }
        }
        return out;
    }
    // Layer `layer`'s state slot on pass `pass` (0 outside the core) in state_layers() order, and its index among
    // the slots of its kind.
    [[nodiscard]] std::uint32_t state_layer(std::uint32_t layer, std::uint32_t pass) const noexcept {
        return pass == 0 ? layer : num_hidden_layers + (pass - 1) * loop.core_layers() + (layer - loop.core_begin);
    }
    [[nodiscard]] std::uint32_t state_index(std::uint32_t layer, std::uint32_t pass) const noexcept {
        return pass == 0 ? compact_layer_indices[layer]
                         : loop.state_index[(pass - 1) * loop.core_layers() + (layer - loop.core_begin)];
    }
};

// What a DFlash2 drafter reads of each tapped target layer L (target_layer_ids), as it was trained:
//   StreamMean  the mean of the 4 hyper-connection streams once layer L completes (incoai's Qwen3.8-Flash-Next
//               drafter; SGLang PR #45142's hc_contract)
//   MixerInput  layer L + 1's attention mixer input, its HC mix of those streams (SGLang's Qwen4 capture of
//               layer id + 1 through the layer's own attn_hyper_connection.mix, PR #38642)
enum class DFlash2Tap : std::uint8_t { StreamMean, MixerInput };

// A DFlash2 drafter (docs/maintainer/dflash.md), bundled in the artifact (its dflash2 component) or from a companion
// artifact (--draft-model): its own block geometry; the hidden width, vocabulary, token embedding and head are the
// target's. Every layer is a sliding-window layer (the drafters of Qwen3.8-Flash-Next and Qwen4-35B-A3B have five).
struct DFlash2Config {
    std::uint32_t layers       = 0;
    AttentionConfig attention;
    std::uint32_t intermediate = 0;
    std::uint32_t window       = 0; // the sliding window and context ring capacity
    float rms_norm_eps         = 0;
    float rope_theta           = 0; // full-head 1-D RoPE at absolute positions
    // The block's own rows: false, each attends to every live row of its block (incoai's drafter); true, row i to rows
    // 0..i only (SGLang's is_causal, RadixArk's Qwen4-35B-A3B drafter). The context is visible to every row either way.
    bool causal    = false;
    DFlash2Tap tap = DFlash2Tap::StreamMean;
    std::vector<std::uint32_t> target_layer_ids; // the tapped target layers (`tap` says what each gives)
    std::uint32_t mask_token_id  = 0;
    std::uint32_t conv_kernel    = 0; // dynamic convolution taps
    std::uint32_t conv_group     = 0; // channels sharing one dynamic coefficient
    std::uint32_t selector_rank  = 0;
    std::uint32_t selector_top_k = 0;
    // Set by the loader from the bound head the drafts read (the proposal head with --lm-head-draft,
    // else the text head): its rows, whether its top-16 runs the fused ops::linear_topk (a Q4
    // proposal head or a Q8 text head), and whether it is a GGUF import's (ggml blocks).
    std::uint32_t head_rows = 0;
    bool fused_head         = false;
    bool ggml_head          = false;

    // The feature width: the target hidden width per tapped layer.
    [[nodiscard]] std::uint32_t feature_width(std::uint32_t hidden) const noexcept {
        return hidden * static_cast<std::uint32_t>(target_layer_ids.size());
    }
};

struct Config {
    TextConfig text;
    bool mtp = false;                // the MTP drafter is bound (--spec mtp)
    std::optional<DFlash2Config> dflash2; // the DFlash2 drafter is bound (--spec dflash2; bundled or --draft-model)
    std::uint32_t proposal_rows = 0; // rows of the bound proposal head (--lm-head-draft), else 0
    // LoadOptions::mtp_expert_pool: the MTP drafter's routed experts are pinned in host memory and its draft steps
    // route among those held by this many device slots (runtime/expert_offload/drafter_pool.h);
    // mtp_expert_bytes is one expert's gate/up and down rows (set by plan_load). 0: the bank is device-resident.
    std::uint32_t mtp_expert_slots = 0;
    std::uint64_t mtp_expert_bytes = 0;
    // The Vision tower (--vision): Qwen3.5's tower except its output width, which the merger's
    // bound fc2 gives (design §19.3.2).
    std::optional<qwen3_5::VisionConfig> vision;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// LoadOptions::loop_adapter: its .json checked against `text` and the run recorded in text.loop (LoopConfig), the
// state slots of the later passes appended (gdn_layers, attention_layers, LoopConfig::state_index). Called by
// parse_config; refuses an adapter for another model or a form Infernix does not implement.
void apply_loop_config(TextConfig& text, const LoadOptions& options);

// The DFlash2 drafter of `directory`, checked against the target's text config: a companion artifact (a directory
// without text whose dflash2 component records the target identity it was converted for, tools/convert/qwen4_exp.py)
// or the artifact itself, whose dflash2 component targets its own text.
[[nodiscard]] DFlash2Config parse_dflash2_config(const artifact::Directory& directory, const TextConfig& target);

// Throws ArtifactError when a drafter's tap cannot read its target layers (a mixer-input tap needs a next layer
// without the PLE injection).
void check_dflash2_taps(const DFlash2Config& drafter, const TextConfig& target);

// Whether `companion` is a DFlash2 drafter for `target`'s text (parse_dflash2_config accepts it); false for any
// other artifact or a malformed one.
[[nodiscard]] bool dflash2_companion_fits(const artifact::Directory& companion, const artifact::Directory& target) noexcept;

} // namespace infernix::models::qwen4_exp
