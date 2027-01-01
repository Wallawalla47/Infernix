#pragma once

// Qwen4 (Qwen3.8-Flash-Next) instance configuration as recorded by the converter
// (tools/convert/qwen4.py). The mathematics is fixed by this implementation; the config only
// supplies dimensions and the n-gram hash and table geometry
// (docs/maintainer/qwen3_8-flash-next-design.md §2, §12).

#include "core/weight.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include "models/qwen4/frontend/ngram_hash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::qwen4 {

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
    // A GGUF import (tools/convert/qwen4_gguf.py): the output projection reads its value heads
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
    // The W4A4 banks' decode and verification calls run on 16-bit activations (W4A16 over the stored multipliers,
    // design §16.2.1) while prompt calls keep W4A4: banks that are W4A4 by their checkpoint (a4_native) run with
    // their default activations, never on the lossless route; opt-in (INFERNIX_TMP_A16_DECODE) until measured.
    bool a16_decode = false;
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
    bool operator==(const NgramTableConfig&) const = default;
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

// A recurrent-depth loop adapter over the hyper-connection stack (--loop-adapter, loop.h, docs/looped-qwen.md): the
// core layers [core_begin, core_end) run `passes` times; each later pass enters through the workspace entry from the
// anchor (the stack before the core) and the previous pass's output, and the core layers that have a cross-pass
// mixer (mixers[layer - core_begin]) take it before the layer, reading the previous pass's output. With passes > 1 the
// text configuration's layers are the visits: visit v runs stored layer visits[v].layer with its own KV or Gated
// DeltaNet state.
struct LoopVisit {
    std::uint32_t layer = 0; // the stored layer the visit runs
    std::uint32_t pass  = 0; // its pass over the core (0 outside the core)
};

struct LoopConfig {
    std::uint32_t stored_layers = 0;
    std::uint32_t core_begin    = 0;
    std::uint32_t core_end      = 0;
    std::uint32_t coda_end      = 0;
    std::uint32_t entry_rank    = 0;
    std::uint32_t mixer_rank    = 0;
    std::vector<bool> mixers; // [core layers]: the core layer has a cross-pass mixer
    // The author's tensor layout: loopedqwen-next's version 1 (Looped Qwen4-35B-A3B: [S, H] vectors, norm gains 1 + w)
    // or alesha-pro's version 3 (flat [S H] vectors, gains as stored).
    bool version1 = false;
    // The entry's s_hat scaled to the anchor's RMS (rms_match) rather than multiplied by it (mul_ref_rms), and every
    // low-rank delta RMS-matched to the value it updates (delta_rms_match).
    bool entry_rms_match = false;
    bool delta_rms_match = false;
    // Rows of the per-pass gate tables (max_passes - 1), and the pass count the adapter trained up to.
    std::uint32_t gate_slots     = 0;
    std::uint32_t trained_passes = 0;
    std::uint32_t max_passes     = 0;
    std::uint32_t passes         = 1; // --loop-passes
    // --loop-prompt-split: a prompt call runs the core once (pass 0) and gives each later pass's visits that pass's state
    // (attention K/V, Gated DeltaNet states); decode and verification calls run every pass.
    bool prompt_split = false;
    // The rank of the core's and coda's low-rank updates of the layers' projections (Flash-Next's adapters); 0 when the
    // adapter has none (or stores them all zero, as Looped Qwen4-35B-A3B's).
    std::uint32_t lowrank_rank = 0;
    std::vector<LoopVisit> visits;

    [[nodiscard]] bool looping() const noexcept { return passes > 1; }
    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_begin; }
    [[nodiscard]] bool has_mixer(std::uint32_t layer) const noexcept {
        return layer >= core_begin && layer < core_end && mixers[layer - core_begin];
    }
    // The gate-table rows pass p (1 .. passes - 1) reads: the reference's p - 1 and passes - 1 - p, clamped to the
    // slots and the trained passes as loop_math.clamp_pass_slot clamps them.
    [[nodiscard]] std::uint32_t pass_slot(std::uint32_t pass) const noexcept { return slot(pass - 1); }
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass) const noexcept { return slot(passes - 1 - pass); }
    // The visit that leaves stored layer `layer`'s output in the residual: the last pass's for a core layer.
    [[nodiscard]] std::uint32_t visit_of(std::uint32_t layer) const noexcept {
        return layer < core_begin ? layer : layer + (passes - 1) * core_layers();
    }

private:
    [[nodiscard]] std::uint32_t slot(std::uint32_t index) const noexcept {
        return std::min(index, std::min(gate_slots - 1, trained_passes - 2));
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
    std::uint32_t attention_layers = 0;
    std::uint32_t gdn_layers       = 0;
    AttentionConfig attention;
    RopeConfig rope;
    GdnConfig gdn;
    MoeConfig moe;
    HyperConnectionConfig hc;
    QsaConfig qsa;
    PleConfig ple;
    // Weights imported from a GGUF (tools/convert/qwen4_gguf.py; the converter writes the gdn_a and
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
    // expert_pool_layers: the cache's pools, one per distinct stride, each its layer count
    // (runtime::expert_offload::frame_pool_layers), set by the loader.
    std::uint64_t expert_frame_stride = 0;
    std::uint64_t expert_frame_bytes  = 0;
    std::vector<std::uint32_t> expert_pool_layers;
    // What the fast-path selection and --a8-activations' routes read of the weights (program/fast_paths.h),
    // set by the loader from their stored formats, so a start decides before it reads them and Engine::plan
    // as it does: the GDN q/k/v/z projection's format (one dense kernel family serves every layer; a BF16
    // one packed at load runs the BF16 kernels' arithmetic), the routed experts' gate/up plane format
    // (ExpertBankPlanes::gate_up_format), and how many dense projections are GGUF blocks (each layer's mixer
    // input and output and its shared expert's gate/up and down).
    QType dense_format             = QType::BF16;
    QType expert_format            = QType::NVFP4_MUL;
    std::uint32_t ggml_projections = 0;
    // Set by the load plan with --loop-adapter: num_hidden_layers and the per-layer vectors above (layer_types,
    // compact_layer_indices) are then its visits once it loops, the artifact's own layers its stored layers.
    std::optional<LoopConfig> loop;
    // Set by the load plan with --lora: the adapter's largest rank padded to four (LoraBinding::max_rank), whose U the
    // Forward's workspace holds (Forward::workspace_bytes: the fast routes pad it to 16); 0 without an adapter.
    std::uint32_t lora_rank = 0;
    // With it, whether some layer's routed experts take gate or up terms, and down terms: the MoE call's workspace then holds the terms, and h.
    // `expert_lora_shared`: also a shared expert bank's own, whose entries follow the routed ones.
    bool expert_lora_gate_up = false, expert_lora_down = false, expert_lora_shared = false;

    [[nodiscard]] bool loops() const noexcept { return loop && loop->looping(); }
    [[nodiscard]] std::uint32_t stored_layers() const noexcept {
        return loops() ? loop->stored_layers : num_hidden_layers;
    }
    // The stored layer visit v runs (identity without a looping adapter).
    [[nodiscard]] std::uint32_t stored_layer(std::uint32_t visit) const noexcept {
        return loops() ? loop->visits[visit].layer : visit;
    }
    // The visit whose output is stored layer `layer`'s (identity without a looping adapter).
    [[nodiscard]] std::uint32_t visit_of(std::uint32_t layer) const noexcept {
        return loops() ? loop->visit_of(layer) : layer;
    }

    // The positions a context may use: the native ones times the YaRN factor, at most 1,048,576.
    [[nodiscard]] std::uint32_t context_ceiling() const noexcept {
        return static_cast<std::uint32_t>(
            std::min(double(max_position_embeddings) * double(rope.yarn_factor), 1048576.0));
    }

    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hc.streams * hidden_size; }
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

    // Rows a feature column holds past its taps: none for DFlash2; a DSpine2 drafter's round geometry
    // (dspine2_round_config) adds the final hidden and the index queries.
    std::uint32_t extra_feature_rows = 0;

    // The feature width: the target hidden width per tapped layer, then the extra rows.
    [[nodiscard]] std::uint32_t feature_width(std::uint32_t hidden) const noexcept {
        return hidden * static_cast<std::uint32_t>(target_layer_ids.size()) + extra_feature_rows;
    }
};

// Tencent's DSpine2 drafter (docs/maintainer/dspine2.md), from a companion artifact (--spec dspine --draft-model): its
// mathematics is fixed (tools/convert/dspine2.py refuses any other form); the hidden width, vocabulary, token
// embedding and head are the target's. Only Qwen4-35B-A3B's geometry runs it (40 layers, QSA layers 3, 7, ..., 39,
// GDN layers 34 and 38, 4 index heads of 128, budget 2,048 in blocks of 4).
struct DSpine2Config {
    float rms_norm_eps = 1e-6F;
    // The pass-1 candidates the tail rescores (ops::dspine2_topk: 64 or 128); the checkpoint's own is 1,024. 128 leave
    // the one-row proposal's time level (1,221 us against 1,220, 2026-12-20).
    std::uint32_t candidates = 128;
    // The context ring's positions a lane. A proposal reads the last three committed positions; the ring keeps 64 so
    // that a prefill group or join of up to 64 columns (whose features the call region holds whole) runs as one call.
    static constexpr std::uint32_t kRing = 64;
};

// The Program's DFlash2 round geometry of a DSpine2 drafter: a block of 7 drafts, causal, a ring of kRing positions of
// feature columns (one layer, one head, two halves of ops::kDSpine2FeatureRows), tapping the mixer inputs of layers
// 20, 24, 28, 32, 34, 36 and 38.
[[nodiscard]] DFlash2Config dspine2_round_config(const DSpine2Config& drafter);

struct Config {
    TextConfig text;
    bool mtp = false;                // the MTP drafter is bound (--spec mtp)
    std::optional<DFlash2Config> dflash2; // the DFlash2 drafter is bound (--spec dflash2; bundled or --draft-model)
    std::optional<DSpine2Config> dspine2; // the DSpine2 drafter is bound (--spec dspine --draft-model)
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

// Resolve before planning or reusing a Model. A dense8 default applies to ordinary and reproducible
// starts, but lossless always computes the artifact's own weights.
[[nodiscard]] DenseWeights resolve_dense_weights(const artifact::Directory& directory, DenseWeights requested, bool lossless);
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// The DFlash2 drafter of `directory`, checked against the target's text config: a companion artifact (a directory
// without text whose dflash2 component records the target identity it was converted for, tools/convert/qwen4.py)
// or the artifact itself, whose dflash2 component targets its own text.
[[nodiscard]] DFlash2Config parse_dflash2_config(const artifact::Directory& directory, const TextConfig& target);

// The DSpine2 drafter of a companion artifact (tools/convert/dspine2.py), checked against the target's text config.
[[nodiscard]] DSpine2Config parse_dspine2_config(const artifact::Directory& directory, const TextConfig& target);

// Throws ArtifactError when a drafter's tap cannot read its target layers (a mixer-input tap needs a next layer
// without the PLE injection).
void check_dflash2_taps(const DFlash2Config& drafter, const TextConfig& target);

// Whether the fused DFlash2 Ops take a drafter of this shape (context_kv_materialize: five or six local layers, eps 1e-6; the
// selector's 16 candidates; convolutions of kernel 2 in groups of 16).
[[nodiscard]] bool dflash2_geometry_supported(const DFlash2Config& drafter) noexcept;

// Whether `companion` is a DFlash2 drafter for `target`'s text (parse_dflash2_config accepts it); false for any
// other artifact or a malformed one.
[[nodiscard]] bool dflash2_companion_fits(const artifact::Directory& companion, const artifact::Directory& target) noexcept;

} // namespace infernix::models::qwen4
