#pragma once

// Native execution parameters of a loaded Qwen4 model: one Weight per fused projection (the
// converter packs every projection group that shares an input into one parent), BF16 vectors for
// norms and convolutions, and each MoE layer's expert source.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/dflash2/backbone.h"
#include "models/qwen4/execution/dspine2_operands.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/ablate/parameters.h"
#include "models/qwen4/model.h"
#include "infernix/ops/certified_head.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/ops/lora.h"
#include "infernix/ops/loop.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/weight_input.h"

#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace infernix::models::qwen4::execution {

// One projection: a native Weight, or (a GGUF import) the GGUF block segments of its rows in
// order, run by ops::ggml_linear (then `weight` names the first segment's format and holds no data).
struct LinearParameters {
    Weight weight;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    std::vector<ops::GgmlSegment> ggml;
    const std::int32_t* input_perm = nullptr; // device: the input's block permutation (GDN output)
    std::int32_t perm_block        = 0;
    [[nodiscard]] bool is_ggml() const noexcept { return !ggml.empty(); }
};

struct HyperConnectionParameters {
    Tensor norm;           // BF16 [S*H]
    LinearParameters down; // [rank (+ S), S*H]: down rows, then the injection rows when combining
    LinearParameters up;   // [S*H, rank]
    bool combine = false;
    // The injection rows [S, S*H] as their own projection, where they cannot run as rows of down (another format
    // or parent: a GGUF import's plain inject beside its Q8_0 down); down then holds the rank rows only.
    std::optional<LinearParameters> inject;
};

// A --lora site on the fast routes (every route but --lossless; LoraSiteLayout): the stacked BF16 A of the modules that
// read one input, which one ops::lora_shrink applies; U's rows are the modules', `rank` each, in the site's order.
struct LoraSite {
    ops::LoraShrinkWeight a;
    std::int32_t rank = 0; // the site's padded rank (a multiple of 16)
};

// One low-rank update of a projection's output (Forward::low_rank): down FP32 [K, R], up FP32 [R, N] (views of
// Parameters' loop or LoRA storage) and its gate (a loop core visit's pass rows of its tables and the scale; a loop
// coda visit's or a --lora module's scale alone).
struct LowRankUpdate {
    Tensor down, up;
    ops::LowRankGate gate;
    // A --lora module on the lossless route (TextConfig::lossless): A's three exact BF16 planes [R, 3 K]
    // (ops::lossless_lora_split3) in place of `down` (empty then), read by ops::lossless_lora_shrink; `up` holds B as
    // ever (FP32, each value exactly split).
    const void* down3 = nullptr;
    // A --lora module on the fast routes: its site (whose shrink computes U), its rows of U from u_offset, and B BF16
    // [rows rounded up to 16, the site's rank] (`down` and `up` empty then), whose first row is row parent_row of its
    // parent projection's B (LoraSiteLayout: a parent's B holds all of its rows). The adapted projection adds
    // gate.scale B U to its output in its epilogue (ops::LoraAddend over the parent), or ops::lora_term_add adds it to
    // the projection's rounded output where the route has no adapter instance (Forward::lora_terms).
    const LoraSite* site = nullptr;
    const void* b        = nullptr;
    std::int32_t rows = 0, u_offset = 0, parent_row = 0;
};

// The low-rank updates of one layer's projections by site: a loop visit's (LoopSite: a later pass's core visit or, with
// two or more passes, a coda visit) or a --lora adapter's stored layer's (Parameters::prepare_lora). Targets that share
// a down share its rank rows: `query` adds to the query parent's rows and `query_gate` to the gate parent's (q_proj's
// update), `index_query` and `index_key` to the QSA indexer's two parts (index_qk_proj's, --lora only). `router` adds
// to the experts' FP32 logits, `shared_score` to the shared expert's FP32 score (--lora only).
struct LowRankUpdates {
    std::optional<LowRankUpdate> gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    std::optional<LowRankUpdate> query, query_gate, key, value, index_query, index_key, output;
    std::optional<LowRankUpdate> router, shared_score, shared_gate, shared_up, shared_down;
    std::optional<LowRankUpdate> ple_key, ple_value;
    // Under --dynamic-lora beside --lora: the layer's updates of the --lora adapter alone; null: none.
    const LowRankUpdates* always = nullptr;

    [[nodiscard]] bool gdn_input() const noexcept { return gdn_qkv || gdn_z || gdn_a || gdn_b; }
    [[nodiscard]] bool attention_input() const noexcept {
        return query || query_gate || key || value || index_query || index_key;
    }
    [[nodiscard]] bool shared() const noexcept { return shared_gate || shared_up || shared_down; }
    [[nodiscard]] bool routing() const noexcept { return router || shared_score; }
};

struct AttentionParameters {
    // [q | gate | k | v | index q | index k, H] in one parent; or, when the converter stores the index
    // projections in another format (the FP8 dense projections of recipe C beside its BF16 indexer),
    // [q | gate | k | v, H] here and [index q | index k, H] in index_projection.
    LinearParameters projection;
    std::optional<LinearParameters> index_projection;
    // A Q8 copy of a BF16 `projection` (Parameters' parent_q8): prompt calls under LinearRoutes::Q8Int8 read it, and
    // decode and verification calls under ForwardFastPaths::qsa_parent_q8 (--a8-activations); every other call reads
    // `projection`.
    std::optional<LinearParameters> q8_projection;
    Tensor query_norm, key_norm, index_query_norm, index_key_norm;
    LinearParameters output;
    // --lora: the stored layer's updates of q_proj, k_proj, v_proj, index_qk_proj and o_proj (Parameters::lora_layers_);
    // null without an adapter there. Every call of the layer takes them (a loop's every visit of it).
    const LowRankUpdates* lora = nullptr;
};

struct GdnParameters {
    LinearParameters projection; // [q | k | v | z, H]
    LinearParameters control;    // [a | b, H]
    Tensor a_log, dt_bias;       // FP32 [value heads]
    Tensor convolution;          // BF16 [C, K]
    Tensor norm;                 // BF16 [value head dim]
    LinearParameters output;
    // --lora: the stored layer's updates of in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj; null without.
    const LowRankUpdates* lora = nullptr;
};

struct MoeParameters {
    Tensor router;                   // BF16 [H, E]: one expert row per column (FP32 logits)
    Tensor shared_score;             // BF16 [H, 1]: the shared-expert gate row
    LinearParameters shared_gate_up; // [2 * I_shared, H]: gate rows, then up rows
    LinearParameters shared_down;    // [H, I_shared]
    // Or (MoeConfig::shared_bank) the shared expert as one device-resident record of the routed bank's layout and
    // arithmetic, the routed call's last job; shared_gate_up and shared_down are then empty.
    const ExpertBank* shared_bank = nullptr;
    // A loop visit that updates a shared expert bank's layer (LoopAdapter::shared_split_layers): shared_bank is null,
    // shared_gate_up holds the gate rows alone and shared_up the up rows ([I_shared, H] each, dense nvfp4_rg16_v1
    // planes split from the record), shared_down the record's down matrix; each with its own multiplier.
    std::optional<LinearParameters> shared_up;
    const ExpertBank* bank = nullptr;
    const ops::offloaded_moe::ExpertScales* device_scales = nullptr; // [E], or [E + 1] with shared_bank
    // MoeConfig::a4_prompts: the W4A4 scalars a prompt call of the 16-bit bank reads (ExpertBank::prompt_scales,
    // laid out as device_scales); null otherwise.
    const ops::offloaded_moe::ExpertScales* prompt_scales = nullptr;
    // MoeConfig::a16_decode: the W4A16 scalars a decode or verification call of the W4A4 bank reads
    // (ExpertBank::decode_scales, laid out as device_scales); null otherwise.
    const ops::offloaded_moe::ExpertScales* decode_scales = nullptr;
    // The bank's W4A4 scalars (a W4A4 bank's, or its prompt calls') have equal gate and up input scales for every
    // expert (MoeExpertSource::a4_shared_input).
    bool a4_shared_input = false;
    // With it, every routed expert's gate input scale is one value (MoeExpertSource::a4_layer_input).
    bool a4_layer_input = false;
    // The lossless route's (TextConfig::lossless): each NVFP4 matrix's weight multiplier in alpha_* (an
    // A4 bank's alpha also folds in its input scale); [E], null without the route. The design reference
    // (TextConfig::design_reference) adds a W4A4 bank's input scales in input_*. [E + 1] with shared_bank.
    const ops::offloaded_moe::ExpertScales* lossless_scales = nullptr;
    ops::offloaded_moe::LosslessExpertDesign lossless_design = ops::offloaded_moe::LosslessExpertDesign::kNone;
    // --lora: the stored layer's updates of the shared expert (gate_proj, up_proj, down_proj), its score
    // (shared_expert_gate) and the router; null without.
    const LowRankUpdates* lora = nullptr;
    // --lora: the routed experts' factors in device memory (none: not present()).
    ops::ExpertLoraFactors expert_lora{};
    ops::ExpertLoraFactors shared_bank_lora{}; // with shared_bank: its own
    ops::ExpertLoraFactors always_expert_lora{}, always_shared_bank_lora{}; // LowRankUpdates::always
};

struct PleParameters {
    LinearParameters projection; // [key (S*H) | value (H), embed]
    Tensor key_norm, query_norm, conv_norm; // BF16 [S*H]
    Tensor convolution;                     // BF16 [S*H, K]
    Tensor ngram_scale; // BF16 [1] (FP8 tables) or FP32 [1] (NVFP4); empty for IQ4_NL and BF16 tables
    const LowRankUpdates* lora = nullptr; // --lora on key_proj and value_proj; null without
};

// The MTP drafter (design §11.2).
struct MtpParameters {
    Tensor embedding_norm, hidden_norm; // BF16 [H], [S*H]
    LinearParameters embedding_projection, hidden_projection;
    HyperConnectionParameters attn_hc, mlp_hc, final_mixer;
    AttentionParameters attention;
    Tensor router, shared_score; // BF16, as MoeParameters
    LinearParameters shared_gate_up, shared_down;
    Weight experts_gate_up; // [E * 2I, H]: expert e's gate rows, then its up rows
    Weight experts_down;    // [E * H, I]
};

// The draft head: the text head, or the proposal head's rows and their token ids.
struct DraftHeadParameters {
    // The proposal head (q4/q8 [rows, H]); empty = the text head, or (token_ids bound) a DSpine2 drafter that lists
    // the proposal rows from their screen and scores them with the text head.
    std::optional<LinearParameters> rows;
    Tensor token_ids; // I32 [rows]
    // The rows' 2-bit screen (q2_g64_fp16 [rows, H]) when the artifact has one (--screen-heads) and the
    // proposal head can be screened: the drafts then come from ops::screened_head_top.
    std::optional<Weight> screen;
};

// --loop-adapter (docs/looped-qwen.md) over the hyper-connection stack: FP32 views of Parameters' loop storage, the
// gate rows of the visit's pass selected, the norm gains as the stack Ops read them (LoopAdapter::gain).
struct LoopStackEntryParameters {
    Tensor state_norm, anchor_norm, down, up; // [W], [W], [2W, R_e], [R_e, W]
    ops::LoopGateRow state_gate, mix_gate;
};

struct LoopStackMixerParameters {
    ops::LoopMixDown down; // norm [W], down [W, R_m]
    Tensor up;             // [R_m, W]
    ops::LoopGateRow kappa, gamma;
};

// The loop's steps around one visit (Forward::loop_before), in order, before the visit's layer:
// - `anchor` (pass 0's first core visit): the residual is kept as the anchor;
// - `entry` (a later pass's first core visit): the residual, the previous pass's output, is kept as `previous` and
//   replaced by the workspace entry of the anchor and it;
// - `mixer` (a later pass's core visit with a cross-pass mixer): the mixer in place on the residual, reading
//   `previous`.
struct LoopVisitParameters {
    bool anchor = false;
    std::optional<LoopStackEntryParameters> entry;
    std::optional<LoopStackMixerParameters> mixer;
    // The visit's own layer's low-rank updates (Forward::updates_), none on pass 0 and at one pass.
    std::optional<LowRankUpdates> updates;

    [[nodiscard]] bool acts() const noexcept { return anchor || entry || mixer; }
};

struct LoopParameters {
    ops::LoopStackForm form;
    std::vector<LoopVisitParameters> visits; // one per visit (TextConfig::loop)
};

struct BlockParameters {
    HyperConnectionParameters attn_hc, mlp_hc;
    std::variant<AttentionParameters, GdnParameters> mixer;
    MoeParameters moe;
    std::optional<PleParameters> ple;
};

class Parameters {
public:
    // hc_q8 (--a8-activations, LOSSY, opt-in): on a GGUF import, every block's and the final mixer's BF16
    // hyper-connection matrices are rewritten in their own bytes as Q8_G32_FP16 RowSplit
    // (ops::hyper_connection_repack_q8), so each mix reads half the weight bytes; the MTP drafter keeps its own.
    // Other artifacts keep theirs (the repack was measured faster on a GGUF import only). The Model's views of those matrices are not BF16
    // afterwards: only these Parameters may read them.
    // parent_q8 (--a8-activations or --expert-a4-activations, LOSSY, opt-in): on an artifact with Q8 dense
    // projections (Dense8), each attention block's BF16 parent projection also gets a Q8 copy (q8_g32.h) for prompt
    // calls on the 8-bit dense route (AttentionParameters::q8_projection), which --a8-activations' decode and
    // verification calls read too (qsa_parent_q8); --expert-a4-activations' decode keeps the BF16 matrix.
    explicit Parameters(const Model& model, bool hc_q8 = false, bool parent_q8 = false);
    ~Parameters();
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;

    const Model& model;
    HeadLora head_lora;           // --lora on the output head and the token embedding; nothing without
    EmbeddingLora embedding_lora;
    HeadLora always_head_lora;    // LowRankUpdates::always
    EmbeddingLora always_embedding_lora;
    Weight token_embedding; // BF16 (packed at load or not; or a GGUF import's IQ4_XS) rows in pinned host memory, read zero-copy
    Tensor output_head; // BF16 [H, V]: one vocabulary row per column (FP32 logits)
    // Recipe B's 8-bit head (q8_g32_fp16 [V, H], FP32 logits), a GGUF import's head (ggml blocks, FP32
    // logits from ops::ggml_linear) or a BF16 head packed at load (bf16_p12 [V, H], FP32 logits from
    // ops::projection_fp32); output_head is then empty.
    std::optional<LinearParameters> output_head_weight;
    // output_head's 2-bit screen (q2_g64_fp16 [V, H]) when bound or fitted at load: a DSpine2 drafter's, whose drafts the whole head verifies.
    std::optional<Weight> output_head_screen;
    // output_head_weight's 5-bit copy (LoadOptions::certified_head), which bounds every logit for ops::certified_head_logits; empty without one.
    ops::CertifiedHeadScreen certified_head;
    HyperConnectionParameters final_mixer;
    std::vector<BlockParameters> layers;
    std::optional<MtpParameters> mtp;
    std::optional<models::dflash2::Operands> dflash2; // the DFlash2 drafter of a companion artifact (--draft-model)
    std::optional<DSpine2Operands> dspine2;           // the DSpine2 drafter of a companion artifact (--spec dspine)
    DraftHeadParameters draft_head;
    std::optional<qwen3_5::execution::VisionParameters> vision; // --vision (shared tower types)
    std::uint32_t hc_q8_repacked = 0; // matrices the hc_q8 repack rewrote
    std::uint32_t parent_q8_copies = 0; // attention parents given a parent_q8 copy
    std::uint64_t parent_q8_bytes  = 0; // their device bytes
    // --ablate (docs/ablate.md): the direction's device copy and each layer's cuts; nullopt without a sidecar.
    std::optional<AblateParameters> ablate;
    // --loop-adapter with two or more passes: the loop's steps per visit (layers above then holds one entry per visit,
    // a copy of its stored layer's operands); nullopt otherwise.
    std::optional<LoopParameters> loop;

    // A lane's cut at `layer`: inactive without --ablate or where the sidecar leaves the lane uncut.
    [[nodiscard]] ops::DirectionCut ablate_cut(std::uint32_t layer, AblateParameters::Lane lane) const noexcept {
        return ablate ? ablate->cut(layer, lane) : ops::DirectionCut{};
    }
    // The device bytes beside the weights' arena the sidecar's direction takes (MemorySummary::adapter_bytes).
    [[nodiscard]] std::uint64_t ablate_bytes() const noexcept { return ablate ? ablate->direction.bytes : 0; }
    // The device bytes beside the weights' arena a --lora adapter's factors take (LoraBinding::device_bytes).
    [[nodiscard]] std::uint64_t lora_bytes() const noexcept { return lora_.storage.bytes + always_lora_.storage.bytes + merged_storage_.bytes; }
    // The device bytes Parameters allocated itself beside the weights' arena (the derived scalars, the parent copies, the
    // fitted head screen, the sidecar's direction, the loop's and the adapter's operands): what the start checks landed
    // in device memory after the weights' own check (RX-1223). A lower bound: a buffer it does not name is not counted.
    [[nodiscard]] std::uint64_t derived_device_bytes() const noexcept {
        return scales_.bytes + prompt_scales_.bytes + decode_scales_.bytes + lossless_scales_.bytes +
               gdn_value_perm_.bytes + parent_q8_.bytes + head_screen_.bytes + certified_head_.bytes + loop_storage_.bytes +
               loop_shared_.bytes + lora_bytes() + dspine2_tables_.bytes + ablate_bytes();
    }

private:
    // The DSpine2 drafter's tables of the target's head and embedding (DSpine2Operands::head_rows ..).
    void derive_dspine2_tables();
    DeviceBuffer dspine2_tables_;
    // --lora: the hyper-connection matrices with the adapter merged in and the router rows it replaces, which the layers then read in place of the weights' own.
    void merge_lora_matrices();
    DeviceBuffer merged_storage_;
    // Device copy of every layer's ExpertScales, [layers][E], and the lossless route's.
    DeviceBuffer scales_;
    DeviceBuffer prompt_scales_; // MoeConfig::a4_prompts: the W4A4 prompt calls' scalars, laid out as scales_
    DeviceBuffer decode_scales_; // MoeConfig::a16_decode: the W4A16 decode calls' scalars, laid out as scales_
    DeviceBuffer lossless_scales_;
    // A GGUF import's GDN output permutation: input block j of the output projection is value head
    // gdn_value_perm_[j] (ggml's tiled order).
    DeviceBuffer gdn_value_perm_;
    DeviceBuffer parent_q8_; // the parent_q8 copies' codes and scales, one allocation (kParentQ8Alignment)
    DeviceBuffer head_screen_; // the LM head's screen fitted at load (fits_head_screen; LoadPlan::fitted_head_screen_bytes)
    DeviceBuffer certified_head_; // certified_head's bytes (LoadPlan::certified_head_bytes)
    DeviceBuffer loop_storage_; // the loop adapter's FP32 entry, mixer and low-rank operands
    DeviceBuffer loop_shared_;  // LoopAdapter::shared_split_layers' gate and up planes
    // --lora: the adapter's factors (LoraBinding::device_bytes' layout: the sites' BF16 factors, or the lossless route's
    // planes and FP32 B), the fast routes' sites, and each stored layer's updates, which the layers' mixer and MoE
    // parameters point to (their `lora`, and its `always`). Sized once (the pointers stay valid).
    struct LoraSet {
        DeviceBuffer storage;
        std::vector<LoraSite> sites;
        std::vector<LowRankUpdates> layers;
    } lora_, always_lora_; // Model::lora, Model::always_lora

    void prepare_lora(const LoraBinding& binding, LoraSet& set, bool always);
    void prepare_loop();
};

} // namespace infernix::models::qwen4::execution
