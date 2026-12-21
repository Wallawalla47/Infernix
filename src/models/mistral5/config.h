#pragma once

// Mistral 5 Nano's text configuration (MistralLarge5ForCausalLM, model family mistral_large5;
// docs/maintainer/mistral5_nano-design.md §3, §5.1): the text component's config is the checkpoint's params.json
// verbatim ({"architectures": [...], "model_type": "mistral_large5", "params": {...}}, tools/convert/mistral5.py
// text_config). The mathematics is fixed by this implementation; the config supplies its sizes and the layer pattern,
// and every other choice params.json declares must be the implemented one (the converter's validate_params, the same
// list): a checkpoint of other mathematics is refused.
//
// The hybrid_layer_pattern names a mixer at each block's position (M: a gated delta product mixer, *: a sparse MQA
// mixer) followed by at most one FFN (E: the shortcut MoE, whose tensors sit at the mixer's position; -: a dense FFN at
// its own position). Kernel geometries (the registered MXFP8 shapes, kMistral5Shape's experts) are checked where the
// weights are planned, not here.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace infernix::models::mistral5 {

enum class Mixer : std::uint8_t { Gdp, SparseMqa };
enum class Ffn : std::uint8_t { None, Moe, Dense };

struct Block {
    std::uint32_t index    = 0; // 0 .. blocks - 1
    std::uint32_t position = 0; // the mixer's pattern position (its tensors: layers.{position})
    Mixer mixer            = Mixer::Gdp;
    Ffn ffn                = Ffn::None;
    std::uint32_t ffn_position = 0; // the FFN's tensors: the mixer's position for the MoE, its own for a dense FFN
};

// The blocks of a hybrid_layer_pattern in order; throws std::invalid_argument for another alphabet, an FFN without a
// mixer or two FFNs after one mixer.
[[nodiscard]] std::vector<Block> pattern_blocks(std::string_view pattern);

struct GdpConfig {
    std::uint32_t qk_heads       = 0;
    std::uint32_t v_heads        = 0;
    std::uint32_t qk_head_dim    = 0;
    std::uint32_t v_head_dim     = 0;
    std::uint32_t conv_kernel    = 0;
    std::uint32_t householder    = 0; // Householder factors a step (the delta product's order)
};

struct SparseMqaConfig {
    std::uint32_t heads       = 0;
    std::uint32_t head_dim    = 0;
    std::uint32_t topk        = 0; // keys each query attends
    std::uint32_t index_heads = 0;
    std::uint32_t index_head_dim = 0;
    float index_norm_eps      = 0;
};

struct MoeConfig {
    std::uint32_t experts      = 0;
    std::uint32_t top_k        = 0;
    std::uint32_t latent       = 0; // the experts' latent width (their hidden)
    std::uint32_t intermediate = 0; // a routed or shared expert's intermediate
    float routed_scale         = 0;
};

struct TextConfig {
    std::uint32_t hidden                  = 0; // dim
    std::uint32_t vocab_size              = 0;
    std::uint32_t pattern_positions       = 0; // n_layers: the pattern's length
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t dense_intermediate      = 0; // hidden_dim
    float norm_eps                        = 0;
    float relu2_clamp                     = 0; // squared_relu_tanh_clamp_scale
    std::uint32_t residual_streams        = 0; // wide_residual.num_residuals
    float max_forget                      = 0; // wide_residual.retention.max_forget
    GdpConfig gdp;
    SparseMqaConfig mqa;
    MoeConfig moe;
    std::vector<Block> blocks;
    std::uint32_t mtp_depth = 0; // mtp.depth: the drafting chain's steps per round

    [[nodiscard]] std::uint32_t blocks_of(Mixer mixer) const noexcept;
    [[nodiscard]] std::uint32_t ffns_of(Ffn ffn) const noexcept;
};

// The text component's config; throws std::invalid_argument naming the first field whose value is not the
// implemented mathematics or not a usable size.
[[nodiscard]] TextConfig parse_text_config(const nlohmann::json& config);

// The MTP drafter (component "mtp", {"architectures": ["MistralLarge5MTP"]}): one shortcut-MoE block whose mathematics
// params.json's "mtp" declares (the text config checks its choices); its sparse MQA's indexer sizes, and whether its
// keys are stored as FP8 (the checkpoint's MTP keeps them 16-bit).
struct MtpConfig {
    std::uint32_t depth          = 0; // drafting steps a round
    std::uint32_t topk           = 0;
    std::uint32_t index_heads    = 0;
    std::uint32_t index_head_dim = 0;
    float index_norm_eps         = 0;
    bool fp8_kv_cache            = false;
};

[[nodiscard]] MtpConfig parse_mtp_config(const nlohmann::json& mtp_component, const nlohmann::json& text_config);

// The Pixtral tower (component "vision", {"model_type": "pixtral", "vision_encoder": {...}}; design §9.10): its sizes
// and image tokens; the projector's choices (patch merge 2 x 2, pre-projector norm, no adapter bias, GELU-tanh, three
// channels) are checked as the converter's validate_vision does.
struct VisionConfig {
    std::uint32_t hidden          = 0;
    std::uint32_t intermediate    = 0;
    std::uint32_t layers          = 0;
    std::uint32_t heads           = 0;
    std::uint32_t patch           = 0;
    std::uint32_t image_size      = 0;
    std::uint32_t max_image_size  = 0;
    std::uint32_t merge           = 0;
    std::uint32_t channels        = 0;
    float rope_theta              = 0;
    std::int32_t image_token       = 0;
    std::int32_t image_break_token = 0;
    std::int32_t image_end_token   = 0;

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden / heads; }
    [[nodiscard]] std::uint32_t patch_width() const noexcept { return channels * patch * patch; }
};

[[nodiscard]] VisionConfig parse_vision_config(const nlohmann::json& vision_component);

} // namespace infernix::models::mistral5
