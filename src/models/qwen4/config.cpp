#include "models/qwen4/config.h"

#include "artifact/schema.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dspine2.h"
#include "infernix/ops/speculative_round.h"
#include "core/temporary_switches.h"
#include "models/qwen3_5/vision_config.h"
#include "models/registry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen4 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

std::uint64_t wide(const Json& config, const char* name) {
    return artifact::require_u64(config.at(name), name, true);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                    "text RoPE");
    RopeConfig out;
    out.theta            = positive_float(value, "rope_theta");
    const float factor   = positive_float(value, "partial_rotary_factor");
    out.rotary_dim       = static_cast<std::uint32_t>(double(head_dim) * factor);
    if (factor > 1 || !out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive, even and within the head");
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("MRoPE requires three sections");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) { throw ArtifactError("MRoPE sections differ from the rotary width"); }
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint8_t axis = pair % 3 == 1 && pair < 3ULL * out.mrope_section[1]   ? 1
                                  : pair % 3 == 2 && pair < 3ULL * out.mrope_section[2] ? 2
                                                                                        : 0;
        out.pair_axes.push_back(axis);
        ++counts[axis];
    }
    if (counts != out.mrope_section) {
        throw ArtifactError("MRoPE sections exceed interleaved axis ranges");
    }
    return out;
}

NgramTableConfig ngram_table(const Json& value, std::uint64_t hash_rows, std::uint32_t head_width) {
    require_members(value,
                    {"format", "rows", "row_bytes", "rows_per_block", "block_bytes",
                     "header_bytes", "blocks", "file_bytes", "volume_id"},
                    {}, "n-gram table");
    NgramTableConfig out;
    if (value.at("format") == "fp8_e4m3fn") {
        out.format = NgramRowFormat::Fp8E4m3;
    } else if (value.at("format") == "iq4_nl") {
        // A GGUF table's rows verbatim: IQ4_NL blocks of 32 (fp16 scale and 16 nibble bytes).
        out.format = NgramRowFormat::Iq4Nl;
        if (head_width % 32) { throw ArtifactError("an IQ4_NL n-gram row must be whole 32-element blocks"); }
        head_width = head_width / 32 * 18;
    } else if (value.at("format") == "q8_0") {
        // A GGUF's or a .basalt pack's Q8_0 rows verbatim: blocks of 32 (an fp16 scale and 32 int8 codes).
        out.format = NgramRowFormat::Q8_0;
        if (head_width % 32) { throw ArtifactError("a Q8_0 n-gram row must be whole 32-element blocks"); }
        head_width = head_width / 32 * 34;
    } else if (value.at("format") == "bf16_p12") {
        if (head_width % 2 || head_width > 255) {
            throw ArtifactError("a BF16 P12 n-gram row needs an even width up to 254");
        }
        out.format = NgramRowFormat::Bf16P12;
        head_width += head_width / 2 + 16;
    } else if (value.at("format") == "bf16") {
        // The unquantized table's BF16 words (an exact conversion bound to a BF16 volume).
        out.format = NgramRowFormat::Bf16;
        head_width = 2 * head_width;
    } else if (value.at("format") == "nvfp4") {
        // NVIDIA FP4-Local's rows verbatim: W / 2 E2M1 code bytes, then W / 16 E4M3FN block scales.
        out.format = NgramRowFormat::Nvfp4;
        if (head_width % 16) { throw ArtifactError("an NVFP4 n-gram row must be whole 16-element blocks"); }
        head_width = head_width / 2 + head_width / 16;
    } else {
        throw ArtifactError("n-gram table must hold FP8 E4M3FN, IQ4_NL, BF16, BF16 P12, NVFP4 or Q8_0 rows");
    }
    out.rows           = wide(value, "rows");
    out.row_bytes      = dimension(value, "row_bytes");
    out.rows_per_block = dimension(value, "rows_per_block");
    out.block_bytes    = dimension(value, "block_bytes");
    out.header_bytes   = dimension(value, "header_bytes");
    out.blocks         = wide(value, "blocks");
    out.file_bytes     = wide(value, "file_bytes");
    if (out.rows != hash_rows) {
        throw ArtifactError("n-gram table rows differ from the hash domain");
    }
    if (out.row_bytes != head_width || out.block_bytes != 4096 || out.header_bytes != 4096 ||
        out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block ||
        out.file_bytes != std::uint64_t(out.header_bytes) + out.blocks * out.block_bytes) {
        throw ArtifactError("n-gram table geometry is inconsistent");
    }
    const auto id = value.at("volume_id");
    if (!id.is_string() || id.get<std::string>().size() != 32) {
        throw ArtifactError("n-gram volume_id must be 32 hex digits");
    }
    const std::string hex = id.get<std::string>();
    const auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
        if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
        throw ArtifactError("n-gram volume_id must be 32 hex digits");
    };
    for (std::size_t i = 0; i < 16; ++i) {
        out.volume_id[i] = static_cast<std::uint8_t>(nibble(hex[2 * i]) * 16 + nibble(hex[2 * i + 1]));
    }
    return out;
}

bool dense8_default(const Json& value) {
    if (!value.contains("dense_weights_default")) { return false; }
    if (value.at("model_type") != "qwen4_moe_text" || value.at("dense_weights_default") != "dense8") {
        throw ArtifactError("dense_weights_default requires Qwen4-35B-A3B and the value dense8");
    }
    return true;
}

TextConfig text(const Json& value) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
         "num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
         "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
         "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type", "num_experts",
         "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
         "norm_topk_prob", "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_kv_heads",
         "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "ple_layer_ids",
         "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram",
         "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "seed",
         "split_ngram_parts", "eos_token_id", "ngram_table"},
        {"gdn_output_order", "gdn_a", "expert_a4_activations", "dense_weights_default"}, "text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    if (resolve_architecture(artifact::require_id(names[0], "architecture"),
                             artifact::require_id(value.at("model_type"), "model_type")) !=
        Architecture::Qwen4) {
        throw ArtifactError("text component is not Qwen4");
    }
    (void)dense8_default(value);
    if (value.at("tie_word_embeddings") != false || value.at("norm_topk_prob") != true) {
        throw ArtifactError("Qwen4 requires untied embeddings and normalized top-k weights");
    }
    TextConfig out;
    out.architecture_name       = names[0].get<std::string>();
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    out.eos_token_id            = static_cast<std::int32_t>(integer(value.at("eos_token_id"), "eos", false));
    if (static_cast<std::uint32_t>(out.eos_token_id) >= out.vocab_size) {
        throw ArtifactError("eos_token_id exceeds the vocabulary");
    }
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::Attention);
            out.compact_layer_indices.push_back(out.attention_layers++);
        } else if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::Gdn);
            out.compact_layer_indices.push_back(out.gdn_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
    }
    out.attention = {dimension(value, "num_attention_heads"), dimension(value, "num_key_value_heads"),
                     dimension(value, "head_dim")};
    if (out.attention.heads % out.attention.kv_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    out.rope = rope(value.at("rope_parameters"), out.attention.head_dim);
    out.gdn  = {dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
                dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
                dimension(value, "linear_conv_kernel_dim")};
    if (out.gdn.value_heads % out.gdn.key_heads) {
        throw ArtifactError("GDN value heads must be divisible by key heads");
    }
    const auto& gate = value.at("output_gate_type");
    if (gate == "sigmoid") {
        out.gdn.output_gate = GateActivation::Sigmoid;
    } else if (gate == "silu") {
        out.gdn.output_gate = GateActivation::Silu;
    } else {
        throw ArtifactError("output_gate_type must be sigmoid or silu");
    }
    // A GGUF import: the output projection's columns in ggml's tiled value-head order, and the
    // decay as A = -exp(A_log) itself (tools/convert/qwen4_gguf.py).
    if (value.contains("gdn_output_order")) {
        if (value.at("gdn_output_order") != "ggml_tiled") { throw ArtifactError("gdn_output_order must be ggml_tiled"); }
        out.gdn.output_ggml_tiled = true;
    }
    if (value.contains("gdn_a")) {
        if (value.at("gdn_a") != "direct") { throw ArtifactError("gdn_a must be direct"); }
        out.gdn.a_direct = true;
    }
    if (out.gdn.a_direct != out.gdn.output_ggml_tiled) {
        throw ArtifactError("gdn_a and gdn_output_order describe one GGUF import and come together");
    }
    out.ggml_weights = out.gdn.a_direct;
    out.moe = {dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
               dimension(value, "moe_intermediate_size"),
               dimension(value, "shared_expert_intermediate_size")};
    if (out.moe.top_k > out.moe.experts) { throw ArtifactError("selected experts exceed expert count"); }
    if (value.contains("expert_a4_activations")) {
        if (value.at("expert_a4_activations") != "optional") {
            throw ArtifactError("expert_a4_activations must be optional");
        }
        out.moe.a4_optional = true;
    }
    out.hc = {dimension(value, "hc_count"), dimension(value, "hc_lowrank")};
    if (out.hc.streams < 2) { throw ArtifactError("hc_count must exceed one"); }
    out.qsa = {dimension(value, "indexer_n_heads"), dimension(value, "indexer_head_dim"),
               dimension(value, "indexer_budget"), dimension(value, "indexer_compress_ratio")};
    if (dimension(value, "indexer_kv_heads") != 1 || out.qsa.budget % out.qsa.compress_ratio ||
        out.rope.rotary_dim > out.qsa.index_head_dim) {
        throw ArtifactError("invalid QSA indexer geometry");
    }
    const auto& ple = value.at("ple_layer_ids");
    if (!ple.is_array() || ple.size() != 1) {
        throw ArtifactError("Qwen4 implements exactly one PLE layer");
    }
    const auto ple_layer = integer(ple[0], "PLE layer id");
    if (ple_layer > out.num_hidden_layers || out.layer_types[ple_layer - 1] != MixerKind::Gdn) {
        throw ArtifactError("the PLE layer must be a linear-attention layer");
    }
    out.ple.layer         = ple_layer - 1;
    out.ple.embed_dim     = dimension(value, "ple_embed_dim");
    out.ple.conv_kernel   = dimension(value, "ple_conv_kernel_size");
    out.ple.split_parts   = dimension(value, "split_ngram_parts");
    out.ple.ngram         = NgramConfig{
                .vocab_size                         = out.vocab_size,
                .eos_token_id                       = out.eos_token_id,
                .ngram_size                         = dimension(value, "ngram_size"),
                .heads_per_ngram                    = dimension(value, "heads_per_ngram"),
                .ngram_vocab_size_base              = wide(value, "ngram_vocab_size_base"),
                .make_ngram_vocab_size_divisible_by = wide(value, "make_ngram_vocab_size_divisible_by"),
                .seed = artifact::require_u64(value.at("seed"), "seed", false)};
    out.ple.conv_dilation = out.ple.ngram.ngram_size;
    if (out.ple.ngram.ngram_size < 2 || out.ple.embed_dim % out.ple.heads()) {
        throw ArtifactError("invalid PLE n-gram geometry");
    }
    const NgramHash hash(out.ple.ngram, 0);
    out.ple.table = ngram_table(value.at("ngram_table"), hash.table_rows(), out.ple.head_width());
    return out;
}

} // namespace

DenseWeights resolve_dense_weights(const artifact::Directory& directory, DenseWeights requested, bool lossless) {
    const auto& value = directory.component("text").config;
    const bool dense8 = dense8_default(value);
    if (requested == DenseWeights::Automatic) {
        if (!dense8) { return requested; }
        return lossless ? DenseWeights::Exact : DenseWeights::Dense8;
    }
    if (value.at("model_type") != "qwen4_moe_text") {
        throw std::invalid_argument("--weights requires Mistral 5 or Qwen4-35B-A3B");
    }
    if (requested != DenseWeights::Dense8 && requested != DenseWeights::Exact) {
        throw std::invalid_argument("Qwen4 --weights takes dense8 or exact (as stored), mixed8 is for Mistral 5");
    }
    if (lossless && requested == DenseWeights::Dense8) {
        throw std::invalid_argument("the lossless route computes the artifact's own weights: leave --weights dense8 out");
    }
    return requested;
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.speculative != SpeculativeBackend::None && !options.mtp() && !options.dflash2() &&
            !options.dspine()) {
            throw ArtifactError("Qwen4 speculative decoding uses its MTP drafter (--spec mtp), a DFlash2 "
                                "drafter (--spec dflash2: the artifact's own, or --draft-model FILE) or a DSpine2 "
                                "drafter (--spec dspine --draft-model FILE)");
        }
        if (options.dspine() && options.draft_model.empty() && options.purpose == EnginePurpose::Generation) {
            throw ArtifactError("--spec dspine needs the DSpine2 drafter artifact: name it with --draft-model FILE");
        }
        if (options.dflash2() && options.draft_model.empty() && options.purpose == EnginePurpose::Generation &&
            !directory.components.contains("dflash2")) {
            throw ArtifactError("--spec dflash2 needs a DFlash2 drafter: this artifact bundles none, so name its "
                                "companion artifact (--draft-model FILE)");
        }
        if (!options.dflash2() && !options.dspine() && !options.draft_model.empty()) {
            throw ArtifactError("--draft-model is the DFlash2 or DSpine2 drafter: it needs --spec dflash2 or dspine");
        }
        if (!std::isfinite(options.rope_yarn_factor) || options.rope_yarn_factor < 1.0F ||
            options.rope_yarn_factor > 4.0F) {
            throw ArtifactError("rope_yarn_factor must be finite and in [1,4]");
        }
        Config out;
        out.text = text(directory.component("text").config);
        out.text.rope.yarn_factor = options.rope_yarn_factor;
        // A weight-only export stores its banks without activation scales (bind_moe checks every
        // layer); banks whose 4-bit activations are optional run them only when asked.
        const bool scales = directory.bindings.contains("text/layers/0/moe/expert_input_scales");
        if (out.text.moe.a4_optional && !scales) {
            throw ArtifactError("optional 4-bit expert activations need the banks' activation scales");
        }
        if (options.expert_a4_activations && !out.text.moe.a4_optional) {
            throw ArtifactError("--expert-a4-activations needs an artifact whose routed experts offer 4-bit "
                                "activations as an option (nvidia/Qwen3.8-Flash-Next-FP4-Local)");
        }
        // The W4A4 expert routes exist at both of the family's expert geometries (Qwen3.8-Flash-Next's 2,560 x 640 and
        // Qwen4-35B-A3B's 2,048 x 512, qwen4_35b_a3b-design.md §9.4; the expert bank refuses any other). The design
        // reference's A4 inputs (--lossless --reference) are qualified at Flash-Next's only.
        const bool flash_next_experts = out.text.hidden_size == 2560 && out.text.moe.intermediate == 640;
        if (options.expert_a4_activations && options.reference && !flash_next_experts) {
            throw ArtifactError("--reference with --expert-a4-activations: the design reference's A4 expert inputs are "
                                "built for Qwen3.8-Flash-Next's 2,560 x 640 experts only");
        }
        out.text.lossless         = options.lossless;
        out.text.design_reference = options.lossless && options.reference;
        // Packed BF16 KV stores bf16's values exactly: the design reference reads it as bf16 (no codec).
        out.text.design_kv = out.text.design_reference && options.reference_kv != KvCacheStorage::Bf16Packed
                                 ? options.reference_kv
                                 : KvCacheStorage::BFloat16;
        // Banks that are W4A4 by their checkpoint (scales, not optional) run 16-bit activations only when asked
        // (--a16-activations, or --a8-activations, whose 8-bit route runs on the 16-bit banks). Optional 4-bit
        // activations at Qwen4-35B-A3B's experts are a prompt arithmetic (MoeConfig::a4_prompts): decode and
        // verification keep the 16-bit banks. The lossless route keeps its own correctly rounded expert kernels.
        out.text.moe.a4_native   = scales && !out.text.moe.a4_optional;
        out.text.moe.a4_prompts  = options.expert_a4_activations && !flash_next_experts && !options.lossless;
        out.text.moe.a16_experts = out.text.moe.a4_optional ? !options.expert_a4_activations || !flash_next_experts
                                                            : !scales || options.expert_a16_activations;
        // W4A4 banks by their checkpoint may run their decode and verification calls on 16-bit activations
        // (MoeConfig::a16_decode); prompts keep the checkpoint's 4-bit activations. The lossless route (and its design
        // reference) keeps the banks' declared arithmetic in every call. TEMPORARY (candidates DP-02,
        // INFERNIX_TMP_A16_DECODE): opt-in until it is measured at least as fast as 4-bit decode; the default is the
        // owner's call (it changes the output).
        out.text.moe.a16_decode = out.text.moe.a4_native && !out.text.moe.a16_experts && !options.lossless &&
                                  temporary_switches::flag("INFERNIX_TMP_A16_DECODE");
        if (options.rope_yarn_factor > 1.0F && out.text.rope.theta <= 1.0F) {
            throw ArtifactError("YaRN needs a RoPE theta above 1");
        }
        if (options.vision) {
            if (!directory.components.contains("vision")) { throw ArtifactError("the artifact has no vision component"); }
            constexpr std::string_view types[] = {"qwen4_exp_vision", "qwen4_moe_vision"};
            out.vision = qwen3_5::parse_vision_config(directory.component("vision").config, types);
            if (out.vision->hidden_size / out.vision->num_heads != 72) {
                throw ArtifactError("the Vision tower must have 72-wide heads");
            }
            // Image tokens rotate by three axes: the text RoPE must be interleaved M-RoPE.
            for (std::size_t pair = 0; pair < out.text.rope.pair_axes.size(); ++pair) {
                if (out.text.rope.pair_axes[pair] != pair % 3) {
                    throw ArtifactError("Qwen4 vision needs interleaved M-RoPE (pair i on axis i % 3)");
                }
            }
        }
        if (options.purpose == EnginePurpose::Generation && (options.mtp() || options.dflash2() || options.dspine())) {
            if (options.mtp() && !directory.components.contains("mtp")) {
                throw ArtifactError("the artifact has no MTP component");
            }
            out.mtp = options.mtp();
            // The drafter pool's slots (LoadOptions::mtp_expert_pool), measured best per bank kind (2026-10-27, MTP
            // decode with three drafts, ABBA): GGUF imports 128 (IQ3_S +4.0 %; 256 +1.1 %), NVFP4 banks 256 (Dense8
            // +1.9 %; 128 -0.5 %). At least top_k + 2 (a swap holds a slot out of the route, two at a time at most).
            const std::uint32_t experts = out.text.moe.experts;
            const std::uint32_t slots   = out.text.ggml_weights ? 128U : 256U;
            // Resident experts leave the drafter's in VRAM too: the resident mode has no pool.
            if (out.mtp && options.mtp_expert_pool && !options.resident_experts && slots < experts) {
                out.mtp_expert_slots = std::min(experts - 1, std::max(slots, out.text.moe.top_k + 2U));
            }
            if (options.proposal_head == ProposalHead::Optimized) {
                const auto& proposal = directory.component("text").proposal;
                if (!proposal || !proposal->indexed || proposal->rows == 0 ||
                    proposal->rows > out.text.vocab_size) {
                    throw ArtifactError("--lm-head-draft needs an artifact converted with --proposal");
                }
                out.proposal_rows = static_cast<std::uint32_t>(proposal->rows);
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen4 config: ") + error.what());
    }
}

void check_dflash2_taps(const DFlash2Config& drafter, const TextConfig& target) {
    // A mixer-input tap reads the next layer's mixer input: there must be one, and it must not take the PLE injection
    // (which the stream-mean form never sees).
    if (drafter.tap != DFlash2Tap::MixerInput) { return; }
    for (const std::uint32_t layer : drafter.target_layer_ids) {
        if (layer + 1 >= target.num_hidden_layers || layer + 1 == target.ple.layer) {
            throw ArtifactError("a mixer-input tap needs a next layer without the PLE injection (layer " +
                                std::to_string(layer) + ")");
        }
    }
}

DFlash2Config parse_dflash2_config(const artifact::Directory& directory, const TextConfig& target) {
    // A companion records the target it was converted for; a bundled drafter's target is the artifact's own text.
    const bool companion = directory.companion;
    try {
        if (companion ? directory.components.size() != 1 || !directory.components.contains("dflash2")
                      : !directory.components.contains("dflash2") || !directory.components.contains("text")) {
            throw ArtifactError(companion ? "the draft model must be a DFlash2 companion artifact (one dflash2 component, "
                                            "no text)"
                                          : "the artifact bundles no DFlash2 drafter (--draft-model FILE names one)");
        }
        const Json& value = directory.component("dflash2").config;
        if (companion) {
            require_members(value,
                            {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                             "num_key_value_heads", "head_dim", "num_hidden_layers", "max_position_embeddings",
                             "rms_norm_eps", "rope_parameters", "layer_types", "sliding_window", "dflash_config",
                             "target_config"},
                            {"causal", "feature_tap"}, "DFlash2 config");
        } else {
            require_members(value,
                            {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                             "num_key_value_heads", "head_dim", "num_hidden_layers", "max_position_embeddings",
                             "rms_norm_eps", "rope_parameters", "layer_types", "sliding_window", "dflash_config"},
                            {"causal", "feature_tap"}, "DFlash2 config");
        }
        const auto& names = value.at("architectures");
        if (!names.is_array() || names.size() != 1 || names[0] != "DFlash2DraftModel" || value.at("model_type") != "qwen3") {
            throw ArtifactError("the draft model is not a DFlash2DraftModel");
        }
        if (companion) {
            // The target it was converted for: this architecture and geometry.
            const Json& t = value.at("target_config");
            require_members(t, {"architectures", "hidden_size", "vocab_size", "num_hidden_layers"}, {}, "DFlash2 target");
            if (!t.at("architectures").is_array() || t.at("architectures").size() != 1 ||
                t.at("architectures")[0] != target.architecture_name || dimension(t, "hidden_size") != target.hidden_size ||
                dimension(t, "vocab_size") != target.vocab_size ||
                dimension(t, "num_hidden_layers") != target.num_hidden_layers) {
                throw ArtifactError("the DFlash2 drafter was converted for another target (" + t.dump() + ")");
            }
        }
        DFlash2Config out;
        if (value.contains("causal")) {
            if (!value.at("causal").is_boolean()) { throw ArtifactError("causal must be a boolean"); }
            out.causal = value.at("causal").get<bool>();
        }
        if (value.contains("feature_tap")) {
            const Json& tap = value.at("feature_tap");
            if (tap == "stream_mean") {
                out.tap = DFlash2Tap::StreamMean;
            } else if (tap == "mixer_input") {
                out.tap = DFlash2Tap::MixerInput;
            } else {
                throw ArtifactError("feature_tap must be \"stream_mean\" or \"mixer_input\"");
            }
        }
        out.layers                = dimension(value, "num_hidden_layers");
        out.attention.heads       = dimension(value, "num_attention_heads");
        out.attention.kv_heads    = dimension(value, "num_key_value_heads");
        out.attention.head_dim    = dimension(value, "head_dim");
        out.intermediate          = dimension(value, "intermediate_size");
        out.window                = dimension(value, "sliding_window");
        out.rms_norm_eps          = positive_float(value, "rms_norm_eps");
        require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "DFlash2 RoPE");
        out.rope_theta = positive_float(value.at("rope_parameters"), "rope_theta");
        if (out.attention.heads % out.attention.kv_heads || out.attention.head_dim % 2) {
            throw ArtifactError("invalid DFlash2 attention geometry");
        }
        const auto& layers = value.at("layer_types");
        if (!layers.is_array() || layers.size() != out.layers) { throw ArtifactError("DFlash2 layer_types length mismatch"); }
        for (const auto& layer : layers) {
            if (layer != "sliding_attention") {
                throw ArtifactError("the Qwen4 DFlash2 drafter has sliding-window layers only");
            }
        }
        const Json& d = value.at("dflash_config");
        require_members(d,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size", "selector_rank",
                         "selector_top_k"},
                        {}, "DFlash2 dflash_config");
        const auto& taps = d.at("target_layer_ids");
        if (!taps.is_array() || taps.empty()) { throw ArtifactError("target_layer_ids must be nonempty"); }
        for (const auto& tap : taps) {
            const auto layer = integer(tap, "target layer", false);
            if (layer >= target.num_hidden_layers ||
                (!out.target_layer_ids.empty() && layer <= out.target_layer_ids.back())) {
                throw ArtifactError("target_layer_ids must be ascending target layers");
            }
            out.target_layer_ids.push_back(layer);
        }
        out.mask_token_id  = integer(d.at("mask_token_id"), "mask token", false);
        out.conv_kernel    = dimension(d, "conv_kernel_size");
        out.conv_group     = dimension(d, "conv_group_size");
        out.selector_rank  = dimension(d, "selector_rank");
        out.selector_top_k = dimension(d, "selector_top_k");
        if (out.mask_token_id >= target.vocab_size) { throw ArtifactError("the mask token exceeds the embedding rows"); }
        if (target.hidden_size % out.conv_group) {
            throw ArtifactError("the DFlash2 conv group does not divide the hidden width");
        }
        check_dflash2_taps(out, target);
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string(companion ? "DFlash2 companion config: " : "DFlash2 config: ") + error.what());
    }
}

DSpine2Config parse_dspine2_config(const artifact::Directory& directory, const TextConfig& target) {
    try {
        // A standalone artifact (no text, no component target): it binds every parameter it reads and reads the
        // target's token embedding and head itself.
        if (directory.components.size() != 1 || !directory.components.contains("dspine2")) {
            throw ArtifactError("the draft model must be a DSpine2 drafter artifact (one dspine2 component, no text; "
                                "tools.convert --components dspine2)");
        }
        const Json& value = directory.component("dspine2").config;
        require_members(value,
                        {"architectures", "hidden_size", "vocab_size", "num_hidden_layers", "intermediate_size",
                         "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps", "rope_theta",
                         "dspine2_config"},
                        {}, "DSpine2 config");
        const auto& names = value.at("architectures");
        if (!names.is_array() || names.size() != 1 || names[0] != "Qwen4DSpine2DraftModel") {
            throw ArtifactError("the draft model is not a Qwen4DSpine2DraftModel");
        }
        // The converter checked the drafter's own mathematics (tools/convert/dspine2.py); the engine implements that
        // form only, at these widths.
        if (dimension(value, "hidden_size") != 2048 || dimension(value, "vocab_size") != target.vocab_size ||
            dimension(value, "num_hidden_layers") != 5 || dimension(value, "intermediate_size") != 6144 ||
            dimension(value, "num_attention_heads") != 16 || dimension(value, "num_key_value_heads") != 2 ||
            dimension(value, "head_dim") != 256) {
            throw ArtifactError("the DSpine2 drafter's geometry is not Qwen4-35B-A3B DSpine2's");
        }
        // The target the drafter reads: Qwen4-35B-A3B's text geometry (its hidden width, its 40 layers with
        // attention at 3, 7, ..., 39 and Gated DeltaNet elsewhere, its QSA K/V and indexer, its GDN states).
        bool layers = target.num_hidden_layers == 40 && target.layer_types.size() == 40;
        for (std::uint32_t l = 0; layers && l < 40; ++l) {
            layers = target.layer_types[l] == (l % 4 == 3 ? MixerKind::Attention : MixerKind::Gdn);
        }
        if (target.hidden_size != 2048 || !layers || target.attention.heads != 16 || target.attention.kv_heads != 2 ||
            target.attention.head_dim != 256 || target.qsa.index_heads != 4 || target.qsa.index_head_dim != 128 ||
            target.qsa.budget != 2048 || target.qsa.compress_ratio != 4 || target.gdn.key_heads != 16 ||
            target.gdn.value_heads != 32 || target.gdn.key_head_dim != 128 || target.gdn.value_head_dim != 128 ||
            target.gdn.output_ggml_tiled || target.gdn.a_direct) {
            throw ArtifactError("the DSpine2 drafter reads Qwen4-35B-A3B's layers: this target's geometry differs");
        }
        const Json& d = value.at("dspine2_config");
        if (!d.is_object() || d.value("version", 0) != 2 || d.value("k_sel", 0) != 2048 || d.value("w_loc", 0) != 512) {
            throw ArtifactError("dspine2_config must be version 2 with k_sel 2048 and w_loc 512");
        }
        DSpine2Config out;
        out.rms_norm_eps = positive_float(value, "rms_norm_eps");
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("DSpine2 drafter config: ") + error.what());
    }
}

DFlash2Config dspine2_round_config(const DSpine2Config& drafter) {
    DFlash2Config out;
    out.layers             = 1;
    out.attention.heads    = 1;
    out.attention.kv_heads = 1;
    out.attention.head_dim = static_cast<std::uint32_t>(ops::kDSpine2FeatureRows / 2);
    out.window             = DSpine2Config::kRing;
    out.rms_norm_eps       = drafter.rms_norm_eps;
    out.causal             = true;
    out.tap                = DFlash2Tap::MixerInput;
    // The mixer inputs of layers 20, 24, 28, 32, 34, 36 and 38 (each tap names the layer before).
    out.target_layer_ids   = {19, 23, 27, 31, 33, 35, 37};
    out.extra_feature_rows = static_cast<std::uint32_t>(ops::kDSpine2FeatureRows - 7 * ops::kDSpine2Hidden);
    out.selector_top_k     = static_cast<std::uint32_t>(ops::kDSpine2Candidates);
    return out;
}

bool dflash2_geometry_supported(const DFlash2Config& drafter) noexcept {
    return ops::context_kv_materialize_layer_count(drafter.layers) && drafter.rms_norm_eps == 1e-6F &&
           drafter.selector_top_k == static_cast<std::uint32_t>(ops::kSparseSpeculativeCandidates) && drafter.conv_kernel == 2 &&
           drafter.conv_group == 16;
}

bool dflash2_companion_fits(const artifact::Directory& companion, const artifact::Directory& target) noexcept {
    try {
        if (!companion.companion || !target.components.contains("text")) { return false; }
        // By its shape too: --spec auto took one the kernels do not run, and the start failed (IC-D326).
        return dflash2_geometry_supported(parse_dflash2_config(companion, text(target.component("text").config)));
    } catch (...) {
        return false;
    }
}

} // namespace infernix::models::qwen4
