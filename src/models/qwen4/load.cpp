#include "models/lora_pair.h"
#include "models/q8_weights.h"
#include "models/qwen4/load.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/ggml_format.h"
#include "artifact/views.h"
#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/q8_g32.h"
#include "infernix/ops/screened_head.h"
#include "models/qwen3_5/load/vision_overlay.h"
#include "models/qwen4/execution/dspine2_operands.h"
#include "models/registry.h"
#include "runtime/expert_offload/memory_plan.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace infernix::models::qwen4 {
namespace {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

ops::LinearPolicy linear_policy(artifact::ActivationPolicy policy) {
    switch (policy) {
    case artifact::ActivationPolicy::A16Only:
        return ops::LinearPolicy::A16Only;
    case artifact::ActivationPolicy::AllowA8:
        return ops::LinearPolicy::AllowA8;
    case artifact::ActivationPolicy::AllowA4:
        return ops::LinearPolicy::AllowA4;
    }
    throw ArtifactError("unknown activation policy");
}

struct PendingWeight {
    artifact::ParameterReference reference;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

// Logical demands of the selected model; each parameter is declared exactly once.
class Bindings {
public:
    // first_id: the WeightId of this binder's first parameter (a companion artifact's follow the main
    // artifact's).
    explicit Bindings(artifact::Binder& binder, std::size_t first_id = 0) : binder_(binder), first_id_(first_id) {}

    WeightId parameter(std::string name, Shape shape, std::string_view input = {},
                       std::optional<QType> exact_format = {},
                       Residency residency                = Residency::Device) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, std::move(shape), residency, exact_format);
        if (!input.empty()) {
            const auto& use = binder_.use(name, input);
            if (!use.activation_policy) {
                throw ArtifactError(name + "@" + std::string(input) + ": missing activation policy");
            }
            if (!use.auxiliaries.empty()) {
                throw ArtifactError(name + ": Qwen4 weights carry no Use auxiliaries");
            }
            pending.policy = linear_policy(*use.activation_policy);
        }
        const WeightId id{first_id_ + weights.size()};
        ids_.emplace(std::move(name), id);
        weights.push_back(std::move(pending));
        return id;
    }

    WeightId direct(std::string name, Shape shape, QType format = QType::BF16, Residency residency = Residency::Device) {
        return parameter(std::move(name), std::move(shape), {}, format, residency);
    }

    // A norm weight read in FP32 by its Ops: BF16, or FP32 where the artifact stores it so (NVIDIA
    // FP4-Local's trained hyper-connection and PLE norms).
    WeightId norm(std::string name, Shape shape) {
        const auto& bindings = binder_.reader().directory().bindings;
        const auto found     = bindings.find(name);
        const bool fp32      = found != bindings.end() && !found->second.parts.empty() &&
                          binder_.reader().geometry(found->second.parts.front().object).format == QType::FP32;
        return direct(std::move(name), std::move(shape), fp32 ? QType::FP32 : QType::BF16);
    }

    [[nodiscard]] bool stored(std::string_view name) const {
        return binder_.reader().directory().bindings.contains(name);
    }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::size_t first_id_ = 0;
    std::map<std::string, WeightId, std::less<>> ids_;
};

HyperConnectionWeights bind_hc(Bindings& b, const TextConfig& c, const std::string& prefix,
                               bool combine) {
    const std::uint64_t width = c.residual_width(), rank = c.hc.rank;
    HyperConnectionWeights out;
    out.norm = b.norm(prefix + "norm", {width});
    out.down = b.parameter(prefix + "down", {rank, width}, prefix + "input");
    out.up   = b.parameter(prefix + "up", {width, rank}, prefix + "mix_activation");
    if (combine) {
        out.inject = b.parameter(prefix + "inject", {c.hc.streams, width}, prefix + "input");
    }
    return out;
}

AttentionWeights bind_attention(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, q = c.attention.query_width(),
                        k = c.attention.key_width();
    const std::uint64_t iq = std::uint64_t(c.qsa.index_heads) * c.qsa.index_head_dim;
    const std::string input = prefix + "mixer_input", p = prefix + "attention/";
    AttentionWeights out;
    out.query            = b.parameter(p + "query", {q, h}, input);
    out.gate             = b.parameter(p + "gate", {q, h}, input);
    out.key              = b.parameter(p + "key", {k, h}, input);
    out.value            = b.parameter(p + "value", {k, h}, input);
    out.index_query      = b.parameter(p + "index_query", {iq, h}, input);
    out.index_key        = b.parameter(p + "index_key", {c.qsa.index_head_dim, h}, input);
    out.query_norm       = b.direct(p + "query_norm", {c.attention.head_dim});
    out.key_norm         = b.direct(p + "key_norm", {c.attention.head_dim});
    out.index_query_norm = b.direct(p + "index_query_norm", {c.qsa.index_head_dim});
    out.index_key_norm   = b.direct(p + "index_key_norm", {c.qsa.index_head_dim});
    out.output           = b.parameter(p + "output", {h, q}, p + "gated_output");
    return out;
}

GdnWeights bind_gdn(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, kw = c.gdn.key_width(), vw = c.gdn.value_width(),
                        nv = c.gdn.value_heads;
    const std::string input = prefix + "mixer_input", p = prefix + "gdn/";
    GdnWeights out;
    out.query        = b.parameter(p + "query", {kw, h}, input);
    out.key          = b.parameter(p + "key", {kw, h}, input);
    out.value        = b.parameter(p + "value", {vw, h}, input);
    out.z            = b.parameter(p + "z", {vw, h}, input);
    out.a_projection = b.parameter(p + "a_projection", {nv, h}, input);
    out.b_projection = b.parameter(p + "b_projection", {nv, h}, input);
    // A GGUF import stores A = -exp(A_log) itself (gdn_a: direct); a_log then holds A.
    out.a_log        = b.direct(p + (c.gdn.a_direct ? "a" : "a_log"), {nv}, QType::FP32);
    out.dt_bias      = b.direct(p + "dt_bias", {nv}, QType::FP32);
    out.convolution  = b.direct(p + "convolution", {c.gdn.conv_kernel, c.gdn.conv_channels()});
    out.norm         = b.direct(p + "norm", {c.gdn.value_head_dim});
    out.output       = b.parameter(p + "output", {h, vw}, p + "gated_output");
    return out;
}

MoeWeights bind_moe(Bindings& b, const TextConfig& c, const std::string& prefix, Residency experts) {
    const std::uint64_t h = c.hidden_size, e = c.moe.experts, s = c.moe.shared_intermediate;
    const std::string input = prefix + "ffn_input", p = prefix + "moe/";
    MoeWeights out;
    out.router       = b.parameter(p + "router", {e, h}, input);
    out.shared_score = b.parameter(p + "shared_score", {1, h}, input);
    // NVIDIA's NVFP4-QAD stores its shared expert in the routed experts' NVFP4 words: a one-record bank in device
    // memory (the routed call's shared job); every other artifact's are dense projections.
    const bool shared_bank = b.stored(p + "shared_expert");
    if (shared_bank) {
        out.shared_expert = b.parameter(p + "shared_expert", {1, h, s}, input, QType::NVFP4_MUL);
    } else {
        out.shared_gate = b.parameter(p + "shared/gate", {s, h}, input);
        out.shared_up   = b.parameter(p + "shared/up", {s, h}, input);
        out.shared_down = b.parameter(p + "shared/down", {h, s}, p + "shared/product");
    }
    // NVFP4 banks (nvfp4_mul), block-FP8 banks or a GGUF import's ggml banks; plan_load checks the
    // layouts.
    out.experts      = b.parameter(p + "experts", {e, h, c.moe.intermediate}, input, std::nullopt, experts);
    if (shared_bank && b.weights.at(out.shared_expert.index).policy != b.weights.at(out.experts.index).policy) {
        throw ArtifactError(p + "shared_expert: the shared expert bank's Use must equal the routed bank's");
    }
    // parse_config chose the arithmetic. A W4A4 bank (§16.2) permits 4-bit activations and carries
    // its activation scales; an A16-only bank is W4A16 (design §16.2.1) and has none. A bank whose
    // 4-bit activations are optional permits them and carries its scales, which only W4A4 reads; so does a
    // W4A4 bank run with 16-bit activations (--a16-activations). 16-bit activations everywhere bind every Use
    // A16Only and leave stored scales unread. 16-bit banks whose prompt calls run W4A4 (MoeConfig::a4_prompts) bind
    // their scales as W4A4 banks do.
    const bool a4_permitted = b.weights.at(out.experts.index).policy != ops::LinearPolicy::A16Only;
    if (!c.moe.a16_experts || c.moe.a4_prompts) {
        if (!a4_permitted) { throw ArtifactError(p + "experts: 4-bit activations need a Use that permits them"); }
        out.input_scales = b.parameter(p + "expert_input_scales", {e, 3}, {}, QType::FP32, Residency::Values);
        if (shared_bank) {
            out.shared_input_scales =
                b.parameter(p + "shared_expert_input_scales", {1, 3}, {}, QType::FP32, Residency::Values);
        }
    } else if (c.moe.a4_optional || c.moe.a4_native) {
        if (!b.stored(p + "expert_input_scales")) {
            throw ArtifactError(p + "expert_input_scales: a bank that permits 4-bit activations needs its activation "
                                    "scales");
        }
    } else if (a4_permitted) {
        throw ArtifactError(p + "experts: a bank that permits 4-bit activations needs its activation scales");
    }
    return out;
}

PleWeights bind_ple(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, width = c.residual_width(), dim = c.ple.embed_dim;
    const std::string p = prefix + "ple/", input = prefix + "ple/embeddings";
    PleWeights out;
    out.key_projection   = b.parameter(p + "key_projection", {width, dim}, input);
    out.value_projection = b.parameter(p + "value_projection", {h, dim}, input);
    out.key_norm         = b.norm(p + "key_norm", {width});
    out.query_norm       = b.norm(p + "query_norm", {width});
    out.conv_norm        = b.norm(p + "conv_norm", {width});
    out.convolution      = b.direct(p + "convolution", {c.ple.conv_kernel, width});
    // An FP8 table's per-tensor scale (BF16) or an NVFP4 table's multiplier (FP32); IQ4_NL and BF16 rows
    // carry their own.
    if (c.ple.table.format == NgramRowFormat::Fp8E4m3) { out.ngram_scale = b.direct(p + "ngram_scale", {1}); }
    if (c.ple.table.format == NgramRowFormat::Nvfp4) {
        out.ngram_scale = b.direct(p + "ngram_scale", {1}, QType::FP32);
    }
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& c, Residency experts, Residency embedding) {
    TextWeights out;
    const std::uint64_t h = c.hidden_size, v = c.vocab_size;
    // BF16 rows, or a GGUF import's IQ4_XS rows (Parameters checks the format); pinned, or on the device for packing
    // (packable_embedding).
    out.token_embedding = b.parameter("text/token_embedding", {v, h}, {},
                                      c.ggml_weights ? std::nullopt : std::optional<QType>(QType::BF16), embedding);
    out.output_head = b.parameter("text/output_head", {v, h}, "text/final_hidden");
    out.final_mixer = bind_hc(b, c, "text/final_mixer/", false);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        BlockWeights block;
        if (i == c.ple.layer) { block.ple = bind_ple(b, c, prefix); }
        block.attn_hc = bind_hc(b, c, prefix + "attn_hc/", true);
        if (c.layer_types[i] == MixerKind::Attention) {
            block.mixer = bind_attention(b, c, prefix);
        } else {
            block.mixer = bind_gdn(b, c, prefix);
        }
        block.mlp_hc = bind_hc(b, c, prefix + "mlp_hc/", true);
        block.moe    = bind_moe(b, c, prefix, experts);
        out.layers.push_back(std::move(block));
    }
    return out;
}

// `experts`: the routed banks' residency (Device, or HostPinned behind the drafter pool, Config::mtp_expert_slots).
MtpWeights bind_mtp(Bindings& b, const TextConfig& c, Residency experts) {
    const std::uint64_t h = c.hidden_size, width = c.residual_width(), e = c.moe.experts,
                        ir = c.moe.intermediate, s = c.moe.shared_intermediate;
    MtpWeights out;
    out.embedding_norm       = b.direct("mtp/embedding_norm", {h});
    out.hidden_norm          = b.direct("mtp/hidden_norm", {width});
    out.embedding_projection = b.parameter("mtp/embedding_projection", {h, h}, "mtp/embedding_input");
    out.hidden_projection    = b.parameter("mtp/hidden_projection", {h, h}, "mtp/hidden_input");
    out.final_mixer          = bind_hc(b, c, "mtp/final_mixer/", false);
    const std::string prefix = "mtp/layers/0/";
    out.attn_hc   = bind_hc(b, c, prefix + "attn_hc/", true);
    out.attention = bind_attention(b, c, prefix);
    out.mlp_hc    = bind_hc(b, c, prefix + "mlp_hc/", true);
    const std::string p = prefix + "moe/", input = prefix + "ffn_input";
    out.router       = b.parameter(p + "router", {e, h}, input);
    out.shared_score = b.parameter(p + "shared_score", {1, h}, input);
    out.shared_gate  = b.parameter(p + "shared/gate", {s, h}, input);
    out.shared_up    = b.parameter(p + "shared/up", {s, h}, input);
    out.shared_down  = b.parameter(p + "shared/down", {h, s}, p + "shared/product");
    for (std::uint64_t i = 0; i < e; ++i) {
        const std::string ep = p + "experts/" + std::to_string(i) + "/";
        out.expert_gate_up.push_back(b.parameter(ep + "gate", {ir, h}, input, std::nullopt, experts));
        out.expert_gate_up.push_back(b.parameter(ep + "up", {ir, h}, input, std::nullopt, experts));
        out.expert_down.push_back(b.parameter(ep + "down", {h, ir}, ep + "product", std::nullopt, experts));
    }
    return out;
}

// The DFlash2 drafter, bundled or of a companion artifact (tools/convert/qwen3_5.py _Builder.draft names); the
// context K/V roles share the query block's K/V words.
DFlash2Weights bind_dflash2(Bindings& b, const DFlash2Config& d, const TextConfig& c) {
    const std::uint64_t h = c.hidden_size, q = d.attention.query_width(), k = d.attention.key_width(),
                        i = d.intermediate, rows = 2ULL * d.conv_kernel * (h / d.conv_group);
    DFlash2Weights out;
    out.feature_projection = b.parameter("dflash2/feature_projection", {h, d.feature_width(c.hidden_size)},
                                         "dflash2/target_features");
    out.context_norm       = b.direct("dflash2/context_norm", {h});
    out.final_norm         = b.direct("dflash2/final_norm", {h});
    for (std::uint32_t l = 0; l < d.layers; ++l) {
        const std::string p = "dflash2/layers/" + std::to_string(l) + "/", a = p + "attention/";
        DFlash2LayerWeights layer;
        layer.input_norm           = b.direct(p + "input_norm", {h});
        layer.post_attention_norm  = b.direct(p + "post_attention_norm", {h});
        layer.query                = b.parameter(a + "query", {q, h}, p + "query_projection_input");
        layer.key                  = b.parameter(a + "key", {k, h}, p + "query_projection_input");
        layer.value                = b.parameter(a + "value", {k, h}, p + "query_projection_input");
        layer.context_key          = b.parameter(a + "context_key", {k, h}, "dflash2/context_input");
        layer.context_value        = b.parameter(a + "context_value", {k, h}, "dflash2/context_input");
        layer.query_norm           = b.direct(a + "query_norm", {d.attention.head_dim});
        layer.key_norm             = b.direct(a + "key_norm", {d.attention.head_dim});
        layer.output               = b.parameter(a + "output", {h, q}, p + "attention_output");
        layer.gate                 = b.parameter(p + "mlp/gate", {i, h}, p + "mlp_input");
        layer.up                   = b.parameter(p + "mlp/up", {i, h}, p + "mlp_input");
        layer.down                 = b.parameter(p + "mlp/down", {h, i}, p + "mlp_product");
        layer.attention_base       = b.direct(p + "attention_conv/base_kernel", {2, d.conv_kernel, h});
        layer.attention_projection = b.parameter(p + "attention_conv/kernel_projection", {rows, h},
                                                 p + "attention_conv_input");
        layer.mlp_base             = b.direct(p + "mlp_conv/base_kernel", {2, d.conv_kernel, h});
        layer.mlp_projection       = b.parameter(p + "mlp_conv/kernel_projection", {rows, h}, p + "mlp_conv_input");
        out.layers.push_back(layer);
    }
    out.selector_hidden      = b.parameter("dflash2/candidate_selector/hidden_projection", {d.selector_rank, h},
                                           "dflash2/final_hidden");
    out.predecessor_codebook = b.direct("dflash2/candidate_selector/predecessor_codebook", {c.vocab_size, d.selector_rank});
    out.successor_codebook   = b.direct("dflash2/candidate_selector/successor_codebook", {c.vocab_size, d.selector_rank});
    return out;
}

// Tencent's DSpine2 drafter of a companion artifact (tools/convert/dspine2.py names; every projection reads its own
// input, `NAME_input`).
DSpine2Weights bind_dspine2(Bindings& b) {
    constexpr std::uint64_t h = 2048;
    const auto proj = [&](const std::string& name, artifact::Shape shape) {
        return b.parameter("dspine2/" + name, std::move(shape), "dspine2/" + name + "_input");
    };
    const auto bf16 = [&](const std::string& name, artifact::Shape shape) { return b.direct("dspine2/" + name, std::move(shape)); };
    const auto fp32 = [&](const std::string& name, artifact::Shape shape) {
        return b.direct("dspine2/" + name, std::move(shape), QType::FP32);
    };
    const auto i32 = [&](const std::string& name, artifact::Shape shape) {
        return b.direct("dspine2/" + name, std::move(shape), QType::INT32);
    };
    DSpine2Weights out;
    for (std::size_t t = 0; t < out.aux_norm.size(); ++t) { out.aux_norm[t] = bf16("aux/norm/" + std::to_string(t), {h}); }
    out.aux_down   = proj("aux/down", {512, 5 * h});
    out.aux_up     = proj("aux/up", {h, 512});
    out.mtp_enorm  = bf16("entry/mtp_enorm", {h});
    out.mtp_hnorm  = bf16("entry/mtp_hnorm", {h});
    out.mtp_eh     = proj("entry/mtp_eh", {h, 2 * h});
    out.slot_enorm = bf16("entry/slot_enorm", {h});
    out.slot_hnorm = bf16("entry/slot_hnorm", {h});
    out.slot_down  = proj("entry/slot_down", {6 * 512, 2 * h});
    for (std::size_t s = 0; s < out.slot_up.size(); ++s) { out.slot_up[s] = proj("entry/slot_up/" + std::to_string(s), {h, 512}); }
    out.slot_embed   = bf16("entry/slot_embed", {6, h});
    out.context_proj = proj("context/proj", {h, 6 * h});
    out.context_norm = bf16("context/norm", {h});
    out.fusion       = fp32("context/fusion", {5, 6});
    out.norm         = bf16("norm", {h});
    for (std::uint32_t i = 0; i < 5; ++i) {
        const std::string p = "layers/" + std::to_string(i) + "/";
        const bool gdn = i >= 2, wy = i >= 3;
        DSpine2LayerWeights l;
        l.input_norm  = bf16(p + "input_norm", {h});
        l.post_norm   = bf16(p + "post_norm", {h});
        l.ctx_inject  = proj(p + "ctx_inject", {h, h});
        l.attn_kernel = proj(p + "attn_conv/kernel", {512, h});
        l.attn_base   = bf16(p + "attn_conv/base", {2, 2, h});
        l.mlp_kernel  = proj(p + "mlp_conv/kernel", {512, h});
        l.mlp_base    = bf16(p + "mlp_conv/base", {2, 2, h});
        l.query       = proj(p + "query", {gdn ? 16 * 512 + h : 16 * 512, h});
        l.key_value   = proj(p + "key_value", {1024, h});
        l.q_norm      = bf16(p + "qsa/q_norm", {256});
        l.k_norm      = bf16(p + "qsa/k_norm", {256});
        l.q_scale     = bf16(p + "qsa/q_scale", {16, 256});
        l.sink        = fp32(p + "qsa/sink", {16});
        l.qsa_output  = proj(p + "qsa/output", {h, 16 * 256});
        l.adapt_down  = proj(p + "qsa/adapt_down", {256, h});
        l.adapt_up    = proj(p + "qsa/adapt_up", {h, 256});
        if (gdn) {
            // The in-block layers' 10,432 rows padded to 10,496 (tools/convert/dspine2.py).
            l.conv_input = proj(p + "conv_input", {wy ? 10496 : 2 * h + 128, h});
            l.conv_q     = bf16(p + "gdn/conv_q", {h, 4});
            if (wy) {
                l.conv_kv = bf16(p + "gdn/conv_kv", {3 * h, 4});
                l.a_log   = fp32(p + "gdn/a_log", {32});
                l.dt_bias = fp32(p + "gdn/dt_bias", {32});
            }
            l.gdn_norm     = bf16(p + "gdn/norm", {128});
            l.gdn_output   = proj(p + "gdn/output", {h, 2 * h});
            l.clsm_base    = fp32(p + "clsm/base_scale", {h});
            l.clsm_gate_up = proj(p + "clsm/gate_up", {h, 128});
            l.clsm_s_down  = fp32(p + "clsm/s_down", {128, 32});
            l.clsm_s_bias  = fp32(p + "clsm/s_down_bias", {128});
        }
        l.gate_up = proj(p + "mlp/gate_up", {2 * 6144, h});
        l.down    = proj(p + "mlp/down", {h, 6144});
        out.layers.push_back(l);
    }
    for (std::uint32_t hop = 0; hop < 4; ++hop) {
        const std::string p = "bridge/" + std::to_string(hop) + "/";
        DSpine2HopWeights w;
        w.read_norm      = bf16(p + "read_norm", {h});
        w.read_gate_down = proj(p + "read_gate_down", {768, h});
        w.read_up        = proj(p + "read_up", {h, 384});
        w.router         = proj(p + "router", {1024, h});
        w.emb_norm       = bf16(p + "emb_norm", {h});
        w.emb_proj       = proj(p + "emb_proj", {2560, h});
        w.state_norm     = bf16(p + "state_norm", {h});
        w.state_proj     = proj(p + "state_proj", {1536, h});
        w.write          = proj(p + "write", {h, 512});
        w.steer_out      = proj(p + "steer_out", {h, 1024});
        out.hops.push_back(w);
    }
    out.core_ids        = i32("bridge/core_ids", {8192});
    out.cluster_ids     = i32("bridge/cluster_ids", {1024, 256});
    out.cluster_novel   = i32("bridge/cluster_novel", {1024, 256});
    out.gate_biases     = fp32("bridge/gate_biases", {4, 512});
    out.rec_gate_biases = fp32("bridge/rec_gate_biases", {3, 512});
    out.raw_inv_temp    = fp32("bridge/raw_inv_temp", {4});
    out.write_scales    = fp32("bridge/write_scales", {4});
    out.innov_norm      = bf16("bridge/innov_norm", {h});
    out.spine_norm      = bf16("bridge/spine_norm", {512});
    out.innov_down      = proj("bridge/innov_down", {384, h + 512});
    out.innov_up        = proj("bridge/innov_up", {h, 384});
    out.tail_embed_norm = bf16("tail/embed_norm", {h});
    out.tail_lm_norm    = bf16("tail/lm_norm", {h});
    out.tail_h_norm     = bf16("tail/h_norm", {h});
    out.tail_pfx_norm   = bf16("tail/pfx_norm", {h});
    out.tail_gate_up    = proj("tail/gate_up", {2 * h, 3 * h});
    out.tail_down       = proj("tail/down", {h, h});
    out.tail_qkv        = proj("tail/qkv", {3 * h, h});
    out.tail_output     = proj("tail/output", {h, h});
    return out;
}

// Qwen3.5's tower binding (qwen3_5/load/vision.cpp) with the same parameter names; the merger's
// output width is the text hidden size.
VisionWeights bind_vision(Bindings& b, const qwen3_5::VisionConfig& config, const TextConfig& target,
                          Residency residency) {
    const std::uint64_t h = config.hidden_size, intermediate = config.intermediate_size;
    const auto use = [&](std::string name, Shape shape, std::string_view input) {
        return b.parameter(std::move(name), std::move(shape), input, {}, residency);
    };
    const auto bf16 = [&](std::string name, Shape shape) { return b.direct(std::move(name), std::move(shape), QType::BF16, residency); };
    VisionWeights out;
    out.patch_embedding      = use("vision/patch_embedding", {h, config.patch_width()}, "vision/patch_input");
    out.patch_embedding_bias = bf16("vision/patch_embedding_bias", {h});
    out.position_embedding   = bf16("vision/position_embedding", {config.num_position_embeddings, h});
    out.layers.reserve(config.depth);
    for (std::uint32_t i = 0; i < config.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.norm1       = {bf16(p + "norm1_weight", {h}), bf16(p + "norm1_bias", {h})};
        layer.norm2       = {bf16(p + "norm2_weight", {h}), bf16(p + "norm2_bias", {h})};
        layer.query       = use(p + "attention/query", {h, h}, p + "attention_input");
        layer.key         = use(p + "attention/key", {h, h}, p + "attention_input");
        layer.value       = use(p + "attention/value", {h, h}, p + "attention_input");
        layer.query_bias  = bf16(p + "attention/query_bias", {h});
        layer.key_bias    = bf16(p + "attention/key_bias", {h});
        layer.value_bias  = bf16(p + "attention/value_bias", {h});
        layer.output      = use(p + "attention/output", {h, h}, p + "attention_output");
        layer.output_bias = bf16(p + "attention/output_bias", {h});
        layer.fc1         = use(p + "mlp/fc1", {intermediate, h}, p + "mlp_input");
        layer.fc1_bias    = bf16(p + "mlp/fc1_bias", {intermediate});
        layer.fc2         = use(p + "mlp/fc2", {h, intermediate}, p + "mlp_activation");
        layer.fc2_bias    = bf16(p + "mlp/fc2_bias", {h});
        out.layers.push_back(layer);
    }
    const std::uint64_t merger = config.merger_width();
    out.merger_norm     = {bf16("vision/merger/norm_weight", {h}), bf16("vision/merger/norm_bias", {h})};
    out.merger_fc1      = use("vision/merger/fc1", {merger, merger}, "vision/merger/input");
    out.merger_fc1_bias = bf16("vision/merger/fc1_bias", {merger});
    out.merger_fc2      = use("vision/merger/fc2", {target.hidden_size, merger}, "vision/merger/activation");
    out.merger_fc2_bias = bf16("vision/merger/fc2_bias", {target.hidden_size});
    return out;
}

// The pinned groups the encode window streams (vision offload): prelude, each layer, the merger.
qwen3_5::VisionOverlayLayout vision_overlay_layout(const VisionWeights& vision, const std::vector<PendingWeight>& pending,
                                                   const artifact::MaterializationPlan& plan) {
    const auto handles = [&](std::initializer_list<WeightId> ids) {
        std::vector<artifact::ObjectHandle> out;
        for (const WeightId id : ids) {
            for (const auto& part : pending.at(id.index).reference.binding.parts) { out.push_back(part.object); }
        }
        return out;
    };
    std::vector<std::vector<artifact::ObjectHandle>> layers;
    for (const VisionBlockWeights& s : vision.layers) {
        layers.push_back(handles({s.norm1.weight, s.norm1.bias, s.norm2.weight, s.norm2.bias, s.query, s.key, s.value,
                                  s.query_bias, s.key_bias, s.value_bias, s.output, s.output_bias, s.fc1, s.fc1_bias,
                                  s.fc2, s.fc2_bias}));
    }
    return qwen3_5::make_vision_overlay_layout(
        plan, handles({vision.patch_embedding, vision.patch_embedding_bias, vision.position_embedding}), layers,
        handles({vision.merger_norm.weight, vision.merger_norm.bias, vision.merger_fc1, vision.merger_fc1_bias,
                 vision.merger_fc2, vision.merger_fc2_bias}));
}

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("text", "tokenizer.json");
    out.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.generation_config_json = resource("text", "generation_config.json");
    // An artifact's sampling presets, as Qwen3.5 binds them (a converter's --resource sampling.json=PATH).
    if (binder.has_resource("text", "sampling.json")) { out.sampling_json = resource("text", "sampling.json"); }
    if (config.vision) {
        out.preprocessor_config_json       = resource("vision", "preprocessor_config.json");
        out.video_preprocessor_config_json = resource("vision", "video_preprocessor_config.json");
    }
    // The shared frontend validates the token domain against the embedding rows and, with vision,
    // the preprocessors against the tower.
    qwen3_5::Config domain;
    domain.text.vocab_size = config.text.vocab_size;
    domain.vision          = config.vision;
    qwen3_5::parse_resources(out, domain);
    return out;
}

// Whether the token embedding is one BF16 [V, H] object load-time packing takes (LoadOptions::pack_bf16): it then
// loads to transient device memory, is packed there and lives packed in pinned host memory, gathered zero-copy as the
// BF16 rows were (ops::embedding reads bf16_p12 rows). A GGUF import's IQ4_XS rows stay as stored.
bool packable_embedding(const artifact::Reader& reader, const TextConfig& c) {
    const auto found = reader.directory().bindings.find("text/token_embedding");
    if (c.ggml_weights || found == reader.directory().bindings.end() || found->second.parts.size() != 1 ||
        !found->second.whole_object) {
        return false;
    }
    const auto& g = reader.geometry(found->second.parts.front().object);
    return g.format == QType::BF16 && g.layout == QuantLayout::Contiguous && g.shape.size() == 2 && g.shape[1] % 8 == 0 &&
           g.shape[0] <= std::numeric_limits<std::int32_t>::max() && g.shape[1] < 65536;
}

// The BF16 weights the forward reads only through Ops that take bf16_p12: the projections it runs through
// ops::linear (execution/forward.cpp project(), whose L2 warm reads bf16_p12 planes too) — each layer's attention or
// GDN input, control and output projections, the PLE key and value projections and the MTP layer's attention — and
// the text head, which ops::projection_fp32 reads (unless its 2-bit screen is bound: the screened head's exact rescore
// reads BF16 rows; a DSpine2 drafter gathers a packed head's rows by token into BF16) — and the hyper-connection
// mixers' down, inject and up matrices, which ops::hyper_connection_mix
// reads (with `mixers`: not on a GGUF import, whose matrices LoadOptions::hc_q8_repack repacks to Q8). An artifact
// object is packed (LoadOptions::pack_bf16) when every parameter on it is one of them and device-resident, and it is a
// BF16 [n, k] matrix its Ops take packed: a projection with tuned packed routes (ops::bf16_p12_linear_tuned), a head of
// a shape ops::bf16_p12_projection_fp32_supported takes, a mixer matrix ops::hyper_connection_bf16_p12_supported takes.
std::vector<artifact::ObjectHandle> packable_objects(const TextWeights& w, const std::vector<PendingWeight>& pending,
                                                     const artifact::Reader& reader, bool mixers) {
    std::vector<bool> linear(pending.size(), false), head(pending.size(), false), mixer(pending.size(), false);
    const auto mark = [&](std::initializer_list<WeightId> ids) {
        for (const WeightId id : ids) {
            if (id.valid()) { linear.at(id.index) = true; }
        }
    };
    const auto mark_mixer = [&](const HyperConnectionWeights& hc) {
        if (!mixers) { return; }
        for (const WeightId id : {hc.down, hc.up, hc.inject}) {
            if (id.valid()) { mixer.at(id.index) = true; }
        }
    };
    if (!w.output_head_screen.valid()) { head.at(w.output_head.index) = true; }
    mark_mixer(w.final_mixer);
    for (const BlockWeights& block : w.layers) {
        mark_mixer(block.attn_hc);
        mark_mixer(block.mlp_hc);
    }
    if (w.mtp) {
        mark_mixer(w.mtp->attn_hc);
        mark_mixer(w.mtp->mlp_hc);
        mark_mixer(w.mtp->final_mixer);
    }
    const auto attention = [&](const AttentionWeights& a) {
        mark({a.query, a.gate, a.key, a.value, a.index_query, a.index_key, a.output});
    };
    for (const BlockWeights& block : w.layers) {
        if (const auto* a = std::get_if<AttentionWeights>(&block.mixer)) { attention(*a); }
        if (const auto* g = std::get_if<GdnWeights>(&block.mixer)) {
            mark({g->query, g->key, g->value, g->z, g->a_projection, g->b_projection, g->output});
        }
        if (block.ple) { mark({block.ple->key_projection, block.ple->value_projection}); }
    }
    if (w.mtp) { attention(w.mtp->attention); }
    struct Readers {
        bool qualify = true, linear = false, head = false, mixer = false;
    };
    std::map<std::size_t, Readers> objects;
    for (std::size_t i = 0; i < pending.size(); ++i) {
        const bool qualifies = (linear[i] || head[i] || mixer[i]) && pending[i].reference.residency == Residency::Device;
        for (const auto& part : pending[i].reference.binding.parts) {
            auto& readers   = objects[part.object.index];
            readers.qualify = readers.qualify && qualifies;
            readers.linear  = readers.linear || linear[i];
            readers.head    = readers.head || head[i];
            readers.mixer   = readers.mixer || mixer[i];
        }
    }
    std::vector<artifact::ObjectHandle> out;
    for (const auto& [index, readers] : objects) {
        const artifact::ObjectHandle handle{index};
        const auto& g = reader.geometry(handle);
        if (!readers.qualify || g.format != QType::BF16 || g.layout != QuantLayout::Contiguous || g.shape.size() != 2 ||
            g.shape[0] > std::numeric_limits<std::int32_t>::max() || g.shape[1] > std::numeric_limits<std::int32_t>::max()) {
            continue;
        }
        const auto n = static_cast<std::int32_t>(g.shape[0]), k = static_cast<std::int32_t>(g.shape[1]);
        if ((!readers.linear || ops::bf16_p12_linear_tuned(n, k)) &&
            (!readers.head || ops::bf16_p12_projection_fp32_supported(n, k)) &&
            (!readers.mixer || ops::hyper_connection_bf16_p12_supported(n, k))) {
            out.push_back(handle);
        }
    }
    return out;
}

// The objects --weights dense8 converts to Q8 at load (LoadOptions::dense8): the matrices a Dense8 artifact stores in Q8
// (tools/convert/official_recipes.py _flash_next_dense8: the GDN query/key/value/z and output projections, the QSA output
// projection, the shared experts, the hyper-connection mixers, the PLE projections, the final mixer and the text head),
// and the QSA input parent, which a Dense8 artifact keeps in BF16 and its default route reads through an 8-bit copy
// (LoadOptions::parent_q8): converted itself, it needs no copy. The GDN a/b projections, the router, the shared expert's
// score and the embedding stay BF16, and the drafters as stored. The rounding is the converter's (Q8Order::ConverterRows), so
// the bit-exact NVFP4 artifact's matrices become its Dense8 artifact's words. An artifact that stores the set in Q8 already is a Dense8 one:
// nothing of it changes, its QSA input parents included. A matrix that is neither BF16 nor Q8, or shares its object with a weight outside the
// set, refuses the option.
std::vector<artifact::ObjectHandle> dense8_objects(const TextWeights& w, const std::vector<PendingWeight>& pending,
                                                   const artifact::Reader& reader) {
    std::vector<bool> selected(pending.size(), false);
    const auto mark = [&](std::initializer_list<WeightId> ids) {
        for (const WeightId id : ids) {
            if (id.valid()) { selected.at(id.index) = true; }
        }
    };
    const auto mark_mixer = [&](const HyperConnectionWeights& hc) { mark({hc.down, hc.up, hc.inject}); };
    mark({w.output_head});
    mark_mixer(w.final_mixer);
    for (const BlockWeights& block : w.layers) {
        mark_mixer(block.attn_hc);
        mark_mixer(block.mlp_hc);
        if (const auto* a = std::get_if<AttentionWeights>(&block.mixer)) {
            mark({a->query, a->gate, a->key, a->value, a->index_query, a->index_key, a->output});
        }
        if (const auto* g = std::get_if<GdnWeights>(&block.mixer)) { mark({g->query, g->key, g->value, g->z, g->output}); }
        mark({block.moe.shared_gate, block.moe.shared_up, block.moe.shared_down});
        if (block.ple) { mark({block.ple->key_projection, block.ple->value_projection}); }
    }
    struct Readers {
        std::string name; // one of its parameters in the set
        bool all = true;  // every parameter on it is in the set and device-resident
    };
    std::map<std::size_t, Readers> objects;
    for (std::size_t i = 0; i < pending.size(); ++i) {
        for (const auto& part : pending[i].reference.binding.parts) {
            auto& readers = objects[part.object.index];
            readers.all   = readers.all && selected[i] && pending[i].reference.residency == Residency::Device;
            if (selected[i]) { readers.name = pending[i].reference.name; }
        }
    }
    std::vector<artifact::ObjectHandle> out;
    if (reader.geometry(pending.at(w.output_head.index).reference.binding.parts.front().object).format == QType::Q8_G32_FP16) { return out; }
    for (const auto& [index, readers] : objects) {
        if (readers.name.empty()) { continue; }
        const artifact::ObjectHandle handle{index};
        const auto& g = reader.geometry(handle);
        if (g.format == QType::Q8_G32_FP16) { continue; }
        if (g.format != QType::BF16) {
            throw ArtifactError("--weights dense8 converts 16-bit dense layers at load, and this artifact stores " + readers.name +
                                " as " + std::string(artifact::format_name(g.format)) + ": leave --weights out");
        }
        if (!readers.all || g.layout != QuantLayout::Contiguous || g.shape.size() != 2 || g.shape[1] % 32 != 0 ||
            g.shape[0] > std::numeric_limits<std::int32_t>::max() || g.shape[1] > std::numeric_limits<std::int32_t>::max()) {
            throw ArtifactError("--weights dense8: " + readers.name + " is not a matrix of its own that converts to 8 bits: leave "
                                "--weights out");
        }
        out.push_back(handle);
    }
    return out;
}

// Packs the transient BF16 objects (models/bf16_packing.h: count pass, one block for every plane, pack pass), points
// the bound views at the packed parents and frees the BF16 copies. `host_objects` are packed through a device staging
// block into pinned host memory (one block, mapped for the device).
PackedWeights pack_objects(artifact::MaterializedArtifact& backing, const std::vector<artifact::ObjectHandle>& objects,
                           const std::vector<artifact::ObjectHandle>& host_objects, std::vector<BoundWeight>& bound,
                           DeviceContext& device) {
    PackedWeights out = pack_bf16_objects(backing, objects, host_objects, device);
    if (objects.empty() && host_objects.empty()) { return out; }
    const auto start = std::chrono::steady_clock::now();
    for (auto& weight : bound) { repoint(weight.view, out); }
    backing.release_transient();
    out.phase_seconds[3] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.seconds += out.phase_seconds[3];
    return out;
}

// alpha = fl32(weight_scale_2 * input_scale) per matrix, from the stored words (design §6.1).
std::vector<ops::offloaded_moe::ExpertScales> expert_scales(const ExpertBankPlanes& planes,
                                                           const artifact::HostValues& inputs,
                                                           const std::string& name) {
    if (inputs.format != QType::FP32 || inputs.elements != std::uint64_t(planes.experts) * 3) {
        throw ArtifactError(name + ": expert input scales must be FP32 [experts, 3]");
    }
    std::vector<ops::offloaded_moe::ExpertScales> out(planes.experts);
    const auto* g = reinterpret_cast<const float*>(inputs.data.data());
    for (std::uint32_t e = 0; e < planes.experts; ++e) {
        const float* m = planes.multipliers + 3 * std::size_t(e);
        const float* s = g + 3 * std::size_t(e);
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(m[i]) || m[i] <= 0 || !std::isfinite(s[i]) || s[i] <= 0) {
                throw ArtifactError(name + ": expert scales must be positive finite FP32");
            }
        }
        // One IEEE binary32 product each (this target compiles without FP contraction).
        out[e] = {s[0], s[1], s[2], m[0] * s[0], m[1] * s[1], m[2] * s[2]};
    }
    return out;
}

} // namespace

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    TextWeights weights;
    std::vector<PendingWeight> pending;
    std::vector<artifact::HostValues> input_scales; // [layer], W4A4 banks only (empty for W4A16)
    std::vector<artifact::HostValues> shared_input_scales; // [layer], W4A4 shared expert banks only
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
    std::optional<qwen3_5::VisionOverlayLayout> vision_overlay; // vision offload
    std::uint64_t embedding_bytes = 0; // the token embedding's pinned bytes (stored, or packed: packed_host_bytes)
    bool embedding_in_block       = true; // in the pinned block (not packed into its own)
    std::uint64_t mtp_expert_pinned = 0; // the drafter's routed banks' stored bytes, pinned behind the drafter pool
    // The DFlash2 companion (--draft-model): its Reader, its plan, and the first of its weights in
    // `pending` (the main artifact's come first).
    std::unique_ptr<artifact::Reader> draft_reader;
    std::optional<artifact::MaterializationPlan> draft_materialization;
    std::size_t draft_first = 0;
    // LoadOptions::pack_bf16: the transient BF16 objects packed at load, and their packed bytes for planning: into
    // device memory, and into pinned host memory (the token embedding: packable_embedding), a pin after the block's.
    std::vector<artifact::ObjectHandle> packed_objects, packed_host_objects;
    std::uint64_t packed_bytes = 0, packed_host_bytes = 0;
    // LoadOptions::dense8: the transient BF16 objects converted to Q8 at load, and their bytes before and after.
    std::vector<artifact::ObjectHandle> q8_objects;
    std::uint64_t q8_source_bytes = 0, q8_bytes = 0;

    // An object's format and layout once loaded, but for bf16_p12 packing: Q8 rows where the load converts it.
    [[nodiscard]] std::pair<QType, QuantLayout> loaded_form(const artifact::Reader& reader, artifact::ObjectHandle object) const {
        if (std::find(q8_objects.begin(), q8_objects.end(), object) != q8_objects.end()) {
            return {QType::Q8_G32_FP16, QuantLayout::RowSplit};
        }
        const WeightGeometry& g = reader.geometry(object);
        return {g.format, g.layout};
    }
    // LoadOptions::ablate: the sidecar, read at planning so a broken one fails before the weights load.
    std::optional<AblateSidecarBinding> ablate;
    // LoadOptions::loop_adapter: the adapter, read and checked at planning (its config is in config.text.loop).
    std::optional<LoopAdapter> loop;
    // LoadOptions::lora: the adapter, bound to the stored layers at planning so a refused one fails before the weights
    // load.
    std::optional<LoraBinding> lora, always_lora; // Model::lora, Model::always_lora
    bool fit_head_screen      = false; // fits_head_screen: Parameters fit the LM head's screen at load
    bool fittable_head_screen = false; // fits_head_screen with LoadOptions::fit_lm_head_screen set
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

std::uint64_t LoadPlan::pinned_other_bytes() const {
    // Besides the expert banks: the token embedding (bind_text), the drafter's routed banks behind the drafter pool
    // and, with vision offload, the tower.
    std::uint64_t bytes = impl_->embedding_bytes + impl_->mtp_expert_pinned;
    if (impl_->vision_overlay) {
        const auto& v = *impl_->vision_overlay;
        bytes += v.prelude.bytes + v.merger.bytes;
        for (const auto& layer : v.layers) { bytes += layer.bytes; }
    }
    return bytes;
}

std::uint64_t LoadPlan::pinned_drafter_bytes() const { return impl_->mtp_expert_pinned; }

bool LoadPlan::has_output_head_screen() const {
    return impl_->weights.output_head_screen.valid() || impl_->fit_head_screen;
}

bool LoadPlan::head_screen_available() const { return has_output_head_screen() || impl_->fittable_head_screen; }

std::uint64_t LoadPlan::fitted_head_screen_bytes() const {
    if (!impl_->fit_head_screen) { return 0; }
    return ops::screened_head_screen_bytes(static_cast<std::int32_t>(impl_->config.text.vocab_size),
                                           static_cast<std::int32_t>(impl_->config.text.hidden_size));
}

std::uint64_t LoadPlan::dspine2_table_bytes() const {
    return impl_->config.dspine2 ? execution::dspine2_table_bytes(impl_->config.text.vocab_size) : 0;
}

bool fits_head_screen(const LoadOptions& options, bool stored_screen, QType head, QuantLayout layout,
                      std::uint32_t vocab, std::uint32_t hidden) noexcept {
    return options.fit_lm_head_screen && options.head_screens && options.purpose == EnginePurpose::Generation &&
           !stored_screen && head == QType::Q8_G32_FP16 && layout == QuantLayout::RowSplit &&
           ops::screened_head_width(static_cast<std::int32_t>(hidden)) &&
           ops::screened_head_fit_width(static_cast<std::int32_t>(hidden)) && vocab > 0 && vocab % 16 == 0;
}

bool LoadPlan::packed_embedding() const { return !impl_->packed_host_objects.empty(); }

const AblateSidecarBinding* LoadPlan::ablate() const { return impl_->ablate ? &*impl_->ablate : nullptr; }

const LoopAdapter* LoadPlan::loop() const { return impl_->loop ? &*impl_->loop : nullptr; }
const LoraBinding* LoadPlan::lora() const { return impl_->lora ? &*impl_->lora : nullptr; }
const LoraBinding* LoadPlan::always_lora() const { return impl_->always_lora ? &*impl_->always_lora : nullptr; }

std::uint64_t LoadPlan::merged_lora_bytes() const {
    const LoraBinding* const binding = always_lora() != nullptr ? always_lora() : lora(); // a gated adapter has none of them
    if (binding == nullptr || !binding->rewrites()) { return 0; }
    const artifact::Reader& reader = *impl_->materialization.source;
    const auto aligned             = [](std::uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    std::uint64_t total            = 0;
    // A mix's matrices keep one format between them, so an adapted one is copied whole: 8-bit stays 8-bit, 16-bit is BF16.
    const auto mix = [&](const HyperConnectionWeights& hc, const LoraMix& adapted) {
        if (!adapted.any()) { return; }
        for (const WeightId id : {hc.down, hc.up, hc.inject}) {
            if (!id.valid()) { continue; }
            const auto& reference = impl_->pending.at(id.index).reference;
            const QType loaded    = impl_->loaded_form(reader, reference.binding.parts.front().object).first; // --weights dense8 converts it
            const auto n = static_cast<std::int32_t>(reference.shape.at(0)), k = static_cast<std::int32_t>(reference.shape.at(1));
            total += aligned(loaded == QType::Q8_G32_FP16 ? ops::q8_g32_bytes(n, k) : std::uint64_t{2} * static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k));
        }
    };
    mix(impl_->weights.final_mixer, binding->final_mixer);
    const TextConfig& text      = impl_->config.text;
    const std::uint64_t routers = aligned((std::uint64_t{text.moe.experts} + 1U) * text.hidden_size * sizeof(std::uint16_t));
    for (std::size_t layer = 0; layer < binding->layers.size() && layer < impl_->weights.layers.size(); ++layer) {
        const LoraLayer& adapted = binding->layers[layer];
        mix(impl_->weights.layers[layer].attn_hc, adapted.attn_hc);
        mix(impl_->weights.layers[layer].mlp_hc, adapted.mlp_hc);
        if (adapted.whole_router || adapted.whole_score) { total += routers; }
    }
    return total;
}

std::optional<qwen3_5::execution::VisionPassGeometry> LoadPlan::vision_pass_geometry() const {
    if (!impl_->weights.vision || !impl_->config.vision) { return std::nullopt; }
    const artifact::Reader& reader = *impl_->materialization.source;
    const VisionWeights& w         = *impl_->weights.vision;
    // A linear as it will run: its stored format (bf16_p12 where the load packs its object), its rows (a fused
    // parent's inputs together) and its policy.
    const auto linear = [&](std::initializer_list<WeightId> ids) {
        const PendingWeight& first          = impl_->pending.at(ids.begin()->index);
        const artifact::ObjectHandle object = first.reference.binding.parts.front().object;
        QType qtype                         = artifact::parse_format(reader.directory().tensor(object).format);
        if (std::find(impl_->packed_objects.begin(), impl_->packed_objects.end(), object) != impl_->packed_objects.end()) {
            qtype = QType::BF16_P12;
        }
        std::uint64_t rows = 0;
        for (const WeightId id : ids) { rows += impl_->pending.at(id.index).reference.shape.at(0); }
        return qwen3_5::execution::VisionLinearGeometry{.qtype  = qtype,
                                                        .n      = static_cast<std::int32_t>(rows),
                                                        .k      = static_cast<std::int32_t>(first.reference.shape.at(1)),
                                                        .policy = first.policy};
    };
    qwen3_5::execution::VisionPassGeometry geometry{.patch_embedding = linear({w.patch_embedding}),
                                                    .merger_fc1      = linear({w.merger_fc1}),
                                                    .merger_fc2      = linear({w.merger_fc2}),
                                                    .layers          = {}};
    for (const VisionBlockWeights& layer : w.layers) {
        geometry.layers.push_back({linear({layer.query, layer.key, layer.value}), linear({layer.output}),
                                   linear({layer.fc1}), linear({layer.fc2})});
    }
    return geometry;
}

std::uint64_t LoadPlan::vision_staging_bytes() const {
    return impl_->vision_overlay ? impl_->vision_overlay->staging_bytes : 0;
}

std::uint64_t LoadPlan::device_bytes() const {
    const std::vector<std::uint64_t> allocations = device_allocations();
    return std::accumulate(allocations.begin(), allocations.end(), std::uint64_t{0});
}

std::vector<std::uint64_t> LoadPlan::device_allocations() const {
    std::vector<std::uint64_t> out{impl_->materialization.device_capacity_bytes};
    if (impl_->q8_bytes != 0) { out.push_back(impl_->q8_bytes); }
    if (impl_->packed_bytes != 0) { out.push_back(impl_->packed_bytes); }
    if (impl_->draft_materialization) { out.push_back(impl_->draft_materialization->device_capacity_bytes); }
    return out;
}

std::optional<WeightConversionSummary> LoadPlan::dense8_conversion() const {
    if (impl_->q8_objects.empty()) { return std::nullopt; }
    WeightConversionSummary out;
    out.weight_set    = "dense8";
    out.matrices      = impl_->q8_objects.size();
    out.bf16_bytes    = impl_->q8_source_bytes; // BF16 matrices, nothing but their words
    out.encoded_bytes = impl_->q8_bytes;
    const auto& head  = impl_->pending.at(impl_->weights.output_head.index).reference.binding.parts;
    for (const artifact::ObjectHandle object : impl_->q8_objects) {
        const std::uint64_t parameters = impl_->materialization.source->geometry(object).elements;
        const bool in_head = std::any_of(head.begin(), head.end(), [&](const auto& part) { return part.object == object; });
        (in_head ? out.q8_head_parameters : out.q8_projection_parameters) += parameters;
    }
    return out;
}

std::uint32_t LoadPlan::public_token_count() const {
    return static_cast<std::uint32_t>(impl_->resources.public_token_count);
}

std::uint64_t LoadPlan::pinned_expert_bytes() const {
    const std::uint64_t pinned = impl_->materialization.pinned_capacity_bytes;
    // A packed embedding is pinned outside the block.
    const std::uint64_t other = pinned_other_bytes() - (impl_->embedding_in_block ? 0 : impl_->embedding_bytes);
    return pinned > other ? pinned - other : 0;
}

std::uint64_t LoadPlan::parent_q8_bytes() const {
    if (!impl_->options.parent_q8) { return 0; }
    const artifact::Reader& reader = *impl_->materialization.source;
    // The parent object each weight's parts lie in, when they all lie in one.
    const auto parent = [&](WeightId id) -> std::optional<artifact::ObjectHandle> {
        const auto& parts = impl_->pending.at(id.index).reference.binding.parts;
        if (parts.empty()) { return std::nullopt; }
        for (const auto& part : parts) {
            if (part.object != parts.front().object) { return std::nullopt; }
        }
        return parts.front().object;
    };
    const auto format = [&](artifact::ObjectHandle object) {
        return std::find(impl_->packed_objects.begin(), impl_->packed_objects.end(), object) != impl_->packed_objects.end()
                   ? QType::BF16_P12
                   : impl_->loaded_form(reader, object).first;
    };
    // As execution::Parameters makes them: only on an artifact whose GDN projections are Q8 (Dense8), one copy per
    // attention block whose six input projections are one BF16 Contiguous parent with k a multiple of 32, laid out in
    // one allocation at kParentQ8Alignment.
    const auto& layers = impl_->weights.layers;
    const bool q8_dense = std::any_of(layers.begin(), layers.end(), [&](const BlockWeights& block) {
        const auto* gdn = std::get_if<GdnWeights>(&block.mixer);
        if (gdn == nullptr) { return false; }
        const auto object = parent(gdn->query);
        return object && format(*object) == QType::Q8_G32_FP16;
    });
    if (!q8_dense) { return 0; }
    std::uint64_t bytes = 0;
    for (const BlockWeights& block : layers) {
        const auto* a = std::get_if<AttentionWeights>(&block.mixer);
        if (a == nullptr) { continue; }
        const WeightId ids[] = {a->query, a->gate, a->key, a->value, a->index_query, a->index_key};
        const auto object    = parent(ids[0]);
        if (!object || std::any_of(std::begin(ids), std::end(ids), [&](WeightId id) { return parent(id) != object; }) ||
            format(*object) != QType::BF16 ||
            artifact::parse_layout(reader.directory().tensor(*object).layout) != QuantLayout::Contiguous) {
            continue;
        }
        std::uint64_t rows = 0;
        for (const WeightId id : ids) { rows += impl_->pending.at(id.index).reference.shape.at(0); }
        const std::uint64_t k = impl_->pending.at(ids[0].index).reference.shape.at(1);
        if (k % 32 != 0) { continue; }
        bytes = (bytes + kParentQ8Alignment - 1) / kParentQ8Alignment * kParentQ8Alignment +
                ops::q8_g32_bytes(static_cast<std::int32_t>(rows), static_cast<std::int32_t>(k));
    }
    return bytes;
}

void LoadPlan::set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes) {
    impl_->materialization.host_reserve_bytes = reserve_bytes;
    impl_->materialization.later_pinned_bytes = later_pinned_bytes + impl_->packed_host_bytes;
}

bool is_qwen4(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || !names[0].is_string() ||
        !config.at("model_type").is_string()) {
        return false;
    }
    try {
        return resolve_architecture(names[0].get<std::string>(),
                                    config.at("model_type").get<std::string>()) ==
               Architecture::Qwen4;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    // Where the shared expert lies decides how an adapter's modules on it bind (bind_lora); the layers' bindings confirm it below.
    out->config.text.moe.shared_bank = reader.directory().bindings.contains("text/layers/0/moe/shared_expert");
    // --lora names the stored layers: bound before a loop adapter makes the text layers its visits (below), every
    // visit then taking its stored layer's modules (Parameters::prepare_lora).
    if (BoundLoras<LoraBinding> bound = bind_loras(options.lora, options.gated_lora, lora_parts(out->config.text), lora_key,
                                                   [&](auto adapter) { return bind_lora(std::move(adapter), out->config.text, !options.loop_adapter.empty()); });
        bound.lora) {
        out->lora                   = std::move(bound.lora);
        out->always_lora            = std::move(bound.always);
        out->config.text.lora_rank = lora_padded_rank(out->lora->max_rank);
        if (out->lora->experts) {
            out->config.text.expert_lora_gate_up = out->lora->experts->gate_up();
            out->config.text.expert_lora_down    = out->lora->experts->down();
            out->config.text.expert_lora_shared  = out->lora->experts->shared();
        }
        if (!options.lossless) { require_lora_widths(*out->lora, out->config.text); }
    }
    if (!options.ablate.empty() && options.loop_adapter.empty()) {
        // With a loop adapter the sidecar is bound once the loop's passes are known (below).
        const auto& text = out->config.text;
        if (options.dynamic_lora) {
            out->ablate = bind_gate(options.ablate, text.num_hidden_layers, text.hidden_size);
        } else {
            out->ablate = bind_ablate(options.ablate, text.num_hidden_layers, text.hidden_size);
        }
    }
    if (options.dflash2() && options.purpose == EnginePurpose::Generation) {
        // The --draft-model companion when one is named, else the drafter the artifact bundles.
        if (!options.draft_model.empty()) {
            out->draft_reader   = std::make_unique<artifact::Reader>(options.draft_model);
            out->config.dflash2 = parse_dflash2_config(out->draft_reader->directory(), out->config.text);
        } else {
            out->config.dflash2 = parse_dflash2_config(reader.directory(), out->config.text);
        }
    }
    if (options.dspine() && options.purpose == EnginePurpose::Generation) {
        // Tencent's DSpine2 drafter: always a companion artifact (--draft-model, which parse_config requires).
        out->draft_reader   = std::make_unique<artifact::Reader>(options.draft_model);
        out->config.dspine2 = parse_dspine2_config(out->draft_reader->directory(), out->config.text);
        check_dflash2_taps(dspine2_round_config(*out->config.dspine2), out->config.text);
    }
    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);
    Bindings bindings(binder);
    const bool pack_embedding = options.pack_bf16 && packable_embedding(reader, out->config.text);
    if (options.resident_experts && (options.stream_experts || options.expert_csf)) {
        throw ArtifactError("resident expert banks are read in place from VRAM: no SSD tier and no CSF records");
    }
    out->weights = bind_text(bindings, out->config.text,
                             options.resident_experts ? Residency::Device
                             : options.stream_experts ? Residency::Streamed
                                                      : Residency::HostPinned,
                             pack_embedding ? Residency::Device : Residency::HostPinned);
    if (out->config.vision) {
        out->weights.vision = bind_vision(bindings, *out->config.vision, out->config.text,
                                          options.overlay_vision() ? Residency::HostPinned : Residency::Device);
    }
    if (out->config.mtp) {
        const bool pooled = out->config.mtp_expert_slots > 0;
        out->weights.mtp  = bind_mtp(bindings, out->config.text, pooled ? Residency::HostPinned : Residency::Device);
        if (pooled) {
            // The drafter pool: one expert's rows (the pool's slot) and the pinned banks' bytes.
            const auto& m = *out->weights.mtp;
            std::vector<artifact::ObjectHandle> objects;
            const auto row_bytes = [&](const std::vector<WeightId>& ids) {
                for (const WeightId id : ids) {
                    for (const auto& part : bindings.weights.at(id.index).reference.binding.parts) {
                        if (std::find(objects.begin(), objects.end(), part.object) == objects.end()) {
                            objects.push_back(part.object);
                        }
                    }
                }
                const auto& tensor =
                    reader.directory().tensor(bindings.weights.at(ids.front().index).reference.binding.parts.front().object);
                const auto g = weight_geometry(artifact::parse_format(tensor.format), artifact::parse_layout(tensor.layout),
                                               tensor.shape);
                if (g.layout != QuantLayout::RowSplit || g.high_bytes_per_row != 0) {
                    throw ArtifactError("the drafter pool needs the MTP drafter's experts as "
                                        "row-split Q2/Q4/Q8 banks");
                }
                return g.code_bytes_per_row + g.scale_bytes_per_row;
            };
            const std::uint64_t gate = row_bytes(m.expert_gate_up), down = row_bytes(m.expert_down);
            out->config.mtp_expert_bytes =
                2ULL * out->config.text.moe.intermediate * gate + out->config.text.hidden_size * down;
            for (const auto object : objects) {
                out->mtp_expert_pinned += artifact::object_bytes(reader.directory().object(object));
            }
        }
    }
    if (out->config.mtp || out->config.dflash2 || out->config.dspine2) {
        if (out->config.proposal_rows != 0) {
            const std::uint64_t rows = out->config.proposal_rows;
            ProposalWeights proposal;
            // DSpine2 lists its first pass's candidates from the proposal head's screen and scores them with the text
            // head, so with the screen the proposal head's own rows stay unloaded. A GGUF text head cannot score them
            // in place: its drafts read the whole proposal head.
            const auto& text_head = reader.directory().tensor(
                bindings.weights.at(out->weights.output_head.index).reference.binding.parts.front().object);
            const bool listed = out->config.dspine2 && options.proposal_head_screen &&
                                binder.contains("screen/proposal_head") &&
                                ops::screened_head_width(static_cast<std::int32_t>(out->config.text.hidden_size)) &&
                                !is_ggml_matrix_layout(artifact::parse_layout(text_head.layout));
            if (listed) {
                proposal.screen = bindings.parameter("screen/proposal_head", {rows, out->config.text.hidden_size}, {},
                                                     QType::Q2_G64_FP16);
            } else {
                // A DFlash2 companion records its own Use of the proposal head (checked below).
                proposal.head = bindings.parameter("proposal/head", {rows, out->config.text.hidden_size},
                                                   out->config.mtp ? "mtp/final_hidden" : "");
            }
            proposal.token_ids = bindings.direct("proposal/token_ids", {rows}, QType::INT32);
            const auto ids = binder.values(bindings.weights.at(proposal.token_ids.index).reference.binding,
                                           QType::INT32)
                                 .integers();
            std::vector<bool> seen(out->config.text.vocab_size, false);
            for (const auto id : ids) {
                if (id < 0 || std::uint32_t(id) >= out->config.text.vocab_size || seen[std::size_t(id)]) {
                    throw ArtifactError("proposal token ids must be unique vocabulary ids");
                }
                seen[std::size_t(id)] = true;
            }
            out->weights.proposal = proposal;
        }
    }
    if (options.dense8) {
        // Every weight that could share an object with the set is bound by now; the checks below and the fast paths'
        // configuration read these objects as they will be loaded (loaded_form).
        out->q8_objects = dense8_objects(out->weights, bindings.weights, reader);
        for (const auto object : out->q8_objects) {
            binder.mark_device_transient(object);
            out->q8_source_bytes += reader.geometry(object).bytes;
            out->q8_bytes += q8_bytes(reader.geometry(object), Q8Order::ConverterRows);
        }
    }
    // The converter's 2-bit screens (screen/*, --screen-heads): bound when present for their consumer (an
    // artifact without them loads as before); only the screened-lm-head candidate refuses an artifact that
    // lacks its screen.
    // The MTP drafter's proposal head (--lm-head-draft) scores its rows from its screen and rescores the
    // near-best ones exactly (ops::screened_head_top: a row-split q4_g64_fp16 head at the screen kernels'
    // widths, H 2560 or 2048); its drafts are the exact head's unless the screen misses the best row. DFlash2 lists
    // its candidates from it (ops::screened_head_candidates).
    const auto screenable_proposal = [&] {
        if (!ops::screened_head_width(static_cast<std::int32_t>(out->config.text.hidden_size))) { return false; }
        for (const auto& part : bindings.weights.at(out->weights.proposal->head.index).reference.binding.parts) {
            const auto& tensor = reader.directory().tensor(part.object);
            if (artifact::parse_format(tensor.format) != QType::Q4_G64_FP16 ||
                artifact::parse_layout(tensor.layout) != QuantLayout::RowSplit) {
                return false;
            }
        }
        return true;
    };
    if (options.proposal_head_screen && (out->config.mtp || out->config.dflash2) && out->weights.proposal &&
        binder.contains("screen/proposal_head") && screenable_proposal()) {
        out->weights.proposal->screen = bindings.parameter(
            "screen/proposal_head", {out->config.proposal_rows, out->config.text.hidden_size}, {}, QType::Q2_G64_FP16);
    }
    if ((options.lm_head_screen || options.screened_lm_head) && options.purpose == EnginePurpose::Generation) {
        // The exact rescore covers a BF16 head (recipe A, FP8, FP4-Local) and a row-split q8_g32_fp16 one
        // (Dense8, recipe C); with another head the screen stays unbound (the candidate is refused).
        const bool stored = binder.contains("screen/output_head");
        bool rescored     = stored;
        std::string head_format;
        const auto& head_parts = bindings.weights.at(out->weights.output_head.index).reference.binding.parts;
        for (const auto& part : head_parts) {
            const auto [format, kind] = out->loaded_form(reader, part.object);
            if (format != QType::BF16 && !(format == QType::Q8_G32_FP16 && kind == QuantLayout::RowSplit)) {
                rescored    = false;
                head_format = reader.directory().tensor(part.object).format;
            }
        }
        // Without a stored screen, one row-split q8_g32_fp16 head gets one fitted at load (fits_head_screen).
        if (head_parts.size() == 1) {
            const auto [format, layout] = out->loaded_form(reader, head_parts.front().object);
            out->fit_head_screen = fits_head_screen(options, stored, format, layout, out->config.text.vocab_size,
                                                    out->config.text.hidden_size);
            LoadOptions fit        = options;
            fit.fit_lm_head_screen = true;
            out->fittable_head_screen = fits_head_screen(fit, stored, format, layout, out->config.text.vocab_size,
                                                         out->config.text.hidden_size);
        }
        if (options.screened_lm_head && !stored && !out->fit_head_screen) {
            throw ArtifactError("--fast-path screened-lm-head needs the LM head's 2-bit screen: an artifact converted "
                                "with --screen-heads (screen/output_head), or a row-split q8_g32_fp16 head the load fits "
                                "it for");
        }
        if (options.screened_lm_head && !head_format.empty()) {
            throw ArtifactError("--fast-path screened-lm-head rescores a BF16 or row-split q8_g32_fp16 LM head; "
                                "this artifact's head is " + head_format);
        }
        if (rescored) {
            out->weights.output_head_screen = bindings.parameter(
                "screen/output_head", {out->config.text.vocab_size, out->config.text.hidden_size}, {},
                QType::Q2_G64_FP16);
        }
    }
    // Every layer's bank runs the arithmetic parse_config chose (bind_moe checked each against it);
    // W4A4 banks and W4A4 prompt calls (MoeConfig::a4_prompts) read their activation scales.
    if (!out->config.text.moe.a16_experts || out->config.text.moe.a4_prompts) {
        for (const auto& layer : out->weights.layers) {
            out->input_scales.push_back(
                binder.values(bindings.weights.at(layer.moe.input_scales.index).reference.binding, QType::FP32));
            if (layer.moe.shared_expert.valid()) {
                out->shared_input_scales.push_back(binder.values(
                    bindings.weights.at(layer.moe.shared_input_scales.index).reference.binding, QType::FP32));
            }
        }
    }
    {
        // A shared expert bank (bind_moe) is every layer's or none: one record of the routed bank's NVFP4 layout and
        // geometry, which the routed call reads as its last job.
        std::size_t shared_banks = 0;
        for (const auto& layer : out->weights.layers) {
            if (!layer.moe.shared_expert.valid()) { continue; }
            ++shared_banks;
            const auto& binding = bindings.weights.at(layer.moe.shared_expert.index).reference.binding;
            const auto& tensor  = reader.directory().tensor(binding.parts.front().object);
            const auto g = weight_geometry(artifact::parse_format(tensor.format), artifact::parse_layout(tensor.layout),
                                           tensor.shape);
            if (binding.parts.size() != 1 || g.layout != QuantLayout::ExpertRg16 || g.format != QType::NVFP4_MUL ||
                tensor.shape.size() != 3 || tensor.shape[0] != 1) {
                throw ArtifactError("Qwen4: a shared expert bank must be one nvfp4_mul record in nvfp4_expert_rg16_v1");
            }
        }
        if (shared_banks != (out->config.text.moe.shared_bank ? out->weights.layers.size() : 0)) {
            throw ArtifactError("Qwen4: every layer or none stores its shared expert as a bank");
        }
    }
    {
        // One bank kind for every layer: NVFP4, block-FP8, or (exactly in a GGUF import) ggml banks.
        // Exact banks' frames take the largest stored record stride (a GGUF import's vary by layer).
        std::optional<QuantLayout> kind;
        std::uint64_t stride_sum = 0;
        std::vector<std::uint64_t> strides;
        for (const auto& layer : out->weights.layers) {
            for (const auto& part : bindings.weights.at(layer.moe.experts.index).reference.binding.parts) {
                const auto& tensor = reader.directory().tensor(part.object);
                const auto g = weight_geometry(artifact::parse_format(tensor.format), artifact::parse_layout(tensor.layout),
                                               tensor.shape);
                const QuantLayout k = is_ggml_expert_layout(g.layout) ? QuantLayout::GgmlExpertIq4Nl : g.layout;
                if (k != QuantLayout::ExpertRg16 && k != QuantLayout::Fp8ExpertB128 && k != QuantLayout::GgmlExpertIq4Nl) {
                    throw ArtifactError("Qwen4: routed experts must be NVFP4, block-FP8 or ggml expert banks");
                }
                if (kind && *kind != k) { throw ArtifactError("Qwen4: every layer's expert bank must be of one kind"); }
                if (!kind) { out->config.text.expert_format = expert_bank_layout(g, nullptr).gate_up_format; }
                kind = k;
                if ((k == QuantLayout::GgmlExpertIq4Nl) != out->config.text.ggml_weights) {
                    throw ArtifactError("Qwen4: ggml expert banks belong to a GGUF import (and only there)");
                }
                if (k == QuantLayout::ExpertRg16 && g.format != QType::NVFP4_MUL) {
                    throw ArtifactError("Qwen4: an nvfp4_expert_rg16_v1 bank must be nvfp4_mul");
                }
                if (k != QuantLayout::ExpertRg16) {
                    out->config.text.exact_experts       = true;
                    out->config.text.expert_frame_stride = std::max(out->config.text.expert_frame_stride, g.record_stride);
                    stride_sum += g.record_stride;
                }
                strides.push_back(g.record_stride);
            }
        }
        if (out->config.text.exact_experts) {
            const std::uint64_t layers = out->weights.layers.size();
            out->config.text.expert_frame_bytes = (stride_sum + layers - 1) / layers;
        }
        out->config.text.expert_pool_layers = runtime::expert_offload::frame_pool_layers(strides);
        if (out->config.text.exact_experts && (!out->config.text.moe.a16_experts || out->config.text.moe.a4_prompts)) {
            throw ArtifactError("Qwen4: exact expert banks are A16 only (no activation scales)");
        }
    }
    {
        // The dense formats the fast paths and the 8-bit routes read (TextConfig::dense_format, ggml_projections), as
        // execution::Parameters binds them: a projection is its first parameter's parent, GGUF blocks or native, in the
        // form the load gives it (--weights dense8).
        struct Form {
            QType format;
            QuantLayout layout;
        };
        const auto loaded = [&](WeightId id) {
            const auto [format, layout] =
                out->loaded_form(reader, bindings.weights.at(id.index).reference.binding.parts.front().object);
            return Form{format, layout};
        };
        const auto blocks = [&](WeightId id) { return is_ggml_matrix_layout(loaded(id).layout) ? 1U : 0U; };
        bool gdn_seen = false;
        for (std::size_t index = 0; index < out->weights.layers.size(); ++index) {
            const auto& layer = out->weights.layers[index];
            if (const auto* gdn = std::get_if<GdnWeights>(&layer.mixer)) {
                if (!gdn_seen) { out->config.text.dense_format = loaded(gdn->query).format; }
                gdn_seen = true;
                out->config.text.ggml_projections += blocks(gdn->query) + blocks(gdn->output);
            } else {
                const auto& attention = std::get<AttentionWeights>(layer.mixer);
                out->config.text.ggml_projections += blocks(attention.query) + blocks(attention.output);
            }
            if (layer.moe.shared_gate.valid()) {
                out->config.text.ggml_projections += blocks(layer.moe.shared_gate) + blocks(layer.moe.shared_down);
                // A BF16 shared expert decodes gate_proj and up_proj in a SwiGLU that never rounds them; adapted, they are
                // rounded for their terms (execution::Forward's shared_swiglu, docs/lora.md).
                const auto rounds = [&](const std::optional<LoraBinding>& b) { return b && (b->layers[index].shared_gate || b->layers[index].shared_up); };
                if (options.dynamic_lora_invariant && loaded(layer.moe.shared_gate).format == QType::BF16 && rounds(out->lora) && !rounds(out->always_lora)) {
                    throw ArtifactError("--dynamic-lora with --reproducible takes no adapter on the shared expert's gate_proj or "
                                        "up_proj where the artifact stores them in BF16: a request the gate leaves alone would "
                                        "change beside a selected one; use the default route or --lora");
                }
            }
        }
    }
    {
        // The embedding's stored objects: BF16 rows, a GGUF import's IQ4_XS rows, or q8_g32_fp16 rows.
        std::vector<artifact::ObjectHandle> objects;
        for (const auto& part : bindings.weights.at(out->weights.token_embedding.index).reference.binding.parts) {
            if (std::find(objects.begin(), objects.end(), part.object) == objects.end()) { objects.push_back(part.object); }
        }
        if (pack_embedding) {
            // Packed into pinned host memory once loaded (pack_objects), outside the pinned block.
            out->packed_host_objects = objects;
            out->embedding_in_block  = false;
            for (const auto object : objects) {
                binder.mark_device_transient(object);
                out->packed_host_bytes += packed_estimate(reader.geometry(object));
            }
            out->embedding_bytes = out->packed_host_bytes;
        } else {
            for (const auto object : objects) { out->embedding_bytes += artifact::object_bytes(reader.directory().object(object)); }
        }
    }
    out->pending = std::move(bindings.weights);
    if (options.pack_bf16) {
        out->packed_objects = packable_objects(out->weights, out->pending, reader,
                                               !(options.hc_q8_repack && out->config.text.ggml_weights));
        std::erase_if(out->packed_objects, [&](artifact::ObjectHandle object) {
            return std::find(out->q8_objects.begin(), out->q8_objects.end(), object) != out->q8_objects.end();
        });
        for (const auto object : out->packed_objects) {
            binder.mark_device_transient(object);
            out->packed_bytes += packed_estimate(reader.geometry(object));
        }
    }
    if (out->config.dflash2) {
        // The drafter's weights, after every other weight: a bundled drafter's from the artifact itself, a companion's
        // from its own artifact. Each declares its Use of the head its drafts read (the proposal head with
        // --lm-head-draft, else the text head).
        std::optional<artifact::Binder> companion_binder;
        if (out->draft_reader) { companion_binder.emplace(*out->draft_reader); }
        artifact::Binder& draft_binder = companion_binder ? *companion_binder : binder;
        (void)draft_binder.use(out->config.proposal_rows != 0 ? "proposal/head" : "text/output_head",
                               "dflash2/final_hidden");
        {
            // The head the drafts read, as DFlash2 runs it (execution/dflash2.cpp head_candidates).
            const bool proposal   = out->config.proposal_rows != 0;
            const WeightId head   = proposal ? out->weights.proposal->head : out->weights.output_head;
            const auto& binding   = out->pending.at(head.index).reference.binding;
            const auto [format, layout] = out->loaded_form(reader, binding.parts.front().object);
            auto& d                     = *out->config.dflash2;
            d.head_rows           = proposal ? out->config.proposal_rows : out->config.text.vocab_size;
            d.ggml_head           = is_ggml_matrix_layout(layout);
            d.fused_head          = !d.ggml_head && (proposal ? format == QType::Q4_G64_FP16 && d.head_rows == 131072U
                                                              : format == QType::Q8_G32_FP16);
        }
        Bindings draft(draft_binder, out->pending.size());
        out->draft_first     = out->pending.size();
        out->weights.dflash2 = bind_dflash2(draft, *out->config.dflash2, out->config.text);
        for (auto& weight : draft.weights) { out->pending.push_back(std::move(weight)); }
        if (companion_binder) { out->draft_materialization = std::move(*companion_binder).finish(); }
    }
    if (out->config.dspine2) {
        // The DSpine2 drafter's weights, after every other weight, from its own artifact. It reads the text model's
        // token embedding and head itself (execution/dspine2.cpp), declaring no Use of them.
        artifact::Binder companion_binder(*out->draft_reader);
        Bindings draft(companion_binder, out->pending.size());
        out->draft_first     = out->pending.size();
        out->weights.dspine2 = bind_dspine2(draft);
        for (auto& weight : draft.weights) { out->pending.push_back(std::move(weight)); }
        out->draft_materialization = std::move(companion_binder).finish();
    }
    out->materialization = std::move(binder).finish();
    if (out->weights.vision && options.overlay_vision()) {
        out->vision_overlay = vision_overlay_layout(*out->weights.vision, out->pending, out->materialization);
    }
    if (!options.loop_adapter.empty()) {
        // The loop adapter (docs/looped-qwen.md): the layers above stay bound as stored; from here on the text
        // configuration's layers are the visits, each with its own KV or Gated DeltaNet state.
        const auto refused = [&](const std::string& why) {
            throw ArtifactError("loop adapter " + options.loop_adapter.string() + " is refused: " + why);
        };
        if (options.lossless || options.reference) { refused("the lossless and reference routes take no loop adapter"); }
        // Every expert placement serves the visits as it serves the stored layers: a core layer's visits read its banks
        // through the same tables (the Program's residency, tiers and CPU service index stored layers).
        LoopAdapter adapter = read_loop_adapter(options.loop_adapter, out->config.text, options.loop_passes,
                                                options.loop_default_passes, options.loop_cd_omega);
        if (adapter.config.looping() && out->config.text.moe.shared_bank) {
            // A shared expert bank runs inside the routed call, whose gate/up products a low-rank update cannot reach:
            // an adapted visit runs that layer's shared expert as dense W4A16 projections of the same record (its
            // gate and up split into planes of their own, Parameters::prepare_loop).
            adapter.mark_shared_split(out->config.text.moe.shared_intermediate, out->config.text.hidden_size);
        }
        if (options.loop_prompt_split) {
            if (!adapter.config.looping()) { refused("--loop-prompt-split needs --loop-passes 2 or more"); }
            if (adapter.config.lowrank_rank != 0) {
                refused("--loop-prompt-split is implemented for adapters without low-rank updates (Looped "
                        "Qwen4-35B-A3B's)");
            }
            adapter.config.prompt_split = true;
        }
        apply_loop(out->config.text, adapter);
        if (!options.ablate.empty()) {
            // --ablate with the loop: the sidecar's layers are the stored layers, and with two or more passes a core
            // layer runs once a pass, so its alphas may be one per pass (a number cuts every pass).
            std::vector<std::uint32_t> passes;
            if (out->config.text.loops()) {
                passes.assign(out->config.text.stored_layers(), 0);
                for (const LoopVisit& visit : out->config.text.loop->visits) { ++passes.at(visit.layer); }
            }
            out->ablate = options.dynamic_lora ? bind_gate(options.ablate, out->config.text.stored_layers(), out->config.text.hidden_size)
                                               : bind_ablate(options.ablate, out->config.text.stored_layers(), out->config.text.hidden_size, passes);
        }
        out->loop = std::move(adapter);
    }
    out->info.name       = reader.directory().metadata.value(
        "name", out->config.text.architecture_name);
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    if (out->draft_reader) { out->info.draft_artifact_id = out->draft_reader->artifact_id(); }
    return LoadPlan(std::move(out));
}

Model::Model(Config config, LoadOptions options, TextWeights weights, std::vector<BoundWeight> bound,
             std::vector<ExpertBank> banks, FrontendResources resources, InstanceInfo info,
             std::optional<qwen3_5::VisionOverlayAssets> overlay_vision, artifact::MaterializedArtifact backing,
             std::optional<ExpertStore> expert_store, std::optional<artifact::MaterializedArtifact> draft_backing,
             PackedWeights packed, CsfTables csf_tables, std::vector<ExpertBank> shared_banks,
             std::vector<std::vector<float>> shared_multipliers, std::vector<std::vector<float>> bank_multipliers)
    : backing_(std::move(backing)), draft_backing_(std::move(draft_backing)), packed_(std::move(packed)),
      expert_store_(std::move(expert_store)),
      config_(std::move(config)), options_(options),
      weights_(std::move(weights)), bound_(std::move(bound)), bank_multipliers_(std::move(bank_multipliers)),
      banks_(std::move(banks)), csf_tables_(std::move(csf_tables)), shared_multipliers_(std::move(shared_multipliers)),
      shared_banks_(std::move(shared_banks)), resources_(std::move(resources)), info_(std::move(info)),
      overlay_vision_(std::move(overlay_vision)) {}

Model::~Model() = default;

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data    = std::move(plan.impl_);
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer);
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (data->draft_materialization) {
        // The drafter's weight load reports as its own phase, so the log tells it from the model's.
        StartupObserver draft_observer;
        if (observer != nullptr && observer->callback) {
            draft_observer.callback = [observer](const StartupEvent& event) {
                StartupEvent renamed = event;
                if (renamed.phase == StartupPhase::WeightsMaterialize) {
                    renamed.phase = StartupPhase::DraftWeightsMaterialize;
                }
                observer->callback(renamed);
            };
        }
        draft_backing = artifact::materialize(*data->draft_reader, std::move(*data->draft_materialization), device,
                                              &draft_observer);
    }
    std::vector<BoundWeight> bound;
    bound.reserve(data->pending.size());
    for (std::size_t i = 0; i < data->pending.size(); ++i) {
        auto& item = data->pending[i];
        BoundWeight weight;
        weight.name   = item.reference.name;
        weight.policy = item.policy;
        if (item.reference.residency != Residency::Values) {
            weight.view = artifact::bind_view(item.reference, draft_backing && i >= data->draft_first ? *draft_backing : backing);
        } else {
            weight.view.shape = item.reference.shape;
        }
        bound.push_back(std::move(weight));
    }
    // --weights dense8: the converted matrices replace their BF16 copies, which the packing below frees with its own.
    std::vector<Q8Object> converted;
    for (const auto object : data->q8_objects) { converted.push_back({object, Q8Order::ConverterRows}); }
    Q8Weights dense8 = quantize_q8_objects(backing, converted, device);
    if (!converted.empty()) {
        for (auto& weight : bound) { repoint(weight.view, dense8); }
    }
    PackedWeights packed = pack_objects(backing, data->packed_objects, data->packed_host_objects, bound, device);
    if (!converted.empty()) { backing.release_transient(); } // nothing left where the packing ran
    std::vector<ExpertBank> banks;
    const auto& layers = data->weights.layers;
    // Streamed banks (the SSD tier): the records stay in the artifact; each layer's multipliers
    // (the scale tail; a GGUF import's banks have none) are read here into Model memory.
    const bool streamed = data->options.stream_experts;
    // Resident banks (LoadOptions::resident_experts): the records are device-resident; each layer's multipliers are read
    // here into Model memory, as a shared expert bank's are.
    const bool resident = data->options.resident_experts;
    std::vector<artifact::ObjectHandle> bank_objects;
    std::vector<std::uint64_t> bank_strides;
    std::vector<std::vector<float>> multipliers;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& view = bound.at(layers[i].moe.experts.index).view;
        if (view.parts.size() != 1 || !is_complete_weight(view)) {
            throw ArtifactError(bound.at(layers[i].moe.experts.index).name +
                                ": an expert bank must be one complete parent");
        }
        ExpertBank bank;
        if (streamed) {
            const auto& reference = data->pending.at(layers[i].moe.experts.index).reference;
            const auto object     = reference.binding.parts.front().object;
            const auto& parent    = *view.parts.front().parent;
            std::vector<float> words(is_ggml_expert_layout(parent.geometry.layout)
                                         ? 0
                                         : parent.geometry.scale_bytes / sizeof(float));
            if (!words.empty()) {
                reader.read_into(artifact::object_offset(reader.directory().object(object)) + parent.geometry.scale_offset,
                                 std::as_writable_bytes(std::span(words)));
            }
            bank.planes = expert_bank_layout(parent.geometry, words.empty() ? nullptr : words.data());
            bank_objects.push_back(object);
            bank_strides.push_back(bank.planes.record_stride);
            multipliers.push_back(std::move(words));
        } else if (resident) {
            const auto& parent = *view.parts.front().parent;
            if (parent.device == nullptr) {
                throw ArtifactError(bound.at(layers[i].moe.experts.index).name +
                                    ": a resident expert bank must be one device-resident parent");
            }
            const auto object = data->pending.at(layers[i].moe.experts.index).reference.binding.parts.front().object;
            std::vector<float> words(is_ggml_expert_layout(parent.geometry.layout)
                                         ? 0
                                         : parent.geometry.scale_bytes / sizeof(float));
            if (!words.empty()) {
                reader.read_into(artifact::object_offset(reader.directory().object(object)) + parent.geometry.scale_offset,
                                 std::as_writable_bytes(std::span(words)));
            }
            bank.planes                = expert_bank_layout(parent.geometry, words.empty() ? nullptr : words.data());
            bank.planes.device_records = parent.device;
            multipliers.push_back(std::move(words)); // the vector moves, so the planes' pointer stays valid
        } else {
            bank.planes = expert_bank_planes(*view.parts.front().parent);
        }
        if (bank.planes.experts != data->config.text.moe.experts ||
            bank.planes.hidden != data->config.text.hidden_size ||
            bank.planes.intermediate != data->config.text.moe.intermediate) {
            throw ArtifactError("expert bank geometry differs from the text config");
        }
        const bool exact = bank.planes.gate_up_format != QType::NVFP4_MUL;
        if (exact != data->config.text.exact_experts) {
            throw ArtifactError(bound.at(layers[i].moe.experts.index).name + ": expert bank kind differs from the plan's");
        }
        if (exact) {
            // Exact A16 over the records' own block scales (ops/ggml/ggml_exact.h, ops/fp8_block/
            // fp8_exact.h): no scalars.
            bank.activation = ops::offloaded_moe::ExpertActivation::kA16;
            bank.scales.assign(bank.planes.experts, ops::offloaded_moe::ExpertScales{});
        } else if (!data->config.text.moe.a16_experts) {
            bank.scales = expert_scales(bank.planes, data->input_scales.at(i),
                                        bound.at(layers[i].moe.input_scales.index).name);
            // W4A16 decode calls (MoeConfig::a16_decode) read the stored multipliers beside them.
            if (data->config.text.moe.a16_decode) {
                try {
                    bank.decode_scales = runtime::expert_offload::a16_expert_scales(
                        bank.planes, bound.at(layers[i].moe.experts.index).name);
                } catch (const std::invalid_argument& error) {
                    throw ArtifactError(error.what());
                }
            }
        } else {
            // A W4A16 bank's scalars (design §16.2.1): no input scales, alpha = the stored multipliers.
            bank.activation = ops::offloaded_moe::ExpertActivation::kA16;
            try {
                bank.scales = runtime::expert_offload::a16_expert_scales(bank.planes,
                                                                         bound.at(layers[i].moe.experts.index).name);
            } catch (const std::invalid_argument& error) {
                throw ArtifactError(error.what());
            }
            // W4A4 prompt calls (MoeConfig::a4_prompts) read the checkpoint's A4 scalars beside them.
            if (data->config.text.moe.a4_prompts) {
                bank.prompt_scales = expert_scales(bank.planes, data->input_scales.at(i),
                                                   bound.at(layers[i].moe.input_scales.index).name);
            }
        }
        banks.push_back(std::move(bank));
    }
    // Shared expert banks (MoeConfig::shared_bank): one device-resident record each, in its routed bank's layout and
    // arithmetic. Its multipliers (the record's scale tail) live in device memory only, so they are read from the
    // artifact into Model memory (each vector's buffer stays put when the outer vector moves).
    std::vector<ExpertBank> shared_banks;
    std::vector<std::vector<float>> shared_multipliers;
    if (data->config.text.moe.shared_bank) {
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& weight = bound.at(layers[i].moe.shared_expert.index);
            const auto& view   = weight.view;
            if (view.parts.size() != 1 || !is_complete_weight(view) || view.parts.front().parent->device == nullptr) {
                throw ArtifactError(weight.name + ": a shared expert bank must be one complete device-resident parent");
            }
            const auto& parent = *view.parts.front().parent;
            const auto object  = data->pending.at(layers[i].moe.shared_expert.index).reference.binding.parts.front().object;
            std::vector<float> words(parent.geometry.scale_bytes / sizeof(float));
            reader.read_into(artifact::object_offset(reader.directory().object(object)) + parent.geometry.scale_offset,
                             std::as_writable_bytes(std::span(words)));
            ExpertBank bank;
            bank.planes                = expert_bank_layout(parent.geometry, words.data());
            bank.planes.device_records = parent.device;
            const ExpertBank& routed   = banks[i];
            if (bank.planes.experts != 1 || bank.planes.hidden != routed.planes.hidden ||
                bank.planes.intermediate != routed.planes.intermediate ||
                bank.planes.record_stride != routed.planes.record_stride ||
                routed.planes.gate_up_format != QType::NVFP4_MUL) {
                throw ArtifactError(weight.name + ": the shared expert must be one record of the routed NVFP4 bank's geometry");
            }
            bank.activation = routed.activation;
            if (routed.activation == ops::offloaded_moe::ExpertActivation::kA4) {
                bank.scales = expert_scales(bank.planes, data->shared_input_scales.at(i),
                                            bound.at(layers[i].moe.shared_input_scales.index).name);
                if (data->config.text.moe.a16_decode) {
                    try {
                        bank.decode_scales = runtime::expert_offload::a16_expert_scales(bank.planes, weight.name);
                    } catch (const std::invalid_argument& error) {
                        throw ArtifactError(error.what());
                    }
                }
            } else {
                try {
                    bank.scales = runtime::expert_offload::a16_expert_scales(bank.planes, weight.name);
                } catch (const std::invalid_argument& error) {
                    throw ArtifactError(error.what());
                }
                if (data->config.text.moe.a4_prompts) {
                    bank.prompt_scales = expert_scales(bank.planes, data->shared_input_scales.at(i),
                                                       bound.at(layers[i].moe.shared_input_scales.index).name);
                }
            }
            shared_banks.push_back(std::move(bank));
            shared_multipliers.push_back(std::move(words));
        }
    }
    // With LoadOptions::expert_csf the pinned NVFP4 banks' records become CSF records (runtime::expert_offload::
    // compress_banks): every reader takes their tables, so each host-to-device copy and CPU walk of a record reads ~5 %
    // fewer bytes.
    CsfTables csf_tables = data->options.expert_csf ? runtime::expert_offload::compress_banks(banks) : CsfTables{};
    std::optional<ExpertStore> store;
    if (streamed) {
        const auto& c = data->config.text;
        store.emplace(backing.stream_source(), bank_objects, std::move(bank_strides), c.moe.experts,
                      std::move(multipliers)); // the vectors move, so the planes' pointers stay valid
    }
    std::optional<qwen3_5::VisionOverlayAssets> overlay;
    if (data->vision_overlay) {
        const auto pinned = backing.pinned_bytes_range();
        if (pinned.empty()) { throw ArtifactError("vision offload requires a pinned materialization"); }
        overlay = qwen3_5::VisionOverlayAssets{.pool         = nullptr,
                                               .pinned_block = pinned.data(),
                                               .pinned_bytes = pinned.size(),
                                               .ladder_bytes = 0,
                                               .layout       = std::move(*data->vision_overlay)};
    }
    auto model = std::unique_ptr<Model>(new Model(std::move(data->config), data->options,
                                                  std::move(data->weights), std::move(bound),
                                                  std::move(banks), std::move(data->resources),
                                                  std::move(data->info), std::move(overlay), std::move(backing),
                                                  std::move(store), std::move(draft_backing), std::move(packed),
                                                  std::move(csf_tables), std::move(shared_banks),
                                                  std::move(shared_multipliers),
                                                  resident ? std::move(multipliers) : std::vector<std::vector<float>>{}));
    model->dense8_ = std::move(dense8);
    model->ablate_ = std::move(data->ablate);
    model->loop_   = std::move(data->loop);
    model->lora_   = std::move(data->lora);
    model->always_lora_ = std::move(data->always_lora);
    return model;
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace infernix::models::qwen4
