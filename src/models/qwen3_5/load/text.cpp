#include "models/qwen3_5/load/bindings.h"

#include <limits>
#include <set>
#include <utility>

namespace infernix::models::qwen3_5::loading {

AttentionWeights bind_attention(Bindings& b, const TextConfig& config, const std::string& p) {
    const auto& a = config.attention.value();
    const auto h  = config.hidden_size;
    const auto q  = a.query_width();
    const auto k  = a.key_width();
    AttentionWeights out;
    out.query      = b.parameter(p + "attention/query", {q, h}, {p + "mixer_input"});
    out.key        = b.parameter(p + "attention/key", {k, h}, {p + "mixer_input"});
    out.gate       = b.parameter(p + "attention/gate", {q, h}, {p + "mixer_input"});
    out.value      = b.parameter(p + "attention/value", {k, h}, {p + "mixer_input"});
    out.query_norm = b.direct(p + "attention/query_norm", {a.head_dim});
    out.key_norm   = b.direct(p + "attention/key_norm", {a.head_dim});
    out.output     = b.parameter(p + "attention/output", {h, q}, {p + "attention/gated_output"});
    return out;
}

DenseWeights bind_dense(Bindings& b, std::uint64_t h, std::uint64_t intermediate,
                        const std::string& p, bool draft) {
    const auto input = p + (draft ? "mlp_input" : "ffn_input");
    return {b.parameter(p + "mlp/gate", {intermediate, h}, {input}),
            b.parameter(p + "mlp/up", {intermediate, h}, {input}),
            b.parameter(p + "mlp/down", {h, intermediate},
                        {p + (draft ? "mlp_product" : "mlp/product")})};
}

namespace {

GdnWeights bind_gdn(Bindings& b, const TextConfig& text, const std::string& p) {
    const auto& g    = text.gdn.value();
    const auto h     = text.hidden_size;
    const auto k     = g.key_width();
    const auto v     = g.value_width();
    const auto heads = g.linear_num_value_heads;
    GdnWeights out;
    out.query        = b.parameter(p + "gdn/query", {k, h}, {p + "mixer_input"});
    out.key          = b.parameter(p + "gdn/key", {k, h}, {p + "mixer_input"});
    out.value        = b.parameter(p + "gdn/value", {v, h}, {p + "mixer_input"});
    out.z            = b.parameter(p + "gdn/z", {v, h}, {p + "mixer_input"});
    out.a_projection = b.parameter(p + "gdn/a_projection", {heads, h}, {p + "mixer_input"});
    out.b_projection = b.parameter(p + "gdn/b_projection", {heads, h}, {p + "mixer_input"});
    out.a_log        = b.direct(p + "gdn/a_log", {heads}, QType::FP32);
    out.dt_bias      = b.direct(p + "gdn/dt_bias", {heads}, QType::FP32);
    out.convolution =
        b.direct(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()});
    out.norm   = b.direct(p + "gdn/norm", {g.linear_value_head_dim});
    out.output = b.parameter(p + "gdn/output", {h, v}, {p + "gdn/gated_output"});
    return out;
}

// `experts`: the routed experts' residency (Device, or HostPinned for the MTP drafter behind the drafter pool).
MoeWeights bind_moe(Bindings& b, const TextConfig& config, const std::string& prefix,
                    artifact::Residency experts = artifact::Residency::Device) {
    const auto& moe   = std::get<MoeConfig>(config.ffn);
    const auto p      = prefix + "moe/";
    const auto input  = prefix + "ffn_input";
    const auto h      = config.hidden_size;
    const auto ir     = moe.moe_intermediate_size;
    const auto shared = moe.shared_expert_intermediate_size;
    MoeWeights out;
    out.router       = b.parameter(p + "router", {moe.num_experts, h}, {input});
    out.shared_score = b.parameter(p + "shared_score", {1, h}, {input});
    out.experts.reserve(moe.num_experts);
    for (std::uint32_t e = 0; e < moe.num_experts; ++e) {
        const auto ep = p + "experts/" + std::to_string(e) + "/";
        out.experts.push_back({b.parameter(ep + "gate", {ir, h}, {input}, std::nullopt, experts),
                               b.parameter(ep + "up", {ir, h}, {input}, std::nullopt, experts),
                               b.parameter(ep + "down", {h, ir}, {ep + "product"}, std::nullopt, experts)});
    }
    out.shared = {b.parameter(p + "shared/gate", {shared, h}, {input}),
                  b.parameter(p + "shared/up", {shared, h}, {input}),
                  b.parameter(p + "shared/down", {h, shared}, {p + "shared/product"})};
    return out;
}

// The offloaded form (weights.h OffloadedMoeWeights): the routed bank stays in pinned host memory, or
// in the artifact for the SSD tier (`stream`; the experts' frames in VRAM are the Program's), the
// shared expert (a one-record bank, or dense projections) is in device memory.
OffloadedMoeWeights bind_offloaded_moe(Bindings& b, const TextConfig& config, const std::string& prefix,
                                       bool stream) {
    const auto& moe   = std::get<MoeConfig>(config.ffn);
    const auto p      = prefix + "moe/";
    const auto input  = prefix + "ffn_input";
    const auto h      = config.hidden_size;
    const auto shared = moe.shared_expert_intermediate_size;
    OffloadedMoeWeights out;
    out.router       = b.parameter(p + "router", {moe.num_experts, h}, {input});
    out.shared_score = b.parameter(p + "shared_score", {1, h}, {input});
    out.experts      = b.parameter(p + "experts", {moe.num_experts, h, moe.moe_intermediate_size}, {input},
                                   QType::NVFP4_MUL,
                                   stream ? artifact::Residency::Streamed : artifact::Residency::HostPinned);
    if (b.binder.reader().directory().bindings.contains(p + "shared_expert")) {
        out.shared_expert = b.parameter(p + "shared_expert", {1, h, shared}, {input}, QType::NVFP4_MUL);
    } else {
        out.shared = DenseWeights{b.parameter(p + "shared/gate", {shared, h}, {input}),
                                  b.parameter(p + "shared/up", {shared, h}, {input}),
                                  b.parameter(p + "shared/down", {h, shared}, {p + "shared/product"})};
    }
    return out;
}

} // namespace

bool offloaded_expert_bank(const Bindings& b, const std::string& prefix) {
    return b.binder.reader().directory().bindings.contains(prefix + "moe/experts");
}

BlockWeights bind_block(Bindings& b, const TextConfig& config, const std::string& p,
                        MixerKind mixer, bool stream_experts, artifact::Residency resident_experts) {
    BlockWeights out;
    out.input_norm          = b.direct(p + "input_norm", {config.hidden_size});
    out.post_attention_norm = b.direct(p + "post_attention_norm", {config.hidden_size});
    if (mixer == MixerKind::FullAttention) {
        out.mixer = bind_attention(b, config, p);
    } else {
        out.mixer = bind_gdn(b, config, p);
    }
    if (const auto* dense = std::get_if<DenseConfig>(&config.ffn)) {
        out.ffn = bind_dense(b, config.hidden_size, dense->intermediate_size, p);
    } else if (offloaded_expert_bank(b, p)) {
        out.ffn = bind_offloaded_moe(b, config, p, stream_experts);
    } else {
        out.ffn = bind_moe(b, config, p, resident_experts);
    }
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& config, const LoadOptions& options) {
    TextWeights out;
    // With offloaded experts the embedding stays in pinned host memory too (design D8): one row per
    // token is read zero-copy, and its 1.4 GiB become expert frames. --embedding-host does the same for
    // any artifact (candidates CF-17: the 27B's 1.18 GiB go to KV and prefix blocks; a prefill chunk
    // reads its rows over the link).
    const bool offloaded = std::holds_alternative<MoeConfig>(config.ffn) && offloaded_expert_bank(b, "text/layers/0/");
    out.token_embedding  = b.parameter("text/token_embedding", {config.vocab_size, config.hidden_size}, {},
                                       std::nullopt,
                                       offloaded || options.embedding_host ? artifact::Residency::HostPinned
                                                                           : artifact::Residency::Device);
    std::vector<std::string> head_inputs{"text/final_hidden"};
    if (options.dspine()) {
        // A standalone DSpine drafter declares no use of the target's head: it reads it through the
        // artifact's DFlash2 drafter's use where there is one (dspine_head_input), else the text's.
        const auto input = dspine_head_input(b.binder.reader().directory());
        if (input != head_inputs.front()) { head_inputs.push_back(input); }
    } else if (options.speculative != SpeculativeBackend::None && !options.proposal_enabled()) {
        head_inputs.push_back(std::string(options.speculative_component()) + "/final_hidden");
    }
    out.output_head = b.parameter("text/output_head", {config.vocab_size, config.hidden_size},
                                  std::move(head_inputs));
    out.final_norm  = b.direct("text/final_norm", {config.hidden_size});
    out.layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        out.layers.push_back(
            bind_block(b, config, "text/layers/" + std::to_string(i) + "/", config.layer_types[i],
                       options.stream_experts));
    }
    return out;
}

ProposalWeights bind_proposal(Bindings& b, const artifact::Proposal& proposal,
                              const TextConfig& target, const LoadOptions& options,
                              std::uint32_t public_tokens) {
    const auto rows = proposal.indexed ? proposal.rows : target.vocab_size;
    if (rows > std::numeric_limits<std::uint32_t>::max() ||
        (proposal.indexed && rows > public_tokens)) {
        throw artifact::ArtifactError("proposal rows exceed the output domain");
    }
    ProposalWeights out;
    out.rows = static_cast<std::uint32_t>(rows);
    out.head = b.parameter("proposal/head", {rows, target.hidden_size},
                           {std::string(options.speculative_component()) + "/final_hidden"});
    if (proposal.indexed) {
        out.token_ids = b.direct("proposal/token_ids", {rows}, QType::INT32);
        out.global_token_ids =
            b.binder.values(b.at(*out.token_ids).reference.binding, QType::INT32).integers();
        std::set<std::int32_t> unique;
        for (const auto id : out.global_token_ids) {
            if (id < 0 || std::uint32_t(id) >= public_tokens || !unique.insert(id).second) {
                throw artifact::ArtifactError(
                    "proposal token IDs must be unique and in the public domain");
            }
        }
    }
    return out;
}

} // namespace infernix::models::qwen3_5::loading
